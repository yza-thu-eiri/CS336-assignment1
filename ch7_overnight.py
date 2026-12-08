#!/usr/bin/env python3
"""CS336 self-study overnight runner. Run from assignment1-basics with its active Python."""
import csv, json, math, os, shutil, subprocess, sys, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

SCRIPT = Path(__file__).resolve()
REPO = Path.cwd()
sys.path.insert(0, str(REPO))

# Isolated experiment entrypoint; does not edit existing source files.
if len(sys.argv) > 1 and sys.argv[1] == 'train':
    variant = sys.argv[2]
    sys.argv = [str(SCRIPT)] + sys.argv[3:]
    import torch
    from torch import nn
    import numpy as np
    from cs336_basics.chapter5 import m03_train as train
    from cs336_basics.chapter3 import m09_transformer_block as block
    from cs336_basics.chapter3.m01_linear import Linear
    from cs336_basics.chapter3.m04_swiglu import silu
    original = train.TransformerLM
    if variant == 'matmul_high':
        torch.set_float32_matmul_precision('high')
    if variant == 'silu':
        class SiLUFFN(nn.Module):
            def __init__(self, d_model, d_ff):
                super().__init__()
                self.w1 = Linear(d_model, d_ff)
                self.w2 = Linear(d_ff, d_model)
            def forward(self, x):
                return self.w2(silu(self.w1(x)))
        block.FeedForward = SiLUFFN
    if variant == 'postnorm':
        def post_forward(self, x):
            x = self.ln1(x + self.sa(x))
            return self.ln2(x + self.ffwd(x))
        block.TransformerBlock.forward = post_forward
    def make_model(**kw):
        if variant == 'nope':
            kw['rope_theta'] = None
        m = original(**kw)
        if variant == 'nonorm':
            for b in m.blocks:
                b.ln1, b.ln2 = nn.Identity(), nn.Identity()
            m.final_norm = nn.Identity()
        return m
    train.TransformerLM = make_model
    # Evaluate a fixed, independently seeded sample; restore the training RNG.
    original_evaluate = train.evaluate
    def fixed_evaluate(model, dataset, args):
        state = np.random.get_state()
        try:
            np.random.seed(20261208)
            return original_evaluate(model, dataset, args)
        finally:
            np.random.set_state(state)
    train.evaluate = fixed_evaluate
    train.main()
    sys.exit(0)

if len(sys.argv) != 3 or sys.argv[1] not in ('preflight', 'run'):
    sys.exit('Usage: python ch7_overnight.py preflight|run ROOT')
MODE, ROOT = sys.argv[1], Path(sys.argv[2]).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
T = 256
FULL, SHORT, MED = 327_680_000, 8_192_000, 40_960_000
LOCK = threading.Lock()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def say(msg):
    with LOCK:
        print(datetime.now().isoformat(timespec='seconds'), msg, flush=True)


def job(name, lr=.001, batch=32, tokens=FULL, variant='base', dataset='tinystories', seed=336, hours=1.75, context=256, warmup_fraction=.1, select_lr=False):
    return dict(name=name, lr=lr, batch=batch, tokens=tokens, variant=variant, dataset=dataset, seed=seed, hours=hours, context=context, warmup_fraction=warmup_fraction, select_lr=select_lr)


def rows(path):
    try:
        with path.open() as f:
            return list(csv.DictReader(f))
    except (OSError, csv.Error):
        return []


def nonfinite(rs):
    for r in rs:
        for key in ('train_loss', 'val_loss'):
            s = r.get(key)
            if s:
                try:
                    if not math.isfinite(float(s)):
                        return True
                except ValueError:
                    continue
    return False


def free_mib(gpu):
    x = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    return int(x.strip().splitlines()[0])


def run_job(gpu, j, parent, deadline=None, smoke=False):
    d = parent / j['name']
    d.mkdir(parents=True, exist_ok=False)
    b, lr, dataset, variant = j['batch'], j['lr'], j['dataset'], j['variant']
    t = j['context']
    n = 3 if smoke else j['tokens'] // (b*t)
    vocab = 32000 if dataset == 'owt' else 10000
    eval_interval = n if smoke else max(1, n//10) if j['tokens'] <= SHORT else max(1, 8_192_000//(b*t))
    # Match validation token count (262,144) across batch sizes.
    eval_batches = 1 if smoke else max(1, 262_144//(b*t))
    cmd = [sys.executable, '-u', str(SCRIPT), 'train', variant,
           '--train-data', f'data/tokenized/{dataset}_train.npy', '--val-data', f'data/tokenized/{dataset}_valid.npy',
           '--checkpoint', str(d/'checkpoint.pt'), '--log-dir', str(d), '--device', 'cuda:0',
           '--seed', str(j['seed']), '--vocab-size', str(vocab), '--d-ff', '2048' if variant=='silu' else '1344',
           '--batch-size', str(b), '--context-length', str(t), '--steps', str(n), '--max-lr', str(lr), '--min-lr', str(lr/10),
           '--warmup-iters', str(1 if smoke else min(n-2, max(0, int(n*j['warmup_fraction'])))),
           '--log-interval', str(1 if smoke else max(1, n//200)), '--eval-interval', str(eval_interval),
           '--eval-batches', str(eval_batches), '--checkpoint-interval', str(n if smoke else max(1, n//4))]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    record = dict(**j, gpu=gpu, steps=n, actual_tokens=n*b*t, vocab_size=vocab, validation_seed=20261208, validation_tokens=eval_batches*b*t, cmd=cmd)
    write_json(d/'experiment.json', record)
    need = max(4096, 4096 + math.ceil(b*t/256*160*max(1,t/256))) if dataset=='tinystories' else 18000
    start = time.monotonic()
    status, rc = 'failed', None
    try:
        if shutil.disk_usage(d).free < 3*2**30:
            raise RuntimeError('Less than 3 GiB disk space available')
        if free_mib(gpu) < need:
            raise RuntimeError(f'Insufficient free GPU memory: require {need} MiB for safety')
        say(f'START GPU{gpu} {j["name"]} steps={n}')
        with (d/'train.log').open('w') as log:
            p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                while p.poll() is None:
                    time.sleep(2 if smoke else 10)
                    if nonfinite(rows(d/'metrics.csv')):
                        status = 'diverged'
                        p.terminate()
                        break
                    if (smoke and time.monotonic()-start > 180) or (deadline is not None and time.monotonic() > deadline):
                        status = 'timeout'
                        p.terminate()
                        break
                try:
                    rc = p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    p.kill(); rc = p.wait()
            finally:
                if p.poll() is None:
                    p.terminate()
                    try: p.wait(timeout=20)
                    except subprocess.TimeoutExpired: p.kill(); p.wait()
        rs = rows(d/'metrics.csv')
        if nonfinite(rs): status = 'diverged'
        elif status not in ('timeout', 'diverged'):
            final_eval = [r for r in rs if r.get('event')=='eval' and r.get('step')==str(n)]
            final_ckpt = [r for r in rs if r.get('event')=='checkpoint' and r.get('step')==str(n)]
            if rc==0 and final_eval and final_ckpt and (d/'checkpoint.pt').is_file(): status='completed'
    except Exception as e:
        (d/'error.txt').write_text(repr(e)+'\n')
    rs = rows(d/'metrics.csv')
    vals = [float(r['val_loss']) for r in rs if r.get('event')=='eval' and r.get('val_loss') and math.isfinite(float(r['val_loss']))]
    result = dict(name=j['name'], gpu=gpu, status=status, returncode=rc, seconds=round(time.monotonic()-start,2), final_val_loss=vals[-1] if vals else None)
    write_json(d/'status.json', result)
    say(f'END {result}')
    return result


def generate(gpu, j, parent, smoke=False):
    d = parent / j['name']
    dataset = j['dataset']
    art = REPO/'data/experiments/bpe_v2'/('full_16workers_20261206_123525' if dataset=='tinystories' else 'owt_32k_20261206_140806/artifacts')
    if not all((art/f).is_file() for f in ('vocab.pkl','merges.pkl')):
        (d/'generation_status.txt').write_text('SKIP: matching tokenizer pickle files missing\n'); return
    prompt = 'Once upon a time' if dataset=='tinystories' else 'Artificial intelligence is'
    cmd = [sys.executable, '-m', 'cs336_basics.chapter6.m01_decode', '--checkpoint', str(d/'checkpoint.pt'),
           '--vocab', str(art/'vocab.pkl'), '--merges', str(art/'merges.pkl'), '--vocab-size', '10000' if dataset=='tinystories' else '32000',
           '--prompt', prompt, '--max-new-tokens', '8' if smoke else '256', '--temperature', '0.8', '--top-p', '0.9', '--sampling', 'top-p']
    write_json(d/'generation_config.json', {'cmd':cmd, 'seed':'not controlled by decoder CLI'})
    try:
        with (d/'generation.txt').open('w') as f:
            r = subprocess.run(cmd, env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu)), stdout=f, stderr=subprocess.STDOUT, timeout=180)
        (d/'generation_status.txt').write_text(f'exit={r.returncode}\n')
    except Exception as e:
        (d/'generation_status.txt').write_text(repr(e)+'\n')


def parallel(a, b):
    with ThreadPoolExecutor(max_workers=2) as ex:
        fa, fb = ex.submit(a), ex.submit(b)
        return fa.result(), fb.result()


if MODE=='preflight':
    if (ROOT/'preflight').exists(): sys.exit('Preflight already exists; choose a fresh ROOT')
    shutil.copy2(SCRIPT, ROOT/'runner.py')
    write_json(ROOT/'environment.json', {'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(), 'python':sys.executable, 'git_status':subprocess.check_output(['git','status','--short'],text=True), 'gpu':subprocess.check_output(['nvidia-smi'],text=True)})
    p=ROOT/'preflight'; p.mkdir()
    groups = [[job('base_gpu0'),job('nonorm',variant='nonorm'),job('postnorm',variant='postnorm'),job('nope',variant='nope'),job('silu',variant='silu'),job('context128',batch=64,context=128),job('matmul_high',variant='matmul_high')],
              [job('base_gpu1'),job('batch1',batch=1),job('batch8',batch=8),job('batch16',batch=16),job('batch64',batch=64),job('batch128',batch=128),job('owt',dataset='owt'),job('context512',batch=16,context=512)]]
    def check(gpu):
        out=[]
        for j in groups[gpu]:
            r=run_job(gpu,j,p,smoke=True); out.append(r)
            if r['status']=='completed' and j['name'] in ('base_gpu0','owt'): generate(gpu,j,p,True)
        return out
    a,b=parallel(lambda:check(0),lambda:check(1))
    results={r['name']:r for r in a+b}
    write_json(ROOT/'preflight_summary.json',results)
    ok=all(results[k]['status']=='completed' for k in ('base_gpu0','base_gpu1'))
    say('PREFLIGHT PASS (both baseline GPUs)' if ok else 'PREFLIGHT FAIL (do not start)')
    sys.exit(0 if ok else 1)

if (ROOT/'DONE').exists() or (ROOT/'run_started.json').exists(): sys.exit('Run already started; use a fresh ROOT')
pre=json.loads((ROOT/'preflight_summary.json').read_text())
if not all(pre[k]['status']=='completed' for k in ('base_gpu0','base_gpu1')): sys.exit('Baseline preflight failed')
write_json(ROOT/'run_started.json',{'started':datetime.now().isoformat(),'budget_hours':16,'estimated_overrun_allowance_hours':0.5,'active_jobs_policy':'finish naturally; no hard deadline'})
start=time.monotonic(); soft=start+16*3600
monfile=(ROOT/'gpu.csv').open('w')
mon=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,clocks.mem','--format=csv','-l','30'],stdout=monfile,stderr=subprocess.STDOUT)
results=[]
try:
    # Long-run LR comparison first; choose finite completed winner for the rest.
    base=[job('ts_full_lr_1e-3',lr=.001),job('ts_full_lr_3e-3',lr=.003)]
    def base_run(g):
        r=run_job(g,base[g],ROOT)
        if r['status']=='completed': generate(g,base[g],ROOT)
        return r
    results.extend(parallel(lambda:base_run(0),lambda:base_run(1)))
    write_json(ROOT/'results.json',results)
    if all(r['status'] in ('failed','timeout') for r in results):
        (ROOT/'DONE').write_text('Stopped: both full baselines failed or timed out; inspect status and logs\n')
        sys.exit(1)
    valid=[(r['final_val_loss'],base[i]['lr']) for i,r in enumerate(results) if r['status']=='completed' and r['final_val_loss'] is not None]
    best=min(valid)[1] if valid else .001
    write_json(ROOT/'lr_selection.json',{'selected_lr':best,'reason':'lowest final loss among completed full runs; fallback to S01 0.001 if neither completed','full_results':results})
    q=[job('stability_2e-3',.002,tokens=SHORT,hours=.06),job('stability_3e-2',.03,tokens=SHORT,hours=.06),job('stability_1e-1',.1,tokens=SHORT,hours=.06),job('stability_3e-1',.3,tokens=SHORT,hours=.06),job('stability_1',1.,tokens=SHORT,hours=.06),
       job('owt_full',best,dataset='owt',hours=3.4),
       job('ablation_nonorm',best,variant='nonorm'),job('ablation_postnorm',best,variant='postnorm'),job('ablation_nope',best,variant='nope'),job('ablation_silu',best,variant='silu'),job('ablation_nonorm_low_lr',.0003,variant='nonorm'),
       *[job(f'batch_short_{b}',best,batch=b,tokens=SHORT,hours={1:.65,8:.12,16:.08,32:.06,64:.08,128:.10}[b]) for b in (1,8,16,32,64,128)],
       *[job(f'batch_tune_{b}_{tag}',best*factor,batch=b,tokens=SHORT,hours=.12)
         for b in (16,64,128) for tag,factor in (('half',.5),('double',2.))],
       job('batch_full_64',best,batch=64,hours=1.75,select_lr=True),
       job('batch_full_128',best,batch=128,hours=1.85,select_lr=True),
       job('batch_full_16',best,batch=16,hours=1.85,select_lr=True),
       job('context_full_128',best,batch=64,context=128,hours=1.9),
       job('context_full_512',best,batch=16,context=512,hours=2.3),
       job('ts_full_lr_2e-3',.002,hours=1.75),
       *[job(f'warmup_{tag}',best,tokens=MED,warmup_fraction=fraction,hours=.30)
         for tag,fraction in (('zero',0.),('1pct',.01),('10pct',.10),('20pct',.20))],
       job('precision_high_medium',best,tokens=MED,variant='matmul_high',hours=.30),
       job('batch_fixed_lr_full_64',best,batch=64,hours=1.75),
       job('batch_fixed_lr_full_128',best,batch=128,hours=1.85),
       *[job(f'replicate_{s}_lr_{lr}',lr,tokens=MED,seed=s,hours=.30) for s in (337,338) for lr in (.001,.003)]]
    def eligible(j):
        k='owt' if j['dataset']=='owt' else j['variant'] if j['variant']!='base' else 'context'+str(j['context']) if j['context']!=256 else 'batch'+str(j['batch']) if j['batch']!=32 else 'base_gpu0'
        return pre.get(k,{}).get('status')=='completed'
    write_json(ROOT/'queue.json',q)
    skipped=[]
    # A tuned full run waits until all eligible short runs for its batch have ended.
    lookup = {j['name']: dict(j) for j in q}
    def lr_candidates(j):
        b=j['batch']
        return [f'batch_short_{b}',f'batch_tune_{b}_half',f'batch_tune_{b}_double']
    def ready(j):
        if not j['select_lr']: return True
        ended={r['name'] for r in results}
        return all(name in ended or not eligible(lookup[name]) for name in lr_candidates(j))
    def worker(gpu):
        while True:
            with LOCK:
                left=soft-time.monotonic()
                if left <= 0: return
                index=next((i for i,j in enumerate(q) if eligible(j) and ready(j) and j['hours']*3600 <= left+1800),None)
                if index is None: return
                j=q.pop(index)
                if j['select_lr']:
                    candidates=[r for r in results if r['name'] in lr_candidates(j) and r['status']=='completed' and r['final_val_loss'] is not None]
                    if candidates:
                        winner=min(candidates,key=lambda r:r['final_val_loss'])
                        j=dict(j,lr=lookup[winner['name']]['lr'])
                        j['lr_selected_from']=winner['name']
                if j['name'].startswith('batch_fixed_lr_full_'):
                    tuned='batch_full_'+str(j['batch'])
                    candidates=[r for r in results if r['name']==tuned and r['status']=='completed']
                    if candidates:
                        prior=json.loads((ROOT/tuned/'experiment.json').read_text())
                        if prior['lr']==j['lr']:
                            skipped.append(dict(**j,reason='identical to completed tuned run'))
                            continue
            r=run_job(gpu,j,ROOT)
            if j['dataset']=='owt' and r['status']=='completed': generate(gpu,j,ROOT)
            with LOCK:
                results.append(r)
                write_json(ROOT/'results.json',results)
    parallel(lambda:worker(0),lambda:worker(1))
    skipped.extend(dict(**j,reason='preflight failed' if not eligible(j) else 'remaining time budget or dependencies') for j in q)
    write_json(ROOT/'results.json',results)
    write_json(ROOT/'skipped.json',skipped)
    (ROOT/'DONE').write_text('Queue ended; see results.json and skipped.json\n')
finally:
    mon.terminate()
    try: mon.wait(timeout=10)
    except subprocess.TimeoutExpired: mon.kill(); mon.wait()
    monfile.close()
