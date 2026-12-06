#!/usr/bin/env python3
"""Experiment orchestration only: one OWT training run, using the student's V2.
Linux/WSL, existing .venv, no extra dependencies. Does not modify the trainer.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import resource
import signal
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
DATA = ROOT / 'data'
EXPECTED_BLOB = '7e532208f75622328fff65020294a88722816469'
REV = '488afadefc224407de5645a3c8c53b64ed923537'
GZ_HASHES = {
    'train': 'b19ae88cfbc4016b304c348522455fe38ebac48fffed955adcc7191a89e38ccf',
    'valid': 'bc73db5da2f19c360836b9c8a88094e13346ec83798c2f40060be39135768c80',
}
GIB = 1024**3
TINY = {
    'V1': DATA / 'experiments/bpe_v1/train_cpu99',
    'V2-4': DATA / 'experiments/bpe_v2/full_20261206_122938',
    'V2-16': DATA / 'experiments/bpe_v2/full_16workers_20261206_123525',
}

# Extra low-overhead measurements, inserted into a temporary copy by the
# already exercised diagnostic harness. No BPE algorithm edits.
EXTRA = [
    ('    merges = []\n',
     '    _scan_total = _rows_total = _max_wall_ns = _max_cpu_ns = 0\n', False),
    ('        merge_pair = max(pair_counts, key=lambda x: (pair_counts[x], x))\n',
     '        _scan_total += len(pair_counts)\n'
     '        _mw = _diag_time.perf_counter_ns()\n'
     '        _mc = _diag_time.process_time_ns()\n', False),
    ('        merge_pair = max(pair_counts, key=lambda x: (pair_counts[x], x))\n',
     '        _max_cpu_ns += _diag_time.process_time_ns() - _mc\n'
     '        _max_wall_ns += _diag_time.perf_counter_ns() - _mw\n', True),
    ('        row_dict = pair_source[merge_pair]\n',
     '        _rows_total += len(row_dict)\n', True),
    ('            ptt[row_id] = (tuple(temp_letters), row_count)\n',
     '        if len(merges) % 1000 == 0:\n'
     '            _diag_mark("merge_progress", merges=len(merges), unique_pairs=len(pair_counts),'
     ' pair_scans=_scan_total, affected_rows=_rows_total, max_wall_ns=_max_wall_ns, max_cpu_ns=_max_cpu_ns)\n'
     '            print("Merge progress:", len(merges), "of", vocab_size - 257, flush=True)\n', True),
    ('    return vocab, merges\n',
     '    _diag_mark("merge_counters", merges=len(merges), pair_scans=_scan_total,'
     ' affected_rows=_rows_total, max_wall_ns=_max_wall_ns, max_cpu_ns=_max_cpu_ns)\n', False),
]


def configure_diagnostics():
    import bpe_v2_diagnostics as d
    d.EXPECTED_BLOB = EXPECTED_BLOB
    d.INSERTIONS = d.INSERTIONS + EXTRA
    raw = d.SOURCE.read_bytes()
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if blob != EXPECTED_BLOB:
        raise RuntimeError(f'Expected tested 16-worker trainer {EXPECTED_BLOB}; got {blob}')
    compile(d.instrument(raw.decode('utf-8')), str(d.SOURCE), 'exec')
    return d


def command(*args):
    return sp.check_output(args, text=True).strip()


def validate_data(out):
    for split, expected in GZ_HASHES.items():
        name = f'owt_{split}.txt'
        manifest = DATA / (name + '.source')
        fields = dict(line.split('=', 1) for line in manifest.read_text().splitlines())
        if fields.get('revision') != REV or fields.get('compressed_sha256') != expected:
            raise RuntimeError(f'Wrong dataset provenance: {manifest}')
        if (DATA / name).stat().st_size != int(fields['decoded_bytes']):
            raise RuntimeError(f'Decoded file size mismatch: {name}')
        print(f'Verifying local {name} (no network access)...', flush=True)
        # Check against the hash produced by the verified extraction.
        digest = hashlib.sha256()
        with (DATA / name).open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024**2), b''):
                digest.update(block)
        if digest.hexdigest() != fields['decoded_sha256']:
            raise RuntimeError(f'Decoded SHA256 mismatch: {name}')
        (out / (name + '.source')).write_text(manifest.read_text())


def load_pair(path):
    with (path/'vocab.pkl').open('rb') as f:
        v = pickle.load(f)
    with (path/'merges.pkl').open('rb') as f:
        m = pickle.load(f)
    return v, m


def verify_tiny(out):
    # Only load locally generated experiment artifacts.
    pairs = {}
    for name, path in TINY.items():
        if all((path/f).is_file() for f in ('vocab.pkl','merges.pkl')):
            pairs[name] = load_pair(path)
    checks = {}
    if 'V1' in pairs:
        for name in ('V2-4','V2-16'):
            if name in pairs:
                checks[name] = {'vocab_equal': pairs[name][0] == pairs['V1'][0],
                                'merges_equal': pairs[name][1] == pairs['V1'][1]}
    (out/'tinystories_correctness.json').write_text(json.dumps(
        {'available': list(pairs), 'comparisons': checks}, indent=2)+'\n')
    if any(not all(v.values()) for v in checks.values()):
        raise RuntimeError('TinyStories equivalence failed; investigate before the OWT run')


def meminfo():
    result = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':',1)
        result[key] = int(value.split()[0])
    return result


def tree_sample(root_pid):
    # ps includes only processes, not individual threads.
    rows = [tuple(map(int, line.split())) for line in
            command('ps','-eo','pid=,ppid=,rss=').splitlines()]
    descendants = {root_pid}
    while True:
        new = {pid for pid,ppid,rss in rows if ppid in descendants}
        if new <= descendants:
            break
        descendants.update(new)
    selected = [(pid,rss) for pid,ppid,rss in rows if pid in descendants]
    return selected


def pss_kib(selected):
    total = 0
    count = 0
    for pid,_ in selected:
        try:
            with open(f'/proc/{pid}/smaps_rollup') as stream:
                for line in stream:
                    if line.startswith('Pss:'):
                        total += int(line.split()[1])
                        count += 1
                        break
        except OSError:
            pass
    return total if count == len(selected) and count else None


def terminate(proc):
    # Own process group only, never unrelated user processes.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except sp.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def status(out, **fields):
    (out/'status.json').write_text(json.dumps(fields, indent=2)+'\n')


def run_training(out, args):
    artifacts = out/'artifacts'
    cmd = ['/usr/bin/time','-v','-o',str(out/'gnu_time.txt'),
           sys.executable, '-u', str(Path(__file__).resolve()), '--child',
           str(DATA/'owt_train.txt'), '32000', str(artifacts)]
    start = time.monotonic()
    min_available = float('inf')
    peak_rss = 0
    peak_pss = 0
    low_count = 0
    reason = None
    with (out/'train.log').open('w', buffering=1) as log, \
         (out/'memory_samples.csv').open('w', newline='', buffering=1) as mem:
        writer = csv.writer(mem)
        writer.writerow(['elapsed_s','process_count','tree_rss_kib','tree_pss_kib',
                         'system_mem_available_kib','swap_free_kib'])
        proc = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, start_new_session=True,
                        env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONFAULTHANDLER':'1'})
        try:
            sample_no = 0
            while proc.poll() is None:
                elapsed = time.monotonic()-start
                selected = tree_sample(proc.pid)
                info = meminfo()
                rss = sum(v for _,v in selected)
                pss = pss_kib(selected) if sample_no % 3 == 0 else None
                available = info['MemAvailable']
                peak_rss = max(peak_rss,rss)
                if pss is not None:
                    peak_pss = max(peak_pss,pss)
                min_available = min(min_available,available)
                writer.writerow([round(elapsed,3),len(selected),rss,pss,available,info['SwapFree']])
                mem.flush()
                if sample_no % 6 == 0:
                    print(f'{elapsed:.0f}s | processes={len(selected)} | '
                          f'RSS sum={rss/1024**2:.2f} GiB | available={available/1024**2:.2f} GiB',
                          flush=True)
                # Stop before extreme host memory pressure where possible.
                low_count = low_count+1 if available < args.reserve_gib*1024**2 else 0
                if available < 1024**2 or low_count >= 2:
                    reason = 'low system available memory guard'
                    break
                if args.hours is not None and elapsed >= args.hours*3600:
                    reason = 'training time limit'
                    break
                sample_no += 1
                try:
                    proc.wait(timeout=args.interval)
                except sp.TimeoutExpired:
                    pass
        except BaseException:
            terminate(proc)
            status(out, state='interrupted', reason='monitor interrupted or failed')
            raise
        finally:
            if reason:
                terminate(proc)
        rc = proc.wait()
        if rc:
            # Clean up any surviving workers after trainer failure.
            terminate(proc)
    summary = dict(sampled_peak_tree_rss_kib=peak_rss,
                   sampled_peak_tree_pss_kib=peak_pss or None,
                   minimum_system_available_kib=min_available if min_available != float('inf') else None,
                   monitor_elapsed_s=time.monotonic()-start,
                   sample_interval_s=args.interval,
                   pss_every_n_samples=3,
                   rss_note='RSS sum counts shared pages repeatedly; PSS is sampled and may miss brief peaks.')
    (out/'memory_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if reason or rc:
        status(out,state='failed',reason=reason or 'trainer nonzero exit',exit_code=rc)
        raise RuntimeError(f'Training failed: {reason or rc}. Partial evidence retained in {out}')
    return artifacts


def describe(vocab):
    lengths = {}
    for token in vocab.values():
        lengths[len(token)] = lengths.get(len(token),0)+1
    longest = sorted(vocab.values(),key=lambda x:(-len(x),x))[:10]
    return {'vocab_size':len(vocab),
            'length_histogram':dict(sorted(lengths.items())),
            'mean_token_bytes':sum(map(len,vocab.values()))/len(vocab),
            'longest_tokens':[{'repr':repr(t),'bytes':len(t)} for t in longest],
            'unique_byte_strings':len(set(vocab.values()))}


def summarize(out, artifacts):
    vocab, merges = load_pair(artifacts)
    assert len(vocab) == 32000 and len(merges) == 31743, 'Unexpected vocabulary/merge size'
    assert all(vocab[i] == bytes([i]) for i in range(256)), 'Base vocabulary mismatch'
    assert vocab[256] == b'<|endoftext|>', 'Missing special token'
    assert all(vocab[i+257] == pair[0]+pair[1] for i,pair in enumerate(merges)), 'Merge/vocab mismatch'
    result = {'openwebtext':describe(vocab), 'merge_count':len(merges),
              'structural_checks':'passed'}
    if all((TINY['V2-16']/f).is_file() for f in ('vocab.pkl','merges.pkl')):
        tv, tm = load_pair(TINY['V2-16'])
        left, right = set(tv.values()),set(vocab.values())
        result['tinystories'] = describe(tv)
        result['unique_token_overlap'] = len(left & right)
        result['tiny_only'] = len(left-right)
        result['owt_only'] = len(right-left)
    (out/'vocab_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    counters = []
    for path in artifacts.glob('events-*.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['event'] in ('merge_progress','merge_counters'):
                counters.append(row)
    counters.sort(key=lambda row: row['wall_ns'])
    (out/'merge_counters.json').write_text(json.dumps(counters,indent=2)+'\n')
    for file in ('vocab.pkl','merges.pkl'):
        print(file, hashlib.sha256((artifacts/file).read_bytes()).hexdigest(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours',type=float,default=None,
                        help='Optional explicit hard time limit in hours; default: no time limit')
    parser.add_argument('--reserve-gib',type=float,default=3)
    parser.add_argument('--interval',type=float,default=5)
    parser.add_argument('--preflight-only',action='store_true')
    args = parser.parse_args()
    if (args.hours is not None and (not math.isfinite(args.hours) or args.hours <= 0)) or args.reserve_gib < 2 or args.interval < 2:
        parser.error('explicit hours must be positive and finite, reserve >=2 GiB, sample interval >=2s')
    configure_diagnostics()
    out = DATA/'experiments/bpe_v2'/('owt_32k_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False)
    print('Evidence directory:',out,flush=True)
    status(out,state='preflight')
    env = {'git_head':command('git','rev-parse','HEAD'),
           'trainer_blob':EXPECTED_BLOB,'workers':16,'vocab_size':32000,
           'python':sys.version,'cpu_count':os.cpu_count(),'meminfo':meminfo(),
           'clock':{n:str(time.get_clock_info(n)) for n in ('monotonic','perf_counter')}}
    (out/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    try:
        verify_tiny(out)
        validate_data(out)
        if meminfo()['MemAvailable'] < 30*1024**2:
            raise RuntimeError('Less than 30 GiB available before training; close other workloads')
        # Short smoke test exercises the exact same instrumentation and report path.
        # This is not an additional OWT training run.
        smoke = out/'smoke.txt'
        smoke.write_text(('hello world! a small diagnostic test.<|endoftext|>\n')*64)
        with (out/'smoke.log').open('w') as log:
            sp.run([sys.executable,str(Path(__file__).resolve()),'--child',
                    str(smoke),'280',str(out/'smoke_artifacts')],
                   stdout=log,stderr=sp.STDOUT,check=True,timeout=120)
        print('Preflight passed.',flush=True)
        if args.preflight_only:
            status(out,state='preflight_passed')
            return
        status(out,state='running')
        artifacts = run_training(out,args)
        summarize(out,artifacts)
        status(out,state='completed')
        print('SUCCESS:',out,flush=True)
    except BaseException as exc:
        if json.loads((out/'status.json').read_text()).get('state') not in ('failed','interrupted'):
            status(out,state='failed',reason=str(exc))
        print('Evidence retained:',out,file=sys.stderr,flush=True)
        raise


if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--child':
        sys.argv.pop(1)
        configure_diagnostics().main()
    else:
        main()
