#!/usr/bin/env python3
"""External timing harness for the student's existing CS336 BPE V2.
Run from the repository root. No changes to assignment source files.
Uses an instrumented temporary copy with only measurement statements added.
"""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile

EXPECTED_BLOB = 'f26fdd0008642b9f2f9a904a929841b2c4012fec'
SOURCE = Path('cs336_basics/tokenizer_mp.py')

HELPER = '''
# Timing instrumentation only; no changes to the BPE algorithm.
import json as _diag_json
import time as _diag_time
import resource as _diag_resource
from pathlib import Path as _DiagPath

def _diag_mark(event, **fields):
    row = dict(event=event, pid=os.getpid(),
               wall_ns=_diag_time.perf_counter_ns(),
               cpu_ns=_diag_time.process_time_ns(),
               peak_rss_kib=_diag_resource.getrusage(_diag_resource.RUSAGE_SELF).ru_maxrss,
               **fields)
    target = _DiagPath(os.environ['BPE_DIAGNOSTICS_DIR']) / ('events-%d.jsonl' % row['pid'])
    with target.open('a', encoding='utf-8') as stream:
        stream.write(_diag_json.dumps(row) + '\\n')

'''

# Insert only measurement calls at unique anchors in commit 888e72a.
# The original algorithm statements and their order remain unchanged.
INSERTIONS = [
    ('    pre_token_counts: dict[str, int] = {}\n',
     '    _diag_mark("worker_start", start=start, end=end)\n', False),
    ('    # build pre token table\n',
     '    _diag_mark("worker_read_split_done", start=start, end=end, patches=len(b_minipatches))\n', False),
    ('    return pre_token_counts\n',
     '    _diag_mark("worker_done", start=start, end=end, unique_pretokens=len(pre_token_counts))\n', False),
    ('    special_token_str = special_tokens[0]\n',
     '    _diag_mark("train_start")\n', False),
    ('    with open(input_path, "rb") as f:\n',
     '    _diag_mark("boundary_start", processes=num_processes)\n', False),
    ('    tasks = list(\n',
     '    _diag_mark("boundary_done", boundaries=boundaries)\n', False),
    ('    with Pool(processes=num_processes) as pool:\n',
     '    _diag_mark("pool_create_start", tasks=len(tasks))\n', False),
    ('    with Pool(processes=num_processes) as pool:\n',
     '        _diag_mark("pool_ready")\n', True),
    ('        results = pool.starmap(worker, tasks)\n',
     '        _diag_mark("starmap_done", results=len(results))\n', True),
    ('    reduced_result: dict[str, int] = {}\n',
     '    _diag_mark("pool_closed")\n', False),
    ('    # split word into char\n',
     '    _diag_mark("reduce_done", unique_pretokens=len(reduced_result))\n', False),
    ('    # pair_counts[pair] -> dist[pair] -> global count\n',
     '    _diag_mark("ptt_done", ptt_rows=len(ptt))\n', False),
    ('    merges = []\n',
     '    _diag_mark("pair_init_done", unique_pairs=len(pair_counts))\n', False),
    ('    return vocab, merges\n',
     '    _diag_mark("train_done", vocab_size=len(vocab), merges=len(merges))\n', False),
]


def instrument(source):
    anchor = 'from multiprocessing import Pool\n'
    if source.count(anchor) != 1:
        raise ValueError('Cannot locate unique instrumentation import anchor')
    source = source.replace(anchor, anchor + HELPER, 1)
    for anchor, statement, after in INSERTIONS:
        if source.count(anchor) != 1:
            raise ValueError(f'Cannot locate unique instrumentation anchor: {anchor.strip()}')
        source = source.replace(anchor, anchor + statement if after else statement + anchor, 1)
    return source


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seconds(ns):
    return round(ns / 1e9, 9)


def usage_children():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime, r.ru_stime


def report(out, parent_pid, child_before, child_after, blob):
    events = []
    for path in sorted(out.glob('events-*.jsonl')):
        events.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    events.sort(key=lambda x: x['wall_ns'])
    main = {e['event']: e for e in events if e['pid'] == parent_pid}
    t0 = main['train_start']['wall_ns']
    raw = [dict(event=e['event'], pid=e['pid'], wall_ns=e['wall_ns'],
                relative_s=seconds(e['wall_ns']-t0), process_cpu_ns=e['cpu_ns'],
                peak_rss_kib=e['peak_rss_kib'],
                details=json.dumps({k:v for k,v in e.items() if k not in
                      {'event','pid','wall_ns','cpu_ns','peak_rss_kib'}}, ensure_ascii=False))
           for e in events]
    write_csv(out/'events.csv', raw)

    stages = [
        ('setup', 'train_start', 'boundary_start'),
        ('boundary_search', 'boundary_start', 'boundary_done'),
        ('task_construction', 'boundary_done', 'pool_create_start'),
        ('pool_creation', 'pool_create_start', 'pool_ready'),
        ('starmap_wait_and_work', 'pool_ready', 'starmap_done'),
        ('pool_exit', 'starmap_done', 'pool_closed'),
        ('reduce', 'pool_closed', 'reduce_done'),
        ('ptt_init', 'reduce_done', 'ptt_done'),
        ('pair_vocab_init', 'ptt_done', 'pair_init_done'),
        ('bpe_merge_loop', 'pair_init_done', 'train_done'),
    ]
    phases = []
    for name, first, last in stages:
        a, b = main[first], main[last]
        phases.append(dict(phase=name, start_s=seconds(a['wall_ns']-t0),
            end_s=seconds(b['wall_ns']-t0), wall_s=seconds(b['wall_ns']-a['wall_ns']),
            parent_cpu_s=seconds(b['cpu_ns']-a['cpu_ns'])))
    write_csv(out/'main_phases.csv', phases)

    grouped = {}
    for e in events:
        if e['event'].startswith('worker_'):
            grouped.setdefault((e['pid'],e['start'],e['end']), {})[e['event']] = e
    workers = []
    for (pid,start,end), marks in sorted(grouped.items(), key=lambda x:x[0][1]):
        a, b, c = [marks[k] for k in ('worker_start','worker_read_split_done','worker_done')]
        workers.append(dict(pid=pid,start_byte=start,end_byte=end,chunk_bytes=end-start,
            start_s=seconds(a['wall_ns']-t0),read_split_done_s=seconds(b['wall_ns']-t0),
            end_s=seconds(c['wall_ns']-t0),read_split_wall_s=seconds(b['wall_ns']-a['wall_ns']),
            pretoken_wall_s=seconds(c['wall_ns']-b['wall_ns']),
            worker_wall_s=seconds(c['wall_ns']-a['wall_ns']),
            read_split_cpu_s=seconds(b['cpu_ns']-a['cpu_ns']),
            pretoken_cpu_s=seconds(c['cpu_ns']-b['cpu_ns']),
            worker_cpu_s=seconds(c['cpu_ns']-a['cpu_ns']),
            patches=b['patches'],unique_pretokens=c['unique_pretokens'],
            worker_peak_rss_kib=c['peak_rss_kib']))
    write_csv(out/'worker_phases.csv', workers)

    a,b = main['train_start'],main['train_done']
    lines = [f'Source blob: {blob}', f'Parent PID: {parent_pid}',
             f'Boundaries: {main["boundary_done"]["boundaries"]}',
             f'Task count: {main["pool_create_start"]["tasks"]}',
             f'Training wall time: {seconds(b["wall_ns"]-a["wall_ns"]):.6f} s',
             f'Parent training CPU time: {seconds(b["cpu_ns"]-a["cpu_ns"]):.6f} s',
             f'Reaped child user CPU (harness run): {child_after[0]-child_before[0]:.6f} s',
             f'Reaped child system CPU (harness run): {child_after[1]-child_before[1]:.6f} s',
             f'Parent peak RSS: {b["peak_rss_kib"]} KiB',
             f'Global unique pre-tokens: {main["reduce_done"]["unique_pretokens"]}',
             f'PTT rows: {main["ptt_done"]["ptt_rows"]}',
             f'Initial unique pairs: {main["pair_init_done"]["unique_pairs"]}',
             '', 'MAIN PHASES (seconds)', f'{"phase":26} {"start":>11} {"end":>11} {"wall":>11} {"parent CPU":>11}']
    for p in phases:
        lines.append(f'{p["phase"]:26} {p["start_s"]:11.6f} {p["end_s"]:11.6f} {p["wall_s"]:11.6f} {p["parent_cpu_s"]:11.6f}')
    lines.extend(['','WORKERS (seconds; start/end relative to train_start)',
                  f'{"PID":>8} {"bytes":>12} {"start":>10} {"end":>10} {"read/split":>11} {"pretoken":>11} {"wall":>10} {"CPU":>10}'])
    for w in workers:
        lines.append(f'{w["pid"]:8d} {w["chunk_bytes"]:12d} {w["start_s"]:10.6f} {w["end_s"]:10.6f} {w["read_split_wall_s"]:11.6f} {w["pretoken_wall_s"]:11.6f} {w["worker_wall_s"]:10.6f} {w["worker_cpu_s"]:10.6f}')
    if workers:
        lines += ['', f'Worker wall sum: {sum(w["worker_wall_s"] for w in workers):.6f} s',
                  f'Worker CPU sum: {sum(w["worker_cpu_s"] for w in workers):.6f} s',
                  f'Worker execution span: {max(w["end_s"] for w in workers)-min(w["start_s"] for w in workers):.6f} s',
                  f'Last worker end to starmap return: {seconds(main["starmap_done"]["wall_ns"]-t0)-max(w["end_s"] for w in workers):.6f} s']
    lines += ['', 'Notes: starmap includes execution, scheduling, serialization, IPC and waiting.',
              'Worker timestamps exclude task delivery and result serialization; the tail is not pure IPC.',
              'RSS is per-process lifetime peak; NOT simultaneous process-tree memory.',
              'Timing includes a small amount of instrumentation I/O; no cProfile enabled.']
    summary = '\n'.join(lines)+'\n'
    (out/'diagnostics_summary.txt').write_text(summary, encoding='utf-8')
    print('\n'+summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_path')
    parser.add_argument('vocab_size', type=int)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    raw = SOURCE.read_bytes()
    blob = hashlib.sha1(f'blob {len(raw)}\0'.encode() + raw).hexdigest()
    if blob != EXPECTED_BLOB:
        raise SystemExit(f'Source blob mismatch: {blob} (expected {EXPECTED_BLOB}). No files changed.')
    text = instrument(raw.decode('utf-8'))
    compile(text, str(SOURCE), 'exec')
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ['BPE_DIAGNOSTICS_DIR'] = str(out)
    with tempfile.TemporaryDirectory(prefix='bpe-v2-diagnostics-') as tmp:
        path = Path(tmp)/'_bpe_v2_diagnostic_impl.py'
        path.write_text(text, encoding='utf-8')
        sys.path.insert(0,tmp)
        try:
            measured = importlib.import_module('_bpe_v2_diagnostic_impl')
            import train_bpe_experiment_mp as harness
            # Reuse the existing CLI, serialization and output. Only swap its callable.
            harness.train_bpe_tokenizer = measured.train_bpe_tokenizer
            before = usage_children()
            harness.main()
            after = usage_children()
            report(out, os.getpid(), before, after, blob)
        finally:
            sys.path.remove(tmp)
            os.environ.pop('BPE_DIAGNOSTICS_DIR',None)


if __name__ == '__main__':
    main()
