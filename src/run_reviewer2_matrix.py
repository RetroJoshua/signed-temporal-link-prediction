#!/usr/bin/env python3
"""Resumable reviewer-2 experiment matrix with Kaggle-friendly dataset staging.

Default OTC: 10 fixed seeds x 4 variants = 40 fresh principal runs.
Default Alpha: 3 fixed seeds x 3 variants = 9 fresh runs.
Full variants also run uniform/active/historical and two state diagnostics
within one trained checkpoint (same selected epoch and model weights).
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

OTC_SEEDS = (42, 123, 2026, 7, 17, 29, 43, 71, 101, 313)
ALPHA_SEEDS = (42, 123, 2026)
OTC_VARIANTS = ('full', 'no_gnn_time', 'no_sign', 'vanilla_tgn')
ALPHA_VARIANTS = ('full', 'no_gnn_time', 'vanilla_tgn')


def stage_file(src, dest):
    src = Path(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not src.is_file():
        raise FileNotFoundError(f'Input file does not exist: {src}')
    if dest.is_file():
        print(f'[data] Exists, not overwriting: {dest}')
        return
    if src.name.endswith('.gz'):
        shutil.copyfile(src, dest)
    elif src.name.endswith('.csv'):
        with open(src, 'rb') as read, gzip.open(dest, 'wb') as write:
            shutil.copyfileobj(read, write)
    else:
        raise ValueError('Expected .csv or .csv.gz input; found ' + src.name)
    print(f'[data] Staged {src} -> {dest}')


def build_matrix(phase, otc_seeds, alpha_seeds):
    jobs = []
    if phase in ('otc', 'all'):
        jobs.extend(('bitcoinotc', v, s) for s in otc_seeds for v in OTC_VARIANTS)
    if phase in ('alpha', 'all'):
        jobs.extend(('bitcoinalpha', v, s) for s in alpha_seeds for v in ALPHA_VARIANTS)
    return jobs


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['otc', 'alpha', 'all'], default='otc')
    p.add_argument('--otc-file', help='Local uncompressed or .gz OTC CSV; recommended in Kaggle')
    p.add_argument('--alpha-file', help='Local uncompressed or .gz Alpha CSV')
    p.add_argument('--data-dir', default='/kaggle/working/reviewer2_btc_data')
    p.add_argument('--output-dir', default='/kaggle/working/reviewer2_results')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--max-runs', type=int, default=0, help='Limit calls in current session; 0 runs all')
    p.add_argument('--start-index', type=int, default=0, help='0-based index in deterministic matrix')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--no-save-checkpoints', action='store_true')
    p.add_argument('--otc-seeds', type=int, nargs='+', default=list(OTC_SEEDS))
    p.add_argument('--alpha-seeds', type=int, nargs='+', default=list(ALPHA_SEEDS))
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.start_index < 0 or a.max_runs < 0:
        raise ValueError('--start-index and --max-runs must be nonnegative')
    if len(set(a.otc_seeds)) != len(a.otc_seeds) or len(set(a.alpha_seeds)) != len(a.alpha_seeds):
        raise ValueError('Seeds must be unique')

    matrix = build_matrix(a.phase, a.otc_seeds, a.alpha_seeds)
    print(f'[matrix] phase={a.phase}; jobs={len(matrix)}; start-index={a.start_index}')
    if a.dry_run:
        for i, job in enumerate(matrix):
            print(f'{i:02d} {job} diagnostics={"all" if job[1] == "full" else "none"}')
        return

    data_dir = Path(a.data_dir)
    if a.otc_file and a.phase in ('otc', 'all'):
        stage_file(a.otc_file, data_dir / 'soc-sign-bitcoinotc.csv.gz')
    if a.alpha_file and a.phase in ('alpha', 'all'):
        stage_file(a.alpha_file, data_dir / 'soc-sign-bitcoinalpha.csv.gz')

    runner = Path(__file__).parent / 'reviewer2_unified_runner.py'
    output_root = Path(a.output_dir)
    completed_runs = []
    for fp in output_root.glob('*.json'):
        try:
            d = json.loads(fp.read_text())
            if d.get('status') == 'completed' and d.get('schema_version') == 'reviewer2-reproducible-v2':
                completed_runs.append(d['config'])
        except (ValueError, KeyError):
            continue

    def sha_file(fp):
        h = hashlib.sha256()
        with open(fp, 'rb') as fh:
            for chunk in iter(lambda: fh.read(8*1024*1024), b''):
                h.update(chunk)
        return h.hexdigest()

    digests = {}
    for ds in ('bitcoinotc', 'bitcoinalpha'):
        fp = data_dir / f'soc-sign-{ds}.csv.gz'
        if fp.is_file():
            digests[ds] = sha_file(fp)

    def is_completed(job):
        ds, var, seed = job
        for c in completed_runs:
            if (c.get('dataset'), c.get('variant'), c.get('seed')) != job:
                continue
            if c.get('epochs') != a.epochs:
                continue
            if ds in digests and c.get('dataset_sha256') != digests[ds]:
                continue
            if c.get('batch_size') != 200 or c.get('neighbor_size') != 10:
                continue
            if c.get('memory_dim') != 100 or c.get('time_dim') != 100 or c.get('embedding_dim') != 100:
                continue
            if c.get('lr') != 0.0005:
                continue
            return True
        return False

    indexed_jobs = [(i, job) for i, job in enumerate(matrix) if i >= a.start_index]
    indexed_jobs = [(i, job) for i, job in indexed_jobs if not is_completed(job)]
    print(f'[resume] {len(matrix) - len(indexed_jobs)} jobs already complete or before start index')
    if a.max_runs:
        indexed_jobs = indexed_jobs[:a.max_runs]
    for i, (ds, var, seed) in indexed_jobs:
        cmd = [
            sys.executable, str(runner),
            '--dataset', ds, '--variant', var, '--seed', str(seed),
            '--epochs', str(a.epochs), '--diagnostics', ('all' if var == 'full' else 'none'),
            '--data-dir', str(data_dir), '--output-dir', a.output_dir,
        ]
        if a.cpu:
            cmd.append('--cpu')
        if a.no_save_checkpoints:
            cmd.append('--no-save-checkpoints')
        print(f'\n[JOB {i+1}/{len(matrix)}] {ds} {var} seed={seed}', flush=True)
        subprocess.run(cmd, check=True)
    print('\nCompleted jobs in this session. Rerunning the same command skips completed experiments.')


if __name__ == '__main__':
    main()
