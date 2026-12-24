"""Command line entry point for the two-network temporal link study."""
import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
SOURCE = ROOT / 'src'
OUT = ROOT / 'outputs'
MANIFEST = json.loads((DATA / 'manifest.json').read_text(encoding='utf8'))
PHASES = {'otc': ['bitcoinotc'], 'alpha': ['bitcoinalpha'], 'all': list(MANIFEST)}


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def verify_sources():
    checks = json.loads((SOURCE / 'checksums.json').read_text())
    for filename, expected in checks.items():
        if digest((SOURCE / filename).read_bytes()) != expected:
            raise ValueError(f'Source differs from the archived experiment: {filename}. Check LF line endings.')
    return checks


def prepare(ds, offline):
    meta = MANIFEST[ds]
    dest = DATA / meta['filename']
    if dest.exists():
        compressed = dest.read_bytes()
    elif offline:
        raise FileNotFoundError(f'Place {dest.name} in {DATA} or run without --offline.')
    else:
        print('Fetching', meta['url'], flush=True)
        with urlopen(meta['url'], timeout=60) as response:
            compressed = response.read(4_000_000)
    with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as fh:
        raw = fh.read(4_000_000)
    if digest(raw) != meta['csv_sha256']:
        raise ValueError(f'Unexpected decompressed CSV for {ds}. Check the SNAP source and manifest.')
    events = list(csv.reader(io.StringIO(raw.decode('ascii'))))
    if len(events) != meta['events']:
        raise ValueError(f'Unexpected number of events in {ds}')
    # The OTC experiment staged its uncompressed CSV as a timestamp-free gzip.
    if ds == 'bitcoinotc' and not dest.exists():
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode='wb', filename='', mtime=0, compresslevel=9) as stream:
            stream.write(raw)
        compressed = buf.getvalue()
    if not dest.exists():
        tmp = dest.with_suffix('.gz.tmp')
        tmp.write_bytes(compressed)
        tmp.replace(dest)
    times = sorted(int(float(row[3])) for row in events)
    a, b = int(.70 * len(times)), int(.85 * len(times))
    audit = dict(network=ds, events=len(events), nodes=len({u for row in events for u in row[:2]}),
                 directed_pairs=len({tuple(r[:2]) for r in events}),
                 negative_ratings=sum(int(r[2]) < 0 for r in events),
                 integer_timestamps=len(set(times)), train=a, validation=b-a, test=len(times)-b,
                 tie_at_train_cut=times[a-1] == times[a], tie_at_validation_cut=times[b-1] == times[b],
                 csv_sha256=digest(raw), gzip_sha256=digest(compressed))
    print(json.dumps(audit, indent=2))
    if audit['gzip_sha256'] != meta['experiment_gzip_sha256']:
        print('CSV bytes match. Gzip packaging differs, so this run will have a different file ID.')
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['data', 'plan', 'train', 'verify', 'report'])
    parser.add_argument('--phase', choices=PHASES, default='all')
    parser.add_argument('--offline', action='store_true', help='Use existing gzip files only')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--max-runs', type=int, default=0, help='Maximum new runs. Zero means all pending.')
    parser.add_argument('--save-weights', action='store_true', help='Keep trusted local training checkpoints')
    args = parser.parse_args()
    if args.max_runs < 0:
        parser.error('Use a nonnegative run limit')
    checks = verify_sources()
    if args.action in ('verify', 'report'):
        from scripts.analysis import report
        report(ROOT, checks, MANIFEST, reference=args.action == 'verify')
        return
    if args.action in ('data', 'train'):
        audits = [prepare(ds, args.offline) for ds in PHASES[args.phase]]
        OUT.mkdir(exist_ok=True)
        (OUT / f'data_{args.phase}.json').write_text(json.dumps(audits, indent=2))
        if args.action == 'data':
            return
    cmd = [sys.executable, '-u', str(SOURCE / 'run_reviewer2_matrix.py'), '--phase', args.phase,
           '--output-dir', str(OUT / 'runs'), '--data-dir', str(DATA), '--max-runs', str(args.max_runs)]
    if args.action == 'plan':
        cmd.append('--dry-run')
    if args.cpu:
        cmd.append('--cpu')
    if not args.save_weights:
        cmd.append('--no-save-checkpoints')
    subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
