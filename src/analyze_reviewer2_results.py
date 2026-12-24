#!/usr/bin/env python3
"""Generate reviewer-facing paired statistics from ACTUAL completed JSON runs.

No numbers are populated until experimental JSON outputs exist. Exact sign-flip
paired tests use 2^n sign assignments. Holm correction covers six primary
comparisons (three hypotheses x two metrics). This report does not establish
independence of random seeds or transferability across graph datasets.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import math
import statistics

from scipy.stats import t as student_t

from run_reviewer2_matrix import OTC_SEEDS, ALPHA_SEEDS, OTC_VARIANTS, ALPHA_VARIANTS


COMPARISONS = (
    ('full', 'no_gnn_time', 'Full minus no-GNN-time'),
    ('full', 'no_sign', 'Full minus no-sign-flags'),
    ('vanilla_tgn', 'full', 'Vanilla TGN minus full'),
)


def mean_sd(xs):
    return statistics.mean(xs), statistics.stdev(xs) if len(xs) >= 2 else float('nan')


def paired_stats(diffs):
    n = len(diffs)
    m, sd = mean_sd(diffs)
    if n < 2:
        return {'n': n, 'mean_diff': m, 'sample_sd_diff': None,
                'ci95_low': None, 'ci95_high': None, 'exact_signflip_p': None}
    width = student_t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    observed = abs(m)
    # Two-sided exact matched-pair randomization under exchangeability.
    extreme = 0
    for signs in itertools.product((-1, 1), repeat=n):
        if abs(sum(v * sign for v, sign in zip(diffs, signs)) / n) >= observed - 1e-14:
            extreme += 1
    return {'n': n, 'mean_diff': m, 'sample_sd_diff': sd,
            'ci95_low': m - width, 'ci95_high': m + width,
            'exact_signflip_p': extreme / (2 ** n)}


def holm_correction(results):
    applicable = sorted(((i, row['exact_signflip_p']) for i, row in enumerate(results)
                         if row['exact_signflip_p'] is not None), key=lambda x: x[1])
    prev = 0.0
    for rank, (idx, p) in enumerate(applicable):
        adj = min(1.0, (len(applicable) - rank) * p)
        prev = max(prev, adj)
        results[idx]['holm_p'] = prev
    return results


def load_results(root):
    results = {}
    for fp in Path(root).glob('*.json'):
        payload = json.loads(fp.read_text())
        if payload.get('status') != 'completed' or payload.get('schema_version') != 'reviewer2-reproducible-v2':
            continue
        cfg = payload['config']
        ds, var, seed = cfg['dataset'], cfg['variant'], cfg['seed']
        needed = {'post_validation_uniform'}
        if var == 'full':
            needed.update(['train_end_uniform', 'empty_state_uniform',
                           'post_validation_active', 'post_validation_historical'])
        if not needed.issubset(payload['protocol_results']):
            raise ValueError(f'Missing protocol results in {fp}')
        key = (ds, var, int(seed))
        if key in results:
            raise ValueError(f'Duplicate dataset/variant/seed with possibly incompatible configs: {key}')
        results[key] = payload
    return results


def verify_protocol(results, ds, variants, seeds):
    errs = []
    shared_config = None
    for s in seeds:
        for v in variants:
            p = results.get((ds, v, s))
            if p is None:
                errs.append(f'Missing {ds} {v} seed {s}')
                continue
            cfg = dict(p['config'])
            for k in ('variant', 'seed'):
                cfg.pop(k, None)
            if shared_config is None:
                shared_config = cfg
            elif cfg != shared_config:
                errs.append(f'Nonmatching hyperparameters/dataset digest for {ds} {v} seed {s}')
    return errs


def val(results, ds, variant, seed, metric, protocol='post_validation_uniform'):
    return results[(ds, variant, seed)]['protocol_results'][protocol]['metrics'][metric]


def f(x, nd=4):
    return '—' if x is None or isinstance(x, float) and math.isnan(x) else f'{x:.{nd}f}'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results-dir', required=True)
    p.add_argument('--output-prefix', default='./reviewer2_statistics')
    p.add_argument('--allow-partial', action='store_true', help='Clearly label incomplete exploratory results')
    args = p.parse_args()
    results = load_results(args.results_dir)
    if not results:
        raise SystemExit('No reviewer2 run JSON files found. No statistics generated.')

    present_otc = [s for s in OTC_SEEDS if all(('bitcoinotc', v, s) in results for v in OTC_VARIANTS)]
    present_alpha = [s for s in ALPHA_SEEDS if all(('bitcoinalpha', v, s) in results for v in ALPHA_VARIANTS)]
    complete_otc = len(present_otc) == len(OTC_SEEDS)
    complete_alpha = len(present_alpha) == len(ALPHA_SEEDS)
    if not args.allow_partial and not complete_otc:
        raise SystemExit(f'OTC primary matrix incomplete ({len(present_otc)}/10 full paired seeds). '
                         'Run remaining jobs, or pass --allow-partial for a PRELIMINARY report.')
    problems = verify_protocol(results, 'bitcoinotc', OTC_VARIANTS, present_otc)
    problems += verify_protocol(results, 'bitcoinalpha', ALPHA_VARIANTS, present_alpha)
    if problems:
        raise SystemExit('INVALID CONFIGURATION:\n' + '\n'.join(problems))

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for metric in ('auc', 'ap'):
        for a, b, label in COMPARISONS:
            if not present_otc:
                continue
            diffs = [val(results, 'bitcoinotc', a, s, metric) -
                     val(results, 'bitcoinotc', b, s, metric) for s in present_otc]
            stats = paired_stats(diffs)
            rows.append({'metric': metric.upper(), 'comparison': label, 'dataset': 'bitcoinotc',
                         **stats, 'holm_p': None})
    holm_correction(rows)

    csv_path = prefix.with_suffix('.csv')
    with open(csv_path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=(list(rows[0]) if rows else ['metric']))
        w.writeheader()
        w.writerows(rows)

    lines = [
        '# Reviewer 2: paired results from reproducible reruns',
        '',
        f'**Status:** {"COMPLETE OTC PRIMARY" if complete_otc else "PRELIMINARY — OTC INCOMPLETE"} '
        f'({len(present_otc)}/{len(OTC_SEEDS)} complete paired seeds).',
        f'**Alpha:** {len(present_alpha)}/{len(ALPHA_SEEDS)} complete paired seeds.',
        '',
        'All entries come from a single selected checkpoint per trained run, not from historical tables.',
        'All same-seed comparisons share chronological splits and fixed validation/test uniform-negative seeds.',
        '',
        '## OTC primary paired differences',
        '',
        '| Metric | Pair | N | Mean diff | 95% paired t CI | Two-sided exact sign-flip p | Holm p |',
        '|---|---|---:|---:|---|---:|---:|',
    ]
    for r in rows:
        ci = f'[{f(r["ci95_low"])}, {f(r["ci95_high"])}]'
        lines.append(f'| {r["metric"]} | {r["comparison"]} | {r["n"]} | '
                     f'{f(r["mean_diff"])} | {ci} | {f(r["exact_signflip_p"])} | {f(r["holm_p"])} |')
    lines += ['', '## Per-seed raw values (main uniform-negative protocol)', '',
              '| Dataset | Seed | Variant | AUC | AP | Best epoch | Train seconds | Training peak process RSS (MB) |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for ds, variants, seeds in [('bitcoinotc', OTC_VARIANTS, OTC_SEEDS), ('bitcoinalpha', ALPHA_VARIANTS, ALPHA_SEEDS)]:
        for seed in seeds:
            for v in variants:
                p = results.get((ds, v, seed))
                if not p:
                    continue
                primary = p['protocol_results']['post_validation_uniform']['metrics']
                lines.append(f'| {ds} | {seed} | {v} | {primary["auc"]:.4f} | '
                             f'{primary["ap"]:.4f} | {p["selected_checkpoint"]["epoch"]} | '
                             f'{p["compute"]["training_seconds_total"]:.1f} | '
                             f'{p["compute"].get("training_peak_process_rss_mb", p["compute"]["process_peak_rss_mb"]):.1f} |')
    lines += ['', '## Same-checkpoint robustness (full model only)', '',
              'These protocols are *different candidate distributions or temporal-state conditions*; '
              'they must not be pooled with the main uniform-negative benchmark.', '',
              '| Dataset | Seed | Protocol | AUC | AP |', '|---|---:|---|---:|---:|']
    for ds, seeds in [('bitcoinotc', OTC_SEEDS), ('bitcoinalpha', ALPHA_SEEDS)]:
        for seed in seeds:
            run = results.get((ds, 'full', seed))
            if run is None:
                continue
            for regime, block in run['protocol_results'].items():
                if regime == 'post_validation_uniform':
                    continue
                lines.append(f'| {ds} | {seed} | {regime} | '
                             f'{block["metrics"]["auc"]:.4f} | {block["metrics"]["ap"]:.4f} |')
    lines += ['', '## Interpretation safeguards', '',
              '- Three-seed and incomplete studies are exploratory; do not claim statistical significance.',
              '- The exact sign-flip test assumes exchangeable paired differences under the null.',
              '- Confidence intervals describe variability across these seeds, not networks or future datasets.',
              '- AUC/AP from uniform, active and historical negatives answer different candidate-generation questions.',
              '- Report hardware, training seconds and process/GPU peak memory together with implementation versions.',
              '- New rerun results must replace rather than be conflated with earlier versioned tables.',
              '']
    md_path = prefix.with_suffix('.md')
    md_path.write_text('\n'.join(lines), encoding='utf-8')
    print('Wrote:', csv_path, md_path)
    print(f'Complete OTC seeds {len(present_otc)}/{len(OTC_SEEDS)}; Alpha {len(present_alpha)}/{len(ALPHA_SEEDS)}')


if __name__ == '__main__':
    main()
