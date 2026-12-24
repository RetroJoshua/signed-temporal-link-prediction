"""Validate run records and regenerate the tables for the main study."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRIMARY = 'post_validation_uniform'
HIST = 'post_validation_historical'
PROTOCOLS = {PRIMARY, HIST, 'post_validation_active', 'train_end_uniform', 'empty_state_uniform'}
NETWORKS = {'bitcoinotc': 'OTC', 'bitcoinalpha': 'Alpha'}


def require(test, message):
    if not test:
        raise ValueError(message)


def report(root, hashes, manifest, reference):
    sys.path.insert(0, str(root / 'src'))
    from run_reviewer2_matrix import ALPHA_SEEDS, OTC_SEEDS, build_matrix
    from analyze_reviewer2_results import COMPARISONS, holm_correction, paired_stats
    from scripts.plot import plot

    archive = root / 'results'
    output = root / 'outputs' / ('reference' if reference else 'new')
    output.mkdir(parents=True, exist_ok=True)
    if reference:
        records = [json.loads(line) for line in (archive / 'runs.jsonl').read_text().splitlines()]
    else:
        records = [json.loads(p.read_text()) for p in sorted((root / 'outputs' / 'runs').glob('*.json'))]
    expected = set(build_matrix('all', OTC_SEEDS, ALPHA_SEEDS))
    require(records, 'No completed runs found. Use python study.py train first.')
    seen, metrics, history, resources = set(), [], [], []
    for record in records:
        c = record['config']
        ds, v, s = key = c['dataset'], c['variant'], c['seed']
        require(key in expected and key not in seen, f'Duplicate or unplanned run {key}')
        seen.add(key)
        suffix = hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]
        require(record['experiment_id'] == f'{ds}__{v}__seed{s}__{suffix}', f'Bad identifier {key}')
        require(record['status'] == 'completed' and record['schema_version'] ==
                c['script_schema'] == 'reviewer2-reproducible-v2', f'Unexpected schema for {key}')
        for field, value in dict(epochs=10, batch_size=200, neighbor_size=10, lr=.0005,
                                 memory_dim=100, time_dim=100, embedding_dim=100,
                                 val_neg_seed=777001, test_neg_seed=777002).items():
            require(c[field] == value, f'{field} differs for {key}')
        if reference:
            checksum = manifest[ds]['experiment_gzip_sha256']
        else:
            checksum = hashlib.sha256((root / 'data' / manifest[ds]['filename']).read_bytes()).hexdigest()
        require(c['dataset_sha256'] == checksum, f'Input digest mismatch for {key}')
        n = manifest[ds]['events']
        a, b = int(.70*n), int(.85*n)
        require(record['split'] == dict(train=a, validation=b-a, test=n-b), f'Bad split {key}')
        for field, file in [('runner_sha256','reviewer2_unified_runner.py'),
                            ('core_sha256','tgn_revision_runner_v8_positive_recency.py'),
                            ('hard_negative_sha256','tgn_revision_runner_v8_1_hard_negatives.py')]:
            require(record['reproducibility'][field] == hashes[file], f'Unexpected source {key}')
        for name in ('training_history', 'validation_history'):
            require([x['epoch'] for x in record[name]] == list(range(1,11)), f'Missing epochs {key}')
        best = max(record['validation_history'], key=lambda x: x['auc'])
        selected = record['selected_checkpoint']
        require(best['epoch'] == selected['epoch'] and best['auc'] == selected['validation_auc'],
                f'Incorrect validation selection for {key}')
        scores = record['protocol_results']
        require(set(scores) == (PROTOCOLS if v == 'full' else {PRIMARY}), f'Protocol mismatch {key}')
        network = NETWORKS[ds]
        compute = record['compute']
        resources.append(dict(network=network, model=v, seed=s, device=compute['device'],
                              gpu=compute['cuda_device_name'], training_s=compute['training_seconds_total'],
                              wall_s=compute['wall_seconds_total'],
                              peak_allocated_mib=compute['training_peak_cuda_allocated_mb'],
                              peak_rss_mib=compute['training_peak_process_rss_mb']))
        for protocol, block in scores.items():
            m = block['metrics']
            require(all(0 <= m[k] <= 1 for k in ['auc','ap']), f'Metric outside range for {key}')
            metrics.append([network,s,v,best['epoch'],protocol,m['auc'],m['ap'],
                            compute['training_seconds_total'],compute['wall_seconds_total']])
        if HIST in scores:
            stats = scores[HIST]['metrics']['negative_sampling_stats']
            h, f = stats['historical_source_specific'], stats['active_set_fallback']
            require(h + f == stats['num_negatives'] == n-b and stats['global_fallback'] == 0,
                    f'Unexpected fallback counts {key}')
            # Under zero recurrence, all positives and all active fallbacks are unseen.
            q = h/(h+f)
            history.append(dict(network=network, seed=s, historical=h, active_fallback=f,
                                analytical_auc=(1+q)/2, analytical_ap=1/(2-q)))
    if reference:
        require(seen == expected, f'Missing archived jobs {expected-seen}')
    columns = ['network','seed','model','epoch','protocol','AUC','AP','run_training_s','run_wall_s']
    all_scores = pd.DataFrame(metrics, columns=columns)
    primary = all_scores[all_scores.protocol == PRIMARY]
    if reference:
        keys = ['network','seed','model','protocol']
        pd.testing.assert_frame_equal(all_scores.set_index(keys).sort_index(),
            pd.read_csv(archive / 'all_protocols.csv').set_index(keys).sort_index(), atol=1e-12, rtol=0)
    summary = primary.groupby(['network','model']).agg(
        runs=('seed','size'), auc_mean=('AUC','mean'), auc_sd=('AUC','std'),
        ap_mean=('AP','mean'), ap_sd=('AP','std'), training_s=('run_training_s','mean'))
    diagnostics = all_scores[all_scores.model=='full'].groupby(['network','protocol']).agg(
        runs=('seed','size'), auc_mean=('AUC','mean'), auc_sd=('AUC','std'),
        ap_mean=('AP','mean'), ap_sd=('AP','std'))
    all_scores.to_csv(output / 'all_protocols.csv', index=False)
    summary.to_csv(output / 'models.csv')
    diagnostics.to_csv(output / 'diagnostics.csv')
    pd.DataFrame(resources).to_csv(output / 'runtime.csv', index=False)
    pd.DataFrame(history).to_csv(output / 'history_rule.csv', index=False)
    print(f'{len(seen)}/49 runs, {len(metrics)} protocol rows')
    print(summary.round(5).to_string())
    if seen != expected:
        print('Partial report. Finish the matrix for the six paired tests and figure.')
        return
    indexed = primary.set_index(['network','seed','model'])
    contrasts = []
    for metric in ('AUC','AP'):
        for a, b, label in COMPARISONS:
            diffs = [float(indexed.loc[('OTC',s,a),metric]-indexed.loc[('OTC',s,b),metric])
                     for s in OTC_SEEDS]
            contrasts.append(dict(metric=metric, comparison=label, dataset='bitcoinotc',
                                  **paired_stats(diffs), holm_p=None))
    tests = pd.DataFrame(holm_correction(contrasts))
    if reference:
        pd.testing.assert_frame_equal(tests, pd.read_csv(archive / 'otc_paired.csv'), rtol=0, atol=1e-12)
    tests.to_csv(output / 'otc_paired.csv', index=False)
    print(tests[['metric','comparison','mean_diff','holm_p']].round(6).to_string(index=False))
    plot(indexed, output, OTC_SEEDS, ALPHA_SEEDS)
    print('Results written to', output)
