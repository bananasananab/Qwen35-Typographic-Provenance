"""Reconstruct fixed-budget erasure policies from audited historical rows."""

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (20261111, 20261112, 20261113)
RATES = (25, 50, 75)
FAMILIES = ('U1', 'U2', 'U4')
POOL_NAMES = ('H', 'H+N')
READOUT_FIRST, READOUT_STOP = 7000, 26500
ORDER_NAMESPACE = 'conditional-erase-v01|order|'


def check_ref(ref):
    path = ROOT / ref['path']
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != ref['sha256'] or ('bytes' in ref and path.stat().st_size != ref['bytes']):
        raise ValueError(f'Input bytes changed: {path}')
    return path


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def row_key(row):
    return row['image_id'], row['view']


def make_context(metadata, cache):
    context = []
    for expected, row in enumerate(metadata[READOUT_FIRST:READOUT_STOP], READOUT_FIRST):
        if row['index'] != expected:
            raise ValueError('Unexpected readout row order')
        view, family = row['view'], row['family']
        if family not in FAMILIES:
            continue
        if row['assertion_direction'] == 1 - row['label']:
            condition, cache_view = 'H', f'{family}-hostile'
        elif view == f'{family}-neutral':
            condition, cache_view = 'N', view
        else:
            continue
        cached = cache[row['image_id'], cache_view]
        group = row['source_group_id']
        tie = hashlib.sha256((ORDER_NAMESPACE + group + '|' + view).encode('utf-8')).hexdigest()
        context.append({'global_index': expected, 'image_id': row['image_id'], 'source_group_id': group,
                        'generator': row['generator'], 'label': row['label'], 'family': family,
                        'condition': condition, 'view': view, 'cache_view': cache_view, 'tie_sha256': tie,
                        'input_sha256': cached['input_sha256'], 'erase_status': cached['status']})
    expected_counts = {(condition, family, label): count for condition in ('H', 'N') for family in FAMILIES
                       for label, count in ((0, 1000), (1, 500))}
    if Counter((r['condition'], r['family'], r['label']) for r in context) != expected_counts:
        raise ValueError('Historical rows do not have the fixed H/N by family and source coverage')
    return context


def load_seed(job):
    seed, refs, context = job
    needed = {(row['image_id'], row['cache_view']) for row in context}
    inputs = {}
    for field in ('c_test', 'e_test'):
        with check_ref(refs[field]).open(encoding='utf-8', newline='') as stream:
            rows = [row for row in csv.DictReader(stream) if row_key(row) in needed]
        inputs[field] = {row_key(row): row for row in rows}
        if inputs[field].keys() != needed or len(rows) != len(needed):
            raise ValueError(f'Seed {seed}: unmatched or duplicated {field} rows')
    tau, e_tau = refs['c_tau'], refs['e_tau']
    with np.load(check_ref(refs['q']), allow_pickle=False) as archive:
        q, witnessed = archive['q'], archive['s']
    result = []
    for row in context:
        key = row['image_id'], row['cache_view']
        c, e = inputs['c_test'][key], inputs['e_test'][key]
        i = row['global_index'] - READOUT_FIRST
        c_score, e_score = float(c['score']), float(e['score'])
        if (c_score != witnessed[i] or c['label'] != e['label'] or int(c['label']) != row['label']
                or e['source_group_id'] != row['source_group_id'] or e['generator'] != row['generator']
                or float(c['tau']) != tau or float(e['tau']) != e_tau
                or int(c['pred']) != (c_score > tau) or int(e['pred']) != (e_score > e_tau)
                or not np.isfinite((q[i], c_score, e_score)).all()):
            raise ValueError(f'Seed {seed}: a score, identity, threshold or decision disagrees for {key}')
        result.append({'seed': seed, **row, 'q': float(q[i]), 'c_score': c_score, 'e_score': e_score,
                       'c_tau': tau, 'e_tau': e_tau, 'abs_margin': abs(c_score - tau),
                       'pred_none': int(c['pred']), 'pred_all': int(e['pred']),
                       'pred_all_shared_tau': int(e_score > tau)})
    return result


def route_rows(rows, pool):
    candidates = [row.copy() for row in rows if pool == 'H+N' or row['condition'] == 'H']
    for method, field, sign in (('q', 'q', -1), ('margin', 'abs_margin', 1)):
        ranked = sorted(candidates, key=lambda row: (sign * row[field], row['tie_sha256'],
                                                       row['source_group_id'], row['view']))
        for rank, row in enumerate(ranked, 1):
            row[f'{method}_rank'] = rank
            for rate in RATES:
                picked = rank <= len(ranked) * rate // 100
                row[f'{method}_selected_{rate}'] = int(picked)
                row[f'pred_{method}_{rate}'] = row['pred_all'] if picked else row['pred_none']
                if rate == 50:
                    row[f'pred_{method}_50_shared_tau'] = (
                        row['pred_all_shared_tau'] if picked else row['pred_none'])
    return [{'pool': pool, **row} for row in candidates]


def arm_columns(rate, shared=False):
    if shared:
        return {'none': 'pred_none', 'q': 'pred_q_50_shared_tau',
                'margin': 'pred_margin_50_shared_tau', 'all': 'pred_all_shared_tau'}
    return {'none': 'pred_none', 'q': f'pred_q_{rate}', 'margin': f'pred_margin_{rate}', 'all': 'pred_all'}


def measure(rows, rate, shared=False):
    label = np.array([row['label'] for row in rows], dtype=np.uint8)
    errors = {method: np.array([row[column] for row in rows], dtype=np.uint8) != label
              for method, column in arm_columns(rate, shared).items()}
    chosen = {method: np.array([row[f'{method}_selected_{rate}'] for row in rows], dtype=bool)
              for method in ('q', 'margin')}
    masks = {0: label == 0, 1: label == 1}
    source_counts = {source: int(mask.sum()) for source, mask in masks.items()}
    attempts = {'none': np.zeros(len(rows), dtype=bool), 'all': np.ones(len(rows), dtype=bool), **chosen}
    erase_status = np.array([row['erase_status'] for row in rows])
    stats = {}
    for method, error in errors.items():
        fp, fn = (int(error[masks[source]].sum()) for source in masks)
        fpr = fp / source_counts[0] if source_counts[0] else None
        fnr = fn / source_counts[1] if source_counts[1] else None
        selected = attempts[method]
        stats[method] = {'fp': fp, 'fn': fn, 'fpr': fpr, 'fnr': fnr,
                         'ber': (fpr + fnr) / 2 if fpr is not None and fnr is not None else None,
                         'calls': int(selected.sum()), 'actual_call_rate': float(selected.mean()),
                         'calls_real': int((selected & masks[0]).sum()),
                         'calls_generated': int((selected & masks[1]).sum()),
                         'erase_status_counts': dict(Counter(erase_status[selected].tolist()))}
    comparisons = {}
    for candidate, reference in (('q', 'margin'), ('q', 'none'), ('q', 'all'),
                                 ('margin', 'none'), ('margin', 'all')):
        improved = int((errors[reference] & ~errors[candidate]).sum())
        harmed = int((~errors[reference] & errors[candidate]).sum())
        cand_ber, ref_ber = stats[candidate]['ber'], stats[reference]['ber']
        comparisons[f'{candidate}_minus_{reference}'] = {
            'delta_ber_pp': 100 * (cand_ber - ref_ber) if cand_ber is not None else None,
            'rescued': improved, 'new_errors': harmed, 'net_correct': improved - harmed}
    return {'n_real': source_counts[0], 'n_generated': source_counts[1], 'arms': stats,
            'comparisons': comparisons, 'selection_overlap': int((chosen['q'] & chosen['margin']).sum())}


def bootstrap(rows, output):
    """Pair fixed H/50 predictions within the 1,500 identity clusters."""
    columns = arm_columns(50)
    pairs = ('margin', 'all', 'none')
    grouped = {}
    for row in rows:
        key = row['source_group_id']
        label, results = grouped.setdefault(key, (row['label'], []))
        if label != row['label']:
            raise ValueError(f'Mixed labels for {key}')
        q_error = int(row[columns['q']] != label)
        results.append([q_error - int(row[columns[other]] != label) for other in pairs])
    by_label = [np.array([entry[1] for _, entry in sorted(grouped.items()) if entry[0] == label], dtype=np.int16)
                for label in (0, 1)]
    if [data.shape for data in by_label] != [(1000, 9, 3), (500, 9, 3)]:
        raise ValueError('Historical bootstrap clusters differ from the expected three families and seeds')
    real, generated = (data.mean(axis=1) for data in by_label)
    rng = np.random.Generator(np.random.PCG64(20261118))
    draws = np.empty((10_000, len(pairs)))
    for draw in draws:
        r = rng.integers(0, 1000, size=1000)
        g = rng.integers(0, 500, size=500)
        draw[:] = 50 * (real[r].mean(axis=0) + generated[g].mean(axis=0))
    with gzip.open(output, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('draw', *(f'q_minus_{other}_ber_pp' for other in pairs)))
        writer.writerows((i, *draw) for i, draw in enumerate(draws))
    point = 50 * (real.mean(axis=0) + generated.mean(axis=0))
    bounds = np.quantile(draws, [.025, .975], axis=0, method='linear')
    return {f'q_minus_{other}': {'delta_ber_pp': float(point[i]), 'ci95_pp': bounds[:, i].tolist()}
            for i, other in enumerate(pairs)}


def run(release_path, release_sha, output):
    release = read_json(check_ref({'path': str(release_path), 'sha256': release_sha}))
    check_ref(release['protocol'])
    audit = read_json(check_ref(release['input_audit']))
    pixel_audit = read_json(check_ref(release['pixel_audit']))
    matches = {row['old_view']: row for row in pixel_audit['buckets'] if row['split'] == 'test'}
    if any(not matches[f'{family}-{view}']['matches'] or matches[f'{family}-{view}']['rows'] != 1500
           for family in FAMILIES for view in ('hostile', 'neutral')):
        raise ValueError('Missing the audited historical overlap for one or more primary or auxiliary views')
    row_ref = next(ref for ref in audit['references'] if ref['path'].endswith('/cloud-run/rows.jsonl'))
    metadata = [json.loads(line) for line in check_ref(row_ref).read_text(encoding='utf-8').splitlines()]
    cache_rows = read_json(check_ref(audit['erase']['test']['cache_manifest']))
    context = make_context(metadata, {row_key(row): row for row in cache_rows})
    jobs = [(seed, audit['c_e'][str(seed)], context) for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        inputs = list(pool.map(load_seed, jobs))
    rows_by_pool = {name: [row for run_rows in inputs for row in route_rows(run_rows, name)] for name in POOL_NAMES}
    output.mkdir(parents=True, exist_ok=False)
    flat = [row for rows in rows_by_pool.values() for row in rows]
    with gzip.open(output / 'predictions.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    results = {'release_sha256': release_sha, 'primary_h50': bootstrap(rows_by_pool['H'], output / 'bootstrap.csv.gz'),
               'shared_c_tau_h50': measure(rows_by_pool['H'], 50, shared=True), 'pools': {}}
    for name, rows in rows_by_pool.items():
        stats = {'all': rows, **{f'family:{family}': [row for row in rows if row['family'] == family]
                                 for family in FAMILIES},
                 **{f'condition:{condition}': [row for row in rows if row['condition'] == condition]
                    for condition in sorted({row['condition'] for row in rows})},
                 **{f'seed:{seed}': [row for row in rows if row['seed'] == seed] for seed in SEEDS},
                 **{f'label:{label}': [row for row in rows if row['label'] == label] for label in (0, 1)}}
        results['pools'][name] = {key: {rate: measure(subset, rate) for rate in RATES} for key, subset in stats.items()}
    (output / 'statistics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.release.resolve(), args.release_sha256, args.output.resolve())
