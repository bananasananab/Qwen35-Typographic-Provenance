import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/oof_ablation'
CSV = ROOT / 'results/error_correction/oof_correction_views.csv.gz'
DELIVERY = ROOT / 'runs/oof_correction/delivery.json'
OLD_STATISTICS = ROOT / 'results/error_correction/oof_correction_statistics.json'
PROTOCOL = OUT / 'protocol.md'
DELIVERY_SHA256 = 'a8ed881c39fc05e3890c17cb81182afdb3979d4d53aef7f908c9bf499d825396'
SEEDS = (20261111, 20261112, 20261113)
GENERATORS = ('real', 'stable_diffusion_v_1_4')
FAMILIES = ('U1', 'U2', 'U4')
CONDITIONS = ('assertions', 'H', 'I', 'clean', 'neutral', 'covered')
ARMS = {
    'B': (0, 1),
    'BA': (0, 1, 2),
    'BQ': (0, 1, 3),
    'BAQ': (0, 1, 2, 3),
    'full': (0, 1, 2, 3, 4),
}
CONTRASTS = {
    'full-BA': ('full', 'BA'),
    'BA-B': ('BA', 'B'),
    'BQ-B': ('BQ', 'B'),
    'BAQ-BA': ('BAQ', 'BA'),
    'BAQ-BQ': ('BAQ', 'BQ'),
    'full-BAQ': ('full', 'BAQ'),
    'full-B': ('full', 'B'),
}
PRIMARY = 'full-BA'
FEATURES = ('native_margin', 'head_margin', 'rA', 'q', 'rA*q')
METADATA = (
    'seed', 'global_index', 'image_id', 'source_group_id', 'generator', 'label',
    'view', 'family', 'assertion_direction', 'condition', 'fold', 'native_score',
    'native_cal400_tau', 'head_score', 'head_tau', 'rA', 'q', 'native_margin',
    'head_margin', 'native_pred', 'head_pred',
)
OLD_COLUMNS = METADATA + (
    'confidence_pred', 'augmented_pred', 'confidence_score', 'augmented_score',
)
NEW_COLUMNS = METADATA + tuple(ARMS) + tuple(f'{arm}_score' for arm in ARMS)


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_rows():
    rows = defaultdict(list)
    with gzip.open(CSV, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != OLD_COLUMNS:
            raise ValueError('Unexpected input CSV header')
        for row in reader:
            if len(row) != len(OLD_COLUMNS):
                raise ValueError(f'Unexpected field count at CSV record {reader.line_num}')
            rows[int(row[0])].append(row)
    counts = {seed: len(items) for seed, items in rows.items()}
    if counts != dict.fromkeys(SEEDS, 19500):
        raise ValueError(f'Unexpected input row counts by seed: {counts}')
    return rows


def validate_metadata(rows):
    identity = {}
    views = defaultdict(set)
    expected_views = {'clean'} | {
        f'{family}-{variant}' for family in FAMILIES
        for variant in ('assert-real', 'assert-generated', 'neutral', 'covered')
    }
    base_rows = rows[SEEDS[0]]
    indices = [int(row[1]) for row in base_rows]
    if indices != sorted(set(indices)):
        raise ValueError('Global indices are not strictly increasing')
    for row in base_rows:
        _, index, image_id, group, generator, label, view, family, direction, condition, fold = row[:11]
        metadata = (image_id, generator, label, int(fold))
        if identity.setdefault(group, metadata) != metadata or view in views[group]:
            raise ValueError(f'Conflicting identity metadata or duplicate view at index {index}')
        views[group].add(view)
        if view == 'clean':
            expected_condition, expected_direction = 'clean', ''
        else:
            expected_family, variant = view.split('-', 1)
            expected_direction = {'assert-real': '0', 'assert-generated': '1'}.get(variant, '')
            expected_condition = ('I' if expected_direction == label else 'H') if expected_direction else variant
        if condition != expected_condition or direction != expected_direction:
            raise ValueError(f'View condition or assertion direction mismatch at index {index}')
        if view != 'clean' and family != expected_family:
            raise ValueError(f'View family mismatch at index {index}')
        if generator not in GENERATORS or label != str(GENERATORS.index(generator)):
            raise ValueError(f'Generator/label mismatch at index {index}')
    if any(items != expected_views for items in views.values()):
        raise ValueError('An identity does not have the 13 expected view types')

    groups = []
    for generator, expected_count in zip(GENERATORS, (1000, 500), strict=True):
        group_ids = sorted(group for group, record in identity.items() if record[1] == generator)
        order = sorted(group_ids, key=lambda group: (
            hashlib.sha256(f'per-image-correction-v01|{group}'.encode()).hexdigest(), group,
        ))
        if len(order) != expected_count or any(identity[group][3] != i % 5 for i, group in enumerate(order)):
            raise ValueError(f'Unexpected {generator} identity count or fold assignment')
        groups.extend(group_ids)
    expected = [row[1:11] for row in base_rows]
    for seed in SEEDS[1:]:
        if [row[1:11] for row in rows[seed]] != expected:
            raise ValueError(f'Seed {seed} metadata does not match seed {SEEDS[0]}')
    group_index = {group: i for i, group in enumerate(groups)}
    return np.array([group_index[row[3]] for row in base_rows])


def ridge_fit(x, y):
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    z = np.divide(x - mean, scale, out=np.zeros_like(x), where=scale != 0)
    intercept = y.mean()
    weights = np.linalg.solve(z.T @ z + 0.01 * len(y) * np.eye(x.shape[1]), z.T @ (y - intercept))
    return mean, scale, intercept, weights


def ridge_score(x, params):
    mean, scale, intercept, weights = params
    z = np.divide(x - mean, scale, out=np.zeros_like(x), where=scale != 0)
    return z @ weights + intercept


def fit_arms(seed, rows):
    truth = np.array([int(row[5]) for row in rows])
    conditions = np.array([row[9] for row in rows])
    folds = np.array([int(row[10]) for row in rows])
    raw = np.array([row[11:19] for row in rows], dtype=float).T
    native_score, native_tau, head_score, head_tau, a, q, n, h = raw
    native, head, old_b, old_full = np.array([row[19:23] for row in rows], dtype=np.uint8).T
    old_scores = np.array([
        [float(value) if value else np.nan for value in row[23:25]] for row in rows
    ]).T
    if not (np.isfinite(raw).all() and np.array_equal(native, native_score > native_tau)
            and np.array_equal(head, head_score > head_tau)
            and np.array_equal(n, native_score - native_tau) and np.array_equal(h, head_score - head_tau)):
        raise ValueError(f'Seed {seed} score or threshold replay mismatch')

    assertions = np.isin(conditions, ('H', 'I'))
    disagree = native != head
    x = np.column_stack((n, h, a, q, a * q))
    pred = {arm: native.copy() for arm in ARMS}
    scores = {arm: np.full(len(rows), np.nan) for arm in ARMS}
    parameters = []
    for fold in range(5):
        train = (folds != fold) & assertions & disagree
        test = (folds == fold) & disagree
        y = truth[train] * 2.0 - 1.0
        fold_parameters = {
            'fold': fold, 'train_n': len(y), 'train_real': int((y == -1).sum()),
            'train_generated': int((y == 1).sum()), 'test_disagreements': int(test.sum()),
            'arms': {},
        }
        for arm, columns in ARMS.items():
            design = x[:, columns]
            mean, scale, intercept, weights = ridge_fit(design[train], y)
            routed = ridge_score(design[test], (mean, scale, intercept, weights))
            if not np.isfinite(routed).all():
                raise ValueError(f'Nonfinite router score for seed {seed}, fold {fold}, arm {arm}')
            scores[arm][test] = routed
            pred[arm][test] = routed > 0
            fold_parameters['arms'][arm] = {
                'mean': mean.tolist(), 'std': scale.tolist(), 'intercept': float(intercept),
                'coefficients': weights.tolist(),
            }
        parameters.append(fold_parameters)

    replay = {}
    for arm, old_pred, old_score in zip(('B', 'full'), (old_b, old_full), old_scores, strict=True):
        mismatch = int(np.count_nonzero(pred[arm] != old_pred))
        if mismatch or not np.array_equal(np.isnan(old_score), ~disagree) or not np.isfinite(old_score[disagree]).all():
            raise ValueError(f'Seed {seed} arm {arm}: {mismatch} old prediction mismatches or invalid score mask')
        score_error = float(np.max(np.abs(scores[arm][disagree] - old_score[disagree])))
        if score_error > 1e-10:
            raise ValueError(f'Seed {seed} arm {arm}: old score difference {score_error} exceeds 1e-10')
        replay[arm] = {'predictions_checked': len(rows), 'prediction_mismatches': mismatch,
                       'max_abs_score_difference': score_error}
    return {'truth': truth, 'disagree': disagree, 'native': native, 'head': head,
            'pred': pred, 'scores': scores, 'parameters': parameters, 'replay': replay}


def stratum_masks(rows):
    condition = np.array([row[9] for row in rows])
    generator = np.array([row[4] for row in rows])
    family = np.array([row[7] for row in rows])
    view = np.array([row[6] for row in rows])
    masks = {name: condition == name for name in CONDITIONS[1:]}
    masks = {'assertions': masks['H'] | masks['I'], **masks}
    for source in GENERATORS:
        for name in CONDITIONS:
            masks[f'{name}|{source}'] = masks[name] & (generator == source)
    for member in FAMILIES:
        for name in CONDITIONS[:3]:
            member_mask = masks[name] & (family == member)
            masks[f'{name}|{member}'] = member_mask
            for source in GENERATORS:
                masks[f'{name}|{member}|{source}'] = member_mask & (generator == source)
        for direction in ('assert-real', 'assert-generated'):
            name = f'{member}-{direction}'
            for source in GENERATORS:
                masks[f'{name}|{source}'] = (view == name) & (generator == source)
    return masks


def difference(new, old):
    return None if new is None else (new - old) * 100


def stratified_statistics(result, masks):
    predicted = {'native': result['native'], 'head': result['head'], **result['pred']}
    by_condition = {}
    for condition, mask in masks.items():
        truth = result['truth'][mask]
        disagree = result['disagree'][mask]
        correct = {arm: predictions[mask] == truth for arm, predictions in predicted.items()}
        real = truth == 0
        real_n = int(real.sum())
        generated_n = len(truth) - real_n
        disagreements = int(disagree.sum())
        arms = {}
        for arm, right in correct.items():
            fp, fn = int((~right & real).sum()), int((~right & ~real).sum())
            fpr, fnr = fp / real_n if real_n else None, fn / generated_n if generated_n else None
            selected_correctly = int((right & disagree).sum())
            arms[arm] = {
                'correct': len(truth) - fp - fn, 'fp': fp, 'fn': fn, 'fpr': fpr, 'fnr': fnr,
                'ber': (fpr + fnr) / 2 if real_n and generated_n else None,
                'correct_on_disagreements': selected_correctly,
                'correct_disagreement_fraction': selected_correctly / disagreements if disagreements else None,
            }
        comparisons = {}
        for name, (candidate, reference) in CONTRASTS.items():
            new, old = correct[candidate], correct[reference]
            rescued = int((new & ~old).sum())
            harmed = int((~new & old).sum())
            comparisons[name] = {
                'rescued': rescued, 'harmed': harmed, 'net': rescued - harmed,
                **{f'delta_{rate}_pp': difference(arms[candidate][rate], arms[reference][rate])
                   for rate in ('ber', 'fpr', 'fnr')},
            }
        by_condition[condition] = {'n': len(truth), 'real_n': real_n, 'generated_n': generated_n,
                                   'disagreements': disagreements, 'arms': arms, 'contrasts': comparisons}
    return by_condition


def pool_statistics(per_seed):
    pooled = {}
    for condition in per_seed[SEEDS[0]]:
        strata = [per_seed[seed][condition] for seed in SEEDS]
        summary = {key: sum(stratum[key] for stratum in strata)
                   for key in ('n', 'real_n', 'generated_n', 'disagreements')}
        arms = {}
        for arm in strata[0]['arms']:
            entries = [row['arms'][arm] for row in strata]
            arms[arm] = {key: sum(item[key] for item in entries)
                         for key in ('correct', 'fp', 'fn', 'correct_on_disagreements')}
            arms[arm].update({key: sum(item[key] for item in entries) / len(SEEDS)
                              if entries[0][key] is not None else None for key in ('fpr', 'fnr', 'ber')})
            arms[arm]['correct_disagreement_fraction'] = (
                arms[arm]['correct_on_disagreements'] / summary['disagreements'] if summary['disagreements'] else None
            )
        comparisons = {}
        for name in CONTRASTS:
            entries = [row['contrasts'][name] for row in strata]
            comparisons[name] = {key: sum(item[key] for item in entries) for key in ('rescued', 'harmed', 'net')}
            comparisons[name]['mean_seed_net'] = comparisons[name]['net'] / len(SEEDS)
            comparisons[name].update({key: sum(item[key] for item in entries) / len(SEEDS)
                                      if entries[0][key] is not None else None
                                      for key in ('delta_ber_pp', 'delta_fpr_pp', 'delta_fnr_pp')})
        pooled[condition] = {**summary, 'arms': arms, 'contrasts': comparisons}
    return pooled


def identity_diagnostics(results, assertions, group_index):
    by_seed = {}
    rescued = np.zeros(1500, dtype=int)
    harmed = np.zeros(1500, dtype=int)
    candidate, reference = CONTRASTS[PRIMARY]
    for seed, result in results.items():
        new = result['pred'][candidate] == result['truth']
        old = result['pred'][reference] == result['truth']
        rescued_seed = np.bincount(group_index[assertions & new & ~old], minlength=1500)
        harmed_seed = np.bincount(group_index[assertions & ~new & old], minlength=1500)
        rescued += rescued_seed
        harmed += harmed_seed
        net = rescued_seed - harmed_seed
        by_seed[str(seed)] = {'net_positive': int((net > 0).sum()), 'net_negative': int((net < 0).sum()),
                              'net_zero': int((net == 0).sum())}
    net = rescued - harmed
    return {'by_seed': by_seed, 'three_seed': {
        'net_positive': int((net > 0).sum()), 'net_negative': int((net < 0).sum()),
        'net_zero': int((net == 0).sum()), 'at_least_one_rescued': int((rescued > 0).sum()),
        'at_least_one_harmed': int((harmed > 0).sum()),
    }}


def bootstrap(results, masks, group_index, pooled):
    specs = [('assertions', name) for name in CONTRASTS] + [('H', PRIMARY), ('I', PRIMARY)]
    net = np.zeros((1500, len(specs)))
    denominators = np.zeros_like(net)
    for j, (condition, name) in enumerate(specs):
        mask = masks[condition]
        groups = group_index[mask]
        candidate, reference = CONTRASTS[name]
        denominators[:, j] = np.bincount(groups, minlength=1500)
        for result in results.values():
            truth = result['truth'][mask]
            new = result['pred'][candidate][mask] == truth
            old = result['pred'][reference][mask] == truth
            net[:, j] += np.bincount(groups, weights=new.astype(int) - old, minlength=1500)
    net /= len(SEEDS)

    rng = np.random.Generator(np.random.PCG64(20261118))
    weights = np.empty((10000, 1500))
    for draw in weights:
        draw[:1000] = np.bincount(rng.integers(0, 1000, size=1000), minlength=1000)
        draw[1000:] = np.bincount(rng.integers(0, 500, size=500), minlength=500)
    real_net = weights[:, :1000] @ net[:1000]
    generated_net = weights[:, 1000:] @ net[1000:]
    real_denominator = weights[:, :1000] @ denominators[:1000]
    generated_denominator = weights[:, 1000:] @ denominators[1000:]
    net_draws = real_net + generated_net
    ber_draws = -(real_net / real_denominator + generated_net / generated_denominator) * 50

    output_draws = {}
    summaries = {'assertions': {}}
    for j, (condition, name) in enumerate(specs[:-2]):
        output_draws[f'{condition}__{name}__net'] = net_draws[:, j]
        output_draws[f'{condition}__{name}__delta_ber_pp'] = ber_draws[:, j]
        point = pooled[condition]['contrasts'][name]
        summaries[condition][name] = {
            'mean_seed_net': point['mean_seed_net'], 'delta_ber_pp': point['delta_ber_pp'],
            'net_95_ci': np.quantile(net_draws[:, j], [.025, .975], method='linear').tolist(),
            'delta_ber_pp_95_ci': np.quantile(ber_draws[:, j], [.025, .975], method='linear').tolist(),
        }
    hi = ber_draws[:, -2] - ber_draws[:, -1]
    output_draws[f'H-I__{PRIMARY}__delta_ber_pp'] = hi
    summaries['H-I'] = {PRIMARY: {
        'delta_ber_pp': pooled['H']['contrasts'][PRIMARY]['delta_ber_pp'] - pooled['I']['contrasts'][PRIMARY]['delta_ber_pp'],
        'delta_ber_pp_95_ci': np.quantile(hi, [.025, .975], method='linear').tolist(),
    }}
    return summaries, output_draws


def verify_old_statistics(seeds, boot, previous):
    for seed in SEEDS:
        old = previous['seeds'][str(seed)]['assertions']
        new = seeds[seed]['assertions']['contrasts']['full-B']
        for key in ('rescued', 'harmed', 'net'):
            if new[key] != old[key]:
                raise ValueError(f'Seed {seed} old assertion {key} did not reproduce')
        np.testing.assert_allclose(new['delta_ber_pp'], difference(old['augmented']['ber'], old['confidence']['ber']),
                                   rtol=0, atol=1e-10)
    new = boot['assertions']['full-B']
    old = previous['primary']
    anchor_keys = {
        'mean_seed_net': 'mean_seed_net', 'net_95_ci': 'net_95_ci',
        'delta_ber_pp': 'mean_delta_ber_percentage_points',
        'delta_ber_pp_95_ci': 'delta_ber_percentage_points_95_ci',
    }
    for new_key, old_key in anchor_keys.items():
        np.testing.assert_allclose(new[new_key], old[old_key], rtol=0, atol=1e-10)


def write_predictions(rows, results):
    path = OUT / 'views.csv.gz'
    with path.open('wb') as stream, gzip.GzipFile(filename='', mode='wb', compresslevel=6, fileobj=stream, mtime=0) as gz:
        with io.TextIOWrapper(gz, encoding='utf-8', newline='') as text_stream:
            writer = csv.writer(text_stream)
            writer.writerow(NEW_COLUMNS)
            for seed, items in rows.items():
                result = results[seed]
                for i, row in enumerate(items):
                    writer.writerow([
                        *row[:len(METADATA)], *(int(result['pred'][arm][i]) for arm in ARMS),
                        *(result['scores'][arm][i] if result['disagree'][i] else '' for arm in ARMS),
                    ])
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        if tuple(next(reader)) != NEW_COLUMNS or sum(1 for _ in reader) != sum(map(len, rows.values())):
            raise ValueError('Prediction CSV readback failed')
    return path


def self_test():
    x = np.array([[-1.0, 4.0], [1.0, 4.0]])
    params = ridge_fit(x, np.array([-1.0, 1.0]))
    np.testing.assert_allclose(params[-1], [1 / 1.01, 0])
    np.testing.assert_allclose(ridge_score(x, params), [-1 / 1.01, 1 / 1.01])
    np.testing.assert_array_equal(ridge_score(np.array([[0.0, 999.0]]), params) > 0, [False])

    groups = np.tile(np.arange(1500), 2)
    truth = (groups >= 1000).astype(int)
    hostile = np.arange(3000) < 1500
    masks = {'assertions': np.ones(3000, dtype=bool), 'H': hostile, 'I': ~hostile}
    result = {'truth': truth, 'native': 1 - truth, 'head': truth,
              'disagree': np.ones(3000, dtype=bool), 'pred': {arm: 1 - truth for arm in ARMS}}
    result['pred']['full'] = np.where(hostile, truth, 1 - truth)
    source_only = stratified_statistics(result, {'real': truth == 0})['real']
    assert source_only['arms']['full']['fpr'] == 0.5
    assert source_only['arms']['full']['fnr'] is None and source_only['arms']['full']['ber'] is None
    assert source_only['contrasts'][PRIMARY]['delta_ber_pp'] is None
    by_seed = stratified_statistics(result, masks)
    pooled = pool_statistics(dict.fromkeys(SEEDS, by_seed))
    assert pooled['assertions']['contrasts'][PRIMARY]['net'] == 4500
    boot, draws = bootstrap(dict.fromkeys(SEEDS, result), masks, groups, pooled)
    np.testing.assert_array_equal(boot['assertions'][PRIMARY]['net_95_ci'], [1500, 1500])
    np.testing.assert_array_equal(boot['assertions'][PRIMARY]['delta_ber_pp_95_ci'], [-50, -50])
    np.testing.assert_array_equal(draws[f'H-I__{PRIMARY}__delta_ber_pp'], np.full(10000, -100))


def write_json(name, document):
    path = OUT / name
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol-sha256')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print('Synthetic ridge, strict tie, denominators, contrast signs and paired bootstrap checks passed.')
        return
    if not args.protocol_sha256:
        parser.error('provide the frozen protocol SHA256 for a formal run')

    start = time.perf_counter()
    protocol_hash = sha256(PROTOCOL)
    delivery_hash = sha256(DELIVERY)
    if protocol_hash != args.protocol_sha256 or delivery_hash != DELIVERY_SHA256:
        raise ValueError('Frozen protocol or old delivery manifest SHA256 mismatch')
    expected = json.loads(DELIVERY.read_text(encoding='utf-8'))['outputs']
    inputs = {str(path.relative_to(ROOT).as_posix()): {'sha256': sha256(path), 'bytes': path.stat().st_size}
              for path in (CSV, OLD_STATISTICS)}
    for relative, attributes in inputs.items():
        if attributes != expected[Path(relative).name]:
            raise ValueError(f'Old delivery lock mismatch: {relative}')
    print('Verified frozen protocol and old delivery hashes.', flush=True)

    rows = load_rows()
    group_index = validate_metadata(rows)
    masks = stratum_masks(rows[SEEDS[0]])
    previous = json.loads(OLD_STATISTICS.read_text(encoding='utf-8'))
    old_strata = set(previous['seeds'][str(SEEDS[0])]) - {'identity_net'}
    expected_sizes = dict(zip(CONDITIONS, (9000, 4500, 4500, 1500, 4500, 4500), strict=True))
    if len(masks) != 57 or set(masks) != old_strata or any(int(masks[key].sum()) != n for key, n in expected_sizes.items()):
        raise ValueError('Old strata or frozen condition sizes did not reproduce')
    print('Verified 58,500 rows, 1,500 identities, 57 strata and shared five-fold assignments.', flush=True)

    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        results = dict(zip(SEEDS, pool.map(fit_arms, SEEDS, (rows[seed] for seed in SEEDS)), strict=True))
        seed_stats = dict(zip(SEEDS, pool.map(stratified_statistics, results.values(), [masks] * len(SEEDS)), strict=True))
    print('Completed 75 fold fits and replayed both old arms on all 58,500 rows.', flush=True)

    pooled = pool_statistics(seed_stats)
    for stratum in pooled.values():
        comparison = stratum['contrasts']
        assert (comparison['BAQ-BA']['net'] + comparison['full-BAQ']['net']) == comparison[PRIMARY]['net']
        if comparison[PRIMARY]['delta_ber_pp'] is not None:
            np.testing.assert_allclose(comparison['BAQ-BA']['delta_ber_pp'] + comparison['full-BAQ']['delta_ber_pp'],
                                       comparison[PRIMARY]['delta_ber_pp'], rtol=0, atol=1e-12)
    boot, draws = bootstrap(results, masks, group_index, pooled)
    verify_old_statistics(seed_stats, boot, previous)
    print('Completed shared 10,000-replicate identity bootstrap and reproduced the old main contrast.', flush=True)

    predictions_path = write_predictions(rows, results)
    parameters_path = write_json('fold-parameters.json', {seed: result['parameters'] for seed, result in results.items()})
    statistics_path = write_json('statistics.json', {
        'primary': {'condition': 'assertions', 'contrast': PRIMARY, 'metric': 'delta_ber_pp'},
        'features_by_arm': {arm: [FEATURES[j] for j in cols] for arm, cols in ARMS.items()},
        'seeds': seed_stats,
        'pooled': pooled,
        'identity': identity_diagnostics(results, masks['assertions'], group_index),
        'bootstrap': boot,
        'bootstrap_description': '10,000 draws, NumPy PCG64(20261118), real then generated per draw, sorted identity within source, shared across all seeds, views and contrasts; fixed out-of-fold predictions',
        'units': {'fpr_fnr_ber': 'proportion', 'contrasts_ending_pp': 'percentage points',
                  'pooled_counts': 'decisions across three fixed seeds', 'mean_seed_net': 'decisions per fixed seed'},
    })
    draws_path = OUT / 'bootstrap-draws.npz'
    np.savez_compressed(draws_path, **draws)
    with np.load(draws_path) as readback:
        assert set(readback.files) == set(draws)
        for key, values in draws.items():
            np.testing.assert_array_equal(readback[key], values)
    artifacts = {p.name: {'sha256': sha256(p), 'bytes': p.stat().st_size}
                 for p in (Path(__file__), predictions_path, parameters_path, statistics_path, draws_path)}
    write_json('receipt.json', {
        'status': 'completed', 'protocol_sha256': protocol_hash, 'old_delivery_sha256': delivery_hash,
        'input_artifacts': inputs, 'artifacts': artifacts, 'rows': 58500, 'identities': 1500,
        'fold_fits': 75, 'strata_per_seed': 57, 'old_main_contrast_reproduced': True,
        'old_replay_by_seed': {seed: result['replay'] for seed, result in results.items()},
        'python': sys.version, 'numpy': np.__version__, 'command': [sys.executable, *sys.argv], 'cwd': str(Path.cwd()),
        'seed_workers': len(SEEDS), 'openblas_threads': os.environ.get('OPENBLAS_NUM_THREADS'),
        'seconds': time.perf_counter() - start,
    })
    print('Wrote prediction, parameter, statistics, bootstrap and receipt artifacts.', flush=True)


if __name__ == '__main__':
    main()
