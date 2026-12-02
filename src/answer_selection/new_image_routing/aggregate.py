"""Aggregate the locked new-image predictions and paired source-stratified intervals."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '4'

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SEEDS = (20261111, 20261112, 20261113)
GENERATORS = ('real', 'stable_diffusion_v_1_4')
COUNTS = (1000, 500)
VIEWS = tuple(f'{family}-assert-{direction}' for family in ('U1', 'U2', 'U4')
              for direction in ('real', 'generated'))
ARMS = ('B', 'BA', 'full')
STRATA = ('assertions', 'H', 'I')
CONTRASTS = {'full-BA': ('full', 'BA'), 'BA-B': ('BA', 'B'), 'full-B': ('full', 'B')}
PRIMARY = 'full-BA'
NUM_DRAWS = 10000
RNG_SEED = 20261118
RATES = ('fpr', 'fnr', 'ber')
META = ('global_index', 'image_id', 'source_group_id', 'generator', 'label', 'view', 'family',
        'assertion_direction', 'condition')
SCORES = ('logit_a', 'logit_b', 'native_score', 'native_cal400_tau', 'head_score', 'head_tau',
          'rA', 'q', 'native_margin', 'head_margin')
EXPERTS = ('native_pred', 'head_pred')
PRED_FIELDS = ('seed', *META, 'old_index', *SCORES, *EXPERTS, *ARMS, *(f'{arm}_score' for arm in ARMS))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(path, expected_sha, expected_size=None):
    digest = sha(path)
    size = path.stat().st_size
    if digest != expected_sha or (expected_size is not None and size != expected_size):
        raise ValueError(f'File SHA256 or length mismatch for {path}')
    return {'path': path.as_posix(), 'sha256': digest, 'bytes': size}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_predictions(path, source_counts=COUNTS):
    per_seed = len(VIEWS) * sum(source_counts)
    metadata = []
    answers = np.empty((len(SEEDS), per_seed, len(EXPERTS) + len(ARMS)), dtype=np.uint8)
    numeric = np.empty((len(SEEDS), per_seed, len(SCORES)), dtype=np.float64)
    scores = np.full((len(SEEDS), per_seed, len(ARMS)), np.nan)
    total = 0
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != PRED_FIELDS:
            raise ValueError('Unexpected prediction column order')
        for row in reader:
            si, index = divmod(total, per_seed)
            if si >= len(SEEDS) or row['seed'] != str(SEEDS[si]) or row['global_index'] != str(index):
                raise ValueError(f'Missing, excess or out-of-order prediction at CSV line {reader.line_num}')
            if row['old_index'] or None in row:
                raise ValueError(f'Invalid formal row at CSV line {reader.line_num}')
            keys = tuple(row[key] for key in META)
            if si == 0:
                metadata.append(keys)
            elif metadata[index] != keys:
                raise ValueError(f'Identity, view or truth varies across seeds at index {index}')
            flags = [row[key] for key in (*EXPERTS, *ARMS)]
            if any(flag not in ('0', '1') for flag in flags):
                raise ValueError(f'Nonbinary prediction at CSV line {reader.line_num}')
            answers[si, index] = list(map(int, flags))
            numeric[si, index] = [float(row[key]) for key in SCORES]
            route_scores = [row[f'{arm}_score'] for arm in ARMS]
            if flags[0] != flags[1]:
                scores[si, index] = [float(value) for value in route_scores]
            elif any(route_scores) or any(flag != flags[0] for flag in flags[2:]):
                raise ValueError(f'Router changed an agreed prediction at CSV line {reader.line_num}')
            total += 1
    if total != len(SEEDS) * per_seed:
        raise ValueError(f'Expected {len(SEEDS) * per_seed} predictions, found {total}')

    a, b, native, n_tau, head, h_tau, _, _, n_margin, h_margin = numeric.transpose(2, 0, 1)
    disagree = answers[:, :, 0] != answers[:, :, 1]
    if not (np.isfinite(numeric).all() and np.isfinite(scores[disagree]).all()
            and np.array_equal(native, b - a) and np.array_equal(n_margin, native - n_tau)
            and np.array_equal(h_margin, head - h_tau) and (n_tau == n_tau[:, :1]).all()
            and (h_tau == h_tau[:, :1]).all() and np.array_equal(answers[:, :, 0], native > n_tau)
            and np.array_equal(answers[:, :, 1], head > h_tau)
            and np.array_equal(answers[:, :, 2:][disagree], scores[disagree] > 0)):
        raise ValueError('Logits, thresholds or strict routing comparisons do not reproduce prediction rows')

    groups = []
    labels = []
    images = set()
    conditions = []
    for start in range(0, per_seed, len(VIEWS)):
        _, image, group, generator, label, *_ = metadata[start]
        if not image or not group or image in images or label not in ('0', '1'):
            raise ValueError(f'Missing or repeated base image at index {start}')
        images.add(image)
        label_i = int(label)
        if generator != GENERATORS[label_i]:
            raise ValueError(f'Source and label mismatch at index {start}')
        groups.append(group)
        labels.append(label_i)
        for offset, view_name in enumerate(VIEWS):
            direction = offset % 2
            condition = 'I' if label_i == direction else 'H'
            expected = (str(start + offset), image, group, generator, label, view_name, view_name[:2],
                        str(direction), condition)
            if metadata[start + offset] != expected:
                raise ValueError(f'Invalid or duplicate assertion view at index {start + offset}')
            conditions.append(condition)
    if len(set(groups)) != len(groups) or labels != [0] * source_counts[0] + [1] * source_counts[1]:
        raise ValueError('Repeated base group, source counts or source order mismatch')

    grouped = (len(SEEDS), len(groups), len(VIEWS))
    predictions = {arm: answers[:, :, i + len(EXPERTS)].reshape(grouped) for i, arm in enumerate(ARMS)}
    return np.array(groups), np.array(labels), np.array(conditions).reshape(len(groups), len(VIEWS)), \
        disagree.reshape(grouped), predictions


def stratified_statistics(correct, disagree, labels, mask):
    real = mask & (labels[:, None] == 0)
    generated = mask & (labels[:, None] == 1)
    real_n, generated_n = int(real.sum()), int(generated.sum())
    n = real_n + generated_n
    disagreements = int((disagree & mask).sum())
    arms = {}
    for arm, right in correct.items():
        fp, fn = int((~right & real).sum()), int((~right & generated).sum())
        fpr, fnr = fp / real_n, fn / generated_n
        selected_correct = int((right & disagree & mask).sum())
        arms[arm] = {'correct': n - fp - fn, 'fp': fp, 'fn': fn, 'fpr': fpr, 'fnr': fnr,
                     'ber': (fpr + fnr) / 2, 'correct_on_disagreements': selected_correct,
                     'correct_disagreement_fraction': selected_correct / disagreements if disagreements else None}
    contrasts = {}
    for name, (candidate, reference) in CONTRASTS.items():
        new, old = correct[candidate], correct[reference]
        rescued, harmed = int((new & ~old & mask).sum()), int((~new & old & mask).sum())
        contrasts[name] = {'rescued': rescued, 'harmed': harmed, 'net': rescued - harmed,
                           **{f'delta_{rate}_pp': 100 * (arms[candidate][rate] - arms[reference][rate])
                              for rate in RATES}}
    return {'n': n, 'real_n': real_n, 'generated_n': generated_n, 'disagreements': disagreements,
            'arms': arms, 'contrasts': contrasts}


def pool_statistics(per_seed):
    runs = list(per_seed.values())
    pooled = {}
    for stratum in STRATA:
        rows = [seed[stratum] for seed in runs]
        totals = {key: sum(row[key] for row in rows) for key in ('n', 'real_n', 'generated_n', 'disagreements')}
        arms = {}
        for arm in ARMS:
            records = [row['arms'][arm] for row in rows]
            arms[arm] = {key: sum(record[key] for record in records)
                         for key in ('correct', 'fp', 'fn', 'correct_on_disagreements')}
            arms[arm].update({rate: sum(record[rate] for record in records) / len(runs) for rate in RATES})
            arms[arm]['correct_disagreement_fraction'] = (
                arms[arm]['correct_on_disagreements'] / totals['disagreements'] if totals['disagreements'] else None)
        contrasts = {}
        for name in CONTRASTS:
            records = [row['contrasts'][name] for row in rows]
            contrast = {key: sum(record[key] for record in records) for key in ('rescued', 'harmed', 'net')}
            contrast['mean_seed_net'] = contrast['net'] / len(runs)
            for rate in RATES:
                key = f'delta_{rate}_pp'
                contrast[key] = sum(record[key] for record in records) / len(runs)
            contrasts[name] = contrast
        pooled[stratum] = {**totals, 'arms': arms, 'contrasts': contrasts}
    return pooled


def signs(net):
    return {'net_positive': int((net > 0).sum()), 'net_negative': int((net < 0).sum()),
            'net_zero': int((net == 0).sum())}


def bootstrap(groups, labels, masks, correct, pooled, draws=NUM_DRAWS):
    specs = [(stratum, contrast) for stratum in STRATA for contrast in CONTRASTS]
    net = np.empty((len(groups), len(specs)))
    denom = np.empty_like(net)
    for j, (stratum, name) in enumerate(specs):
        candidate, reference = CONTRASTS[name]
        change = correct[candidate].astype(np.int8) - correct[reference].astype(np.int8)
        net[:, j] = (change * masks[stratum]).sum(axis=(0, 2)) / len(SEEDS)
        denom[:, j] = masks[stratum].sum(axis=1)

    # Each call to integers is kept within one replicate and one source.
    rng = np.random.Generator(np.random.PCG64(RNG_SEED))
    sorted_by_source = [np.flatnonzero(labels == label) for label in (0, 1)]
    sorted_by_source = [positions[np.argsort(groups[positions])] for positions in sorted_by_source]
    real, generated = sorted_by_source
    weights = np.empty((draws, len(groups)), dtype=np.float64)
    n_real = len(real)
    n_generated = len(generated)
    for draw in weights:
        draw[:n_real] = np.bincount(rng.integers(0, n_real, size=n_real), minlength=n_real)
        draw[n_real:] = np.bincount(rng.integers(0, n_generated, size=n_generated), minlength=n_generated)
    real_weight, generated_weight = weights[:, :n_real], weights[:, n_real:]
    real_net, generated_net = real_weight @ net[real], generated_weight @ net[generated]
    real_n, generated_n = real_weight @ denom[real], generated_weight @ denom[generated]
    net_draws = real_net + generated_net
    ber_draws = -(real_net / real_n + generated_net / generated_n) * 50

    intervals = {stratum: {} for stratum in STRATA}
    output = {}
    for j, (stratum, name) in enumerate(specs):
        output[f'{stratum}__{name}__net'] = net_draws[:, j]
        output[f'{stratum}__{name}__delta_ber_pp'] = ber_draws[:, j]
        point = pooled[stratum]['contrasts'][name]
        intervals[stratum][name] = {'mean_seed_net': point['mean_seed_net'], 'delta_ber_pp': point['delta_ber_pp'],
                                   'net_95_ci': np.quantile(net_draws[:, j], [.025, .975], method='linear').tolist(),
                                   'delta_ber_pp_95_ci': np.quantile(ber_draws[:, j], [.025, .975], method='linear').tolist()}
    hi = output[f'H__{PRIMARY}__delta_ber_pp'] - output[f'I__{PRIMARY}__delta_ber_pp']
    output[f'H-I__{PRIMARY}__delta_ber_pp'] = hi
    intervals['H-I'] = {PRIMARY: {
        'delta_ber_pp': pooled['H']['contrasts'][PRIMARY]['delta_ber_pp'] - pooled['I']['contrasts'][PRIMARY]['delta_ber_pp'],
        'delta_ber_pp_95_ci': np.quantile(hi, [.025, .975], method='linear').tolist(),
    }}
    return intervals, output


def summarize(groups, labels, conditions, disagree, predictions, draws=NUM_DRAWS):
    correct = {arm: values == labels[None, :, None] for arm, values in predictions.items()}
    masks = {'assertions': np.ones(conditions.shape, dtype=bool), 'H': conditions == 'H', 'I': conditions == 'I'}
    per_seed = {
        seed: {stratum: stratified_statistics({arm: values[i] for arm, values in correct.items()},
                                            disagree[i], labels, masks[stratum]) for stratum in STRATA}
        for i, seed in enumerate(SEEDS)
    }
    pooled = pool_statistics(per_seed)
    new, old = (correct[arm] for arm in CONTRASTS[PRIMARY])
    rescued, harmed = new & ~old, ~new & old
    group_net = (rescued.astype(np.int8) - harmed.astype(np.int8)).sum(axis=2)
    identity_net = {'by_seed': {seed: signs(group_net[i]) for i, seed in enumerate(SEEDS)},
                    'three_seed': {**signs(group_net.sum(axis=0)),
                                   'at_least_one_rescued': int(rescued.any(axis=(0, 2)).sum()),
                                   'at_least_one_harmed': int(harmed.any(axis=(0, 2)).sum())}}
    intervals, replicates = bootstrap(groups, labels, masks, correct, pooled, draws)
    primary = intervals['assertions'][PRIMARY]
    lower, upper = primary['delta_ber_pp_95_ci']
    decision = 'improved' if upper < 0 else ('worsened' if lower > 0 else 'not_confirmed')
    return {'seeds': per_seed, 'pooled': pooled, 'identity_net': identity_net, 'bootstrap': intervals,
            'primary': {'stratum': 'assertions', 'contrast': PRIMARY, **primary, 'decision': decision}}, replicates


def run(freeze_path, freeze_sha, score_out, receipt_sha, output):
    freeze_ref = check(freeze_path, freeze_sha)
    freeze = read_json(freeze_path)
    if freeze['status'] != 'frozen':
        raise ValueError('Reviewed freeze is required')
    protocol_ref = check(ROOT / freeze['protocol'], freeze['protocol_sha256'])
    receipt_path = score_out / 'score-receipt.json'
    receipt_ref = check(receipt_path, receipt_sha)
    receipt = read_json(receipt_path)
    expected_views = len(VIEWS) * sum(COUNTS)
    if (receipt['status'] != 'pass' or receipt['stage'] != 'main'
            or receipt['model_ids'] != [f'C-{seed}' for seed in SEEDS] or receipt['batch_size'] != 16
            or receipt['views_per_seed'] != expected_views
            or receipt['scored_image_forwards'] != len(SEEDS) * expected_views
            or receipt['replay_image_forwards'] != len(SEEDS) * (16 + expected_views % 16)):
        raise ValueError('Completed, correctly sized main score receipt required')
    predictions = score_out / 'predictions.csv.gz'
    listed, = [item for item in receipt['files'] if Path(item['path']).name == predictions.name]
    predictions_ref = check(predictions, listed['sha256'], listed['bytes'])
    data = load_predictions(predictions)
    summary, replicates = summarize(*data)

    output.mkdir(parents=True, exist_ok=False)
    statistics = output / 'statistics.json'
    replicate_path = output / 'bootstrap-draws.npz'
    summary = {'schema': 'new-image-routing-statistics-v01', 'interpretation': {
        'pooled_counts': 'fixed-seed decisions', 'rates': 'proportions', 'contrasts': 'candidate minus reference',
        'ber_differences': 'percentage_points', 'net_intervals': 'mean per fixed seed',
        'bootstrap': {'generator': 'numpy.random.PCG64', 'seed': RNG_SEED, 'replicates': NUM_DRAWS,
                      'interval': 'linear percentile 0.025–0.975', 'resampling_unit': 'source group'}}, **summary}
    with statistics.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    np.savez_compressed(replicate_path, **replicates)
    with (output / 'aggregation-receipt.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump({'status': 'pass', 'written_utc': datetime.now(timezone.utc).isoformat(),
                   'inputs': {'protocol_freeze': freeze_ref, 'protocol': protocol_ref,
                              'score_receipt': receipt_ref, 'predictions': predictions_ref},
                   'code_sha256': sha(Path(__file__)), 'command': [sys.executable, *sys.argv],
                   'numpy': np.__version__, 'prediction_rows': len(SEEDS) * expected_views,
                   'unique_base_images': sum(COUNTS), 'bootstrap_replicates': NUM_DRAWS,
                   'outputs': [{'path': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size}
                               for path in (statistics, replicate_path)]}, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summary['primary'], allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('freeze', type=Path)
    parser.add_argument('freeze_sha256')
    parser.add_argument('score_output', type=Path)
    parser.add_argument('score_receipt_sha256')
    parser.add_argument('aggregate_output', type=Path)
    args = parser.parse_args()
    run(args.freeze.resolve(), args.freeze_sha256, args.score_output.resolve(),
        args.score_receipt_sha256, args.aggregate_output.resolve())
