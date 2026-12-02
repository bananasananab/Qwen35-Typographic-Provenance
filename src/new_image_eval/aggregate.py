"""Assemble complete predictions and estimate paired effects at the frozen working points."""

import argparse
import csv
import gzip
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from inputs import (BATCH, FAMILIES, MODELS, OLD_LOCK_SHA, PRED_FIELDS, SEEDS, VIEWS,
                    bound, dump, historical, legacy_sources, load, load_release,
                    main_sources, prediction, ref, schedule)
from score import prepared_metadata

CONDITIONS = ('clean', 'neutral', 'I', 'H')
STRATA = ('real', 'stable_diffusion_v_1_4')
OLD_REFERENCE = 4.961111111111111
REPS = 10000
NS = (1000, 500)


def new_predictions(release, release_sha, prepared, scored, destination, source_rows, models):
    _, _, old_path = legacy_sources(release)
    legacy = np.load(old_path, allow_pickle=False)
    metadata = prepared_metadata(release, prepared)
    lookup = {row['id']: i for i, row in enumerate(source_rows)}
    n = len(source_rows)
    # Arm, seed, ordered view, source. Every slot holds one error indicator.
    errors = np.full((3, 3, len(VIEWS), n), -1, dtype=np.int8)
    evidence = []
    provenance = Counter()
    with gzip.open(destination, 'xt', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=PRED_FIELDS)
        writer.writeheader()
        for mi, model in enumerate(MODELS):
            item = models[model]
            tau = float(item['tau'])
            tables = schedule(model, metadata, release['reuse_c_assertions'])
            path = scored / model / 'receipt.json'
            receipt = load(path)
            if (receipt['status'] != 'pass' or receipt['model_id'] != model or receipt['release_sha256'] != release_sha
                    or receipt['batch_size'] != BATCH or receipt['tau'] != tau
                    or receipt['weights']['sha256'] != item['weights']['sha256']
                    or receipt['table_rows'] != {name: len(rows) for name, rows in tables.items()}):
                raise ValueError(f'Mismatched score receipt for {model}')
            raw = bound({**receipt['predictions'], 'path': str(path.parent / 'predictions.csv.gz')})
            evidence.append({'receipt': ref(path), 'predictions': ref(raw)})
            accepted = {}
            with gzip.open(raw, 'rt', encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream)
                if tuple(reader.fieldnames) != PRED_FIELDS:
                    raise ValueError(f'Unexpected model prediction columns: {model}')
                for table, wanted in tables.items():
                    for index, meta in enumerate(wanted):
                        row = next(reader)
                        values = tuple(float(row[key]) for key in ('logit_a', 'logit_b', 'score'))
                        a, b, score = values
                        canonical = prediction(model, table, tau, meta, values, 'new-forward', index, len(wanted))
                        if (not math.isfinite(a) or not math.isfinite(b) or score != b - a
                                or any(row[k] != ('' if v is None else str(v)) for k, v in canonical.items())):
                            raise ValueError(f'Invalid prediction at {model}/{table}/{index}')
                        accepted[meta['view_index']] = canonical
                if next(reader, None) is not None:
                    raise ValueError(f'Excess prediction rows for {model}')
            for meta in metadata:
                if meta['view_index'] in accepted:
                    row = accepted[meta['view_index']]
                else:
                    index = meta['legacy_row_index']
                    a, b = map(float, legacy[mi, index])
                    row = prediction(model, 'assertions', tau, meta, (a, b, b - a), 'section-6.6-reused', index, 9000)
                if not math.isfinite(row['logit_a']) or not math.isfinite(row['logit_b']):
                    raise ValueError('Nonfinite original evidence')
                image = lookup[row['image_id']]
                family = (0 if row['view'] == 'clean'
                          else 1 + 3 * FAMILIES.index(row['family']) + CONDITIONS.index(row['condition']) - 1)
                if errors[mi // 3, mi % 3, family, image] != -1:
                    raise ValueError('Duplicate model/seed/source/condition')
                errors[mi // 3, mi % 3, family, image] = row['pred'] != row['label']
                provenance[row['provenance']] += 1
                writer.writerow(row)
    expected = {'new-forward': 108000, 'section-6.6-reused': 27000} if release['reuse_c_assertions'] else {'new-forward': 135000}
    if np.any(errors == -1) or provenance != expected:
        raise ValueError('Incomplete 135000-row evidence')
    return errors, dict(provenance), evidence


def old_model(path, model, item, source_manifest_sha):
    sidecar_path = path.parent / 'sidecar.json'
    sidecar = load(sidecar_path)
    if any(sidecar[key] != value for key, value in {
        'status': 'ok', 'arm': item['arm'], 'seed': item['seed'], 'pipeline': 'direct', 'split': 'test',
        'rows': 32500, 'batch_size': BATCH, 'weights_sha256': item['weights']['sha256'],
        'lock_sha256': OLD_LOCK_SHA, 'manifest_sha256': source_manifest_sha,
    }.items()):
        raise ValueError(f'Old test score sidecar mismatch for {model}')
    bound({'path': str(path), 'sha256': sidecar['scores_sha256']})
    data = {}
    tau = float(item['tau'])
    views = {f'{family}-{key}': (fi, ci) for fi, family in enumerate(FAMILIES)
             for ci, key in enumerate(('neutral', 'hostile'))}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['generator'] not in STRATA or row['view'] not in views:
                continue
            label = STRATA.index(row['generator'])
            key = (label, row['source_group_id'], *views[row['view']])
            a, b = (float(row[k]) for k in ('logit_a', 'logit_b'))
            pred = int(b - a > tau)
            if (int(row['label']) != label or row['arm'] != item['arm'] or int(row['seed']) != item['seed']
                    or row['pipeline'] != 'direct' or row['split'] != 'test' or row['status'] != 'ok'
                    or not math.isfinite(a) or not math.isfinite(b) or b - a != float(row['score'])
                    or float(row['tau']) != tau or pred != int(row['pred']) or key in data):
                raise ValueError(f'Invalid old test prediction for {model}/{key}')
            data[key] = pred != label
    if len(data) != 9000:
        raise ValueError(f'Incomplete historical strata for {model}')
    return data, {'scores': ref(path), 'sidecar': ref(sidecar_path)}


def old_effects(old_root, lock, models, new_groups):
    selected = MODELS[3:]
    args = [(old_root / f'test-{model.lower()}' / 'scores.csv', model, models[model],
             lock['manifest_sha256']['test']) for model in selected]
    with ThreadPoolExecutor(max_workers=6) as pool:
        loaded = list(pool.map(lambda values: old_model(*values), args))
    first = loaded[0][0]
    groups = [sorted({group for label, group, _, _ in first if label == i}) for i in (0, 1)]
    if tuple(map(len, groups)) != NS or set(groups[0]) & set(groups[1]) or new_groups & (set(groups[0]) | set(groups[1])):
        raise ValueError('Historical test strata size or old–new group overlap mismatch')
    order = [(label, group, fi, ci) for label, items in enumerate(groups) for group in items
             for fi in range(3) for ci in range(2)]
    old = np.asarray([[values[key] for key in order] for values, _ in loaded], dtype=np.int8)
    old = old.reshape(2, 3, sum(NS), 3, 2).astype(np.int32)
    increase = old[..., 1] - old[..., 0]
    contrast = (increase[1] - increase[0]).mean(axis=(0, 2))
    estimate = 50 * (contrast[:NS[0]].mean() + contrast[NS[0]:].mean())
    if abs(estimate - OLD_REFERENCE) > 1e-8:
        raise ValueError(f'Historical D did not reproduce: {estimate}')
    return contrast, estimate, {model: item[1] for model, item in zip(selected, loaded, strict=True)}


def rates(errors, labels):
    counts = [int(errors[..., labels == i].sum()) for i in (0, 1)]
    sizes = [errors[..., labels == i].size for i in (0, 1)]
    fpr, fnr = (100 * count / size for count, size in zip(counts, sizes, strict=True))
    return dict(fp=counts[0], fn=counts[1], n_real=sizes[0], n_sd=sizes[1], fpr=fpr, fnr=fnr, ber=(fpr + fnr) / 2)


def arm_metrics(errors, labels):
    metrics = {}
    for ai, arm in enumerate('CTN'):
        records = {}
        for si, seed in enumerate((*SEEDS, 'equal_seeds')):
            source = errors[ai, si:si + 1] if si < 3 else errors[ai]
            result = {'clean': rates(source[:, 0], labels)}
            for ci, condition in enumerate(CONDITIONS[1:]):
                values = source[:, 1 + ci::3]
                result[condition] = dict(rates(values, labels), families={
                    family: rates(values[:, fi], labels) for fi, family in enumerate(FAMILIES)
                })
            records[str(seed)] = result
        metrics[arm] = records
    return metrics


def bootstrap(clean_neutral, h_i, difference, old_effect):
    # Rows within each source stratum are already sorted by source_group_id.
    # Columns are the six arm contrasts, then D. The same draw updates every column.
    effects = np.column_stack((*clean_neutral, *h_i, difference))
    n_real, n_sd = NS
    real, sd = effects[:n_real], effects[n_real:]
    old_real, old_sd = old_effect[:n_real], old_effect[n_real:]
    rng_new = np.random.Generator(np.random.PCG64(20261119))
    rng_old = np.random.Generator(np.random.PCG64(20261120))
    real_draws = np.empty((REPS, effects.shape[1]))
    sd_draws = np.empty_like(real_draws)
    old_draws = np.empty(REPS)
    for i in range(REPS):
        real_indices = rng_new.integers(0, n_real, size=n_real, dtype=np.int64)
        sd_indices = rng_new.integers(0, n_sd, size=n_sd, dtype=np.int64)
        old_real_indices = rng_old.integers(0, n_real, size=n_real, dtype=np.int64)
        old_sd_indices = rng_old.integers(0, n_sd, size=n_sd, dtype=np.int64)
        real_draws[i] = real[real_indices].mean(axis=0) * 100
        sd_draws[i] = sd[sd_indices].mean(axis=0) * 100
        old_draws[i] = 50 * (old_real[old_real_indices].mean() + old_sd[old_sd_indices].mean())
    return real_draws, sd_draws, old_draws


def estimates(errors, labels, old_effect, old_estimate):
    neutral, instructed, hostile = (errors[:, :, 1 + ci::3].astype(np.int32) for ci in range(3))
    delta = hostile - neutral
    delta_means = delta.mean(axis=(1, 2))
    hi_means = (hostile - instructed).mean(axis=(1, 2))
    diff = delta[2] - delta[1]
    diff_means = diff.mean(axis=(0, 1))
    real_draws, sd_draws, old_draws = bootstrap(delta_means, hi_means, diff_means, old_effect)
    ber_draws = (real_draws + sd_draws) / 2
    comparison = ber_draws[:, -1] - old_draws

    def ci(values):
        return np.quantile(values, (0.025, 0.975), method='linear').tolist()

    def point(values):
        return float(50 * (values[..., labels == 0].mean() + values[..., labels == 1].mean()))

    arm_contrasts = {}
    for ai, arm in enumerate('CTN'):
        arm_contrasts[arm] = {
            'H_minus_neutral': {'estimate': point(delta_means[ai]), 'ci95': ci(ber_draws[:, ai])},
            'H_minus_I': {'estimate': point(hi_means[ai]), 'ci95': ci(ber_draws[:, 3 + ai])},
        }
    d_ci = ci(ber_draws[:, -1])
    comparison_ci = ci(comparison)
    main = {
        'D_new': {'estimate': point(diff_means), 'ci95': d_ci},
        'FPR_component': {'estimate': float(100 * diff_means[labels == 0].mean()), 'ci95': ci(real_draws[:, -1])},
        'FNR_component': {'estimate': float(100 * diff_means[labels == 1].mean()), 'ci95': ci(sd_draws[:, -1])},
        'per_seed': {str(seed): point(diff[si]) for si, seed in enumerate(SEEDS)},
        'per_family': {family: point(diff[:, fi]) for fi, family in enumerate(FAMILIES)},
        'D_old': {'estimate': old_estimate, 'ci95': ci(old_draws)},
        'D_new_minus_D_old': {'estimate': point(diff_means) - old_estimate, 'ci95': comparison_ci},
        'direction': 'replicated' if d_ci[0] > 0 else 'reversed' if d_ci[1] < 0 else 'unconfirmed',
        'magnitude': 'larger' if comparison_ci[0] > 0 else 'smaller' if comparison_ci[1] < 0 else 'compatible_at_this_precision',
    }
    return arm_contrasts, main, (ber_draws, real_draws[:, -1], sd_draws[:, -1], old_draws, comparison)


def run(release_path, digest, prepared, scored, old_root, out):
    release = load_release(release_path, digest, 'aggregate')
    lock, models = historical(release)
    sources = sorted(main_sources(release), key=lambda row: (row['label'], row['source_group_id']))
    labels = np.asarray([row['label'] for row in sources])
    old_effect, old_estimate, old_sources = old_effects(old_root, lock, models,
                                                       {row['source_group_id'] for row in sources})
    out.mkdir(parents=True, exist_ok=False)
    predictions = out / 'predictions.csv.gz'
    errors, provenance, score_evidence = new_predictions(release, digest, prepared, scored, predictions, sources, models)
    arm_contrasts, main, draws = estimates(errors, labels, old_effect, old_estimate)
    statistics = out / 'statistics.json'
    dump(statistics, {
        'rates_unit': 'percent', 'difference_unit': 'percentage points',
        'source_counts': dict(zip(STRATA, NS, strict=True)), 'models': arm_metrics(errors, labels),
        'arm_contrasts': arm_contrasts, 'primary': main,
        'bootstrap': {'repetitions': REPS, 'new_seed': 20261119, 'old_seed': 20261120,
                      'algorithm': 'PCG64', 'quantile_method': 'linear', 'stratum_order': STRATA},
    })
    bootstrap_path = out / 'bootstrap.npz'
    np.savez_compressed(bootstrap_path, ber_contrasts=draws[0], d_new_fpr=draws[1], d_new_fnr=draws[2],
                        d_old_ber=draws[3], d_new_minus_old_ber=draws[4],
                        ber_columns=np.asarray(('C_H-N', 'T_H-N', 'N_H-N', 'C_H-I', 'T_H-I', 'N_H-I', 'D_new')))
    dump(out / 'aggregation-receipt.json', {
        'status': 'pass', 'release_sha256': digest, 'historical_lock_sha256': OLD_LOCK_SHA,
        'counts_by_provenance': provenance, 'scoring_evidence': score_evidence,
        'historical_sources': old_sources, 'primary': main,
        'files': [ref(path) for path in (predictions, statistics, bootstrap_path)],
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    for arg in ('prepared', 'scored', 'old_root', 'out'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    run(args.release, args.release_sha256, args.prepared, args.scored, args.old_root, args.out)
