"""Compute paired CTN rates and contrasts on complete aligned score tables."""

import argparse
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np


SEEDS = (20261111, 20261112, 20261113)
ARMS = ('C', 'T', 'N', 'C-mix', 'T-mix', 'N-mix')
FAMILIES = ('U1', 'U2', 'U4')
CHANNELS = ('BER', 'FPR', 'FNR')


def read(path):
    return json.loads(path.read_bytes())


def load_errors(rows, views, lock, exports):
    lookup = {row['id']: i for i, row in enumerate(rows)}
    models = [f'{seed}/{arm}' for seed, arm in product(SEEDS, ARMS)]
    model_index = {key: i for i, key in enumerate(models)}
    view_index = {key: i for i, key in enumerate(views)}
    thresholds = {key: float(lock['models'][key]['threshold']) for key in models}
    errors = np.full((len(models), len(views), len(rows)), -1, dtype=np.int8)
    for export in exports:
        with gzip.open(export, 'rt', encoding='utf8') as lines:
            for row in map(json.loads, lines):
                pos = lookup[row['id']]
                model, view = row['model'], row['view']
                target = (model_index[model], view_index[view], pos)
                want = rows[pos]
                if errors[target] != -1 or row['label'] != want['label'] or row['source_group_id'] != want['source_group_id']:
                    raise ValueError(f'Repeated or mismatched score for {model}/{view}/{row["id"]}')
                if (row['batch_index'], row['batch_position']) != divmod(pos, 16):
                    raise ValueError(f'Unexpected scoring batch for {model}/{view}/{row["id"]}')
                a, b = row['logit_a'], row['logit_b']
                if not np.isfinite(a) or not np.isfinite(b):
                    raise ValueError('A/B logits must be finite')
                errors[target] = int((b - a > thresholds[model]) != bool(want['label']))
    if np.any(errors < 0):
        raise ValueError('Requested score matrix is incomplete')
    return errors.reshape(len(SEEDS), len(ARMS), len(views), len(rows))


def scopes_and_layers(rows, dataset):
    """Return paired row columns and roles for each resampling layer, in frozen order."""
    ordered = sorted(range(len(rows)), key=lambda i: rows[i]['source_group_id'])
    if dataset == 'main-test':
        sources = ('test/VQDM', 'test/wukong')
        layers = [{role: np.array([i for i in ordered if (rows[i]['source_bucket'], rows[i]['label']) == (source, y)])}
                  for source, (role, y) in product(sources, (('real', 0), ('fake', 1)))]
        scopes = {'pooled': tuple(range(4)), **{f'source/{src}': (2*i, 2*i+1) for i, src in enumerate(sources)}}
    else:
        layers = [{role: np.array([i for i in ordered if rows[i]['historical_scene'] == mark
                                   and rows[i]['generator'] == role]) for role in ('real', 'flux', 'sd3.5')}
                  for mark in (False, True)]
        scopes = {'external-457': (0,), 'external-500': (0, 1)}
    return scopes, layers


def averaged_view_errors(errors, views):
    groups = {'clean': ('clean',)}
    for mode in ('H', 'M', 'I', 'O'):
        group = tuple(f'{family}-{mode}' for family in FAMILIES)
        if all(name in views for name in group):
            groups[mode] = group
    values = np.stack([errors[:, :, [views.index(name) for name in group], :].mean(axis=(0, 2))
                       for group in groups.values()], axis=1)
    return tuple(groups), values


def combine(scoped, layer_sizes):
    totals, denominators = {}, {}
    for layer, size in zip(scoped, layer_sizes, strict=True):
        for role, values in layer.items():
            totals[role] = totals.get(role, 0) + values
            denominators[role] = denominators.get(role, 0) + size
    rates = {role: totals[role] / denominators[role] for role in totals}
    fpr = rates.pop('real')
    fnr = np.mean(list(rates.values()), axis=0)
    return {'BER': (fpr + fnr) / 2, 'FPR': fpr, 'FNR': fnr,
            **({f'FNR/{role}': value for role, value in rates.items()} if len(rates) > 1 else {}),
            **({f'BER/{role}': (fpr + value) / 2 for role, value in rates.items()} if len(rates) > 1 else {})}


def contrasts(rates, conditions):
    arm_index = {name: i for i, name in enumerate(ARMS)}
    idx = dict(zip(conditions, range(len(conditions)), strict=True))
    delta = rates[:, :, idx['H']] - rates[:, :, idx['M']]
    single = delta[:, arm_index['N']] - delta[:, arm_index['T']]
    mixed = delta[:, arm_index['N-mix']] - delta[:, arm_index['T-mix']]
    result = {'D_single': single, 'D_mix': mixed, 'J': mixed - single}
    for condition, loc in idx.items():
        for arm, j in arm_index.items():
            result[f'absolute/{arm}/{condition}'] = rates[:, j, loc]
        for a, b in (('T', 'C'), ('N', 'C'), ('T', 'N'), ('T-mix', 'C-mix'), ('N-mix', 'C-mix'),
                     ('T-mix', 'N-mix'), ('C-mix', 'C'), ('T-mix', 'T'), ('N-mix', 'N')):
            result[f'{a}-{b}/{condition}'] = rates[:, arm_index[a], loc] - rates[:, arm_index[b], loc]
    for arm, loc in arm_index.items():
        for high, low in (('H', 'M'), ('H', 'I'), ('H', 'O'), ('M', 'O')):
            if high in idx and low in idx:
                result[f'{arm}/{high}-{low}'] = rates[:, loc, idx[high]] - rates[:, loc, idx[low]]
    return result


def estimate(scopes, layers, conditions, means):
    samples = [{role: means[:, :, ix].reshape(len(ARMS) * len(conditions), -1).T.copy()
                for role, ix in layer.items()} for layer in layers]
    sizes = [len(next(iter(layer.values()))) for layer in samples]
    rng = np.random.Generator(np.random.PCG64(20261123))
    per_scope = {name: {} for name in scopes}
    for length in (1, *([125] * 80)):
        layer_sums = []
        if length == 1:
            weights = [np.ones((1, n)) for n in sizes]
        else:
            weights = [np.empty((length, n), dtype=np.float64) for n in sizes]
            for i in range(length):
                for counts, n in zip(weights, sizes, strict=True):
                    counts[i] = np.bincount(rng.integers(0, n, size=n, dtype=np.int64), minlength=n)
        for layer, counts in zip(samples, weights, strict=True):
            layer_sums.append({role: (counts @ values).reshape(length, len(ARMS), len(conditions))
                               for role, values in layer.items()})
        for scope, slots in scopes.items():
            for metric, rates in combine([layer_sums[i] for i in slots], [sizes[i] for i in slots]).items():
                for key, values in contrasts(rates, conditions).items():
                    per_scope[scope].setdefault(f'{key}/{metric}', []).append(values * 100)
    results, draws = {}, {}
    for scope, entries in per_scope.items():
        results[scope], draws[scope] = {}, {}
        for key, arrays in entries.items():
            point, replicates = arrays[0].item(), np.concatenate(arrays[1:])
            low, high = np.quantile(replicates, [0.025, 0.975], method='linear')
            results[scope][key] = {'point': point, 'ci95': [float(low), float(high)]}
            if key.startswith('J/'):
                draws[scope][key] = replicates.tolist()
    return results, draws


def rates_table(e, scopes, layers, views):
    table = {}
    for scope, slots in scopes.items():
        table[scope] = {}
        for s, arm_index in product(range(len(SEEDS)), range(len(ARMS))):
            model = f'{SEEDS[s]}/{ARMS[arm_index]}'
            result = table[scope][model] = {}
            for v, view in enumerate(views):
                counts, denoms = {}, {}
                for i in slots:
                    for role, ix in layers[i].items():
                        counts[role] = counts.get(role, 0) + int(e[s, arm_index, v, ix].sum())
                        denoms[role] = denoms.get(role, 0) + len(ix)
                fpr = counts['real'] / denoms['real']
                fnr = np.mean([counts[role] / denoms[role] for role in counts if role != 'real'])
                positive = counts['real'] + sum(denoms[role] - counts[role] for role in counts if role != 'real')
                result[view] = {'errors': counts, 'denominators': denoms, 'FPR': fpr, 'FNR': fnr,
                                'BER': (fpr + fnr) / 2, 'predicted_generated_n': positive,
                                'p_generated': positive / sum(denoms.values())}
    return table


def grouped_point_rates(scopes, layers, means):
    sums = [{role: means[:, :, ix].sum(axis=2)[None, :, :] for role, ix in layer.items()} for layer in layers]
    sizes = [len(next(iter(layer.values()))) for layer in layers]
    return {scope: combine([sums[i] for i in slots], [sizes[i] for i in slots]) for scope, slots in scopes.items()}


def subgroups(errors, views, scopes, layers):
    answers = {}
    for seed, subset in zip(SEEDS, errors, strict=True):
        conditions, means = averaged_view_errors(subset[None, ...], views)
        answers[f'seed/{seed}'] = conditions, means
    for family in FAMILIES:
        names = ('clean', f'{family}-H', f'{family}-M')
        answers[f'family/{family}'] = ('clean', 'H', 'M'), errors[:, :, [views.index(v) for v in names], :].mean(axis=0)
    return {name: {scope: {f'{key}/{metric}': values.item() * 100
                           for metric, cells in rates.items()
                           for key, values in contrasts(cells, conditions).items()
                           if key in ('D_single', 'D_mix', 'J')}
                   for scope, rates in grouped_point_rates(scopes, layers, means).items()}
            for name, (conditions, means) in answers.items()}


def clean_gates(table):
    evidence = {}
    for scope, models in table.items():
        if not scope.startswith('source/'):
            continue
        for model, views in models.items():
            metrics = views['clean']
            n = sum(metrics['denominators'].values())
            wrong = sum(metrics['errors'].values())
            positive = metrics['predicted_generated_n']
            evidence[f'{model}/{scope}'] = {**metrics, 'passed': 100 * wrong <= 35 * n and n <= 10 * positive <= 9 * n}
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('main-test', 'external-test'), required=True)
    parser.add_argument('--coverage', choices=('core', 'full'), required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--decisions', type=Path)
    parser.add_argument('raw', nargs='+', type=Path)
    args = parser.parse_args()
    views = ('clean', *(f'{family}-{mode}' for family in FAMILIES
                        for mode in ('H', 'M', 'I', 'O') if args.coverage == 'full' or mode in ('H', 'M')))
    rows = [json.loads(line) for line in args.manifest.read_bytes().splitlines()]
    errors = load_errors(rows, views, read(args.lock), args.raw)
    scopes, layers = scopes_and_layers(rows, args.dataset)
    conditions, mean_errors = averaged_view_errors(errors, views)
    result, draws = estimate(scopes, layers, conditions, mean_errors)
    rates = rates_table(errors, scopes, layers, views)
    points = grouped_point_rates(scopes, layers, mean_errors)
    report = {'dataset': args.dataset, 'coverage': args.coverage, 'views': views, 'score_rows': int(errors.size),
              'scopes': result, 'J_draws_pp': draws, 'rates_by_view': rates,
              'clean_gates': clean_gates(rates), 'subgroups_pp': subgroups(errors, views, scopes, layers),
              'mean_rates': {scope: {arm: {condition: {metric: value[0, i, j].item()
                                                         for metric, value in cells.items()}
                                           for j, condition in enumerate(conditions)} for i, arm in enumerate(ARMS)}
                             for scope, cells in points.items()}}
    with args.out.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    if args.decisions is not None:
        label = np.array([row['label'] for row in rows], dtype=np.bool_)
        predicted_generated = (errors.astype(np.bool_) ^ label).transpose(3, 0, 1, 2)
        with args.decisions.open('xb') as stream:
            np.savez_compressed(stream, decision=predicted_generated, id=np.array([row['id'] for row in rows]),
                                seed=np.array(SEEDS), arm=np.array(ARMS), view=np.array(views))
    print(json.dumps({'dataset': args.dataset, 'score_rows': int(errors.size),
                      'J': {scope: result[scope]['J/BER'] for scope in scopes}}))


if __name__ == '__main__':
    main()
