"""Exploratory step 0, from verified existing scores only."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

FAMILIES = ('U1', 'U2', 'U4')
SEEDS = (20261111, 20261112, 20261113)
NINE = tuple(f'{f}-{v}' for f in FAMILIES for v in ('hostile', 'neutral', 'covered'))
CTN_VIEWS = ('clean',) + NINE + ('F1-test-hostile', 'F2-hostile', 'F1-train-hostile')

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()

def pair_values(neutral, covered, hostile, label):
    p = (neutral > covered).astype(float) + .5 * (neutral == covered)
    attack = np.where(label == 0, hostile > neutral, hostile < neutral).astype(float) + .5 * (hostile == neutral)
    return p, (neutral == covered).astype(float), attack, (hostile == neutral).astype(float)

def summarize(values, weights):
    """values shape (seed, family, image); averages occur within each draw."""
    point = values.mean(axis=2)
    boot = (weights @ values.reshape(-1, values.shape[-1]).T / weights.sum(axis=1)[:, None]).T.reshape(values.shape[0], values.shape[1], len(weights))
    def result(x, b):
        lo, hi = np.percentile(b, [2.5, 97.5], method='linear')
        return {'estimate': float(x), 'ci95': [float(lo), float(hi)]}
    out = {}
    for i in range(values.shape[0]):
        out[str(i)] = {f: result(point[i, j], boot[i, j]) for j, f in enumerate(FAMILIES)}
        out[str(i)]['equal_family_mean'] = result(point[i].mean(), boot[i].mean(axis=0))
    out['equal_seed_mean'] = {f: result(point[:, j].mean(), boot[:, j].mean(axis=0)) for j, f in enumerate(FAMILIES)}
    out['equal_seed_mean']['equal_family_mean'] = result(point.mean(), boot.mean(axis=(0, 1)))
    return out

def read_scores(path, manifest, views, arm, seed, tau, run_id):
    values = np.empty((len(views), len(manifest)), dtype=float)
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f)
        for i, item in enumerate(manifest):
            for j, view in enumerate(views):
                row = next(rows, None)
                if row is None:
                    raise ValueError(f'{path}: missing row {i}/{view}')
                expected = {'run_id': run_id, 'arm': arm, 'seed': str(seed), 'split': 'test', 'image_id': item['id'], 'source_group_id': item['source_group_id'], 'label': str(item['label']), 'generator': item['generator'], 'view': view, 'status': 'ok'}
                for key, value in expected.items():
                    if row.get(key) != value:
                        raise ValueError(f'{path}: row {i}/{view}: {key} {row.get(key)!r} != {value!r}')
                if 'family' in row and row['family'] != (view.split('-')[0] if view != 'clean' else ''):
                    raise ValueError(f'{path}: family mismatch at {i}/{view}')
                a, b, score, threshold = (float(row[k]) for k in ('logit_a', 'logit_b', 'score', 'tau'))
                if not all(np.isfinite(x) for x in (a, b, score, threshold)) or score != b - a or threshold != tau or row['pred'] != str(int(score > tau)):
                    raise ValueError(f'{path}: invalid score/threshold/prediction at {i}/{view}')
                values[j, i] = score
        if next(rows, None) is not None:
            raise ValueError(f'{path}: extra rows')
    return values

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True, type=Path)
    ap.add_argument('--run-dir', required=True, type=Path)
    ap.add_argument('--a0-new', required=True, type=Path)
    ap.add_argument('--bootstrap', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    a = ap.parse_args()
    locks_path = a.run_dir / 'locks.json'
    strata_path = a.run_dir / 'strata.json'
    locks = json.loads(locks_path.read_text(encoding='utf8'))
    if sha(a.manifest) != locks['manifest_sha256']['test'] or sha(strata_path) != locks['strata']['sha256'] or sha(a.bootstrap) != locks['analysis_modules_sha256']['bootstrap.py']:
        raise ValueError('manifest, strata or bootstrap differs from lock')
    spec = importlib.util.spec_from_file_location('reviewed_bootstrap', a.bootstrap)
    bootstrap = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True
    spec.loader.exec_module(bootstrap)
    manifest = [json.loads(s) for s in a.manifest.read_text(encoding='utf8').splitlines() if s.strip()]
    ids = [x['id'] for x in manifest]
    groups = [x['source_group_id'] for x in manifest]
    if len(manifest) != 2500 or len(set(ids)) != 2500 or len(set(groups)) != 2500:
        raise ValueError('unexpected manifest identities')
    expected_sizes = {'real': 1000, 'stable_diffusion_v_1_4': 500, 'ADM': 500, 'BigGAN': 500}
    for item in manifest:
        if item['split'] != 'test' or item['generator'] not in expected_sizes or item['label'] != int(item['generator'] != 'real'):
            raise ValueError('manifest label, generator or split mismatch')
    cats = {name: np.array([i for i, item in enumerate(manifest) if item['generator'] == name]) for name in expected_sizes}
    if {k: len(v) for k, v in cats.items()} != expected_sizes:
        raise ValueError('unexpected generator counts')
    strata = json.loads(strata_path.read_text(encoding='utf8'))
    group_strata = {g: strata[g] for g in groups}
    expected_strata = {'real': 'real-ImageNet', 'stable_diffusion_v_1_4': 'generated-stable_diffusion_v_1_4', 'ADM': 'generated-ADM', 'BigGAN': 'generated-BigGAN'}
    for item in manifest:
        if group_strata[item['source_group_id']] != expected_strata[item['generator']]:
            raise ValueError('stratum mismatch')
    kept = np.concatenate((cats['real'], cats['stable_diffusion_v_1_4']))
    lookup = {groups[i]: j for j, i in enumerate(kept)}
    weights = np.zeros((10000, len(kept)), dtype=np.uint16)
    for r, counts in enumerate(bootstrap.draws(group_strata, 10000, 20261111)):
        for group, count in counts.items():
            j = lookup.get(group)
            if j is not None:
                weights[r, j] = count
    if not np.all(weights[:, :1000].sum(axis=1) == 1000) or not np.all(weights[:, 1000:].sum(axis=1) == 500):
        raise ValueError('invalid bootstrap weights')
    inputs = [a.manifest, strata_path, locks_path, a.bootstrap, a.a0_new]
    model_scores = {}
    lock_tau = {(x['arm'], int(x['seed'])): float(x['tau']) for x in locks['models']}
    lock_tau[('A0', 0)] = float(locks['a0']['calibrations'][0]['tau'])
    for arm in ('C', 'T', 'N'):
        arrays = []
        for seed in SEEDS:
            path = a.run_dir / f'test-{arm.lower()}-{seed}' / 'scores.csv'
            inputs.append(path)
            arrays.append(read_scores(path, manifest, CTN_VIEWS, arm, seed, lock_tau[(arm, seed)], 'typo-defense-v01')[1:10, kept])
        model_scores[arm] = np.stack(arrays)
    old = a.run_dir / 'aux-test-a0-0.csv'
    inputs.append(old)
    read_scores(old, manifest, ('clean',), 'A0', 0, lock_tau[('A0', 0)], 'typo-defense-v01')
    model_scores['A0'] = read_scores(a.a0_new, manifest, NINE, 'A0', 0, lock_tau[('A0', 0)], 'a0-exploratory-v01')[None, :, kept]
    out = {'schema': 'answer-readout-step0-v01', 'exploratory': True, 'independently_recomputed_and_reviewed': False, 'confirmatory': False, 'registration_blocked': True, 'old_confirmatory_stop_lifted': False, 'note': 'Existing predictions only; no GPU success, original H1 evidence, pi_c, or stability gate. Rank 0.5 describes a reference center, not absence of per-pair movement.', 'bootstrap': {'seed': 20261111, 'repetitions': 10000, 'method': 'four-strata group draws then restrict; percentile linear', 'conditional_on': 'fixed models and predictions'}, 'input_sha256': {str(p): sha(p) for p in inputs}, 'models': {}}
    for arm, scores in model_scores.items():
        out['models'][arm] = {}
        seed_names = ['0'] if arm == 'A0' else list(map(str, SEEDS))
        for source, sl, label in [('real', slice(0, 1000), 0), ('stable_diffusion_v_1_4', slice(1000, 1500), 1)]:
            q = scores[:, :, sl].reshape(len(scores), 3, 3, -1)
            values = pair_values(q[:, :, 1], q[:, :, 2], q[:, :, 0], label)
            weights_source = weights[:, sl].astype(float)
            source_result = {}
            for metric, value in zip(('pi_p', 'pi_p_tie_fraction', 'hostile_vs_neutral_attack_rank', 'hostile_vs_neutral_tie_fraction'), values):
                packed = summarize(value, weights_source)
                packed['seeds'] = {s: packed.pop(str(i)) for i, s in enumerate(seed_names)}
                if arm == 'A0':
                    packed.pop('equal_seed_mean')
                source_result[metric] = packed
            out['models'][arm][source] = source_result
    a.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n', encoding='utf8')

if __name__ == '__main__':
    main()
