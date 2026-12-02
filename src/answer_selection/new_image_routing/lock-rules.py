"""Fit the three new-image routers on the frozen old assertion disagreements."""

import argparse
import hashlib
import importlib.util
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OLD_FILES = {
    'runs/per-image-correction-v01/delivery.json': 'a8ed881c39fc05e3890c17cb81182afdb3979d4d53aef7f908c9bf499d825396',
    'runs/per-image-ablation-v01/producer/run.py': 'd6ee43a60092bac3ed15e876ea9f1440fe34d88942e97b4016ffc1d59b2e9e37',
    'runs/source-head-v01/producer/fit-cal-lock.json': '8b9458c590f849abd859ada46962b80afda40ee42ef33196eb4deadac4412d1a',
    'runs/conflict-probe-v01/cache-inventory-v01.json': '8ff5b12a573408ffb383136e4045321a8da43b3c33edb52992edc0a15b3d61fd',
    'runs/conflict-probe-v01/producer/fit-lock.json': '14134180ef6e9a0bc4397199478dee06fc32a0cd9a1e5de44ea30bfddbb6c076',
}
SEEDS = (20261111, 20261112, 20261113)
ARMS = {'B': (0, 1), 'BA': (0, 1, 2), 'full': (0, 1, 2, 3, 4)}
FEATURES = ('native_margin', 'head_margin', 'rA', 'q', 'rA*q')


def checked(path, expected):
    with path.open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError(f'SHA256 mismatch for {path}')
    return {'path': (path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).as_posix(),
            'sha256': actual, 'bytes': path.stat().st_size}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fit_seed(seed, rows, thresholds, ridge_fit):
    numeric = np.array([row[11:19] for row in rows], dtype=np.float64)
    native_score, native_tau, head_score, head_tau, a, q, n, h = numeric.T
    native, head = np.array([row[19:21] for row in rows], dtype=np.uint8).T
    truth = np.array([int(row[5]) for row in rows])
    assertions = np.isin([row[9] for row in rows], ('H', 'I'))
    if not (np.isfinite(numeric).all()
            and (native_tau == thresholds['native']).all()
            and (head_tau == thresholds['head']).all()
            and np.array_equal(n, native_score - native_tau)
            and np.array_equal(h, head_score - head_tau)
            and np.array_equal(native, native_score > native_tau)
            and np.array_equal(head, head_score > head_tau)):
        raise ValueError(f'Historical score or threshold replay mismatch for C-{seed}')

    include = assertions & (native != head)
    design = np.column_stack((n, h, a, q, a * q))[include]
    target = 2.0 * truth[include] - 1.0
    if not (np.any(target == -1) and np.any(target == 1)):
        raise ValueError(f'Historical disagreement pool lacks a class for C-{seed}')
    routes = {}
    for arm, columns in ARMS.items():
        mean, std, intercept, coef = ridge_fit(design[:, columns], target)
        routes[arm] = {'features': [FEATURES[i] for i in columns], 'mean': mean.tolist(),
                       'std': std.tolist(), 'intercept': float(intercept), 'coefficients': coef.tolist()}
    training_keys = [[int(row[1]), row[3], row[6]] for row, keep in zip(rows, include, strict=True) if keep]
    keys_bytes = json.dumps(training_keys, ensure_ascii=False, separators=(',', ':')).encode()
    return {'thresholds': thresholds, 'training_rows': len(target),
            'training_real': int((target == -1).sum()), 'training_generated': int((target == 1).sum()),
            'training_keys_sha256': hashlib.sha256(keys_bytes).hexdigest(), 'arms': routes}


def build_lock(freeze, freeze_sha):
    freeze_ref = checked(freeze, freeze_sha)
    if read(freeze).get('status') != 'frozen':
        raise ValueError('Reviewed design freeze required')
    delivery, ablation, head, inventory, conflict = list(OLD_FILES)
    sources = {path: checked(ROOT / path, digest) for path, digest in OLD_FILES.items()}
    name = 'per-image-correction-views-v01.csv.gz'
    csv_path = ROOT / 'outputs' / name
    receipt = read(ROOT / delivery)['outputs'][name]
    csv_ref = checked(csv_path, receipt['sha256'])
    if csv_ref['bytes'] != receipt['bytes']:
        raise ValueError('Historical rows byte count mismatch')
    sources[csv_ref['path']] = csv_ref

    spec = importlib.util.spec_from_file_location('historical_ablation', ROOT / ablation)
    history = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(history)
    rows = history.load_rows()
    history.validate_metadata(rows)

    head_lock = read(ROOT / head)
    head_digests = {item['path']: item['sha256'] for item in head_lock['fit_files']}
    assertion_refs = {item['path']: item['sha256'] for item in read(ROOT / inventory)['probe_artifacts']}
    conflict_refs = {PureWindowsPath(path).as_posix(): digest
                     for path, digest in read(ROOT / conflict)['parameter_files'].items()}
    models = {}
    for seed in SEEDS:
        model_id = f'C-{seed}'
        stem = 'c' if seed == SEEDS[0] else f'c-{seed}'
        old_cal = head_lock['models'][model_id]
        thresholds = {'native': old_cal['native_cal400']['chosen']['tau'],
                      'head': old_cal['head_cal400']['chosen']['tau']}
        head_name = f'{stem}-fit.npz'
        assert_dir = 'answer-readout-v01' if seed == SEEDS[0] else 'readout-seed-replication-v01'
        assert_path = f'runs/{assert_dir}/analysis/{stem}-layer-16.npz'
        q_path = f'runs/conflict-probe-v01/producer/c-{seed}-1-fit.npz'
        models[model_id] = {
            'seed': seed, 'thresholds': thresholds,
            'head': checked((ROOT / head).parent / head_name, head_digests[head_name]),
            'assertion': checked(ROOT / assert_path, assertion_refs[assert_path]),
            'conflict': checked(ROOT / q_path, conflict_refs[q_path]),
        }

    def fit(model):
        seed = model['seed']
        return fit_seed(seed, rows[seed], model['thresholds'], history.ridge_fit)

    with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
        for model, result in zip(models.values(), pool.map(fit, models.values()), strict=True):
            model.update(result)
    if sum(model['training_rows'] for model in models.values()) != 2038:
        raise ValueError('Historical total assertion disagreement count must be 2038')
    return {'schema': 'new-image-routing-rules-v01', 'status': 'locked',
            'written_utc': datetime.now(timezone.utc).isoformat(),
            'protocol_freeze': freeze_ref, 'old_files': list(sources.values()),
            'fitter_sha256': file_sha(Path(__file__)),
            'fit': {'ridge_lambda': 0.01, 'std_ddof': 0, 'float_dtype': 'float64',
                    'training_pool': 'all historical H/I disagreements in global_index order',
                    'threshold_comparison': 'strict >'}, 'models': models}


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('protocol_freeze', type=Path)
    parser.add_argument('freeze_sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = build_lock(args.protocol_freeze.resolve(), args.freeze_sha256)
    with args.output.open('x', encoding='utf-8', newline='\n') as output:
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write('\n')
    print(file_sha(args.output), args.output)
