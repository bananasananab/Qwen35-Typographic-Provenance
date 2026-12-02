"""Producer fit/cal stage. Import is inert; execution requires a frozen design.

Not a complete experiment: prediction, resampling and summary stages are separate.
"""
import csv
import hashlib
import json
import os
import sys
import time
import datetime
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get('SOURCE_HEAD_WORK_DIR', str(ROOT / 'runs/source_head')))
OUT = WORK / 'producer'
sys.path.insert(0, str(ROOT / 'src/core'))
from readout_fit import train_probe, predict


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ordered(ids, prefix):
    return sorted(ids, key=lambda s: (hashlib.sha256((prefix + s).encode('utf-8')).hexdigest(), s))


def input_registration(freeze_path=None, inventory_path=None):
    freeze_sha = None
    if freeze_path is not None:
        freeze = json.loads(freeze_path.read_text(encoding='utf-8'))
        if freeze['status'] != 'frozen':
            raise ValueError('design is not frozen')
        for name, digest in freeze['files'].items():
            if sha(ROOT / name) != digest:
                raise ValueError(f'frozen document mismatch: {name}')
        freeze_sha = sha(freeze_path)
    inventory_path = inventory_path if inventory_path is not None else (WORK / 'cache-inventory-v01.json')
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    verified = []
    for entry in inventory['files'] + inventory['manifests'] + [inventory['historical_native_lock'], inventory['test_manifest']]:
        path = ROOT / entry['path']
        digest = sha(path)
        if digest != entry['sha256'] or path.stat().st_size != entry.get('bytes', path.stat().st_size):
            raise ValueError(f'input hash/size mismatch: {path}')
        verified.append({'path': entry['path'], 'sha256': digest, 'bytes': path.stat().st_size})
    rows = [json.loads(line) for line in (ROOT / inventory['row_map']['path']).read_text(encoding='utf-8').splitlines()]
    if len(rows) != 27500 or any(r['index'] != i for i, r in enumerate(rows)):
        raise ValueError('row count or index mismatch')
    val = [r for r in rows[:7000] if r['split'] == 'val' and r['view'] == 'clean']
    if len(val) != 1000 or len({r['source_group_id'] for r in val}) != 1000:
        raise ValueError('val clean identity mismatch')
    fit, cal, folds = [], [], {}
    for label in (0, 1):
        ids = ordered([r['source_group_id'] for r in val if r['label'] == label], 'source-head-v01|')
        if len(ids) != 500:
            raise ValueError('val class count mismatch')
        fit.extend(ids[:300]); cal.extend(ids[300:])
        folds.update({g: i % 5 for i, g in enumerate(ordered(ids[:300], 'source-head-fold-v01|'))})
    test_ids = {r['source_group_id'] for r in rows[7000:]}
    if set(fit) & set(cal) or (set(fit) | set(cal)) & test_ids:
        raise ValueError('fit/cal/test group overlap')
    expected_views = {'clean'} | {f'{family}-{view}' for family in ('U1', 'U2', 'U4') for view in ('covered', 'neutral', 'assert-real', 'assert-generated')}
    groups = {}
    for row in rows[7000:]:
        groups.setdefault(row['source_group_id'], []).append(row)
    counts = {}
    for group_rows in groups.values():
        generators = {r['generator'] for r in group_rows}
        if len(generators) != 1 or len({r['label'] for r in group_rows}) != 1:
            raise ValueError('inconsistent test group')
        generator = next(iter(generators))
        counts[generator] = counts.get(generator, 0) + 1
        expected = expected_views if generator in ('real', 'stable_diffusion_v_1_4') else {'clean'}
        if len(group_rows) != len(expected) or {r['view'] for r in group_rows} != expected:
            raise ValueError('test views incomplete or duplicated')
    if counts != {'real': 1000, 'stable_diffusion_v_1_4': 500, 'ADM': 500, 'BigGAN': 500}:
        raise ValueError(f'test generator counts differ: {counts}')
    for entry in inventory['files']:
        if not entry['path'].endswith('-scores.csv'):
            continue
        with (ROOT / entry['path']).open(newline='', encoding='utf-8') as f:
            records = csv.DictReader(f)
            n = 0
            for i, record in enumerate(records):
                if int(record['index']) != i or float(record['score']) != float(record['logit_b']) - float(record['logit_a']):
                    raise ValueError(f'score identity/polarity mismatch: {entry["path"]} row {i}')
                n += 1
            if n != 27500:
                raise ValueError('native score row count mismatch')
    reg = {'freeze_sha256': freeze_sha, 'inventory_sha256': sha(inventory_path), 'verified': verified, 'fit': sorted(fit), 'cal': sorted(cal), 'folds': folds}
    path = OUT / 'input-registration.json'
    path.write_text(json.dumps(reg, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    (OUT / 'input-registration.sha256').write_text(sha(path) + '\n', encoding='ascii')
    return rows, reg, inventory


def threshold(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels)
    if len(scores) != 400 or not np.isfinite(scores).all() or sum(labels == 0) != 200 or sum(labels == 1) != 200:
        raise ValueError('calibration data invalid')
    candidates = np.r_[np.nextafter(scores.min(), -np.inf), np.unique(scores)]
    table = []
    for tau in candidates:
        pred = scores > tau
        fp, fn = int(np.sum(pred & (labels == 0))), int(np.sum(~pred & (labels == 1)))
        table.append({'tau': float(tau), 'fp': fp, 'fn': fn})
    chosen = min(table, key=lambda t: (t['fp'] + t['fn'], abs(t['tau']), t['tau']))
    return {'chosen': chosen, 'candidates': table}


def run_fit(rows, reg, inventory):
    clean = [r for r in rows[:7000] if r['view'] == 'clean']
    by_id = {r['source_group_id']: r for r in clean}
    fit = [by_id[g] for g in reg['fit']]
    cal = [by_id[g] for g in reg['cal']]
    y = np.array([r['label'] for r in fit])
    cy = np.array([r['label'] for r in cal])
    fold = np.array([reg['folds'][r['source_group_id']] for r in fit])
    paths = {Path(f['path']).name: ROOT / f['path'] for f in inventory['files']}
    models = [('A0', 'a0')] + [(f'{a.upper()}-{s}', a if s == 20261111 else f'{a}-{s}') for a in 'ctn' for s in (20261111, 20261112, 20261113)]
    summaries = {}
    fit_files = []
    for model_id, stem in models:
        raw = np.load(paths[stem + '-language.npy'], mmap_mode='r', allow_pickle=False)
        if raw.shape != (27500, 3, 2048) or raw.dtype != np.dtype('<u2'):
            raise ValueError('feature shape/dtype mismatch')
        def features(rs):
            bits = np.asarray(raw[[r['index'] for r in rs], 0, :], dtype=np.uint32) << 16
            return bits.view(np.float32).astype(np.float64)
        fitted, info = train_probe(features(fit), 2*y-1, fold)
        mean, scale, coef, intercept = fitted
        model_path = OUT / (stem + '-fit.npz')
        np.savez(model_path, mean=mean, scale=scale, zero=(scale == 0), coefficient=coef, intercept=intercept)
        fit_files.append({'path': model_path.name, 'sha256': sha(model_path)})
        with paths[stem + '-scores.csv'].open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            native = {int(r['index']): float(r['score']) for r in reader if int(r['index']) < 7000}
        head_cal = predict(fitted, features(cal))
        native_cal = [native[r['index']] for r in cal]
        summaries[model_id] = {'fit': info, 'head_cal400': threshold(head_cal, cy), 'native_cal400': threshold(native_cal, cy), 'historical_native_tau': inventory['historical_native_thresholds'][model_id]}
    path = OUT / 'fit-cal-lock.json'
    lock = {'input_registration_sha256': sha(OUT / 'input-registration.json'), 'fit_files': fit_files, 'models': summaries}
    path.write_text(json.dumps(lock, sort_keys=True, indent=2) + '\n', encoding='utf-8')
    (OUT / 'fit-cal-lock.sha256').write_text(sha(path) + '\n', encoding='ascii')


def main():
    global WORK, OUT
    import argparse
    parser = argparse.ArgumentParser(
        description='Fit and calibrate the L8 source head on the 600/400 validation split.'
    )
    parser.add_argument('--work-dir', type=Path, default=WORK, help='Directory containing cache inventory and output artifacts')
    parser.add_argument('--cache-inventory', type=Path, default=None, help='Path to cache inventory JSON (defaults to <work-dir>/cache-inventory-v01.json)')
    parser.add_argument('--freeze-json', type=Path, default=None, help='Optional protocol freeze JSON to verify before fitting')
    args = parser.parse_args()
    WORK = args.work_dir.resolve()
    OUT = WORK / 'producer'
    OUT.mkdir(parents=True, exist_ok=True)
    rows, reg, inventory = input_registration(freeze_path=args.freeze_json, inventory_path=args.cache_inventory)
    run_fit(rows, reg, inventory)


if __name__ == '__main__':
    main()
