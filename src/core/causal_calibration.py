"""Calibrate fixed old-val gaps; no fitting and no test-score analysis."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from causal_operator import Operator

CHECKS_SHA = '6b8354e30a8e1402717e85bb42f397350ddc5fa7f089332c6ff3058d3a13628c'
OLD_SHA = 'e640d8524534a9b79f4a527562c4c7b565d110068e2505e20b73cdc9895bbd85'
SEED_SHA = '96262e96a4d145d0c57e781bd2d2bd4ccb2b4396dda224f0f46c5cd73b7439bc'
ROWS_SHA = '70d984a2c79cfafaa844f54ba729a148e16867a9c84e114cf7a3155367ddf8de'
IDS = tuple(f'{arm}-{seed}' for seed in (20261111, 20261112, 20261113) for arm in ('C', 'T', 'N'))


def reference(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def checked(path, expected):
    ref = reference(path)
    if ref['sha256'] != expected:
        raise ValueError('source hash mismatch: ' + str(path))
    return ref


def val_rows(path):
    rows = []
    with Path(path).open(encoding='utf8') as f:
        for i in range(7000):
            row = json.loads(next(f))
            if row['index'] != i or row['split'] != 'val':
                raise ValueError('invalid old-val row order')
            rows.append(row)
    views = ['clean'] + [f'{family}-assert-{direction}' for family in ('U1', 'U2', 'U4') for direction in ('real', 'generated')]
    groups = []
    for start in range(0, 7000, 7):
        group = rows[start:start+7]
        identity = group[0]['source_group_id']
        if [r['view'] for r in group] != views or any(r['source_group_id'] != identity or r['label'] != group[0]['label'] for r in group):
            raise ValueError('invalid old-val view identity')
        if group[0]['label'] not in (0, 1) or group[0]['generator'] != ('real' if group[0]['label'] == 0 else 'stable_diffusion_v_1_4'):
            raise ValueError('invalid old-val label')
        groups.append(identity)
    if len(set(groups)) != 1000 or sum(rows[i]['label'] for i in range(0, 7000, 7)) != 500:
        raise ValueError('invalid old-val group count')
    return rows


def calculate(job):
    mid, feature_path, feature_sha, scores_path, score_sha, params, rows = job
    feature_ref = checked(feature_path, feature_sha)
    score_ref = checked(scores_path, score_sha)
    array = np.load(feature_path, mmap_mode='r', allow_pickle=False)
    if array.shape != (27500, 3, 2048) or array.dtype.str != '<u2':
        raise ValueError('invalid cached language array')
    probes = []
    for path in params:
        with np.load(path, allow_pickle=False) as data:
            probes.append({k: data[k] for k in data.files})
    operator = Operator(*probes)
    values = np.empty((7000, 2), dtype=np.float64)
    for start in range(0, 7000, 256):
        bits = np.asarray(array[start:min(start+256, 7000), 0], dtype=np.uint16).astype(np.uint32) << 16
        x = bits.view(np.float32).astype(np.float64)
        for j, probe in enumerate(probes):
            z = np.zeros_like(x)
            np.divide(x - probe['mean'], probe['std'], out=z, where=~probe['zero'])
            values[start:start+len(x), j] = z @ probe['coef'] + probe['intercept']
    clean = np.arange(0, 7000, 7)
    labels = np.array([rows[i]['label'] for i in clean])
    generated = np.array([i for i, r in enumerate(rows) if r['assertion_direction'] == 1])
    real = np.array([i for i, r in enumerate(rows) if r['assertion_direction'] == 0])
    gs = np.median(values[clean[labels == 1], 0]) - np.median(values[clean[labels == 0], 0])
    ga = np.median(values[generated, 1]) - np.median(values[real, 1])
    native = []
    with Path(scores_path).open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['index', 'logit_a', 'logit_b', 'score']:
            raise ValueError('invalid native score header')
        for i in range(7000):
            row = next(reader)
            a, b, s = (float(row[k]) for k in ('logit_a', 'logit_b', 'score'))
            if int(row['index']) != i or not np.isfinite([a, b, s]).all() or b-a != s:
                raise ValueError('invalid native score row')
            if i % 7 == 0:
                native.append(s)
    iqr = np.quantile(native, .75, method='linear') - np.quantile(native, .25, method='linear')
    if not np.isfinite([gs, ga, iqr]).all() or gs <= 0 or ga <= 0:
        raise ValueError('nonpositive gap or invalid score')
    return mid, {'gS': float(gs), 'gA': float(ga), 'native_clean_iqr': float(iqr),
                 'iqr_defined': bool(iqr != 0), 'language': feature_ref, 'scores': score_ref}


def calibrate(root, output):
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    checks_path = root/'runs/readout-causal-plan-v01/checks-v01.json'
    checks_ref = checked(checks_path, CHECKS_SHA)
    checks = json.loads(checks_path.read_text(encoding='utf8'))
    old = root/'runs/answer-readout-v01/cloud-run'
    new = root/'runs/readout-seed-replication-v01/cloud-run'
    old_ref = checked(old/'feature-manifest.json', OLD_SHA)
    new_ref = checked(new/'feature-manifest.json', SEED_SHA)
    rows_ref = checked(old/'rows.jsonl', ROWS_SHA)
    manifests = [json.loads((d/'feature-manifest.json').read_text(encoding='utf8')) for d in (old, new)]
    if any(not m.get('complete') or m.get('old_confirmatory_stop_lifted') is not False for m in manifests):
        raise ValueError('invalid source manifest')
    if manifests[1]['rows']['sha256'] != ROWS_SHA or manifests[1]['old_feature_manifest']['sha256'] != OLD_SHA:
        raise ValueError('seed cache source mismatch')
    rows = val_rows(old/'rows.jsonl')
    params = checks['frozen_parameters']
    keys = {(x['arm'], x['training_seed'], x['site'], x['target']) for x in params}
    expected = {(a, s, site, target) for s in (20261111, 20261112, 20261113) for a in ('C', 'T', 'N') for site in ('layer-8', 'final-norm') for target in ('source', 'assertion')}
    if len(params) != 36 or keys != expected:
        raise ValueError('incomplete fixed parameters')
    param_refs = {}
    for item in params:
        path = root/item['path']
        ref = checked(path, item['sha256'])
        if ref['bytes'] != item['bytes']:
            raise ValueError('fixed parameter size mismatch')
        param_refs[(item['arm'], item['training_seed'], item['site'], item['target'])] = ref
    jobs = []
    for mid in IDS:
        arm, seedstr = mid.split('-'); seed = int(seedstr)
        directory, manifest = (old, manifests[0]) if seed == 20261111 else (new, manifests[1])
        prefix = arm.lower() if seed == 20261111 else mid.lower()
        files = {f['path']: f for f in manifest['files']}
        names = [prefix+'-language.npy', prefix+'-scores.csv']
        jobs.append((mid, str(directory/names[0]), files[names[0]]['sha256'], str(directory/names[1]), files[names[1]]['sha256'],
                     [param_refs[(arm,seed,'layer-8',target)]['path'] for target in ('source','assertion')], rows))
    with ProcessPoolExecutor(max_workers=8) as pool:
        result = dict(pool.map(calculate, jobs))
    result = {'schema':'readout-causal-calibration-v01', 'numpy_version':np.__version__, 'workers':8, 'threads_per_worker':1,
              'method':'old val: clean source class median gap; six assertion views generated minus real median; clean native IQR, linear quantiles',
              'sources': {'checks':checks_ref, 'old_manifest':old_ref, 'seed_manifest':new_ref, 'rows':rows_ref},
              'probes':[dict(arm=k[0],training_seed=k[1],site=k[2],target=k[3],**v) for k,v in param_refs.items()],
              'models':result, 'old_confirmatory_stop_lifted':False}
    with output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    return reference(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.project_root, args.out)))
