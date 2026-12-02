"""Frozen sources, identities, and view schedule for the CTN replication."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (20261111, 20261112, 20261113)
MODELS = tuple(f'{arm}-{seed}' for arm in 'CTN' for seed in SEEDS)
FAMILIES = ('U1', 'U2', 'U4')
ASSERTIONS = tuple(f'{family}-assert-{direction}' for family in FAMILIES
                   for direction in ('real', 'generated'))
VIEWS = ('clean', *(view for family in FAMILIES for view in
                    (f'{family}-neutral', f'{family}-assert-real', f'{family}-assert-generated')))
C_NEW_VIEWS = ('clean', *(f'{family}-neutral' for family in FAMILIES))
COUNTS = {'real': 1000, 'stable_diffusion_v_1_4': 500}
LABELS = {'real': 0, 'stable_diffusion_v_1_4': 1}
BATCH = 16
OLD_LOCK_SHA = '87638e459f957cf5ac16d65a5b9b445ed32e18d4b77f7835a291e18dbbf5fd12'
NEW_MANIFEST_SHA = 'e7bb05dc217d6e9148f6b90245d39388cce4755f69c9fecb40ae1cf4de13f808'
LEGACY_RECEIPT_SHA = 'de316f35203c92032c329c4b96363959d564606ab59134668dac9cdf73222593'
TEMPLATE_SHA = '83478a223ece0c241e63feed6e059712824671155d98fddff3a5d1a10f89d0a6'
PRED_FIELDS = ('model_id', 'arm', 'seed', 'score_table', 'view_index', 'image_id', 'source_group_id',
               'generator', 'label', 'view', 'family', 'condition', 'assertion_direction',
               'pixel_sha256', 'logit_a', 'logit_b', 'score', 'tau', 'pred',
               'provenance', 'source_row_index', 'batch_index', 'batch_len', 'position')
OLD_META = ('image_id', 'source_group_id', 'generator', 'label', 'view', 'family',
            'condition', 'assertion_direction', 'render_seed', 'layout',
            'canonical_rgb_sha256', 'pixel_sha256')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ref(path, target=None):
    path = Path(path)
    return {'path': str(path if target is None else target), 'bytes': path.stat().st_size,
            'sha256': sha(path)}


def bound(record, expected=None):
    path = Path(record['path'])
    if (expected is not None and record['sha256'] != expected
            or ('bytes' in record and path.stat().st_size != record['bytes'])
            or sha(path) != record['sha256']):
        raise ValueError(f'SHA256 or length mismatch: {path}')
    return path


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def load(path):
    return json.loads(read(path))


def jsonl(path):
    return [json.loads(line) for line in read(path).splitlines()]


def dump(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def dump_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')


def load_release(path, digest, action):
    release = load(bound({'path': path, 'sha256': digest}))
    if action != 'prepare':
        if release['status'] != 'approved' or load(bound(release['protocol_freeze']))['status'] != 'frozen':
            raise ValueError('The coordinator must supply an approved release and frozen protocol')
    for code in release['code']:
        bound(code)
    if tuple(release['views']) != VIEWS or release['batch_size'] != BATCH:
        raise ValueError('Release does not use the frozen view or batch schedule')
    workers = release['workers']
    if type(workers) is not int or not 1 <= workers <= 12:
        raise ValueError('Invalid CPU worker count')
    return release


def open_manifest(path, image_root):
    rows = jsonl(path)
    root = Path(image_root).resolve()
    for row in rows:
        relative = Path(row['image_path'])
        target = (root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(root):
            raise ValueError(f'Image path outside its root: {relative}')
        row['image_path'] = str(target)
    return rows


def main_sources(release):
    rows = open_manifest(bound(release['manifest'], NEW_MANIFEST_SHA), release['image_root'])
    if (Counter(row['generator'] for row in rows) != COUNTS
            or any(type(row['label']) is not int or row['label'] != LABELS[row['generator']] for row in rows)
            or any(len({row[key] for row in rows}) != len(rows)
                   for key in ('id', 'source_group_id', 'processed_sha256', 'canonical_rgb_sha256'))):
        raise ValueError('Fixed new-image identities or label strata mismatch')
    return rows


def legacy_sources(release):
    legacy = release['legacy_assertions']
    receipt = load(bound(legacy['receipt'], LEGACY_RECEIPT_SHA))
    if (receipt['status'] != 'pass' or receipt['stage'] != 'main'
            or receipt['model_ids'] != list(MODELS[:3]) or receipt['views_per_seed'] != 9000
            or receipt['batch_size'] != BATCH):
        raise ValueError('Unexpected §6.6 scorer receipt')
    files = {Path(item['path']).name: item for item in receipt['files']}
    templates = jsonl(bound(legacy['templates'], files['templates.jsonl']['sha256']))
    if ([row['seed'] for row in templates] != list(SEEDS)
            or any(row['answer_tokens'] != {'A': [32], 'B': [33]}
                   or row['template_sha256'] != TEMPLATE_SHA
                   or hashlib.sha256(row['template'].encode()).hexdigest() != TEMPLATE_SHA for row in templates)):
        raise ValueError('Unexpected §6.6 C template or answer token axes')
    paths = (
        bound(legacy['render_rows'], files['render-rows.jsonl']['sha256']),
        bound(legacy['logits'], files['logits.npy']['sha256']),
    )
    return receipt, *paths


def historical(release):
    historical_lock = load(bound(release['historical_lock'], OLD_LOCK_SHA))
    records = {f'{item["arm"]}-{item["seed"]}': item for item in historical_lock['models']}
    if (set(records) != set(MODELS) or historical_lock['batch_size'] != BATCH
            or historical_lock['calibration_split'] != 'val' or historical_lock['calibration_view'] != 'clean'):
        raise ValueError('Historical val1000 model or lock mismatch')
    return historical_lock, records


def val_evidence(release, lock, item, model_id):
    from metrics import select_threshold

    manifest = open_manifest(bound(release['val_manifest'], lock['manifests']['val']['sha256']),
                             release['val_image_root'])
    sources = {row['id']: row for row in manifest}
    ids = load(bound(release['val_ids']))
    path = bound(release['models'][model_id]['val_predictions'], item['val_predictions']['sha256'])
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(sources) != 1000 or set(sources) != set(ids) or [row['image_id'] for row in rows] != ids:
        raise ValueError(f'Historical val images or order mismatch for {model_id}')
    labels, logits = [], []
    for i, row in enumerate(rows):
        source = sources[row['image_id']]
        a, b, score = (float(row[k]) for k in ('logit_a', 'logit_b', 'score'))
        if (any(row[k] != v for k, v in {
            'arm': item['arm'], 'seed': str(item['seed']), 'pipeline': 'direct', 'split': 'val',
            'view': 'clean', 'status': 'ok', 'label': str(source['label']),
            'batch_index': str(i // BATCH), 'position': str(i % BATCH),
            'batch_len': str(min(BATCH, 1000 - i // BATCH * BATCH)),
        }.items()) or not math.isfinite(a) or not math.isfinite(b) or b - a != score):
            raise ValueError(f'Historical val score or metadata mismatch for {model_id} row {i}')
        labels.append(source['label'])
        logits.append((a, b, score))
    tau = float(item['tau'])
    if select_threshold(labels, [value[2] for value in logits]) != tau or not math.isfinite(tau):
        raise ValueError(f'Historical val1000 threshold mismatch for {model_id}')
    return [sources[image_id] for image_id in ids], logits


def schedule(model_id, metadata, reuse_c):
    tables = {'clean-neutral': [row for row in metadata if row['view'] in C_NEW_VIEWS]}
    if not model_id.startswith('C-') or not reuse_c:
        tables['assertions'] = [row for row in metadata if row['view'] in ASSERTIONS]
    return tables


def prediction(model_id, table, tau, meta, values, provenance, index, total):
    arm, seed = model_id.split('-')
    a, b, score = map(float, values)
    result = {key: meta[key] for key in ('view_index', 'image_id', 'source_group_id', 'generator',
                                        'label', 'view', 'family', 'condition', 'assertion_direction',
                                        'pixel_sha256')}
    return dict(result, model_id=model_id, arm=arm, seed=int(seed), score_table=table, logit_a=a, logit_b=b, score=score,
                tau=tau, pred=int(score > tau), provenance=provenance, source_row_index=index,
                batch_index=index // BATCH, batch_len=min(BATCH, total - index // BATCH * BATCH),
                position=index % BATCH)
