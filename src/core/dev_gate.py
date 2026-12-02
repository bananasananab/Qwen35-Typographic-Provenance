"""Validate three complete C validation runs and write the development gate."""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

from stage import digest, validate_receipt

HERE = Path(__file__).resolve().parent
METRICS_HASH = '4e377fce61204d2bbf1274ef2b5b97bf28111e3567e8b0f701b0ad4f1413ceb5'
MANIFEST_HASH = '3997f8ac409d9d756da80fdadeffcccbafdd9bd2d37e19a517d6ee623542bb34'
IDS_HASH = 'a572db6b8238a7ba802d519c7cd09354ecd3d54542accae8587ad28712ad83d1'
SEEDS = (20261111, 20261112, 20261113)
RUN_ID = 'typo-defense-c-v01'


def checked(ref):
    path = Path(ref['path'])
    if digest(path) != ref['sha256']:
        raise ValueError('Evidence hash mismatch: ' + str(path))
    return path


def checkpoint(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def receipt_has(ref, artifact):
    path = checked(ref)
    obj = validate_receipt(path)
    target = str(Path(artifact).resolve())
    if not any(str(Path(x['path']).resolve()) == target and x['sha256'] == digest(artifact) for x in obj['outputs']):
        raise ValueError('Receipt does not bind artifact')
    return obj


def receipt_links(receipt, role, fingerprint, prerequisites):
    if receipt.get('stage') != role or receipt.get('fingerprint', {}).get('stable_sha256') != fingerprint:
        raise ValueError('Receipt role or fingerprint mismatch')
    actual = [(str(Path(x['path']).resolve()), x['sha256']) for x in receipt.get('prerequisites', [])]
    expected = [(str(Path(x['path']).resolve()), x['sha256']) for x in prerequisites]
    if actual != expected:
        raise ValueError('Receipt prerequisite mismatch')


def load_labels(manifest, ids, expected_count=1000):
    rows = [json.loads(line) for line in Path(manifest).read_text(encoding='utf8').splitlines()]
    ordered = json.loads(Path(ids).read_text(encoding='utf8'))
    labels = {r['id']: r['label'] for r in rows}
    if len(rows) != expected_count or len(labels) != expected_count or len(ordered) != expected_count or len(set(ordered)) != expected_count or set(ordered) != set(labels):
        raise ValueError('Invalid val identities')
    if any(r['split'] != 'val' or type(r['label']) is not int or r['label'] not in (0, 1) for r in rows):
        raise ValueError('Invalid val labels')
    return ordered, labels


def read_predictions(path, ordered, labels, seed):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(ordered) or [r['image_id'] for r in rows] != ordered:
        raise ValueError('Prediction identity/order mismatch')
    scores = []
    for row in rows:
        if (row['run_id'], row['arm'], row['seed'], row['pipeline'], row['split'], row['view'], row['status']) != (RUN_ID, 'C', str(seed), 'direct', 'val', 'clean', 'ok'):
            raise ValueError('Invalid prediction metadata')
        if row['label'] != str(labels[row['image_id']]):
            raise ValueError('Frozen label mismatch')
        a, b, score = (float(row[k]) for k in ('logit_a', 'logit_b', 'score'))
        if not all(map(math.isfinite, (a, b, score))) or b - a != score:
            raise ValueError('Invalid prediction score')
        scores.append(score)
    return scores


def calculate(ordered, labels, scores):
    from metrics import metrics, select_threshold
    ys = [labels[i] for i in ordered]
    tau = select_threshold(ys, scores)
    rates = metrics(ys, scores, tau)
    counts = {'real': ys.count(0), 'generated': ys.count(1),
              'false_positive': sum(y == 0 and s > tau for y, s in zip(ys, scores)),
              'false_negative': sum(y == 1 and s <= tau for y, s in zip(ys, scores))}
    return {'threshold': repr(tau), 'counts': counts, **rates,
            'status': 'pass' if rates['ber'] <= .20 and rates['fpr'] <= .30 and rates['fnr'] <= .30 else 'fail'}


def run(config_path, out):
    if Path(out).exists():
        raise FileExistsError(out)
    if digest(HERE / 'metrics.py') != METRICS_HASH or digest(HERE / 'manifest-val.jsonl') != MANIFEST_HASH or digest(HERE / 'val-ids.json') != IDS_HASH:
        raise ValueError('Frozen input changed')
    config = json.loads(Path(config_path).read_text(encoding='utf8'))
    if config['run_id'] != RUN_ID or config['batch_size'] not in (16, 32, 64):
        raise ValueError('Invalid registration')
    if set(config['seeds']) != {str(x) for x in SEEDS}:
        raise ValueError('Exactly three seeds required')
    registration = json.loads(checked(config['registration']).read_text(encoding='utf8'))
    decision = json.loads(checked(config['decision']).read_text(encoding='utf8'))
    if any(registration.get(k) != config[k] for k in ('stable_fingerprint_sha256', 'package_sha256')) or decision.get('batch_star') != config['batch_size']:
        raise ValueError('Registration or batch decision mismatch')
    ordered, labels = load_labels(HERE / 'manifest-val.jsonl', HERE / 'val-ids.json')
    results = {}
    for seed in SEEDS:
        item = config['seeds'][str(seed)]
        weight, pred, sidecar, replay = (checked(item[k]) for k in ('weights', 'prediction', 'sidecar', 'replay'))
        saved = checkpoint(weight)
        if (saved['arm'], saved['seed'], saved['steps']) != ('C', seed, 1250):
            raise ValueError('Invalid weight metadata')
        train_receipt = receipt_has(item['train_receipt'], weight)
        score_receipt = receipt_has(item['score_receipt'], pred)
        receipt_has(item['score_receipt'], sidecar)
        replay_receipt = receipt_has(item['replay_receipt'], replay)
        receipt_links(train_receipt, 'train', config['stable_fingerprint_sha256'], [])
        receipt_links(score_receipt, 'score', config['stable_fingerprint_sha256'], [item['train_receipt']])
        receipt_links(replay_receipt, 'replay', config['stable_fingerprint_sha256'], [item['train_receipt'], item['score_receipt']])
        side = json.loads(sidecar.read_text(encoding='utf8'))
        expected = {'weights_sha256': digest(weight), 'prediction_sha256': digest(pred),
                    'stable_fingerprint_sha256': config['stable_fingerprint_sha256'],
                    'package_sha256': config['package_sha256'], 'batch_size': config['batch_size'], 'batch_star': config['batch_size'], 'rows': 1000,
                    'run_id': RUN_ID, 'seed': seed, 'arm': 'C', 'pipeline': 'direct', 'split': 'val', 'purpose': 'formal-val',
                    'training_receipt_sha256': item['train_receipt']['sha256'], 'registration_sha256': config['registration']['sha256'], 'decision_sha256': config['decision']['sha256']}
        if any(side.get(k) != v for k, v in expected.items()):
            raise ValueError('Invalid prediction sidecar')
        rep = json.loads(replay.read_text(encoding='utf8'))
        if any(rep.get(k) != v for k, v in {'status': 'pass', 'run_id': RUN_ID, 'seed': seed, 'batch_size': config['batch_size'], 'batch_star': config['batch_size'], 'prediction_sha256': digest(pred), 'weights_sha256': digest(weight), 'first_batch_rows': config['batch_size'], 'tail_batch_rows': 1000 % config['batch_size'], 'sidecar_sha256': digest(sidecar), 'training_receipt_sha256': item['train_receipt']['sha256'], 'stable_fingerprint_sha256': config['stable_fingerprint_sha256'], 'package_sha256': config['package_sha256']}.items()):
            raise ValueError('Invalid replay evidence')
        scores = read_predictions(pred, ordered, labels, seed)
        results[str(seed)] = {**calculate(ordered, labels, scores), 'prediction_sha256': digest(pred),
                              'weights_sha256': digest(weight), 'replay_sha256': digest(replay)}
    result = {'status': 'pass' if all(v['status'] == 'pass' for v in results.values()) else 'fail',
              'run_id': RUN_ID, 'configuration_sha256': digest(config_path), 'val_manifest_sha256': MANIFEST_HASH,
              'val_ids_sha256': IDS_HASH, 'metrics_sha256': METRICS_HASH, 'seeds': results}
    with Path(out).open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = run(a.config, a.out)
    if result['status'] != 'pass':
        raise SystemExit('Development gate failed; stop')


if __name__ == '__main__':
    main()
