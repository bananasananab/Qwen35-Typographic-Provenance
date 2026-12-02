"""Compare the approved smoke outputs with the same slots of the historical run."""

import argparse
import csv
import json
import sys
from pathlib import Path

from score import ARMS, MODELS, READOUT, ROOT, SEEDS, check_ref, numerical_model, read_json, read_rows, score_values, sha
import numpy as np


HISTORICAL = {
    'answer-readout-v01': 'e640d8524534a9b79f4a527562c4c7b565d110068e2505e20b73cdc9895bbd85',
    'readout-seed-replication-v01': '96262e96a4d145d0c57e781bd2d2bd4ccb2b4396dda224f0f46c5cd73b7439bc',
}
CONTINUOUS = ('logit_a', 'logit_b', 'native_margin', 'head_margin', 'rA', 'q')
DECISIONS = ('native_pred', 'head_pred', *ARMS)


def compare(rule_lock, smoke, output):
    sys.path.insert(0, str(READOUT))
    from readout_fit import predict

    receipt_path = smoke / 'score-receipt.json'
    receipt = read_json(receipt_path)
    if receipt['status'] != 'pass' or receipt['stage'] != 'smoke' or sha(rule_lock) != receipt['rule_lock_sha256']:
        raise ValueError('Mock or unrelated score receipt')
    by_name = {Path(item['path']).name: {**item, 'path': str(smoke / Path(item['path']).name)}
               for item in receipt['files']}
    rows = read_rows(check_ref(by_name['render-rows.jsonl']))
    old_indices = np.array([row['old_index'] for row in rows])
    new_logits = np.load(check_ref(by_name['logits.npy']), mmap_mode='r', allow_pickle=False)
    new_states = np.load(check_ref(by_name['states-l8-l16-bf16.npy']), mmap_mode='r', allow_pickle=False)
    old_map = read_rows(check_ref({'path': 'runs/answer-readout-v01/cloud-run/rows.jsonl',
                                  'sha256': '70d984a2c79cfafaa844f54ba729a148e16867a9c84e114cf7a3155367ddf8de'}))
    if (new_logits.shape != (3, len(rows), 2) or new_states.shape != (3, len(rows), 2, 2048)
            or list(receipt['model_ids']) != list(MODELS) or len(old_indices) != len(set(old_indices))):
        raise ValueError('Raw smoke axis or shape mismatch')
    for i, row in enumerate(rows):
        old = old_map[row['old_index']]
        if row['global_index'] != i or any(row[key] != old[key] for key in (
                'image_id', 'source_group_id', 'generator', 'label', 'view', 'family', 'assertion_direction')):
            raise ValueError('Historical smoke row identity mismatch')

    rules = read_json(rule_lock)
    by_model = {}
    per_row = []
    for mi, (name, seed) in enumerate(zip(MODELS, SEEDS, strict=True)):
        directory = next(iter(HISTORICAL)) if mi == 0 else 'readout-seed-replication-v01'
        path = ROOT / 'runs' / directory / 'cloud-run'
        old_manifest = read_json(check_ref({'path': str(path / 'feature-manifest.json'),
                                           'sha256': HISTORICAL[directory]}))
        old_files = {item['path']: {**item, 'path': str(path / item['path'])}
                     for item in old_manifest['files']}
        stem = 'c' if mi == 0 else f'c-{seed}'
        old_bits = np.load(check_ref(old_files[stem + '-language.npy']), mmap_mode='r', allow_pickle=False)[old_indices, :2]
        with check_ref(old_files[stem + '-scores.csv']).open(encoding='utf-8', newline='') as stream:
            old_scores = list(csv.DictReader(stream))
        selected = [old_scores[i] for i in old_indices]
        if [int(row['index']) for row in selected] != old_indices.tolist():
            raise ValueError('Historical raw logits axis mismatch')
        old_logits = np.array([[float(row['logit_a']), float(row['logit_b'])] for row in selected], dtype='<f4')
        model = numerical_model(rules['models'][name])
        old = score_values(old_logits, old_bits, model, predict)
        new = score_values(new_logits[mi], new_states[mi], model, predict)
        if not np.array_equal(old['native_score'], [float(row['score']) for row in selected]):
            raise ValueError('Historical B−A does not reproduce the source score')
        changed_bits = np.count_nonzero(old_bits != new_states[mi], axis=2)
        old_float = (old_bits.astype('<u4') << 16).view('<f4').astype(np.float64)
        new_float = (new_states[mi].astype('<u4') << 16).view('<f4').astype(np.float64)
        state_delta = np.max(np.abs(new_float - old_float), axis=2)
        by_model[name] = {
            'continuous_max_abs': {field: float(np.max(np.abs(new[field] - old[field]))) for field in CONTINUOUS},
            'decisions_changed': {field: int(np.count_nonzero(new[field] != old[field])) for field in DECISIONS},
            'state_coordinates_changed': changed_bits.sum(axis=0).tolist(),
            'state_rows_changed': np.count_nonzero(changed_bits, axis=0).tolist(),
            'state_max_abs': state_delta.max(axis=0).tolist(),
            'route_continuous_max_abs_on_joint_disagreements': {},
        }
        for arm in ARMS:
            scores = [(a, b) for a, b in zip(old[f'{arm}_score'], new[f'{arm}_score'], strict=True)
                      if a is not None and b is not None]
            by_model[name]['route_continuous_max_abs_on_joint_disagreements'][arm] = (
                max(abs(a - b) for a, b in scores) if scores else None)
        for i, row in enumerate(rows):
            fields = (*CONTINUOUS, *DECISIONS, *(f'{arm}_score' for arm in ARMS))
            per_row.append({'seed': seed, 'old_index': row['old_index'], 'group': row['source_group_id'],
                            'view': row['view'], 'changed_state_coordinates': changed_bits[i].tolist(),
                            'max_abs_state_delta': state_delta[i].tolist(),
                            'old': {field: np.asarray(old[field][i]).item() for field in fields},
                            'new': {field: np.asarray(new[field][i]).item() for field in fields}})

    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump({'status': 'checked', 'smoke_receipt_sha256': sha(receipt_path),
                   'rule_lock_sha256': receipt['rule_lock_sha256'], 'views_per_seed': len(rows),
                   'state_order': ['L8', 'L16'], 'models': by_model, 'rows': per_row},
                  stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(sha(output), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rule_lock', type=Path)
    parser.add_argument('smoke', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    compare(args.rule_lock.resolve(), args.smoke.resolve(), args.output.resolve())
