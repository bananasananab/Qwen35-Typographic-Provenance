"""Extract nine frozen old readout logit slices and their §6.6 smoke input evidence."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from inputs import HERE, MODELS, OLD_META, bound, dump, jsonl, load, ref

WORK = HERE.parents[1]
ROUTING = WORK / 'new-image-routing-v01'
SMOKE = ROUTING / 'smoke-result'
SMOKE_INPUT = ROUTING / 'producer/smoke-input-v01'
READOUT = ('answer-readout-v01', 'readout-seed-replication-v01')
MANIFESTS = (
    'e640d8524534a9b79f4a527562c4c7b565d110068e2505e20b73cdc9895bbd85',
    '96262e96a4d145d0c57e781bd2d2bd4ccb2b4396dda224f0f46c5cd73b7439bc',
)
SMOKE_SHA = 'ed9adfc5d1a2c3771dca10714777ffa085bd28e2f7b6dd8fde739d3e5d6678fe'
SCHEDULE_SHA = '5734c9a2b3dbbf065a3b95c0030db9bf35054d045fc3c3489925c58b3b157ba2'
STARTS = (0, 6992, 7008, 7168, 20000, 20016, 20032)


def make(output):
    smoke_path = bound({'path': SMOKE / 'score-receipt.json', 'sha256': SMOKE_SHA})
    smoke = load(smoke_path)
    files = {Path(item['path']).name: {**item, 'path': str(SMOKE / Path(item['path']).name)}
             for item in smoke['files']}
    render_path = bound(files['render-rows.jsonl'])
    batch_path = bound(files['batch-records.jsonl'])
    logit_path = bound(files['logits.npy'])
    schedule_path = bound({'path': SMOKE_INPUT / 'schedule.jsonl', 'sha256': SCHEDULE_SHA})
    schedule = jsonl(schedule_path)
    render = jsonl(render_path)
    batch_rows = jsonl(batch_path)
    starts = [k for start in STARTS for k in range(start, start + 16)]
    if len(render) != 112 or [row['index'] for row in schedule] != starts:
        raise ValueError('Unexpected historical batch selection')
    keys = ('image_id', 'source_group_id', 'generator', 'label', 'view', 'family', 'assertion_direction')
    for i, (first, second) in enumerate(zip(schedule, render, strict=True)):
        if first['index'] != second['old_index'] or second['global_index'] != i or any(first[k] != second[k] for k in keys):
            raise ValueError('Smoke view is inconsistent with its old schedule')
    batch_fields = ('processor_sha256', 'processor_tensors')
    batches = []
    for i, start in enumerate(STARTS):
        batch = {key: batch_rows[i][key] for key in batch_fields}
        for offset in (0, 7, 14):
            row = batch_rows[offset + i]
            if row['global_indices'] != list(range(i * 16, (i + 1) * 16)) or any(
                row[k] != batch[k] for k in batch_fields
            ):
                raise ValueError('Smoke processor fields are inconsistent across C')
        batches.append(dict(batch, start=start))

    model_rows = {}
    manifest_paths = [
        bound({'path': WORK / directory / 'cloud-run/feature-manifest.json', 'sha256': digest})
        for directory, digest in zip(READOUT, MANIFESTS, strict=True)
    ]
    old_map = jsonl(bound({'path': manifest_paths[0].parent / 'rows.jsonl',
                           'sha256': '70d984a2c79cfafaa844f54ba729a148e16867a9c84e114cf7a3155367ddf8de'}))
    if any(old_map[row['index']] != row for row in schedule):
        raise ValueError('Historical readout row identity mismatch')
    old_c = np.load(logit_path, allow_pickle=False)
    for model_id in MODELS:
        arm, seed = model_id.split('-')
        manifest_path = manifest_paths[int(seed != '20261111')]
        files = {item['path']: item for item in load(manifest_path)['files']}
        stem = arm.lower() if seed == '20261111' else f'{arm.lower()}-{seed}'
        ref_key = stem + '-scores.csv'
        path = bound({**files[ref_key], 'path': str(manifest_path.parent / ref_key)})
        with path.open(encoding='utf-8-sig', newline='') as stream:
            scores = list(csv.DictReader(stream))
        logits = []
        for i in starts:
            line = scores[i]
            a, b, score = (float(line[k]) for k in ('logit_a', 'logit_b', 'score'))
            if int(line['index']) != i or not (math.isfinite(a) and math.isfinite(b)) or score != b - a:
                raise ValueError(f'Invalid old readout row {model_id}/{i}')
            logits.append([a, b, score])
        if arm == 'C' and not np.array_equal(np.asarray(logits)[:, :2], old_c[MODELS.index(model_id)]):
            raise ValueError(f'Old readout and §6.6 old C smoke A/B logits differ for {model_id}')
        model_rows[model_id] = {'logits': logits, 'source': ref(path)}
    dump(output, {'rows': [dict({k: row[k] for k in OLD_META}, view_index=row['old_index']) for row in render],
                  'batches': batches, 'models': model_rows,
                  'source_refs': list(map(ref, [smoke_path, schedule_path, render_path, batch_path,
                                               logit_path, *manifest_paths]))})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('output', type=Path)
    make(cli.parse_args().output)
