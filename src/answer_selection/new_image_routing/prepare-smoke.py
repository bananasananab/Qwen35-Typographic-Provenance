"""Select and document exact batches from the already exposed readout run."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

from score import BATCH_SIZE, ROOT, SEEDS, check_ref, path_ref, read_rows, write_line


HISTORICAL_FILES = {
    'scores': ('outputs/per-image-correction-views-v01.csv.gz',
               '75e12128a09ed9ec08cd99dfbe3568cf3ed1f4dce5d5d60658b7f351d0e564ef'),
    'rows': ('runs/answer-readout-v01/cloud-run/rows.jsonl',
             '70d984a2c79cfafaa844f54ba729a148e16867a9c84e114cf7a3155367ddf8de'),
    'val': ('src/core/manifest-val.jsonl',
            '3997f8ac409d9d756da80fdadeffcccbafdd9bd2d37e19a517d6ee623542bb34'),
    'test': ('runs/typo-defense/data-v01/manifest-test.jsonl',
             'fd835993e557b0532bcdd9049a078206fffcef9a26bb6560455d0b181dce5669'),
}


def prepare(output):
    paths = {key: check_ref({'path': path, 'sha256': digest})
             for key, (path, digest) in HISTORICAL_FILES.items()}
    rows = read_rows(paths['rows'])
    groups = {}
    with gzip.open(paths['scores'], 'rt', encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['condition'] not in ('H', 'I') or row['native_pred'] == row['head_pred']:
                continue
            key = (int(row['seed']), int(row['label']), row['condition'])
            index = int(row['global_index'])
            old = rows[index]
            if (old['index'] != index or old['source_group_id'] != row['source_group_id']
                    or old['view'] != row['view'] or old['label'] != int(row['label'])):
                raise ValueError(f'Historical disagreement row map mismatch at {index}')
            if key not in groups or index < groups[key]:
                groups[key] = index
    expected = {(seed, label, condition) for seed in SEEDS for label in (0, 1) for condition in ('H', 'I')}
    if set(groups) != expected:
        raise ValueError('Historical smoke does not cover every seed, class and H/I cell')
    starts = sorted({0, *(index // BATCH_SIZE * BATCH_SIZE for index in groups.values())})
    schedule = [row for start in starts for row in rows[start:start + BATCH_SIZE]]
    if len(schedule) != BATCH_SIZE * len(starts):
        raise ValueError('A historical smoke batch is incomplete')
    sources = {(source['split'], source['id']): source for kind in ('val', 'test')
               for source in read_rows(paths[kind]) if source['generator'] in ('real', 'stable_diffusion_v_1_4')}
    selected = {}
    for row in schedule:
        key = (row['split'], row['image_id'])
        source = sources[key]
        if any(source[field] != row[field] for field in ('label', 'generator', 'source_group_id')):
            raise ValueError(f'Historical canonical source mismatch for {key}')
        if key not in selected:
            check_ref({'path': source['image_path'], 'sha256': source['processed_sha256']})
            selected[key] = source

    output.mkdir(parents=True, exist_ok=False)
    for name, items in (('manifest.jsonl', selected.values()), ('schedule.jsonl', schedule)):
        with (output / name).open('x', encoding='utf-8', newline='\n') as stream:
            for item in items:
                write_line(stream, item)
    counts = dict(Counter(item['generator'] for item in selected.values()))
    with (output / 'preparation.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump({'source_counts': counts, 'batch_starts': starts, 'views_per_seed': len(schedule),
                   'score_plus_replay_image_forwards': 2 * len(SEEDS) * len(schedule),
                   'selected_anchors': [{'seed': seed, 'label': label, 'condition': condition, 'index': index}
                                        for (seed, label, condition), index in sorted(groups.items())],
                   'historical_inputs': [path_ref(path) for path in paths.values()],
                   'new_files': [path_ref(output / filename) for filename in ('manifest.jsonl', 'schedule.jsonl')]},
                  stream, indent=2)
        stream.write('\n')
    print(f'{len(selected)} old source images, {len(starts)} complete old batches, {len(schedule)} old views per seed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    prepare(args.output.resolve())
