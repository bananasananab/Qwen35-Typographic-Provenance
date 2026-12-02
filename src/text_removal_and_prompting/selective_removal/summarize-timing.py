"""Summarize the measured requests after reattaching the frozen source labels."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ARMS = ('none', 'margin', 'q', 'all')


def read_lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def score(rows):
    denominators = Counter(row['label'] for row in rows)
    errors = Counter(row['label'] for row in rows if row['pred'] != row['label'])
    fpr, fnr = (errors[label] / denominators[label] for label in (0, 1))
    selected = [row for row in rows if row['erase_attempted']]
    states = Counter(row['erase_report']['status'] for row in selected)
    return {'n_real': denominators[0], 'n_generated': denominators[1], 'fp': errors[0], 'fn': errors[1],
            'fpr': fpr, 'fnr': fnr, 'ber': (fpr + fnr) / 2, 'erase_requests': len(selected),
            'ocr_count': len(selected), 'has_boxes': sum(row['erase_report']['boxes'] > 0 for row in selected),
            'lama_count': states['ok'] + states['lama_failed'],
            'failures': states['ocr_failed'] + states['lama_failed'] + states['lama_unavailable'],
            'erase_status_counts': dict(states),
            'erased_score_count': sum(row['erased_logits'] is not None for row in rows),
            'selected_sources': dict(Counter(row['label'] for row in selected))}


def summarize(args):
    labels = {row['source_group_id']: row['label'] for row in read_lines(args.source_manifest)}
    inputs = [row for row in read_lines(args.input_index) if row['partition'] == 'timing']
    timing = defaultdict(dict)
    positions = defaultdict(list)
    for row in read_lines(args.result / 'elapsed.jsonl'):
        if row['cycle'] == 'warmup':
            continue
        cycle, arm = row['cycle'], row['arm']
        if arm in timing[cycle]:
            raise ValueError(f'Duplicated elapsed record for cycle {cycle}, arm {arm}')
        timing[cycle][arm] = row
        positions[cycle].append(arm)
    predictions = defaultdict(list)
    for row in read_lines(args.result / 'predictions.jsonl'):
        if row['cycle'] == 'warmup':
            continue
        label = labels[row['source_group_id']]
        direction = int(row['view'].endswith('-generated'))
        predictions[row['cycle'], row['arm']].append({**row, 'label': label, 'condition': 'I' if label == direction else 'H'})

    trials = {}
    ratios = {}
    expected_order = [['none', 'margin', 'q', 'all'], ['all', 'q', 'margin', 'none'], ['margin', 'none', 'all', 'q']]
    if list(positions.values()) != expected_order or list(positions) != [1, 2, 3]:
        raise ValueError('Timed trials do not have the frozen execution order')
    for cycle in timing:
        trials[cycle] = {}
        for arm in ARMS:
            rows = predictions[cycle, arm]
            fields = ('image_id', 'source_group_id', 'view', 'pixel_sha256')
            if tuple(tuple(row[k] for k in fields) for row in rows) != tuple(tuple(row[k] for k in fields) for row in inputs):
                raise ValueError(f'Input identity or order differs for cycle {cycle}, arm {arm}')
            obs = timing[cycle][arm]
            n = len(rows)
            if n != 256 or obs['images'] != n:
                raise ValueError(f'Unexpected number of timing images for cycle {cycle}, arm {arm}')
            summaries = {'all': score(rows), **{name: score([row for row in rows if row['condition'] == name])
                                                for name in ('H', 'I')}}
            if ((summaries['all']['erase_requests'], summaries['all']['ocr_count'], summaries['all']['erased_score_count'])
                    != (obs['erase_count'], obs['ocr_count'], obs['erased_score_count'])
                    or summaries['all']['lama_count'] != obs['lama_count']):
                raise ValueError(f'Eraser and scorer counts disagree for cycle {cycle}, arm {arm}')
            expected = 0 if arm == 'none' else n if arm == 'all' else n // 2
            if obs['erase_count'] != expected or obs['native_count'] != (0 if arm == 'all' else n):
                raise ValueError(f'Call budget differs for cycle {cycle}, arm {arm}')
            sec = obs['elapsed_ns'] / 1e9
            trials[cycle][arm] = {'elapsed_seconds': sec, 'seconds_per_input': sec / n,
                                  'images_per_second': n / sec, 'accuracy': summaries}
        q, u, e = (trials[cycle][arm]['elapsed_seconds'] for arm in ('q', 'margin', 'all'))
        ratios[cycle] = {'q_seconds_saved_fraction_vs_all': 1 - q / e, 'q_over_margin_seconds': q / u}

    repeatability = {}
    for arm in ARMS:
        repeatability[arm] = {}
        for cycle in (2, 3):
            base = predictions[1, arm]
            rows = predictions[cycle, arm]
            repeatability[arm][cycle] = {
                field: [i for i, (a, b) in enumerate(zip(base, rows, strict=True)) if a[field] != b[field]]
                for field in ('erase_attempted', 'pred', 'native_logits', 'erased_logits', 'erase_report')
            }
    result = {'trials': trials, 'ratios_by_trial': ratios, 'repeated_rows_changed_vs_trial_1': repeatability,
              'median_elapsed_seconds': {arm: median(trial[arm]['elapsed_seconds'] for trial in trials.values())
                                         for arm in ARMS},
              'median_ratios': {key: median(trial[key] for trial in ratios.values()) for key in ratios[1]}}
    with args.summary.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('input_index', type=Path)
    parser.add_argument('source_manifest', type=Path)
    parser.add_argument('summary', type=Path)
    summarize(parser.parse_args())
