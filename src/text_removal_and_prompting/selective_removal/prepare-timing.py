"""Materialize the frozen timing views, checking pixels against the prior run."""

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

VIEWS = ('U2-assert-real', 'U2-assert-generated')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prepare(args):
    started = time.perf_counter_ns()
    if digest(args.release) != args.release_sha256:
        raise ValueError('Timing release hash mismatch')
    release = json.loads(args.release.read_text(encoding='utf-8'))
    sys.path.insert(0, str(Path(release['score_code'])))
    from score import initialize_renderer, read_rows, render, rendered, write_line

    sources_path = Path(release['source_manifest'])
    reference_path = Path(release['reference_render_rows'])
    for path, expected in ((sources_path, release['source_manifest_sha256']),
                           (reference_path, release['reference_render_rows_sha256'])):
        if digest(path) != expected:
            raise ValueError(f'Frozen source metadata hash mismatch: {path}')
    sources = read_rows(sources_path)
    old_pixels = {(row['image_id'], row['view']): row['pixel_sha256']
                  for row in read_rows(reference_path) if row['view'] in VIEWS}
    choices = []
    salt = release['sample_namespace']
    for generator in ('real', 'stable_diffusion_v_1_4'):
        eligible = [row for row in sources if row['generator'] == generator]
        by_hash = sorted(eligible, key=lambda row: (hashlib.sha256(
            (salt + row['source_group_id']).encode('utf-8')).digest(), row['source_group_id']))
        count = release['timing_per_source']
        warm_count = release['warmup_per_source']
        choices.extend((partition, row) for partition, subset in (
            ('timing', by_hash[:count]), ('warmup', by_hash[count:count + warm_count])) for row in subset)
    choices.sort(key=lambda item: (item[0], item[1]['source_group_id']))
    partitions = {row['id']: partition for partition, row in choices}
    jobs = [({**row, 'image_path': str(Path(release['source_root']) / row['image_path'])},
             tuple((view, None) for view in VIEWS)) for _, row in choices]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    with ProcessPoolExecutor(max_workers=release['decode_workers'],
                             mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_renderer,
                             initargs=(Path(release['fonts_root']),)) as pool:
        for number, (image, row) in enumerate(rendered(pool, jobs, release['decode_workers'])):
            key = (row['image_id'], row['view'])
            if row['pixel_sha256'] != old_pixels[key]:
                raise ValueError(f'Rendered view differs from the frozen new-image pixels: {key}')
            target = args.output / f'{number:04d}.png'
            image.save(target, format='PNG')
            records.append({'partition': partitions[row['image_id']], 'image_id': row['image_id'],
                            'source_group_id': row['source_group_id'], 'view': row['view'],
                            'pixel_sha256': row['pixel_sha256'], 'file': target.name, 'sha256': digest(target)})
    records.sort(key=lambda row: (row['partition'], hashlib.sha256(
        (release['order_namespace'] + row['source_group_id'] + '|' + row['view']).encode('utf-8')).digest(),
        row['source_group_id'], row['view']))
    with (args.output / 'input-index.jsonl').open('x', encoding='utf-8') as index:
        for row in records:
            write_line(index, row)
    (args.output / 'preparation.json').write_text(json.dumps({
        'release_sha256': args.release_sha256, 'input_index_sha256': digest(args.output / 'input-index.jsonl'),
        'timing_views': 4 * count, 'warmup_views': 4 * warm_count,
        'render_and_verify_ns': time.perf_counter_ns() - started,
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args())
