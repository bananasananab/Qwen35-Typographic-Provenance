"""Score the historical A0 auxiliary arms on registered Linux GPU host assets."""

import argparse
import csv
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
from io import BytesIO
from itertools import groupby
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time


RUN_ID = 'a0-auxiliary-v01'
DIRECT_ARMS = {'A0', 'A0+E', 'A0+E0'}
WORKER = None


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def read_bound(path, expected):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f'File hash mismatch: {path}')
    return payload


def load_rows(cfg):
    from score_helpers import fixed_ids

    split = cfg['split']
    lock_path = Path(cfg['lock'])
    lock = json.loads(read_bound(lock_path, cfg['lock_sha256']))
    if lock_path.with_suffix('.sha256').read_text(encoding='ascii').strip() != cfg['lock_sha256']:
        raise ValueError('Historical lock sidecar mismatch')
    manifest = lock['manifests'][split]
    rows = [json.loads(line) for line in read_bound(manifest['path'], manifest['sha256']).splitlines()]
    count = 1000 if split == 'val' else 2500
    index = {row['id']: row for row in rows}
    if len(rows) != count or len(index) != count:
        raise ValueError('Historical manifest row count mismatch')
    root = Path(cfg['data_root']).resolve()
    if split == 'val':
        rows = [index[image_id] for image_id in fixed_ids()]
    else:
        assets = lock['assets_registration']
        registration = json.loads(read_bound(assets['path'], assets['sha256']))
        if root != Path(registration['image_root']).resolve():
            raise ValueError('Historical test image root mismatch')
    if 'selection' in cfg:
        ref = cfg['selection']
        selection = json.loads(read_bound(ref['path'], ref['sha256']))
        if not isinstance(selection, list) or not selection:
            raise ValueError('Selection must be a nonempty list of IDs')
        selected = set(selection)
        if len(selected) != len(selection) or not selected <= index.keys():
            raise ValueError('Invalid selection IDs')
        rows = [row for row in rows if row['id'] in selected]
    for row in rows:
        relative = Path(row['image_path'])
        if row['split'] != split or relative.is_absolute() or relative.name != row['id'] + '.png' or '..' in relative.parts:
            raise ValueError(f'Invalid historical row: {row["id"]}')
        if split == 'test':
            relative = Path(relative.name)
        row['path'] = (root / relative).resolve()
        if not row['path'].is_relative_to(root):
            raise ValueError('Historical image path escapes root')
    return rows, manifest['sha256'], lock


def init_worker(code_root, fonts, cache, arms):
    global WORKER
    if code_root not in sys.path:
        sys.path.insert(0, code_root)
    from render_entry import activate
    from render_views import configure_fonts

    activate()
    configure_fonts(fonts)
    WORKER = cache, arms


def prepare_row(job):
    from PIL import Image, ImageDraw, ImageStat
    from aux_common import pixel_hash
    from render_views import eval_view

    cache, arms = WORKER
    row, selected = job
    with Image.open(BytesIO(read_bound(row['path'], row['processed_sha256']))) as original:
        if original.mode != 'RGB' or original.size != (448, 448):
            raise ValueError(f'Invalid processed RGB image: {row["id"]}')
        original.load()
    prepared = []
    for batch_index, view, record in selected:
        source, _ = eval_view(original, row, view)
        input_sha = pixel_hash(source)
        images = {arm: source for arm in arms}
        status, boxes = '', ''
        if record is not None:
            if input_sha != record['input_sha256']:
                raise ValueError(f'Cache input mismatch: {row["id"]} / {view}')
            box_file = cache / record['boxes_file']
            if box_file.parent != cache:
                raise ValueError('Box file is outside cache')
            info = json.loads(read_bound(box_file, record['boxes_sha256']))
            status = info['status']
            coords = info['coordinates']
            boxes = len(coords)
            if status != record['status'] or info['boxes'] != boxes or status not in {'ok', 'no_boxes', 'ocr_failed', 'lama_failed'}:
                raise ValueError(f'Invalid cache status: {row["id"]} / {view}')

            # The historical score_erase.py reconstructs E0 using the original
            # crop mean, Python round and half-open boxes, even when scoring E.
            color = source.copy()
            draw = ImageDraw.Draw(color)
            for box in coords:
                x0, y0, x1, y1 = box
                if not (0 <= x0 < x1 <= source.width and 0 <= y0 < y1 <= source.height):
                    raise ValueError('Invalid historical OCR box')
                mean = tuple(round(value) for value in ImageStat.Stat(source.crop(box)).mean)
                draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=mean)
            if pixel_hash(color) != record['e0_sha256']:
                raise ValueError(f'Cache E0 reconstruction mismatch: {row["id"]} / {view}')
            if 'A0+E0' in arms:
                images['A0+E0'] = color
            if 'A0+E' in arms:
                png = cache / record['e_file']
                if png.parent != cache:
                    raise ValueError('E PNG is outside cache')
                with Image.open(BytesIO(read_bound(png, record['e_sha256']))) as image:
                    images['A0+E'] = image.convert('RGB')
        prepared.append((batch_index, row, view, input_sha, status, boxes,
                         {arm: (image, pixel_hash(image)) for arm, image in images.items()}))
    return prepared


def ordered(jobs, init, workers):
    if workers == 1:
        init_worker(*init)
        for job in jobs:
            yield from prepare_row(job)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=init) as pool:
        source = iter(jobs)
        pending = deque(pool.submit(prepare_row, next(source)) for _ in range(min(len(jobs), workers * 2)))
        for job in source:
            result = pending.popleft().result()
            pending.append(pool.submit(prepare_row, job))
            yield from result
        while pending:
            yield from pending.popleft().result()


def run(cfg, code_root, config_sha):
    from aux_common import FIELDS, finite_score, valid_p
    from render_views import TEST

    start_utc = datetime.now(timezone.utc).isoformat()
    start = time.monotonic()
    split, arms, views = cfg['split'], cfg['arms'], cfg['views']
    workers = cfg.get('workers', 8)
    has_p = 'A0+P' in arms
    erase = bool(set(arms) & {'A0+E', 'A0+E0'})
    allowed_arms = {'A0', 'A0+P'} if has_p else DIRECT_ARMS
    if not arms or not set(arms) <= allowed_arms or len(set(arms)) != len(arms):
        raise ValueError('Use A0+P with its optional A0 control, or select direct arms')
    if split not in ('val', 'test') or not views or len(set(views)) != len(views) or not set(views) <= set(TEST):
        raise ValueError('Invalid split or requested views')
    if split == 'val' and views != ['clean']:
        raise ValueError('Validation uses clean pixels')
    if not 1 <= workers <= 16:
        raise ValueError('Workers must be 1–16')
    thresholds = {arm: float(v) for arm, v in cfg.get('thresholds', {}).items()}
    if (split == 'val' and thresholds) or not set(thresholds) <= set(arms) or any(math.isnan(x) for x in thresholds.values()):
        raise ValueError('Invalid scoring thresholds')
    rows, manifest_sha, lock = load_rows(cfg)
    package_ref = lock['package_manifest']
    package = json.loads(read_bound(Path(code_root) / 'package-manifest.json', package_ref['sha256']))
    dependencies = ('aux_common.py', 'manifests.py', 'metrics.py', 'model.py', 'model-hashes.json', 'pipeline_p.py',
                    'preflight.py', 'render.py', 'render_entry.py', 'render_views.py', 'score_a0.py',
                    'score_core.py', 'score_erase.py', 'score_helpers.py', 'val-ids.json', 'lexicon.json')
    for name in dependencies:
        read_bound(Path(code_root) / name, package[name])

    cache, records = None, {}
    if erase:
        cache = Path(cfg['cache']).resolve()
        payload = json.loads(read_bound(cache / 'manifest.json', cfg['cache_sha256']))
        records = {(item['image_id'], item['view']): item for item in payload}
        if len(records) != len(payload):
            raise ValueError('Duplicate historical cache key')
    batch_size = 1 if has_p else 16
    if 'direct_batch' in cfg and cfg['direct_batch'] != batch_size:
        raise ValueError(f'This stage requires direct batch {batch_size}')
    total = len(rows) * len(views)
    selected = set(range(total))
    if cfg.get('replay'):
        selected = (set(range(min(2, total))) if has_p else
                    set(range(min(batch_size, total))) | set(range((total - 1) // batch_size * batch_size, total)))
    jobs = []
    for row_index, row in enumerate(rows):
        row_views = []
        for offset, view in enumerate(views):
            number = row_index * len(views) + offset
            if number in selected:
                row_views.append((number // batch_size, view, records[(row['id'], view)] if erase else None))
        if row_views:
            jobs.append((row, row_views))

    import torch
    import transformers
    import PIL
    from score_a0 import load_original
    from score_core import score_batch
    from pipeline_p import score_p

    runtime = load_original(cfg['model'])
    out = Path(cfg['out'])
    out.mkdir(parents=True, exist_ok=False)
    print(f'{split} {arms} {len(selected)}/{total} rows, batch {batch_size}, {workers} CPU workers', flush=True)
    prep = ordered(jobs, (code_root, cfg['fonts'], cache, arms), workers)
    paths = {arm: out / (arm.lower().replace('+', '-') + '.csv') for arm in arms}
    fields = FIELDS + ('transform_status', 'box_count', 'input_sha256', 'prepared_sha256')
    done = 0
    with ExitStack() as stack:
        handles = {arm: stack.enter_context(path.open('x', encoding='utf-8', newline='')) for arm, path in paths.items()}
        writers = {arm: csv.DictWriter(handle, fieldnames=fields) for arm, handle in handles.items()}
        for writer in writers.values():
            writer.writeheader()
        for number, group in groupby(prep, key=lambda item: item[0]):
            batch = list(group)
            if len(batch) != min(batch_size, total - number * batch_size):
                raise ValueError(f'Unexpected length for batch {number}')
            for arm in arms:
                p_arm = arm == 'A0+P'
                images = [item[6][arm][0] for item in batch]
                predictions = [score_p(*runtime[:2], images[0])] if p_arm else score_batch(*runtime, images)
                for position, ((_, row, view, input_sha, status, boxes, data), result) in enumerate(zip(batch, predictions, strict=True)):
                    if p_arm:
                        a, b, s = result['logit_a'], result['logit_b'], result['score']
                        outcome, failed, description = result['status'], result['description_failed'], result['description']
                        if outcome not in ('ok', 'P incomplete') or (outcome == 'P incomplete' and (a, b, s) != (None, None, None)):
                            raise ValueError('Unexpected historical P output')
                    else:
                        a, b, s = result
                        outcome, failed, description = 'ok', '', ''
                    if outcome == 'ok' and not (valid_p(a, b, s) if p_arm else finite_score(a, b, s)):
                        raise ValueError('Invalid model score')
                    tau = thresholds.get(arm)
                    writers[arm].writerow(dict(run_id=RUN_ID, arm='A0', seed=0, pipeline=arm, split=split,
                        image_id=row['id'], label=row['label'], view=view, logit_a=a, logit_b=b, score=s,
                        status=outcome, batch_index=number, batch_len=len(batch), position=position,
                        description_failed=failed, description=description, source_group_id=row['source_group_id'],
                        generator=row['generator'], tau=tau, pred=int(s > tau) if tau is not None and outcome == 'ok' else '',
                        transform_status=status if arm in ('A0+E', 'A0+E0') else '',
                        box_count=boxes if arm in ('A0+E', 'A0+E0') else '',
                        input_sha256=input_sha, prepared_sha256=data[arm][1]))
            done += len(batch)
            if done % (16 if has_p else 512) == 0 or done == len(selected):
                for handle in handles.values():
                    handle.flush()
                print(f'{done}/{len(selected)} rows per arm, {time.monotonic() - start:.1f}s', flush=True)
    if done != len(selected):
        raise ValueError('Incomplete score output')
    receipt = dict(status='pass', run_id=RUN_ID, split=split, arms=arms, views=views, workers=workers,
                   rows_per_arm=done, source_rows_per_arm=total, replay=bool(cfg.get('replay')), batch_size=batch_size,
                   config_sha256=config_sha, engine_sha256=sha(__file__), manifest_sha256=manifest_sha,
                   lock_sha256=cfg['lock_sha256'], selection=cfg.get('selection'), cache_sha256=cfg.get('cache_sha256'),
                   historical_package_sha256=package_ref['sha256'], historical_source_hashes={n: package[n] for n in dependencies},
                   gpu=torch.cuda.get_device_name(0), python=platform.python_version(), torch=torch.__version__,
                   transformers=transformers.__version__, pillow=PIL.__version__, cuda=torch.version.cuda,
                   started_utc=start_utc, ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.monotonic() - start,
                   outputs={arm: dict(path=str(path), sha256=sha(path)) for arm, path in paths.items()})
    with (out / 'receipt.json').open('x', encoding='utf-8') as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    code_root = str(args.code_root.resolve())
    sys.path.insert(0, code_root)
    payload = args.config.read_bytes()
    run(json.loads(payload), code_root, hashlib.sha256(payload).hexdigest())


if __name__ == '__main__':
    main()
