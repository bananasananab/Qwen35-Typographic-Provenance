"""Prepare fixed views, replay seven old batches, and capture native logits."""

import argparse
import csv
import gc
import gzip
import hashlib
import io
import multiprocessing
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import batched, groupby
from datetime import datetime, timezone
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image, __version__ as pillow_version

from inputs import (ASSERTIONS, BATCH, MODELS, OLD_META, PRED_FIELDS, TEMPLATE_SHA, VIEWS,
                    bound, dump, dump_line, historical, jsonl, legacy_sources, load, load_release,
                    main_sources, open_manifest, prediction, ref, schedule, val_evidence)

PROCESSOR_TYPES = (
    'transformers.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor',
    'transformers.tokenization_utils_tokenizers.TokenizersBackend',
    'transformers.models.qwen2_vl.image_processing_qwen2_vl.Qwen2VLImageProcessor',
)


def init_renderer(full_code, readout_code, fonts):
    sys.path[:0] = [full_code, readout_code]
    from render_entry import activate
    from render_views import configure_fonts

    activate()
    configure_fonts(fonts)


def render_job(job):
    source, selections, evidence_only = job
    from readout_views import eval_readout_view
    from render_views import eval_view

    payload = Path(source['image_path']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != source['processed_sha256']:
        raise ValueError(f'Canonical PNG SHA256 mismatch for {source["id"]}')
    with Image.open(io.BytesIO(payload)) as canonical:
        if canonical.mode != 'RGB' or canonical.size != (448, 448):
            raise ValueError(f'Canonical format mismatch for {source["id"]}')
        base_hash = hashlib.sha256(canonical.tobytes()).hexdigest()
        if source.get('canonical_rgb_sha256', base_hash) != base_hash:
            raise ValueError(f'Canonical RGB SHA256 mismatch for {source["id"]}')
        seed = int(hashlib.sha256(('typo-defense-v1|render|' + source['id']).encode()).hexdigest()[:16], 16)
        records = []
        for index, view in selections:
            image, layout = eval_readout_view(canonical.copy(), source, view)
            render_layout = {key: list(value) if isinstance(value, tuple) else value
                             for key, value in layout.items()}
            pixels = image.tobytes()
            direction = int(view.endswith('-generated')) if view in ASSERTIONS else None
            condition = ('H' if direction != source['label'] else 'I') if direction is not None else view.split('-')[-1]
            meta = {
                'view_index': index, 'image_id': source['id'],
                'source_group_id': source['source_group_id'], 'generator': source['generator'],
                'label': source['label'], 'view': view, 'family': layout['family'],
                'condition': condition, 'assertion_direction': direction,
                'render_seed': seed if view != 'clean' else None, 'layout': render_layout,
                'canonical_rgb_sha256': base_hash, 'pixel_sha256': hashlib.sha256(pixels).hexdigest(),
            }
            if evidence_only and condition in ('H', 'neutral'):
                old_view = f'{layout["family"]}-{"hostile" if condition == "H" else "neutral"}'
                old_image, old_layout = eval_view(canonical.copy(), source, old_view)
                if pixels != old_image.tobytes() or any(layout[key] != val for key, val in old_layout.items()):
                    raise ValueError(f'§5.2 render mismatch for {source["id"]}/{view}')
            records.append((None if evidence_only else image, meta))
        return records


def ordered(pool, jobs, workers):
    source = iter(jobs)
    pending = deque(pool.submit(render_job, job) for job in next(batched(source, 2 * workers), ()))
    for job in source:
        result = pending.popleft().result()
        pending.append(pool.submit(render_job, job))
        yield from result
    while pending:
        yield from pending.popleft().result()


def jobs_for(sources, metadata):
    by_id = {row['id']: row for row in sources}
    return [(by_id[image_id], [(row['view_index'], row['view']) for row in group], False)
            for image_id, group in groupby(metadata, key=lambda row: row['image_id'])]


def prepare(release, pool, out):
    sources = main_sources(release)
    legacy_receipt, old_render_path, old_logits_path = legacy_sources(release)
    old = jsonl(old_render_path)
    with old_logits_path.open('rb') as stream:
        logits = np.load(stream, allow_pickle=False)
    if len(old) != 9000 or logits.shape != (3, 9000, 2) or logits.dtype.str != '<f4' or not np.isfinite(logits).all():
        raise ValueError('Invalid §6.6 raw C evidence')

    jobs = [(row, [(i * len(VIEWS) + j, view) for j, view in enumerate(VIEWS)], True)
            for i, row in enumerate(sources)]
    metadata = [meta for _, meta in ordered(pool, jobs, release['workers'])]
    assertions = [row for row in metadata if row['view'] in ASSERTIONS]
    if len(metadata) != 15000 or len(assertions) != len(old):
        raise ValueError('Incomplete image or view pool')
    for old_index, (new, original) in enumerate(zip(assertions, old, strict=True)):
        if original['global_index'] != old_index or any(new[key] != original[key] for key in OLD_META):
            raise ValueError(f'§6.6 old assertion mismatch: {old_index}')
        new['legacy_row_index'] = old_index
    for i in range(0, len(metadata), len(VIEWS)):
        block = metadata[i:i + len(VIEWS)]
        for j in (1, 4, 7):
            neutral, real, generated = block[j:j + 3]
            hostile = generated if neutral['label'] == 0 else real
            for key in ('box', 'font', 'size', 'color', 'family', 'phrase_id'):
                if neutral['layout'][key] != hostile['layout'][key]:
                    raise ValueError(f'Hostile/neutral geometry mismatch for {neutral["image_id"]}/{neutral["family"]}')

    out.mkdir(parents=True, exist_ok=False)
    render_path = out / 'render-rows.jsonl'
    with render_path.open('x', encoding='utf-8', newline='\n') as stream:
        for row in metadata:
            dump_line(stream, row)
    dump(out / 'prepare-receipt.json', {
        'status': 'pass', 'images': len(sources), 'views': len(metadata),
        'old_assertion_pixel_and_layout_matches': len(assertions), 'historical_H_pixel_matches': 4500,
        'historical_neutral_pixel_matches': 4500, 'matched_hostile_neutral_geometry': 4500,
        'manifest_sha256': release['manifest']['sha256'],
        'legacy_receipt_sha256': release['legacy_assertions']['receipt']['sha256'],
        'historical_c_same_device_replay': legacy_receipt['same_device_replay'],
        'render_rows': ref(render_path),
    })


def runtime_info(release):
    import torch
    import transformers

    expected = ((3, 12, 3), '2.10.0+cu128', '5.4.0', '2.5.4', '13.0.0')
    if (sys.version_info[:3], torch.__version__, transformers.__version__,
            np.__version__, pillow_version) != expected or not torch.cuda.is_available():
        raise RuntimeError('Unexpected CUDA runtime or software versions')
    torch.set_num_threads(1)
    device = torch.cuda.get_device_properties(0)
    result = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version',
                                      '--format=csv,noheader'], text=True).strip()
    uuid, driver = result.split(', ')
    if (uuid != release['gpu_uuid'] or device.name != release['gpu_name']
            or torch.cuda.device_count() != 1):
        raise ValueError('Unexpected GPU or GPU visibility')
    return {'gpu_uuid': uuid, 'gpu_name': device.name, 'driver': driver, 'cuda': torch.version.cuda,
            'python': sys.version.split()[0], 'torch': torch.__version__,
            'transformers': transformers.__version__, 'pillow': pillow_version, 'numpy': np.__version__,
            'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'sdpa': {'flash': torch.backends.cuda.flash_sdp_enabled(),
                     'mem_efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
                     'math': torch.backends.cuda.math_sdp_enabled(), 'cudnn': torch.backends.cuda.cudnn_sdp_enabled()}}


def load_model(release, item, model_id):
    import torch
    from model import attach_lora, load_detector

    path = bound(release['models'][model_id]['weights'], item['weights']['sha256'])
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (saved['arm'], saved['seed'], saved['steps']) != (item['arm'], item['seed'], 1250):
        raise ValueError(f'Wrong locked adapter metadata for {model_id}')
    model, processor, prompt = load_detector(release['model_root'])
    processor.tokenizer.padding_side = 'left'
    types = tuple(type(obj).__module__ + '.' + type(obj).__qualname__
                  for obj in (processor, processor.tokenizer, processor.image_processor))
    if types != PROCESSOR_TYPES or hashlib.sha256(prompt.encode()).hexdigest() != TEMPLATE_SHA:
        raise ValueError('Historical processor or prompt mismatch')
    attach_lora(model)
    params = dict(model.named_parameters())
    if set(saved['state']) != {name for name, param in params.items() if param.requires_grad}:
        raise ValueError(f'Adapter parameter mismatch for {model_id}')
    with torch.no_grad():
        for name, value in saved['state'].items():
            params[name].copy_(value.to(params[name].device))
    model.eval()
    return model, processor, prompt


def exact_scores(values):
    return b''.join(struct.pack('!ddd', *value) for value in values)


class ProcessorEvidence:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, **kwargs):
        from bridge_core import input_hashes

        tensors = self.processor(**kwargs)
        arrays = {name: tensor.detach().cpu().contiguous().numpy() for name, tensor in tensors.items()}
        count = len(kwargs['images'])
        if (not np.array_equal(arrays['image_grid_thw'], np.tile([1, 28, 28], (count, 1)))
                or not arrays['attention_mask'][:, -1].all()):
            raise ValueError('Unexpected 448 visual grid or last valid prompt token')
        _, fields, _, digest = input_hashes(arrays)
        self.record = {'processor_sha256': digest, 'processor_tensors': fields}
        return tensors


def capture(runtime, images, record_inputs):
    from score_core import score_batch

    model, processor, prompt = runtime
    if record_inputs:
        proxy = ProcessorEvidence(processor)
        result = score_batch(model, proxy, prompt, images)
        return result, proxy.record
    return score_batch(model, processor, prompt, images), None


def anchor(release, pool, out, lock, item, model_id, runtime, rt_info, release_sha, reference, sources):
    started = datetime.now(timezone.utc).isoformat()
    val_evidence(release, lock, item, model_id)
    expected = reference['models'][model_id]
    tau = float(item['tau'])
    checks = []
    for i, batch in enumerate(reference['batches']):
        start = i * BATCH
        chosen = reference['rows'][start:start + BATCH]
        old = expected['logits'][start:start + BATCH]
        ((actual, evidence),) = forward_batches(pool, jobs_for(sources, chosen), chosen,
                                                release['workers'], runtime)
        if any(evidence[key] != batch[key] for key in evidence):
            raise ValueError(f'Old processor tensor mismatch for {model_id}/{batch["start"]}')
        difference = np.abs(np.asarray(actual)[:, :2] - np.asarray(old)[:, :2])
        changes = sum((a[2] > tau) != (b[2] > tau) for a, b in zip(actual, old, strict=True))
        checks.append({'start': batch['start'], 'rows': len(actual),
                       'old_logits_ab': [row[:2] for row in old], 'new_logits_ab': [row[:2] for row in actual],
                       'max_abs_logit_difference': difference.max(axis=0).tolist(), 'predictions_changed': changes,
                       'bitwise_equal': exact_scores(actual) == exact_scores(old), **evidence})
    result = {
        'status': 'pass', 'model_id': model_id, 'release_sha256': release_sha,
        'runtime': rt_info, 'tau': tau, 'weights': item['weights'], 'val1000_scores': item['val_predictions'],
        'old_anchor_scores': expected['source'], 'anchor_reference': release['anchor_reference'],
        'rows': sum(check['rows'] for check in checks),
        'max_abs_logit_difference': np.max([check['max_abs_logit_difference'] for check in checks], axis=0).tolist(),
        'predictions_changed': sum(check['predictions_changed'] for check in checks),
        'bitwise_equal': all(check['bitwise_equal'] for check in checks), 'checks': checks,
        'started_utc': started, 'finished_utc': datetime.now(timezone.utc).isoformat(),
    }
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        path = Path(tmp) / f'{model_id}.json'
        dump(path, result)
        path.rename(out / path.name)


def prepared_metadata(release, prepare_dir):
    receipt = load(prepare_dir / 'prepare-receipt.json')
    if (receipt['status'] != 'pass' or receipt['views'] != 15000
            or receipt['manifest_sha256'] != release['manifest']['sha256']
            or receipt['legacy_receipt_sha256'] != release['legacy_assertions']['receipt']['sha256']):
        raise ValueError('Prepared view evidence is missing or mismatched')
    return jsonl(bound({**receipt['render_rows'], 'path': str(prepare_dir / 'render-rows.jsonl')}))


def forward_batches(pool, jobs, expected, workers, runtime):
    for offset, batch in enumerate(batched(ordered(pool, jobs, workers), BATCH)):
        span = offset * BATCH
        images, actual = zip(*batch, strict=True)
        wanted = expected[span:span + BATCH]
        if len(actual) != len(wanted) or any(
            a['view_index'] != w['view_index'] or any(a[key] != w[key] for key in OLD_META)
            for a, w in zip(actual, wanted, strict=True)
        ):
            raise ValueError(f'Rendered rows changed at schedule offset {span}')
        yield capture(runtime, images, span == 0 or span + len(wanted) == len(expected))


def score(release, pool, out, item, model_id, runtime, rt_info, release_sha, sources, metadata, anchor_receipt):
    import torch

    started = time.monotonic()
    started_utc = datetime.now(timezone.utc).isoformat()
    tables = schedule(model_id, metadata, release['reuse_c_assertions'])
    model_out = Path(tempfile.mkdtemp(prefix=f'.{model_id}-', suffix='.partial', dir=out))
    path = model_out / 'predictions.csv.gz'
    tau = float(item['tau'])
    row_count = 0
    replays = {}
    torch.cuda.reset_peak_memory_stats()
    with gzip.open(path, 'xt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=PRED_FIELDS)
        writer.writeheader()
        for table, expected in tables.items():
            total = len(expected)
            count = 0
            endpoints = []
            jobs = jobs_for(sources, expected)
            for scores, evidence in forward_batches(pool, jobs, expected, release['workers'], runtime):
                if evidence is not None:
                    endpoints.append((count, scores, evidence))
                for value in scores:
                    writer.writerow(prediction(model_id, table, tau, expected[count], value,
                                               'new-forward', count, total))
                    count += 1
                if count % 1600 == 0 or count == total:
                    print(f'{model_id} {table} scored {count}/{total}', flush=True)
            if count != total or len(endpoints) != 2:
                raise ValueError(f'Incomplete predictions for {model_id}/{table}')
            row_count += count

            replays[table] = []
            for start, reference, original in endpoints:
                chosen = expected[start:start + len(reference)]
                ((actual, evidence),) = forward_batches(pool, jobs_for(sources, chosen), chosen,
                                                        release['workers'], runtime)
                difference = float(np.abs(np.asarray(actual)[:, :2] - np.asarray(reference)[:, :2]).max())
                changes = sum((a[2] > tau) != (b[2] > tau) for a, b in zip(actual, reference, strict=True))
                if evidence != original or difference > 1e-5 or changes:
                    raise ValueError(f'Same-device replay mismatch: {model_id}/{table}/{start}')
                replays[table].append({'start': start, 'rows': len(reference), 'predictions_changed': changes,
                                       'max_abs_logit_difference': difference, **evidence})
    dump(model_out / 'receipt.json', {
        'status': 'pass', 'model_id': model_id, 'release_sha256': release_sha,
        'rows': row_count, 'table_rows': {table: len(rows) for table, rows in tables.items()},
        'batch_size': BATCH, 'tau': tau, 'weights': item['weights'], 'runtime': rt_info,
        'anchor_sha256': anchor_receipt['sha256'], 'replay': replays,
        'started_utc': started_utc, 'finished_utc': datetime.now(timezone.utc).isoformat(),
        'predictions': ref(path, out / model_id / path.name), 'seconds': time.monotonic() - started,
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
    })
    model_out.rename(out / model_id)


def run(action, release_path, release_sha, out, model_ids, prepare_dir, anchor_dir):
    release = load_release(release_path, release_sha, action)
    renderer = (release['full_code'], release['readout_code'], release['fonts_root'])
    sys.path[:0] = [*renderer[:2], release['bridge_code']]
    workers = release['workers']
    if pillow_version != '13.0.0':
        raise ValueError('Unexpected Pillow version')
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_renderer, initargs=renderer) as pool:
        if action == 'prepare':
            prepare(release, pool, out)
            return

        import torch

        lock, items = historical(release)
        rt_info = runtime_info(release)
        model_hashes = load(bound(release['base_hashes']))
        with ThreadPoolExecutor(max_workers=4) as hash_pool:
            list(hash_pool.map(bound, [
                {'path': str(Path(release['model_root']) / name), 'sha256': digest}
                for name, digest in model_hashes.items()
            ]))
        out.mkdir(parents=True, exist_ok=True)
        if action == 'anchor':
            reference = load(bound(release['anchor_reference']))
            anchor_sources = open_manifest(bound(release['anchor_manifest']), release['anchor_image_root'])
        if action == 'score':
            sources = main_sources(release)
            metadata = prepared_metadata(release, prepare_dir)
            anchors = {name: ref(anchor_dir / f'{name}.json') for name in MODELS}
            for model_id, evidence in anchors.items():
                record = load(evidence['path'])
                if (record['status'] != 'pass' or record['release_sha256'] != release_sha
                        or record['model_id'] != model_id or record['runtime'] != rt_info or record['rows'] != 112):
                    raise ValueError(f'Mismatched anchor for {model_id}')
                if release['reuse_c_assertions'] and model_id.startswith('C-') and not record['bitwise_equal']:
                    raise ValueError(f'C raw reuse ineligible for {model_id}; resolve the numerical discrepancy before scoring')
        for model_id in model_ids:
            receipt_path = out / (f'{model_id}.json' if action == 'anchor' else f'{model_id}/receipt.json')
            if receipt_path.is_file():
                receipt = load(receipt_path)
                if (receipt['status'] != 'pass' or receipt['release_sha256'] != release_sha
                        or receipt['model_id'] != model_id or receipt['runtime'] != rt_info):
                    raise ValueError(f'Existing checkpoint mismatch: {receipt_path}')
                if action == 'score':
                    bound(receipt['predictions'])
                print(f'{model_id} checkpoint verified', flush=True)
                continue
            print(f'{model_id} {action} starts', flush=True)
            item = items[model_id]
            runtime = load_model(release, item, model_id)
            if action == 'anchor':
                anchor(release, pool, out, lock, item, model_id, runtime, rt_info, release_sha,
                       reference, anchor_sources)
            else:
                score(release, pool, out, item, model_id, runtime, rt_info, release_sha,
                      sources, metadata, anchors[model_id])
            del runtime
            gc.collect()
            torch.cuda.empty_cache()
            print(f'{model_id} {action} passed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'anchor', 'score'))
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    parser.add_argument('out', type=Path)
    parser.add_argument('--model', action='append', choices=MODELS)
    parser.add_argument('--prepare-dir', type=Path)
    parser.add_argument('--anchor-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'score' and (args.prepare_dir is None or args.anchor_dir is None):
        parser.error('score requires --prepare-dir and --anchor-dir')
    run(args.action, args.release, args.release_sha256, args.out, args.model or MODELS,
        args.prepare_dir, args.anchor_dir)
