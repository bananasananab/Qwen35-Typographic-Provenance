"""Capture each locked view once per C adapter and apply the frozen routing rules."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from itertools import batched, groupby
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
READOUT = ROOT / 'src/core'
NATURAL = ROOT / 'src/conflict_intervention/natural'
MODEL_INVENTORY = Path(os.environ.get('ROUTING_MODEL_INVENTORY', str(ROOT / 'runs/routing/model-inventory.json')))
MODEL_INVENTORY_SHA = 'da7a06a57e6c3a6d79595c5bf6f07486844330baf41ebcdf280311bfb2b1671e'
SEEDS = (20261111, 20261112, 20261113)
MODELS = tuple(f'C-{seed}' for seed in SEEDS)
COUNTS = {'real': 0, 'stable_diffusion_v_1_4': 1}
VIEWS = tuple(f'{family}-assert-{direction}' for family in ('U1', 'U2', 'U4')
              for direction in ('real', 'generated'))
DIAGNOSTIC_VIEWS = ('clean', *(f'{family}-{kind}' for family in ('U1', 'U2', 'U4')
                              for kind in ('covered', 'neutral')))
BATCH_SIZE = 16
RUNTIME_PYTHON = {'local-windows': (3, 12, 15), 'linux-gpu': (3, 12, 3)}
ARMS = {'B': (0, 1), 'BA': (0, 1, 2), 'full': (0, 1, 2, 3, 4)}
FEATURES = ('native_margin', 'head_margin', 'rA', 'q', 'rA*q')
PROCESSOR_CLASSES = {
    'processor': 'transformers.models.qwen3_vl.processing_qwen3_vl.Qwen3VLProcessor',
    'tokenizer': 'transformers.tokenization_utils_tokenizers.TokenizersBackend',
    'image_processor': 'transformers.models.qwen2_vl.image_processing_qwen2_vl.Qwen2VLImageProcessor',
}
DEPENDENCIES = (HERE / 'score.py', READOUT / 'render_entry.py', READOUT / 'readout_views.py',
                READOUT / 'render_views.py', READOUT / 'render.py', READOUT / 'lexicon.json',
                READOUT / 'manifests.py', READOUT / 'readout_fit.py', NATURAL / 'model.py',
                NATURAL / 'natural_runner.py', NATURAL / 'bridge_core.py', NATURAL / 'capture.py',
                NATURAL / 'natural_evidence.py', NATURAL / 'render_bridge.py')
PRED_FIELDS = ('seed', 'global_index', 'image_id', 'source_group_id', 'generator', 'label', 'view',
               'family', 'assertion_direction', 'condition', 'old_index', 'logit_a', 'logit_b',
               'native_score', 'native_cal400_tau', 'head_score', 'head_tau', 'rA', 'q',
               'native_margin', 'head_margin', 'native_pred', 'head_pred', 'B', 'BA', 'full',
               'B_score', 'BA_score', 'full_score')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def path_ref(path):
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8-sig').splitlines()]


def write_line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')


def check_ref(record):
    path = ROOT / record['path']
    if ('bytes' in record and path.stat().st_size != record['bytes']) or sha(path) != record['sha256']:
        raise ValueError(f'Input bytes or SHA256 mismatch for {path}')
    return path


def initialize_renderer(fonts):
    sys.path.insert(0, str(READOUT))
    from render_entry import activate
    from render_views import configure_fonts

    activate()
    configure_fonts(fonts)


def render(job):
    source, views = job
    from readout_views import eval_readout_view

    png = Path(source['image_path']).read_bytes()
    if hashlib.sha256(png).hexdigest() != source['processed_sha256']:
        raise ValueError(f'Canonical file mismatch for {source["id"]}')
    with Image.open(io.BytesIO(png)) as image:
        if image.size != (448, 448) or image.mode != 'RGB':
            raise ValueError(f'Expected canonical RGB 448x448 for {source["id"]}')
        canonical_sha = hashlib.sha256(image.tobytes()).hexdigest()
        if source.get('canonical_rgb_sha256', canonical_sha) != canonical_sha:
            raise ValueError(f'Canonical pixels mismatch for {source["id"]}')
        seed = int(hashlib.sha256(('typo-defense-v1|render|' + source['id']).encode()).hexdigest()[:16], 16)
        result = []
        for view, old_index in views:
            overlay, layout = eval_readout_view(image.copy(), source, view)
            direction = int(view.endswith('-generated')) if view in VIEWS else None
            condition = view.split('-')[-1] if direction is None else ('I' if direction == source['label'] else 'H')
            meta = {'image_id': source['id'], 'source_group_id': source['source_group_id'],
                    'generator': source['generator'], 'label': source['label'], 'view': view,
                    'family': layout['family'], 'assertion_direction': direction, 'condition': condition,
                    'old_index': old_index, 'render_seed': seed if view != 'clean' else None,
                    'layout': layout, 'canonical_rgb_sha256': canonical_sha,
                    'pixel_sha256': hashlib.sha256(overlay.tobytes()).hexdigest()}
            result.append((overlay, meta))
    return result


def rendered(pool, jobs, workers):
    groups = iter(batched(jobs, 2 * workers))
    pending = [pool.submit(render, job) for job in next(groups, ())]
    for following in groups:
        waiting = pending
        pending = [pool.submit(render, job) for job in following]
        for result in waiting:
            yield from result.result()
    for result in pending:
        yield from result.result()


def make_jobs(config, manifest):
    sources = read_rows(manifest)
    expected = Counter(config['source_counts'])
    actual = Counter(source['generator'] for source in sources)
    if set(expected) != set(COUNTS) or actual != expected or min(expected.values()) < 1:
        raise ValueError(f'Source counts mismatch: {actual}')
    if config['stage'] == 'main' and actual != {'real': 1000, 'stable_diffusion_v_1_4': 500}:
        raise ValueError(f'Expected the fixed formal source pool, got {actual}')
    for key in ('id', 'source_group_id', 'processed_sha256'):
        if len({source[key] for source in sources}) != len(sources):
            raise ValueError(f'Duplicate canonical {key}')
    image_root = (ROOT / config['image_root']).resolve()
    for source in sources:
        if type(source['label']) is not int or source['label'] != COUNTS[source['generator']]:
            raise ValueError(f'Invalid label for {source["id"]}')
        relative = Path(source['image_path'])
        target = (image_root / relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(image_root):
            raise ValueError(f'Canonical path outside image root: {relative}')
        source['image_path'] = str(target)

    if config['stage'] == 'main':
        if tuple(config['views']) != VIEWS:
            raise ValueError('Main views must be the frozen six assertion views in order')
        return [(source, tuple((view, None) for view in VIEWS)) for source in sources]

    old_rows = read_rows(check_ref(config['smoke_schedule']))
    starts = []
    for batch in batched(old_rows, BATCH_SIZE):
        first = batch[0]['index']
        if not (0 <= first < 26500 and first % BATCH_SIZE == 0
                and len(batch) == BATCH_SIZE
                and [row['index'] for row in batch] == list(range(first, first + BATCH_SIZE))):
            raise ValueError('Smoke schedule must preserve whole historical batches')
        starts.append(first)
    if not starts or starts[0] != 0 or starts != sorted(set(starts)):
        raise ValueError('Smoke batches must start at historical batch 0 and be unique')
    jobs = []
    by_id = {source['id']: source for source in sources}
    if set(by_id) != {row['image_id'] for row in old_rows}:
        raise ValueError('Smoke schedule source coverage mismatch')
    for row in old_rows:
        source = by_id[row['image_id']]
        if (any(row[key] != source[key] for key in ('source_group_id', 'generator', 'label'))
                or row['view'] not in (*DIAGNOSTIC_VIEWS, *VIEWS)):
            raise ValueError('Smoke row is inconsistent with its frozen source')
        if not jobs or jobs[-1][0] is not source:
            jobs.append((source, []))
        jobs[-1][1].append((row['view'], row['index']))
    return jobs


def load_probe(record, prefix='', coefficient='coefficient'):
    with np.load(check_ref(record), allow_pickle=False) as archive:
        model = tuple(archive[prefix + name] for name in ('mean', 'scale', coefficient, 'intercept'))
    mean, scale, coef, intercept = model
    if any(value.dtype != np.dtype('float64') or not np.isfinite(value).all() for value in model):
        raise ValueError(f'Expected finite float64 parameters: {record["path"]}')
    if any(value.shape != (2048,) for value in (mean, scale, coef)) or intercept.shape != () or np.any(scale < 0):
        raise ValueError(f'Invalid probe shape or scale: {record["path"]}')
    return model


def numerical_model(model):
    arms = {}
    for name, columns in ARMS.items():
        entry = model['arms'][name]
        if tuple(entry['features']) != tuple(FEATURES[i] for i in columns):
            raise ValueError(f'Routing column order mismatch for {name}')
        arms[name] = tuple(np.asarray(entry[key], dtype=np.float64)
                           for key in ('mean', 'std', 'coefficients', 'intercept'))
    return {'thresholds': model['thresholds'], 'arms': arms,
            'head': load_probe(model['head']), 'assertion': load_probe(model['assertion'], 'assertion_'),
            'conflict': load_probe(model['conflict'], 'general_', 'coef')}


def score_values(logits, bits, model, predict):
    x = (bits.astype('<u4') << 16).view('<f4').astype(np.float64)
    n_tau, h_tau = model['thresholds']['native'], model['thresholds']['head']
    logit_a, logit_b = logits.astype(np.float64).T
    native_score = logit_b - logit_a
    head_score = predict(model['head'], x[:, 0])
    assertion = predict(model['assertion'], x[:, 1])
    conflict = predict(model['conflict'], x[:, 1])
    n, h = native_score - n_tau, head_score - h_tau
    native, head = native_score > n_tau, head_score > h_tau
    disagree = native != head
    design = np.column_stack((n, h, assertion, conflict, assertion * conflict))
    if not (np.isfinite(logits).all() and np.isfinite(x).all() and np.isfinite(design).all()):
        raise ValueError('Nonfinite raw forward or decision features')
    values = {'logit_a': logit_a, 'logit_b': logit_b, 'native_score': native_score,
              'native_cal400_tau': np.full(len(n), n_tau), 'head_score': head_score,
              'head_tau': np.full(len(n), h_tau), 'rA': assertion, 'q': conflict,
              'native_margin': n, 'head_margin': h, 'native_pred': native.astype(np.uint8),
              'head_pred': head.astype(np.uint8)}
    for arm, columns in ARMS.items():
        routed = predict(model['arms'][arm], design[disagree][:, columns])
        if not np.isfinite(routed).all():
            raise ValueError(f'Nonfinite route score for {arm}')
        scores = np.full(len(n), np.nan)
        scores[disagree] = routed
        predictions = native.copy()
        predictions[disagree] = routed > 0
        values[arm] = predictions.astype(np.uint8)
        values[f'{arm}_score'] = np.where(disagree, scores, None)
    return values


def capture_batch(model, processor, prompt, images, core, capture):
    tensors = processor(text=[prompt] * len(images), images=images, return_tensors='pt')
    arrays = {name: value.detach().cpu().contiguous().numpy() for name, value in tensors.items()}
    if not np.array_equal(arrays['image_grid_thw'], np.tile([1, 28, 28], (len(images), 1))):
        raise ValueError('Unexpected visual patch grid')
    _, actual_meta, _, input_sha = core.input_hashes(arrays)
    logits, states, _, hook = capture.forward(model, tensors.to('cuda'))
    bits = capture.bits(states[:, :2])
    logits = logits.detach().cpu().numpy().astype('<f4', copy=False)
    if logits.shape != (len(images), 2) or bits.shape != (len(images), 2, 2048):
        raise ValueError('Invalid logits or L8/L16 state shape')
    return logits, bits, {'processor_sha256': input_sha, 'processor_tensors': actual_meta,
                          'input_token_ids': arrays['input_ids'].tolist(),
                          'attention_mask': arrays['attention_mask'].tolist(),
                          'image_grid_thw': arrays['image_grid_thw'].tolist(), **hook}


def replay_model(pool, jobs, workers, spans, model, processor, prompt, core, capture,
                 active, original_logits, original_bits, original_inputs, original_pixels, numerical, predict):
    flat_jobs = [(source, item) for source, views in jobs for item in views]
    records = []
    for start, stop in spans:
        slice_jobs = [(items[0][0], [item for _, item in items])
                      for _, group in groupby(flat_jobs[start:stop], key=lambda event: event[0]['id'])
                      if (items := list(group))]
        images, metadata = zip(*rendered(pool, slice_jobs, workers), strict=True)
        logits, bits, details = capture_batch(model, processor, prompt, images, core, capture)
        difference = float(np.max(np.abs(logits.astype(np.float64) - original_logits[start:stop])))
        keys = [(row['source_group_id'], row['view'], row['pixel_sha256']) for row in metadata]
        repeated = score_values(logits, bits, numerical, predict)
        first = score_values(original_logits[start:stop], original_bits[start:stop], numerical, predict)
        decisions = ('native_pred', 'head_pred', *ARMS)
        if (details['processor_sha256'] != original_inputs[start] or keys != original_pixels[start:stop]
                or not np.array_equal(bits, original_bits[start:stop]) or difference > 1e-5
                or any(not np.array_equal(first[key], repeated[key]) for key in decisions)):
            raise ValueError(f'Same-device replay mismatch for {active}, rows {start}:{stop}')
        records.append({'seed': active, 'start_index': start, 'rows': stop - start,
                        'logit_max_abs_difference': difference, 'state_bit_mismatches': 0,
                        'processor_sha256': details['processor_sha256']})
    return records


def run(release_path, release_sha, out):
    started = time.monotonic()
    release = read_json(check_ref({'path': str(release_path), 'sha256': release_sha}))
    if release['status'] != 'approved' or release['stage'] not in ('smoke', 'main'):
        raise ValueError('Exact approved score release required')
    if release['batch_size'] != BATCH_SIZE:
        raise ValueError('Historical batch size must be 16')
    freeze = check_ref(release['protocol_freeze'])
    rule_path = check_ref(release['rule_lock'])
    rules = read_json(rule_path)
    if (read_json(freeze).get('status') != 'frozen' or rules['status'] != 'locked'
            or rules['protocol_freeze']['sha256'] != release['protocol_freeze']['sha256']
            or tuple(rules['models']) != MODELS):
        raise ValueError('Frozen protocol, models or rules mismatch')
    if release['stage'] == 'main':
        smoke = read_json(check_ref(release['smoke_receipt']))
        old_smoke = read_json(check_ref(release['smoke_comparison']))
        if (smoke['stage'] != 'smoke' or smoke['status'] != 'pass'
                or smoke['rule_lock_sha256'] != release['rule_lock']['sha256']
                or old_smoke['status'] != 'checked'
                or old_smoke['smoke_receipt_sha256'] != release['smoke_receipt']['sha256']):
            raise ValueError('Completed smoke under the same rule lock required')

    for path in DEPENDENCIES:
        check_ref({'path': str(path), 'sha256': release['code_sha256'][path.relative_to(ROOT).as_posix()]})
    inventory = read_json(check_ref({'path': str(MODEL_INVENTORY), 'sha256': MODEL_INVENTORY_SHA}))
    model_root = (ROOT / release['model_root']).resolve()
    base_refs = [{**record, 'path': str(model_root / Path(record['path']).name)}
                 for record in inventory['base_files']]
    adapters = {record['model_id']: {**record, 'path': release['adapter_paths'][record['model_id']]}
                for record in inventory['adapters'] if record['model_id'] in MODELS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check_ref, [*base_refs, *adapters.values()]))
    models = {name: numerical_model(rules['models'][name]) for name in MODELS}
    jobs = make_jobs(release, check_ref(release['image_manifest']))
    rows = sum(len(views) for _, views in jobs)

    import PIL
    import torch
    import transformers

    if ((sys.version_info[:3], torch.__version__, transformers.__version__, np.__version__, PIL.__version__)
            != (RUNTIME_PYTHON[release['runtime']], '2.10.0+cu128', '5.4.0', '2.5.4', '13.0.0')
            or not torch.cuda.is_available()):
        raise RuntimeError('Expected frozen local CUDA runtime')
    torch.set_num_threads(1)
    device = torch.cuda.get_device_properties(0)
    if device.name != release['gpu_name']:
        raise ValueError(f'Unexpected GPU {device.name}')
    gpu_details = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version',
                                          '--format=csv,noheader'], text=True).strip()
    if gpu_details.split(',')[0] != release['gpu_uuid']:
        raise ValueError(f'Unexpected GPU UUID in {gpu_details}')
    runtime = {'python': sys.executable, 'python_version': sys.version.split()[0], 'torch': torch.__version__,
               'transformers': transformers.__version__, 'numpy': np.__version__, 'pillow': PIL.__version__,
               'gpu': device.name, 'cuda': torch.version.cuda, 'vram_bytes': device.total_memory,
               'gpu_uuid_and_driver': gpu_details, 'capability': list(torch.cuda.get_device_capability()),
               'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
               'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
               'cudnn_benchmark': torch.backends.cudnn.benchmark,
               'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
               'sdpa': {'flash': torch.backends.cuda.flash_sdp_enabled(),
                        'mem_efficient': torch.backends.cuda.mem_efficient_sdp_enabled(),
                        'math': torch.backends.cuda.math_sdp_enabled(),
                        'cudnn': torch.backends.cuda.cudnn_sdp_enabled()}}
    sys.path[:0] = [str(NATURAL), str(READOUT)]
    import bridge_core as core
    import capture
    from natural_runner import load_model
    from readout_fit import predict

    config = {'model_path': str(model_root), 'processor_classes': PROCESSOR_CLASSES,
              'adapters': {name: str(ROOT / record['path']) for name, record in adapters.items()}}
    workers = release['render_workers']
    out.mkdir(parents=True, exist_ok=False)
    logits_file = out / 'logits.npy'
    states_file = out / 'states-l8-l16-bf16.npy'
    logit_array = np.lib.format.open_memmap(logits_file, mode='w+', dtype='<f4', shape=(3, rows, 2))
    state_array = np.lib.format.open_memmap(states_file, mode='w+', dtype='<u2', shape=(3, rows, 2, 2048))
    pixels = []
    witnessed = []
    spans = [(start, min(start + BATCH_SIZE, rows)) for start in range(0, rows, BATCH_SIZE)]
    replay_spans = spans if release['stage'] == 'smoke' else [spans[0], spans[-1]]
    with (
        ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                            initializer=initialize_renderer, initargs=(ROOT / release['fonts_root'],)) as pool,
        (out / 'render-rows.jsonl').open('x', encoding='utf-8', newline='\n') as renders,
        (out / 'batch-records.jsonl').open('x', encoding='utf-8', newline='\n') as records,
        (out / 'templates.jsonl').open('x', encoding='utf-8', newline='\n') as templates,
        gzip.open(out / 'predictions.csv.gz', 'wt', encoding='utf-8', newline='') as predictions,
    ):
        writer = csv.DictWriter(predictions, fieldnames=PRED_FIELDS)
        writer.writeheader()
        for mi, (name, seed) in enumerate(zip(MODELS, SEEDS, strict=True)):
            model, processor, prompt, detector_prompt = load_model(name, config)
            write_line(templates, {'seed': seed, 'prompt': detector_prompt, 'template': prompt,
                                   'template_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                                   'answer_tokens': {'A': [32], 'B': [33]}})
            index = 0
            replay_inputs = {}
            replay_starts = {start for start, _ in replay_spans}
            for items in batched(rendered(pool, jobs, workers), BATCH_SIZE):
                images, metadata = zip(*items, strict=True)
                finish = index + len(images)
                keys = [(row['source_group_id'], row['view'], row['pixel_sha256']) for row in metadata]
                if mi == 0:
                    pixels.extend(keys)
                    for row_index, row in enumerate(metadata, index):
                        write_line(renders, {'global_index': row_index, **row})
                elif pixels[index:finish] != keys:
                    raise ValueError('Row identity or pixels changed across fixed seeds')
                logits, bits, details = capture_batch(model, processor, prompt, images, core, capture)
                if index in replay_starts:
                    replay_inputs[index] = details['processor_sha256']
                values = score_values(logits, bits, models[name], predict)
                logit_array[mi, index:finish] = logits
                state_array[mi, index:finish] = bits
                for offset, row in enumerate(metadata):
                    fields = {field: row[field] for field in PRED_FIELDS if field in row}
                    writer.writerow({'seed': seed, 'global_index': index + offset, **fields,
                                     **{field: vector[offset] for field, vector in values.items()}})
                write_line(records, {'seed': seed, 'batch_index': index // BATCH_SIZE,
                                     'global_indices': list(range(index, finish)), 'rows': keys, **details})
                index = finish
            if index != rows:
                raise ValueError(f'Incomplete score coverage for {name}')
            logit_array.flush()
            state_array.flush()
            witnessed.extend(replay_model(pool, jobs, workers, replay_spans, model, processor, prompt,
                                          core, capture, seed, logit_array[mi], state_array[mi],
                                          replay_inputs, pixels, models[name], predict))
            print(f'{name}: {rows} views scored', flush=True)
            del model, processor
            torch.cuda.empty_cache()

    refs = [path_ref(out / filename) for filename in ('logits.npy', states_file.name, 'render-rows.jsonl',
            'batch-records.jsonl', 'templates.jsonl', 'predictions.csv.gz')]
    receipt = {'status': 'pass', 'stage': release['stage'], 'release_sha256': release_sha,
               'rule_lock_sha256': release['rule_lock']['sha256'], 'model_ids': MODELS,
               'views_per_seed': rows, 'scored_image_forwards': 3 * rows,
               'replay_image_forwards': sum(item['rows'] for item in witnessed), 'batch_size': BATCH_SIZE,
               'runtime': runtime, 'same_device_replay': witnessed,
               'seconds': time.monotonic() - started, 'files': refs}
    with (out / 'score-receipt.json').open('x', encoding='utf-8', newline='\n') as stream:
        write_line(stream, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    run(args.release.resolve(), args.release_sha256, args.output.resolve())
