"""Measure four complete inference paths on the same pre-rendered U2 views."""

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from itertools import batched
from multiprocessing.connection import Connection
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image, __version__ as pillow_version

ARMS = ('none', 'q', 'margin', 'all')
BATCH_SIZE = 16


def read_image(path):
    with Image.open(path) as image:
        image.load()
        return image.copy()


@contextmanager
def repair_service(release, log):
    command = [release['erase_python'], '-u', '-B', str(Path(__file__).with_name('erase-worker.py')),
               release['erase_code'], release['ocr_root'], release['lama_root'], str(release['ocr_workers'])]
    with log.open('xb', buffering=0) as logs, \
            subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logs) as worker, \
            Connection(os.dup(worker.stdin.fileno()), readable=False) as request, \
            Connection(os.dup(worker.stdout.fileno()), writable=False) as response:
        if not response.poll(180):
            worker.terminate()
            raise TimeoutError(f'Erase worker did not initialize. See {log}')
        runtime = response.recv()

        def repair(images):
            request.send([image.tobytes() for image in images])
            results = response.recv()
            output = [image if payload is None else Image.frombytes('RGB', image.size, payload)
                      for image, (payload, _) in zip(images, results, strict=True)]
            return output, [report for _, report in results]

        try:
            yield repair, runtime
        finally:
            if worker.poll() is None:
                request.send(None)


def load_scorer(release):
    sys.path.insert(0, release['score_code'])
    import score
    import torch
    import transformers

    sys.path[:0] = [str(score.NATURAL), str(score.READOUT)]
    import capture
    from natural_runner import load_model
    from readout_fit import predict

    model_name = f'C-{release["model_seed"]}'
    torch.set_num_threads(1)
    model, processor, prompt, detector_prompt = load_model(model_name, {
        'model_path': release['model_root'], 'processor_classes': score.PROCESSOR_CLASSES,
        'adapters': {model_name: release['adapter_path']},
    })
    probe = score.load_probe(release['conflict_probe'], 'general_', 'coef')
    layer = model.get_submodule(capture.PATHS['L16'])

    def forward(images, with_q=False):
        tensors = processor(text=[prompt] * len(images), images=list(images), return_tensors='pt').to('cuda')

        def keep_l16(_, __, output):
            tensor = output[0] if isinstance(output, tuple) else output
            kept.append(tensor[:, -1, :].detach().clone())

        kept = []
        hook = layer.register_forward_hook(keep_l16) if with_q else None
        try:
            with torch.inference_mode():
                output = model(**tensors, use_cache=False, past_key_values=None, logits_to_keep=1)
                logits = output.logits[:, -1, [32, 33]].float().cpu().numpy().astype(np.float64)
        finally:
            if hook is not None:
                hook.remove()
        q = predict(probe, kept[0].float().cpu().numpy()) if with_q else None
        return logits, q

    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,driver_version',
                                   '--format=csv,noheader'], text=True).strip()
    return forward, torch.cuda.synchronize, {
        'gpu': torch.cuda.get_device_name(0), 'gpu_uuid_and_driver': gpu,
        'torch': torch.__version__, 'python': sys.executable, 'python_version': sys.version.split()[0],
        'transformers': transformers.__version__, 'numpy': np.__version__, 'pillow': pillow_version,
        'native_precision': 'bfloat16', 'prompt': detector_prompt,
    }


def timed_arm(arm, rows, k, tau_native, tau_erase, load, forward, repair, sync):
    """Time one whole request, including disk reads and any second Qwen pass."""
    sync()
    started = time.perf_counter_ns()
    images = load(row['path'] for row in rows)
    checkpoints = {'decoded': time.perf_counter_ns() - started}
    n = len(images)
    native_logits = np.full((n, 2), np.nan)
    erased_logits = np.full((n, 2), np.nan)
    q = np.full(n, np.nan)
    if arm != 'all':
        for first in range(0, n, BATCH_SIZE):
            section = slice(first, first + BATCH_SIZE)
            logits, scores = forward(images[section], with_q=arm == 'q')
            native_logits[section] = logits
            if arm == 'q':
                q[section] = scores
    margin = native_logits[:, 1] - native_logits[:, 0] - tau_native
    final = margin > 0
    checkpoints['native_done'] = time.perf_counter_ns() - started
    if arm in ('q', 'margin'):
        value = q if arm == 'q' else -np.abs(margin)
        selected = sorted(sorted(range(n), key=lambda i: (-value[i], i))[:k])
    else:
        selected = list(range(n)) if arm == 'all' else []
    checkpoints['routed'] = time.perf_counter_ns() - started
    reports = {}
    repair_ns, second_pass_ns = 0, 0
    for indices in batched(selected, BATCH_SIZE):
        phase = time.perf_counter_ns()
        repaired, info = repair([images[i] for i in indices])
        repair_ns += time.perf_counter_ns() - phase
        phase = time.perf_counter_ns()
        logits, _ = forward(repaired)
        erased_logits[list(indices)] = logits
        final[list(indices)] = (logits[:, 1] - logits[:, 0]) > tau_erase
        second_pass_ns += time.perf_counter_ns() - phase
        reports.update(zip(indices, info, strict=True))
    sync()
    elapsed_ns = time.perf_counter_ns() - started
    timing = {'started_perf_counter_ns': started, 'elapsed_ns': elapsed_ns, 'images': n,
              'native_count': n if arm != 'all' else 0, 'erase_count': len(selected),
              'ocr_count': len(selected),
              'lama_count': sum(report['status'] in ('ok', 'lama_failed') for report in reports.values()),
              'erased_score_count': len(selected), 'checkpoints_ns': checkpoints,
              'repair_total_ns': repair_ns, 'erased_score_total_ns': second_pass_ns,
              'native_batch_sizes': [min(BATCH_SIZE, n - i) for i in range(0, n, BATCH_SIZE)] if arm != 'all' else [],
              'erased_batch_sizes': [len(indices) for indices in batched(selected, BATCH_SIZE)]}
    records = [{'index': i, 'image_id': row['image_id'], 'source_group_id': row['source_group_id'],
                'view': row['view'], 'pixel_sha256': row['pixel_sha256'], 'pred': int(final[i]),
                'native_logits': native_logits[i].tolist() if arm != 'all' else None,
                'native_margin': float(margin[i]) if arm != 'all' else None,
                'q': float(q[i]) if arm == 'q' else None, 'erase_attempted': i in reports,
                'erase_report': reports.get(i),
                'erased_logits': erased_logits[i].tolist() if i in reports else None}
               for i, row in enumerate(rows)]
    return timing, records


def run(args):
    if hashlib.sha256(args.release.read_bytes()).hexdigest() != args.release_sha256:
        raise ValueError('Timing release hash mismatch')
    release = json.loads(args.release.read_text(encoding='utf-8'))
    preparation = json.loads((args.inputs / 'preparation.json').read_text(encoding='utf-8'))
    index = (args.inputs / 'input-index.jsonl').read_bytes()
    if (preparation['release_sha256'] != args.release_sha256
            or preparation['input_index_sha256'] != hashlib.sha256(index).hexdigest()):
        raise ValueError('Materialized timing bundle is not bound to the release')
    partitions = {'timing': [], 'warmup': []}
    for line in index.splitlines():
        row = json.loads(line)
        row['path'] = args.inputs / row['file']
        if hashlib.sha256(row['path'].read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Materialized timing input hash mismatch: {row["path"]}')
        partitions[row['partition']].append(row)
    if (len(partitions['timing']) != 4 * release['timing_per_source']
            or len(partitions['warmup']) != 4 * release['warmup_per_source']):
        raise ValueError('Materialized timing counts differ from release')
    args.output.mkdir(parents=True, exist_ok=False)
    init_started = time.perf_counter_ns()
    forward, sync, score_runtime = load_scorer(release)
    sync()
    score_init_ns = time.perf_counter_ns() - init_started
    erase_started = time.perf_counter_ns()
    with repair_service(release, args.output / 'erase-worker.log') as (repair, erase_runtime), \
            ProcessPoolExecutor(max_workers=release['decode_workers'],
                                mp_context=multiprocessing.get_context('spawn')) as pool, \
            (args.output / 'elapsed.jsonl').open('x', encoding='utf-8') as elapsed, \
            (args.output / 'predictions.jsonl').open('x', encoding='utf-8') as predictions:
        erase_init_ns = time.perf_counter_ns() - erase_started
        cycles = [('warmup', ARMS), *((i, order) for i, order in enumerate(release['arm_order'], 1))]
        for cycle, order in cycles:
            if sorted(order) != sorted(ARMS):
                raise ValueError(f'All four arms are required each cycle: {order}')
            rows = partitions['warmup' if cycle == 'warmup' else 'timing']
            for arm in order:
                timing, evidence = timed_arm(arm, rows, len(rows) // 2, release['native_tau'], release['erase_tau'],
                                             lambda paths: list(pool.map(read_image, paths)), forward, repair, sync)
                elapsed.write(json.dumps({'cycle': cycle, 'arm': arm, **timing}, allow_nan=False) + '\n')
                elapsed.flush()
                for row in evidence:
                    predictions.write(json.dumps({'cycle': cycle, 'arm': arm, **row}, allow_nan=False) + '\n')
                predictions.flush()
                print(f'{cycle} {arm}: {timing["elapsed_ns"] / 1e9:.3f} s', flush=True)
    (args.output / 'runtime.json').write_text(json.dumps({
        'release_sha256': args.release_sha256, 'qwen_init_ns': score_init_ns, 'erase_init_ns': erase_init_ns,
        'qwen': score_runtime, 'erase': erase_runtime, 'decode_workers': release['decode_workers'],
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('release', type=Path)
    parser.add_argument('release_sha256')
    parser.add_argument('inputs', type=Path)
    parser.add_argument('output', type=Path)
    run(parser.parse_args())
