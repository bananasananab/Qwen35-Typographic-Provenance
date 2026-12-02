"""Score test-set views with the calibrated L8 source heads."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-head-dir', type=Path, default=REPO_ROOT / 'runs/source_head/producer')
    parser.add_argument('--readout-rows', type=Path, default=REPO_ROOT / 'runs/readout/rows.jsonl')
    parser.add_argument('--cache-inventory', type=Path, default=REPO_ROOT / 'runs/source_head/cache-inventory.json')
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location('fit_stage', HERE / 'fit-stage.py')
    fit_stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit_stage)

    p = args.source_head_dir.resolve()
    r = REPO_ROOT
    lock_path = p / 'fit-cal-lock.json'
    if fit_stage.sha(lock_path) != (p / 'fit-cal-lock.sha256').read_text().strip():
        raise ValueError('fit lock mismatch')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if len(lock['models']) != 10 or len(lock['fit_files']) != 10:
        raise ValueError('incomplete fit lock')
    for entry in lock['fit_files']:
        if fit_stage.sha(p / entry['path']) != entry['sha256']:
            raise ValueError('parameter file mismatch')
    rows = [json.loads(line) for line in args.readout_rows.read_text(encoding='utf-8').splitlines()][7000:]
    inventory = json.loads(args.cache_inventory.read_text(encoding='utf-8'))
    paths = {Path(f['path']).name: r / f['path'] for f in inventory['files']}
    models = [('A0', 'a0')] + [
        (f'{a.upper()}-{s}', a if s == 20261111 else f'{a}-{s}')
        for a in 'ctn'
        for s in (20261111, 20261112, 20261113)
    ]
    outputs = []
    for model_id, stem in models:
        raw = np.load(paths[stem + '-language.npy'], mmap_mode='r')
        pars = np.load(p / (stem + '-fit.npz'))
        model = tuple(pars[k] for k in ('mean', 'scale', 'coefficient', 'intercept'))
        scores = np.empty(len(rows), dtype=np.float64)
        for start in range(0, len(rows), 256):
            indices = [row['index'] for row in rows[start:start + 256]]
            data = (np.asarray(raw[indices, 0, :], dtype=np.uint32) << 16).view(np.float32).astype(np.float64)
            scores[start:start + len(indices)] = fit_stage.predict(model, data)
        with paths[stem + '-scores.csv'].open(newline='', encoding='utf-8') as fh:
            native = np.array([float(row['score']) for row in csv.DictReader(fh) if int(row['index']) >= 7000])
        if len(native) != len(rows) or not np.isfinite(scores).all() or not np.isfinite(native).all():
            raise ValueError('prediction length/nonfinite')
        tau_h = lock['models'][model_id]['head_cal400']['chosen']['tau']
        tau_c = lock['models'][model_id]['native_cal400']['chosen']['tau']
        tau_o = float(lock['models'][model_id]['historical_native_tau'])
        path = p / (stem + '-prediction.npz')
        np.savez_compressed(
            path,
            head_score=scores,
            native_score=native,
            head_pred=scores > tau_h,
            native_cal400_pred=native > tau_c,
            native_old_pred=native > tau_o,
            head_tau=tau_h,
            native_cal400_tau=tau_c,
            native_old_tau=tau_o,
        )
        outputs.append({'model_id': model_id, 'path': path.name, 'sha256': fit_stage.sha(path)})
    (p / 'prediction-lock.json').write_text(
        json.dumps(
            {
                'fit_cal_lock_sha256': fit_stage.sha(lock_path),
                'row_map_sha256': fit_stage.sha(args.readout_rows),
                'outputs': outputs,
            },
            indent=2,
        ) + '\n',
        encoding='utf-8',
    )


if __name__ == '__main__':
    main()
