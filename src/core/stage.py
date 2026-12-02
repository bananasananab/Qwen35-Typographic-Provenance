"""Execute one predeclared stage and record its immutable receipt."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import runpy


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def verify_package():
    try:
        runpy.run_path(str(Path(__file__).with_name('verify-package.py')))
    except SystemExit as exc:
        raise ValueError('Package verification failed') from exc


def gpu_name():
    try:
        return subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def validate_receipt(path):
    obj = json.loads(Path(path).read_text(encoding='utf8'))
    if obj['status'] != 'ok' or obj['exit_code'] != 0 or not obj['outputs']:
        raise ValueError('Unsuccessful or incomplete prerequisite receipt')
    for entry in obj['outputs']:
        if digest(entry['path']) != entry['sha256']:
            raise ValueError('Prerequisite artifact changed')
    return obj


def fingerprint_check(config):
    output = Path(config['observed_output'])
    if output.exists():
        raise FileExistsError('Fingerprint output already exists')
    subprocess.run([sys.executable, str(Path(__file__).with_name('fingerprint.py')),
                    '--model', config['model'], '--fonts', config['fonts'], '--out', str(output),
                    '--check', config['baseline']], check=True)
    current = json.loads(output.read_text(encoding='utf8'))
    if current['stable_sha256'] != config['stable_sha256']:
        raise ValueError('Registration fingerprint mismatch')


def reject_heldout(roots):
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            raise ValueError('Missing asset directory')
        for parent, dirs, files in os.walk(root, followlinks=False):
            for name in dirs + files:
                p = Path(parent) / name
                if p.is_symlink():
                    raise ValueError('Symlink in asset tree')
                import re
                if re.search(r'(^|[^a-z0-9])(test|tcs)([^a-z0-9]|$)', name.lower()):
                    raise ValueError('Held-out asset name: ' + str(p))


def run(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding='utf8'))
    receipt = Path(spec['receipt'])
    outputs = [Path(x) for x in spec['outputs']]
    if not outputs or len(set(map(str, outputs))) != len(outputs):
        raise ValueError('Distinct output files required')
    if receipt.exists() or any(p.exists() for p in outputs):
        raise FileExistsError('Receipt or output already exists')
    command = spec['command']
    check = spec['fingerprint']
    if not isinstance(command, list) or not command or not isinstance(check, dict):
        raise ValueError('Command and fingerprint configuration required')
    from render_entry import TARGETS
    if len(command)>1 and Path(command[1]).name in TARGETS:
        command=[command[0],str(Path(__file__).with_name('render_entry.py')),Path(command[1]).name,*command[2:]]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    start, clock = utc(), time.monotonic()
    code, error = 1, None
    try:
        verify_package()
        for prerequisite in spec['prerequisites']:
            if digest(prerequisite['path']) != prerequisite['sha256']:
                raise ValueError('Prerequisite receipt changed')
            validate_receipt(prerequisite['path'])
        reject_heldout(spec['asset_roots'])
        fingerprint_check(check)
        code = subprocess.run(command, check=False).returncode
        if code == 0 and not all(p.is_file() for p in outputs):
            code, error = 1, 'Expected output missing'
    except Exception as exc:
        error = repr(exc)
    result = {'stage': spec['stage'], 'status': 'ok' if code == 0 else 'failed',
              'command': command, 'fingerprint': check, 'exit_code': code,
              'started_utc': start, 'ended_utc': utc(), 'seconds': time.monotonic() - clock,
              'gpu_name': gpu_name(),
              'outputs': [{'path': str(p.resolve()), 'sha256': digest(p)} for p in outputs if p.is_file()],
              'prerequisites': [{'path': str(Path(p['path']).resolve()), 'sha256': p['sha256']} for p in spec['prerequisites']],
              'error': error}
    with receipt.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return code


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    a = p.parse_args()
    sys.exit(run(a.spec))


if __name__ == '__main__':
    main()
