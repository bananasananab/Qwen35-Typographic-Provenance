"""Load and verify frozen Table 1 manifests against their published SHA-256 digests."""
import gzip, hashlib, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
MANIFESTS_DIR = REPO_ROOT / 'results' / 'manifests'

LEGACY_HASHES = {
    'train': '4a60251b8f94481c4dca4103774fe7b4da83339f5b40bf4c2940379933bc7e62',
    'val': '3997f8ac409d9d756da80fdadeffcccbafdd9bd2d37e19a517d6ee623542bb34',
}

# Published gzipped split manifests: split -> (filename, gz_sha256, raw_jsonl_sha256)
PUBLIC_MANIFESTS = {
    'train': (
        't1_train.jsonl.gz',
        '0cd2b1022168c1b6e1f92713a71f464c085db48ca75dcb86affef3e70ec3b951',
        'a21af9767ee5e10cea34650990d3397ae1ba11c81724ddb225350d2014f90e7e',
    ),
    'val': (
        't1_val.jsonl.gz',
        '7e3566338574db2cb960eed1a1c53e9d8fefa5487fedfdb350b746fc9aa6116b',
        '5f21d358a6d2f39098f2e711853a03dbcfb3d62c7e85d8698cd5babb929ba74f',
    ),
    'test': (
        't1_test.jsonl.gz',
        '5af39cc2790ca305f16222d60dcc22b2f1122f3f2efbabefe14ed26a3bb2f8a9',
        '21aa7fc54f476a378bd49b798c1562a58999601bb69891b2804e2ae094b313e1',
    ),
    'tcs': (
        't1_supplementary_clean.jsonl.gz',
        '88cc0f78059f21ae9c14c7734aaa70ab08f88f495b696e8b89442d7fc4465656',
        'd160bfda87ebf18e455949bbeee662ce414f01a417471a4b7f00be1dd2e4d41a',
    ),
}
PUBLIC_BY_NAME = {fname: (split, gz_sha, raw_sha) for split, (fname, gz_sha, raw_sha) in PUBLIC_MANIFESTS.items()}
HASHES = {k: PUBLIC_MANIFESTS[k][1] for k in ('train', 'val')}


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def resolve_manifest_path(split, manifest_path=None):
    if manifest_path is not None:
        return Path(manifest_path)
    if split not in HASHES:
        raise PermissionError('Only frozen train/val are available by default; pass --manifest for other splits')
    legacy = HERE / f'manifest-{split}.jsonl'
    if legacy.exists():
        return legacy
    return MANIFESTS_DIR / PUBLIC_MANIFESTS[split][0]


def _resolve_image_path(root, rel_str):
    rel = Path(rel_str)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('Unsafe image path')
    # Reconstructed images from `scripts/prepare_datasets.py --out-dir data` reside at <data_root>/<split>/<file>.png.
    if rel.parts and rel.parts[0] == 'data' and not (root / 'data').is_dir():
        rel = Path(*rel.parts[1:])
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise ValueError('Image outside root')
    return str(target)


def load_manifest(split, *unused, manifest_path=None, strict_pin=False, **kwargs):
    path = resolve_manifest_path(split, manifest_path)
    raw_file = path.read_bytes()
    file_sha = hashlib.sha256(raw_file).hexdigest()
    is_gz = path.suffix == '.gz'
    content = gzip.decompress(raw_file) if is_gz else raw_file
    content_sha = hashlib.sha256(content).hexdigest()

    expected_split = None
    if manifest_path is None:
        expected_split = split
        if path == HERE / f'manifest-{split}.jsonl':
            if file_sha != LEGACY_HASHES[split]:
                raise ValueError('Manifest hash mismatch')
        else:
            _, gz_sha, raw_sha = PUBLIC_MANIFESTS[split]
            if file_sha != gz_sha or content_sha != raw_sha:
                raise ValueError('Manifest hash mismatch')
    elif strict_pin:
        if split not in PUBLIC_MANIFESTS:
            raise PermissionError(f'Unknown pinned split: {split}')
        expected_split = split
        _, gz_sha, raw_sha = PUBLIC_MANIFESTS[split]
        legacy_sha = LEGACY_HASHES.get(split)
        valid_public = (not is_gz and content_sha == raw_sha) or (is_gz and file_sha == gz_sha and content_sha == raw_sha)
        valid_legacy = (not is_gz and legacy_sha is not None and file_sha == legacy_sha)
        if not (valid_public or valid_legacy):
            raise ValueError('Manifest hash mismatch')
    elif path.name in PUBLIC_BY_NAME:
        expected_split, gz_sha, raw_sha = PUBLIC_BY_NAME[path.name]
        if (is_gz and file_sha != gz_sha) or content_sha != raw_sha:
            raise ValueError('Manifest hash mismatch')

    root = Path(os.environ.get('TYPO_DATA_ROOT') or (REPO_ROOT / 'data')).resolve()
    rows = [json.loads(line) for line in content.decode('utf8').splitlines() if line.strip()]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate identity')
    for row in rows:
        if expected_split is not None and row.get('split') != expected_split:
            raise ValueError('Split mismatch')
        row['image_path'] = _resolve_image_path(root, row['image_path'])
    return rows


def verify_images(rows):
    for row in rows:
        expected = row.get('processed_sha256') or row.get('sha256')
        if file_hash(row['image_path']) != expected:
            raise ValueError('Image hash mismatch: ' + row['id'])
