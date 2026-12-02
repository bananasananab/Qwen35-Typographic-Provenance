"""Reconstruct and SHA-256-verify the 27,900 preprocessed 448x448 base images from upstream sources.

Because ImageNet photographs (inside GenImage) and RAISE photographs (inside B-Free) are
subject to upstream access agreements, this repository does not redistribute raw images.
Instead, it ships the exact desensitized split manifests in ``results/manifests/*.jsonl.gz``
and this utility to materialize and verify all 10 splits locally from official upstream downloads.

Usage:
    # Materialize GenImage splits (Table 1 + Table 2) from locally downloaded
    # Hugging Face nebula/GenImage-arrow (commit 3f4b9f921a673be09a93b335ed728cea0c6ecf33),
    # materialize B-Free 500 scenes (Table 2) from official B-Free zip archives,
    # and run full SHA-256 verification:
    python scripts/prepare_datasets.py prepare-genimage --arrow-dir /path/to/GenImage-arrow --out-dir data \\
      && python scripts/prepare_datasets.py prepare-bfree --bfree-dir /path/to/B-Free --out-dir data \\
      && python scripts/prepare_datasets.py verify --data-root data
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFESTS_DIR = REPO_ROOT / "results" / "manifests"

GENIMAGE_HF_REPO = "nebula/GenImage-arrow"
GENIMAGE_HF_REVISION = "3f4b9f921a673be09a93b335ed728cea0c6ecf33"

GENIMAGE_SPLITS = (
    "t1_train",
    "t1_val",
    "t1_test",
    "t1_supplementary_clean",
    "t1_intervention_holdout",
    "t1_new_image_set",
    "t2_train_mix",
    "t2_calibration_800",
    "t2_vqdm_wukong_2000",
)

ALL_SPLITS = GENIMAGE_SPLITS + ("t2_bfree_500_scenes",)


def load_manifest(split_name: str) -> list[dict]:
    path = MANIFESTS_DIR / f"{split_name}.jsonl.gz"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def preprocess_448_rgb(raw_bytes: bytes) -> bytes:
    """Convert raw image bytes to RGB, resize short side to 448 px, center-crop 448x448, encode PNG."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        scale = 448.0 / min(w, h)
        nw = max(448, int(round(w * scale)))
        nh = max(448, int(round(h * scale)))
        if (nw, nh) != (w, h):
            rgb = rgb.resize((nw, nh), Image.Resampling.BICUBIC)
        left = (nw - 448) // 2
        top = (nh - 448) // 2
        cropped = rgb.crop((left, top, left + 448, top + 448))
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        return buf.getvalue()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_rgb_sha256(png_bytes: bytes) -> str:
    with Image.open(io.BytesIO(png_bytes)) as img:
        rgb = img.convert("RGB")
        if rgb.size != (448, 448):
            raise ValueError(f"Expected 448x448 image, got {rgb.size}")
        return hashlib.sha256(rgb.tobytes()).hexdigest()


def _dest_path(out_root: Path, rel: str) -> Path:
    return out_root / (rel[len("data/") :] if rel.startswith("data/") else rel)


def _check_digests(raw_bytes: bytes, png_bytes: bytes, row: dict) -> str | None:
    expected_orig = row.get("original_sha256")
    if expected_orig and sha256_bytes(raw_bytes) != expected_orig:
        return "original_sha256_mismatch"
    expected_proc = row.get("processed_sha256") or row.get("sha256")
    if expected_proc and sha256_bytes(png_bytes) != expected_proc:
        expected_rgb = row.get("canonical_rgb_sha256")
        if not expected_rgb or canonical_rgb_sha256(png_bytes) != expected_rgb:
            return "processed_sha256_mismatch"
    return None


def _verify_one(task: tuple[str, dict]) -> tuple[str, str | None]:
    data_root_str, row = task
    rel = row["image_path"]
    path = _dest_path(Path(data_root_str), rel)
    if not path.exists():
        return rel, "missing"
    raw = path.read_bytes()
    expected_file_sha = row.get("processed_sha256") or row.get("sha256")
    if expected_file_sha and sha256_bytes(raw) != expected_file_sha:
        # Fallback: verify canonical decoded RGB hash in case PNG encoder version differs
        expected_rgb = row.get("canonical_rgb_sha256")
        if not expected_rgb or canonical_rgb_sha256(raw) != expected_rgb:
            return rel, "sha256_mismatch"
    return rel, None


def cmd_verify(args: argparse.Namespace) -> int:
    splits = args.splits or list(ALL_SPLITS)
    workers = args.workers or min(8, os.cpu_count() or 4)
    total = 0
    errors = 0
    for split in splits:
        rows = load_manifest(split)
        tasks = [(str(args.data_root), r) for r in rows]
        bad = []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rel, err in pool.map(_verify_one, tasks, chunksize=64):
                if err is not None:
                    bad.append((rel, err))
        total += len(rows)
        errors += len(bad)
        status = "OK" if not bad else f"FAILED ({len(bad)} errors)"
        print(f"  [{status}] {split:26s}: {len(rows):5d} rows")
        for rel, err in bad[:5]:
            print(f"     - {rel}: {err}")
    print(f"Verified {total} manifest rows across {len(splits)} splits; errors={errors}")
    return 0 if errors == 0 else 1


def _report_prepare(label: str, requested: list[dict], status: list[str], out_root: Path) -> int:
    written = sum(1 for s in status if s == "ok")
    missing = [(row["image_path"], row["source_path"]) for row, s in zip(requested, status) if s == "missing"]
    mismatches = [(row["image_path"], s) for row, s in zip(requested, status) if s not in ("ok", "missing")]
    print(
        f"Materialized {written} / {len(requested)} {label} rows into {out_root} "
        f"(missing={len(missing)}, mismatches={len(mismatches)})"
    )
    for rel, sp in missing[:5]:
        print(f"  [MISSING]  {rel} (source: {sp})")
    for rel, err in mismatches[:5]:
        print(f"  [MISMATCH] {rel}: {err}")
    return 0 if not missing and not mismatches else 1


def cmd_prepare_genimage(args: argparse.Namespace) -> int:
    try:
        import pyarrow as pa
        import pyarrow.ipc as pa_ipc
    except ImportError as exc:
        raise SystemExit("pyarrow is required to read nebula/GenImage-arrow shards.") from exc

    splits = args.splits or list(GENIMAGE_SPLITS)
    requested: list[dict] = []
    needed: dict[str, list[int]] = {}
    for split in splits:
        for row in load_manifest(split):
            idx = len(requested)
            requested.append(row)
            needed.setdefault(row["source_path"], []).append(idx)

    arrow_files = sorted(Path(args.arrow_dir).rglob("*.arrow"))
    if not arrow_files:
        raise SystemExit(
            f"No .arrow files found under {args.arrow_dir}. Download {GENIMAGE_HF_REPO} "
            f"(revision {GENIMAGE_HF_REVISION}) first."
        )

    status = ["missing"] * len(requested)
    out_root = Path(args.out_dir)
    for af in arrow_files:
        with pa.memory_map(str(af), "r") as source:
            try:
                reader = pa_ipc.open_stream(source)
                table = reader.read_all()
            except pa.ArrowInvalid:
                source.seek(0)
                reader = pa_ipc.open_file(source)
                table = reader.read_all()
        cols = set(table.column_names)
        path_col = "path" if "path" in cols else ("image_path" if "image_path" in cols else None)
        img_col = "image" if "image" in cols else None
        if not path_col or not img_col:
            continue
        paths = table[path_col].to_pylist()
        images = table[img_col].to_pylist()
        for sp, img_cell in zip(paths, images):
            indices = needed.get(sp)
            if not indices or all(status[i] == "ok" for i in indices):
                continue
            raw_bytes = img_cell["bytes"] if isinstance(img_cell, dict) else img_cell
            png_bytes = preprocess_448_rgb(raw_bytes)
            for idx in indices:
                if status[idx] == "ok":
                    continue
                row = requested[idx]
                err = _check_digests(raw_bytes, png_bytes, row)
                if err is not None:
                    status[idx] = err
                    continue
                dst = _dest_path(out_root, row["image_path"])
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(png_bytes)
                status[idx] = "ok"
    return _report_prepare("GenImage", requested, status, out_root)


def cmd_prepare_bfree(args: argparse.Namespace) -> int:
    rows = load_manifest("t2_bfree_500_scenes")
    needed: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        needed.setdefault(row["source_path"], []).append(idx)

    bfree_dir = Path(args.bfree_dir)
    zips = sorted(bfree_dir.rglob("*.zip"))
    if not zips:
        raise SystemExit(f"No .zip archives found under {bfree_dir}. Download B-Free archives upstream first.")

    status = ["missing"] * len(rows)
    out_root = Path(args.out_dir)
    for zpath in zips:
        with zipfile.ZipFile(zpath, "r") as zf:
            names = set(zf.namelist())
            for sp in sorted(names & needed.keys()):
                indices = needed[sp]
                if all(status[i] == "ok" for i in indices):
                    continue
                raw_bytes = zf.read(sp)
                png_bytes = preprocess_448_rgb(raw_bytes)
                for idx in indices:
                    if status[idx] == "ok":
                        continue
                    row = rows[idx]
                    err = _check_digests(raw_bytes, png_bytes, row)
                    if err is not None:
                        status[idx] = err
                        continue
                    dst = _dest_path(out_root, row["image_path"])
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(png_bytes)
                    status[idx] = "ok"
    return _report_prepare("B-Free", rows, status, out_root)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Reconstruct and verify dissertation 448x448 base image splits from official upstream datasets."
    )
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="Verify materialized images against results/manifests/*.jsonl.gz")
    pv.add_argument("--data-root", type=Path, default=Path("data"), help="Root directory containing split folders")
    pv.add_argument("--splits", nargs="*", choices=ALL_SPLITS, help="Optional subset of splits to verify")
    pv.add_argument("--workers", type=int, default=0, help="Worker processes (default: min(8, cpu_count))")
    pv.set_defaults(func=cmd_verify)

    pg = sub.add_parser(
        "prepare-genimage",
        help=f"Reconstruct GenImage splits from local {GENIMAGE_HF_REPO} ({GENIMAGE_HF_REVISION[:7]}) Arrow shards",
    )
    pg.add_argument("--arrow-dir", type=Path, required=True, help="Local checkout of nebula/GenImage-arrow")
    pg.add_argument("--out-dir", type=Path, default=Path("data"), help="Output data root directory")
    pg.add_argument("--splits", nargs="*", choices=GENIMAGE_SPLITS, help="Optional subset of GenImage splits")
    pg.set_defaults(func=cmd_prepare_genimage)

    pb = sub.add_parser("prepare-bfree", help="Reconstruct B-Free 500-scene split from official B-Free archives")
    pb.add_argument("--bfree-dir", type=Path, required=True, help="Local directory containing official B-Free zip archives")
    pb.add_argument("--out-dir", type=Path, default=Path("data"), help="Output data root directory")
    pb.set_defaults(func=cmd_prepare_bfree)
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
