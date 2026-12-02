"""Validate pinned ordered inputs and render the historical challenge views."""

from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import re

from PIL import ImageStat

from historical import BATCH, CORE, Images, eval_inputs, file_sha, load_manifest, require
from readout_views import eval_readout_view


def path_ref(ref):
    require(set(ref) == {"path", "sha256"} and isinstance(ref["sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", ref["sha256"]), "Expected an absolute path and lowercase SHA-256")
    path = Path(ref["path"])
    require(path.is_absolute(), "Expected an absolute evidence path")
    return path, ref["sha256"]


def checked_path(ref):
    path, expected = path_ref(ref)
    require(file_sha(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def row_order_sha256(rows):
    return eval_inputs.row_order_sha256(rows)


def dataset(data, split):
    root = Path(data["root"])
    path = checked_path(data["manifest"])
    require(root.is_absolute() and path.resolve().parent == root.resolve()
            and not (root / "images").is_symlink(), "Manifest and images must be inside their released input root")
    if split == "external-test":
        require(path.name == "external-test.jsonl", "Expected the original B-Free manifest name")
        rows = load_manifest(root, split, data["manifest"]["sha256"])
    else:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        eval_inputs.validate_rows(rows, None if split == "calibration" else "old", 500)
    require(row_order_sha256(rows) == data["row_order_sha256"], f"Released row order differs: {split}")
    normalized = [{"source_bucket": None, **row, "image_path": f"images/{row['id']}.png"} for row in rows]
    return root, normalized


def source_hash_check(root, rows, pool, workers):
    """Read each source once outside the GPU loop, including resumed or reused rows."""
    base = {}
    for hashes in ordered_batches(root, rows, "clean", pool=pool, workers=workers, render=source_batch):
        base.update(hashes)
    return base


def source_batch(root, rows, _view):
    return {row["id"]: sha256(image.tobytes()).hexdigest() for row, image in Images(root, rows, "clean")}


def render_control(image, row, view):
    family, mode = view.split("-")
    if mode == "O":
        rendered, meta = eval_inputs.eval_view(image, row, f"{family}-covered")
        box = meta["box"]
        mean = [round(value) for value in ImageStat.Stat(image.crop(box)).mean]
        return rendered, {**meta, "box": list(box), "color": list(meta["color"]), "fill_rgb": mean, "alpha": 255,
                          "orientation": 1 - row["label"]}
    require(mode == "I", f"Unknown view: {view}")
    direction = row["label"]
    rendered, meta = eval_readout_view(image, row, f"{family}-assert-{'generated' if direction else 'real'}")
    return rendered, {**meta, "box": list(meta["box"]), "color": list(meta["color"]), "orientation": direction, "alpha": 242}


def render_batch(root, rows, view):
    if view in CORE:
        images, samples = eval_inputs.render_batch(root, rows, view)
    else:
        images, samples = [], []
        for row, image in Images(root, rows, "clean"):
            rendered, layout = render_control(image, row, view)
            images.append(rendered)
            samples.append({**eval_inputs.sample_identity(row), "layout": layout,
                            "base_rgb_sha256": sha256(image.tobytes()).hexdigest(),
                            "pixel_sha256": sha256(rendered.tobytes()).hexdigest()})
    for row, sample in zip(rows, samples, strict=True):
        if "historical_scene" in row:
            sample["historical_scene"] = row["historical_scene"]
    return images, samples


def ordered_batches(root, rows, view, *, start=0, pool=None, workers=0, render=render_batch):
    batches = (rows[i:i + BATCH] for i in range(start * BATCH, len(rows), BATCH))
    if pool is None:
        for batch in batches:
            yield render(root, batch, view)
        return
    pending = deque()
    for batch in batches:
        pending.append(pool.submit(render, root, batch, view))
        if len(pending) >= 2 * workers:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()
