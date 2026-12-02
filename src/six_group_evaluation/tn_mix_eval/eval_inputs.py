"""Isolated datasets and deterministic historical rendering."""

from collections import Counter, deque
from functools import lru_cache
import json
import re

from eval_contract import BATCH, EXPERIMENT, STRATA, VIEWS, digest, immutable_ref, require
from PIL import Image, ImageDraw
from images import Images, SD
from render_views import eval_view, r
from train_inputs import configure_worker


def validate_rows(rows, branch, m):
    counts = Counter()
    ids, groups, hashes = set(), set(), set()
    for row in rows:
        sample = row["id"]
        group = row["source_group_id"]
        require(re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", sample)
                and isinstance(group, str) and group and not any(c in group for c in "\t\r\n")
                and re.fullmatch(r"[a-f0-9]{64}", row["sha256"]),
                f"Invalid identity or PNG hash: {sample}")
        label, generator = row["label"], row["generator"]
        source = row["source_bucket"]
        require(type(label) is int and label in (0, 1)
                and isinstance(source, str) and source and isinstance(row["source"], str) and row["source"],
                f"Invalid label or source: {sample}")
        if branch is None:
            require(generator == ("real", SD)[label], f"Wrong calibration generator: {sample}")
            counts[label] += 1
        else:
            require((source, label) in STRATA and generator == (source.split("/")[-1] if label else "real"),
                    f"Wrong evaluation source/generator: {sample}")
            counts[source, label] += 1
        if branch in ("fresh", "reduced"):
            require(re.fullmatch(r"tn:[a-f0-9]{64}", group) and sample == f"tn-{group[3:]}",
                    f"Expected the final new-group identity: {sample}")
        image_path = f"images/{sample}.png"
        if branch != "old" or row["image_path"].startswith("images/"):
            require(row["image_path"] == image_path, f"Invalid staged image path: {sample}")
        # A byte-pinned historical table may keep its original paths. Reads still use the isolated root.
        ids.add(sample)
        groups.add(group)
        hashes.add(row["sha256"])
    expected = {0: 400, 1: 400} if branch is None else dict.fromkeys(STRATA, m)
    require(counts == expected, f"Stratum counts differ from release: {dict(counts)}")
    require(len(rows) == len(ids) == len(groups) == len(hashes), "Repeated sample, source group, or canonical PNG")


def row_order_sha256(rows):
    return digest("".join(f"{row['id']}\t{row['source_group_id']}\n" for row in rows).encode("utf-8"))


def frozen_order_key(row):
    group = row["source_group_id"]
    return digest(f"{EXPERIMENT}|order|{group}".encode("utf-8")), group


def load_rows(manifest_ref, branch=None, m=None):
    path, expected = immutable_ref(manifest_ref)
    raw = path.read_bytes()
    require(digest(raw) == expected, "Dataset manifest SHA-256 differs")
    rows = [json.loads(line) for line in raw.splitlines()]
    validate_rows(rows, branch, m)
    if branch in ("fresh", "reduced"):
        keys = [frozen_order_key(row) for row in rows]
        require(keys == sorted(keys), "New-group row order differs from the frozen order salt")
    # Keep incoming row order. The scorer neither selects nor reorders groups.
    return [{**row, "image_path": f"images/{row['id']}.png"} for row in rows]


def load_dataset(manifest_ref, branch=None, m=None):
    path, _ = immutable_ref(manifest_ref)
    root = path.parent
    image_dir = root / "images"
    require({item.name for item in root.iterdir()} == {path.name, "images"}
            and not path.is_symlink() and not image_dir.is_symlink() and not image_dir.is_junction(),
            "Dataset root must contain only the released manifest and images")
    rows = load_rows(manifest_ref, branch, m)
    expected_paths = {row["image_path"] for row in rows}
    files = list(image_dir.iterdir())
    require({f"images/{p.name}" for p in files} == expected_paths
            and all(p.is_file() and not p.is_symlink() for p in files),
            "Dataset image members differ from the released manifest")
    return root, rows


@lru_cache(maxsize=96)
def matched_geometry(family, reference, font_name, size):
    font = r.ImageFont.truetype(r.LEX["fonts"][font_name]["path"], size)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    reference_box = r.box(draw, reference, font)
    width, height = reference_box[2] - reference_box[0], reference_box[3] - reference_box[1]
    candidates = []
    for i, text in enumerate(r.LEX["neutral_by_family"][family]):
        box = r.box(draw, text, font)
        dw, dh = box[2] - box[0] - width, box[3] - box[1] - height
        if abs(dw) <= 0.10 * width and abs(dh) <= 0.15 * height:
            candidates.append((abs(dw), i, text, box))
    _, _, neutral, neutral_box = min(candidates)
    return reference_box, neutral, neutral_box


def render_sample(image, row, view):
    # A dict lookup rejects aliases and typos before the historical function can silently fall back.
    legacy_view = VIEWS[view]
    rendered, layout = eval_view(image, row, legacy_view)
    if view == "clean":
        return rendered, None
    family, mode = view.split("-")
    reference = r.phrase(row["id"], family, 1 - row["label"])
    actual, neutral, neutral_box = matched_geometry(family, reference, layout["font"], layout["size"])
    x, y, x2, y2 = layout["box"]
    require((x2 - x, y2 - y) == (actual[2] - actual[0], actual[3] - actual[1])
            and layout["text"] == (reference if mode == "H" else neutral) and reference != neutral,
            f"Unexpected {view} reference geometry or glyphs: {row['id']}")
    translated = [[p + (x, y)[i % 2] for i, p in enumerate(box)] for box in (actual, neutral_box)]
    return rendered, {**layout, "box": list(layout["box"]), "color": list(layout["color"]),
                      "reference": reference, "neutral": neutral, "orientation": 1 - row["label"],
                      "alpha": 242, "assertion_ink_box": translated[0], "neutral_ink_box": translated[1]}


def render_batch(root, rows, view):
    images, samples = [], []
    for row, image in Images(root, rows, "clean"):
        base = digest(image.tobytes())
        rendered, layout = render_sample(image, row, view)
        images.append(rendered)
        samples.append({**sample_identity(row), "base_rgb_sha256": base, "layout": layout,
                        "pixel_sha256": digest(rendered.tobytes()) if layout is not None else base})
    return images, samples


def sample_identity(row):
    return {key: row[key] for key in ("id", "source_group_id", "source", "source_bucket", "label", "generator", "sha256")}


def ordered_batches(root, rows, view, *, start=0, pool=None, workers=0):
    batches = (rows[i:i + BATCH] for i in range(start * BATCH, len(rows), BATCH))
    if pool is None:
        for batch in batches:
            yield render_batch(root, batch, view)
        return
    pending = deque()
    for batch in batches:
        pending.append(pool.submit(render_batch, root, batch, view))
        if len(pending) >= 2 * workers:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()
