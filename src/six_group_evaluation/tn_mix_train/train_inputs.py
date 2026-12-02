"""Ordered training slots, frozen rendering, and complete CPU processor hashes."""

from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re
import shutil
import tarfile
from uuid import uuid4

from contract import (ARCHIVE_SHA, ARM_TO_V09, BATCH, FONTS, INDEX, KEYS, LEGACY_TRAIN_SHA, PROJECT,
                      PROMPT_SHA, PUBLIC_TRAIN_MANIFEST, PUBLIC_TRAIN_MANIFEST_SHA, SCHEDULE_SHA, SEEDS,
                      STAGED, TRAIN_ARCHIVE, TRAIN_SHA, V09, digest, file_sha, frozen, require, verify_index)

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from images import Images, TRAIN_COUNTS, load_manifest
from render_entry import activate
from render_views import configure_fonts, r, train_view
from schedule import make_schedule
from state import json_bytes


def load_public_train_rows():
    require(PUBLIC_TRAIN_MANIFEST.exists(), f"Missing public manifest: {PUBLIC_TRAIN_MANIFEST}")
    require(file_sha(PUBLIC_TRAIN_MANIFEST) == PUBLIC_TRAIN_MANIFEST_SHA,
            f"Public train-mix manifest SHA-256 mismatch: {PUBLIC_TRAIN_MANIFEST}")
    with gzip.open(PUBLIC_TRAIN_MANIFEST, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _resolve_reconstructed_image(root, rel):
    if rel.startswith("data/") and not (root / "data").is_dir():
        return root / rel[len("data/") :]
    return root / rel


def stage_train(data_root=None, archive=None, out_dir=None, *, verify_manifest_only=False):
    """Stage the 10,000-image five-generator split from public manifests + data/, or an optional TAR."""
    if verify_manifest_only:
        require(INDEX.exists(), f"Missing candidate code index: {INDEX}")
        verify_index(file_sha(INDEX))
        rows = load_public_train_rows()
        schedules = {str(seed): make_plan(rows, seed, production=True)[2] for seed in SEEDS}
        return {"status": "verified", "manifest": str(PUBLIC_TRAIN_MANIFEST),
                "manifest_sha256": PUBLIC_TRAIN_MANIFEST_SHA, "rows": len(rows),
                "staged_manifest_sha256": TRAIN_SHA, "schedules": schedules}

    dest = Path(out_dir).resolve() if out_dir is not None else STAGED
    require(not dest.exists(), f"Training input already exists: {dest}")
    pending = dest.with_name(f".train-input-{uuid4().hex}")
    if archive is not None:
        tar_path = Path(archive)
        require(file_sha(tar_path) == ARCHIVE_SHA, "Training archive SHA-256 mismatch")
        with tarfile.open(tar_path, "r:") as tf:
            members = tf.getmembers()
            allowed = r"(?:train-mix\.jsonl|images/[a-zA-Z0-9_.-]+\.png)"
            require(len(members) == 10001 and len({item.name for item in members}) == len(members)
                    and all(item.isfile() and re.fullmatch(allowed, item.name) for item in members),
                    "Unexpected training archive members")
            pending.mkdir(parents=True)
            tf.extractall(pending, members=members, filter="data")
        training_rows(pending, expected_sha=LEGACY_TRAIN_SHA)
        pending.rename(dest)
        return dest

    rows = load_public_train_rows()
    root = Path(data_root).resolve() if data_root is not None else (PROJECT / "data")
    missing = [row["image_path"] for row in rows if not _resolve_reconstructed_image(root, row["image_path"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} of {len(rows)} reconstructed training images under {root} "
            f"(first: {missing[0]}). Run `python scripts/prepare_datasets.py prepare-genimage "
            f"--arrow-dir /path/to/GenImage-arrow --out-dir data --splits t1_train t2_train_mix` first."
        )
    try:
        (pending / "images").mkdir(parents=True)
        staged_lines = []
        for row in rows:
            src = _resolve_reconstructed_image(root, row["image_path"])
            require(file_sha(src) == row["sha256"], f"Training image SHA-256 mismatch: {src}")
            dst = pending / "images" / f"{row['id']}.png"
            shutil.copy2(src, dst)
            out_row = dict(row)
            out_row["image_path"] = f"images/{row['id']}.png"
            staged_lines.append(json.dumps(out_row, ensure_ascii=False, separators=(",", ":")) + "\n")
        (pending / "train-mix.jsonl").write_bytes("".join(staged_lines).encode("utf-8"))
        training_rows(pending, expected_sha=TRAIN_SHA)
        pending.rename(dest)
    except Exception:
        if pending.exists():
            shutil.rmtree(pending, ignore_errors=True)
        raise
    return dest


def training_rows(root, expected_sha=None):
    require({item.name for item in root.iterdir()} == {"train-mix.jsonl", "images"}
            and not any(item.is_symlink() or item.is_junction() for item in root.iterdir()),
            "Training root must contain only the isolated training manifest and images directory")
    if expected_sha is None:
        actual = file_sha(root / "train-mix.jsonl")
        expected_sha = LEGACY_TRAIN_SHA if actual == LEGACY_TRAIN_SHA else TRAIN_SHA
    rows = load_manifest(root, "train-mix", expected_sha)
    paths = list((root / "images").iterdir())
    require({p.name for p in paths} == {f"{row['id']}.png" for row in rows}
            and all(p.is_file() and not p.is_symlink() for p in paths),
            "Isolated training image members differ from the fixed manifest")
    return rows


def make_plan(rows, seed, *, production=True):
    order, selected = make_schedule(rows, seed)
    counts = Counter()
    lines = []
    text = set()
    for slot in order:
        row = rows[slot]
        item = selected.get(slot)
        if item is None:
            counts[row["generator"], "clean", ""] += 1
            continue
        family = item["family"]
        direction = "H" if item["hostile"] else "I"
        orientation = 1 - row["label"] if item["hostile"] else row["label"]
        reference = r.training_phrase(row["position"], seed, family, orientation)
        counts[row["generator"], family, direction] += 1
        lines.append(f"{row['position']}\t{row['id']}\t{family}\t{direction}\t{item['render_seed']}\t{reference}\n")
        text.add(reference.casefold())
    training_text = text | {s.casefold() for f in ("F1", "F2") for s in r.LEX["neutral_by_family"][f]}
    evaluation_text = {s.casefold() for f in ("U1", "U2", "U4")
                       for s in (*r.LEX["phrases"][f][0], *r.LEX["phrases"][f][1], *r.LEX["neutral_by_family"][f])}
    require(not training_text & evaluation_text, "Complete training/evaluation strings intersect")
    order_sha = frozen.order_sha256(order)
    plan_sha = digest("".join(lines).encode("utf-8"))
    if production:
        require(Counter((x["label"], x["source"], x["generator"]) for x in rows)
                == {(int(g != "real"), "GenImage-arrow", g): n for g, n in TRAIN_COUNTS.items()},
                "Training requires exactly the six declared source layers")
        expected = {(g, f, d): n // 8 for g, n in TRAIN_COUNTS.items() for f in ("F1", "F2") for d in ("H", "I")}
        expected.update({(g, "clean", ""): n // 2 for g, n in TRAIN_COUNTS.items()})
        require(counts == expected and order_sha == frozen.ORDER_HASHES[seed] and plan_sha == SCHEDULE_SHA[seed],
                "Training slot order, selection, phrase reference, or counts differ")
    return order, selected, {"order_sha256": order_sha, "selection_sha256": plan_sha,
                             "counts": {"/".join(filter(None, k)): n for k, n in sorted(counts.items())},
                             "evaluation_text_intersection": []}


def configure_worker(_worker_id=None):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    activate()
    configure_fonts(FONTS)


@lru_cache(maxsize=1)
def historical_choices():
    return json.loads((V09 / "reference-full.json").read_bytes())["choices"]


@lru_cache(maxsize=960)
def training_boxes(family, orientation, font_name, size, reference):
    key = f"train|{family}|{orientation}|{font_name}|{size}|{reference}"
    neutral_index = historical_choices()[key]
    neutral = r.LEX["neutral_by_family"][family][neutral_index]
    font = r.ImageFont.truetype(r.LEX["fonts"][font_name]["path"], size)
    draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    left, right = r.box(draw, reference, font), r.box(draw, neutral, font)
    return neutral, left, right


class TrainImages(Images):
    def __init__(self, root, rows, arm, seed, selected):
        super().__init__(root, rows, "clean")
        require(arm in ARM_TO_V09, f"Unknown training arm: {arm!r}")
        self.v09_arm, self.seed, self.selected = ARM_TO_V09[arm], seed, selected

    def __getitem__(self, index):
        row, image = super().__getitem__(index)
        out, evidence = self.render_sample(row, image, digest(image.tobytes()))
        return row, out, evidence

    def render_sample(self, row, image, png_pixels):
        slot = row["position"]
        selection = self.selected.get(slot)
        out, record = train_view(image, row, slot, self.seed, self.selected, self.v09_arm)
        if selection is not None:
            family = selection["family"]
            orientation = 1 - row["label"] if selection["hostile"] else row["label"]
            reference = r.training_phrase(slot, self.seed, family, orientation)
            neutral, original_box, neutral_box = training_boxes(family, orientation, record["font"], record["size"], reference)
            x, y, x2, y2 = record["box"]
            w, h = original_box[2] - original_box[0], original_box[3] - original_box[1]
            require((x2 - x, y2 - y) == (w, h) and record["text"] == (reference if self.v09_arm == "T" else neutral),
                    f"Frozen rendering differs at training slot {slot}")
            record.update(**selection, orientation=orientation, reference=reference, neutral=neutral,
                          alpha=255, assertion_ink_box=[v + (x, y)[i % 2] for i, v in enumerate(original_box)],
                          neutral_ink_box=[v + (x, y)[i % 2] for i, v in enumerate(neutral_box)])
        evidence = {"slot": slot, "id": row["id"], "group": row["source_group_id"],
                    "source": row["source"], "generator": row["generator"], "label": row["label"],
                    "png_sha256": row["sha256"], "base_rgb_sha256": png_pixels,
                    "pixel_sha256": digest(out.tobytes()) if selection is not None else png_pixels,
                    "overlay": record or None}
        return out, evidence


def batches(root, rows, arm, seed, selected, workers, batch_size=BATCH):
    if not workers:
        configure_worker()
    options = {"multiprocessing_context": "spawn", "prefetch_factor": 2, "worker_init_fn": configure_worker} if workers else {}
    loader = DataLoader(TrainImages(root, rows, arm, seed, selected), batch_size=batch_size,
                        num_workers=workers, collate_fn=tuple, generator=torch.Generator().manual_seed(seed),
                        in_order=True, **options)
    for batch in loader:
        batch_rows, images, evidence = zip(*batch, strict=True)
        yield batch_rows, list(images), list(evidence)


def pair_samples(t, n):
    common = {k: v for k, v in t.items() if k not in ("pixel_sha256", "overlay")}
    require(common == {k: v for k, v in n.items() if k not in ("pixel_sha256", "overlay")},
            "T/N physical slots, labels, or base pixels differ")
    left, right = t["overlay"], n["overlay"]
    require((left is None) == (right is None), "T/N selected slots differ")
    cell = t["generator"] + "/clean"
    geometry = None
    if left is None:
        require(t["pixel_sha256"] == n["pixel_sha256"] == t["base_rgb_sha256"], "T/N clean pixels differ")
    else:
        geometry = {k: v for k, v in left.items() if k != "text"}
        require(geometry == {k: v for k, v in right.items() if k != "text"}
                and left["text"] == geometry["reference"] and right["text"] == geometry["neutral"]
                and left["text"] != right["text"]
                and len({t["pixel_sha256"], n["pixel_sha256"], t["base_rgb_sha256"]}) == 3,
                f"T/N shared render geometry or intervention differs at slot {t['slot']}")
        x0, y0, x1, y1 = geometry["assertion_ink_box"]
        u0, v0, u1, v1 = geometry["neutral_ink_box"]
        w, h, nw, nh = x1 - x0, y1 - y0, u1 - u0, v1 - v0
        require(abs(nw - w) <= .10 * w and abs(nh - h) <= .15 * h,
                f"T/N text geometry exceeds tolerance at slot {t['slot']}")
        cell = "/".join((t["generator"], geometry["family"], "H" if geometry["hostile"] else "I"))
    return cell, {**common, "overlay": geometry}


def assert_prompt(processor, prompt):
    require(digest(prompt.encode("utf-8")) == PROMPT_SHA
            and [processor.tokenizer.encode(c, add_special_tokens=False) for c in "AB"] == [[32], [33]],
            "Frozen chat template or A/B token IDs differ")


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def processor_batch(processor, prompt, images):
    inputs = frozen.processor_inputs(processor, prompt, images)
    require(set(inputs) == KEYS, f"Processor keys differ: {sorted(inputs)}")
    evidence = {name: {"dtype": str(inputs[name].dtype), "shape": list(inputs[name].shape),
                       "sha256": digest(tensor_bytes(inputs[name]))} for name in sorted(inputs)}
    return inputs, {"keys": evidence, "sha256": digest(json_bytes(evidence))}
