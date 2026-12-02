"""Read the isolated release manifests and prepare ordered image batches."""

from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import re

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


SD = "stable_diffusion_v_1_4"
TRAIN_COUNTS = {"real": 5000, SD: 1000, "ADM": 1000, "BigGAN": 1000, "glide": 1000, "Midjourney": 1000}
CAL_COUNTS = {"real": 400, SD: 400}
EXTERNAL_GENERATORS = {"real", "flux", "sd3.5"}
ORIGINAL_LABEL_ORDER = "8e8a18611b7c5df3931b9f3ea7cd39dfb09d334b5a0e9552bd35a090991bbe28"
MATCHED = {"down": 128, "resize": "bicubic", "jpeg_quality": 75, "subsampling": 2,
           "progressive": False, "optimize": False, "up": 448}


def load_manifest(root, split, expected_sha):
    path = root / f"{split}.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"Manifest SHA-256 mismatch: {path}")
    rows = [json.loads(line) for line in raw.splitlines()]
    for row in rows:
        if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*", row["id"]):
            raise ValueError(f"Invalid sample ID: {row['id']}")
        image_path = Path(row["image_path"])
        if row["image_path"] != f"images/{row['id']}.png" or not (root / image_path).resolve().is_relative_to(root):
            raise ValueError(f"Expected an image inside the release: {image_path}")
        if not isinstance(row["source_group_id"], str) or not row["source_group_id"]:
            raise ValueError(f"Missing group ID: {row['id']}")
        if type(row["label"]) is not int or row["label"] != int(row["generator"] != "real"):
            raise ValueError(f"Invalid label for {row['id']}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["sha256"]):
            raise ValueError(f"Invalid image SHA-256 for {row['id']}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate sample ID: {path}")
    if split != "external-test" and len({row["source_group_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate source group ID: {path}")

    if split == "train-mix":
        positions = (row["position"] for row in rows)
        labels = bytes(row["label"] for row in rows)
        if (Counter(row["generator"] for row in rows) != TRAIN_COUNTS
                or list(positions) != list(range(10000))
                or hashlib.sha256(labels).hexdigest() != ORIGINAL_LABEL_ORDER):
            raise ValueError("Training count, slot position, or historical label order differs")
    elif split == "calibration":
        if Counter(row["generator"] for row in rows) != CAL_COUNTS:
            raise ValueError("Calibration requires 400 real and 400 SD1.4 images")
    elif split == "main-test":
        counts = Counter((row["source_bucket"], row["generator"]) for row in rows)
        if counts != {(f"test/{source}", gen): 500 for source in ("VQDM", "wukong") for gen in ("real", source)}:
            raise ValueError("Main test requires 500 real and 500 generated images per source")
    else:
        groups = defaultdict(list)
        for row in rows:
            groups[row["source_group_id"]].append(row)
        flags = Counter()
        for group, items in groups.items():
            flags_in_group = {row["historical_scene"] for row in items}
            if (len(items) != 3 or {row["generator"] for row in items} != EXTERNAL_GENERATORS
                    or len(flags_in_group) != 1 or any(type(row["historical_scene"]) is not bool for row in items)):
                raise ValueError(f"Invalid B-Free scene triplet: {group}")
            flags[items[0]["historical_scene"]] += 1
        if flags != {True: 43, False: 457}:
            raise ValueError("External test requires 43 historical and 457 fresh B-Free triplets")
    return rows


class Images(Dataset):
    def __init__(self, root, rows, view):
        self.root = root
        self.rows = rows
        self.view = view

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = (self.root / row["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"PNG SHA-256 mismatch: {row['id']}")
        with Image.open(io.BytesIO(raw)) as png:
            if png.format != "PNG" or png.mode != "RGB" or png.size != (448, 448):
                raise ValueError(f"Expected canonical RGB PNG at 448×448: {row['id']}")
            image = png.convert("RGB")
        if self.view == "matched":
            smaller = image.resize((128, 128), Image.Resampling.BICUBIC)
            with io.BytesIO() as encoded:
                smaller.save(encoded, "JPEG", quality=75, subsampling=2, progressive=False, optimize=False)
                encoded.seek(0)
                with Image.open(encoded) as jpeg:
                    image = jpeg.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
        return row, image


def ordered_batches(root, rows, view, workers, seed, batch_size):
    # DataLoader's private generator keeps loader startup out of the LoRA RNG stream.
    options = {"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}
    batches = DataLoader(Images(root, rows, view), batch_size=batch_size, num_workers=workers,
                         collate_fn=tuple, generator=torch.Generator().manual_seed(seed), **options)
    for batch in batches:
        batch_rows, images = zip(*batch)
        yield batch_rows, list(images)
