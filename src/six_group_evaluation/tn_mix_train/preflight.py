"""CPU acceptance of the actual training renderer and the complete paired schedule."""

from collections import Counter
import hashlib
import tempfile
import time
from pathlib import Path

from contract import (ARMS, ARM_TO_V09, EXPERIMENT, HERE, PROJECT, PROTOCOL, PROTOCOL_SHA, RENDER_REFERENCE,
                      RENDER_REFERENCE_SHA, SEEDS, STAGED, TRAIN_SHA, WORKERS, digest, file_sha, read_pinned,
                      require, verify_index)
from checkpoint import now
from train_inputs import TrainImages, batches, configure_worker, historical_choices, make_plan, pair_samples, training_rows

from images import Images
from PIL import Image, ImageDraw
from render_views import r
from state import json_bytes, write_json
import torch
from torch.utils.data import DataLoader


def fixture_reference():
    expected = read_pinned(RENDER_REFERENCE, RENDER_REFERENCE_SHA)
    for path, sha in expected["source_sha256"].items():
        require(file_sha(PROJECT / path) == sha, f"Rendering reference dependency differs: {path}")
    require(ARM_TO_V09 == expected["arm_to_v09_train_view_arg"], "Protocol training arm map differs")
    fixture = expected["fixture"]
    metadata = fixture["image"]
    image = Image.new(metadata["mode"], (metadata["width"], metadata["height"]), tuple(metadata["constant_rgb"]))
    cases, clean = [], []
    with tempfile.TemporaryDirectory(prefix="reference-", dir=HERE) as temp:
        root = Path(temp)
        path = root / "fixture.png"
        image.save(path)
        row = {"id": fixture["row_id"], "source_group_id": "synthetic", "position": fixture["slot"],
               "image_path": path.name, "sha256": file_sha(path), "source": "synthetic", "generator": "synthetic"}
        for ref in expected["train_pairs"]:
            row["label"] = ref["label"]
            plan = {fixture["slot"]: {"family": ref["family"], "hostile": ref["orientation"] == "H",
                                      "render_seed": fixture["render_seed"]}}
            realized, pair = {}, []
            for arm in ARMS:
                _, images, samples = next(batches(root, [row], arm, fixture["training_seed"], plan, 0))
                sample = samples[0]
                chosen = sample["overlay"]
                geometry = {key: chosen[key] for key in ref["shared_geometry"]}
                actual = {"text": chosen["text"], "rgb_sha256": digest(images[0].tobytes())}
                require(json_bytes(geometry) == json_bytes(ref["shared_geometry"]) and actual == ref[arm]
                        and sample["pixel_sha256"] == actual["rgb_sha256"], f"R1 production fixture differs: {ref}, {arm}")
                realized[arm] = {**actual, "v09_arm": ARM_TO_V09[arm], "geometry": geometry}
                pair.append(sample)
            pair_samples(*pair)
            cases.append({"label": row["label"], "family": ref["family"], "orientation": ref["orientation"],
                          "slot": fixture["slot"], "seed": fixture["training_seed"], "render_seed": fixture["render_seed"],
                          "arms": realized})
        for label in (0, 1):
            row["label"] = label
            for arm in ARMS:
                _, images, samples = next(batches(root, [row], arm, fixture["training_seed"], {}, 0))
                pixel = digest(images[0].tobytes())
                require(pixel == expected["unselected_train_and_clean_eval_rgb_sha256"] == samples[0]["pixel_sha256"]
                        and samples[0]["overlay"] is None, f"Unselected production slot changed: {arm}/{label}")
                clean.append({"label": label, "arm": arm, "rgb_sha256": pixel})
        rejected = []
        for arm in ("T", "N", "C", "t-mix", "unknown"):
            try:
                TrainImages(root, [row], arm, fixture["training_seed"], {})
            except ValueError as error:
                require(str(error).startswith("Unknown training arm"), str(error))
                rejected.append(arm)
            else:
                raise ValueError(f"Unknown arm reached the renderer: {arm}")
    require(len(cases) == 8 and len(clean) == 4, "R1 training fixture coverage differs")
    return {"reference_sha256": RENDER_REFERENCE_SHA, "fixture": fixture, "train_pairs": cases,
            "unselected": clean, "invalid_arms_rejected": rejected}


def geometry_reference():
    configure_worker()
    choices = historical_choices()
    draw = ImageDraw.Draw(Image.new("RGB", (448, 448)))
    fonts, alternatives, observed = {}, {}, {}
    for key, expected in choices.items():
        _, family, _, font_key, size, ref = key.split("|", 5)
        token = font_key, int(size)
        if token not in fonts:
            fonts[token] = r.ImageFont.truetype(r.LEX["fonts"][font_key]["path"], int(size))
        font = fonts[token]
        x0, y0, x1, y1 = r.box(draw, ref, font)
        width, height = x1 - x0, y1 - y0
        pair = family, token
        if pair not in alternatives:
            boxes = [r.box(draw, phrase, font) for phrase in r.LEX["neutral_by_family"][family]]
            alternatives[pair] = [(a1 - a0, b1 - b0) for a0, b0, a1, b1 in boxes]
        actual = min((abs(w - width), i) for i, (w, h) in enumerate(alternatives[pair])
                     if abs(w - width) <= .10 * width and abs(h - height) <= .15 * height)[1]
        require(actual == expected, f"Historical neutral geometry differs: {key}")
        observed[key] = actual
    require(len(observed) == 960, "Historical geometry coverage differs")
    return {"count": len(observed), "mismatches": 0, "choices_sha256": digest(json_bytes(observed))}


class PairedTrainingImages(Images):
    """Decode each PNG once and call the production renderer for each seed and arm."""

    def __init__(self, rows, plans):
        super().__init__(STAGED, rows, "clean")
        self.pairs = [[TrainImages(STAGED, rows, arm, seed, plan) for arm in ARMS] for seed, plan in plans]

    def __getitem__(self, index):
        row, image = super().__getitem__(index)
        base = digest(image.tobytes())
        evidence = []
        for t, n in self.pairs:
            one, two = (renderer.render_sample(row, image, base)[1] for renderer in (t, n))
            cell, common = pair_samples(one, two)
            evidence.append((cell, digest(json_bytes(common)), one["pixel_sha256"], two["pixel_sha256"]))
        return index, evidence


def all_slots(rows):
    planned = {seed: make_plan(rows, seed) for seed in SEEDS}
    loader = DataLoader(PairedTrainingImages(rows, [(seed, planned[seed][1]) for seed in SEEDS]),
                        batch_size=8, num_workers=WORKERS, collate_fn=tuple, multiprocessing_context="spawn",
                        prefetch_factor=2, worker_init_fn=configure_worker, generator=torch.Generator().manual_seed(SEEDS[0]),
                        in_order=True)
    ordered_slots = []
    for group in loader:
        for index, payload in group:
            require(index == len(ordered_slots), "Pair audit changed manifest slot order")
            ordered_slots.append(payload)
        if len(ordered_slots) % 1000 == 0:
            print(f"CPU paired render slots {len(ordered_slots)}/{len(rows)} across three seeds", flush=True)
    require(len(ordered_slots) == len(rows) == 10000, "Incomplete full paired audit")
    summary = {}
    for col, (seed, (order, _, spec)) in enumerate(planned.items()):
        counts = Counter()
        commits = {}
        for slot in order:
            cell, *hashes = ordered_slots[slot][col]
            counts[cell] += 1
            if cell not in commits:
                commits[cell] = hashlib.sha256()
            for value in hashes:
                commits[cell].update(bytes.fromhex(value))
        require(counts == spec["counts"], f"Paired source/family/direction coverage differs: {seed}")
        summary[str(seed)] = {"schedule": spec, "slots": len(order), "clean_slots": sum(n for k, n in counts.items() if k.endswith("/clean")),
                              "overlay_cells": {k: {"pairs": counts[k], "sha256": commits[k].hexdigest()}
                                                for k in sorted(counts) if not k.endswith("/clean")}}
        require(len(summary[str(seed)]["overlay_cells"]) == 24, f"T/N overlay cell count differs: {seed}")
    return summary


def cpu_preflight(index_sha):
    verify_index(index_sha)
    require(file_sha(PROTOCOL) == PROTOCOL_SHA, "Reviewed training protocol bytes differ")
    out = HERE / "cpu-preflight.json"
    require(not out.exists(), "CPU preflight receipt already exists")
    started = time.perf_counter()
    reference = fixture_reference()
    geometry = geometry_reference()
    seeds = all_slots(training_rows(STAGED))
    require(not torch.cuda.is_initialized(), "CPU preflight initialized CUDA")
    write_json(out, {"schema": "tn-mix-cpu-preflight-v2", "experiment": EXPERIMENT, "status": "pass",
                     "code_index_sha256": index_sha, "protocol_sha256": PROTOCOL_SHA, "train_manifest_sha256": TRAIN_SHA,
                     "reference": reference, "geometry": geometry, "seeds": seeds, "workers": WORKERS,
                     "elapsed_seconds": time.perf_counter() - started, "completed_utc": now(), "cuda_initialized": False})
    print(f"{out} SHA-256 {file_sha(out)}", flush=True)
