"""Audit matched Qwen3.5-2B execution evidence and compute frozen paired metrics."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SEEDS = (20261111, 20261112, 20261113)
ARMS = ("C", "mix")
KEYS = tuple(f"{seed}/{arm}" for seed in SEEDS for arm in ARMS)
TRAIN_STEPS = 1250
FRESH_SHA = "3099ad9afc5b05d636f624a8fc72f9599eff2592b0ecf547b8ce17cd68ab8742"
ORDER_DIGESTS = (
    "601b4f84899363c7d01f9132be0e561321e23fb0035cfee7c56b51a18c1daf60",
    "c439c1d455bf13f199b22da4f4c4578fd15cc02467de95f4896eff9b4cafbf1a",
    "255f01ed469cb0dac28ae195ca691b10aa9a164d4f4ca5dbebdfa2ebb22a810a",
)
RULE = "score > threshold; adjacent distinct midpoints and signed infinities; minimize (FP+FN, abs(threshold), threshold)"
FIELDS = ("id", "source_group_id", "label", "generator", "sha256", "source", "source_bucket", "historical_scene")
LAYERS = (("test/VQDM", 0), ("test/wukong", 0), ("test/VQDM", 1), ("test/wukong", 1))
GENERATORS = ("real", "flux", "sd3.5")
PROCESSED = {"down": 128, "resize": "bicubic", "jpeg_quality": 75, "subsampling": 2,
             "progressive": False, "optimize": False, "up": 448}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verified_artifact(directory, ref):
    require(Path(ref["file"]).name == ref["file"], f"Unexpected artifact path in {directory}")
    path = directory / ref["file"]
    require(sha(path) == ref["sha256"], f"Artifact SHA-256 mismatch: {path}")
    return path


def bound_file(deployment, freeze, name):
    path = deployment / name
    require(sha(path) == freeze["deployed_sha256"][name], f"Frozen file SHA-256 mismatch: {path}")
    return path


def manifest(data, release, partition, split):
    filename = split + ".jsonl"
    ref = release[partition]["manifests"][filename]
    path = data / filename
    require(sha(path) == ref["sha256"], f"Source manifest SHA-256 mismatch: {path}")
    original = rows(path)
    deployed = (json.dumps({**row, "image_path": f"images/{row['id']}.png"}, ensure_ascii=False,
                           separators=(",", ":")) + "\n" for row in original)
    deployed_sha = hashlib.sha256("".join(deployed).encode("utf-8")).hexdigest()
    require(deployed_sha == ref["release_sha256"] and len(original) == ref["rows"], f"Deployed manifest differs: {path}")
    return original, deployed_sha


def check_runtime(runtime, freeze, model_digest):
    locked_code = {name.removeprefix("package/"): digest for name, digest in freeze["deployed_sha256"].items()
                   if name.startswith("package/") and name.endswith(".py")}
    require(runtime["code_sha256"] == locked_code and runtime["model_sha256"] == model_digest,
            "Evidence code or original model differs from freeze")
    require({"python", "numpy", "Pillow", "torch", "torchvision", "transformers", "jpeg", "libjpeg_turbo"}
            <= runtime["versions"].keys(), "Runtime versions are incomplete")
    require({"name", "bytes", "cuda", "capability"} <= runtime["device"].keys(), "GPU metadata is incomplete")
    require({"matmul_allow_tf32", "cudnn_allow_tf32", "cudnn_benchmark", "deterministic_algorithms",
             "flash_sdp_enabled", "mem_efficient_sdp_enabled", "math_sdp_enabled"} <= runtime["torch_settings"].keys(),
            "Runtime Torch settings are incomplete")


def tensor_signature(saved):
    modules, state = saved["modules"], saved["state"]
    require(isinstance(modules, list) and modules and len(set(modules)) == len(modules), "Missing or duplicate LoRA targets")
    require(state.keys() == {f"{module}.{part}" for module in modules for part in ("a", "b")}, "Unexpected LoRA keys")
    signature = {}
    for module in modules:
        a, b = state[f"{module}.a"], state[f"{module}.b"]
        require(module.startswith("model.language_model.layers.") and a.dtype == b.dtype == torch.float32
                and a.ndim == b.ndim == 2 and a.shape[0] == b.shape[1] == 16
                and torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),
                f"Invalid FP32 rank-16 LoRA tensors for {module}")
        signature[f"{module}.a"] = list(a.shape)
        signature[f"{module}.b"] = list(b.shape)
    return {"modules": modules, "tensor_shapes": signature, "dtype": "float32"}


def audit_legacy(freeze, project, root):
    result, signature = {}, None
    records = {info["seed"]: info for info in freeze["legacy_control"]["reused_weight_receipts"]}
    require(records.keys() == set(SEEDS), "Freeze must bind all three C adapters")
    for seed, ref in records.items():
        path = root / "legacy" / f"c-{seed}.pt"
        if not path.is_file():
            path = project / ref["path"]
        require(path.stat().st_size == ref["bytes"] and sha(path) == ref["sha256"], f"Historical C adapter differs: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require((saved["arm"], saved["seed"], saved["steps"]) == ("C", seed, TRAIN_STEPS), f"Wrong C adapter metadata: {path}")
        current = tensor_signature(saved)
        if signature is None:
            signature = current
        require(signature == current, f"LoRA signature differs on historical C seed {seed}")
        result[f"{seed}/C"] = {"weights_sha256": ref["sha256"], "training_receipt_sha256": None}
    return result, signature


def row_error(row, expected, binding, index, count, cutoff=None):
    expected_batch = min(16, count - index // 16 * 16)
    require(all(row.get(key) == expected.get(key) for key in FIELDS)
            and all(row[key] == value for key, value in binding.items())
            and (row["batch_index"], row["batch_position"], row["batch_size"]) == (index // 16, index % 16, expected_batch)
            and re.fullmatch(r"[0-9a-f]{64}", row["pixel_sha256"]),
            f"Row identity, metadata or batch mismatch: {binding}, row {index}")
    margin = row["logit_b"] - row["logit_a"]
    require(math.isfinite(margin) and row["score"] == margin, f"Invalid A/B readout: {binding}, row {index}")
    if cutoff is not None:
        decision = int(margin > cutoff)
        require(row["prediction"] == decision, f"Decision differs from locked threshold: {binding}, row {index}")
        return decision != expected["label"]
    return margin


def audit_training(root, train, train_sha, freeze, freeze_sha, model_digest, signature):
    require(len(train) == 10000 and len({r["id"] for r in train}) == 10000, "Expected 10,000 unique training IDs")
    require([r["position"] for r in train] == list(range(10000)), "Mix training positions differ from manifest order")
    require(Counter((r["label"], r["generator"]) for r in train) == {
        (0, "real"): 5000, **{(1, g): 1000 for g in ("stable_diffusion_v_1_4", "ADM", "BigGAN", "glide", "Midjourney")}},
        "Training quotas differ")
    probe = sorted([i for i, r in enumerate(train) if r["label"] == 0][:8]
                   + [i for i, r in enumerate(train) if r["label"] == 1][:8])
    all_runs = {}
    for seed, historical_order in zip(SEEDS, ORDER_DIGESTS, strict=True):
        folder = root / "runs" / str(seed) / "mix" / "train"
        receipt_path = folder / "train-receipt.json"
        receipt = read(receipt_path)
        run = receipt["run"]
        expected = {"schema": 1, "command": "train", "arm": "mix", "seed": seed, "split": "train-mix", "view": "clean",
                    "batch_size": 8, "steps": TRAIN_STEPS, "target_step": TRAIN_STEPS,
                    "manifest_sha256": train_sha, "freeze_sha256": freeze_sha}
        require(receipt["status"] == "complete" and receipt["step"] == TRAIN_STEPS
                and all(run[key] == value for key, value in expected.items()) and read(folder / "run.json") == run,
                f"Invalid completed training receipt: {receipt_path}")
        check_runtime(run["runtime"], freeze, model_digest)
        require(run["workers"] > 0 and receipt["peak_cuda_reserved"] >= receipt["peak_training_cuda_reserved"] > 0
                and math.isfinite(receipt["seconds"]) and receipt["seconds"] > 0
                and re.fullmatch(r"[0-9a-f]{64}", receipt["initial_adapter_sha256"]), f"Invalid training metadata for {seed}")

        next_step = 1
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        actual_order = []
        for log in receipt["logs"]:
            require(Path(log["file"]).name == log["file"] and log["start_step"] == next_step,
                    f"Invalid or discontinuous training log reference for {seed}, step {next_step}")
            with (folder / log["file"]).open("rb") as stream:
                raw = stream.read(log["bytes"])
            require(len(raw) == log["bytes"] and hashlib.sha256(raw).hexdigest() == log["sha256"],
                    f"Committed training log prefix mismatch: {log['file']}")
            last_time = -math.inf
            for line in raw.splitlines():
                event = json.loads(line)
                step = next_step - 1
                slots = order[8 * step:8 * (step + 1)]
                lr = 1e-4 * ((step + 1) / 38 if step < 38 else (1 + math.cos(math.pi * (step - 38) / 1212)) / 2)
                # Linux and Windows libm can round cos at different last bits.
                lr_matches = math.isclose(event["lr"], lr, rel_tol=0., abs_tol=math.ulp(1.) * 1e-4)
                require(event["step"] == next_step <= TRAIN_STEPS and event["positions"] == slots
                        and event["ids"] == [train[i]["id"] for i in slots] and lr_matches
                        and all(math.isfinite(event[key]) for key in ("loss", "grad_norm", "seconds"))
                        and event["grad_norm"] > 0 and event["loss"] >= 0 and event["seconds"] >= max(0, last_time),
                        f"Training log step, batch, learning rate or loss differs for {seed} at step {next_step}")
                actual_order.extend(event["positions"])
                next_step += 1
                last_time = event["seconds"]
            require(log["end_step"] == next_step - 1, f"Incorrect training log segment end for {seed}")
        order_sha = hashlib.sha256("".join(f"{i}\n" for i in actual_order).encode("ascii")).hexdigest()
        require(next_step == TRAIN_STEPS + 1 and order_sha == historical_order == receipt["order_sha256"],
                f"Training schedule differs from original C for {seed}")

        path = verified_artifact(folder, receipt["weights"])
        require(path.name == "weights.pt", f"Unexpected formal mix weight file: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(saved["run"] == run and saved["step"] == TRAIN_STEPS and tensor_signature(saved) == signature,
                f"Unexpected final mix weight metadata, modules or tensors: {path}")
        trace = verified_artifact(folder, receipt["train_probe"])
        probe_rows = rows(trace)
        require(len(probe_rows) == receipt["train_probe"]["rows"] == 16, f"Invalid terminal probe length: {trace}")
        for index, (source_index, scored) in enumerate(zip(probe, probe_rows, strict=True)):
            row_error(scored, train[source_index], {"arm": "mix", "seed": seed, "split": "train-probe", "view": "clean"}, index, 16)
        started, ended = (datetime.fromisoformat(receipt[key]) for key in ("started_utc", "ended_utc"))
        require(ended >= started, f"Training receipt times are inconsistent for {seed}")
        all_runs[f"{seed}/mix"] = {"weights_sha256": receipt["weights"]["sha256"],
                                  "training_receipt_sha256": sha(receipt_path), "order_sha256": order_sha,
                                  "updates": TRAIN_STEPS, "image_presentations": len(actual_order),
                                  "initial_adapter_sha256": receipt["initial_adapter_sha256"], "runtime": run["runtime"],
                                  "probe_sha256": receipt["train_probe"]["sha256"], "last_loss": event["loss"],
                                  **{key: receipt[key] for key in ("started_utc", "ended_utc", "seconds",
                                                                  "peak_training_cuda_reserved", "peak_cuda_reserved")}}
    require(len({entry["initial_adapter_sha256"] for entry in all_runs.values()}) == len(SEEDS),
            "Different mix seeds produced the same initial adapter fingerprint")
    first_runtime = all_runs[f"{SEEDS[0]}/mix"]["runtime"]
    require(all(item["runtime"] == first_runtime for item in all_runs.values()), "Mix training runtimes differ by seed")
    return all_runs


def read_scores(root, key, split, view, expected, manifest_sha, freeze_sha, runtime, weights, pixels,
                cutoff=None, lock_sha=None):
    seed, arm = key.split("/")
    folder = root / "scores" / key / f"{split}-{view}"
    receipt_path = folder / "score-receipt.json"
    receipt = read(receipt_path)
    run = receipt["run"]
    binding = {"seed": int(seed), "arm": arm, "split": split, "view": view}
    require(receipt["status"] == "complete" and receipt["rows"] == len(expected)
            and all(run[name] == value for name, value in binding.items())
            and run["schema"] == 1 and run["command"] == "score" and run["batch_size"] == 16
            and run["manifest_sha256"] == manifest_sha and run["freeze_sha256"] == freeze_sha
            and run["weights_sha256"] == weights["weights_sha256"]
            and run.get("training_receipt_sha256") == weights["training_receipt_sha256"]
            and run["runtime"] == runtime and read(folder / "run.json") == run,
            f"Score receipt does not match frozen score identity: {receipt_path}")
    if cutoff is not None:
        require(run["calibration_lock_sha256"] == lock_sha and run["threshold"] == encode_cutoff(cutoff),
                f"Score receipt threshold binding differs: {receipt_path}")
    if view == "matched":
        require(run["matched"] == PROCESSED, f"Matched input transform differs: {receipt_path}")
    path = verified_artifact(folder, receipt["scores"])
    scored = rows(path)
    values = np.array([row_error(row, original, binding, index, len(expected), cutoff)
                       for index, (row, original) in enumerate(zip(scored, expected, strict=True))])
    pixel_bytes = b"".join(bytes.fromhex(row["pixel_sha256"]) for row in scored)
    pixel_sha = hashlib.sha256(pixel_bytes).hexdigest()
    require(pixel_sha == receipt["ordered_pixels_sha256"], f"Ordered RGB hash differs: {receipt_path}")
    require(pixels.setdefault((split, view), pixel_sha) == pixel_sha, f"Model input pixels differ: {receipt_path}")
    start, end = (datetime.fromisoformat(receipt[name]) for name in ("started_utc", "ended_utc"))
    require(end >= start, f"Invalid scoring times: {receipt_path}")
    return values, {"score_receipt_sha256": sha(receipt_path), "scores_sha256": receipt["scores"]["sha256"]}, start, end


def encode_cutoff(cutoff):
    if math.isinf(cutoff):
        return "+inf" if cutoff > 0 else "-inf"
    return cutoff


def refit(labels, values):
    require(len(labels) == len(values) == 800 and int(labels.sum()) == 400, "Expected 400 calibration rows per label")
    grouped = defaultdict(lambda: [0, 0])
    for label, value in zip(labels, values, strict=True):
        grouped[float(value)][int(label)] += 1
    points = sorted(grouped)
    wrong = int((labels == 0).sum())
    candidates = [(wrong, math.inf, -math.inf)]
    for index, point in enumerate(points):
        fp_removed, fn_added = grouped[point]
        wrong += fn_added - fp_removed
        cutoff = point / 2 + points[index + 1] / 2 if index + 1 < len(points) else math.inf
        candidates.append((wrong, abs(cutoff), cutoff))
    return min(candidates)[2]


def main_rates(layer):
    real, fake = (layer[0] + layer[1]) / 2, (layer[2] + layer[3]) / 2
    return {"ber": (real + fake) / 2, "fpr": real, "fnr": fake,
            "fpr_vqdm": layer[0], "fpr_wukong": layer[1], "fnr_vqdm": layer[2], "fnr_wukong": layer[3],
            "ber_vqdm": (layer[0] + layer[2]) / 2, "ber_wukong": (layer[1] + layer[3]) / 2}


def external_rates(layer):
    real, flux, sd35 = layer
    fake = (flux + sd35) / 2
    return {"ber": (real + fake) / 2, "fpr": real, "fnr": fake,
            "fnr_flux": flux, "fnr_sd3.5": sd35, "ber_flux": (real + flux) / 2, "ber_sd3.5": (real + sd35) / 2}


def counts(matrix, names):
    return {name: {"errors": int(count), "n": matrix.shape[1]}
            for name, count in zip(names, matrix.sum(axis=1), strict=True)}


def main_indexes(main):
    require(len(main) == len({row["source_group_id"] for row in main}) == 2000, "Main identities are not unique")
    indexes = np.array([sorted([i for i, row in enumerate(main) if (row["source_bucket"], row["label"]) == layer],
                               key=lambda i: main[i]["source_group_id"]) for layer in LAYERS])
    require(indexes.shape == (4, 500)
            and all(main[i]["generator"] == (bucket[5:] if label else "real")
                    for (bucket, label), layer in zip(LAYERS, indexes, strict=True) for i in layer),
            "Main evaluation quotas or labels differ")
    return indexes


def external_indexes(external):
    grouped = defaultdict(dict)
    for index, row in enumerate(external):
        require(row["label"] == int(row["generator"] != "real") and type(row["historical_scene"]) is bool,
                f"Invalid external labels/flag: {row['id']}")
        group = grouped[(row["historical_scene"], row["source_group_id"])]
        require(row["generator"] not in group, f"Duplicate external generator within scene: {row['id']}")
        group[row["generator"]] = index
    require(len(external) == 1500 and len(grouped) == 500
            and len({group for _, group in grouped}) == 500
            and all(set(images) == set(GENERATORS) for images in grouped.values()), "Expected 500 B-Free triplets")
    ordered = sorted(grouped.items())
    fresh = sum(not historical for (historical, _), _ in ordered)
    require(fresh == 457, "External evaluation must contain 457 fresh and 43 historical scenes")
    return np.array([[images[gen] for gen in GENERATORS] for _, images in ordered]).T


def bootstrap_main(layers):
    rng = np.random.Generator(np.random.PCG64(20261122))
    draws = np.empty((3, 4, 10000), dtype=np.float64)
    for repeat in range(10000):
        for layer in range(4):
            indexes = rng.integers(0, 500, size=500, dtype=np.int64)
            draws[:, layer, repeat] = layers[:, layer, indexes].mean(axis=1)
    return [main_rates(draw) for draw in draws]


def bootstrap_external(layers):
    rng = np.random.Generator(np.random.PCG64(20261123))
    fresh = np.empty((3, 10000), dtype=np.float64)
    full = np.empty((3, 10000), dtype=np.float64)
    for repeat in range(10000):
        first = rng.integers(0, 457, size=457, dtype=np.int64)
        second = rng.integers(0, 43, size=43, dtype=np.int64) + 457
        fresh_totals = layers[:, first].sum(axis=1)
        fresh[:, repeat] = fresh_totals / 457
        full[:, repeat] = (fresh_totals + layers[:, second].sum(axis=1)) / 500
    return external_rates(fresh), external_rates(full)


def comparisons(main, external):
    # Arrays retain seed identity. Each bootstrap draw applies the same weights to all seed and arm outcomes.
    main_diff = np.stack([np.stack([main[f"{seed}/mix"][view].astype(float) - main[f"{seed}/C"][view]
                                    for seed in SEEDS]) for view in ("clean", "matched")])
    main_diff = np.concatenate((main_diff, (main_diff[1] - main_diff[0])[None]), axis=0)
    ext_diff = np.stack([external[f"{seed}/mix"].astype(float) - external[f"{seed}/C"] for seed in SEEDS])
    main_draws = bootstrap_main(main_diff.mean(axis=1))
    external_draws = bootstrap_external(ext_diff.mean(axis=0))
    main_scopes = ("main-clean", "main-matched", "main-matched-minus-clean")
    results = {}
    for scope, deltas, draws, rate in [
        *[(scope, values, samples, main_rates) for scope, values, samples in zip(main_scopes, main_diff, main_draws)],
        ("external-fresh", ext_diff[:, :, :457], external_draws[0], external_rates),
        ("external-full", ext_diff, external_draws[1], external_rates),
    ]:
        per_seed = rate(deltas.mean(axis=2).T * 100)
        results[scope] = {"per_seed_pp": {str(seed): {metric: float(values[i]) for metric, values in per_seed.items()}
                                          for i, seed in enumerate(SEEDS)},
                          "difference_pp": {metric: float(values.mean()) for metric, values in per_seed.items()},
                          "ci95_pp": {metric: np.percentile(values * 100, [2.5, 97.5], method="linear").tolist()
                                      for metric, values in draws.items()}}
    return results


def analyze(root, data, release, freeze_sha, training, weights):
    lock_path = root / "calibration-lock-v01.json"
    lock = read(lock_path)
    lock_sha = sha(lock_path)
    calibration, cal_sha = manifest(data, release, "calibration", "calibration")
    main, main_sha = manifest(data, release, "evaluation", "main-test")
    external, external_sha = manifest(data, release, "evaluation", "external-test")
    fresh_path = data / "external-test-fresh.jsonl"
    require(sha(fresh_path) == FRESH_SHA
            and [row for row in external if not row["historical_scene"]] == rows(fresh_path),
            "Fresh B-Free scene subset differs from protocol")
    require(Counter((row["label"], row["generator"]) for row in calibration) == {
        (0, "real"): 400, (1, "stable_diffusion_v_1_4"): 400}, "Calibration labels or generator quotas differ")
    require(lock["schema"] == 1 and lock["status"] == "locked" and lock["freeze_sha256"] == freeze_sha
            and lock["rule"] == RULE and lock["manifest_sha256"] == cal_sha and lock["rows_per_model"] == 800
            and lock["models"].keys() == set(KEYS), "Calibration lock differs from the frozen six-weight design")
    runtime = lock["runtime"]
    require(all(item["runtime"] == runtime for item in training.values()), "Mix training and calibration runtimes differ")
    latest_training = max(datetime.fromisoformat(item["ended_utc"]) for item in training.values())
    lock_time = datetime.fromisoformat(lock["created_utc"])
    y_cal = np.array([row["label"] for row in calibration], dtype=np.int64)
    main_order = main_indexes(main)
    external_order = external_indexes(external)
    pixels, by_model, cutoffs, main_errors, external_errors = {}, {}, {}, {}, {}
    for key in KEYS:
        margin, refs, start, end = read_scores(root, key, "calibration", "clean", calibration, cal_sha, freeze_sha,
                                                runtime, weights[key], pixels)
        require(latest_training <= start <= end <= lock_time, f"Calibration chronology differs for {key}")
        cutoff = refit(y_cal, margin)
        cutoffs[key] = encode_cutoff(cutoff)
        expected_lock_entry = {**weights[key], **refs, "threshold": cutoffs[key]}
        require(lock["models"][key] == expected_lock_entry, f"Calibration threshold or evidence binding differs for {key}")
        mistakes = (margin > cutoff) != y_cal
        fp, fn = int(mistakes[y_cal == 0].sum()), int(mistakes[y_cal == 1].sum())
        by_model[key] = {"calibration": {"counts": {"real": {"errors": fp, "n": 400},
                                                    "stable_diffusion_v_1_4": {"errors": fn, "n": 400}},
                                        "rates": {"ber": (fp + fn) / 800, "fpr": fp / 400, "fnr": fn / 400}}}
        main_errors[key] = {}
        for view in ("clean", "matched"):
            mistakes, _, start, _ = read_scores(root, key, "main-test", view, main, main_sha, freeze_sha, runtime,
                                                  weights[key], pixels, cutoff, lock_sha)
            require(start >= lock_time, f"Main test was scored before the calibration lock: {key}, {view}")
            errors = mistakes[main_order]
            main_errors[key][view] = errors
            by_model[key][f"main-{view}"] = {"counts": counts(errors, ("real_vqdm", "real_wukong", "vqdm", "wukong")),
                                             "rates": main_rates(errors.mean(axis=1))}
        mistakes, _, start, _ = read_scores(root, key, "external-test", "clean", external, external_sha, freeze_sha, runtime,
                                              weights[key], pixels, cutoff, lock_sha)
        require(start >= lock_time, f"External test was scored before the calibration lock: {key}")
        errors = mistakes[external_order]
        external_errors[key] = errors
        for scope, array in (("external-fresh", errors[:, :457]), ("external-full", errors)):
            by_model[key][scope] = {"counts": counts(array, GENERATORS), "rates": external_rates(array.mean(axis=1))}
    by_arm = {}
    for arm in ARMS:
        by_arm[arm] = {}
        for scope, record in by_model[f"{SEEDS[0]}/{arm}"].items():
            by_arm[arm][scope] = {key: float(np.mean([by_model[f"{seed}/{arm}"][scope]["rates"][key] for seed in SEEDS]))
                                  for key in record["rates"]}
    comparison = comparisons(main_errors, external_errors)
    lower, upper = comparison["main-clean"]["ci95_pp"]["ber"]
    sign = "improved" if upper < 0 else "worsened" if lower > 0 else "undetermined"
    return {"status": "complete", "freeze_sha256": freeze_sha, "calibration_lock_sha256": lock_sha,
            "formal_rows": len(KEYS) * (len(calibration) + 2 * len(main) + len(external)),
            "external_scenes": {"fresh": 457, "historical": 43, "full": 500},
            "manifest_sha256": {"calibration": cal_sha, "main-test": main_sha, "external-test": external_sha},
            "ordered_pixels_sha256": {f"{split}-{view}": digest for (split, view), digest in pixels.items()},
            "bootstrap": {"main_seed": 20261122, "external_seed": 20261123, "repeats": 10000,
                          "rng": "NumPy Generator(PCG64)", "interval": "linear percentiles 2.5 and 97.5"},
            "thresholds": cutoffs, "training": training, "by_model": by_model, "by_arm": by_arm,
            "comparison": comparison, "primary_direction": sign}


def execute(args):
    freeze_path = args.deployment / "freeze-v01.json"
    freeze = read(freeze_path)
    freeze_sha = sha(freeze_path)
    release = read(bound_file(args.deployment, freeze, "data-release-v01.json"))
    assets = read(bound_file(args.deployment, freeze, "package/model-hashes.json"))
    payload = json.dumps(assets, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
    model_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    bound_file(args.deployment, freeze, "protocol-draft-v01.md")
    train, train_sha = manifest(args.dataset, release, "train", "train-mix")
    legacy, signature = audit_legacy(freeze, args.project, args.root)
    training = audit_training(args.root, train, train_sha, freeze, freeze_sha, model_digest, signature)
    if args.stage == "audit-training":
        return {"status": "complete", "freeze_sha256": freeze_sha, "train_manifest_sha256": train_sha,
                "training": training, "historical_C": legacy, "adapter_signature": signature}
    training_refs = {key: {name: info[name] for name in ("weights_sha256", "training_receipt_sha256")}
                     for key, info in training.items()}
    result = analyze(args.root, args.dataset, release, freeze_sha, training, {**legacy, **training_refs})
    return {**result, "adapter_signature": signature}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit-training", "analyze"))
    parser.add_argument("--root", type=Path, required=True, help="Local root of the returned evidence tree")
    parser.add_argument("--deployment", type=Path, default=HERE.parent, help="Directory with the frozen deployment files")
    parser.add_argument("--dataset", type=Path, default=PROJECT / "data/multi-generator/matched-v02")
    parser.add_argument("--project", type=Path, default=PROJECT, help="Fallback project root for historical C weights")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = execute(args)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"status": result["status"], "out": str(args.out),
                      "formal_rows": result.get("formal_rows"), "primary_direction": result.get("primary_direction")}))
