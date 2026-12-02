"""Lock six thresholds from the one clean, balanced calibration release."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import math
import json

from images import CAL_COUNTS, load_manifest
from state import read_json, sha256, verify_artifact, write_json


SEEDS = (20261111, 20261112, 20261113)
ARMS = ("C", "mix")
MODELS = {f"{seed}/{arm}" for seed in SEEDS for arm in ARMS}
RULE = "score > threshold; adjacent distinct midpoints and signed infinities; minimize (FP+FN, abs(threshold), threshold)"


def select_threshold(labels, scores):
    values = sorted(set(scores))
    candidates = [-math.inf, *(a / 2 + b / 2 for a, b in zip(values, values[1:])), math.inf]
    labels_and_scores = list(zip(labels, scores, strict=True))
    return min(candidates, key=lambda t: (sum((s > t) != label for label, s in labels_and_scores), abs(t), t))


def lock_calibration(args):
    rows = load_manifest(args.dataset.resolve(), "calibration", args.manifest_sha256)
    if args.out.exists():
        raise FileExistsError(args.out)
    models = {}
    environment = None
    pixels = None
    for key in sorted(MODELS):
        seed, arm = key.split("/")
        directory = args.scores_root / key / "calibration-clean"
        receipt_path = directory / "score-receipt.json"
        receipt = read_json(receipt_path)
        run = receipt["run"]
        expected = {"command": "score", "split": "calibration", "view": "clean", "arm": arm, "seed": int(seed),
                    "freeze_sha256": args.freeze_sha256, "manifest_sha256": args.manifest_sha256, "batch_size": 16}
        if (receipt["status"] != "complete" or receipt["rows"] != len(rows)
                or any(run[field] != value for field, value in expected.items())):
            raise ValueError(f"Invalid calibration scoring receipt: {receipt_path}")
        runtime = run["runtime"]
        if environment is None:
            environment = runtime
        if runtime != environment:
            raise ValueError("Calibration scoring runtimes differ")
        predictions_path = verify_artifact(directory, receipt["scores"])
        with predictions_path.open(encoding="utf-8") as stream:
            predictions = [json.loads(line) for line in stream]
        visual_inputs = [row["pixel_sha256"] for row in predictions]
        pixel_digest = hashlib.sha256(b"".join(bytes.fromhex(value) for value in visual_inputs)).hexdigest()
        if receipt["ordered_pixels_sha256"] != pixel_digest:
            raise ValueError(f"Calibration input digest differs: {predictions_path}")
        if pixels is None:
            pixels = visual_inputs
        if visual_inputs != pixels:
            raise ValueError("Calibration inputs differ across weights")
        scores = []
        for index, (data, prediction) in enumerate(zip(rows, predictions, strict=True)):
            score = prediction["logit_b"] - prediction["logit_a"]
            context = {**{field: data[field] for field in ("id", "source_group_id", "label", "generator", "sha256")},
                       "arm": arm, "seed": int(seed), "split": "calibration", "view": "clean",
                       "batch_index": index // 16, "batch_position": index % 16, "batch_size": 16}
            if any(prediction[field] != value for field, value in context.items()) or not math.isfinite(score) or score != prediction["score"]:
                raise ValueError(f"Invalid calibration score row {index}: {predictions_path}")
            scores.append(score)
        threshold = select_threshold([row["label"] for row in rows], scores)
        models[key] = {"threshold": threshold if math.isfinite(threshold) else ("+inf" if threshold > 0 else "-inf"),
                       "weights_sha256": run["weights_sha256"], "training_receipt_sha256": run.get("training_receipt_sha256"),
                       "score_receipt_sha256": sha256(receipt_path), "scores_sha256": receipt["scores"]["sha256"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"schema": 1, "status": "locked", "created_utc": datetime.now(timezone.utc).isoformat(),
                          "rule": RULE, "freeze_sha256": args.freeze_sha256,
                          "manifest_sha256": args.manifest_sha256, "rows_per_model": sum(CAL_COUNTS.values()),
                          "runtime": environment, "models": models})


def load_lock(args):
    if sha256(args.calibration_lock) != args.calibration_lock_sha256:
        raise ValueError("Calibration lock SHA-256 differs")
    lock = read_json(args.calibration_lock)
    if (lock["status"] != "locked" or lock["schema"] != 1 or lock["rule"] != RULE
            or lock["freeze_sha256"] != args.freeze_sha256 or lock["rows_per_model"] != 800
            or lock["models"].keys() != MODELS):
        raise ValueError("Expected a six-weight calibration lock for the current freeze")
    for entry in lock["models"].values():
        threshold = entry["threshold"]
        if not (threshold in ("-inf", "+inf") or type(threshold) in (int, float) and math.isfinite(threshold)):
            raise ValueError("Calibration lock contains an invalid threshold")
    return lock
