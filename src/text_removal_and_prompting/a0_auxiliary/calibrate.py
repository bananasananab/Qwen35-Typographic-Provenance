"""Choose and record each auxiliary threshold from its frozen clean validation rows."""

import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def select_threshold(labels, scores):
    real, generated = labels.count(0), labels.count(1)
    if not real or not generated or real + generated != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("Calibration requires finite scores and both binary classes")
    ordered = sorted(zip(scores, labels))
    candidates = [(-math.inf, real, 0)]
    fp, fn = real, 0
    for index, (score, label) in enumerate(ordered):
        fp -= label == 0
        fn += label == 1
        if index + 1 == len(ordered):
            threshold = math.inf
        elif ordered[index + 1][0] != score:
            threshold = score / 2 + ordered[index + 1][0] / 2
        else:
            continue
        candidates.append((threshold, fp, fn))
    legacy = min(candidates, key=lambda x: ((x[1] / real + x[2] / generated) / 2, abs(x[0]), x[0]))
    exact = min(candidates, key=lambda x: (x[1] * generated + x[2] * real, abs(x[0]), x[0]))
    return real, generated, legacy, exact


def build(root, stage):
    names, count = {"p": (("a0", "a0-p"), 400), "e": (("a0-e", "a0-e0"), 1000)}[stage]
    entries = {}
    for name in names:
        path = root / f"{stage}-val" / f"{name}.csv"
        with path.open(encoding="utf8", newline="") as file:
            rows = list(csv.DictReader(file))
        if (len(rows) != count or len({row["image_id"] for row in rows}) != count
                or any((row["split"], row["view"], row["status"]) != ("val", "clean", "ok") for row in rows)):
            raise ValueError(f"Incomplete clean validation for {name}")
        real, generated, legacy, exact = select_threshold([int(row["label"]) for row in rows],
                                                          [float(row["score"]) for row in rows])
        tau, fp, fn = legacy
        exact_tau, exact_fp, exact_fn = exact
        entries[name] = {"threshold": tau if math.isfinite(tau) else str(tau),
                         "exact_threshold": exact_tau if math.isfinite(exact_tau) else str(exact_tau),
                         "n": count, "real": real, "generated": generated, "fp": fp, "fn": fn,
                         "exact_fp": exact_fp, "exact_fn": exact_fn, "val_ber": (fp / real + fn / generated) / 2,
                         "scores_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    with (root / f"{stage}-thresholds.json").open("x", encoding="utf8") as file:
        json.dump({"direct_historical_threshold": -1.4375, "arm_thresholds": entries}, file, indent=2, allow_nan=False)


if __name__ == "__main__":
    build(Path("results"), sys.argv[1])
