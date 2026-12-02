"""Check exact arm-specific replays against the original source batches."""

import csv
import json
from pathlib import Path
import sys


def read(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def check(stage):
    root = Path("results")
    original = root / stage
    observed = root / f"{stage}-replay"
    receipt = json.loads((observed / "receipt.json").read_text(encoding="utf8"))
    matched = {}
    for arm, entry in receipt["outputs"].items():
        name = Path(entry["path"]).name
        rows = read(original / name)
        replay = read(observed / name)
        if receipt["batch_size"] == 1:
            expected = rows[:2]
        else:
            batch = receipt["batch_size"]
            expected = rows[:batch] + rows[(len(rows) - 1) // batch * batch:]
        if expected != replay:
            raise ValueError(f"Exact replay mismatch for {stage} / {arm}")
        matched[arm] = len(replay)
    with (root / f"{stage}-replay-check.json").open("x", encoding="utf8") as file:
        json.dump({"status": "pass", "rows": matched}, file, indent=2)


if __name__ == "__main__":
    check(sys.argv[1])
