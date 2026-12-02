"""Five-generator T/N mixture runner: stage public train-mix inputs or run a released series."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from contract import ARMS, HERE, KEYS, RUNS, SEEDS, STAGED, STEPS, frozen, load_lease, load_release, require, series_id
from checkpoint import committed_records, now
from train import finished, require_windows, train_one
from train_inputs import make_plan, pair_samples, stage_train, training_rows

from state import json_bytes, write_json


def paired_summary(left, right):
    counts = Counter()
    pair_hashes = {arm: hashlib.sha256() for arm in ARMS}
    contract_hash = hashlib.sha256()
    for t_step, n_step in zip(left, right, strict=True):
        require(t_step["step"] == n_step["step"] and t_step["lr"] == n_step["lr"], "T/N update grids differ")
        tk, nk = (step["processor"]["keys"] for step in (t_step, n_step))
        require(tk.keys() == nk.keys() == KEYS and all(tk[key] == nk[key] for key in KEYS - {"pixel_values"})
                and all(tk["pixel_values"][field] == nk["pixel_values"][field] for field in ("dtype", "shape")),
                "T/N processor contract outside the image pixels differs")
        for t, n in zip(t_step["samples"], n_step["samples"], strict=True):
            cell, common = pair_samples(t, n)
            counts[cell] += 1
            contract_hash.update(json_bytes(common))
            for arm, sample in zip(ARMS, (t, n), strict=True):
                pair_hashes[arm].update(bytes.fromhex(sample["pixel_sha256"]))
    return {"cells": dict(sorted(counts.items())), "slots": sum(counts.values()),
            "shared_samples_sha256": contract_hash.hexdigest(),
            "ordered_pixels_sha256": {k: v.hexdigest() for k, v in pair_hashes.items()}}


def series(args):
    require_windows()
    release = load_release(args.release, args.release_sha256, args.series)
    load_lease(args.lease, args.lease_sha256, args.series, args.release_sha256)
    directory = HERE / "runs" / args.series
    require(directory.resolve().is_relative_to(HERE), "Series output escaped the candidate directory")
    directory.mkdir(parents=True, exist_ok=args.resume)
    final_receipt = directory / "series-receipt.json"
    require(not final_receipt.exists(), f"Series already complete: {final_receipt}")
    launch = uuid4().hex
    common = [str(sys.executable), "-B", str(HERE / "run.py"), "train", "--series", args.series,
              "--model", str(args.model.resolve()), "--release", str(args.release.resolve()),
              "--release-sha256", args.release_sha256, "--lease", str(args.lease.resolve()),
              "--lease-sha256", args.lease_sha256]
    commands = []
    for seed, arm in RUNS:
        out = directory / str(seed) / arm
        command = [*common, "--seed", str(seed), "--arm", arm]
        if args.resume and (out / "train-receipt.json").exists():
            finished(out, args.release_sha256, seed, arm)
            continue
        if args.resume and (out / "run.json").exists():
            command.append("--resume")
        commands.append(command)
    write_json(directory / f"launch-{launch}.json", {"utc": now(), "argv": commands, "lease_sha256": args.lease_sha256})
    with (directory / f"launch-{launch}.log").open("xb") as log:
        for command in commands:
            print(f"Starting {command[command.index('--seed') + 1]} {command[command.index('--arm') + 1]}", flush=True)
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)

    rows = training_rows(STAGED)
    summaries = {}
    for seed in SEEDS:
        order, _, spec = make_plan(rows, seed)
        records, refs, initial, runtimes = {}, {}, [], []
        for arm in ARMS:
            out = directory / str(seed) / arm
            receipt, ref = finished(out, args.release_sha256, seed, arm)
            require(receipt["run"]["schedule"] == spec, f"Training receipt schedule differs: {seed}/{arm}")
            records[arm] = committed_records(out, receipt["logs"], order, STEPS)
            refs[arm] = ref
            initial.append(receipt["initial"])
            runtimes.append(receipt["run"]["runtime"])
        require(initial[0] == initial[1] and all(rt == release["expected_runtime"] for rt in runtimes),
                "T/N initialization or admitted runtime differs")
        summary = paired_summary(*(records[arm] for arm in ARMS))
        require(summary["slots"] == 10000 and summary["cells"] == spec["counts"], "Paired view summary differs from schedule")
        summaries[str(seed)] = {**summary, "initial": initial[0], "schedule": spec, "receipts": refs}
    write_json(final_receipt, {"status": "complete", "series": args.series, "release_sha256": args.release_sha256,
                               "code_index_sha256": release["code_index_sha256"], "seeds": summaries, "completed_utc": now()})
    print(final_receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage = commands.add_parser("stage-train", help="stage the 10,000-image training split from results/manifests/t2_train_mix.jsonl.gz and --data-root")
    stage.add_argument("--data-root", type=Path, default=None, help="Root directory containing reconstructed 448x448 images (default: ./data)")
    stage.add_argument("--out", type=Path, default=None, help="Output directory for staged train-input")
    stage.add_argument("--archive", type=Path, default=None, help="Optional legacy train-data.tar archive")
    stage.add_argument("--verify-manifest-only", action="store_true", help="Verify code-index, public t2_train_mix manifest, and all 3 seed schedules without image files")
    preflight = commands.add_parser("preflight-cpu", help="check R1 and all training slots without CUDA")
    preflight.add_argument("--code-index-sha256", required=True, type=frozen.digest_arg)
    short = commands.add_parser("short-train-admission", help="run a separately authorized four-batch recovery trial")
    short.add_argument("--authorization", required=True, type=Path)
    short.add_argument("--authorization-sha256", required=True, type=frozen.digest_arg)
    for name in ("series", "train"):
        command = commands.add_parser(name)
        command.add_argument("--series", required=True, type=series_id)
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--release", required=True, type=Path)
        command.add_argument("--release-sha256", required=True, type=frozen.digest_arg)
        command.add_argument("--lease", required=True, type=Path)
        command.add_argument("--lease-sha256", required=True, type=frozen.digest_arg)
        command.add_argument("--resume", action="store_true")
        if name == "train":
            command.add_argument("--seed", required=True, choices=SEEDS, type=int)
            command.add_argument("--arm", required=True, choices=ARMS)
    args = parser.parse_args()
    if args.command == "stage-train":
        result = stage_train(data_root=args.data_root, archive=args.archive, out_dir=args.out,
                             verify_manifest_only=args.verify_manifest_only)
        print(json.dumps(result, indent=2) if isinstance(result, dict) else result)
    elif args.command == "preflight-cpu":
        from preflight import cpu_preflight

        require_windows()
        cpu_preflight(args.code_index_sha256)
    elif args.command == "short-train-admission":
        from short_train import short_train

        require_windows()
        short_train(args.authorization, args.authorization_sha256)
    elif args.command == "series":
        series(args)
    else:
        train_one(args)


if __name__ == "__main__":
    main()
