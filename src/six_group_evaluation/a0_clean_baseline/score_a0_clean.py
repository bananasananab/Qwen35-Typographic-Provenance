"""Score only the original Qwen3.5-2B on the three clean splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
import multiprocessing
from pathlib import Path
from socket import gethostname
import sys
from time import perf_counter
from uuid import uuid4

REPO_ROOT = Path(__file__).resolve().parents[3]
ALIGNMENT = REPO_ROOT / "runs" / "ctn_alignment"
RUNNER = Path(__file__).resolve().parents[1] / "ctn_alignment"
OUTPUT = REPO_ROOT / "runs" / "a0_clean_baseline"
CALIBRATE, MAIN, EXTERNAL = "calibrate", "main-core", "external-core"
PHASES = {
    CALIBRATE: ("calibration", 800, "114a845de6db6ee828bc4cebbca4b303f051503b07537095c852dacdeb9fdb8e"),
    MAIN: ("main-test", 2000, "e534c3312b74f43940b94cbefdc3157512331e3a33b9d9cf4392cbf330a0fc6f"),
    EXTERNAL: ("external-test", 1500, "f5834c2fce174605beff331265a9b88145a5baf99459b036de673743c9891c4c"),
}
LOCK_SCHEMA = "a0-clean-baseline-calibration-lock-v1"
TEST_SCHEMA = "a0-clean-baseline-score-receipt-v1"
CHECK_SCHEMA = "a0-clean-baseline-calibration-check-v1"
TABLE = "tables/A0/clean"
SEED = 20261111

sys.path.insert(0, str(RUNNER))
from historical import BATCH, configure_worker, digest, eval_contract, file_sha, gpu_lock, journal, json_bytes, read_json, require, seed_all
if sys.path[0] != str(RUNNER):
    sys.path.insert(0, str(RUNNER))
from inputs import checked_path, dataset, source_hash_check
from score import emit, export_rows, forward, load_plan, reference, verified_runtime
from tables import read_prefix, score_table, table_receipt
from train_inputs import assert_prompt
import torch


def load_checked_threshold(check, runtime_sha, plan_ref, output_dir):
    lock_ref = reference(output_dir / CALIBRATE / "calibration-lock.json")
    lock = read_json(Path(lock_ref["path"]))
    require((lock["schema"], lock["status"], lock["phase"], lock["model"], lock["views"], lock["raw_rows"], lock["plan"],
             lock["runtime_sha256"], lock["rule"], lock["entrypoint"]) ==
            (LOCK_SCHEMA, "locked", CALIBRATE, "A0", ["clean"], PHASES[CALIBRATE][1], plan_ref,
             runtime_sha, journal.RULE, reference(Path(__file__).resolve())), "Invalid A0 calibration lock")
    require(checked_path(lock["raw"]) == output_dir / CALIBRATE / "raw-ab.jsonl.gz"
            and checked_path(lock["tables"][0]["table"]) == output_dir / CALIBRATE / TABLE / "table.json",
            "A0 calibration evidence is outside its stage")
    audit = read_json(checked_path(check))
    threshold = lock["threshold"]
    journal.decode_threshold(threshold)
    journal.decode_threshold(audit["threshold"])
    require((audit["schema"], audit["status"], audit["calibration_lock_sha256"], audit["threshold"]) ==
            (CHECK_SCHEMA, "pass", lock_ref["sha256"], threshold), "Independent A0 threshold check did not pass for this lock")
    return lock_ref, threshold


def historical_inputs(phase, data, rows, base, runtime_sha, alignment_root):
    split, count, expected_sha = PHASES[phase]
    directory = alignment_root / "runs/ctn-alignment-gpu-v01" / phase / "tables/20261111/C/clean"
    old_ref = {"path": str(directory / "table.json"), "sha256": expected_sha}
    old_table = read_json(checked_path(old_ref))
    context = journal.read_batch(directory / "batch-00000.json")["context"]
    require((context["model"], context["split"], context["view"], context["manifest_sha256"], context["runtime_sha256"]) ==
            ("20261111/C", split, "clean", data["manifest"]["sha256"], runtime_sha),
            "Historical inputs are from a different clean table")
    inputs = {}
    batches, expected_batches = read_prefix(directory, rows, context, base, inputs)
    require(len(batches) == expected_batches and old_table["rows"] == count and len(base) == count,
            "Incomplete coverage of the historical clean table or source images")
    require(old_table == table_receipt(context, batches, rows, directory / "replay.json", old_table["threshold"]),
            "Historical clean commitments differ from their pinned receipt")
    return inputs, old_ref, old_table["ordered_inputs_sha256"]


def score_phase(phase, plan, plan_ref, output_dir, alignment_root, deadline, runtime_sha, get_detector, audit_ref, lock_ref, threshold, resume):
    split, count, _ = PHASES[phase]
    calibrating = phase == CALIBRATE
    directory = output_dir / phase
    completed = directory / ("calibration-lock.json" if calibrating else "score-receipt.json")
    first = directory / "first-forward.json"
    runtime = plan["expected_runtime"]
    data = plan["datasets"][split]
    identity = {"phase": phase, "split": split, "model": "A0", "inference_seed": SEED,
                "views": ["clean"], "batch_size": BATCH, "workers": eval_contract.WORKERS,
                "plan": plan_ref, "entrypoint": reference(Path(__file__).resolve()), "data": data,
                "runtime": runtime, "runtime_sha256": runtime_sha,
                "scoring": {**eval_contract.SCORING, "view_order": ["clean"], "legacy_views": {"clean": "clean"}},
                "weights_sha256": runtime["model_sha256"], "calibration_lock": lock_ref,
                "calibration_check": audit_ref}
    release_sha = digest(json_bytes(identity))
    if (directory / "run.json").exists():
        require(resume and read_json(directory / "run.json") == identity,
                "The existing stage requires --resume and the same inputs, threshold check, and entrypoint")
    else:
        directory.mkdir(parents=True, exist_ok=True)
        journal.publish(directory / "run.json", identity)

    attempt = uuid4().hex
    counts = {"new_rows": 0, "replay_rows": 0}
    started = perf_counter()
    emit("phase-start", phase=phase, attempt=attempt, deadline_utc=deadline.isoformat())
    context = {"model": "A0", "seed": None, "arm": "A0", "stage": "calibrate" if calibrating else "score",
               "split": split, "branch": "aligned", "view": "clean", "legacy_view": "clean", "family": "",
               "threshold": threshold, "manifest_sha256": data["manifest"]["sha256"], "release_sha256": release_sha,
               "weights_sha256": runtime["model_sha256"], "runtime_sha256": runtime_sha,
               "calibration_lock_sha256": None if calibrating else lock_ref["sha256"]}

    def infer(images, check, *, index, replay):
        require(eval_contract.now() < deadline, "Run time window expired before detector load or batch")
        if not first.exists():
            require(index == 0 and not replay, "First-forward event must start at batch zero")
        event = {"model": "A0", "view": "clean", "phase": phase, "batch_index": index, "attempt": attempt,
                 "release_sha256": release_sha, "manifest_sha256": data["manifest"]["sha256"]}
        values, signature = forward(get_detector(), images, check, deadline, first, event)
        counts["replay_rows" if replay else "new_rows"] += len(images)
        return values, signature

    try:
        root, rows = dataset(data, split)
        require(len(rows) == count, f"Unexpected clean row count for {phase}")
        workers = eval_contract.WORKERS
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=configure_worker) as pool:
            base = source_hash_check(root, rows, pool, workers)
            inputs, old_table, old_input_sha = historical_inputs(phase, data, rows, base, runtime_sha, alignment_root)
            emit("inputs-verified", phase=phase, rows=len(rows), historical_ordered_inputs_sha256=old_input_sha)
            result = score_table(directory / TABLE, root, rows, context, infer, base, inputs,
                                 attempt=attempt, pool=pool, workers=workers)
        require(result["ordered_inputs_sha256"] == old_input_sha, f"Historical clean input SHA differs for {phase}")
        table = reference(directory / TABLE / "table.json")
        tables = [{"directory": str(directory), "relative": TABLE, "table": table, "table_sha256": table["sha256"],
                   "model": "A0", "view": "clean", "rows": result["rows"], "threshold": result["threshold"],
                   "origin": "a0-clean-baseline"}]
        raw = directory / "raw-ab.jsonl.gz"
        journal.write_jsonl_gz(raw, export_rows(tables))
        evidence = {**identity, "schema": LOCK_SCHEMA if calibrating else TEST_SCHEMA,
                    "status": "locked" if calibrating else "complete", "release_sha256": release_sha,
                    "threshold": result["threshold"], "tables": tables, "raw_rows": result["rows"], "raw": reference(raw),
                    "first_forward": reference(first), "historical_table": old_table, "ordered_inputs_sha256": old_input_sha}
        if calibrating:
            evidence["rule"] = journal.RULE
        if completed.exists():
            eval_contract.same_fields(read_json(completed), evidence, "completed A0 stage evidence")
        else:
            journal.publish(completed, {**evidence, "completed_utc": eval_contract.now().isoformat(),
                                        "deadline_utc": deadline.isoformat(),
                                        "metrics": {**counts, "seconds": perf_counter() - started,
                                                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}})
    except Exception as exc:
        journal.publish(directory / f"failure-{attempt}.json", {
            "utc": eval_contract.now().isoformat(), "exception": type(exc).__name__, "message": str(exc), **counts})
        raise
    emit("phase-complete", phase=phase, **reference(completed), raw_rows=evidence["raw_rows"])


def _add_common_args(subparser):
    subparser.add_argument("--plan", type=Path, default=ALIGNMENT / "plan.json", help="Path to alignment plan.json")
    subparser.add_argument("--plan-sha256", default=None, help="Optional expected SHA-256 of plan.json")
    subparser.add_argument("--output", type=Path, default=OUTPUT, help="Output directory for A0 clean receipts")
    subparser.add_argument("--deadline-hours", type=float, default=24.0, help="Run time window in hours from launch (must be > 0)")
    subparser.add_argument("--resume", action="store_true")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    calibrate = sub.add_parser("calibrate")
    _add_common_args(calibrate)
    test = sub.add_parser("test")
    _add_common_args(test)
    test.add_argument("--calibration-check", type=Path, required=True)
    test.add_argument("--calibration-check-sha256", required=True)
    args = parser.parse_args()

    require(args.deadline_hours > 0, "--deadline-hours must be positive")
    plan_path = args.plan.resolve()
    plan_sha = args.plan_sha256 or file_sha(plan_path)
    plan_ref = {"path": str(plan_path), "sha256": plan_sha}
    output_dir = args.output.resolve()
    alignment_root = plan_path.parent

    plan = load_plan({"plan": plan_ref, "series": "ctn-alignment-gpu-v01"})
    runtime = plan["expected_runtime"]
    runtime_sha = digest(json_bytes(runtime))
    started = eval_contract.now()
    deadline = started + timedelta(hours=args.deadline_hours)
    lease = {"host": runtime.get("host") or gethostname(), "gpu_uuid": runtime["device"]["uuid"],
             "valid_from_utc": started.isoformat(), "valid_until_utc": deadline.isoformat()}
    audit_ref, lock_ref, threshold = None, None, None
    if args.command == "test":
        audit_ref = {"path": str(args.calibration_check.resolve()), "sha256": args.calibration_check_sha256}
        lock_ref, threshold = load_checked_threshold(audit_ref, runtime_sha, plan_ref, output_dir)

    with gpu_lock():
        training = verified_runtime(lease, runtime)
        detector = None

        def get_detector():
            nonlocal detector
            if detector is None:
                seed_all(SEED)
                model, processor, prompt = training.load_detector(runtime["model_path"])
                assert_prompt(processor, prompt)
                require(model.dtype == torch.bfloat16 and model.config._attn_implementation == "sdpa",
                        "Detector dtype or attention differs")
                model.config.use_cache = False
                model.eval()
                detector = model, processor, prompt
            return detector

        for phase in (CALIBRATE,) if args.command == "calibrate" else (MAIN, EXTERNAL):
            score_phase(phase, plan, plan_ref, output_dir, alignment_root, deadline, runtime_sha,
                        get_detector, audit_ref, lock_ref, threshold, args.resume)


if __name__ == "__main__":
    main()
