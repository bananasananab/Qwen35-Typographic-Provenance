"""Run only a pinned calibration or score phase, with a renewable GPU lease."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gc
import importlib.util
import multiprocessing
import os
from pathlib import Path
import re
from socket import gethostname
import struct
import sys
from time import perf_counter
from uuid import uuid4

from historical import (BATCH, CONTROLS, CORE, FORMATS, HERE, MODELS, STEPS, VIEWS, adapter_digest, configure_worker,
                        digest, eval_contract, file_sha, frozen, gpu_lock, journal, json_bytes, load_adapter,
                        processor_batch, read_json, read_pinned, require, seed_all)
from inputs import checked_path, dataset, ordered_batches, source_hash_check
from tables import batch_rows, old_stage, reuse_table, score_table
import torch

PHASES = {
    "calibrate": ("calibration", ("clean",)),
    "main-core": ("main-test", tuple(CORE)),
    "main-controls": ("main-test", tuple(CONTROLS)),
    "external-core": ("external-test", tuple(CORE)),
    "external-controls": ("external-test", tuple(CONTROLS)),
}
CODE = {"score.py", "historical.py", "inputs.py", "tables.py", "readout_views.py"}
READOUT_SHA = "b052404b3cc2c5ae6d3f11fcaf8fbf9e6e24a84b138c93c405b77617a8af945c"


def emit(message, **fields):
    print(json_bytes({"event": message, "utc": datetime.now(timezone.utc).isoformat(), **fields}).decode().rstrip(), flush=True)


def verify_lease(lease, series, phase, release_sha):
    require(set(lease) == {"schema", "series", "phase", "release_sha256", "host", "gpu_uuid",
                           "valid_from_utc", "valid_until_utc"}
            and (lease["schema"], lease["series"], lease["phase"], lease["release_sha256"])
            == ("ctn-alignment-lease-v1", series, phase, release_sha)
            and lease["host"].casefold() == gethostname().casefold()
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", lease["gpu_uuid"]),
            "GPU lease is for a different release, phase, or host")
    return parse_window(lease)


def parse_window(lease):
    start, stop = (eval_contract.utc(lease[field]) for field in ("valid_from_utc", "valid_until_utc"))
    require(start <= datetime.now(timezone.utc) < stop, "GPU lease is outside its signed UTC window")
    return stop


def load_plan(release):
    plan_path = checked_path(release["plan"])
    plan = read_json(plan_path)
    require(plan["schema"] == "ctn-alignment-plan-v1" and plan["series"] == release["series"]
            and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", plan["series"]), "Invalid experiment series")
    require(set(plan["code"]) == CODE and all(file_sha(HERE / name) == wanted for name, wanted in plan["code"].items()),
            "Alignment code differs from the released build")
    require(plan["code"]["readout_views.py"] == READOUT_SHA, "Historical correct-assertion source differs")
    checked_path(plan["freeze"])
    eval_contract.candidate_index(plan["frozen_eval_index_sha256"])
    require(set(plan["models"]) == set(MODELS) and all(
        item["format"] == FORMATS[key.split("/")[1]] and re.fullmatch(r"[0-9a-f]{64}", item["adapter_tensor_sha256"])
        for key, item in plan["models"].items()), "Expected 18 identified model adapters")
    require(len({entry["weights"]["sha256"] for entry in plan["models"].values()}) == len(MODELS),
            "Repeated adapter file SHA-256")
    require(set(plan["datasets"]) == {split for split, _ in PHASES.values()}, "Expected the three released dataset roots")
    roots = [Path(item["root"]) for item in plan["datasets"].values()]
    output_root = Path(plan["output_root"])
    require(output_root.is_absolute() and len(set(roots)) == len(roots) and all(
        root.is_absolute() and not output_root.resolve().is_relative_to(root.resolve()) for root in roots),
        "Dataset roots must be distinct and separate from the output path")
    if "reuse" in plan:
        require(set(plan["reuse"]) == {"calibration_lock", "main_receipt"}, "Incomplete signed Linux GPU reuse bundle")
    return plan


def load_lock(release, plan):
    lock_ref = release["calibration_lock"]
    path = checked_path(lock_ref)
    require(path == Path(plan["output_root"]) / plan["series"] / "calibrate/calibration-lock.json",
            "Score release requires the canonical alignment calibration lock")
    lock = read_json(path)
    require(lock["schema"] == "ctn-alignment-calibration-lock-v1" and lock["status"] == "locked"
            and lock["split"] == "calibration" and lock["views"] == ["clean"] and lock["plan"] == release["plan"]
            and lock["rule"] == journal.RULE and lock["raw_rows"] == 800 * len(MODELS)
            and lock["runtime"] == plan["expected_runtime"] and set(lock["models"]) == set(MODELS),
            "Calibration lock differs from the score plan")
    checked_path(lock["raw"])
    for key, entry in plan["models"].items():
        require(all(lock["models"][key][field] == entry[field] for field in entry), f"Calibration adapter differs: {key}")
        journal.decode_threshold(lock["models"][key]["threshold"])
    check = read_json(checked_path(release["calibration_check"]))
    require(check["schema"] == "ctn-alignment-calibration-check-v1" and check["status"] == "pass"
            and check["calibration_lock_sha256"] == lock_ref["sha256"]
            and check["models"] == {key: entry["threshold"] for key, entry in lock["models"].items()},
            "Independent recomputation did not pass for this 18-model lock")
    return lock


def read_adapter(key, entry):
    path = checked_path(entry["weights"])
    saved = torch.load(path, map_location="cpu", weights_only=True)
    seed, arm = key.split("/")
    if entry["format"] == "legacy":
        actual = (saved["seed"], saved["arm"], saved["steps"])
    else:
        run = saved["run"]
        actual = (run["seed"], run["arm"], saved["step"])
    expected = (int(seed), "mix" if arm == "C-mix" else arm, STEPS)
    require(actual == expected and adapter_digest(saved["state"]) == entry["adapter_tensor_sha256"],
            f"Wrong terminal adapter or tensor SHA-256: {key}")
    return saved


def training_module():
    spec = importlib.util.spec_from_file_location("ctn_frozen_training", eval_contract.TRAIN / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verified_runtime(lease, runtime):
    parse_window(lease)
    training = training_module()
    training.require_linux()
    configure_worker()
    require(os.getenv("CUBLAS_WORKSPACE_CONFIG") == ":4096:8" and torch.are_deterministic_algorithms_enabled()
            and not torch.is_deterministic_algorithms_warn_only_enabled(), "Use the original deterministic Linux GPU environment")
    require(training.runtime(Path(runtime["model_path"]), lease) == runtime, "Observed Linux GPU runtime differs from release")
    return training


def open_detector(training, model_path, key, model_entry):
    saved = read_adapter(key, model_entry)
    seed_all(int(key.split("/")[0]))
    model, processor, prompt, modules, parameters = training.fresh_detector(Path(model_path))
    require(saved["modules"] == modules, f"LoRA module order differs: {key}")
    load_adapter(parameters, saved["state"])
    model.eval()
    return model, processor, prompt


def forward(detector, images, check, deadline, first, event):
    inputs, signature = processor_batch(detector[1], detector[2], images)
    check(signature)
    require(datetime.now(timezone.utc) < deadline, "GPU lease expired before A/B forward")
    if not first.exists():
        journal.publish(first, {**event, "utc": eval_contract.now().isoformat(), "batch_size": len(images)})
    with torch.inference_mode():
        values = frozen.forward(detector[0], inputs, "cuda")
    require(values.shape == (len(images), 2) and values.dtype == torch.float32, "Expected two FP32 A/B logits per image")
    return values.cpu().tolist(), signature


def reference(path):
    return {"path": str(path), "sha256": file_sha(path)}


def reuse_eligibility(release, plan, split, runtime_sha):
    if split not in ("calibration", "main-test") or "reuse_audit" not in release:
        return False
    path = checked_path(release["reuse_audit"])
    require(path == Path(plan["output_root"]) / plan["series"] / "audit-reuse/reuse-audit.json",
            "Reuse audit receipt is outside the canonical phase directory")
    audit = read_json(path)
    require(audit["schema"] == "ctn-alignment-reuse-audit-v1" and audit["status"] in ("pass", "recompute")
            and audit["plan"] == release["plan"] and audit["runtime_sha256"] == runtime_sha
            and audit["historical"] == plan["reuse"] and audit["replay_rows"] == 1536,
            "Incomplete or incompatible old-table reuse audit")
    return audit["eligible"][split]


def assert_existing_stage(directory, prior, resume):
    path = directory / "run.json"
    if resume:
        require(read_json(path) == prior, "Resume requires the same release, input order, models, runtime and views")
    else:
        directory.mkdir(parents=True)
        journal.publish(path, prior)


def export_rows(tables):
    for table in tables:
        yield from journal.raw_rows(Path(table["directory"]), [{"directory": table["relative"]}])


def compare_exact(original, replay, threshold):
    pairs = list(zip(original, replay, strict=True))
    ab_equal = all(struct.pack("<ff", *left) == struct.pack("<ff", *right) for left, right in pairs)
    decisions_equal = all((b - a > threshold) == (d - c > threshold) for (a, b), (c, d) in pairs)
    return {"bitwise_ab_equal": ab_equal, "decisions_equal": decisions_equal,
            "max_abs_ab": max(abs(x - y) for a, b in pairs for x, y in zip(a, b, strict=True))}


def audit_reuse(args, release, plan, lease, deadline):
    runtime = plan["expected_runtime"]
    runtime_sha = digest(json_bytes(runtime))
    output = Path(plan["output_root"]) / plan["series"] / "audit-reuse"
    completed = output / "reuse-audit.json"
    first = output / "first-forward.json"
    declarations = (("calibration", ("clean",), "calibration_lock"), ("main-test", tuple(CORE), "main_receipt"))
    history = plan["reuse"]
    identity = {"schema": "ctn-alignment-reuse-run-v1", "phase": release["phase"], "series": release["series"],
                "release_sha256": args.release_sha256, "plan": release["plan"], "historical": history,
                "runtime_sha256": runtime_sha}
    with gpu_lock():
        require(not completed.exists(), f"Phase already complete: {completed}")
        training = verified_runtime(lease, runtime)
        assert_existing_stage(output, identity, args.resume)
        attempt = uuid4().hex
        journal.publish(output / f"attempt-{attempt}.json", {"utc": eval_contract.now().isoformat(), "argv": sys.argv,
                                                            "lease_sha256": args.lease_sha256, "resume": args.resume})
        emit("phase-start", phase=release["phase"], attempt=attempt)
        started = perf_counter()
        workers = eval_contract.WORKERS
        splits = {}
        checks = []
        issued = 0
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=configure_worker) as pool:
                for split, views, source in declarations:
                    data = plan["datasets"][split]
                    root, rows = dataset(data, split)
                    base = source_hash_check(root, rows, pool, workers)
                    old = old_stage(plan, split, history[source], data, runtime, runtime_sha)
                    splits[split] = root, rows, views, base, old, {}
                for key in (key for key in MODELS if plan["models"][key]["format"] == "tn-mix"):
                    detector = None
                    for split, (root, rows, views, base, old, references) in splits.items():
                        for view in views:
                            threshold = old[1]["models"][key]["threshold"]
                            reused = reuse_table(old, rows, split, key, view, base, references,
                                                 threshold if split == "main-test" else None)
                            anchor_indices = (0, (len(rows) - 1) // BATCH)
                            for index in anchor_indices:
                                physical = batch_rows(rows, index)
                                original_path = Path(reused["table"]["path"]).parent / f"batch-{index:05d}.json"
                                original = journal.read_batch(original_path)
                                path = output / split / reused["relative"] / f"batch-{index:05d}.json"
                                provenance = {"historical_batch": reference(original_path), "historical_table": reused["table"],
                                              "threshold": threshold, "model": key, "view": view, "split": split,
                                              "batch_index": index}
                                if path.exists():
                                    record = read_json(path)
                                else:
                                    require(datetime.now(timezone.utc) < deadline, "GPU lease expired before audit replay")
                                    if detector is None:
                                        detector = open_detector(training, runtime["model_path"], key, plan["models"][key])
                                    (images, samples), = ordered_batches(root, physical, view, pool=pool, workers=workers)

                                    def check(signature):
                                        journal.assert_same_inputs({"batch_index": index, "batch_size": len(samples),
                                                                    "samples": samples, "processor": signature}, original)

                                    event = {"model": key, "view": view, "phase": release["phase"], "split": split,
                                             "batch_index": index, "release_sha256": args.release_sha256,
                                             "lease_sha256": args.lease_sha256, "attempt": attempt}
                                    values, signature = forward(detector, images, check, deadline, first, event)
                                    replay = {**original, "ab": values, "samples": samples, "processor": signature}
                                    results = compare_exact(original["ab"], values, journal.decode_threshold(threshold))
                                    record = {**provenance, "replay": replay, **results}
                                    path.parent.mkdir(parents=True, exist_ok=True)
                                    journal.publish(path, record)
                                    issued += len(physical)
                                replay = record["replay"]
                                journal.validate_batch(replay, original["context"], index, physical)
                                journal.assert_same_inputs(replay, original)
                                expected = compare_exact(original["ab"], replay["ab"], journal.decode_threshold(threshold))
                                require(all(record[field] == wanted for field, wanted in {**provenance, **expected}.items()),
                                        f"Incompatible retained audit replay: {path}")
                                checks.append({"table": reused["table"], "batch": reference(path), "split": split, "model": key,
                                               "view": view, "batch_index": index, "rows": len(physical), **expected})
                        emit("reuse-audit-group-complete", model=key, split=split, checks=len(checks), replay_rows_this_attempt=issued)
                    if detector is not None:
                        del detector
                        gc.collect()
                        torch.cuda.empty_cache()
            require(len(checks) == 96 and sum(item["rows"] for item in checks) == 1536, "Incomplete historic head/tail replay")
            eligible = {split: all(check["bitwise_ab_equal"] and check["decisions_equal"]
                                   for check in checks if check["split"] == split) for split in splits}
            eligible["main-test"] &= eligible["calibration"]
            result = {**identity, "schema": "ctn-alignment-reuse-audit-v1", "status": "pass" if all(eligible.values()) else "recompute",
                      "eligible": eligible, "checks": checks, "replay_rows": 1536, "replay_rows_this_attempt": issued,
                      "seconds": perf_counter() - started, "first_forward": reference(first),
                      "completed_utc": eval_contract.now().isoformat()}
            journal.publish(completed, result)
        except Exception as exc:
            journal.publish(output / f"failure-{attempt}.json", {"utc": eval_contract.now().isoformat(),
                                                                "exception": type(exc).__name__, "message": str(exc),
                                                                "checks": len(checks), "replay_rows_this_attempt": issued})
            raise
    emit("phase-complete", phase=release["phase"], receipt=str(completed), sha256=file_sha(completed), eligible=eligible)


def run_phase(args):
    release = read_pinned(args.release, args.release_sha256)
    phase, series = release["phase"], release["series"]
    expected = {"schema", "series", "phase", "plan"}
    if phase not in ("calibrate", "audit-reuse"):
        expected |= {"calibration_lock", "calibration_check"}
    if phase in ("calibrate", "main-core") and "reuse_audit" in release:
        expected.add("reuse_audit")
    require(release["schema"] == "ctn-alignment-release-v1" and set(release) == expected and phase in {*PHASES, "audit-reuse"},
            "Expected a dedicated phase release")
    lease = read_pinned(args.lease, args.lease_sha256)
    deadline = verify_lease(lease, series, phase, args.release_sha256)
    plan = load_plan(release)
    if phase == "audit-reuse":
        return audit_reuse(args, release, plan, lease, deadline)
    split, views = PHASES[phase]
    lock = None if phase == "calibrate" else load_lock(release, plan)
    data = plan["datasets"][split]
    stage = "calibrate" if lock is None else "score"
    directory = Path(plan["output_root"]) / series / phase
    completed = directory / ("calibration-lock.json" if lock is None else "score-receipt.json")
    first = directory / "first-forward.json"
    workers = eval_contract.WORKERS
    runtime = plan["expected_runtime"]
    runtime_sha = digest(json_bytes(runtime))
    reused = None
    if phase in ("calibrate", "main-core") and reuse_eligibility(release, plan, split, runtime_sha):
        source = "calibration_lock" if lock is None else "main_receipt"
        reused = old_stage(plan, split, plan["reuse"][source], data, runtime, runtime_sha)
    prior = {"schema": "ctn-alignment-run-v1", "series": series, "phase": phase, "stage": stage, "split": split,
             "plan": release["plan"], "release_sha256": args.release_sha256, "freeze": plan["freeze"], "data": data,
             "runtime": runtime, "runtime_sha256": runtime_sha, "batch_size": BATCH, "views": list(views),
             "ordered_models": list(MODELS), "calibration_lock": release.get("calibration_lock"), "reuse_audit": release.get("reuse_audit"),
             "calibration_check": release.get("calibration_check")}
    with gpu_lock():
        require(not completed.exists(), f"Phase already complete: {completed}")
        training = verified_runtime(lease, runtime)
        assert_existing_stage(directory, prior, args.resume)
        attempt = uuid4().hex
        started = perf_counter()
        counts = {"new_rows": 0, "replay_rows": 0, "reused_rows": 0}
        journal.publish(directory / f"attempt-{attempt}.json", {
            "utc": eval_contract.now().isoformat(), "argv": sys.argv, "workers": workers,
            "lease_sha256": args.lease_sha256, "resume": args.resume})
        emit("phase-start", phase=phase, attempt=attempt)
        torch.cuda.reset_peak_memory_stats()
        try:
            root, rows = dataset(data, split)
            reference, tables = {}, []
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=configure_worker) as pool:
                base = source_hash_check(root, rows, pool, workers)
                if lock is None:
                    for key in MODELS:
                        read_adapter(key, plan["models"][key])
                emit("inputs-verified", phase=phase, rows=len(rows), candidates=len(MODELS) * len(views))
                # Establish the shared input references with authenticated historical commitments first.
                accepted = {}
                if reused is not None:
                    for key in MODELS:
                        for view in views:
                            if (key, view) in reused[2]:
                                threshold = None if lock is None else lock["models"][key]["threshold"]
                                item = reuse_table(reused, rows, split, key, view, base, reference, threshold)
                                accepted[key, view] = item
                                counts["reused_rows"] += item["rows"]
                    emit("historical-reuse-verified", phase=phase, rows=counts["reused_rows"])
                for key in MODELS:
                    seed, arm = key.split("/")
                    model_entry = plan["models"][key]
                    threshold = None if lock is None else lock["models"][key]["threshold"]
                    detector = None
                    for view in views:
                        if (key, view) in accepted:
                            tables.append(accepted[key, view])
                            continue
                        context = {"model": key, "seed": int(seed), "arm": arm, "stage": stage, "split": split,
                                   "branch": "aligned", "view": view, "legacy_view": VIEWS[view],
                                   "family": "" if view == "clean" else view.split("-")[0], "threshold": threshold,
                                   "manifest_sha256": data["manifest"]["sha256"], "release_sha256": args.release_sha256,
                                   "weights_sha256": model_entry["weights"]["sha256"], "runtime_sha256": runtime_sha,
                                   "calibration_lock_sha256": release.get("calibration_lock", {}).get("sha256")}

                        def infer(images, check, *, index, replay):
                            nonlocal detector
                            require(datetime.now(timezone.utc) < deadline, "GPU lease expired before adapter load or batch")
                            if detector is None:
                                detector = open_detector(training, runtime["model_path"], key, model_entry)
                            if not first.exists():
                                require(index == 0 and not replay, "First-forward event requires the first uncommitted batch")
                            event = {"model": key, "view": view, "phase": phase, "batch_index": index,
                                     "release_sha256": args.release_sha256, "lease_sha256": args.lease_sha256,
                                     "attempt": attempt, "manifest_sha256": data["manifest"]["sha256"]}
                            values, signature = forward(detector, images, check, deadline, first, event)
                            counts["replay_rows" if replay else "new_rows"] += len(images)
                            return values, signature

                        relative = f"tables/{key}/{view}"
                        result = score_table(directory / relative, root, rows, context, infer, base, reference,
                                             attempt=attempt, pool=pool, workers=workers)
                        path = directory / relative / "table.json"
                        sha = file_sha(path)
                        tables.append({"directory": str(directory), "relative": relative, "table": {"path": str(path), "sha256": sha},
                                       "table_sha256": sha, "model": key, "view": view, "rows": result["rows"],
                                       "threshold": result["threshold"], "origin": "alignment"})
                        emit("table-complete", phase=phase, model=key, view=view, rows=result["rows"], **counts)
                    if detector is not None:
                        del detector
                        gc.collect()
                        torch.cuda.empty_cache()
            require(len(tables) == len(MODELS) * len(views), "Phase table coverage is incomplete")
            raw = directory / "raw-ab.jsonl.gz"
            journal.write_jsonl_gz(raw, export_rows(tables))
            result = {**prior, "status": "locked" if lock is None else "complete",
                      "schema": "ctn-alignment-calibration-lock-v1" if lock is None else "ctn-alignment-score-receipt-v1",
                      "tables": tables, "raw_rows": sum(row["rows"] for row in tables),
                      "raw": {"path": str(raw), "sha256": file_sha(raw)}, "completed_utc": eval_contract.now().isoformat(),
                      "first_forward": {"path": str(first), "sha256": file_sha(first)},
                      "metrics": {**counts, "seconds": perf_counter() - started,
                                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}}
            if lock is None:
                result.update(rule=journal.RULE, models={row["model"]: {**plan["models"][row["model"]],
                                                                       "threshold": row["threshold"],
                                                                       "clean_table_sha256": row["table_sha256"]}
                                                        for row in tables})
            journal.publish(completed, result)
        except Exception as exc:
            journal.publish(directory / f"failure-{attempt}.json", {
                "utc": eval_contract.now().isoformat(), "exception": type(exc).__name__, "message": str(exc),
                "seconds": perf_counter() - started, **counts})
            raise
    emit("phase-complete", phase=phase, receipt=str(completed), sha256=file_sha(completed), raw_rows=result["raw_rows"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--release-sha256", required=True)
    parser.add_argument("--lease", type=Path, required=True)
    parser.add_argument("--lease-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    run_phase(parser.parse_args())


if __name__ == "__main__":
    main()
