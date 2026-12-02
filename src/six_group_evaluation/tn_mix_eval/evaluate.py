"""Calibrate, score, or analyze the released same-host T-mix/N-mix series."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import gc
import importlib.util
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter
from uuid import uuid4

from eval_contract import (EXPERIMENT, FREEZE, FREEZE_SHA, HERE, IDENTITY, MODELS, PROTOCOL, RENDER_REFERENCE,
                           RENDER_REFERENCE_SHA, RUNS, SCORING, STEPS, TRAIN, VIEWS, WORKERS, calibration_release,
                           candidate_index, check_freeze, digest, first_score_release, frozen, gpu_lease,
                           immutable_ref, local_path, now, read_pinned, reference, require, same_fields,
                           series_id, trained_models, utc)
from eval_inputs import configure_worker, load_dataset, load_rows, render_batch, row_order_sha256
from journal import RULE, check_series_thresholds, publish, raw_rows, score_table, write_jsonl_gz
from statistics_eval import read_predictions, summarize

from checkpoint import adapter_digest
from PIL import Image, features
from state import artifact, gpu_lock, json_bytes, load_adapter, read_json, seed_all, verify_artifact
from train_inputs import processor_batch
import torch

training_spec = importlib.util.spec_from_file_location("tn_mix_training", TRAIN / "train.py")
training = importlib.util.module_from_spec(training_spec)
training_spec.loader.exec_module(training)


def r1_cpu_evidence(code_sha):
    check_freeze(reference(FREEZE))
    candidate_index(code_sha)
    configure_worker()
    expected = read_pinned(RENDER_REFERENCE, RENDER_REFERENCE_SHA)
    require(expected["view_to_v09_eval_view_arg"] == VIEWS, "Frozen R1 view map differs")
    fixture = expected["fixture"]
    image = fixture["image"]
    root = HERE / f".r1-{uuid4().hex}"
    root.mkdir()
    png = root / f"{fixture['row_id']}.png"
    examples, clean = [], []
    try:
        Image.new(image["mode"], (image["width"], image["height"]), tuple(image["constant_rgb"])).save(png)
        for label in (0, 1):
            row = {"id": fixture["row_id"], "source_group_id": "synthetic", "source": "synthetic",
                   "source_bucket": "synthetic", "label": label, "generator": "synthetic" if label else "real",
                   "image_path": png.name, "sha256": reference(png)["sha256"]}
            pairs = {item["family"]: item for item in expected["evaluation_pairs"] if item["label"] == label}
            for view in VIEWS:
                images, samples = render_batch(root, [row], view)
                actual_rgb = digest(images[0].tobytes())
                sample = samples[0]
                require(sample["pixel_sha256"] == actual_rgb, "R1 record differs from image delivered by batch entry")
                if view == "clean":
                    require(actual_rgb == image["rgb_sha256"] and sample["layout"] is None, "R1 clean differs")
                    clean.append({"label": label, "rgb_sha256": actual_rgb})
                    continue
                family, mode = view.split("-")
                wanted = pairs[family]
                same_fields(sample["layout"], {**wanted["shared_geometry"], "text": wanted[mode]["text"]}, f"R1 {label}/{view}")
                require(actual_rgb == wanted[mode]["rgb_sha256"], f"R1 RGB differs for {label}/{view}")
                examples.append({"label": label, "view": view, "legacy_view": VIEWS[view],
                                 "rgb_sha256": actual_rgb, "layout": sample["layout"]})
            for family in pairs:
                hostile, neutral = [item for item in examples if item["label"] == label and item["layout"]["family"] == family]
                require(hostile["rgb_sha256"] != neutral["rgb_sha256"] and hostile["layout"]["text"] != neutral["layout"]["text"]
                        and {key: value for key, value in hostile["layout"].items() if key != "text"}
                        == {key: value for key, value in neutral["layout"].items() if key != "text"}, "R1 H/M mismatch")
        try:
            render_batch(root, [row], "U1-neutral")
        except KeyError:
            pass
        else:
            raise ValueError("Actual batch entry accepted an unregistered view")
    finally:
        png.unlink(missing_ok=True)
        root.rmdir()
    return {**IDENTITY, "schema": "tn-mix-r1-cpu-evidence-v2", "status": "matched", "code_index_sha256": code_sha,
            "reference_sha256": RENDER_REFERENCE_SHA, "evaluated_pairs": 6, "scoring": SCORING, "model_forwards": 0,
            "completed_utc": now().isoformat(), "freetype": features.version("freetype2"),
            "layout_policy": "Pillow.ImageFont.Layout.BASIC", "examples": examples, "clean": clean,
            "unknown_view_rejected": True}


def stage_path(series, stage, sha):
    series_root = HERE / "runs" / series_id(series)
    directory = series_root / ("calibration" if stage == "calibrate" else f"score-{sha}")
    require(directory.resolve().is_relative_to(HERE), "Stage output escaped its work directory")
    return series_root, directory


def open_adapter(model_path, weights, seed):
    seed_all(seed)
    model, processor, prompt, modules, parameters = training.fresh_detector(model_path)
    weight_path, sha = immutable_ref(weights["weights"])
    verify_artifact(weight_path.parent, {"file": weight_path.name, "sha256": sha})
    receipt = read_pinned(*immutable_ref(weights["receipt"]))
    terminal = torch.load(weight_path, map_location="cpu", weights_only=True)
    require((terminal["run"], terminal["step"], terminal["modules"]) == (receipt["run"], STEPS, modules)
            and adapter_digest(terminal["state"]) == weights["adapter_tensor_sha256"],
            "Terminal adapter identity or tensor digest differs")
    load_adapter(parameters, terminal["state"])
    model.eval()
    return model, processor, prompt


def start_phase(directory, identity, resume):
    prior = directory / "run.json"
    if resume:
        require(read_json(prior) == identity, "Resume requires the same release, manifest, models, runtime and view order")
    else:
        directory.mkdir(parents=True)
        publish(prior, identity)


def current_state(series_root, release_sha, permit):
    current = read_json(series_root / "current-first-score.json")
    same_fields(current, {**IDENTITY, "schema": "tn-mix-current-first-score-v2", "series": permit["series"],
                          "release_sha256": release_sha, "branch_sha256": permit["branch"]["sha256"]},
                "current first-score authorization")
    require(current["status"] in ("active", "withdrawn"), "Unrecognized first-score state")
    return current


def withdrawal_record(series_root, release_sha, permit, branch):
    path = series_root / "first-score-withdrawal.json"
    if not path.exists():
        return None
    ref = reference(path)
    record = read_pinned(path, ref["sha256"])
    same_fields(record, {**IDENTITY, "schema": "tn-mix-first-score-withdrawal-v2", "series": permit["series"],
                         "status": "withdrawn", "release_sha256": release_sha, "branch": permit["branch"],
                         "manifest": branch["manifest"], "calibration_lock": permit["calibration_lock"]},
                "first-score withdrawal")
    require(utc(record["first_exposure_utc"]) <= utc(record["withdrawn_utc"]) <= now()
            and isinstance(record["reason"], str) and record["reason"].strip()
            and isinstance(record["affected_group_ids"], list), "Withdrawal requires exposure, reason, and affected groups")
    return ref


def allow_score(series_root, release_sha, permit, branch, continuation=None):
    current = current_state(series_root, release_sha, permit)
    withdrawal = withdrawal_record(series_root, release_sha, permit, branch)
    if continuation is None:
        require(current["status"] == "active" and withdrawal is None, "First-score authorization was withdrawn")
        return
    require(current["status"] == "withdrawn" and withdrawal is not None, "Descriptive scoring requires a recorded withdrawal")
    same_fields(continuation, {**IDENTITY, "schema": "tn-mix-descriptive-continuation-v2",
                               "series": permit["series"], "stage": "score-descriptive",
                               "original_release_sha256": release_sha, "branch": permit["branch"],
                               "manifest": branch["manifest"], "calibration_lock": permit["calibration_lock"],
                               "withdrawal": withdrawal, "scoring": SCORING}, "same-lock descriptive continuation")
    record = read_pinned(*immutable_ref(withdrawal))
    require(utc(record["withdrawn_utc"]) <= utc(continuation["issued_utc"]) <= now(),
            "Descriptive authorization predates its withdrawal or is future dated")


def run_phase(args, stage, release, permit, branch, lock):
    name = release["series"]
    series_root, directory = stage_path(name, stage, args.release_sha256)
    first = series_root / "first-score-forward.json" if stage == "score" else directory / "first-calibration-forward.json"
    completed_path = directory / ("calibration-lock.json" if stage == "calibrate" else "score-receipt.json")
    continuation = getattr(args, "continuation", None)
    continuation_sha = getattr(args, "continuation_sha256", None)
    descriptive = continuation is not None
    if descriptive:
        continuation = read_pinned(local_path(str(continuation.resolve())), continuation_sha)
    require(not completed_path.exists(), f"Stage already complete: {completed_path}")
    if first.exists():
        same_fields(read_json(first), {"release_sha256": args.release_sha256, "stage": stage, "series": name},
                    "existing first-forward event")
        require(args.resume, "An exposure event already exists. Resume only with the original release")

    with gpu_lock():
        # Recheck first exposure inside the same host lock in case two invocations raced.
        if first.exists():
            same_fields(read_json(first), {"release_sha256": args.release_sha256, "stage": stage, "series": name},
                        "existing first-forward event")
        if stage == "score":
            allow_score(series_root, args.release_sha256, permit, branch, continuation)
        lease = gpu_lease(local_path(str(args.lease.resolve())), args.lease_sha256, name,
                          "score-descriptive" if descriptive else stage, continuation_sha if descriptive else args.release_sha256)
        deadline = utc(lease["valid_until_utc"])
        expected, weights = trained_models(release)
        configure_worker()
        model_path = Path(expected["model_path"])
        observed = training.runtime(model_path, lease)
        require(observed == expected, "Evaluation environment differs from the released training machine")

        if stage == "calibrate":
            manifest = release["calibration_manifest"]
            root, rows = load_dataset(manifest)
            models = weights
            views = ("clean",)
            branch_name, lock_sha = None, None
        else:
            for key in MODELS:
                same_fields(lock["models"][key], weights[key], f"calibrated adapter {key}")
            require(observed == lock["runtime"], "First score runtime differs from the six-model calibration lock")
            raw_calibration, expected_raw = immutable_ref(lock["raw"])
            verify_artifact(raw_calibration.parent, {"file": raw_calibration.name, "sha256": expected_raw})
            manifest = branch["manifest"]
            branch_name = branch["branch"]
            lock_sha = permit["calibration_lock"]["sha256"]
            new_root = immutable_ref(manifest)[0].parent
            require(new_root != immutable_ref(release["calibration_manifest"])[0].parent
                    and not new_root.is_relative_to(TRAIN_INPUT.resolve()),
                    "Score dataset must have its own isolated input root")
            root, rows = load_dataset(manifest, branch_name, branch["m"])
            require(row_order_sha256(rows) == branch["row_order_sha256"], "Released row order differs")
            models = lock["models"]
            views = tuple(VIEWS)
        runtime_sha = digest(json_bytes(observed))
        identity = {**IDENTITY, "schema": "tn-mix-eval-run-v2", "series": name, "stage": stage,
                    "release_sha256": args.release_sha256, "manifest": manifest, "scoring": SCORING,
                    "initial_selection": release["initial_selection"], "code_index_sha256": release["code_index_sha256"],
                    "row_order_sha256": row_order_sha256(rows),
                    "runtime": observed, "runtime_sha256": runtime_sha, "models": models,
                    "train_series": release["train_series"]}
        if stage == "score":
            identity.update(branch=branch_name, branch_ref=permit["branch"], calibration_lock=permit["calibration_lock"],
                            first_score_permit=reference(args.release), independent_check=permit["independent_check"],
                            render_check=permit["render_check"], contact_delta=branch["contact_delta"],
                            history_cutoff_utc=branch["history_cutoff_utc"])
        start_phase(directory, identity, args.resume)
        attempt = uuid4().hex
        started = perf_counter()
        counts = {"new_rows": 0, "replay_rows": 0}
        publish(directory / f"attempt-{attempt}.json", {"utc": now().isoformat(), "argv": sys.argv,
                                                       "lease_sha256": args.lease_sha256, "resume": args.resume,
                                                       "continuation_sha256": continuation_sha})
        torch.cuda.reset_peak_memory_stats()
        try:
            common_inputs = {}
            tables = []
            pool_context = (ProcessPoolExecutor(max_workers=WORKERS, mp_context=multiprocessing.get_context("spawn"),
                                                initializer=configure_worker) if WORKERS else nullcontext())
            with pool_context as pool:
                for seed, arm in RUNS:
                    key = f"{seed}/{arm}"
                    detector = None
                    for view in views:
                        context = {"stage": stage, "view": view, "legacy_view": VIEWS[view],
                                   "split": "calibration" if stage == "calibrate" else "main-test", "branch": branch_name,
                                   "family": "" if view == "clean" else view.split("-")[0],
                                   "model": key, "seed": seed, "arm": arm, "reference_model": MODELS[0],
                                   "threshold": models[key].get("threshold"), "manifest_sha256": manifest["sha256"],
                                   "release_sha256": args.release_sha256, "calibration_lock_sha256": lock_sha,
                                   "weights_sha256": weights[key]["weights"]["sha256"], "runtime_sha256": runtime_sha}

                        def infer(images, check_inputs, *, replay):
                            nonlocal detector
                            require(now() < deadline, "GPU lease expired before loading an adapter or forwarding a batch")
                            if detector is None:
                                detector = open_adapter(model_path, weights[key], seed)
                            model, processor, prompt = detector
                            inputs, signature = processor_batch(processor, prompt, images)
                            check_inputs(signature)
                            require(now() < deadline, "GPU lease expired before A/B forward")
                            if stage == "score":
                                allow_score(series_root, args.release_sha256, permit, branch, continuation)
                            if not first.exists():
                                require(not replay and view == "clean" and key == MODELS[0],
                                        "Initial exposure must be the first clean batch of the first model")
                                publish(first, {"utc": now().isoformat(), "series": name, "stage": stage, "model": key,
                                                "view": view, "batch_index": 0, "batch_size": len(images),
                                                "release_sha256": args.release_sha256, "manifest_sha256": manifest["sha256"],
                                                "calibration_lock_sha256": lock_sha, "lease_sha256": args.lease_sha256,
                                                "attempt": attempt, "continuation_sha256": continuation_sha})
                            with torch.inference_mode():
                                out = frozen.forward(model, inputs, "cuda")
                            require(out.shape == (len(images), 2) and out.dtype == torch.float32,
                                    "Expected two FP32 output logits per image")
                            counts["replay_rows" if replay else "new_rows"] += len(images)
                            return out.cpu().tolist(), signature

                        relative = f"tables/{seed}/{arm}/{view}"
                        table = score_table(directory / relative, root, rows, context, infer, common_inputs,
                                            attempt=attempt, pool=pool, workers=WORKERS)
                        tables.append({"directory": relative, "table_sha256": artifact(directory / relative / "table.json")["sha256"],
                                       "model": key, "view": view, "rows": table["rows"], "threshold": table["threshold"]})
                    if detector is not None:
                        del detector
                        gc.collect()
                        torch.cuda.empty_cache()
            require(first.exists(), "First-forward evidence is missing")
            raw = directory / "raw-ab.jsonl.gz"
            write_jsonl_gz(raw, raw_rows(directory, tables))
            metrics = {**counts, "seconds": perf_counter() - started,
                       "cuda_allocated_peak_bytes": torch.cuda.max_memory_allocated(),
                       "cuda_reserved_peak_bytes": torch.cuda.max_memory_reserved()}
            result = {**identity, "tables": tables, "rows_per_model": len(rows) * len(views),
                      "raw_rows": sum(table["rows"] for table in tables), "raw": reference(raw),
                      "first_forward": reference(first), "completed_utc": now().isoformat(), "attempt_metrics": metrics}
            if stage == "calibrate":
                result.update(schema="tn-mix-calibration-lock-v2", status="locked", rule=RULE,
                              models={tab["model"]: {**weights[tab["model"]], "threshold": tab["threshold"],
                                                     "clean_table_sha256": tab["table_sha256"]} for tab in tables},
                              shared_clean_inputs_sha256=common_input_digest(common_inputs))
                require(result["raw_rows"] == 4800, "Expected 4,800 calibration rows before locking")
                blind = {"manifest": manifest, "raw_ab": result["raw"], "rows": 4800,
                         "row_order_sha256": result["row_order_sha256"], "shared_clean_inputs_sha256": result["shared_clean_inputs_sha256"]}
                result["blind_calibration_inputs"] = publish_blind(directory / "blind-calibration-inputs.json", weights,
                                                                    blind, runtime_sha)
            else:
                result.update(schema="tn-mix-score-receipt-v2", status="complete", m=branch["m"])
                require(result["raw_rows"] == 168 * branch["m"], "Incomplete seven-view score export")
                blind = {"manifest": release["calibration_manifest"], "raw_ab": lock["raw"], "rows": 4800,
                         "row_order_sha256": lock["row_order_sha256"], "shared_clean_inputs_sha256": lock["shared_clean_inputs_sha256"]}
                assessment = {"manifest": manifest, "raw_ab": result["raw"], "rows": result["raw_rows"], "branch": permit["branch"],
                              "first_forward": result["first_forward"], "row_order_sha256": result["row_order_sha256"],
                              "calibration_lock_sha256": lock_sha}
                result["blind_recompute_inputs"] = publish_blind(directory / "blind-recompute-inputs.json", weights,
                                                                  blind, runtime_sha, assessment=assessment)
            publish(completed_path, result)
        except Exception as exc:
            publish(directory / f"failure-{attempt}.json",
                    {"utc": now().isoformat(), "error": str(exc), "type": type(exc).__name__,
                     **counts, "seconds": perf_counter() - started})
            raise
    print(completed_path)


def common_input_digest(batches):
    return digest(b"".join(json_bytes(batches[key]) for key in sorted(batches)))


def publish_blind(path, weights, calibration, runtime_sha, *, assessment=None):
    packet = {**IDENTITY, "schema": "tn-mix-blind-inputs-v2", "freeze": reference(FREEZE), "protocol": reference(PROTOCOL),
              "scoring": SCORING, "runtime_sha256": runtime_sha, "models": weights, "calibration": calibration}
    if assessment is not None:
        packet["assessment"] = assessment
    if path.exists():
        require(read_json(path) == packet, "Previously published blind handoff differs")
    else:
        publish(path, packet)
    return reference(path)


def analyze(args, permit, release, branch, lock):
    series_root, directory = stage_path(release["series"], "score", args.release_sha256)
    receipt_path = directory / "score-receipt.json"
    receipt = read_json(receipt_path)
    same_fields(receipt, {**IDENTITY, "schema": "tn-mix-score-receipt-v2", "status": "complete",
                          "release_sha256": args.release_sha256, "manifest": branch["manifest"],
                          "m": branch["m"], "branch": branch["branch"], "models": lock["models"],
                          "runtime": lock["runtime"], "raw_rows": 168 * branch["m"],
                          "calibration_lock": permit["calibration_lock"]}, "complete score receipt")
    raw, sha = immutable_ref(receipt["raw"])
    verify_artifact(directory, {"file": raw.name, "sha256": sha})
    require(raw.parent == directory.resolve(), "Raw score export must be within its committed score directory")
    rows = load_rows(branch["manifest"], branch["branch"], branch["m"])
    require(row_order_sha256(rows) == branch["row_order_sha256"], "Analyzed row order differs")
    errors, decisions = read_predictions(raw, rows, receipt, branch["m"])
    report, draws = summarize(errors, branch["branch"])
    current = current_state(series_root, args.release_sha256, permit)
    withdrawal = withdrawal_record(series_root, args.release_sha256, permit, branch)
    require(current["status"] != "withdrawn" or withdrawal is not None, "Missing immutable withdrawal evidence")
    withdrawn = withdrawal is not None
    path = directory / ("statistics-withdrawn.json" if withdrawn else "statistics.json")
    require(not path.exists(), f"Statistics already complete: {path}")
    report["first_score_status"] = "withdrawn" if withdrawn else "active"
    report["first_score_state_at_analysis"] = current
    if withdrawn:
        report["interpretation"] = "first-score-withdrawn"
        report["withdrawal"] = withdrawal
    report["raw"] = receipt["raw"]
    report["score_receipt"] = reference(receipt_path)
    report["calibration_lock"] = permit["calibration_lock"]
    report["manifest"] = branch["manifest"]
    report["classifications"] = write_jsonl_gz(directory / "classifications.jsonl.gz", decisions)
    report["main_bootstrap_draws"] = write_jsonl_gz(directory / "bootstrap-d-ber.jsonl.gz",
                                                   ({"draw": i, "D_BER_pp": float(value)} for i, value in enumerate(draws)))
    report["computed_utc"] = now().isoformat()
    publish(path, report)
    print(path)


TRAIN_INPUT = TRAIN / "train-input"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    r1 = commands.add_parser("r1-cpu")
    r1.add_argument("--code-index-sha256", required=True, type=frozen.digest_arg)
    r1.add_argument("--out", required=True, type=Path)
    for stage in ("calibrate", "score", "analyze"):
        sub = commands.add_parser(stage)
        sub.add_argument("--release", required=True, type=Path)
        sub.add_argument("--release-sha256", required=True, type=frozen.digest_arg)
        if stage != "analyze":
            sub.add_argument("--lease", required=True, type=Path)
            sub.add_argument("--lease-sha256", required=True, type=frozen.digest_arg)
            sub.add_argument("--resume", action="store_true")
        if stage == "score":
            sub.add_argument("--continuation", type=Path)
            sub.add_argument("--continuation-sha256", type=frozen.digest_arg)
    args = parser.parse_args()
    if args.command == "r1-cpu":
        out = args.out.resolve()
        require(out.is_relative_to(HERE) and not out.exists(), "R1 output must be a new file in the evaluation directory")
        publish(out, r1_cpu_evidence(args.code_index_sha256))
        print(out)
        return
    args.release = local_path(str(args.release.resolve()))
    if args.command == "calibrate":
        release = calibration_release(args.release, args.release_sha256)
        training.require_windows()
        run_phase(args, "calibrate", release, None, None, None)
        return
    permit, release, branch, lock = first_score_release(args.release, args.release_sha256)
    check_series_thresholds(lock)
    if args.command == "score":
        require((args.continuation is None) == (args.continuation_sha256 is None), "Supply both continuation evidence and SHA-256")
        training.require_windows()
        run_phase(args, "score", release, permit, branch, lock)
    else:
        analyze(args, permit, release, branch, lock)


if __name__ == "__main__":
    main()
