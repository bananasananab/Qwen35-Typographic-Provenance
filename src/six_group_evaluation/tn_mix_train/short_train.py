"""One authorized, train-only local CUDA admission trial for both arms."""

import ctypes
from datetime import datetime, timezone
import gc
import multiprocessing
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

from contract import (ARMS, BATCH, EXPERIMENT, HERE, PROTOCOL_SHA, SEEDS, STAGED, TRAIN_SHA, WORKERS,
                      digest, frozen, load_short_authorization, require, utc)
from checkpoint import adapter_digest, capture_rng, committed_records, now, rng_digest
from train import fresh_detector, replay, runtime, training_optimizer, update_loop
from train_inputs import assert_prompt, batches, make_plan, processor_batch, training_rows

from model import PROMPT
from state import artifact, gpu_lock, json_bytes, load_adapter, read_json, seed_all, verify_artifact, write_json
import torch

SEED = SEEDS[0]
TRIALS = (("continuous", 4, False), ("resumed", 2, False), ("resumed", 4, True))


def stable_update_inputs(rows, plan, path):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert_prompt(processor, prompt)
    order, selected, _ = plan
    cases = [rows[i] for i in order[:4 * BATCH]]
    result = {}
    for arm in ARMS:
        runs = {}
        for workers in (0, WORKERS):
            started = time.perf_counter()
            output = []
            for _, images, samples in batches(STAGED, cases, arm, SEED, selected, workers):
                _, combined = processor_batch(processor, prompt, images)
                output.append({"samples": samples, "processor": combined})
            require(len(output) == 4, "Short-train CPU comparison lost a batch")
            runs[workers] = {"seconds": time.perf_counter() - started, "records": output}
        require(runs[0]["records"] == runs[WORKERS]["records"], f"Serial and spawn inputs differ: {arm}")
        result[arm] = {"batches": runs[WORKERS]["records"], "seconds_by_workers": {str(k): v["seconds"] for k, v in runs.items()}}
    return result


def _trial(authorization, sha, parent, arm, name, stop, resume):
    out = parent / arm / name
    with gpu_lock():
        grant = load_short_authorization(authorization, sha)
        require(read_json(parent / "authorization-used.json")["sha256"] == sha, "One-shot grant receipt differs")
        deadline = utc(grant["valid_until_utc"])
        started = time.perf_counter()
        rows = training_rows(STAGED)
        order, selected, schedule = make_plan(rows, SEED)
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        path = Path(grant["model_path"])
        observed = runtime(path, grant)
        identity = {"schema": "tn-mix-short-trial-v2", "experiment": EXPERIMENT, "seed": SEED, "arm": arm,
                    "workers": WORKERS, "target_step": 4, "manifest_sha256": TRAIN_SHA, "schedule": schedule,
                    "authorization_sha256": sha, "runtime": observed}
        frozen.begin_run(SimpleNamespace(out=out, command="short", resume=resume), identity)
        require(datetime.now(timezone.utc) < deadline, "Short-train GPU window expired before model load")
        torch.cuda.reset_peak_memory_stats()
        seed_all(SEED)
        model, processor, prompt, modules, parameters = fresh_detector(path)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        initial = {"adapter_sha256": adapter_digest(parameters), "rng_sha256": rng_digest(capture_rng(True))}
        optimizer = training_optimizer(parameters)
        progress = update_loop(out, f"phase-{stop}", identity, STAGED, rows, order, selected, model, processor, prompt,
                               modules, parameters, optimizer, initial, torch.device("cuda"), resume=resume,
                               interval=2, until=stop, deadline=deadline)
        train_seconds = time.perf_counter() - started
        peak = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
        replay_ref = None
        anchor_seconds = None
        if name == "continuous":
            del optimizer
            model.zero_grad(set_to_none=True)
            anchor_start = time.perf_counter()
            before = replay(rows, model, processor, prompt, SEED, deadline)
            before_seconds = time.perf_counter() - anchor_start
            del model, parameters
            gc.collect()
            torch.cuda.empty_cache()
            require(datetime.now(timezone.utc) < deadline, "Short-train GPU window expired before anchor reload")
            model, processor, prompt, reloaded_modules, parameters = fresh_detector(path)
            saved = torch.load(verify_artifact(out, progress["checkpoint"]), map_location="cpu", weights_only=True)
            require(saved["modules"] == reloaded_modules and saved["run"] == identity and saved["step"] == 4,
                    "Short-train anchor reload identity differs")
            load_adapter(parameters, saved["state"])
            anchor_start = time.perf_counter()
            after = replay(rows, model, processor, prompt, SEED, deadline)
            anchor_seconds = [before_seconds, time.perf_counter() - anchor_start]
            trace = out / "anchor-reload.json"
            write_json(trace, {"pass": before == after, "before": before, "after": after})
            require(before == after, f"Short-train anchor reload differs: {arm}")
            replay_ref = artifact(trace)
        write_json(out / f"phase-{stop}-receipt.json", {"run": identity, "initial": initial, "step": stop,
                   "checkpoint": progress["checkpoint"], "logs": progress["logs"], "anchor_reload": replay_ref,
                   "anchor_wall_seconds": anchor_seconds,
                   "seconds_to_commit": train_seconds, "wall_seconds": time.perf_counter() - started,
                   "peak_training_cuda_bytes": peak, "completed_utc": now()})


def compare_trials(parent, arm, plan, cpu):
    order = plan[0]
    results, all_fields, receipts = [], [], {}
    for name in ("continuous", "resumed"):
        out = parent / arm / name
        receipt_file = out / "phase-4-receipt.json"
        receipt = read_json(receipt_file)
        saved = torch.load(verify_artifact(out, receipt["checkpoint"]), map_location="cpu", weights_only=True)
        all_records = list(committed_records(out, receipt["logs"], order, 4))
        traces = [{k: v for k, v in item.items() if k != "elapsed_seconds"} for item in all_records]
        require(json_bytes([{"samples": x["samples"], "processor": x["processor"]} for x in traces])
                == json_bytes(cpu[arm]["batches"]),
                f"Short-train GPU process read different CPU inputs: {arm}/{name}")
        optimizer = saved["optimizer"]
        state = {f"{i}/{field}": tensor for i, value in optimizer["state"].items() for field, tensor in value.items()}
        fields = {"adapter_sha256": adapter_digest(saved["state"]), "adamw_tensors_sha256": adapter_digest(state),
                  "adamw_groups_sha256": digest(json_bytes(optimizer["param_groups"])), "rng_sha256": rng_digest(saved["rng"]),
                  "update_records_sha256": digest(json_bytes(traces))}
        results.append(receipt)
        all_fields.append(fields)
        receipts[name] = artifact(receipt_file)
    equal = (all_fields[0] == all_fields[1] and results[0]["run"] == results[1]["run"]
             and results[0]["initial"] == results[1]["initial"])
    comparison = {"equal": equal, "continuous": all_fields[0], "resumed": all_fields[1], "receipts": receipts,
                  "initial": results[0]["initial"], "runtime": results[0]["run"]["runtime"]}
    write_json(parent / arm / "recovery-comparison.json", comparison)
    require(equal, f"Same-host continuous and fresh-process recovery differ: {arm}")
    return comparison


def short_train(authorization, sha):
    grant = load_short_authorization(authorization, sha)
    output = HERE / "admission" / grant["attempt"]
    require(output.resolve().is_relative_to(HERE), "Trial output escaped the candidate directory")
    rows = training_rows(STAGED)
    plan = make_plan(rows, SEED)
    with gpu_lock():
        load_short_authorization(authorization, sha)
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "authorization-used.json", {"sha256": sha, "grant": grant, "started_utc": now()})
    started = time.perf_counter()
    memory = (ctypes.c_uint64 * 8)()
    memory[0] = ctypes.sizeof(memory)
    require(ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)), "Cannot sample available Windows RAM")
    resources = {"available_ram_bytes": memory[2], "available_disk_bytes": shutil.disk_usage(output).free}
    cpu = stable_update_inputs(rows, plan, grant["model_path"])
    write_json(output / "serial-spawn-inputs.json", cpu)

    context = multiprocessing.get_context("spawn")
    results = {}
    for arm in ARMS:
        for name, stop, resume in TRIALS:
            child = context.Process(target=_trial, args=(authorization, sha, output, arm, name, stop, resume))
            child.start()
            child.join()
            if child.exitcode != 0:
                write_json(output / "failed.json", {"arm": arm, "trial": name, "stop": stop,
                                                      "exit_code": child.exitcode, "utc": now()})
                raise RuntimeError(f"Short-train child failed: {arm}/{name}/{stop}")
        results[arm] = compare_trials(output, arm, plan, cpu)
    t, n = (results[arm] for arm in ARMS)
    require(t["initial"] == n["initial"] and t["runtime"] == n["runtime"], "T/N initialization or runtime differs")
    receipt = output / "train-admission.json"
    write_json(receipt, {"schema": "tn-mix-train-admission-v2", "experiment": EXPERIMENT, "status": "pass",
                         "protocol_sha256": PROTOCOL_SHA, "train_manifest_sha256": TRAIN_SHA, "seed": SEED,
                         "code_index_sha256": grant["code_index_sha256"], "freeze_sha256": grant["freeze"]["sha256"],
                         "authorization_sha256": sha, "cpu_preflight": grant["cpu_preflight"], "runtime": t["runtime"],
                         "trials": results, "expected_optimizer_updates": 16, "expected_anchor_forwards": 4,
                         "resources_before": resources, "wall_seconds": time.perf_counter() - started, "completed_utc": now()})
    print(receipt, flush=True)
