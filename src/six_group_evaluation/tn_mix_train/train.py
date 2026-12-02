"""Train one released T/N arm and confirm its terminal adapter by same-host reload."""

from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

from contract import (ARM_TO_V09, ARMS, BASE, BATCH, EXPERIMENT, HERE, INTERVAL, MODEL_PYTHON, PROMPT_SHA, RUNS,
                      STAGED, STEPS, TRAIN_SHA, WORKERS, digest, frozen, load_lease,
                      load_release, require, utc)
from checkpoint import adapter_digest, capture_rng, committed_records, load_progress, now, rng_digest, write_checkpoint
from train_inputs import assert_prompt, batches, make_plan, processor_batch, tensor_bytes, training_rows

from PIL import features
import torch

from model import attach_lora, load_detector
from render_views import r
from state import (adapter_state, artifact, atomic_file, gpu_lock, json_bytes, load_adapter,
                   read_json, seed_all, verify_artifact, write_json)


def require_windows():
    require(os.name == "nt" and Path(sys.executable).resolve() == MODEL_PYTHON.resolve(),
            "Use the project's Windows qwen35/.venv/Scripts/python.exe")


def runtime(model_path, lease):
    from transformers.models.qwen3_5 import modeling_qwen3_5

    require(torch.cuda.is_available() and torch.cuda.device_count() == 1
            and torch.cuda.is_bf16_supported(including_emulation=False), "Expected one visible native-BF16 GPU")
    gpu = torch.cuda.get_device_properties(0)
    uuid = str(gpu.uuid).removeprefix("GPU-").casefold()
    require(uuid == lease["gpu_uuid"].removeprefix("GPU-").casefold()
            and gpu.name == "NVIDIA GeForce RTX 5090 Laptop GPU" and (gpu.major, gpu.minor) == (12, 0),
            "Visible GPU differs from the leased local device")
    probe = subprocess.run(["nvidia-smi", "-i", lease["gpu_uuid"], "--query-gpu=uuid,driver_version",
                            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True, timeout=10)
    smi_uuid, driver = [part.strip() for part in probe.stdout.strip().split(",")]
    require(smi_uuid.casefold() == lease["gpu_uuid"].casefold(), "CUDA and nvidia-smi device IDs differ")
    model_path = model_path.resolve(strict=True)
    expected = read_json(BASE / "model-hashes.json")
    require({p.name for p in model_path.iterdir() if p.name != ".cache"} == set(expected),
            "Unexpected files in the original model snapshot")
    # This computes all 13 original file hashes using the frozen C-mix verifier.
    value = frozen.runtime(model_path)
    value["device"].update(uuid=smi_uuid, driver=driver)
    value["versions"].update({n: version(n) for n in ("safetensors", "tokenizers", "scipy")},
                             freetype=features.version("freetype2"))
    value["torch_settings"].update(cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled(),
                                   flash_compiled=torch.backends.cuda.is_flash_attention_available(),
                                   matmul_precision=torch.get_float32_matmul_precision())
    return {**value, "host": lease["host"].casefold(), "platform": platform.platform(),
            "python_executable": str(Path(sys.executable).resolve()), "model_path": str(model_path),
            "attention": {"implementation": "sdpa", "linear_fast_path": modeling_qwen3_5.is_fast_path_available},
            "backbone_dtype": "bfloat16", "trainable_dtype": "float32", "logits_dtype": "float32",
            "workers": WORKERS, "start_method": "spawn", "prefetch_factor": 2, "loader_in_order": True,
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"), "tf32_override": os.getenv("NVIDIA_TF32_OVERRIDE"),
            "fonts": {key: item["sha256"] for key, item in r.LEX["fonts"].items()},
            "layout": "Pillow.ImageFont.Layout.BASIC"}


def fresh_detector(model_path):
    model, processor, prompt = load_detector(str(model_path))
    assert_prompt(processor, prompt)
    require(model.dtype == torch.bfloat16 and model.config._attn_implementation == "sdpa", "Detector dtype or attention differs")
    model.config.use_cache = False
    modules = attach_lora(model)
    parameters = adapter_state(model, modules)
    require(len(modules) == 186 and len(parameters) == 372, "Original detector LoRA topology differs")
    return model, processor, prompt, modules, parameters


def training_optimizer(parameters):
    return torch.optim.AdamW(list(parameters.values()), lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=0)


def update_loop(out, attempt, identity, root, rows, order, selected, model, processor, prompt,
                modules, parameters, optimizer, initial, device, *, resume=False,
                interval=INTERVAL, until=None, deadline=None):
    cuda = device.type == "cuda"
    progress = None
    if resume and (out / "progress.json").exists():
        progress = load_progress(out, identity, initial, modules, parameters, optimizer, order, cuda, interval=interval)
    start = progress["step"] if progress else 0
    target = identity["target_step"] if until is None else until
    if start == target:
        return progress
    log_refs = progress["logs"] if progress else []
    log_path = out / f"train-log-{start + 1:04d}-{attempt}.jsonl"
    log_hash = hashlib.sha256()
    model.train()
    ordered = [rows[i] for i in order[start * BATCH:target * BATCH]]
    started = time.perf_counter()
    with log_path.open("xb") as log:
        for index, (batch, images, samples) in enumerate(
                batches(root, ordered, identity["arm"], identity["seed"], selected, identity["workers"]), start):
            step = index + 1
            require(len(batch) == BATCH and [x["slot"] for x in samples] == order[index * BATCH:step * BATCH],
                    f"Physical batch or sample order differs at step {step}")
            inputs, input_hash = processor_batch(processor, prompt, images)
            if deadline is not None:
                require(datetime.now(timezone.utc) < deadline, "GPU lease expired before the next update")
            labels = torch.tensor([row["label"] for row in batch], device=device)
            lr = frozen.learning_rate(index)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(frozen.forward(model, inputs, device), labels)
            require(torch.isfinite(loss).item(), f"Nonfinite loss at step {step}")
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(list(parameters.values()), 1.0))
            require(math.isfinite(grad) and grad > 0, f"Bad LoRA gradient at step {step}")
            optimizer.step()
            record = json_bytes({"step": step, "lr": lr, "loss": loss.item(), "grad_norm": grad,
                                 "elapsed_seconds": time.perf_counter() - started,
                                 "samples": samples, "processor": input_hash})
            log.write(record)
            log.flush()
            log_hash.update(record)
            if step % interval == 0 or step == identity["target_step"]:
                previous = progress
                progress = write_checkpoint(out, attempt, step, identity, modules, parameters, optimizer,
                                            initial, log, log_hash, log_refs, start, cuda)
                if previous and previous["attempt"] == attempt:
                    (out / previous["checkpoint"]["file"]).unlink(missing_ok=True)
                print(f"{identity['seed']} {identity['arm']} committed {step}/{identity['target_step']}", flush=True)
    require(progress and progress["step"] == target, "Training ended before the scheduled checkpoint")
    return progress


def replay(rows, model, processor, prompt, seed, deadline):
    chosen = [rows[i] for i in frozen.probe_positions(rows)]
    _, images, samples = next(batches(STAGED, chosen, ARMS[0], seed, {}, 0, batch_size=16))
    inputs, evidence = processor_batch(processor, prompt, images)
    require(datetime.now(timezone.utc) < deadline, "GPU lease expired before the training-anchor replay")
    model.eval()
    with torch.inference_mode():
        logits = frozen.forward(model, inputs, "cuda").cpu()
    require(logits.shape == (16, 2) and torch.isfinite(logits).all().item(), "Unexpected A/B replay logits")
    return {"samples": samples, "processor": evidence, "logit_sha256": digest(tensor_bytes(logits)),
            "logits_ab": logits.tolist(), "physical_batch": 16}


def finished(out, release_sha, seed, arm):
    receipt_path = out / "train-receipt.json"
    receipt = read_json(receipt_path)
    run = receipt["run"]
    require(receipt["status"] == "complete" and receipt["step"] == STEPS
            and (run["experiment"], run["release_sha256"], run["seed"], run["arm"], run["manifest_sha256"])
            == (EXPERIMENT, release_sha, seed, arm, TRAIN_SHA), "Prior train receipt is for another run")
    for name in ("weights", "replay", "final_commit"):
        verify_artifact(out, receipt[name])
    return receipt, artifact(receipt_path)


def train_one(args):
    require_windows()
    release = load_release(args.release, args.release_sha256, args.series)
    load_lease(args.lease, args.lease_sha256, args.series, args.release_sha256)
    rows = training_rows(STAGED)
    order, selected, schedule = make_plan(rows, args.seed)
    series_dir = HERE / "runs" / args.series
    out = series_dir / str(args.seed) / args.arm
    require(out.resolve().is_relative_to(HERE), "Run output escaped the candidate directory")
    previous = RUNS[:RUNS.index((args.seed, args.arm))]

    # A0 and C-mix can use this same non-blocking host lock. The lease is a separate authorization.
    with gpu_lock():
        lease = load_lease(args.lease, args.lease_sha256, args.series, args.release_sha256)
        prior = {key: finished(series_dir / str(key[0]) / key[1], args.release_sha256, *key)[0] for key in previous}
        if args.resume and (out / "train-receipt.json").exists():
            finished(out, args.release_sha256, args.seed, args.arm)
            return
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        observed = runtime(args.model, lease)
        require(observed == release["expected_runtime"], "Runtime differs from the admitted training environment")
        deadline = utc(lease["valid_until_utc"])
        require(datetime.now(timezone.utc) < deadline, "GPU lease expired before loading the model")
        identity = {"schema": "tn-mix-train-v1", "experiment": EXPERIMENT, "command": "train", "series": args.series,
                    "seed": args.seed, "arm": args.arm, "split": "train-mix", "release_sha256": args.release_sha256,
                    "manifest_sha256": TRAIN_SHA, "code_index_sha256": release["code_index_sha256"],
                    "freeze_sha256": release["freeze"]["sha256"], "admission_sha256": release["admission"]["sha256"],
                    "prompt_sha256": PROMPT_SHA, "runtime": observed, "schedule": schedule,
                    "target_step": STEPS, "physical_batch": BATCH, "checkpoint_interval": INTERVAL, "workers": WORKERS}
        receipt = frozen.begin_run(SimpleNamespace(out=out, command="train", resume=args.resume), identity)
        attempt = uuid4().hex
        started = time.perf_counter()
        write_json(out / f"attempt-{attempt}.json", {"start_utc": now(), "resume": args.resume, "pid": os.getpid(),
                                                     "lease_sha256": args.lease_sha256, "run": identity})
        torch.cuda.reset_peak_memory_stats()
        seed_all(args.seed)
        model, processor, prompt, modules, parameters = fresh_detector(args.model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        initial = {"adapter_sha256": adapter_digest(parameters), "rng_sha256": rng_digest(capture_rng(True))}
        if args.arm == ARMS[1]:
            other = prior[args.seed, ARMS[0]]
            require(other["initial"] == initial and other["run"]["schedule"] == schedule,
                    "T/N initial adapter, RNG state or schedule differs")
        optimizer = training_optimizer(parameters)
        progress = update_loop(out, attempt, identity, STAGED, rows, order, selected, model, processor, prompt,
                               modules, parameters, optimizer, initial, torch.device("cuda"),
                               resume=args.resume, deadline=deadline)
        del optimizer
        model.zero_grad(set_to_none=True)
        training_peak = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
        pre = replay(rows, model, processor, prompt, args.seed, deadline)
        pending = out / f"adapter-{attempt}.pt"
        terminal = {"run": identity, "step": STEPS, "modules": modules,
                    "state": {name: p.detach().cpu() for name, p in parameters.items()}}
        terminal_digest = adapter_digest(terminal["state"])
        with atomic_file(pending) as stream:
            torch.save(terminal, stream)
        del model, parameters, terminal
        gc.collect()
        torch.cuda.empty_cache()
        require(datetime.now(timezone.utc) < deadline, "GPU lease expired before reloading the model")
        reloaded, processor, prompt, new_modules, parameters = fresh_detector(args.model)
        saved = torch.load(pending, map_location="cpu", weights_only=True)
        require(saved["modules"] == new_modules and (saved["run"], saved["step"]) == (identity, STEPS),
                "Reloaded adapter metadata differs")
        load_adapter(parameters, saved["state"])
        post = replay(rows, reloaded, processor, prompt, args.seed, deadline)
        trace = out / f"replay-{attempt}.json"
        write_json(trace, {"passed": pre == post, "before": pre, "after": post})
        require(pre == post, "Same-host terminal reload differs in A/B, pixels, or processor inputs")

        weights = out / f"tn-mix-{ARM_TO_V09[args.arm].lower()}-{args.seed}-v01.pt"
        if weights.exists():
            prior_save = torch.load(weights, map_location="cpu", weights_only=True)
            require((prior_save["run"], prior_save["step"], prior_save["modules"], adapter_digest(prior_save["state"]))
                    == (identity, STEPS, modules, terminal_digest), "Previously published terminal weights differ")
        else:
            os.link(pending, weights)
        for _ in committed_records(out, progress["logs"], order, STEPS):
            pass
        final_commit = out / f"commit-{STEPS:04d}-{progress['attempt']}.json"
        write_json(receipt, {"status": "complete", "run": identity, "step": STEPS, "initial": initial,
                             "adapter_tensor_sha256": terminal_digest, "weights": artifact(weights),
                             "replay": artifact(trace), "final_commit": artifact(final_commit), "logs": progress["logs"],
                             "lease_sha256": args.lease_sha256, "completed_utc": now(),
                             "attempt_seconds": time.perf_counter() - started, "peak_training_cuda_bytes": training_peak})
        pending.unlink()
