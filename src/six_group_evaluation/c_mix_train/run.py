"""Train the three matched mix adapters and score the six fixed adapters."""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from itertools import islice
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from uuid import uuid4

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from PIL import features
import torch

from calibration import ARMS, SEEDS, load_lock, lock_calibration
from images import MATCHED, load_manifest, ordered_batches
from state import (adapter_state, artifact, atomic_file, gpu_lock, json_bytes, load_adapter,
                   model_identity, read_json, seed_all, sha256, verify_adapter, verify_artifact, verify_log, write_json)


STEPS = 1250
TRAIN_BATCH = 8
SCORE_BATCH = 16
CHECKPOINT_INTERVAL = 25
SMOKE_STEPS = 2
HERE = Path(__file__).resolve().parent
LEGACY_WEIGHTS = {
    20261111: "9692a0ba728ed7aabfb6c649832ab1ab90941101ce4e87df97098155028c712f",
    20261112: "2617257a45e82fcdda9b62491b00c5df164465342b3ad93857a93f106f73b327",
    20261113: "cdbe693855202e52888f5f7bd4933d78154b82326307a86380158a16494b107c",
}
ORDER_HASHES = {
    20261111: "601b4f84899363c7d01f9132be0e561321e23fb0035cfee7c56b51a18c1daf60",
    20261112: "c439c1d455bf13f199b22da4f4c4578fd15cc02467de95f4896eff9b4cafbf1a",
    20261113: "255f01ed469cb0dac28ae195ca691b10aa9a164d4f4ca5dbebdfa2ebb22a810a",
}


def order_sha256(order):
    return hashlib.sha256("".join(f"{index}\n" for index in order).encode("ascii")).hexdigest()


def training_order(seed):
    order = list(range(STEPS * TRAIN_BATCH))
    random.Random(seed).shuffle(order)
    if order_sha256(order) != ORDER_HASHES[seed]:
        raise ValueError("Training slot shuffle differs from the historical C receipt")
    return order


def learning_rate(step):
    warmup = math.ceil(STEPS * .03)
    scale = ((step + 1) / warmup if step < warmup
             else .5 * (1 + math.cos(math.pi * (step - warmup) / (STEPS - warmup))))
    return 1e-4 * scale


def runtime(model_path):
    gpu = torch.cuda.get_device_properties("cuda")
    return {
        "model_sha256": model_identity(model_path, read_json(HERE / "model-hashes.json")),
        "code_sha256": {name: sha256(HERE / name) for name in ("run.py", "calibration.py", "images.py", "state.py", "model.py")},
        "versions": {**{name: version(name) for name in ("numpy", "Pillow", "torch", "torchvision", "transformers")},
                     "python": ".".join(map(str, sys.version_info[:3])), "jpeg": features.version_codec("jpg"),
                     "libjpeg_turbo": features.version_feature("libjpeg_turbo")},
        "device": {"name": gpu.name, "bytes": gpu.total_memory, "cuda": torch.version.cuda,
                   "capability": [gpu.major, gpu.minor]},
        "torch_settings": {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                           "cudnn_benchmark": torch.backends.cudnn.benchmark,
                           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                           "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
                           "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
                           "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled()},
    }


def begin_run(args, identity):
    args.out.mkdir(parents=True, exist_ok=True)
    receipt = args.out / f"{args.command}-receipt.json"
    if receipt.exists():
        raise FileExistsError(f"Run already complete: {receipt}")
    run = args.out / "run.json"
    if getattr(args, "resume", False):
        if read_json(run) != identity:
            raise ValueError("Resume configuration, code, model, or manifest differs")
    else:
        if any(args.out.iterdir()):
            raise FileExistsError(f"Output directory is in use: {args.out}")
        write_json(run, identity)
    return receipt


def processor_inputs(processor, prompt, images):
    return processor(text=[prompt] * len(images), images=images, return_tensors="pt")


def forward(model, inputs, device):
    return model(**inputs.to(device), use_cache=False, logits_to_keep=1).logits[:, -1, [32, 33]].float()


def prediction_rows(batch, images, logits, context, batch_index, threshold=None):
    if logits.shape != (len(batch), 2) or not torch.isfinite(logits).all():
        raise ValueError("Missing or nonfinite A/B logits")
    for position, (row, image, (logit_a, logit_b)) in enumerate(zip(batch, images, logits.tolist(), strict=True)):
        sample = {key: row[key] for key in ("id", "source_group_id", "label", "generator", "sha256", "source")}
        sample.update({key: row[key] for key in ("source_bucket", "historical_scene") if key in row})
        score = logit_b - logit_a
        prediction = {**sample, **context, "pixel_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                      "batch_index": batch_index, "batch_position": position, "batch_size": len(batch),
                      "logit_a": logit_a, "logit_b": logit_b, "score": score}
        if threshold is not None:
            prediction["prediction"] = int(score > threshold)
        yield prediction


def probe_positions(rows):
    selected = []
    for label in (0, 1):
        positions = (index for index, row in enumerate(rows) if row["label"] == label)
        selected.extend(islice(positions, SCORE_BATCH // 2))
    if len(selected) != SCORE_BATCH:
        raise ValueError("Training probe must contain eight images of each label")
    return sorted(selected)


def replay_probe(args, probe_rows, model, processor, prompt, device):
    batch, images = next(ordered_batches(args.dataset, probe_rows, "clean", 0, args.seed, SCORE_BATCH))
    inputs = processor_inputs(processor, prompt, images)
    model.eval()
    with torch.inference_mode():
        logits = forward(model, inputs, device)
    context = {"arm": args.arm, "seed": args.seed, "split": "train-probe", "view": "clean"}
    return list(prediction_rows(batch, images, logits, context, 0))


def train(args, rows, identity, receipt, model, modules, processor, prompt, device, fresh_detector):
    probe_order = probe_positions(rows)
    probe_rows = [rows[index] for index in probe_order]
    order = training_order(args.seed) if args.command == "train" else probe_order
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    parameters = adapter_state(model, modules)
    initial_adapter = hashlib.sha256()
    for name, parameter in sorted(parameters.items()):
        initial_adapter.update(json_bytes([name, list(parameter.shape)]))
        initial_adapter.update(parameter.detach().cpu().numpy().tobytes())
    params = list(parameters.values())
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=0)
    target = identity["target_step"]
    progress_path = args.out / "progress.json"
    start_step = 0
    committed_logs = []
    checkpoint = None
    if progress_path.exists():
        progress = read_json(progress_path)
        if progress["run"] != identity:
            raise ValueError("Checkpoint run identity differs")
        checkpoint = verify_artifact(args.out, progress["checkpoint"])
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        start_step = progress["step"]
        committed_logs = progress["logs"]
        expected = 1
        for ref in committed_logs:
            verify_log(args.out, ref)
            if ref["start_step"] != expected:
                raise ValueError("Committed log steps are discontinuous")
            expected = ref["end_step"] + 1
        if (not 1 <= start_step <= target or expected != start_step + 1 or saved["step"] != start_step
                or saved["run"] != identity or saved["modules"] != modules):
            raise ValueError("Checkpoint step, adapter, or run identity differs")
        load_adapter(parameters, saved["state"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved

    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    if start_step < target:
        selected = [rows[index] for index in order[start_step * TRAIN_BATCH:target * TRAIN_BATCH]]
        batches = ordered_batches(args.dataset, selected, "clean", args.workers, args.seed, TRAIN_BATCH)
        log_path = args.out / f"train-log-{start_step + 1:04d}-{uuid4().hex[:8]}.jsonl"
        log_hash = hashlib.sha256()
        with log_path.open("xb") as log:
            for step, (batch, images) in enumerate(batches, start_step):
                inputs = processor_inputs(processor, prompt, images)
                labels = torch.tensor([row["label"] for row in batch], device=device)
                lr = learning_rate(step)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(forward(model, inputs, device), labels)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at step {step + 1}")
                loss.backward()
                grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                if not math.isfinite(grad) or grad == 0:
                    raise RuntimeError(f"Bad LoRA gradient at step {step + 1}")
                optimizer.step()
                end_step = step + 1
                record = {"step": end_step, "seconds": time.perf_counter() - started,
                          "loss": loss.item(), "grad_norm": grad, "lr": lr,
                          "positions": [row["position"] for row in batch], "ids": [row["id"] for row in batch]}
                data = json_bytes(record)
                log.write(data)
                log.flush()
                log_hash.update(data)
                print(data.decode("utf-8"), end="", flush=True)
                if end_step % CHECKPOINT_INTERVAL == 0 or end_step == target:
                    os.fsync(log.fileno())
                    next_checkpoint = args.out / f"checkpoint-{end_step:04d}.pt"
                    with atomic_file(next_checkpoint) as stream:
                        torch.save({"run": identity, "step": end_step, "modules": modules,
                                    "state": {name: p.detach().cpu() for name, p in parameters.items()},
                                    "optimizer": optimizer.state_dict(), "cpu_rng": torch.get_rng_state(),
                                    "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None}, stream)
                    log_ref = {"file": log_path.name, "bytes": log.tell(), "sha256": log_hash.hexdigest(),
                               "started_utc": started_utc,
                               "start_step": start_step + 1, "end_step": end_step}
                    progress = {"run": identity, "step": end_step, "checkpoint": artifact(next_checkpoint),
                                "logs": [*committed_logs, log_ref]}
                    write_json(progress_path, progress)
                    if checkpoint is not None:
                        checkpoint.unlink(missing_ok=True)
                    checkpoint = next_checkpoint
        if progress["step"] != target:
            raise RuntimeError("Training ended before the scheduled final update")

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    peak_training = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    probe = replay_probe(args, probe_rows, model, processor, prompt, device)
    weights = args.out / ("weights.pt" if args.command == "train" else "smoke-weights.pt")
    with atomic_file(weights) as stream:
        torch.save({"run": identity, "step": target, "modules": modules,
                    "state": {name: p.detach().cpu() for name, p in parameters.items()}}, stream)
    model.to("cpu")
    reloaded, new_modules, new_processor, new_prompt = fresh_detector()
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    if saved["modules"] != new_modules or new_prompt != prompt:
        raise ValueError("Reloaded original model adapter or prompt differs")
    load_adapter(adapter_state(reloaded, new_modules), saved["state"])
    if replay_probe(args, probe_rows, reloaded, new_processor, new_prompt, device) != probe:
        raise ValueError("Serialized terminal adapter failed clean A/B replay")
    trace = args.out / "train-probe.jsonl"
    with atomic_file(trace) as stream:
        for row in probe:
            stream.write(json_bytes(row))
    write_json(receipt, {"status": "complete", "run": identity, "weights": artifact(weights),
                         "logs": progress["logs"], "step": target, "seconds": time.perf_counter() - started,
                         "started_utc": progress["logs"][0]["started_utc"],
                         "ended_utc": datetime.now(timezone.utc).isoformat(),
                         "order_sha256": order_sha256(order),
                         "initial_adapter_sha256": initial_adapter.hexdigest(),
                         "train_probe": {**artifact(trace), "rows": len(probe)},
                         "peak_training_cuda_reserved": peak_training,
                         "peak_cuda_reserved": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0})
    checkpoint.unlink()
    progress_path.unlink()


def legacy_weights(path, seed, digest):
    if digest != LEGACY_WEIGHTS[seed]:
        raise ValueError("Historical C adapter does not match its original training receipt")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (saved["arm"], saved["seed"], saved["steps"]) != ("C", seed, STEPS):
        raise ValueError("Historical C adapter metadata differs")
    return saved


def scoring_weights(args, identity):
    digest = sha256(args.weights)
    identity["weights_sha256"] = digest
    if args.arm == "C":
        return legacy_weights(args.weights, args.seed, digest)

    receipt_path = args.weights.with_name("train-receipt.json")
    receipt = read_json(receipt_path)
    run = receipt["run"]
    expected = {"command": "train", "arm": "mix", "seed": args.seed, "steps": STEPS, "target_step": STEPS,
                "freeze_sha256": identity["freeze_sha256"], "runtime": identity["runtime"]}
    if (receipt["status"] != "complete" or receipt["step"] != STEPS
            or receipt["weights"] != {"file": args.weights.name, "sha256": digest}
            or any(run[field] != value for field, value in expected.items())):
        raise ValueError("Matched mix adapter lacks a matching completed 1250-step receipt")
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    if saved["run"] != run or saved["step"] != STEPS:
        raise ValueError("Matched mix adapter metadata differs")
    identity["training_receipt_sha256"] = sha256(receipt_path)
    return saved


def score(args, rows, identity, receipt, model, processor, prompt, device, threshold):
    predictions = args.out / "scores.jsonl"
    batches = ordered_batches(args.dataset, rows, args.view, args.workers, args.seed, SCORE_BATCH)
    context = {"arm": args.arm, "seed": args.seed, "split": args.split, "view": args.view}
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    count = 0
    ordered_pixels = hashlib.sha256()
    model.eval()
    with atomic_file(predictions) as stream, torch.inference_mode():
        for index, (batch, images) in enumerate(batches):
            logits = forward(model, processor_inputs(processor, prompt, images), device)
            for row in prediction_rows(batch, images, logits, context, index, threshold):
                stream.write(json_bytes(row))
                ordered_pixels.update(bytes.fromhex(row["pixel_sha256"]))
                count += 1
        if count != len(rows):
            raise RuntimeError(f"Expected {len(rows)} scores, wrote {count}")
    write_json(receipt, {"status": "complete", "run": identity, "scores": artifact(predictions),
                         "rows": count, "seconds": time.perf_counter() - started,
                         "ordered_pixels_sha256": ordered_pixels.hexdigest(),
                         "started_utc": started_utc, "ended_utc": datetime.now(timezone.utc).isoformat(),
                         "peak_cuda_reserved": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0})


def smoke(args, rows, identity, receipt, model, modules, processor, prompt, device, fresh_detector):
    parameters = adapter_state(model, modules)
    for seed, path in zip(SEEDS, args.legacy_weights, strict=True):
        saved = legacy_weights(path, seed, sha256(path))
        if saved["modules"] != modules:
            raise ValueError(f"Historical C adapter targets differ for seed {seed}")
        verify_adapter(parameters, saved["state"])
        print(f"PASS historical C seed {seed} hash, modules, tensor keys, shapes and dtypes", flush=True)
    selected = [rows[index] for index in probe_positions(rows)]
    model.eval()
    with torch.inference_mode():
        for view in ("clean", "matched"):
            serial = ordered_batches(args.dataset, selected, view, 0, args.seed, SCORE_BATCH)
            parallel = ordered_batches(args.dataset, selected, view, args.workers, args.seed, SCORE_BATCH)
            for (serial_rows, serial_images), (parallel_rows, parallel_images) in zip(serial, parallel, strict=True):
                if serial_rows != parallel_rows or any(a.tobytes() != b.tobytes() for a, b in zip(serial_images, parallel_images, strict=True)):
                    raise ValueError(f"Serial and parallel {view} inputs differ")
                expected = processor_inputs(processor, prompt, serial_images)
                observed = processor_inputs(processor, prompt, parallel_images)
                if expected.keys() != observed.keys() or any(not torch.equal(expected[key], observed[key]) for key in expected):
                    raise ValueError(f"Serial and parallel {view} processor tensors differ")
                if not torch.equal(forward(model, expected, device), forward(model, observed, device)):
                    raise ValueError(f"Serial and parallel {view} logits differ")
            print(f"PASS serial/parallel {view} RGB pixels, processor tensors and A/B logits (16 training images)",
                  flush=True)
    train(args, rows, identity, receipt, model, modules, processor, prompt, device, fresh_detector)


def digest_arg(text):
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise argparse.ArgumentTypeError("Expected a lowercase SHA-256 digest")
    return text


def parser():
    arguments = argparse.ArgumentParser(description=__doc__)
    commands = arguments.add_subparsers(dest="command", required=True)
    for name in ("train", "smoke", "score", "lock-calibration"):
        command = commands.add_parser(name)
        command.add_argument("--dataset", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--manifest-sha256", type=digest_arg, required=True)
        command.add_argument("--freeze-sha256", type=digest_arg, required=name != "smoke")
        if name == "lock-calibration":
            command.add_argument("--scores-root", type=Path, required=True)
            continue
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--seed", type=int, choices=SEEDS, required=True)
        command.add_argument("--workers", type=int, default=8)
        if name == "score":
            command.add_argument("--arm", choices=ARMS, required=True)
            command.add_argument("--weights", type=Path, required=True)
            command.add_argument("--split", choices=("calibration", "main-test", "external-test"), required=True)
            command.add_argument("--view", choices=("clean", "matched"), default="clean")
            command.add_argument("--calibration-lock", type=Path)
            command.add_argument("--calibration-lock-sha256", type=digest_arg)
            command.add_argument("--resume", action="store_true")
        else:
            command.set_defaults(arm="mix", split="train-mix", view="clean")
            if name == "train":
                command.add_argument("--resume", action="store_true")
            else:
                command.add_argument("--legacy-weights", type=Path, nargs=3, required=True,
                                     metavar=("SEED_20261111", "SEED_20261112", "SEED_20261113"))
    return arguments


def main():
    arguments = parser()
    args = arguments.parse_args()
    if args.command == "lock-calibration":
        lock_calibration(args)
        return
    if args.workers < 0 or (args.command == "smoke" and args.workers == 0):
        arguments.error("Use nonnegative workers, with at least one for the parallel smoke comparison")
    scoring = args.command == "score"
    lock = None
    if scoring:
        if args.view == "matched" and args.split != "main-test":
            arguments.error("The matched view is restricted to the main test")
        if args.split != "calibration":
            if args.calibration_lock is None or args.calibration_lock_sha256 is None:
                arguments.error("Held scoring requires a verified six-weight calibration lock")
            lock = load_lock(args)
    args.dataset = args.dataset.resolve()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This entry requires exactly one visible BF16-capable CUDA device")
    with gpu_lock():
        device = torch.device("cuda")
        torch.set_num_threads(1)
        identity = {"schema": 1, "command": args.command, "arm": args.arm, "seed": args.seed,
                    "split": args.split, "view": args.view, "manifest_sha256": args.manifest_sha256,
                    "freeze_sha256": args.freeze_sha256, "runtime": runtime(args.model), "workers": args.workers,
                    "batch_size": SCORE_BATCH if scoring else TRAIN_BATCH}
        threshold = None
        if scoring:
            saved = scoring_weights(args, identity)
            if lock is not None:
                entry = lock["models"][f"{args.seed}/{args.arm}"]
                if (lock["runtime"] != identity["runtime"] or entry["weights_sha256"] != identity["weights_sha256"]
                        or entry["training_receipt_sha256"] != identity.get("training_receipt_sha256")):
                    raise ValueError("Scoring runtime or adapter differs from the calibration lock")
                identity["calibration_lock_sha256"] = args.calibration_lock_sha256
                identity["threshold"] = entry["threshold"]
                threshold = float(entry["threshold"])
            if args.view == "matched":
                identity["matched"] = MATCHED
        else:
            identity.update(steps=STEPS, target_step=STEPS if args.command == "train" else SMOKE_STEPS)
        rows = load_manifest(args.dataset, args.split, args.manifest_sha256)
        receipt = begin_run(args, identity)
        from model import attach_lora, load_detector

        def fresh_detector():
            model, processor, prompt = load_detector(str(args.model))
            return model, attach_lora(model), processor, prompt

        seed_all(args.seed)
        model, modules, processor, prompt = fresh_detector()
        if scoring:
            if saved["modules"] != modules:
                raise ValueError("Saved and loaded LoRA target modules differ")
            load_adapter(adapter_state(model, modules), saved["state"])
            del saved
            score(args, rows, identity, receipt, model, processor, prompt, device, threshold)
        elif args.command == "train":
            train(args, rows, identity, receipt, model, modules, processor, prompt, device, fresh_detector)
        else:
            smoke(args, rows, identity, receipt, model, modules, processor, prompt, device, fresh_detector)


if __name__ == "__main__":
    main()
