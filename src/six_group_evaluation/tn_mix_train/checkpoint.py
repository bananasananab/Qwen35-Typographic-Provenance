"""Checkpoint publication and recovery from immutable per-attempt log prefixes."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random

from contract import BATCH, INTERVAL, digest, frozen, require
from train_inputs import tensor_bytes

import numpy as np
import torch

from state import (artifact, atomic_file, json_bytes, load_adapter, read_json,
                   verify_artifact, verify_log, write_json)


def now():
    return datetime.now(timezone.utc).isoformat()


def capture_rng(cuda):
    algorithm, words, offset, has_gauss, gaussian = np.random.get_state()
    return {"python": random.getstate(), "numpy": (algorithm, words.tolist(), offset, has_gauss, gaussian),
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if cuda else []}


def restore_rng(rng, cuda):
    algorithm, words, offset, has_gauss, gaussian = rng["numpy"]
    random.setstate(rng["python"])
    np.random.set_state((algorithm, np.asarray(words, dtype=np.uint32), offset, has_gauss, gaussian))
    torch.set_rng_state(rng["torch_cpu"])
    if cuda:
        require(len(rng["torch_cuda"]) == torch.cuda.device_count(), "CUDA RNG device count differs")
        torch.cuda.set_rng_state_all(rng["torch_cuda"])
    else:
        require(not rng["torch_cuda"], "Unexpected CUDA RNG state in CPU checkpoint")


def rng_digest(rng):
    return digest(json_bytes({"python": rng["python"], "numpy": rng["numpy"],
                              "cpu": digest(tensor_bytes(rng["torch_cpu"])),
                              "cuda": [digest(tensor_bytes(state)) for state in rng["torch_cuda"]]}))


def adapter_digest(tensors):
    hasher = hashlib.sha256()
    for name, tensor in sorted(tensors.items()):
        hasher.update(json_bytes([name, str(tensor.dtype), list(tensor.shape)]))
        hasher.update(tensor_bytes(tensor))
    return hasher.hexdigest()


def write_checkpoint(out, attempt, step, identity, modules, parameters, optimizer,
                     initial, log, log_hash, committed_logs, start, cuda):
    log.flush()
    os.fsync(log.fileno())
    checkpoint = out / f"checkpoint-{step:04d}-{attempt}.pt"
    committed_step = step * BATCH
    with atomic_file(checkpoint) as stream:
        torch.save({"run": identity, "step": step, "next_cursor": committed_step, "initial": initial,
                    "modules": modules, "state": {name: p.detach().cpu() for name, p in parameters.items()},
                    "optimizer": optimizer.state_dict(), "rng": capture_rng(cuda)}, stream)
    log_ref = {"file": Path(log.name).name, "bytes": log.tell(), "sha256": log_hash.hexdigest(),
               "start_step": start + 1, "end_step": step}
    progress = {"run": identity, "step": step, "next_cursor": committed_step, "checkpoint": artifact(checkpoint),
                "logs": [*committed_logs, log_ref], "committed_utc": now(), "attempt": attempt}
    write_json(out / f"commit-{step:04d}-{attempt}.json", progress)
    write_json(out / "progress.json", progress)
    return progress


def committed_records(out, refs, order, end_step):
    expected = 1
    for ref in refs:
        require(Path(ref["file"]).name == ref["file"] and ref["start_step"] == expected,
                "Committed logs are outside the run or are discontinuous")
        verify_log(out, ref)
        with (out / ref["file"]).open("rb") as stream:
            records = stream.read(ref["bytes"]).splitlines()
        for raw in records:
            record = json.loads(raw)
            start = (expected - 1) * BATCH
            require(record["step"] == expected and record["lr"] == frozen.learning_rate(expected - 1)
                    and [x["slot"] for x in record["samples"]] == order[start:start + BATCH],
                    f"Committed training log differs at step {expected}")
            yield record
            expected += 1
        require(ref["end_step"] == expected - 1, "Log reference step differs")
    require(expected == end_step + 1, "Committed logs end at an unexpected step")


def load_progress(out, identity, initial, modules, parameters, optimizer, order, cuda, *, interval=INTERVAL):
    progress = read_json(out / "progress.json")
    step = progress["step"]
    require(progress["run"] == identity and 1 <= step <= identity["target_step"]
            and (step % interval == 0 or step == identity["target_step"])
            and progress["next_cursor"] == step * BATCH, "Resume identity, step or cursor differs")
    for _ in committed_records(out, progress["logs"], order, step):
        pass
    checkpoint = verify_artifact(out, progress["checkpoint"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require((saved["run"], saved["step"], saved["next_cursor"], saved["initial"], saved["modules"])
            == (identity, step, step * BATCH, initial, modules), "Checkpoint contents do not match the run")
    load_adapter(parameters, saved["state"])
    optimizer.load_state_dict(saved["optimizer"])
    restore_rng(saved["rng"], cuda)
    return progress
