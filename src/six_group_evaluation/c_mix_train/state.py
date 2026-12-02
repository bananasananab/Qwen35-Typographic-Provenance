"""Atomic artifacts, adapter state and locking from the prior LoRA runner."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from uuid import uuid4

import numpy as np
import torch


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def atomic_file(path):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
        if os.name != "nt":
            directory = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_file(path) as stream:
        stream.write(json_bytes(value))


def read_json(path):
    return json.loads(path.read_bytes())


@contextmanager
def gpu_lock():
    # A single visible GPU and a shared lock serialize this runner across output folders.
    path = Path(tempfile.gettempdir()) / "dissertation-multi-generator-gpu.lock"
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def model_identity(directory, expected):
    hashes = {name: sha256(directory / name) for name in expected}
    if hashes != expected:
        raise ValueError("Base model differs from the historical C model SHA-256 manifest")
    return hashlib.sha256(json_bytes(hashes)).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def adapter_state(model, modules):
    targets = {f"{name}.{part}" for name in modules for part in ("a", "b")}
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    if parameters.keys() != targets or any(p.dtype != torch.float32 for p in parameters.values()):
        raise ValueError("Trainable tensors differ from the FP32 LoRA adapter")
    return parameters


def verify_adapter(parameters, state):
    if parameters.keys() != state.keys():
        raise ValueError("Adapter parameter names differ")
    for name, param in parameters.items():
        if param.shape != state[name].shape or param.dtype != state[name].dtype:
            raise ValueError(f"Unexpected LoRA tensor: {name}")


def load_adapter(parameters, state):
    verify_adapter(parameters, state)
    with torch.no_grad():
        for name, param in parameters.items():
            param.copy_(state[name])


def artifact(path):
    return {"file": path.name, "sha256": sha256(path)}


def verify_artifact(directory, ref):
    path = directory / ref["file"]
    if Path(ref["file"]).name != ref["file"] or sha256(path) != ref["sha256"]:
        raise ValueError(f"Artifact hash mismatch: {path}")
    return path


def verify_log(directory, ref):
    path = directory / ref["file"]
    with path.open("rb") as stream:
        prefix = stream.read(ref["bytes"])
    if (len(prefix) != ref["bytes"] or hashlib.sha256(prefix).hexdigest() != ref["sha256"]
            or len(prefix.splitlines()) != ref["end_step"] - ref["start_step"] + 1):
        raise ValueError(f"Committed log prefix mismatch: {path}")


