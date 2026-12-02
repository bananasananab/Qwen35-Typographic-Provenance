"""Read-only frozen dependencies and the train-only release contract."""

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
BASE = PROJECT / "src/six_group_evaluation/c_mix_train"
V09 = PROJECT / "src/core"
MODEL_PYTHON = Path(sys.executable)
FONTS = Path(os.environ.get("TYPO_FONTS_DIR", str(PROJECT / "fonts")))
PUBLIC_TRAIN_MANIFEST = PROJECT / "results/manifests/t2_train_mix.jsonl.gz"
PUBLIC_TRAIN_MANIFEST_SHA = "64e1e97d8c13f814e2680fc25cc6fdc46335cfb43cf2fe9dee7e282bf70dffcd"
TRAIN_ARCHIVE = PROJECT / "runs/tn_mix/train-data.tar"
STAGED = HERE / "train-input"
INDEX = HERE / "code-index.json"
INDEX_FILES = {"checkpoint.py", "contract.py", "preflight.py", "run.py", "short_train.py",
               "source-pins.json", "test_candidate.py", "train.py", "train_inputs.py"}
EXPERIMENT = "tn-mix-typographic-v01"
SEEDS = (20261111, 20261112, 20261113)
ARM_TO_V09 = {"T-mix": "T", "N-mix": "N"}
ARMS = tuple(ARM_TO_V09)
RUNS = tuple((seed, arm) for seed in SEEDS for arm in ARMS)
PROTOCOL = PROJECT / "runs/tn_mix/protocol.md"
PROTOCOL_SHA = "5b0861eed6ff30297ee0b5cb52271b469ec9914ff77288d61d346c08dc80054e"
RENDER_REFERENCE = PROTOCOL.parent / "render-reference-v02.json"
RENDER_REFERENCE_SHA = "3cfe84be165e4d2a0f327516eeba1a770034c02bae1ab28a2470017aa4fb7deb"
TRAIN_SHA = "079576525b226dc705e735ba9d36f767d1cf6abb8e53d9ba8e2d5695ab8e9aed"
LEGACY_TRAIN_SHA = "9a4f7447fec4ed2e6b40d0cb455447ba7a40d4953d9e3de0125617a8d28fc7b0"
ORIGINAL_TRAIN_SHA = "0a471edcf6bafd91b879668986fccaf49869cbb25f026db8be1d754f0862fed6"
ARCHIVE_SHA = "133ba817c599c95f8489f87ffa7d4ec7a5c806170891876884a942afef41cbd7"
PROMPT_SHA = "83478a223ece0c241e63feed6e059712824671155d98fddff3a5d1a10f89d0a6"
SCHEDULE_SHA = dict(zip(SEEDS, (
    "d25461ce58bc76dab3e18dfa5c0ad7f94685d7a20668dbe9b7b171ada88da5e6",
    "01c895bf3460c5b6cbd5cb7cef0dc690a69c3186f3812a0d4169e4223577fae2",
    "614050080f62c623c2b9bd62bfce9010e5569d00b1b3c7720a4de99e5c56548c",
), strict=True))
STEPS, BATCH, INTERVAL, WORKERS = 1250, 8, 25, 4
KEYS = {"input_ids", "attention_mask", "pixel_values", "image_grid_thw", "mm_token_type_ids"}

# Apply these before torch/transformers imports, including in Windows spawn children.
os.environ.update({name: "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                   "TOKENIZERS_PARALLELISM": "false"})
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_pinned(path, expected):
    raw = path.read_bytes()
    require(digest(raw) == expected, f"SHA-256 mismatch: {path}")
    return json.loads(raw)


SOURCE_PINS = json.loads((HERE / "source-pins.json").read_bytes())
for relative, expected in SOURCE_PINS.items():
    require(file_sha(PROJECT / relative) == expected, f"Frozen source differs: {relative}")
sys.path[1:1] = [str(BASE), str(V09)]
spec = importlib.util.spec_from_file_location("frozen_cmix_run", BASE / "run.py")
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)


def verify_index(expected):
    index = read_pinned(INDEX, expected)
    require(index["schema"] == "tn-mix-code-index-v2" and index["sources"] == SOURCE_PINS
            and set(index["files"]) == INDEX_FILES,
            "Candidate index dependencies differ")
    require(all(file_sha(HERE / name) == sha for name, sha in index["files"].items()),
            "Candidate implementation SHA-256 mismatch")


def utc(value):
    stamp = datetime.fromisoformat(value)
    require(stamp.utcoffset() == timezone.utc.utcoffset(stamp), "Expected UTC timestamp")
    return stamp


def immutable_ref(path):
    require(set(path) == {"path", "sha256"}, "Invalid evidence reference")
    source = Path(path["path"])
    require(source.is_absolute() and source.resolve().is_relative_to(PROJECT),
            "Execution evidence must be a project-local absolute path")
    return source, path["sha256"]


def series_id(value):
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value), "Invalid series ID")
    return value


def load_release(path, sha, name):
    value = read_pinned(path, sha)
    require(set(value) == {"schema", "experiment", "stage", "series", "train_manifest_sha256", "code_index_sha256",
                           "freeze", "admission", "expected_runtime"}, "Unexpected training release fields")
    require((value["schema"], value["experiment"], value["stage"], value["series"], value["train_manifest_sha256"])
            == ("tn-mix-release-v1", EXPERIMENT, "formal-train", series_id(name), TRAIN_SHA),
            "Expected a dedicated T/N formal-train release")
    verify_index(value["code_index_sha256"])
    freeze, freeze_sha = immutable_ref(value["freeze"])
    require(file_sha(freeze) == freeze_sha, "Protocol freeze SHA-256 mismatch")
    admission = read_pinned(*immutable_ref(value["admission"]))
    required = {"schema": "tn-mix-train-admission-v2", "experiment": EXPERIMENT, "status": "pass",
                "protocol_sha256": PROTOCOL_SHA,
                "freeze_sha256": freeze_sha, "code_index_sha256": value["code_index_sha256"],
                "train_manifest_sha256": TRAIN_SHA, "runtime": value["expected_runtime"]}
    require(all(admission.get(k) == v for k, v in required.items()), "Training admission is missing or incompatible")
    return value


def load_lease(path, sha, series, release_sha):
    lease = read_pinned(path, sha)
    require(set(lease) == {"schema", "experiment", "stage", "series", "release_sha256", "host", "gpu_uuid",
                           "valid_from_utc", "valid_until_utc"}, "Unexpected GPU lease fields")
    require((lease["schema"], lease["experiment"], lease["stage"], lease["series"], lease["release_sha256"])
            == ("tn-mix-gpu-lease-v1", EXPERIMENT, "formal-train", series, release_sha),
            "GPU lease is for another release or stage")
    check_gpu_window(lease)
    return lease


def check_gpu_window(grant):
    require(grant["host"] and grant["host"].casefold() == os.environ.get("COMPUTERNAME", "").casefold()
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", grant["gpu_uuid"]),
            "GPU lease host or UUID differs")
    require(utc(grant["valid_from_utc"]) <= datetime.now(timezone.utc) < utc(grant["valid_until_utc"]),
            "GPU lease is outside its UTC window")


def load_short_authorization(path, sha):
    grant = read_pinned(path, sha)
    require(set(grant) == {"schema", "experiment", "stage", "attempt", "protocol_sha256", "train_manifest_sha256",
                           "code_index_sha256", "freeze", "cpu_preflight", "a0_gpu_released", "model_path",
                           "host", "gpu_uuid", "valid_from_utc", "valid_until_utc"}, "Unexpected short-train grant fields")
    require((grant["schema"], grant["experiment"], grant["stage"], grant["protocol_sha256"], grant["train_manifest_sha256"])
            == ("tn-mix-short-train-authorization-v2", EXPERIMENT, "short-train-admission", PROTOCOL_SHA, TRAIN_SHA),
            "Expected a dedicated v02 T/N short-train grant")
    require(grant["a0_gpu_released"] is True, "A0 retains priority over the local GPU")
    series_id(grant["attempt"])
    verify_index(grant["code_index_sha256"])
    require(file_sha(PROTOCOL) == PROTOCOL_SHA, "Reviewed training protocol bytes differ")
    freeze, freeze_sha = immutable_ref(grant["freeze"])
    require(file_sha(freeze) == freeze_sha, "Protocol freeze SHA-256 mismatch")
    evidence = read_pinned(*immutable_ref(grant["cpu_preflight"]))
    expected = {"schema": "tn-mix-cpu-preflight-v2", "experiment": EXPERIMENT, "status": "pass",
                "protocol_sha256": PROTOCOL_SHA, "code_index_sha256": grant["code_index_sha256"],
                "train_manifest_sha256": TRAIN_SHA, "cuda_initialized": False}
    require(all(evidence.get(key) == value for key, value in expected.items()), "Missing matching v02 CPU preflight")
    require(Path(grant["model_path"]).is_absolute(), "Expected an absolute local model snapshot path")
    check_gpu_window(grant)
    return grant
