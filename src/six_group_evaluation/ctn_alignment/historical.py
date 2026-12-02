"""Import the shared six-group scoring utilities from repository-local modules."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SIX_GROUP = HERE.parent
REPO_ROOT = SIX_GROUP.parent.parent
EVAL = SIX_GROUP / "tn_mix_eval"
TRAIN = SIX_GROUP / "tn_mix_train"
BASE = SIX_GROUP / "c_mix_train"
CORE_DIR = REPO_ROOT / "src" / "core"

for _p in (HERE, EVAL, TRAIN, BASE, CORE_DIR):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.append(_s)

import eval_contract
import eval_inputs
import journal

from checkpoint import adapter_digest
from contract import KEYS, SEEDS, STEPS, digest, file_sha, frozen, read_pinned, require
from images import Images, load_manifest
from state import gpu_lock, json_bytes, load_adapter, read_json, seed_all
from train_inputs import configure_worker, processor_batch

BATCH = eval_contract.BATCH
CORE = eval_contract.VIEWS
FAMILIES = ("U1", "U2", "U4")
CONTROLS = {f"{f}-{v}": f"{f}-{kind}" for f in FAMILIES
            for v, kind in (("I", "assert-correct"), ("O", "covered"))}
VIEWS = {**CORE, **CONTROLS}
MODELS = tuple(f"{seed}/{arm}" for seed in SEEDS for arm in ("C", "T", "N", "C-mix", "T-mix", "N-mix"))
FORMATS = {"C": "legacy", "T": "legacy", "N": "legacy", "C-mix": "c-mix", "T-mix": "tn-mix", "N-mix": "tn-mix"}
