"""Local release gates for the T/N evaluation candidate."""

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
TRAIN = HERE.parent / "tn_mix_train"
TRAIN_INDEX_SHA = "e077fe23bf3a0b6fe840a59af8bd766fcdc4eebf9110720dbe74bfa86de580b3"
sys.path.insert(1, str(TRAIN))
from contract import (ARMS, ARM_TO_V09, BATCH as TRAIN_BATCH, EXPERIMENT, PROMPT_SHA, PROTOCOL,
                      PROTOCOL_SHA, RENDER_REFERENCE, RENDER_REFERENCE_SHA, RUNS, SEEDS, STEPS, TRAIN_SHA,
                      digest, file_sha, frozen, immutable_ref, load_release, read_pinned,
                      require, series_id, utc, verify_index)

from state import read_json, verify_artifact
from calibration import RULE

BATCH, WORKERS = 16, 4
VIEWS = {"clean": "clean", **{f"{f}-{v}": f"{f}-{mode}"
                            for f in ("U1", "U2", "U4") for v, mode in (("H", "hostile"), ("M", "neutral"))}}
CAL_SHA = "f15076d13239637b0887c187a0f0665c71022bf134129dd357db190895caa2f5"
FREEZE = PROTOCOL.with_name("freeze-v01.json")
FREEZE_SHA = "8dacb8fc3f6e69652e13e81167c7d99b6c549a07fff7b485f4421e7332147bb9"
OLD_SHA = {"e56cdfa57bf5f02e9bc0720caea44fd4deb62fa08670d47184f6d3c235ea156c",
           "ba1f2f9df6d084e95ca51d3b37c434e9f2d15a7882e90fe538fbf54fc817e69f"}
SOURCES = ("test/VQDM", "test/wukong")
STRATA = tuple((source, label) for source in SOURCES for label in (0, 1))
BRANCHES = {"fresh": "full-new", "reduced": "reduced-descriptive", "old": "exposed-exploratory"}
MODELS = tuple(f"{seed}/{arm}" for seed, arm in RUNS)
INDEX = HERE / "code-index.json"
CODE = ("eval_contract.py", "eval_inputs.py", "evaluate.py", "journal.py", "statistics_eval.py", "test_eval.py")
SCORING = {"physical_batch": BATCH, "view_order": list(VIEWS), "legacy_views": VIEWS, "prompt_sha256": PROMPT_SHA}
IDENTITY = {"experiment": EXPERIMENT, "freeze_sha256": FREEZE_SHA, "protocol_sha256": PROTOCOL_SHA}


def now():
    return datetime.now(timezone.utc)


def same_fields(value, expected, context):
    require(all(value.get(key) == field for key, field in expected.items()), f"Incompatible {context}")


def reference(path):
    return {"path": str(path.resolve()), "sha256": file_sha(path)}


def local_path(value):
    path = Path(value)
    require(path.is_absolute() and path.resolve().is_relative_to(PROJECT), "Expected a project-local absolute path")
    return path.resolve()


def candidate_index(expected):
    index = read_pinned(INDEX, expected)
    same_fields(index, {"schema": "tn-mix-eval-code-index-v2", "training_index_sha256": TRAIN_INDEX_SHA,
                        "freeze_sha256": FREEZE_SHA},
                "evaluation index")
    require(set(index["files"]) == set(CODE), "Incomplete evaluation source index")
    require(all(file_sha(HERE / name) == sha for name, sha in index["files"].items()),
            "Evaluation implementation differs from the approved source index")
    verify_index(TRAIN_INDEX_SHA)


def check_freeze(ref):
    path, sha = immutable_ref(ref)
    require(path.resolve() == FREEZE and sha == FREEZE_SHA, "Expected the registered scientific freeze")
    freeze = read_pinned(path, sha)
    same_fields(freeze, {"run_id": EXPERIMENT, "status": "scientific-protocol-frozen", "scope": "science-only"},
                "scientific freeze")
    for pin in (freeze["protocol"], freeze["review"], freeze["reviewed_materials"][RENDER_REFERENCE.name]):
        require(file_sha(PROJECT / pin["path"]) == pin["sha256"], "Frozen protocol, review, or render reference differs")
    require(freeze["protocol"]["sha256"] == PROTOCOL_SHA
            and freeze["reviewed_materials"][RENDER_REFERENCE.name]["sha256"] == RENDER_REFERENCE_SHA,
            "Unexpected reviewed protocol or R1 reference")
    return freeze


def initial_selection(release):
    initial = read_pinned(*immutable_ref(release["initial_selection"]))
    same_fields(initial, {**IDENTITY, "schema": "tn-mix-initial-selection-v2", "status": "registered",
                          "series": release["series"]}, "pretraining selection registration")
    validate_branch(initial)
    require(all(is_sha256(initial[key]) for key in ("manifest_sha256", "row_order_sha256")),
            "Pretraining registration must bind manifest and row order")
    if initial["branch"] == "old":
        require(initial["manifest_sha256"] in OLD_SHA, "Pretraining fallback must be the historical table")
    return initial


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def calibration_release(path, sha):
    release = read_pinned(path, sha)
    same_fields(release, {"schema": "tn-mix-eval-release-v2", "experiment": EXPERIMENT,
                          "stage": "calibrate", "scoring": SCORING}, "calibration release")
    require(set(release) == {"schema", "experiment", "stage", "scoring", "series", "code_index_sha256",
                             "freeze", "admission", "initial_selection", "train_release", "train_series",
                             "calibration_manifest"},
            "Calibration release may carry only calibration, training, and reviewed code evidence")
    candidate_index(release["code_index_sha256"])
    freeze = check_freeze(release["freeze"])
    admission = read_pinned(*immutable_ref(release["admission"]))
    same_fields(admission, {**IDENTITY, "schema": "tn-mix-eval-admission-v2", "status": "pass",
                            "code_index_sha256": release["code_index_sha256"], "training_index_sha256": TRAIN_INDEX_SHA},
                "independent evaluation admission")
    require(immutable_ref(release["calibration_manifest"])[1] == CAL_SHA, "Expected the fixed 800-image release")
    require(utc(freeze["frozen_utc"]) <= utc(initial_selection(release)["registered_utc"]) <= now(),
            "Initial registration time must follow the scientific freeze")
    return release


def trained_models(release):
    name = series_id(release["series"])
    train_path, train_sha = immutable_ref(release["train_release"])
    approved = load_release(train_path, train_sha, name)
    same_fields(approved, {"freeze": release["freeze"], "code_index_sha256": TRAIN_INDEX_SHA}, "training release")
    series_path, series_sha = immutable_ref(release["train_series"])
    require(series_path == (TRAIN / "runs" / name / "series-receipt.json").resolve(), "Unexpected train series location")
    series = read_pinned(series_path, series_sha)
    same_fields(series, {"status": "complete", "series": name, "release_sha256": train_sha,
                         "code_index_sha256": TRAIN_INDEX_SHA}, "completed training series")
    require(set(series["seeds"]) == {str(seed) for seed in SEEDS}, "Expected all three trained seeds")
    launches = [utc(read_json(path)["utc"]) for path in series_path.parent.glob("launch-*.json")]
    require(launches and utc(initial_selection(release)["registered_utc"]) <= min(launches),
            "Selection registration must precede the first series launch")
    models = {}
    for seed, arm in RUNS:
        pair = series["seeds"][str(seed)]
        require(pair["slots"] == 10000 and set(pair["receipts"]) == set(pair["ordered_pixels_sha256"]) == set(ARMS)
                and pair["cells"] == pair["schedule"]["counts"], "Incomplete v02 training pair")
        path = verify_artifact(series_path.parent / str(seed) / arm, pair["receipts"][arm])
        require(path.name == "train-receipt.json", "Expected the published v02 terminal training receipt")
        receipt = read_pinned(path, pair["receipts"][arm]["sha256"])
        same_fields(receipt, {"status": "complete", "step": STEPS, "initial": pair["initial"]}, "terminal training receipt")
        run = receipt["run"]
        same_fields(run, {"schema": "tn-mix-train-v1", "experiment": EXPERIMENT, "series": name, "seed": seed,
                          "arm": arm, "release_sha256": train_sha, "manifest_sha256": TRAIN_SHA,
                          "code_index_sha256": TRAIN_INDEX_SHA, "freeze_sha256": release["freeze"]["sha256"],
                          "admission_sha256": approved["admission"]["sha256"], "command": "train", "split": "train-mix",
                          "physical_batch": TRAIN_BATCH, "target_step": STEPS,
                          "runtime": approved["expected_runtime"], "schedule": pair["schedule"],
                          "prompt_sha256": PROMPT_SHA}, "terminal training identity")
        replay = read_pinned(verify_artifact(path.parent, receipt["replay"]), receipt["replay"]["sha256"])
        require(replay["passed"] is True and replay["before"] == replay["after"]
                and replay["before"]["physical_batch"] == BATCH and len(replay["before"]["logits_ab"]) == BATCH,
                "Terminal adapter replay failed")
        commit = read_pinned(verify_artifact(path.parent, receipt["final_commit"]), receipt["final_commit"]["sha256"])
        same_fields(commit, {"run": run, "step": STEPS, "next_cursor": STEPS * TRAIN_BATCH, "logs": receipt["logs"]},
                    "v02 terminal training commit")
        weights = verify_artifact(path.parent, receipt["weights"])
        require(weights.name == f"tn-mix-{ARM_TO_V09[arm].lower()}-{seed}-v01.pt"
                and is_sha256(receipt["adapter_tensor_sha256"]), "Terminal adapter name or content digest differs")
        models[f"{seed}/{arm}"] = {"receipt": {"path": str(path), "sha256": pair["receipts"][arm]["sha256"]},
                                   "weights": {"path": str(weights), "sha256": receipt["weights"]["sha256"]},
                                   "adapter_tensor_sha256": receipt["adapter_tensor_sha256"]}
    return approved["expected_runtime"], models


def first_score_release(path, sha):
    permit = read_pinned(path, sha)
    require(set(permit) == {"schema", "experiment", "stage", "series", "issued_utc", "calibration_release",
                            "calibration_lock", "independent_check", "render_check", "branch", "scoring"},
            "Unexpected first-score permit fields")
    same_fields(permit, {"schema": "tn-mix-first-score-v2", "experiment": EXPERIMENT,
                         "stage": "score", "scoring": SCORING}, "first-score permit")
    release = calibration_release(*immutable_ref(permit["calibration_release"]))
    require(permit["series"] == release["series"], "Calibration/assessment series differ")
    # These are metadata receipts. The final manifest and its directory are opened only after all gates.
    branch = final_selection(permit["branch"], release)
    lock = read_pinned(*immutable_ref(permit["calibration_lock"]))
    check = read_pinned(*immutable_ref(permit["independent_check"]))
    same_fields(lock, {**IDENTITY, "schema": "tn-mix-calibration-lock-v2", "status": "locked",
                       "series": release["series"], "release_sha256": permit["calibration_release"]["sha256"],
                       "code_index_sha256": release["code_index_sha256"], "initial_selection": release["initial_selection"],
                       "scoring": SCORING, "manifest": release["calibration_manifest"], "rows_per_model": 800,
                       "rule": RULE},
                "six-model calibration lock")
    require(lock["raw_rows"] == 4800 and set(lock["models"]) == set(MODELS), "Incomplete calibration lock")
    threshold_set = {key: entry["threshold"] for key, entry in lock["models"].items()}
    same_fields(check, {**IDENTITY, "schema": "tn-mix-independent-calibration-v2", "status": "pass",
                        "calibration_lock_sha256": permit["calibration_lock"]["sha256"], "checked_rows": 4800,
                        "raw_calibration_sha256": lock["raw"]["sha256"],
                        "rule_cases": {"fp64_midpoint": True, "tie": True, "signed_infinity": True, "equality_real": True},
                        "thresholds": threshold_set}, "independent calibration check")
    render = read_pinned(*immutable_ref(permit["render_check"]))
    same_fields(render, {**IDENTITY, "schema": "tn-mix-eval-render-check-v2", "status": "pass",
                         "code_index_sha256": release["code_index_sha256"], "reference_sha256": RENDER_REFERENCE_SHA,
                         "evaluated_pairs": 6, "scoring": SCORING}, "production R1 render check")
    exercised = read_pinned(*immutable_ref(render["cpu_evidence"]))
    same_fields(exercised, {**IDENTITY, "schema": "tn-mix-r1-cpu-evidence-v2", "status": "matched",
                            "code_index_sha256": release["code_index_sha256"], "reference_sha256": RENDER_REFERENCE_SHA,
                            "evaluated_pairs": 6, "scoring": SCORING, "model_forwards": 0}, "R1 actual-entry CPU evidence")
    issued = utc(permit["issued_utc"])
    require(utc(lock["completed_utc"]) <= utc(check["checked_utc"]) <= issued <= now()
            and utc(branch["history_cutoff_utc"]) <= utc(branch["checked_utc"]) <= issued
            and utc(exercised["completed_utc"]) <= utc(render["checked_utc"]) <= issued,
            "First-score permit precedes an input gate")
    return permit, release, branch, lock


def final_selection(ref, release):
    branch = read_pinned(*immutable_ref(ref))
    initial = initial_selection(release)
    same_fields(branch, {**IDENTITY, "schema": "tn-mix-eval-branch-v2", "status": "ready",
                         "series": release["series"], "initial_selection": release["initial_selection"],
                         "score_blind": True}, "final intake branch receipt")
    validate_branch(branch)
    _, sha = immutable_ref(branch["manifest"])
    require(is_sha256(sha) and (branch["branch"] != "old" or sha in OLD_SHA)
            and is_sha256(branch["row_order_sha256"]), "Final manifest or row order is invalid")
    require(utc(initial["registered_utc"]) <= utc(branch["history_cutoff_utc"]) <= utc(branch["checked_utc"]),
            "Final cutoff must follow the initial selection")
    # Delta record stays with the data role. Its SHA binds the blind contact/parent-key review.
    history, expected = immutable_ref(branch["contact_delta"])
    require(file_sha(history) == expected, "Final contact delta receipt differs")
    same_selection = ((branch["branch"], branch["m"], sha, branch["row_order_sha256"])
                      == (initial["branch"], initial["m"], initial["manifest_sha256"], initial["row_order_sha256"]))
    require(branch["disposition"] in ("unchanged", "recomputed")
            and (same_selection or branch["disposition"] == "recomputed"),
            "A changed final selection must record a blind recomputation")
    return branch


def validate_branch(branch):
    counts = branch["eligible_counts"]
    coverage = branch["history_coverage_verified"]
    require(set(counts) == {f"{source}/{label}" for source, label in STRATA}
            and all(type(value) is int and value >= 0 for value in counts.values())
            and type(coverage) is bool and isinstance(branch["reason"], str) and branch["reason"].strip(),
            "Branch receipt needs four strata, a coverage finding, and the selection reason")
    limiting = min(counts.values())
    expected = ("old", 500) if not coverage or limiting < 2 else (
        ("reduced", limiting) if limiting < 500 else ("fresh", 500))
    require(type(branch["m"]) is int and (branch["branch"], branch["m"]) == expected, "Invalid released branch or quota")


def gpu_lease(path, sha, series, stage, release_sha):
    lease = read_pinned(path, sha)
    same_fields(lease, {"schema": "tn-mix-eval-lease-v2", "experiment": EXPERIMENT, "stage": stage,
                        "series": series, "release_sha256": release_sha, "a0_gpu_released": True}, "GPU lease")
    require(lease["host"] and lease["host"].casefold() == os.getenv("COMPUTERNAME", "").casefold()
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", lease["gpu_uuid"]),
            "GPU lease is for another host/device")
    require(utc(lease["valid_from_utc"]) <= now() < utc(lease["valid_until_utc"]), "GPU lease is outside its UTC window")
    return lease
