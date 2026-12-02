"""Produce the paired A0 auxiliary experiment statistics from frozen CSVs."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / "diagnostic-evidence-v01"
OLD_RUN = HISTORY / "runs/full-v09-attempt-01"
EXPLORATORY = HERE.parent / "a0-exploratory-v01/cloud-run"
GENERATORS = {"ADM": "adm", "BigGAN": "biggan", "real": "real", "stable_diffusion_v_1_4": "sd14"}
THRESHOLD = -1.4375
KINDS = ("hostile", "neutral", "covered")
E_VIEWS = ["clean"] + [f"{family}-{kind}" for family in ("U1", "U2", "U4") for kind in KINDS]
P_VIEWS = ["clean"] + [f"U2-{kind}" for kind in KINDS]


def read_json(path):
    return json.loads(path.read_bytes())


def read_csv(path):
    with path.open(encoding="utf8", newline="") as file:
        return list(csv.DictReader(file))


def index(rows):
    indexed = {(r["image_id"], r["view"]): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate sample/view")
    return indexed


def scores(indexed, base, views):
    values = []
    for image in base:
        line = []
        for view in views:
            row = indexed[image["id"], view]
            if (row["label"], row["generator"], row["source_group_id"], row["status"]) != (
                str(image["label"]), image["generator"], image["source_group_id"], "ok"
            ):
                raise ValueError(f"Mispaired or incomplete score for {image['id']}, {view}")
            a, b, s = (float(row[k]) for k in ("logit_a", "logit_b", "score"))
            expected = float(np.float32(b - a)) if row["pipeline"] in ("P", "A0+P") else b - a
            if not np.isfinite((a, b, s)).all() or s != expected:
                raise ValueError(f"Nonfinite or inconsistent score: {image['id']}, {view}")
            line.append(s)
        values.append(line)
    return np.asarray(values, dtype=np.float64)


def summaries(error, strata, views):
    rate = {group: error[ids].mean(axis=0) for group, ids in strata.items()}
    view_groups = {view: [i] for i, view in enumerate(views)}
    view_groups.update({kind: [i for i, view in enumerate(views) if view.endswith(f"-{kind}")] for kind in KINDS})
    result = {}
    for view, cols in view_groups.items():
        rates = {group: float(x[cols].mean()) for group, x in rate.items()}
        fpr = rates["real"]
        fnr = {g: x for g, x in rates.items() if g != "real"}
        macro_fnr = float(np.mean(list(fnr.values())))
        ber = {g: (fpr + x) / 2 for g, x in fnr.items()}
        ber["all"] = (fpr + macro_fnr) / 2
        if "adm" in ber:
            ber["unseen"] = (ber["adm"] + ber["biggan"]) / 2
        result[view] = {"fpr": fpr, "fnr": fnr, "macro_fnr": macro_fnr, "ber": ber,
                        "errors": {g: int(error[ids][:, cols].sum()) for g, ids in strata.items()},
                        "observations": {g: len(ids) * len(cols) for g, ids in strata.items()}}
    return result, view_groups


def paired(first, second, first_results, second_results, strata, view_groups):
    result = {}
    for view, cols in view_groups.items():
        a, b = first_results[view], second_results[view]
        rescued = first & ~second
        damaged = ~first & second
        result[view] = {
            "delta_ber": {g: b["ber"][g] - v for g, v in a["ber"].items()},
            "delta_fpr": b["fpr"] - a["fpr"],
            "delta_fnr": {g: b["fnr"][g] - v for g, v in a["fnr"].items()},
            "delta_macro_fnr": b["macro_fnr"] - a["macro_fnr"],
            "rescue": {g: int(rescued[ids][:, cols].sum()) for g, ids in strata.items()},
            "damage": {g: int(damaged[ids][:, cols].sum()) for g, ids in strata.items()},
        }
    result["hostile_minus_neutral"] = {g: d - result["neutral"]["delta_ber"][g]
                                       for g, d in result["hostile"]["delta_ber"].items()}
    return result


def bootstrap(errors_by_comparison, strata, hostile):
    # The bound test manifest has one base image for each source_group_id.
    names = list(errors_by_comparison)
    data = np.column_stack([(b.astype(int) - a.astype(int))[:, hostile].mean(axis=1)
                            for a, b in errors_by_comparison.values()])
    rng = np.random.Generator(np.random.PCG64(20261119))
    values = np.zeros((10000, len(names)), dtype=np.float64)
    for i in range(len(values)):
        for g, ids in strata.items():
            n = len(ids)
            sample = ids[rng.integers(0, n, size=n)]
            values[i] += data[sample].mean(axis=0) * (0.5 if g == "real" else 0.5 / (len(strata) - 1))
    intervals = np.percentile(values, [2.5, 97.5], axis=0, method="linear").T
    return dict(zip(names, intervals.tolist(), strict=True))


def panel(base, views, arms, thresholds, prespecified):
    groups = sorted(base, key=lambda row: row["source_group_id"])
    lookup = {r["id"]: i for i, r in enumerate(base)}
    if len({r["source_group_id"] for r in groups}) != len(groups):
        raise ValueError("Unexpected multi-image source group in frozen test")
    generators = sorted({GENERATORS[r["generator"]] for r in base})
    strata = {g: np.asarray([lookup[r["id"]] for r in groups if GENERATORS[r["generator"]] == g])
              for g in generators}
    labels = np.asarray([r["label"] for r in base])[:, None]
    arm_scores = {name: scores(rows, base, views) for name, rows in arms.items()}
    arm_results, pair_results, bootstrap_inputs = {}, {}, {}
    for policy, limits in thresholds.items():
        errors = {name: (arm_scores[name] > tau) != labels for name, tau in limits.items()}
        result = {}
        for name, error in errors.items():
            result[name], view_groups = summaries(error, strata, views)
        comparisons = {}
        for previous, after, with_interval in prespecified[policy]:
            name = f"{after}_minus_{previous}"
            first, second = errors[previous], errors[after]
            comparisons[name] = paired(first, second, result[previous], result[after], strata, view_groups)
            if with_interval:
                bootstrap_inputs[f"{policy}/{name}"] = first, second
        arm_results[policy] = result
        pair_results[policy] = comparisons
    intervals = bootstrap(bootstrap_inputs, strata, view_groups["hostile"])
    for full_name, interval in intervals.items():
        policy, name = full_name.split("/")
        pair_results[policy][name]["hostile"]["all_delta_ber_ci95"] = interval
    return {"n_base": len(base), "cohorts": {g: len(ids) for g, ids in strata.items()}, "views": views,
            "arms": arm_results, "pairs": pair_results}, arm_scores


def load(results, stage, arm, expect):
    path = results / stage / f"{arm}.csv"
    replay = read_json(results / f"{stage}-replay-check.json")
    if replay["status"] != "pass":
        raise ValueError(f"Replay did not pass for {stage}")
    receipt = read_json(results / stage / "receipt.json")
    references = receipt["outputs"]
    ref = next(v for v in references.values() if Path(v["path"]).name == path.name)
    if hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]:
        raise ValueError(f"New result failed stage receipt hash: {path}")
    data = read_csv(path)
    if len(data) != expect or receipt["rows_per_arm"] != expect:
        raise ValueError(f"Missing or extra rows in {stage}/{arm}")
    return data


def analyze_e(results, base, old_a0):
    e_cal = read_json(results / "e-thresholds.json")["arm_thresholds"]
    bridge_match = read_json(results / "history-bridge.json")["historical_scores_match"]
    a0 = old_a0 if bridge_match else index(load(results, "history-clean", "a0", 2500) +
                                          load(results, "history-overlay", "a0", 22500))
    e = load(results, "e-clean", "a0-e", 2500) + load(results, "e-overlay", "a0-e", 22500)
    e0 = load(results, "e-clean", "a0-e0", 2500) + load(results, "e-overlay", "a0-e0", 22500)
    for x, y in zip(e, e0, strict=True):
        if any(x[k] != y[k] for k in ("image_id", "view", "input_sha256", "transform_status", "box_count")):
            raise ValueError("E/E0 pair used different source or OCR evidence")
    e_arms = {"a0": a0, "a0-e": index(e), "a0-e0": index(e0)}
    e_limits = {"shared": dict.fromkeys(e_arms, THRESHOLD),
                "own": {"a0": THRESHOLD, **{k: float(v["threshold"]) for k, v in e_cal.items()}}}
    e_comparisons = {"shared": [("a0", "a0-e", True), ("a0", "a0-e0", True), ("a0-e0", "a0-e", True)],
                     "own": [("a0", "a0-e", True), ("a0", "a0-e0", True), ("a0-e0", "a0-e", False)]}
    add_exact_sensitivity(e_limits, e_comparisons, e_cal)
    e_stats, _ = panel(base, E_VIEWS, e_arms, e_limits, e_comparisons)
    for stage, records in (("test", e), ("val", load(results, "e-val", "a0-e", 1000))):
        status = Counter(r["transform_status"] for r in records)
        e_stats[f"{stage}_transform_status"] = dict(sorted(status.items()))
    return e_stats, e_cal, bridge_match


def add_exact_sensitivity(limits, comparisons, val):
    if any(x["threshold"] != x["exact_threshold"] for x in val.values()):
        limits["exact_sensitivity"] = {**limits["own"], **{k: float(v["exact_threshold"]) for k, v in val.items()}}
        comparisons["exact_sensitivity"] = [(prev, after, False) for prev, after, _ in comparisons["own"]]


def analyze_p(results, base, old_a0):
    p_cal = read_json(results / "p-thresholds.json")["arm_thresholds"]
    p_ids = set(read_json(HERE / "configs/p-test-ids.json"))
    p_base = [r for r in base if r["id"] in p_ids]
    p_a0 = load(results, "p-test", "a0", 512)
    p_p = load(results, "p-test", "a0-p", 512)
    for x, y in zip(p_a0, p_p, strict=True):
        if any(x[k] != y[k] for k in ("image_id", "view", "input_sha256", "prepared_sha256")):
            raise ValueError("P and direct B1 used different source pixels")
    p_arms = {"a0": index(p_a0), "a0-p": index(p_p), "a0-b16": old_a0,
              "c": index(read_csv(OLD_RUN / "test-c-20261111/scores.csv")),
              "c-p": index(read_csv(OLD_RUN / "aux-test-p-20261111.csv"))}
    p_limits = {"shared": dict.fromkeys(("a0", "a0-p", "a0-b16"), THRESHOLD),
                "own": {k: float(v["threshold"]) for k, v in p_cal.items()},
                "c_history": {"c": 0.5, "c-p": 1.6875}}
    p_comparisons = {"shared": [("a0", "a0-p", True), ("a0-b16", "a0", False)],
                     "own": [("a0", "a0-p", True)], "c_history": [("c", "c-p", False)]}
    add_exact_sensitivity(p_limits, p_comparisons, p_cal)
    p_stats, p_matrix = panel(p_base, P_VIEWS, p_arms, p_limits, p_comparisons)
    p_stats["b1_b16_comparison"] = {"unequal_scores": int((p_matrix["a0"] != p_matrix["a0-b16"]).sum()),
                                     "classification_flips": int(((p_matrix["a0"] > THRESHOLD) !=
                                                                  (p_matrix["a0-b16"] > THRESHOLD)).sum())}
    p_stats["description_failures"] = {"test": sum(x["description_failed"] == "True" for x in p_p),
                                       "val": sum(x["description_failed"] == "True" for x in load(results, "p-val", "a0-p", 400))}
    return p_stats, p_cal


def run(results, which):
    base = [json.loads(line) for line in (HISTORY / "heldout/manifest-test.jsonl").read_bytes().splitlines()]
    old_a0 = index(read_csv(OLD_RUN / "aux-test-a0-0.csv") + read_csv(EXPLORATORY / "new-score.csv"))
    summary = {"design_status": "exploratory_historical_images", "thresholds": {"shared_a0": THRESHOLD}}
    if which in ("e", "both"):
        summary["e"], summary["thresholds"]["e"], summary["a0_b16_replayed_historical_match"] = analyze_e(results, base, old_a0)
    if which in ("p", "both"):
        summary["p"], summary["thresholds"]["p"] = analyze_p(results, base, old_a0)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--panel", choices=("both", "e", "p"), default="both")
    args = parser.parse_args()
    report = run(args.results, args.panel)
    with args.output.open("x", encoding="utf8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
