"""Reconstruct decisions from raw A/B and estimate the frozen paired contrasts."""

import gzip
import json
import math
from itertools import product

from eval_contract import ARMS, BATCH, BRANCHES, SEEDS, SOURCES, STRATA, VIEWS, require, same_fields
from eval_inputs import sample_identity
from journal import decode_threshold
import numpy as np

ALL = "combined"
FAMILIES = ("U1", "U2", "U4")
METRICS = ("FPR", "FNR", "BER")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261123
CONTRAST_DENOMINATOR = 36  # Three seeds × three families × four strata.


def read_predictions(path, rows, stage, m):
    """Turn the canonical raw export into a complete model × view × stratum error array."""
    orders = {layer: {row["source_group_id"]: i for i, row in enumerate(sorted(
        (row for row in rows if (row["source_bucket"], row["label"]) == layer),
        key=lambda row: row["source_group_id"]))} for layer in STRATA}
    require(all(len(groups) == m for groups in orders.values()), "Bootstrap strata are incomplete")
    errors = np.empty((len(SEEDS), 2, len(VIEWS), 4, m), dtype=np.int8)
    decisions = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for (s, seed), (a, arm), (v, view) in product(enumerate(SEEDS), enumerate(ARMS), enumerate(VIEWS)):
            model = f"{seed}/{arm}"
            model_lock = stage["models"][model]
            threshold = decode_threshold(model_lock["threshold"])
            for pos, row in enumerate(rows):
                line = stream.readline()
                require(line, f"Incomplete raw export at {model}/{view}/{pos}")
                raw = json.loads(line)
                batch, offset = divmod(pos, BATCH)
                same_fields(raw, {**sample_identity(row), "model": model, "seed": seed, "arm": arm,
                                  "stage": "score", "split": "main-test", "branch": stage["branch"],
                                  "view": view, "family": "" if view == "clean" else view.split("-")[0],
                                  "legacy_view": VIEWS[view], "weights_sha256": model_lock["weights"]["sha256"],
                                  "calibration_lock_sha256": stage["calibration_lock"]["sha256"],
                                  "runtime_sha256": stage["runtime_sha256"], "manifest_sha256": stage["manifest"]["sha256"],
                                  "batch_index": batch, "batch_position": offset,
                                  "batch_size": min(BATCH, len(rows) - batch * BATCH)}, "raw prediction row")
                x, y = raw["logit_a"], raw["logit_b"]
                require(type(x) in (int, float) and type(y) in (int, float) and math.isfinite(x) and math.isfinite(y),
                        "Raw A/B must be finite")
                score = y - x
                pred = int(score > threshold)
                error = pred != row["label"]
                layer = row["source_bucket"], row["label"]
                errors[s, a, v, STRATA.index(layer), orders[layer][row["source_group_id"]]] = error
                decisions.append({"model": model, "view": view, "id": row["id"], "source_group_id": row["source_group_id"],
                                  "batch_index": batch, "batch_position": offset, "label": row["label"],
                                  "score": score, "threshold": model_lock["threshold"], "prediction": pred, "error": error})
        require(not stream.readline(), "Unexpected extra raw predictions")
    return errors, decisions


def rate_cell(real, fake):
    fp, fn = int(real.sum()), int(fake.sum())
    real_n, fake_n = real.size, fake.size
    fpr, fnr = fp / real_n, fn / fake_n
    positive = fake_n + fp - fn
    return {"FP": fp, "FN": fn, "real_n": real_n, "fake_n": fake_n, "predicted_generated_n": positive,
            "p_generated": positive / (real_n + fake_n), "FPR": fpr, "FNR": fnr, "BER": (fpr + fnr) / 2}


def matched_vectors(errors):
    """Store integer numerators so a zero contrast remains zero through cancellations."""
    both_views = np.stack((3 * errors[:, :, 0], errors[:, :, 1::2].sum(axis=2),
                           errors[:, :, 2::2].sum(axis=2)), axis=2)
    delta = both_views[:, :, 1] - both_views[:, :, 2]
    difference = delta[:, 1] - delta[:, 0]
    vectors = {}

    def add(name, layer, source=ALL):
        coefficients = np.zeros((3, 4, 1), dtype=np.int64)
        indices = range(4) if source == ALL else range(2 * SOURCES.index(source), 2 * SOURCES.index(source) + 2)
        for i in indices:
            coefficients[i % 2, i, 0] = 8 // len(indices)
        coefficients[2] = (coefficients[0] + coefficients[1]) // 2
        for metric, coeff in zip(METRICS, coefficients, strict=True):
            vectors[f"{name}/{metric}"] = coeff * layer

    add("D", difference.sum(axis=0))
    for source in SOURCES:
        add(f"D/{source}", difference.sum(axis=0), source)
    for i, seed in enumerate(SEEDS):
        for source in (ALL, *SOURCES):
            add(f"D/seed/{seed}/{source}", 3 * difference[i], source)
    for i, family in enumerate(FAMILIES):
        family_delta = errors[:, :, 2 * i + 1] - errors[:, :, 2 * i + 2]
        add(f"D/family/{family}", 3 * (family_delta[:, 1] - family_delta[:, 0]).sum(axis=0))
    for i, arm in enumerate(ARMS):
        add(f"delta/{arm}", delta[:, i].sum(axis=0))
        for s, seed in enumerate(SEEDS):
            add(f"delta/{arm}/{seed}", 3 * delta[s, i])
    for i, view in enumerate(("clean", "H", "M")):
        differences = both_views[:, 0, i] - both_views[:, 1, i]
        add(f"T-minus-N/{view}", differences.sum(axis=0))
        for s, seed in enumerate(SEEDS):
            add(f"T-minus-N/{view}/{seed}", 3 * differences[s])
    return vectors


def paired_intervals(vectors, draws=BOOTSTRAP_DRAWS):
    keys = [name for name in vectors if "/seed/" not in name and "/family/" not in name
            and not any(f"/{seed}/" in name for seed in SEEDS)]
    coefficients = np.stack([vectors[name] for name in keys], axis=1)
    m = coefficients.shape[-1]
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    estimates = np.empty((draws, len(keys)), dtype=np.float64)
    # Generate the protocol's four ordered calls per draw, then aggregate all metrics together.
    for start in range(0, draws, 128):
        n = min(128, draws - start)
        counts = np.empty((4, n, m), dtype=np.int64)
        for j in range(n):
            for layer in range(4):
                selected = rng.integers(0, m, size=m, dtype=np.int64)
                counts[layer, j] = np.bincount(selected, minlength=m)
        values = np.zeros((n, len(keys)), dtype=np.int64)
        for layer in range(4):
            values += counts[layer] @ coefficients[layer].T
        estimates[start:start + n] = values * 100 / (m * CONTRAST_DENOMINATOR)
    bounds = np.quantile(estimates, [0.025, 0.975], axis=0, method="linear")
    intervals = {name: bounds[:, i].tolist() for i, name in enumerate(keys)}
    return intervals, estimates[:, keys.index("D/BER")]


def summarize(errors, branch, draws=BOOTSTRAP_DRAWS):
    rate_views = {name: [i] for i, name in enumerate(VIEWS)}
    rate_views.update(H=[1, 3, 5], M=[2, 4, 6])
    absolute, clean = {}, {}
    seed_groups = {str(seed): [i] for i, seed in enumerate(SEEDS)}
    seed_groups["mean3"] = list(range(len(SEEDS)))
    for seed, seeds in seed_groups.items():
        for a, arm in enumerate(ARMS):
            cells = {}
            for source in (ALL, *SOURCES):
                sources = range(2) if source == ALL else [SOURCES.index(source)]
                cells[source] = {}
                for view, views in rate_views.items():
                    selected = errors[np.ix_(seeds, [a], views, [j for i in sources for j in (2*i, 2*i + 1)])]
                    cells[source][view] = rate_cell(selected[:, :, :, 0::2], selected[:, :, :, 1::2])
                if seed != "mean3" and source != ALL:
                    c = cells[source]["clean"]
                    gates = {"BER": c["BER"] <= 0.35, "p_generated": 0.10 <= c["p_generated"] <= 0.90}
                    clean[f"{seed}/{arm}/{source}"] = {"pass": all(gates.values()), "gates": gates,
                                                      "BER": c["BER"], "p_generated": c["p_generated"]}
            absolute[f"{seed}/{arm}"] = cells
    vectors = matched_vectors(errors)
    scale = CONTRAST_DENOMINATOR * errors.shape[-1]
    points = {name: float(value.sum() * 100 / scale) for name, value in vectors.items()}
    ci, main_draws = paired_intervals(vectors, draws)
    lower, upper = ci["D/BER"]
    direction = "positive" if lower > 0 else "negative" if upper < 0 else "includes-zero"
    clean_pass = all(cell["pass"] for cell in clean.values())
    interpretation = BRANCHES[branch] if branch != "fresh" else (
        direction if clean_pass else "clean-usability-failed")
    report = {"branch": branch, "evidence_level": BRANCHES[branch], "m_per_stratum": errors.shape[-1],
              "absolute_rates": absolute, "contrasts_pp": points, "paired_ci_pp": ci,
              "main_interval_direction": direction, "clean_gate_pass": clean_pass, "clean_gate_cells": clean,
              "interpretation": interpretation,
              "bootstrap": {"generator": "PCG64", "seed": BOOTSTRAP_SEED, "draws": draws,
                            "order": [list(s) for s in STRATA], "quantiles": [0.025, 0.975], "method": "linear"}}
    return report, main_draws
