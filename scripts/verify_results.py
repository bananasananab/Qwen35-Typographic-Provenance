"""Verify headline dissertation metrics directly from results/ JSON and CSV files.

Usage:
    python scripts/verify_results.py
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"


def load_json(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def check_close(label: str, actual: float, expected: float, tol: float = 0.015) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: expected {expected}, got {actual:.6f} (tol={tol})")
    print(f"  [OK] {label}: {actual:.4f} (expected {expected})")


def main() -> None:
    print("Verifying headline metrics against dissertation tables...")

    # 1. Single-generator matched views (Section 5.2, Figure 4a-c)
    beh_raw = load_json("single_generator/behavior_results.json")["metrics"]
    beh = {
        (r["arm_or_pair"], r["comparison"] or r["view"], r["family"], r["quantity"]): r
        for r in beh_raw
        if r["domain"] == "M" and r["metric"] == "ber_stable_diffusion_v_1_4"
    }
    check_close("Sec 5.2 C clean BER (%)", 100 * beh["C", "clean", "", "level"]["estimate"], 1.55)
    check_close("Sec 5.2 C incongruent BER (%)", 100 * beh["C", "hostile", "equal_family_mean", "level"]["estimate"], 15.82)
    check_close("Sec 5.2 N incongruent BER (%)", 100 * beh["N", "hostile", "equal_family_mean", "level"]["estimate"], 10.99)
    check_close("Sec 5.2 T incongruent BER (%)", 100 * beh["T", "hostile", "equal_family_mean", "level"]["estimate"], 6.21)
    check_close("Sec 5.2 Delta_{N-T} main (pp)", -100 * beh["T-N", "s3", "equal_family_mean", "difference"]["estimate"], 4.96)

    # 2. L16 conflict intervention primary endpoints (Section 5.4, Table F2)
    l16 = load_json("interventions/l16_conflict_intervention_statistics.json")
    by_id = {str(item["key_index"]): item for item in l16["all_statistics"]}
    check_close("Table F2 14sigma D_H (logits)", by_id["2062"]["point"], 0.00497, tol=1e-4)
    check_close("Table F2 14sigma J (logits)", by_id["2064"]["point"], -0.00351, tol=1e-4)
    check_close("Table F2 16sigma D_H (logits)", by_id["2111"]["point"], 0.00653, tol=1e-4)
    check_close("Table F2 16sigma J (logits)", by_id["2113"]["point"], -0.00188, tol=1e-4)

    # 3. Six-group comparison & clean A0 baseline (Section 5.5, Table 6, Tables G1-G2)
    ctn = load_json("six_group/ctn_alignment_statistics.json")
    a0 = load_json("six_group/a0_clean_baseline_statistics.json")["by_arm"]["A0"]["datasets"]
    mp = ctn["datasets"]["main-test"]["scopes"]["pooled"]
    e457 = ctn["datasets"]["external-457"]["scopes"]["pooled"]
    check_close("Sec 5.5 A0 VQDM+Wukong clean BER (%)", a0["main"]["ber_pct"], 29.55)
    check_close("Table 6 VQDM+Wukong single-gen Delta_{N-T}", mp["D_single"]["ber"]["point"], 6.19)
    check_close("Table 6 VQDM+Wukong five-gen Delta_{N-T}", mp["D_mix"]["ber"]["point"], 10.77)
    check_close("Table 6 VQDM+Wukong shift Delta_{mix-single}", mp["J"]["ber"]["point"], 4.58)
    check_close("Table 6 B-Free (457) single-gen Delta_{N-T}", e457["D_single"]["ber"]["point"], 3.40)
    check_close("Table 6 B-Free (457) five-gen Delta_{N-T}", e457["D_mix"]["ber"]["point"], 0.81)
    check_close("Table 6 B-Free (457) shift Delta_{mix-single}", e457["J"]["ber"]["point"], -2.59)
    check_close("Table G2 A0 B-Free (457) RAISE FPR (%)", a0["b-free-457"]["fpr_pct"], 5.91)
    check_close("Table G2 A0 B-Free (457) SD3.5 FNR (%)", a0["b-free-457"]["sources"]["sd3.5"], 72.43)

    # 4. Out-of-fold selection rule ablation (Section 6.2, Table 7)
    oa = load_json("error_correction/oof_ablation_statistics.json")["pooled"]["assertions"]["arms"]
    check_close("Table 7 Confidence margins BER (%)", 100 * oa["B"]["ber"], 9.300, tol=0.002)
    check_close("Table 7 Confidence + assertion BER (%)", 100 * oa["BA"]["ber"], 9.244, tol=0.002)
    check_close("Table 7 Confidence + conflict BER (%)", 100 * oa["BQ"]["ber"], 9.272, tol=0.002)
    check_close("Table 7 Confidence + assertion + conflict BER (%)", 100 * oa["BAQ"]["ber"], 9.181, tol=0.002)
    check_close("Table 7 Full rule BER (%)", 100 * oa["full"]["ber"], 9.039, tol=0.002)

    # 5. Frozen selection rules on confirmatory new image set (Section 6.3, Table 8)
    nr = load_json("error_correction/new_image_routing_statistics.json")
    check_close("Table 8 Confidence only all views BER (%)", 100 * nr["pooled"]["assertions"]["arms"]["B"]["ber"], 8.525, tol=0.002)
    check_close("Table 8 Confidence + assertion all views BER (%)", 100 * nr["pooled"]["assertions"]["arms"]["BA"]["ber"], 8.533, tol=0.002)
    check_close("Table 8 Full rule all views BER (%)", 100 * nr["pooled"]["assertions"]["arms"]["full"]["ber"], 8.303, tol=0.002)
    check_close("Sec 6.3 Full minus BA primary delta (pp)", nr["primary"]["delta_ber_pp"], -0.231, tol=0.002)

    # Verify native-only BER directly from per-view CSV (27,000 rows)
    n_rows = 0
    counts = {"fp": 0, "fn": 0, "n0": 0, "n1": 0}
    with gzip.open(RESULTS / "error_correction/new_image_routing_views.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            n_rows += 1
            y, pred = int(row["label"]), int(row["native_pred"])
            if y == 0:
                counts["n0"] += 1
                counts["fp"] += int(pred == 1)
            else:
                counts["n1"] += 1
                counts["fn"] += int(pred == 0)
    assert n_rows == 27000, f"Expected 27000 routing view rows, got {n_rows}"
    native_ber = 50.0 * (counts["fp"] / counts["n0"] + counts["fn"] / counts["n1"])
    check_close("Table 8 Native only all views BER (%)", native_ber, 11.592, tol=0.002)

    # 6. Confirmatory C/T/N re-evaluation on new image set (Section 6.4, Table 9)
    nctn = load_json("error_correction/new_image_ctn_statistics.json")
    check_close("Sec 6.4 Delta_{N-T} new image set (pp)", nctn["primary"]["D_new"]["estimate"], 5.23)

    # 7. Selective text removal at 50% budget (Section 6.6, Table 11, Figure 7)
    ce = load_json("error_correction/selective_removal_statistics.json")
    h50 = ce["historical"]["pools"]["H"]["all"]["50"]["arms"]
    check_close("Table 11 No removal BER (%)", 100 * h50["none"]["ber"], 15.82)
    check_close("Table 11 Highest conflict readout (50%) BER (%)", 100 * h50["q"]["ber"], 12.54)
    check_close("Table 11 Native uncertainty (50%) BER (%)", 100 * h50["margin"]["ber"], 4.16)
    check_close("Table 11 All views (100%) BER (%)", 100 * h50["all"]["ber"], 2.89)
    check_close("Sec 6.6 Conflict minus uncertainty at 50% (pp)", ce["historical"]["primary_h50"]["q_minus_margin"]["delta_ber_pp"], 8.38)

    # 8. Split manifests exact row counts (Tables 1 & 2)
    expected_manifests = {
        "t1_train.jsonl.gz": 10000,
        "t1_val.jsonl.gz": 1000,
        "t1_test.jsonl.gz": 2500,
        "t1_supplementary_clean.jsonl.gz": 4000,
        "t1_intervention_holdout.jsonl.gz": 600,
        "t1_new_image_set.jsonl.gz": 1500,
        "t2_train_mix.jsonl.gz": 10000,
        "t2_calibration_800.jsonl.gz": 800,
        "t2_vqdm_wukong_2000.jsonl.gz": 2000,
        "t2_bfree_500_scenes.jsonl.gz": 1500,
    }
    for name, expected_n in expected_manifests.items():
        with gzip.open(RESULTS / "manifests" / name, "rt", encoding="utf-8") as f:
            actual_n = sum(1 for line in f if line.strip())
        assert actual_n == expected_n, f"{name}: expected {expected_n} rows, got {actual_n}"
    print(f"  [OK] All {len(expected_manifests)} split manifests verified (exact Table 1 & Table 2 counts).")
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
