"""Compare separately locked production and independent A0 statistical results."""

import argparse
import hashlib
import json
from pathlib import Path


POLICIES = {"shared": "common", "own": "own", "exact_sensitivity": "own-exact", "c_history": "historical"}
ARMS = {"a0-b16": "historical-a0-b16", "c": "historical-c-b16", "c-p": "historical-c-p-b1"}


def compare(production, independent):
    receipt = {}
    for name, alternate in independent.items():
        assert alternate["status"] == "complete", name
        checked = 0
        max_delta = 0.0

        def eq(observed, expected, key):
            nonlocal checked, max_delta
            checked += 1
            if isinstance(expected, int):
                assert observed == expected, (key, observed, expected)
            else:
                difference = abs(observed - expected)
                max_delta = max(max_delta, difference)
                assert difference <= 1e-8, (key, observed, expected)

        panel = production[name]
        own_results = alternate["policies"]
        for policy, arms in panel["arms"].items():
            for arm, views in arms.items():
                policy_ref = "historical" if arm == "a0-b16" else POLICIES[policy]
                arm_ref = ARMS.get(arm, arm)
                for view, rows in views.items():
                    key = (name, policy, arm, view)
                    ref = own_results[policy_ref]["views"][view]["arms"][arm_ref]
                    for source, values in ref["sources"].items():
                        eq(rows["observations"][source], values["n"], key + (source, "n"))
                        eq(rows["errors"][source], values["fp" if source == "real" else "fn"], key + (source, "errors"))
                        eq(rows["fpr"] if source == "real" else rows["fnr"][source], values["rate"], key + (source, "rate"))
                    for domain, ber in rows["ber"].items():
                        domain_ref = "adm-biggan" if domain == "unseen" else domain
                        eq(ber, ref["domains"][domain_ref]["ber"], key + (domain, "ber"))
                    eq(rows["macro_fnr"], ref["domains"]["all"]["fnr"], key + ("macro-fnr",))
        for policy, comparisons in panel["pairs"].items():
            for pair, views in comparisons.items():
                after, before = pair.split("_minus_")
                comparison_ref = f"{ARMS.get(after, after)}-vs-{ARMS.get(before, before)}"
                bootstrap_key = f"{POLICIES[policy]}/{comparison_ref}"
                comparison = (alternate["native_b1_vs_historical_b16_decisions"] if before == "a0-b16"
                              else own_results[POLICIES[policy]])
                for view, values in views.items():
                    key = (name, policy, pair, view)
                    if view == "hostile_minus_neutral":
                        ref = comparison["hostile_minus_neutral_delta_ber"][comparison_ref]
                        for domain, effect in values.items():
                            eq(effect, ref["adm-biggan" if domain == "unseen" else domain], key + (domain,))
                        continue
                    ref = comparison["views"][view]["comparisons"][comparison_ref]
                    for source, row in ref["sources"].items():
                        eq(values["rescue"][source], row["rescued"], key + (source, "rescue"))
                        eq(values["damage"][source], row["regressed"], key + (source, "damage"))
                    for domain, effect in values["delta_ber"].items():
                        domain_ref = "adm-biggan" if domain == "unseen" else domain
                        eq(effect, ref["delta_domains"][domain_ref]["ber"], key + (domain, "delta-ber"))
                    eq(values["delta_fpr"], ref["delta_domains"]["all"]["fpr"], key + ("delta-fpr",))
                    eq(values["delta_macro_fnr"], ref["delta_domains"]["all"]["fnr"], key + ("delta-macro-fnr",))
                    for source, effect in values["delta_fnr"].items():
                        eq(effect, ref["delta_domains"][source]["fnr"], key + (source, "delta-fnr"))
                    if "all_delta_ber_ci95" in values:
                        interval = alternate["bootstrap"]["quantiles"][bootstrap_key]
                        for i, value in enumerate(values["all_delta_ber_ci95"]):
                            eq(value, interval[i], key + ("ci95", i))
        if name == "p":
            changed = alternate["native_b1_vs_historical_b16_score_shift"]
            for produced, reference in (("unequal_scores", "changed"), ("classification_flips", "flips")):
                eq(panel["b1_b16_comparison"][produced], sum(x[reference] for view in changed.values() for x in view.values()),
                   (name, produced))
        receipt[name] = {"fields_compared": checked, "maximum_abs_numeric_difference": max_delta}
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("production", type=Path)
    parser.add_argument("independent", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    prod = args.production.read_bytes()
    other = {name: (args.independent / f"{name}-recomputed.json").read_bytes() for name in ("e", "p")}
    receipt = compare(json.loads(prod), {name: json.loads(value) for name, value in other.items()})
    payload = {"status": "pass", "panels": receipt, "production_result_sha256": hashlib.sha256(prod).hexdigest(),
               "independent_results_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in other.items()},
               "comparison_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with args.out.open("x", encoding="utf8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
