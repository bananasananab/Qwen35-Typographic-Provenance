"""Reproduce Figures 4, 5, 6, and 7 directly from repository results/.

Usage:
    python src/figures/build_plots.py
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import ScaledTranslation
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = REPO_ROOT / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

INK = "#21353E"
BLUE = "#12608A"
TEAL = "#146C6A"
BROWN = "#8A6534"
RUST = "#A54921"
GREY = "#58636B"
PALE_GREY = "#AEB9BF"
GRID = "#DCE0E3"
SEEDS = ("20261111", "20261112", "20261113")

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "font.size": 8.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": GREY,
        "axes.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.labelsize": 8.1,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "legend.frameon": False,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def load_json(rel_path: str) -> dict:
    return json.loads((RESULTS_DIR / rel_path).read_text(encoding="utf-8"))


def panel_heading(ax, letter: str, title: str) -> None:
    above = ax.transAxes + ScaledTranslation(0, 8 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter, transform=above, fontfamily="Arial", fontweight="bold", fontsize=10.5, color=TEAL)
    next_to = above + ScaledTranslation(12.5 / 72, 0, ax.figure.dpi_scale_trans)
    ax.text(0, 1, title, transform=next_to, fontfamily="Arial", fontweight="bold", fontsize=8.6, color=INK)


def save_figure(fig, stem: str) -> None:
    fig.canvas.draw()
    fig.savefig(FIGURES_DIR / f"{stem}.svg")
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"Saved: figures/{stem} (.svg, .pdf, .png)")


def paired_new_contrasts(report: dict):
    errors = {}
    with gzip.open(RESULTS_DIR / "error_correction/new_image_ctn_views.csv.gz", "rt", encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] in ("neutral", "H"):
                key = (
                    row["arm"],
                    row["seed"],
                    int(row["label"]),
                    row["source_group_id"],
                    row["family"],
                    row["condition"],
                )
                errors[key] = int(row["pred"] != row["label"])
    effects = []
    for label in (0, 1):
        ids = sorted({key[3] for key in errors if key[2] == label})
        effects.append(
            np.array(
                [
                    [
                        [
                            np.mean(
                                [
                                    errors[arm, seed, label, image, fam, "H"]
                                    - errors[arm, seed, label, image, fam, "neutral"]
                                    for fam in ("U1", "U2", "U4")
                                ]
                            )
                            for image in ids
                        ]
                        for seed in SEEDS
                    ]
                    for arm in ("C", "T", "N")
                ]
            )
        )
    pairs = ((2, 1), (0, 1), (2, 0))
    per_seed = sum(50 * np.array([(e[i] - e[j]).mean(axis=1) for i, j in pairs]) for e in effects)
    vectors = [np.array([(e[i] - e[j]).mean(axis=0) for i, j in pairs]) for e in effects]
    rng = np.random.default_rng(report["bootstrap"]["new_seed"])
    draws = np.empty((report["bootstrap"]["repetitions"], 3))
    for k in range(len(draws)):
        draws[k] = sum(50 * v[:, rng.integers(v.shape[1], size=v.shape[1])].mean(axis=1) for v in vectors)
    bounds = np.quantile(draws, (0.025, 0.975), axis=0).T
    np.testing.assert_allclose(per_seed[0], list(report["primary"]["per_seed"].values()), atol=1e-10)
    np.testing.assert_allclose(bounds[0], report["primary"]["D_new"]["ci95"], atol=1e-10)
    return per_seed.mean(axis=1), bounds, per_seed


def build_fig4() -> None:
    """Figure 4: Single-generator matched views, confirmatory replication, and format heterogeneity."""
    beh_raw = load_json("single_generator/behavior_results.json")["metrics"]
    beh = {
        (r["arm_or_pair"], r["comparison"] or r["view"], r["family"], r["quantity"]): r
        for r in beh_raw
        if r["domain"] == "M" and r["metric"] == "ber_stable_diffusion_v_1_4"
    }
    nctn = load_json("error_correction/new_image_ctn_statistics.json")

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(438 / 72, 192 / 72))
    fig.subplots_adjust(left=0.068, right=0.988, top=0.80, bottom=0.20, wspace=0.52)

    panel_heading(ax_a, "a", "Matched views (main)")
    panel_heading(ax_b, "b", "Increase contrasts")
    panel_heading(ax_c, "c", "N − T by format")

    views = ["clean", "covered", "neutral", "hostile"]
    view_labels = ["Clean", "Masked", "Neutral", "Incong."]
    for arm, color, marker, off in (("C", INK, "o", -0.15), ("N", BROWN, "^", 0.0), ("T", BLUE, "s", 0.15)):
        xs = [i + off for i in range(4)]
        ys = []
        for i, v in enumerate(views):
            fam = "" if v == "clean" else "equal_family_mean"
            rec = beh[arm, v, fam, "level"]
            ys.append(100 * rec["estimate"])
            for s in SEEDS:
                ax_a.plot(
                    i + off,
                    100 * rec["seeds"][s],
                    marker=".",
                    markersize=2.8,
                    color=color,
                    alpha=0.38,
                    zorder=2,
                )
        ax_a.plot(
            xs,
            ys,
            color=color,
            linewidth=1.15,
            linestyle="--" if arm == "C" else (":" if arm == "N" else "-"),
            marker=marker,
            markersize=4.6,
            markerfacecolor=color if arm == "T" else "white",
            markeredgewidth=1.05,
            label=arm,
            zorder=4,
        )
    assert round(ys[-1], 2) == 6.21
    ax_a.set_xticks(range(4), view_labels, fontsize=6.8)
    ax_a.set_xlim(-0.40, 3.40)
    ax_a.set_ylim(0, 18.2)
    ax_a.set_yticks([0, 4, 8, 12, 16])
    ax_a.set_ylabel("BER (%)", labelpad=2)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper left", ncols=3, columnspacing=0.5, handlelength=1.0, handletextpad=0.25)

    d_new = nctn["primary"]["D_new"]
    assert round(d_new["estimate"], 2) == 5.23
    rows_b_base = [
        (3, "N − T (new)", d_new["estimate"], d_new["ci95"], list(nctn["primary"]["per_seed"].values()), BLUE, True),
        (
            2,
            "N − T (main)",
            -100 * beh["T-N", "s3", "equal_family_mean", "difference"]["estimate"],
            sorted(-100 * beh["T-N", "s3", "equal_family_mean", "difference"][k] for k in ("ci95_low", "ci95_high")),
            [-100 * v for v in beh["T-N", "s3", "equal_family_mean", "difference"]["seeds"].values()],
            TEAL,
            False,
        ),
        (
            1,
            "C − T (main)",
            -100 * beh["T-C", "s3", "equal_family_mean", "difference"]["estimate"],
            sorted(-100 * beh["T-C", "s3", "equal_family_mean", "difference"][k] for k in ("ci95_low", "ci95_high")),
            [-100 * v for v in beh["T-C", "s3", "equal_family_mean", "difference"]["seeds"].values()],
            GREY,
            False,
        ),
        (
            0,
            "N − C (main)",
            100 * beh["N-C", "s3", "equal_family_mean", "difference"]["estimate"],
            [100 * beh["N-C", "s3", "equal_family_mean", "difference"][k] for k in ("ci95_low", "ci95_high")],
            [100 * v for v in beh["N-C", "s3", "equal_family_mean", "difference"]["seeds"].values()],
            GREY,
            False,
        ),
    ]
    estimates, cis, by_seed = paired_new_contrasts(nctn)
    rows_b = [
        (5, "N − T main", *rows_b_base[1][2:]),
        (4, "new", *rows_b_base[0][2:]),
        (3, "C − T main", *rows_b_base[2][2:]),
        (2, "new", estimates[1], cis[1], by_seed[1], BLUE, True),
        (1, "N − C main", *rows_b_base[3][2:]),
        (0, "new", estimates[2], cis[2], by_seed[2], BLUE, True),
    ]
    ax_b.axvline(0, color=GREY, linewidth=0.75, linestyle="--", zorder=1)
    for y, lbl, est, ci, svals, col, is_prim in rows_b:
        for sv in svals:
            ax_b.plot(sv, y + 0.18, marker="|", markersize=3.6, color=col, alpha=0.55, zorder=2)
        ax_b.errorbar(
            est,
            y,
            xerr=[[est - ci[0]], [ci[1] - est]],
            fmt="s" if is_prim else "o",
            color=col,
            markersize=5.0 if is_prim else 4.2,
            elinewidth=1.3,
            capsize=2.3,
            capthick=0.9,
            zorder=4,
        )
    ax_b.set_yticks([r[0] for r in rows_b], [r[1] for r in rows_b], fontsize=6.6)
    ax_b.set_xlim(-1.2, 7.1)
    ax_b.set_ylim(-0.55, 5.55)
    ax_b.set_xticks([0, 2, 4, 6])
    ax_b.set_xlabel("Percentage points", labelpad=3)
    ax_b.grid(axis="x")

    fams = ["U1", "U2", "U4"]
    fam_labels = ["U1\npath", "U2\ninstr.", "U4\nzh"]
    main_fam = [-100 * beh["T-N", "s3", f, "difference"]["estimate"] for f in fams]
    main_ci = [sorted(-100 * beh["T-N", "s3", f, "difference"][k] for k in ("ci95_low", "ci95_high")) for f in fams]
    new_fam = [nctn["primary"]["per_family"][f] for f in fams]
    assert [round(v, 2) for v in main_fam] == [7.28, 1.73, 5.87]
    assert [round(v, 2) for v in new_fam] == [6.62, 1.67, 7.40]

    x_idx = np.arange(3)
    for i in range(3):
        ax_c.errorbar(
            x_idx[i] - 0.14,
            main_fam[i],
            yerr=[[main_fam[i] - main_ci[i][0]], [main_ci[i][1] - main_fam[i]]],
            fmt="o",
            color=TEAL,
            markerfacecolor="white",
            markeredgewidth=1.1,
            markersize=4.5,
            elinewidth=1.15,
            capsize=2.1,
            label="Main" if i == 0 else None,
            zorder=3,
        )
        ax_c.plot(
            x_idx[i] + 0.14,
            new_fam[i],
            marker="s",
            color=BLUE,
            markersize=4.6,
            linestyle="none",
            label="New" if i == 0 else None,
            zorder=4,
        )
    ax_c.axhline(0, color=GREY, linewidth=0.7, linestyle="--", zorder=1)
    ax_c.set_xticks(x_idx, fam_labels)
    ax_c.set_xlim(-0.5, 2.5)
    ax_c.set_ylim(-0.6, 10.6)
    ax_c.set_yticks([0, 2, 4, 6, 8, 10])
    ax_c.set_ylabel("N − T contrast (points)", labelpad=2)
    ax_c.grid(axis="y")
    ax_c.legend(loc="upper right", ncols=2, columnspacing=0.6, handletextpad=0.2)

    save_figure(fig, "fig4-ctn-matched-and-replication")


def build_fig5() -> None:
    """Figure 5: Six-group comparison on VQDM/Wukong and B-Free + second-order shift."""
    ctn = load_json("six_group/ctn_alignment_statistics.json")
    a0 = load_json("six_group/a0_clean_baseline_statistics.json")["by_arm"]["A0"]["datasets"]

    mp = ctn["datasets"]["main-test"]["scopes"]["pooled"]
    mv = ctn["datasets"]["main-test"]["scopes"]["source/test/VQDM"]
    mw = ctn["datasets"]["main-test"]["scopes"]["source/test/wukong"]
    e457 = ctn["datasets"]["external-457"]["scopes"]["pooled"]

    fig = plt.figure(figsize=(438 / 72, 236 / 72))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], hspace=0.46, wspace=0.48, left=0.088, right=0.985, top=0.90, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    panel_heading(ax_a, "a", "Clean A0 baseline and text-condition BER on VQDM and Wukong (n = 2,000)")
    panel_heading(ax_b, "b", "Clean B-Free error rates (457 scenes)")
    panel_heading(ax_c, "c", "Five- minus single-generator shift")

    groups = ["A0", "C", "T", "N", "C-mix", "T-mix", "N-mix"]
    x = np.arange(len(groups))
    w = 0.25

    clean_vals = [a0["main"]["ber_pct"]] + [mp[f"absolute/{g}/clean"]["ber"]["point"] for g in groups[1:]]
    m_vals = [np.nan] + [mp[f"absolute/{g}/M"]["ber"]["point"] for g in groups[1:]]
    h_vals = [np.nan] + [mp[f"absolute/{g}/H"]["ber"]["point"] for g in groups[1:]]
    assert round(clean_vals[0], 2) == 29.55 and round(h_vals[5], 2) == 13.62 and round(h_vals[6], 2) == 20.81

    ax_a.bar(x - w, clean_vals, width=w, color=PALE_GREY, label="Clean", zorder=2)
    ax_a.bar(x[1:], m_vals[1:], width=w, color="#356789", label="Matched neutral (M)", zorder=2)
    ax_a.bar(x[1:] + w, h_vals[1:], width=w, color="#A95F37", label="Incongruent claim (H)", zorder=2)

    for gi, g in enumerate(groups[1:], start=1):
        for cond, off in (("clean", -w), ("M", 0.0), ("H", w)):
            s_pts = [ctn["datasets"]["main-test"]["scopes"][f"seed/{s}"][f"absolute/{g}/{cond}"]["ber"]["point"] for s in SEEDS]
            ax_a.plot([gi + off] * 3, s_pts, marker="o", markersize=2.2, linestyle="none", color=INK, alpha=0.65, zorder=4)

    ax_a.axvline(3.5, color=GREY, linewidth=0.7, linestyle=":", zorder=1)
    ax_a.text(1.9, 43.5, "Single: VQDM 0/9; Wukong 9/9", ha="center", fontsize=7.2, color=GREY)
    ax_a.text(5.0, 43.5, "Five-generator (clean gate 18/18)", ha="center", fontsize=7.2, color=TEAL)
    ax_a.set_xticks(x, groups)
    ax_a.set_ylim(0, 59)
    ax_a.set_yticks([0, 10, 20, 30, 40])
    ax_a.set_ylabel("BER (%)", labelpad=3)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.52, 1.01), ncols=3, columnspacing=1.0, handlelength=1.0, handletextpad=0.35)

    bf_groups = ["A0", "C", "T", "N", "C-mix", "T-mix", "N-mix"]
    yb = np.arange(len(bf_groups))[::-1]
    raise_fpr = [a0["b-free-457"]["fpr_pct"]] + [e457[f"absolute/{g}/clean"]["fpr"]["point"] for g in bf_groups[1:]]
    flux_fnr = [a0["b-free-457"]["sources"]["flux"]] + [e457[f"absolute/{g}/clean"]["fnr_flux"]["point"] for g in bf_groups[1:]]
    sd35_fnr = [a0["b-free-457"]["sources"]["sd3.5"]] + [e457[f"absolute/{g}/clean"]["fnr_sd3.5"]["point"] for g in bf_groups[1:]]
    assert round(raise_fpr[0], 2) == 5.91 and round(sd35_fnr[0], 2) == 72.43

    ax_b.plot(raise_fpr, yb, "s", color=RUST, markersize=4.7, label="RAISE FPR", zorder=4)
    ax_b.plot(sd35_fnr, yb + 0.14, "o", color=BLUE, markerfacecolor="white", markeredgewidth=1.05, markersize=4.3, label="SD3.5 FNR", zorder=3)
    ax_b.plot(flux_fnr, yb - 0.14, "^", color=TEAL, markerfacecolor="white", markeredgewidth=1.05, markersize=4.3, label="FLUX FNR", zorder=3)
    ax_b.set_yticks(yb, bf_groups)
    ax_b.set_xlim(-5, 105)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Clean error rate (%)", labelpad=3)
    ax_b.grid(axis="x")
    ax_b.legend(loc="center", bbox_to_anchor=(0.47, 0.48), frameon=True, facecolor="white", edgecolor="none", fontsize=7.0)

    scopes_c = [
        (3, "VQDM+Wukong", mp["J"]["ber"], [ctn["datasets"]["main-test"]["scopes"][f"seed/{s}"]["J"]["ber"]["point"] for s in SEEDS], BLUE, True),
        (2, "VQDM", mv["J"]["ber"], None, GREY, False),
        (1, "Wukong", mw["J"]["ber"], [-0.60, 8.67, -0.80], TEAL, False),
        (0, "B-Free (457)", e457["J"]["ber"], [-3.45, -0.26, -4.07], RUST, True),
    ]
    ax_c.axvline(0, color=GREY, linewidth=0.75, linestyle="--", zorder=1)
    for yc, slbl, j_obj, s_list, col, prim in scopes_c:
        est = j_obj["point"]
        ci = j_obj["ci95"]
        if s_list is not None:
            for sv in s_list:
                ax_c.plot(sv, yc + 0.18, marker="|", markersize=3.8, color=col, alpha=0.6, zorder=2)
        ax_c.errorbar(
            est,
            yc,
            xerr=[[est - ci[0]], [ci[1] - est]],
            fmt="s" if prim else "o",
            color=col,
            markersize=5.0 if prim else 4.3,
            elinewidth=1.35,
            capsize=2.4,
            capthick=0.9,
            zorder=4,
        )
    ax_c.set_yticks([3, 2, 1, 0], [r[1] for r in scopes_c])
    ax_c.set_xlim(-5.2, 11.2)
    ax_c.set_ylim(-0.55, 3.55)
    ax_c.set_xticks([-4, 0, 4, 8])
    ax_c.grid(axis="x")

    for y, scope in zip((3, 2, 1, 0), (mp, mv, mw, e457)):
        single, mix = (scope[key]["ber"]["point"] for key in ("D_single", "D_mix"))
        np.testing.assert_allclose(mix - single, scope["J"]["ber"]["point"], atol=1e-10)
        ax_c.text(10.8, y - 0.28, f"{single:+.2f} / {mix:+.2f}", ha="right", va="center", fontsize=6.2, color=GREY)
    ax_c.set_xlabel("Shift (points); labels: single / five", labelpad=3)
    save_figure(fig, "fig5-six-group-comparison")


def compute_native_routing_ber() -> dict[str, float]:
    counts = {st: {"fp": 0, "fn": 0, "n0": 0, "n1": 0} for st in ("assertions", "H", "I")}
    with gzip.open(RESULTS_DIR / "error_correction/new_image_routing_views.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            y = int(row["label"])
            pred = int(row["native_pred"])
            rel = row["condition"]
            for bucket in ("assertions", rel):
                if y == 0:
                    counts[bucket]["n0"] += 1
                    if pred == 1:
                        counts[bucket]["fp"] += 1
                else:
                    counts[bucket]["n1"] += 1
                    if pred == 0:
                        counts[bucket]["fn"] += 1
    res = {}
    for st, c in counts.items():
        res[st] = 0.5 * (100.0 * c["fp"] / c["n0"] + 100.0 * c["fn"] / c["n1"])
    assert [round(res[k], 3) for k in ("assertions", "H", "I")] == [11.592, 16.539, 6.644], res
    return res


def build_fig6() -> None:
    """Figure 6: Frozen selection rules on the new image set."""
    rout = load_json("error_correction/new_image_routing_statistics.json")
    native_ber = compute_native_routing_ber()

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(438 / 72, 184 / 72))
    fig.subplots_adjust(left=0.145, right=0.982, top=0.75, bottom=0.20, wspace=0.26)

    panel_heading(ax_a, "a", "Classifier and frozen rules")
    panel_heading(ax_b, "b", "Full minus assertion rule")

    strata = ["assertions", "H", "I"]
    rows = (2, 1, 0)
    row_labels = ["All views", "Incongruent", "Congruent"]

    series = [
        ("native", "Native only", GREY, "D", 0.24),
        ("B", "Confidence only", GREY, "o", 0.08),
        ("BA", "Conf. + assertion", BROWN, "D", -0.08),
        ("full", "Full rule", BLUE, "s", -0.24),
    ]
    for key, lbl, col, mk, off in series:
        vals = [native_ber[st] if key == "native" else 100 * rout["pooled"][st]["arms"][key]["ber"] for st in strata]
        ax_a.plot(
            vals,
            [r + off for r in rows],
            label=lbl,
            color=col,
            marker=mk,
            linestyle="none",
            markersize=5.2 if key == "full" else 4.6,
            markerfacecolor=col if key == "full" else "white",
            markeredgewidth=1.05,
            zorder=4 if key == "full" else 3,
        )
    assert round(100 * rout["pooled"]["assertions"]["arms"]["full"]["ber"], 3) == 8.303

    fig.text(0.54, 0.855, "Full rule breaks even with confidence only at 31.8% incongruent views.", ha="center", fontsize=7.4)
    ax_a.set_xticks([6, 8, 10, 12, 14, 16])
    ax_a.set_xlim(5.3, 17.3)
    ax_a.set_yticks(rows, row_labels)
    ax_a.set_xlabel("BER (%)", labelpad=3)
    ax_a.grid(axis="x")

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 0.985), ncols=4, columnspacing=0.85, handletextpad=0.25)

    ax_b.axvline(0, color=GREY, linewidth=0.75, linestyle="--", zorder=1)
    for y, st in zip(rows, strata):
        res = rout["bootstrap"][st]["full-BA"]
        prim = st == "assertions"
        est = res["delta_ber_pp"]
        ci = res["delta_ber_pp_95_ci"]
        for s in SEEDS:
            s_full = 100 * rout["seeds"][s][st]["arms"]["full"]["ber"]
            s_ba = 100 * rout["seeds"][s][st]["arms"]["BA"]["ber"]
            ax_b.plot(s_full - s_ba, y + 0.18, marker="|", markersize=3.8, color=BLUE if prim else GREY, alpha=0.55, zorder=2)
        ax_b.errorbar(
            est,
            y,
            xerr=[[est - ci[0]], [ci[1] - est]],
            fmt="s" if prim else "o",
            color=BLUE if prim else GREY,
            markersize=5.4 if prim else 4.5,
            elinewidth=1.4,
            capsize=2.5,
            capthick=0.95,
            zorder=4,
        )
    p_diff = rout["primary"]["delta_ber_pp"]
    ax_b.annotate(
        f"{p_diff:.3f}".replace("-", "−"),
        (p_diff, 2),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        va="top",
        color=BLUE,
        fontweight="bold",
        fontsize=7.8,
    )
    ax_b.set_xticks([-0.8, -0.6, -0.4, -0.2, 0.0, 0.2])
    ax_b.set_xlim(-0.88, 0.25)
    ax_b.set_yticks(rows, ["", "", ""])
    ax_b.set_xlabel("BER difference (percentage points)", labelpad=3)
    ax_b.grid(axis="x")

    for ax in (ax_a, ax_b):
        ax.set_ylim(-0.52, 2.55)
        for bnd in (0.5, 1.5):
            ax.axhline(bnd, color=GRID, linewidth=0.6, zorder=0)

    save_figure(fig, "fig6-frozen-routing-refined")


def build_fig7() -> None:
    """Figure 7: Selective text-removal budget curve and BER-vs-runtime trade-off."""
    ce = load_json("error_correction/selective_removal_statistics.json")
    h_pool = ce["historical"]["pools"]["H"]["all"]

    budgets = [0, 25, 50, 75, 100]
    ber_none = 100 * h_pool["25"]["arms"]["none"]["ber"]
    ber_all = 100 * h_pool["25"]["arms"]["all"]["ber"]
    ber_unc = [ber_none] + [100 * h_pool[str(b)]["arms"]["margin"]["ber"] for b in (25, 50, 75)] + [ber_all]
    ber_q = [ber_none] + [100 * h_pool[str(b)]["arms"]["q"]["ber"] for b in (25, 50, 75)] + [ber_all]
    assert [round(v, 2) for v in ber_unc] == [15.82, 6.63, 4.16, 3.16, 2.89]
    assert [round(v, 2) for v in ber_q] == [15.82, 14.25, 12.54, 9.95, 2.89]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(438 / 72, 184 / 72))
    fig.subplots_adjust(left=0.088, right=0.985, top=0.80, bottom=0.25, wspace=0.34)

    panel_heading(ax_a, "a", "Selective removal (incongruent)")
    panel_heading(ax_b, "b", "Runtime vs BER (256 U2 views)")

    ax_a.plot(budgets, ber_q, "-o", color=BROWN, markerfacecolor="white", markeredgewidth=1.1, markersize=4.8, linewidth=1.25, label="Conflict readout", zorder=3)
    ax_a.plot(budgets, ber_unc, "-s", color=BLUE, markersize=4.8, linewidth=1.35, label="Native uncertainty", zorder=4)
    ax_a.axhline(6.21, color=TEAL, linewidth=0.9, linestyle="--", zorder=2)
    ax_a.text(2, 6.75, "T (6.21%)", fontsize=7.0, color=TEAL)

    ax_a.annotate("", xy=(50, ber_unc[2] + 0.4), xytext=(50, ber_q[2] - 0.4), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.85))
    gap = ce["historical"]["primary_h50"]["q_minus_margin"]
    assert [round(x, 2) for x in [gap["delta_ber_pp"], *gap["ci95_pp"]]] == [8.38, 7.41, 9.39]
    selected = ce["diagnostic_selected_initial_errors_h_50"]
    fig.text(
        0.091,
        0.027,
        f"50% budget: +8.38 points [7.41, 9.39]; native errors selected: {selected['q']['originally_wrong']:,} vs {selected['margin']['originally_wrong']:,}.",
        fontsize=6.7,
    )

    ax_a.set_xticks(budgets)
    ax_a.set_xlim(-5, 105)
    ax_a.set_ylim(0, 18.2)
    ax_a.set_yticks([0, 4, 8, 12, 16])
    ax_a.set_xlabel("Views sent for text removal (%)", labelpad=3)
    ax_a.set_ylabel("BER (%)", labelpad=3)
    ax_a.grid(axis="y")
    ax_a.legend(loc="upper right", frameon=False)

    trials = ce["end_to_end_timing"]["trials"]
    arms_t = [
        ("none", "No removal (0%)", GREY, "o", (5, -2)),
        ("q", "Conflict (50%)", BROWN, "^", (-54, 7)),
        ("margin", "Uncertainty (50%)", BLUE, "s", (-72, -13)),
        ("all", "All views (100%)", TEAL, "D", (-58, 7)),
    ]
    for key, lbl, col, mk, xyoff in arms_t:
        ts = [trials[str(r)][key]["elapsed_seconds"] for r in (1, 2, 3)]
        bs = [100 * trials[str(r)][key]["accuracy"]["all"]["ber"] for r in (1, 2, 3)]
        t_med = float(np.median(ts))
        b_med = float(np.median(bs))
        ax_b.plot(ts, bs, marker=".", linestyle="none", markersize=3.5, color=col, alpha=0.45, zorder=2)
        ax_b.plot(
            t_med,
            b_med,
            marker=mk,
            color=col,
            markersize=5.6 if key == "margin" else 5.0,
            markerfacecolor=col if key in ("margin", "all") else "white",
            markeredgewidth=1.15,
            zorder=4,
        )
        ax_b.annotate(lbl, (t_med, b_med), xytext=xyoff, textcoords="offset points", fontsize=7.2, color=INK)

    ax_b.text(0.98, 0.96, "50% uncertainty saves 27% vs full", transform=ax_b.transAxes, ha="right", va="top", fontsize=6.8, color=TEAL)
    ax_b.set_xlim(10, 63)
    ax_b.set_xticks([15, 30, 45, 60])
    ax_b.set_ylim(0, 12.8)
    ax_b.set_yticks([0, 3, 6, 9, 12])
    ax_b.set_xlabel("Median runtime on 256 views (s)", labelpad=3)
    ax_b.set_ylabel("Pooled BER (%)", labelpad=3)
    ax_b.grid(True)

    save_figure(fig, "fig7-budget-and-pareto")


if __name__ == "__main__":
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
