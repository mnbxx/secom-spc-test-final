"""Redraw the test-limit figures from the output folder (no raw SECOM files needed).

    python make_figures_limits.py output_limits

Reads csv/limits_curve.csv, csv/limits.csv, csv/sensor_flag_rates.csv, csv/limits_rebaseline.csv,
csv/matching.csv and example_sensors.csv (raw values of a few example sensors).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GREEN, RED, GRAY = "#257de0", "#f47230", "#2a9d5c", "#dc3c3d", "#8a8a8a"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)


def fig_curve(out: Path):
    curve = pd.read_csv(out / "csv" / "limits_curve.csv")
    main = pd.read_csv(out / "csv" / "limits.csv")
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls=":", label="no better than random")
    for fam, col, lab in (("spc", BLUE, "within-σ limits (SPC / spec), k = 2…40"),
                          ("spat", ORANGE, "static PAT, m = 3…120 robust σ"),
                          ("dpat", GREEN, "dynamic PAT per week, m = 4…24")):
        c = curve[curve["family"] == fam].sort_values("overkill")
        ax.plot(c["overkill"], c["fail_capture"], color=col, lw=1.6, marker="o", ms=3, label=lab)
    marks = {"SPC ±3σ (Phase I limits)": "SPC ±3σ", "Spec ±4σ, guard band 0σ": "spec ±4σ",
             "Spec ±4σ, guard band 1σ": "spec, 1σ guard band", "Static PAT ±6 robust σ": "static PAT ±6σ",
             "Dynamic PAT ±6σ per week": "dynamic PAT ±6σ"}
    groups: list[list] = []          # merge points closer than 3 % in both axes
    for r in main.itertuples():
        if r.limit not in marks:
            continue
        for g in groups:
            if abs(g[0] - r.overkill) < 0.03 and abs(g[1] - r.fail_capture) < 0.03:
                g[2].append(marks[r.limit])
                break
        else:
            groups.append([r.overkill, r.fail_capture, [marks[r.limit]]])
    for i, (x, y, names) in enumerate(sorted(groups, key=lambda g: -g[1])):
        ax.scatter(x, y, s=46, color=TEXT, zorder=5)
        ax.annotate(", ".join(names), (x, y), xytext=(-9, -3), textcoords="offset points",
                    fontsize=8, ha="right", va="center",
                    bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85})
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Overkill: pass runs rejected (later period)")
    ax.set_ylabel("Fail capture: fail runs rejected")
    ax.set_title("Limits from the first 30 % of runs, run rejected if ANY sensor fails")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig6_limits_overkill_vs_capture.png")
    plt.close(fig)


def fig_sensor_rates(out: Path):
    per = pd.read_csv(out / "csv" / "sensor_flag_rates.csv", index_col=0)
    floor = 1e-4
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for col, c in (("SPC ±3σ", BLUE), ("Static PAT ±6σ", ORANGE), ("Dynamic PAT ±6σ", GREEN)):
        v = np.sort(per[col].to_numpy())
        ax.step(np.maximum(v, floor), np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1.8,
                label=f"{col}: median {np.median(v):.2%}, {np.mean(v == 0):.0%} never flag, "
                      f"{np.mean(v > 0.05):.0%} flag > 5 % of runs")
    ax.axvline(0.0027, color=TEXT_2, ls=":", lw=1)
    ax.annotate("0.27 % = 3σ rate for\nstable normal data", (0.0029, 0.03), fontsize=7.5, color=TEXT_2)
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.8, 1)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(["0 (none)", "0.1%", "1%", "10%", "100%"])
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Share of later runs a sensor flags (log scale)")
    ax.set_ylabel("Share of sensors (cumulative)")
    ax.set_title("Per-sensor flag rate after the reference period")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=1)
    fig.set_size_inches(7.2, 5.0)
    fig.tight_layout()
    fig.savefig(out / "fig7_sensor_flag_rates.png")
    plt.close(fig)


def fig_v2(out: Path):
    tbl = pd.read_csv(out / "csv" / "limits_rebaseline.csv")
    tbl = tbl[tbl["limit"].isin(["Static PAT ±6σ", "SPC ±3σ"])].copy()
    setups = list(dict.fromkeys(tbl["setup"]))
    short = {s: s.replace(" → rest", "").replace("A: first 30 %", "Limits: first 30 %")
             .replace("B: runs 30–50%", "Limits: runs 30–50 %") for s in setups}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    for ax, lim in zip(axes, ["Static PAT ±6σ", "SPC ±3σ"]):
        d = tbl[tbl["limit"] == lim].set_index("setup").loc[setups]
        y = np.arange(len(setups))[::-1]
        ax.barh(y + 0.18, d["overkill"], height=0.34, color=RED, label="overkill (pass runs rejected)")
        ax.barh(y - 0.18, d["fail_capture"], height=0.34, color=BLUE, label="fail capture")
        for yy, (o, c, n) in zip(y, d[["overkill", "fail_capture", "sensors"]].to_numpy()):
            ax.annotate(f" {o:.0%}", (o, yy + 0.18), va="center", fontsize=8)
            ax.annotate(f" {c:.0%}   ({int(n)} sensors)", (c, yy - 0.18), va="center", fontsize=8, color=TEXT_2)
        ax.set_yticks(np.arange(len(setups))[::-1])
        ax.set_yticklabels([short[s] for s in setups], fontsize=8.5)
        ax.set_xlim(0, 1.25)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PCT)
        ax.set_title(lim)
        ax.grid(axis="y", visible=False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Static PAT and SPC limits on all sensors vs matched sensors only (run rejected if any sensor fails)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "fig9_matched_vs_all_sensors.png")
    plt.close(fig)


def fig_matching(out: Path):
    t = pd.read_csv(out / "csv" / "matching.csv").set_index("feature")
    raw = pd.read_csv(out / "example_sensors.csv")
    order = ["matched", "mean shift", "spread / shape change", "inconclusive"]
    cnt = t["verdict"].value_counts().reindex(order, fill_value=0)
    prac = t.groupby("verdict")["practically_same"].sum().reindex(order, fill_value=0)
    # examples: one per verdict where raw values exist (matched first, then shifts, then spread)
    avail = [f for f in raw.columns if f in t.index
             and raw[f].nunique() >= 50 and np.ptp(np.nanpercentile(raw[f], [2, 98])) > 0]
    show = []
    for v in ["matched", "mean shift", "spread / shape change"]:
        cand = [f for f in avail if t.loc[f, "verdict"] == v and f not in show]
        if v == "mean shift":
            cand = sorted(cand, key=lambda f: -abs(t.loc[f, "d"]))[:2]
        elif v == "spread / shape change":
            cand = sorted([f for f in cand if abs(t.loc[f, "d"]) < 0.1 and 1 / 3 <= t.loc[f, "var_ratio"] <= 3],
                          key=lambda f: t.loc[f, "ks_stat"], reverse=True)[:1]
        else:
            cand = cand[:1]
        show += cand
    fig = plt.figure(figsize=(3.2 + 2.6 * len(show), 4.0))
    gs = fig.add_gridspec(1, 1 + len(show), width_ratios=[1.6] + [1] * len(show), wspace=0.3)
    ax = fig.add_subplot(gs[0])
    cols = {"matched": GREEN, "mean shift": RED, "spread / shape change": ORANGE, "inconclusive": GRAY}
    yy = np.arange(len(order))[::-1]
    ax.barh(yy, cnt[order], color=[cols[o] for o in order])
    ax.barh(yy, prac[order], color="white", alpha=0.45, hatch="////", edgecolor="white", lw=0)
    for y0, o in zip(yy, order):
        ax.annotate(f" {cnt[o]}" + (f"  ({prac[o]} practically same)" if cnt[o] and o != "mean shift" else ""),
                    (cnt[o], y0), va="center", fontsize=8.5)
    ax.set_yticks(yy)
    ax.set_yticklabels([o.replace("spread / shape change", "spread / shape\nchange") for o in order], fontsize=9)
    ax.set_xlim(0, cnt.max() * 1.7)
    ax.set_title(f"{len(t)} sensors,\nfirst 30 % vs later runs", fontsize=10.5)
    ax.text(0, -0.2, "hatched = |d| < 0.2 and sd ratio 0.8–1.25", transform=ax.transAxes, fontsize=7.5, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    for j, f in enumerate(show):
        a2 = fig.add_subplot(gs[j + 1])
        a = raw.loc[raw["period"] == "reference", f].dropna()
        b = raw.loc[raw["period"] == "later", f].dropna()
        lo, hi = np.percentile(np.r_[a, b], [2, 98])
        bins = np.linspace(lo, hi, 35)
        a2.hist(a[a.between(lo, hi)], bins=bins, density=True, alpha=0.55, color=BLUE, label="first 30 %")
        a2.hist(b[b.between(lo, hi)], bins=bins, density=True, alpha=0.55, color=ORANGE, label="later")
        a2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        r = t.loc[f]
        a2.set_title(f"{f}: {r['verdict'].replace(' / shape', '')}", fontsize=9.5)
        a2.set_xlabel(f"d = {r['d']:+.2f}, sd ratio {r['var_ratio']:.2f}\n(central 96 % of values shown)", fontsize=7.5)
        a2.set_yticks([])
        a2.tick_params(axis="x", labelsize=7.5)
        a2.grid(visible=False)
        if j == 0:
            a2.legend(fontsize=7.5, loc="upper right")
    fig.subplots_adjust(left=0.14, right=0.98, top=0.86, bottom=0.22)
    fig.savefig(out / "fig8_matching.png")
    plt.close(fig)


def fig_pruning(out: Path):
    import json
    path = pd.read_csv(out / "csv" / "reduction_pruning_path.csv")
    res = json.loads((out / "csv" / "reduction_result.json").read_text())
    full_val = res["val_auc_by_C"][str(res["C"])] if str(res["C"]) in res["val_auc_by_C"] else max(res["val_auc_by_C"].values())
    n_all, n_dedup, k = res["items_total"], res["clusters"], res["k_selected"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axhspan(0.45, 0.55, color=GRID, alpha=0.6, lw=0)
    ax.axhline(0.5, color=TEXT_2, lw=1)
    ax.annotate("AUC 0.5 = random", (n_all * 0.98, 0.5), xytext=(0, 3), textcoords="offset points",
                fontsize=7.5, color=TEXT_2, ha="right")
    ax.plot(path["k"], path["val_auc"], color=BLUE, marker="o", ms=3, lw=1.5, label="after merging redundant sensors")
    ax.scatter([n_all], [full_val], color=TEXT, zorder=5, label=f"all {n_all} sensors (AUC {full_val:.2f})")
    ax.axhline(full_val - 0.01, color=ORANGE, ls=":", lw=1.2, label="stop rule: AUC ≥ all-sensor AUC − 0.01")
    ax.axvline(k, color=ORANGE, lw=1)
    ax.annotate(f" selected {k}", (k, 0.66), fontsize=8.5, color=ORANGE, va="top")
    ax.set_xscale("log")
    ax.set_ylim(0.4, 0.67)
    ax.set_xlabel("Sensors kept (log scale)")
    ax.set_ylabel("Validation ROC AUC")
    ax.set_title(f"{n_all} → {n_dedup} (redundancy) → {k} (model weight): validation AUC is noise around 0.5,\n"
                 "so every subset passes the stop rule and the model-based selection means nothing", fontsize=10)
    ax.legend(loc="lower left", fontsize=7.8, ncol=1)
    fig.tight_layout()
    fig.savefig(out / "fig10_pruning_path.png")
    plt.close(fig)


def main(out: str):
    o = Path(out)
    fig_curve(o)
    fig_sensor_rates(o)
    if (o / "csv" / "limits_rebaseline.csv").exists():
        fig_v2(o)
    fig_matching(o)
    if (o / "csv" / "reduction_pruning_path.csv").exists():
        fig_pruning(o)
    print("figures written to", o)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "output_limits")
