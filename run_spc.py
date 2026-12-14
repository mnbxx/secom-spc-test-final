"""SPC and process capability on SECOM fab sensor data.

    python run_spc.py --data data/secom.data --labels data/secom_labels.data --out output

Steps
  1. data quality   drop features with > 50 % missing or constant values
  2. screening      Mann-Whitney U pass vs fail on all runs pooled, Benjamini-Hochberg FDR;
                    then the same comparison WITHIN each week only (van Elteren test), so a
                    feature that just tracks time while the fail rate changes drops out
  3. SPC            I-MR charts: Phase I limits from the first 30 % of runs (time order),
                    Western Electric rules, a baseline-stability check, R1-only alarm rates
                    with within- and overall-sigma limits, and the size and direction of the
                    mean shift
  4. capability     Cp / Cpk / Pp / Ppk with ASSUMED spec limits (SECOM has none):
                    baseline mean -/+ k x baseline within-sigma (k = 4), plus a percentile
                    Ppk that does not assume normal data
  5. OOC vs fail    fail rate of out-of-control vs in-control runs (Fisher exact), and the
                    fail rate of the baseline period vs the later period
  6. exports        CSVs, figures, summary.md, results_numbers.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import secom_lib as sl  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
OOC_RED, FAIL_MARK = "#dc3c3d", "#191919"
TEXT, TEXT_2, GRID, BASE_FILL = "#191919", "#666666", "#e6e6e6", "#f2f2f2"

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})


def pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def pval(p) -> str:
    return "n/a" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def num(x, fmt=".2f") -> str:
    return "n/a" if pd.isna(x) else format(x, fmt)


# ---------------------------------------------------------------- figures

def fig_fail_over_time(df: pd.DataFrame, pf: dict, out: Path) -> pd.DataFrame:
    wk = (df.set_index("time")["fail"].resample("W-MON", label="left", closed="left")
          .agg(["count", "sum"]).rename(columns={"count": "runs", "sum": "fails"}))
    wk = wk[wk["runs"] > 0]
    wk["fail_rate"] = wk["fails"] / wk["runs"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(wk.index, wk["fail_rate"], width=5, color=BLUE, align="edge")
    for i, r in enumerate(wk.itertuples()):
        ax.annotate(f"{r.runs}", (r.Index + pd.Timedelta(days=2.5), r.fail_rate), xytext=(0, 2),
                    textcoords="offset points", ha="center", fontsize=7, color=TEXT_2)
    ax.axvline(pf["baseline_end"], color=TEXT, linewidth=1, linestyle="--")
    ax.annotate(f"  baseline (first 30 % of runs): {pf['fail_rate_baseline']:.1%} fail  |  "
                f"later: {pf['fail_rate_later']:.1%}", (pf["baseline_end"], ax.get_ylim()[1] * 0.97),
                fontsize=8.5, color=TEXT, va="top")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Weekly fail rate ({len(df):,} runs, {int(df['fail'].sum())} fails; number = runs that week)")
    ax.set_ylabel("Fail rate")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "fig1_fail_rate_over_time.png")
    plt.close(fig)
    return wk.reset_index()


def fig_screening(scr: pd.DataFrame, out: Path, n: int = 15) -> None:
    """Cliff's delta on all runs pooled vs within the same week, for the top pooled features."""
    top = scr.head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(top) + 1.6))
    y = np.arange(len(top))
    h = 0.38
    ax.barh(y + h / 2, top["cliffs_delta"], height=h - 0.04, color=BLUE, label="all runs pooled")
    ax.barh(y - h / 2, top["delta_within"], height=h - 0.04, color=ORANGE, label="within the same week")
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    lim = max(0.1, np.nanmax(np.abs(top[["cliffs_delta", "delta_within"]].to_numpy())) * 1.45)
    ax.set_xlim(-lim, lim)
    for yi, (d1, d2, q2) in enumerate(zip(top["cliffs_delta"], top["delta_within"], top["q_within"])):
        edge = np.nanmax([d1, d2, 0])
        tag = "survives" if q2 < 0.05 else "drops"
        ax.annotate(f"within-week q={q2:.3f} ({tag})", (edge, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=TEXT if q2 < 0.05 else TEXT_2)
    ax.set_yticks(y, top["feature"])
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Top {len(top)} features (pooled ranking): does the pass/fail gap hold within the same week?",
                 pad=24)
    ax.legend(ncols=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0), fontsize=8.5)
    ax.set_xlabel("Cliff's delta  (> 0: fail runs read higher)")
    fig.tight_layout()
    fig.savefig(out / "fig2_top_features_fail_vs_pass.png")
    plt.close(fig)


def fig_imr(s: pd.DataFrame, lim: sl.IMR, out: Path, stab: dict) -> Path:
    f = lim.feature
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, height_ratios=[2.2, 1])
    x = np.arange(len(s))
    for ax in (ax1, ax2):
        ax.axvspan(-0.5, lim.n_baseline - 0.5, color=BASE_FILL, zorder=0)
    ax1.plot(x, s[f], color=BLUE, linewidth=0.8, marker="o", markersize=2.2, zorder=2)
    for y, style in ((lim.center, "-"), (lim.ucl, "--"), (lim.lcl, "--")):
        ax1.axhline(y, color=TEXT_2, linewidth=1, linestyle=style, zorder=1)
    for y, name in ((lim.ucl, "UCL"), (lim.lcl, "LCL")):
        ax1.annotate(name, (len(s) - 1, y), xytext=(6, 2), textcoords="offset points", fontsize=8,
                     color=TEXT_2, va="bottom", ha="left", annotation_clip=False)
    o = s["ooc"].to_numpy()
    ax1.scatter(x[o], s.loc[o, f], s=22, color=OOC_RED, zorder=3, label="out of control (WE rules)")
    fl = s["fail"].to_numpy() == 1
    ymin = ax1.get_ylim()[0]
    ax1.scatter(x[fl], np.full(fl.sum(), ymin), marker="|", s=60, color=FAIL_MARK, zorder=3, label="fail run")
    ax1.set_ylim(bottom=ymin)
    flag = "" if stab["baseline_stable"] else "  — baseline NOT stable"
    ax1.set_title(f"I-MR chart: {f}   (shaded = baseline; σ overall / σ within = "
                  f"{stab['sigma_ratio_baseline']:.2f}{flag})")
    ax1.set_ylabel("Value")
    ax1.legend(loc="upper left", ncols=2, fontsize=8, bbox_to_anchor=(0, 1.0))
    ax2.plot(x, s["mr"], color=BLUE, linewidth=0.8)
    ax2.axhline(lim.mr_bar, color=TEXT_2, linewidth=1)
    ax2.axhline(lim.mr_ucl, color=TEXT_2, linewidth=1, linestyle="--")
    m = s["mr_ooc"].to_numpy()
    ax2.scatter(x[m], s.loc[m, "mr"], s=16, color=OOC_RED, zorder=3)
    ax2.set_ylabel("Moving range")
    ax2.set_xlabel("Run order (time)")
    fig.tight_layout()
    path = out / f"fig3_imr_{f}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_capability(s: pd.DataFrame, lim: sl.IMR, lsl: float, usl: float, caps: dict, out: Path) -> Path:
    f = lim.feature
    lo, hi = min(s[f].min(), lsl), max(s[f].max(), usl)
    bins = np.linspace(lo, hi, 40)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.8), sharex=True)
    for ax, ph, color in zip(axes, ("baseline", "later"), (BLUE, ORANGE)):
        v = s.loc[s["phase"] == ph, f]
        ax.hist(v, bins=bins, color=color, edgecolor="white", linewidth=0.8)
        for y, name in ((lsl, "LSL"), (usl, "USL")):
            ax.axvline(y, color=TEXT, linewidth=1, linestyle="--")
            ax.annotate(name, (y, ax.get_ylim()[1] * 0.92), xytext=(3, 0), textcoords="offset points",
                        fontsize=8, color=TEXT)
        c = caps[ph]
        ax.set_title(f"{ph}: n={c['n']}, Cpk={c['Cpk']:.2f}, Ppk={c['Ppk']:.2f}, "
                     f"Ppk(pct)={c['Ppk_pct']:.2f}, skew={c['skewness']:.1f}, out of spec {c['frac_out_of_spec']:.1%}",
                     fontsize=9.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("Runs")
    axes[1].set_xlabel(f"{f}   (spec limits are ASSUMED: baseline mean ± 4 within-sigma)")
    fig.tight_layout()
    path = out / f"fig4_capability_{f}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_ooc_fail(ov: pd.DataFrame, overall: float, out: Path) -> None:
    if ov.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.9))
    x = np.arange(len(ov))
    w = 0.36
    ax.bar(x - w / 2, ov["fail_rate_in_control"], width=w - 0.03, color=BLUE, label="in control")
    ax.bar(x + w / 2, ov["fail_rate_ooc"], width=w - 0.03, color=ORANGE, label="out of control")
    for i, r in enumerate(ov.itertuples()):
        top = np.nanmax([r.fail_rate_in_control, r.fail_rate_ooc])
        ptxt = pval(r.fisher_p)
        ptxt = f"p{ptxt}" if ptxt.startswith("<") else f"p={ptxt}"
        ax.annotate(f"{r.n_in_control} in / {r.n_ooc} OOC\n{ptxt}", (i, top), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=7.5, color=TEXT_2)
    ax.axhline(overall, color=TEXT, linewidth=1, linestyle="--", label=f"later-period fail rate {overall:.1%}")
    ax.set_xticks(x, ov["feature"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, max(0.05, np.nanmax(ov[["fail_rate_in_control", "fail_rate_ooc"]].to_numpy()) * 1.5))
    ax.grid(axis="x", visible=False)
    ax.set_title("Fail rate of out-of-control vs in-control runs (after baseline)")
    ax.set_ylabel("Fail rate")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out / "fig5_ooc_vs_fail.png")
    plt.close(fig)


# ---------------------------------------------------------------- reports

def write_reports(c: dict, out: Path, findings_path: Path, top: int) -> str:
    df, q, scr, cap, ov, wk, pf = (c[k] for k in
                                   ("df", "quality", "screening", "capability", "ooc", "weekly", "phase_fail"))
    n_pooled = int((scr["q_value"] < 0.05).sum())
    n_within = int((scr["q_within"] < 0.05).sum())
    pooled_sig = set(scr.loc[scr["q_value"] < 0.05, "feature"])
    within_sig = set(scr.loc[scr["q_within"] < 0.05, "feature"])
    dropped = q["drop_reason"].value_counts()

    cols = ["feature", "n_pass", "n_fail", "median_pass", "median_fail", "cliffs_delta", "q_value",
            "delta_within", "q_within", "weeks_used"]
    summary = "\n".join([
        "# Summary: SPC and capability (generated by run_spc.py)", "",
        f"- Runs: {len(df):,} ({df['time'].min():%Y-%m-%d} to {df['time'].max():%Y-%m-%d}); "
        f"fails: {int(df['fail'].sum())} ({df['fail'].mean():.1%})",
        f"- Baseline (first 30 % of runs) fail rate {pf['fail_rate_baseline']:.1%} "
        f"({pf['fails_baseline']}/{pf['n_baseline']}) vs later {pf['fail_rate_later']:.1%} "
        f"({pf['fails_later']}/{pf['n_later']}), Fisher p {pval(pf['fisher_p'])}",
        f"- Features: {len(q)} total; dropped {int((q['drop_reason'] != '').sum())} "
        f"({', '.join(f'{v} {k}' for k, v in dropped.items() if k)}); kept {len(c['kept'])}",
        f"- Significant at FDR q < 0.05: all runs pooled {n_pooled}; within week {n_within}; "
        f"in both {len(pooled_sig & within_sig)}",
        "", "## Screening, top 15 by the pooled test", "",
        scr[cols].head(15).round({"median_pass": 4, "median_fail": 4, "cliffs_delta": 3, "delta_within": 3,
                                  "q_value": 4, "q_within": 4}).to_markdown(index=False),
        "", "## Charted features", "", cap.round(3).to_markdown(index=False),
        "", "## OOC vs fail", "", ov.round(4).to_markdown(index=False), "",
    ])
    (out / "summary.md").write_text(summary)

    fd = [
        "# Key numbers: SPC and capability on SECOM (generated by run_spc.py)", "",
        "Interpretation: FINDINGS_spc.md.", "",
        "## Data used",
        f"- {len(df):,} production runs, {int(df['fail'].sum())} fails ({df['fail'].mean():.1%}), "
        f"{df['time'].min():%Y-%m-%d} to {df['time'].max():%Y-%m-%d}.",
        f"- {len(q)} sensor features; {len(c['kept'])} kept after dropping "
        f"{int((q['drop_reason'] != '').sum())} with > 50 % missing or constant values.", "",
        "## 1. Fail rate over time (fig1)",
        f"- Weekly fail rate ranged {wk['fail_rate'].min():.1%}–{wk['fail_rate'].max():.1%} "
        f"(overall {df['fail'].mean():.1%}).",
        f"- First 30 % of runs (to {pf['baseline_end']:%Y-%m-%d}): {pf['fail_rate_baseline']:.1%} fail "
        f"({pf['fails_baseline']}/{pf['n_baseline']}); later runs: {pf['fail_rate_later']:.1%} "
        f"({pf['fails_later']}/{pf['n_later']}); Fisher p {pval(pf['fisher_p'])}.", "",
        "## 2. Which features separate fail from pass? (fig2)",
        f"- All runs pooled: {n_pooled} features at FDR q < 0.05.",
        f"- Pass vs fail compared only within the same week (van Elteren test): {n_within} features.",
        f"- In both: {len(pooled_sig & within_sig)}. Only pooled (likely time-confounded): {len(pooled_sig - within_sig)}. "
        f"Only within week: {len(within_sig - pooled_sig)}.", "",
        "| feature | pooled delta | pooled q | within-week delta | within-week q | verdict |", "|---|---|---|---|---|---|",
    ]
    show = scr[(scr["q_value"] < 0.05) | (scr["q_within"] < 0.05)].head(15)
    for r in show.itertuples():
        verdict = ("both" if r.q_value < 0.05 and r.q_within < 0.05
                   else "pooled only - time-confounded?" if r.q_value < 0.05 else "within-week only")
        fd.append(f"| {r.feature} | {r.cliffs_delta:+.2f} | {r.q_value:.3f} | {num(r.delta_within, '+.2f')} | "
                  f"{num(r.q_within, '.3f')} | {verdict} |")
    fd += ["",
           "## 3. Control charts (fig3)",
           "- Phase I limits use the first 30 % of each feature's runs. 'σ ratio' = baseline overall σ / "
           "within σ (MR̄/1.128): near 1 means a stable baseline; above 1.3 means the baseline itself drifts, "
           "so within-σ limits are too tight.", "",
           "| feature | chosen by | σ ratio (baseline) | OOC after baseline, WE rules | R1 only, within-σ limits | "
           "R1 only, overall-σ limits | mean shift (σ) |",
           "|---|---|---|---|---|---|---|"]
    for r in cap.itertuples():
        fd.append(f"| {r.feature} | {r.chosen_by} | {r.sigma_ratio_baseline:.2f}"
                  f"{'' if r.baseline_stable else ' (not stable)'} | {r.ooc_rate_later:.1%} | "
                  f"{r.r1_rate_later_within:.1%} | {r.r1_rate_later_overall:.1%} | {r.shift_sigma:+.2f} |")
    fd += ["", "(R1 = one point beyond 3σ. Mean shift = later mean − baseline mean, in baseline overall σ; "
           "sign gives the direction.)", "",
           "## 4. Capability with assumed spec limits (fig4)",
           "- Spec limits are ASSUMED (SECOM has none): baseline mean ± 4 × baseline within-σ, so baseline Cp "
           "is 1.33 by construction. Ppk(pct) uses the 0.135 / 50 / 99.865 percentiles and does not assume "
           "normal data.", "",
           "| feature | Cpk base → later | Ppk base → later | Ppk(pct) base → later | skew later | "
           "out of spec later |", "|---|---|---|---|---|---|"]
    for r in cap.itertuples():
        fd.append(f"| {r.feature} | {r.Cpk_baseline:.2f} → {r.Cpk_later:.2f} | {r.Ppk_baseline:.2f} → "
                  f"{r.Ppk_later:.2f} | {r.Ppk_pct_baseline:.2f} → {r.Ppk_pct_later:.2f} | "
                  f"{r.skew_later:.2f} | {r.out_of_spec_later:.1%} |")
    fd += ["",
           "## 5. Do out-of-control runs fail more often? (fig5)",
           f"- Context: the later period's overall fail rate is {pf['fail_rate_later']:.1%}.", "",
           "| feature | in-control runs | fail rate in control | OOC runs | fail rate OOC | Fisher p |",
           "|---|---|---|---|---|---|"]
    for r in ov.itertuples():
        fd.append(f"| {r.feature} | {r.n_in_control} | {pct(r.fail_rate_in_control)} | {r.n_ooc} | "
                  f"{pct(r.fail_rate_ooc)} | {pval(r.fisher_p)} |")
    fd += ["",
           "## Limits",
           "- SECOM features are anonymized: no names, units or process step, so causes cannot be named.",
           "- Spec limits are assumed; Cpk / Ppk assume roughly normal data (see skewness and Ppk(pct)).",
           "- Within-week comparison removes trends between weeks, not changes inside a week.",
           "- Features were screened against fail labels on the full data set (exploratory, not a validated "
           "predictor); FDR controls false discoveries but does not prove cause."]
    findings = "\n".join(fd)
    findings_path.write_text(findings)
    return summary


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/secom.data")
    ap.add_argument("--labels", default="data/secom_labels.data")
    ap.add_argument("--out", default="output")
    ap.add_argument("--top", type=int, default=4, help="time-adjusted features to chart")
    ap.add_argument("--baseline-frac", type=float, default=0.3)
    ap.add_argument("--spec-k", type=float, default=4.0)
    ap.add_argument("--findings", default="results_numbers.md")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "csv").mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("fig*.png")) + list((out / "csv").glob("spc_*.csv")):
        old.unlink()  # charted features can change between runs

    df, feats = sl.load(args.data, args.labels)
    df["week"] = df["time"].dt.to_period("W-MON")
    q, kept = sl.quality(df, feats)
    q.to_csv(out / "csv" / "quality.csv")
    scr = sl.screen_within(df, sl.screen(df, kept))
    scr.to_csv(out / "csv" / "screening.csv", index=False)
    pf = sl.phase_fail(df, args.baseline_frac)
    wk = fig_fail_over_time(df, pf, out)
    wk.to_csv(out / "csv" / "weekly_fail.csv", index=False)
    fig_screening(scr, out)

    # chart: up to --top features that survive the within-week test, plus the two strongest
    # pooled-only features so the contrast is visible
    within = scr[scr["q_within"] < 0.05].sort_values("p_within")
    pooled_only = scr[(scr["q_value"] < 0.05) & ~(scr["q_within"] < 0.05)]
    plan = [(f, "within-week") for f in within["feature"]] [: args.top * 3]
    plan += [(f, "pooled only") for f in pooled_only["feature"]]
    if not len(within) and not len(pooled_only):
        plan = [(f, "strongest, not significant") for f in scr["feature"]]

    cap_rows, ov_rows, n_by = [], [], {}
    for f, by in plan:
        limit = args.top if by != "pooled only" else 2
        if n_by.get(by, 0) >= limit:
            continue
        s, lim = sl.spc_table(df, f, args.baseline_frac)
        if lim.sigma_within <= 0 or s[f].nunique() < 10:
            continue  # discrete or stuck sensor: an I-MR chart is not meaningful
        n_by[by] = n_by.get(by, 0) + 1
        s.to_csv(out / "csv" / f"spc_{f}.csv", index=False)
        lsl, usl = lim.center - args.spec_k * lim.sigma_within, lim.center + args.spec_k * lim.sigma_within
        caps = {ph: sl.capability(s.loc[s["phase"] == ph, f].to_numpy(), lsl, usl) for ph in ("baseline", "later")}
        stab = sl.baseline_stability(s, f, lim)
        later = s[s["phase"] == "later"]
        rules = later.loc[later["ooc"], "rule"].str.split(",").explode()
        row = scr.loc[scr["feature"] == f].iloc[0]
        cap_rows.append({
            "feature": f, "chosen_by": by, "q_value": row["q_value"], "q_within": row["q_within"],
            "n_baseline": lim.n_baseline, "center": lim.center, "sigma_within": lim.sigma_within,
            "LSL_assumed": lsl, "USL_assumed": usl, **stab,
            "n_ooc_later": int(later["ooc"].sum()), "ooc_rate_later": later["ooc"].mean(),
            "top_rule": rules.value_counts().index[0] if len(rules) else "-",
            **{f"{k}_{ph}": caps[ph][k] for ph in ("baseline", "later")
               for k in ("Cpk", "Ppk", "Ppk_pct", "frac_out_of_spec")},
            "out_of_spec_later": caps["later"]["frac_out_of_spec"], "skew_later": caps["later"]["skewness"],
        })
        ov_rows.append({"feature": f, "chosen_by": by, **sl.ooc_vs_fail(s)})
        fig_imr(s, lim, out, stab)
        fig_capability(s, lim, lsl, usl, caps, out)

    cap, ov = pd.DataFrame(cap_rows), pd.DataFrame(ov_rows)
    cap.to_csv(out / "csv" / "capability.csv", index=False)
    ov.to_csv(out / "csv" / "ooc_vs_fail.csv", index=False)
    fig_ooc_fail(ov, pf["fail_rate_later"], out)

    export_feats = list(dict.fromkeys(cap["feature"].tolist() + scr["feature"].head(10).tolist()))
    df[["sample_id", "time", "week", "fail"] + export_feats].assign(week=lambda d: d["week"].astype(str)) \
        .to_csv(out / "top_features.csv", index=False)

    ctx = {"df": df, "quality": q, "kept": kept, "screening": scr, "capability": cap, "ooc": ov,
           "weekly": wk, "phase_fail": pf}
    print(write_reports(ctx, out, Path(args.findings), args.top))
    print(f"\ncharted: {', '.join(f'{r.feature} ({r.chosen_by})' for r in cap.itertuples())}"
          f"\n-> {out}/ and {args.findings}")


if __name__ == "__main__":
    main()
