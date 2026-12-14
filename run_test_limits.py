"""Test limits and guard bands, test-list reduction and period matching on SECOM.

    python run_test_limits.py --data data/secom.data --labels data/secom_labels.data --out output_limits

Test limits: fit on the reference period (first 30 % of runs), scored on the later 70 %:
    SPC (center +/- 3 within-sigma), static PAT (robust mean +/- 6 robust sigma, AEC-Q001
    style), dynamic PAT (per week), assumed spec with guard bands 0-2 sigma.
    A run is rejected if ANY sensor is outside its limits. Limits are then re-fit on a later
    window and applied to matched sensors only, and compared with random sensor subsets of
    the same size.
Test-list reduction: train on the first 60 % of runs, test on the last 40 %.
    1) merge redundant sensors (|Spearman rho| >= 0.9), 2) prune low-weight sensors from a
    logistic model (a validation slice decides how far), 3) compare full vs reduced set on
    the test runs with a paired bootstrap, and check that PAT rejects the same runs.
Matching: reference period vs later period, per sensor KS + Brown-Forsythe + TOST
    equivalence (+/- 0.5 pooled sd), Benjamini-Hochberg across sensors.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limits_lib as pl  # noqa: E402
import secom_lib as sl  # noqa: E402

BLUE, ORANGE, GREEN, RED = "#257de0", "#f47230", "#2a9d5c", "#dc3c3d"
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False, "figure.dpi": 150,
})
PCT = matplotlib.ticker.PercentFormatter(1.0)


# ================================================================ test limits

def c1_core(ref, ev, st, sensors, label):
    """Score the named limits on `ev` with limits from `ref`, restricted to `sensors`."""
    sensors = pl.usable(st, "spc").intersection(pl.usable(st, "spat")).intersection(pd.Index(sensors))
    s = st.loc[sensors]
    y = ev["fail"]
    rows = []
    lo, hi = pl.static_limits(s, "spc", 3)
    rows.append({"setup": label, "limit": "SPC ±3σ", **pl.score(pl.flag_matrix(ev, lo, hi), y)})
    for g in (0, 1):
        lo, hi = pl.static_limits(s, "spec", g)
        rows.append({"setup": label, "limit": f"Spec ±4σ, guard band {g}σ", **pl.score(pl.flag_matrix(ev, lo, hi), y)})
    slo, shi = pl.static_limits(s, "spat", 6)
    rows.append({"setup": label, "limit": "Static PAT ±6σ", **pl.score(pl.flag_matrix(ev, slo, shi), y)})
    rows.append({"setup": label, "limit": "Dynamic PAT ±6σ",
                 **pl.score(pl.dynamic_pat(ev, sensors, slo, shi, 6), y)})
    return pd.DataFrame(rows)


def run_c1(ref, ev, st, out):
    common = pl.usable(st, "spc").intersection(pl.usable(st, "spat"))
    st = st.loc[common]
    y = ev["fail"]
    rows, flags_named = [], {}

    def add(name, family, m, flags):
        r = {"limit": name, "family": family, "m": m, **pl.score(flags, y)}
        rows.append(r)
        return r

    lo, hi = pl.static_limits(st, "spc", 3)
    flags_named["SPC ±3σ"] = pl.flag_matrix(ev, lo, hi)
    add("SPC ±3σ (Phase I limits)", "spc", 3, flags_named["SPC ±3σ"])
    for g in (0, 0.5, 1, 1.5, 2):
        lo, hi = pl.static_limits(st, "spec", g)
        add(f"Spec ±4σ, guard band {g}σ", "spec", g, pl.flag_matrix(ev, lo, hi))
    slo, shi = pl.static_limits(st, "spat", 6)
    flags_named["Static PAT ±6σ"] = pl.flag_matrix(ev, slo, shi)
    add("Static PAT ±6 robust σ", "spat", 6, flags_named["Static PAT ±6σ"])
    flags_named["Dynamic PAT ±6σ"] = pl.dynamic_pat(ev, common, slo, shi, 6)
    add("Dynamic PAT ±6σ per week", "dpat", 6, flags_named["Dynamic PAT ±6σ"])
    main = pd.DataFrame(rows)

    # sweeps for the overkill-vs-capture curve
    curve = []
    for fam, ms in (("spc", np.r_[2:6:0.5, 6:16:1, 16:41:4]), ("spat", np.r_[3:10:1, 10:41:2, 45:121:5])):
        for m in ms:
            lo, hi = pl.static_limits(st, fam, m)
            curve.append({"family": fam, "m": m, **pl.score(pl.flag_matrix(ev, lo, hi), y)})
    for m in (4, 5, 6, 8, 10, 12, 16, 24):
        curve.append({"family": "dpat", "m": m, **pl.score(pl.dynamic_pat(ev, common, slo, shi, m), y)})
    curve = pd.DataFrame(curve)

    # per-sensor flag rate later (alarm flood view)
    per = pd.DataFrame({k: v.mean() for k, v in flags_named.items()})
    per["sigma_ratio_ref"] = st["sigma_overall"] / st["sigma_within"]

    # same rules, scored only on sensors whose reference period was stable (sigma ratio < 1.3)
    stable = per.index[per["sigma_ratio_ref"] < 1.3]
    stable_rows = []
    for name, fl in flags_named.items():
        stable_rows.append({"limit": name, **pl.score(fl[stable], y)})
    stable_tbl = pd.DataFrame(stable_rows)

    # synthetic-style sanity numbers that also hold on real data
    single = {"normal_theory_3sigma": 2 * (1 - 0.99865), "normal_theory_6sigma": 2 * 9.87e-10}

    fig_c1_curve(curve, main, out)
    fig_c1_sensor_rates(per, out)
    return {"sensors": len(common), "n_eval": len(ev), "fails_eval": int(y.sum()), "main": main,
            "curve": curve, "per_sensor": per, "stable": stable_tbl, "n_stable": len(stable), **single}


def fig_c1_curve(curve, main, out):
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls=":", label="no better than random")
    for fam, col, lab in (("spc", BLUE, "within-σ limits (SPC / spec), k = 2…40"),
                          ("spat", ORANGE, "static PAT, m = 3…120 robust σ"),
                          ("dpat", GREEN, "dynamic PAT per week, m = 4…24")):
        c = curve[curve["family"] == fam].sort_values("overkill")
        ax.plot(c["overkill"], c["fail_capture"], color=col, lw=1.6, marker="o", ms=3, label=lab)
    marks = {"SPC ±3σ (Phase I limits)": "SPC ±3σ", "Spec ±4σ, guard band 0σ": "spec, no guard band",
             "Spec ±4σ, guard band 1σ": "spec, 1σ guard band", "Static PAT ±6 robust σ": "static PAT ±6σ",
             "Dynamic PAT ±6σ per week": "dynamic PAT ±6σ"}
    pts = {}
    for r in main.itertuples():
        if r.limit in marks:
            pts.setdefault((round(r.overkill, 4), round(r.fail_capture, 4)), []).append(marks[r.limit])
    for (x, y), names in pts.items():
        ax.scatter(x, y, s=46, color=TEXT, zorder=5)
        ha, dx = ("right", -8) if x > 0.7 else ("left", 8)
        ax.annotate(" = ".join(names), (x, y), xytext=(dx, -12), textcoords="offset points", fontsize=8, ha=ha)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Overkill: pass runs rejected (later period)")
    ax.set_ylabel("Fail capture: fail runs rejected")
    ax.set_title("Run rejected if ANY sensor is outside its limit")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig6_limits_overkill_vs_capture.png")
    plt.close(fig)


def fig_c1_sensor_rates(per, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for col, c in (("SPC ±3σ", BLUE), ("Static PAT ±6σ", ORANGE), ("Dynamic PAT ±6σ", GREEN)):
        v = np.sort(per[col].to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=c, lw=1.8,
                label=f"{col}: median {np.median(v):.1%}, {np.mean(v > 0.05):.0%} of sensors > 5 %")
    ax.axvline(0.0027, color=TEXT_2, ls=":", lw=1)
    ax.annotate(" 0.27 % = expected 3σ rate\n for stable normal data", (0.0027, 0.08), fontsize=7.5, color=TEXT_2)
    ax.set_xscale("symlog", linthresh=0.001)
    ax.xaxis.set_major_formatter(PCT)
    ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("Share of later runs this sensor flags")
    ax.set_ylabel("Share of sensors (cumulative)")
    ax.set_title("Per-sensor flag rate after the reference period")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig7_sensor_flag_rates.png")
    plt.close(fig)


# ================================================================ test-list reduction

def model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))


def run_c2(df, kept, st, out, seed):
    train, test = pl.time_split(df, 0.6)
    fit, val = pl.time_split(train, 0.75)
    feats = [f for f in kept if train[f].std() > 0]
    Xtr, Xte, Xfit, Xval = pl.impute_median(train, test, fit, val, feats=feats)
    ytr, yte = train["fail"].to_numpy(), test["fail"].to_numpy()
    yfit, yval = fit["fail"].to_numpy(), val["fail"].to_numpy()

    # regularization chosen on the validation slice (full sensor set)
    cs = [0.003, 0.01, 0.03, 0.1, 0.3]
    val_auc = {c: roc_auc_score(yval, model(c).fit(Xfit, yfit).predict_proba(Xval)[:, 1]) for c in cs}
    C = max(val_auc, key=val_auc.get)

    # redundancy (train only)
    cl = pl.redundancy_clusters(Xtr, 0.9)
    assoc = pl.auc_assoc(Xtr, ytr)
    reps = pl.pick_representatives(cl, train[feats].isna().mean(), assoc)
    r2 = []
    for _, members in cl.groupby(cl).groups.items():
        rep = [m for m in members if m in reps][0]
        for m in members:
            if m != rep:
                r2.append(stats_r2(Xtr[rep], Xtr[m]))

    # then prune by |standardized coefficient|, 10 % per step, judged on validation AUC
    path, cur = [], list(reps)
    while len(cur) >= 5:
        mdl = model(C).fit(Xfit[cur], yfit)
        a = roc_auc_score(yval, mdl.predict_proba(Xval[cur])[:, 1])
        path.append({"k": len(cur), "val_auc": a})
        w = np.abs(mdl[-1].coef_[0])
        drop = max(1, int(len(cur) * 0.1))
        cur = [cur[i] for i in np.argsort(w)[drop:]]
    path = pd.DataFrame(path)
    full_val = val_auc[C]
    ok = path[path["val_auc"] >= full_val - 0.01]
    k_sel = int(ok["k"].min()) if len(ok) else len(reps)
    # rebuild the selected set deterministically along the same path
    cur = list(reps)
    while len(cur) > k_sel:
        w = np.abs(model(C).fit(Xfit[cur], yfit)[-1].coef_[0])
        drop = max(1, int(len(cur) * 0.1))
        cur = [cur[i] for i in np.argsort(w)[drop:]]
    selected = cur

    # final: fit on all training runs, score test once
    res, scores, thr = {}, {}, {}
    for name, cols in (("full", feats), ("dedup", reps), ("reduced", selected)):
        m = model(C).fit(Xtr[cols], ytr)
        s_tr, s_te = m.predict_proba(Xtr[cols])[:, 1], m.predict_proba(Xte[cols])[:, 1]
        t = np.quantile(s_te[yte == 0], 0.90)  # same overkill for every model: 10 % of test pass runs
        cap, ok_ = pl.capture_at(s_te, yte, t)
        res[name] = {"items": len(cols), "test_auc": roc_auc_score(yte, s_te),
                     "test_ap": average_precision_score(yte, s_te), "capture_at_10pct_overkill": cap,
                     "overkill_test": ok_}
        scores[name], thr[name] = s_te, t

    auc_m = lambda yy, s, t: roc_auc_score(yy, s)  # noqa: E731
    cap_m = lambda yy, s, t: (s[yy == 1] >= np.quantile(s[yy == 0], 0.90)).mean()  # noqa: E731
    boot = {f"{k}_{met}": pl.paired_bootstrap(yte, scores["full"], scores[k], thr["full"], thr[k], fn, 1000, seed)
            for k in ("dedup", "reduced") for met, fn in (("auc", auc_m), ("capture", cap_m))}

    # PAT on the reduced sensor set: does it still reject the same test runs?
    common = pl.usable(st, "spat")
    full_set = [f for f in feats if f in common]
    red_set = [f for f in selected if f in common]
    ded_set = [f for f in reps if f in common]
    slo, shi = pl.static_limits(st.loc[full_set], "spat", 6)
    F = pl.flag_matrix(test, slo, shi)
    rej_full = F.any(axis=1)
    pat = {}
    for name, cols in (("dedup", ded_set), ("reduced", red_set)):
        rej = F[cols].any(axis=1)
        pat[name] = {"pat_sensors": len(cols), "rejected_full": int(rej_full.sum()),
                     "kept_of_full": float(rej[rej_full].mean()) if rej_full.any() else np.nan,
                     "new_escapes": int((rej_full & ~rej & (test["fail"] == 1)).sum()),
                     "fails_rejected_full": int((rej_full & (test["fail"] == 1)).sum())}

    fig_c2(path, full_val, k_sel, len(feats), len(reps), out)
    return {"n_train": len(train), "fails_train": int(ytr.sum()), "n_test": len(test), "fails_test": int(yte.sum()),
            "C": C, "val_auc_by_C": val_auc, "items_total": len(feats), "clusters": int(cl.nunique()),
            "cluster_sizes": cl.value_counts().value_counts().sort_index().to_dict(),
            "median_r2_removed": float(np.median(r2)) if r2 else np.nan, "n_removed_redundant": len(r2),
            "k_selected": k_sel, "selected": selected, "reps": reps, "path": path, "results": res, "boot": boot, "pat": pat,
            "test_start": str(test["time"].iloc[0])}


def stats_r2(a, b):
    r = np.corrcoef(a.rank(), b.rank())[0, 1]
    return r * r


def fig_c2(path, full_val, k_sel, n_all, n_dedup, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(path["k"], path["val_auc"], color=BLUE, marker="o", ms=3, lw=1.5, label="after merging redundant sensors")
    ax.scatter([n_all], [full_val], color=TEXT, zorder=5, label=f"all {n_all} sensors")
    ax.axhline(full_val - 0.01, color=TEXT_2, ls=":", lw=1)
    ax.annotate(" stop rule: validation AUC ≥ all-sensor AUC − 0.01", (path["k"].min(), full_val - 0.01),
                xytext=(0, -11), textcoords="offset points", fontsize=7.5, color=TEXT_2)
    ax.axvline(k_sel, color=ORANGE, lw=1.2)
    ax.annotate(f"  selected {k_sel}", (k_sel, ax.get_ylim()[1]), va="top", fontsize=8.5, color=ORANGE)
    ax.set_xscale("log")
    ax.set_xlabel("Sensors kept (log scale)")
    ax.set_ylabel("Validation ROC AUC")
    ax.set_title(f"Pruning path: {n_all} → {n_dedup} (redundancy) → {k_sel} (model weight)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig10_pruning_path.png")
    plt.close(fig)


# ================================================================ matching

def c3_core(ref, ev, kept, delta):
    rows = []
    for f in kept:
        a, b = ref[f].dropna().to_numpy(), ev[f].dropna().to_numpy()
        if len(a) < 20 or len(b) < 20 or a.std() == 0 or b.std() == 0:
            continue
        rows.append({"feature": f, **pl.match_sensor(a, b, delta)})
    t = pd.DataFrame(rows)
    for c in ("ks", "levene", "tost"):
        t[f"{c}_q"] = sl.bh_fdr(t[f"{c}_p"].to_numpy())
    t["verdict"] = t.apply(pl.classify_match, axis=1)
    # practical size, independent of p-values (large n makes tiny changes "significant")
    t["practically_same"] = (t["d"].abs() < 0.2) & t["var_ratio"].between(0.8, 1.25)
    return t


def run_c3(ref, ev, kept, out, delta):
    rows = []
    for f in kept:
        a, b = ref[f].dropna().to_numpy(), ev[f].dropna().to_numpy()
        if len(a) < 20 or len(b) < 20 or a.std() == 0 or b.std() == 0:
            continue
        rows.append({"feature": f, **pl.match_sensor(a, b, delta)})
    t = pd.DataFrame(rows)
    for c in ("ks", "levene", "tost"):
        t[f"{c}_q"] = sl.bh_fdr(t[f"{c}_p"].to_numpy())
    t["verdict"] = t.apply(pl.classify_match, axis=1)
    t["practically_same"] = (t["d"].abs() < 0.2) & t["var_ratio"].between(0.8, 1.25)
    fig_c3(t, ref, ev, out)
    return t


def fig_c3(t, ref, ev, out):
    order = ["matched", "mean shift", "spread / shape change", "inconclusive"]
    cnt = t["verdict"].value_counts().reindex(order, fill_value=0)
    show = [f for f in ("f059", "f103") if f in set(t["feature"])]
    mt = t[t["verdict"] == "matched"].sort_values("ks_stat")
    if len(mt):
        show.append(mt["feature"].iloc[len(mt) // 2])
    fig = plt.figure(figsize=(10, 3.6))
    gs = fig.add_gridspec(1, 1 + len(show), width_ratios=[1.3] + [1] * len(show))
    ax = fig.add_subplot(gs[0])
    ax.barh(order[::-1], cnt[order[::-1]], color=[TEXT_2, ORANGE, RED, GREEN])
    for i, v in enumerate(cnt[order[::-1]]):
        ax.annotate(f" {v}", (v, i), va="center", fontsize=9)
    ax.set_title(f"{len(t)} sensors, reference vs later")
    ax.grid(axis="y", visible=False)
    for j, f in enumerate(show):
        a2 = fig.add_subplot(gs[j + 1])
        a, b = ref[f].dropna(), ev[f].dropna()
        lo, hi = np.percentile(np.r_[a, b], [0.5, 99.5])
        bins = np.linspace(lo, hi, 35)
        a2.hist(a, bins=bins, density=True, alpha=0.55, color=BLUE, label="reference")
        a2.hist(b, bins=bins, density=True, alpha=0.55, color=ORANGE, label="later")
        r = t.set_index("feature").loc[f]
        a2.set_title(f"{f}: {r['verdict']}", fontsize=9.5)
        a2.set_xlabel(f"d = {r['d']:+.2f}, sd ratio {r['var_ratio']:.2f}", fontsize=8)
        a2.set_yticks([])
        a2.grid(visible=False)
        if j == 0:
            a2.legend(fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig8_matching.png")
    plt.close(fig)


# ================================================================ report

def fmt_pct(x):
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def write_summary(df, kept, lim_res, red_res, match_res, delta, out):
    L = ["# Summary: test limits, test-list reduction and matching (generated by run_test_limits.py)", "",
         f"- Runs {len(df):,}, fails {int(df['fail'].sum())}; sensors kept (data-quality rule) {len(kept)}.", "",
         "## Test limits (fit on first 30 % of runs, scored on the later 70 %)", "",
         f"- Scored runs: {lim_res['n_eval']} ({lim_res['fails_eval']} fails). Sensors with usable sigma in both "
         f"families: {lim_res['sensors']}. A run is rejected if any sensor is outside its limit.", "",
         lim_res["main"][["limit", "sensors", "reject_rate", "overkill", "fail_capture", "escapes", "fail_rate_rejected",
                     "fail_rate_passed", "fisher_p", "median_sensor_flag_rate"]].round(4).to_markdown(index=False), "",
         f"Stable-reference sensors only (σ overall / σ within < 1.3): {lim_res['n_stable']} sensors", "",
         lim_res["stable"][["limit", "sensors", "overkill", "fail_capture", "escapes", "fisher_p"]].round(4)
         .to_markdown(index=False), "",
         "## Test-list reduction (train first 60 %, test last 40 %)", "",
         f"- Train {red_res['n_train']} runs ({red_res['fails_train']} fails); test {red_res['n_test']} runs "
         f"({red_res['fails_test']} fails), test starts {red_res['test_start']}.",
         f"- Logistic C chosen on validation: {red_res['C']} (val AUC by C: "
         f"{', '.join(f'{k}: {v:.3f}' for k, v in red_res['val_auc_by_C'].items())}).",
         f"- Redundancy (|ρ| ≥ 0.9): {red_res['items_total']} sensors → {red_res['clusters']} clusters; "
         f"{red_res['n_removed_redundant']} removed, median ρ² to their kept representative {red_res['median_r2_removed']:.3f}.",
         f"- Cluster sizes (size: count): {red_res['cluster_sizes']}",
         f"- Model pruning kept {red_res['k_selected']} sensors: {', '.join(sorted(red_res['selected']))}",
         ("- WARNING: all-sensor validation AUC is below 0.6, so the stop rule cannot tell subsets apart; "
          "do not report the model-based selection." if max(red_res["val_auc_by_C"].values()) < 0.6 else ""), "",
         pd.DataFrame(red_res["results"]).T.round(4).to_markdown(), "",
         "Paired bootstrap (1,000 resamples of test runs, class counts kept), reduced − full:", "",
         pd.DataFrame(red_res["boot"]).T.round(4).to_markdown(), "",
         "Static PAT ±6σ on the reduced sensor set vs all sensors (test runs):", "",
         pd.DataFrame(red_res["pat"]).T.to_markdown(), "",
         f"## Matching: reference vs later (TOST margin ±{delta} pooled sd, BH q < 0.05)", "",
         match_res["verdict"].value_counts().to_markdown(), "",
         f"Practically the same (|d| < 0.2 and sd ratio 0.8–1.25), by verdict:", "",
         pd.crosstab(match_res["verdict"], match_res["practically_same"]).to_markdown(), "",
         match_res.set_index("feature").loc[[f for f in ("f059", "f103", "f247", "f519") if f in set(match_res["feature"])],
                                     ["d", "var_ratio", "ks_q", "levene_q", "tost_q", "verdict"]].round(4)
         .to_markdown(), ""]
    rebase_tbl, rebase_match, pv = red_res["rebase_table"], red_res["rebase_match"], red_res["pat_rebase"]
    L += ["## Re-baselined limits and matched-only sensors", "",
          rebase_tbl[["setup", "limit", "sensors", "overkill", "fail_capture", "escapes", "fisher_p",
              "median_sensor_flag_rate"]].round(4).to_markdown(index=False), "",
          "Matching, re-baseline window vs rest:", "", rebase_match["verdict"].value_counts().to_markdown(), "",
          "Control: static PAT ±6σ on 500 random sensor subsets of the same size as the matched set:", "",
          red_res["ctrl"].round(4).to_markdown(index=False), "",
          "Test-list reduction: PAT retention with re-baselined static PAT ±6σ (test runs):", "",
          pd.Series(pv).to_frame("value").to_markdown(), ""]
    (out / "summary_test_limits.md").write_text("\n".join(L))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/secom.data")
    ap.add_argument("--labels", default="data/secom_labels.data")
    ap.add_argument("--out", default="output_limits")
    ap.add_argument("--ref-frac", type=float, default=0.3)
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--rebase-end", type=float, default=0.5, help="re-baseline window = runs ref-frac..rebase-end")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "csv").mkdir(parents=True, exist_ok=True)

    df, feats = sl.load(args.data, args.labels)
    df = df.copy()
    df["week"] = df["time"].dt.to_period("W-MON")
    _, kept = sl.quality(df, feats)
    ref, ev = pl.time_split(df, args.ref_frac)
    st = pl.sensor_stats(ref, kept)

    lim_res = run_c1(ref, ev, st, out)
    red_res = run_c2(df, kept, st, out, args.seed)
    match_res = run_c3(ref, ev, kept, out, args.delta)

    # ---- re-baseline: limits only transfer to a period that matches the period they came from
    n = len(df)
    ref2, ev2 = df.iloc[int(round(n * args.ref_frac)):int(round(n * args.rebase_end))], \
        df.iloc[int(round(n * args.rebase_end)):]
    st2 = pl.sensor_stats(ref2, kept)
    rebase_match = c3_core(ref2, ev2, kept, args.delta)
    matched_a = match_res.loc[match_res["verdict"] == "matched", "feature"]
    matched_b = rebase_match.loc[rebase_match["verdict"] == "matched", "feature"]
    rebase_tbl = pd.concat([
        c1_core(ref, ev, st, kept, "A: first 30 % → rest, all sensors"),
        c1_core(ref, ev, st, matched_a, "A: first 30 % → rest, matched sensors only"),
        c1_core(ref2, ev2, st2, kept, f"B: runs 30–{args.rebase_end:.0%} → rest, all sensors"),
        c1_core(ref2, ev2, st2, matched_b, f"B: runs 30–{args.rebase_end:.0%} → rest, matched sensors only"),
    ], ignore_index=True)
    # control: is "matched only" better than ANY subset of the same size? (run-level any-fail
    # overkill grows with the number of sensors, so fewer sensors alone lowers it)
    rng = np.random.default_rng(args.seed)
    ctrl = []
    for lab, r_, e_, s_, msel in (("A", ref, ev, st, matched_a), ("B", ref2, ev2, st2, matched_b)):
        pool = pl.usable(s_, "spc").intersection(pl.usable(s_, "spat"))
        msel = pool.intersection(pd.Index(msel))
        lo_, hi_ = pl.static_limits(s_.loc[pool], "spat", 6)
        Fall = pl.flag_matrix(e_, lo_, hi_)
        yv = e_["fail"].to_numpy().astype(bool)
        obs = Fall[msel].any(axis=1).to_numpy()
        draws = []
        for _ in range(500):
            cols = rng.choice(pool, len(msel), replace=False)
            rj = Fall[cols].any(axis=1).to_numpy()
            draws.append((rj[~yv].mean(), rj[yv].mean()))
        draws = np.array(draws)
        ctrl.append({"setup": lab, "sensors": len(msel), "matched_overkill": obs[~yv].mean(),
                     "random_overkill_median": np.median(draws[:, 0]),
                     "random_overkill_p05": np.percentile(draws[:, 0], 5),
                     "random_overkill_p95": np.percentile(draws[:, 0], 95),
                     "share_random_at_or_below_matched": float(np.mean(draws[:, 0] <= obs[~yv].mean())),
                     "matched_capture": obs[yv].mean(), "random_capture_median": np.median(draws[:, 1])})
    ctrl = pd.DataFrame(ctrl)
    ctrl.to_csv(out / "csv" / "limits_random_subset_control.csv", index=False)
    red_res["ctrl"] = ctrl
    rebase_tbl.to_csv(out / "csv" / "limits_rebaseline.csv", index=False)
    rebase_match.to_csv(out / "csv" / "matching_rebaseline_window.csv", index=False)

    # PAT retention for the reduced list with the re-baselined limits (test runs lie inside ev2)
    train, test = pl.time_split(df, 0.6)
    common2 = [f for f in pl.usable(st2, "spat") if f in set(train.columns)]
    slo, shi = pl.static_limits(st2.loc[common2], "spat", 6)
    F = pl.flag_matrix(test, slo, shi)
    rej_full = F.any(axis=1)
    reps_set = [f for f in red_res["reps"] if f in common2]
    rej_d = F[reps_set].any(axis=1)
    red_res["pat_rebase"] = {"pat_sensors_full": len(common2), "pat_sensors_dedup": len(reps_set),
                    "rejected_full": int(rej_full.sum()), "reject_rate_full": float(rej_full.mean()),
                    "kept_of_full": float(rej_d[rej_full].mean()) if rej_full.any() else float("nan"),
                    "new_escapes": int((rej_full & ~rej_d & (test["fail"] == 1)).sum()),
                    "sensor_flags_full": int(F.to_numpy().sum()),
                    "sensor_flags_on_removed": int(F.drop(columns=reps_set).to_numpy().sum())}
    red_res["rebase_table"], red_res["rebase_match"] = rebase_tbl, rebase_match

    lim_res["main"].to_csv(out / "csv" / "limits.csv", index=False)
    lim_res["curve"].to_csv(out / "csv" / "limits_curve.csv", index=False)
    lim_res["per_sensor"].to_csv(out / "csv" / "sensor_flag_rates.csv")
    red_res["path"].to_csv(out / "csv" / "reduction_pruning_path.csv", index=False)
    match_res.to_csv(out / "csv" / "matching.csv", index=False)
    (out / "csv" / "reduction_result.json").write_text(json.dumps(
        {k: v for k, v in red_res.items() if k not in ("path", "rebase_table", "rebase_match", "ctrl")}, indent=2, default=float))
    cont = [f for f in match_res["feature"] if df[f].nunique() >= 50]     # continuous sensors only for examples
    mt = match_res[(match_res["verdict"] == "matched") & match_res["practically_same"] & match_res["feature"].isin(cont)].sort_values("ks_stat")
    ex_match = mt["feature"].iloc[[len(mt) // 2]].tolist() if len(mt) else []
    sp = match_res[(match_res["verdict"] == "spread / shape change") & (match_res["d"].abs() < 0.1)
            & match_res["var_ratio"].between(1 / 3, 3) & match_res["feature"].isin(cont)]
    ex_spread = sp.sort_values("ks_stat", ascending=False)["feature"].head(1).tolist()
    examples = ["f059", "f103"] + ex_match + ex_spread + [f for f in red_res["selected"][:5] if f not in ("f059", "f103")]
    examples = list(dict.fromkeys(examples))
    examples = [f for f in examples if f in df.columns]
    df.assign(period=np.where(df.index < len(ref), "reference", "later"), week=df["week"].astype(str))[
        ["sample_id", "time", "week", "period", "fail"] + examples].to_csv(out / "example_sensors.csv", index=False)
    print(write_summary(df, kept, lim_res, red_res, match_res, args.delta, out))
    import make_figures_limits
    make_figures_limits.main(str(out))


if __name__ == "__main__":
    main()
