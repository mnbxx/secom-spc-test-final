"""Test limits / guard bands, test-list reduction and period matching.

Builds on the SPC analysis (secom_lib.py, run_spc.py): same loading, same 446 kept sensors, same time-ordered
reference period (first 30 % of runs).

Ground rules
  * Every limit or model is fit on EARLIER runs and scored on LATER runs (the SPC analysis showed the
    fail rate itself drifts 12.3 % -> 4.2 %, so a random split would leak time).
  * SECOM has no spec limits, no lot IDs and no test times. Assumptions used here:
      spec limits   = reference mean +/- 4 x within-sigma (as in run_spc.py)
      pseudo-lot    = calendar week (W-MON)
      test time     = equal for every sensor, so "items removed" stands in for test time
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

D2 = 1.128
ROBUST_SIGMA_DIV = 1.35  # IQR / 1.35 = sigma for normal data (AEC-Q001 robust sigma)


# ---------------------------------------------------------------- splits

def time_split(df: pd.DataFrame, frac: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = int(round(len(df) * frac))
    return df.iloc[:n].copy(), df.iloc[n:].copy()


# ---------------------------------------------------------------- test limits

def sensor_stats(ref: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Per-sensor statistics from the reference period.

    center / sigma_within: I-MR definitions from run_spc.py (time order, missing values skipped)
    robust_mean / robust_sigma: AEC-Q001 static PAT, from reference PASS runs only
    """
    rows = []
    passing = ref[ref["fail"] == 0]
    for f in feats:
        x = ref[f].dropna().to_numpy()
        xp = passing[f].dropna().to_numpy()
        mr = np.mean(np.abs(np.diff(x))) if len(x) > 1 else np.nan
        q1, med, q3 = np.percentile(xp, [25, 50, 75]) if len(xp) else (np.nan,) * 3
        rows.append({"feature": f, "n_ref": len(x), "center": x.mean() if len(x) else np.nan,
                     "sigma_within": mr / D2, "sigma_overall": x.std(ddof=1) if len(x) > 1 else np.nan,
                     "robust_mean": med, "robust_sigma": (q3 - q1) / ROBUST_SIGMA_DIV,
                     "n_unique_ref": len(np.unique(x))})
    return pd.DataFrame(rows).set_index("feature")


def static_limits(st: pd.DataFrame, method: str, m: float) -> tuple[pd.Series, pd.Series]:
    """Lower / upper limits per sensor.

    spc   center +/- m x within-sigma            (the run_spc.py Phase I limits when m = 3)
    spat  robust mean +/- m x robust sigma       (AEC-Q001 static PAT when m = 6)
    spec  assumed spec (center +/- 4 within-sigma) tightened by a guard band of g sigma:
          center +/- (4 - g) x within-sigma; here m is the guard band g
    """
    if method == "spc":
        c, s, k = st["center"], st["sigma_within"], m
    elif method == "spat":
        c, s, k = st["robust_mean"], st["robust_sigma"], m
    elif method == "spec":
        c, s, k = st["center"], st["sigma_within"], 4.0 - m
    else:
        raise ValueError(method)
    return c - k * s, c + k * s


def usable(st: pd.DataFrame, method: str) -> pd.Index:
    """Sensors where a sigma-based limit makes sense (non-zero sigma, not a near-constant code)."""
    s = st["robust_sigma"] if method == "spat" else st["sigma_within"]
    return st.index[(s > 0) & np.isfinite(s) & (st["n_unique_ref"] >= 10)]


def flag_matrix(ev: pd.DataFrame, lo: pd.Series, hi: pd.Series) -> pd.DataFrame:
    """True where a run's value is outside [lo, hi]; missing values never flag."""
    X = ev[lo.index]
    return (X.lt(lo, axis=1) | X.gt(hi, axis=1)) & X.notna()


def dynamic_pat(ev: pd.DataFrame, feats: pd.Index, slo: pd.Series, shi: pd.Series,
                m: float = 6.0, min_lot: int = 30) -> pd.DataFrame:
    """AEC-Q001-style dynamic PAT per pseudo-lot (week).

    Within each lot, parts already outside static PAT limits are removed, then
    limits = lot mean +/- m x lot std of the remaining parts, never wider than static PAT.
    A run fails D-PAT if it is outside static OR dynamic limits. Lots smaller than
    `min_lot` keep static limits only.
    """
    out = flag_matrix(ev, slo[feats], shi[feats])
    for _, idx in ev.groupby("week").groups.items():
        if len(idx) < min_lot:
            continue
        X = ev.loc[idx, feats]
        inside = X.where(~out.loc[idx, feats])
        mu, sd = inside.mean(), inside.std(ddof=1)
        lo = np.maximum(mu - m * sd, slo[feats])
        hi = np.minimum(mu + m * sd, shi[feats])
        dyn = (X.lt(lo, axis=1) | X.gt(hi, axis=1)) & X.notna()
        out.loc[idx, feats] = out.loc[idx, feats] | dyn
    return out


def score(flags: pd.DataFrame, fail: pd.Series) -> dict:
    """Run-level result: a run is rejected if ANY sensor flags it."""
    rej = flags.any(axis=1).to_numpy()
    y = fail.to_numpy().astype(bool)
    n_pass, n_fail = int((~y).sum()), int(y.sum())
    tbl = [[int((rej & y).sum()), int((rej & ~y).sum())], [int((~rej & y).sum()), int((~rej & ~y).sum())]]
    return {"sensors": flags.shape[1], "rejected": int(rej.sum()), "reject_rate": rej.mean(),
            "overkill": tbl[0][1] / n_pass if n_pass else np.nan,          # pass runs rejected
            "fail_capture": tbl[0][0] / n_fail if n_fail else np.nan,      # fail runs rejected
            "escapes": tbl[1][0],                                          # fail runs passed
            "fail_rate_rejected": tbl[0][0] / max(1, rej.sum()),
            "fail_rate_passed": tbl[1][0] / max(1, (~rej).sum()),
            "fisher_p": stats.fisher_exact(tbl)[1] if rej.any() and (~rej).any() else np.nan,
            "median_sensor_flag_rate": float(np.median(flags.mean().to_numpy())) if flags.shape[1] else np.nan}


# ---------------------------------------------------------------- test-list reduction

def impute_median(train: pd.DataFrame, *others: pd.DataFrame, feats: list[str]):
    med = train[feats].median()
    return [d[feats].fillna(med) for d in (train, *others)]


def redundancy_clusters(Xtr: pd.DataFrame, thr: float = 0.9) -> pd.Series:
    """Cluster sensors whose |Spearman rho| >= thr (complete linkage: every pair in a cluster)."""
    rho = Xtr.rank().corr().abs().fillna(0).to_numpy().copy()
    np.fill_diagonal(rho, 1.0)
    d = squareform(1 - rho, checks=False)
    lab = fcluster(linkage(d, method="complete"), t=1 - thr, criterion="distance")
    return pd.Series(lab, index=Xtr.columns, name="cluster")


def pick_representatives(cl: pd.Series, missing: pd.Series, assoc: pd.Series) -> list[str]:
    """One sensor per cluster: fewest missing values, then strongest |association| with fail."""
    keep = []
    for _, members in cl.groupby(cl).groups.items():
        m = list(members)
        keep.append(sorted(m, key=lambda f: (round(missing[f], 3), -abs(assoc.get(f, 0))))[0])
    return keep


def auc_assoc(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """|AUC - 0.5| style association: Mann-Whitney AUC of each sensor vs fail (train only)."""
    r = X.rank().to_numpy()
    nf, npass = y.sum(), (~y.astype(bool)).sum()
    auc = (r[y == 1].sum(axis=0) - nf * (nf + 1) / 2) / (nf * npass)
    return pd.Series(auc - 0.5, index=X.columns)


def capture_at(scores: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float]:
    """(fail capture, overkill) when runs with score >= thr are rejected."""
    rej = scores >= thr
    return rej[y == 1].mean(), rej[y == 0].mean()


def paired_bootstrap(y: np.ndarray, s_full: np.ndarray, s_red: np.ndarray, thr_full: float, thr_red: float,
                     metric, n: int = 1000, seed: int = 0) -> dict:
    """Bootstrap the difference reduced - full of a metric on the same resampled runs."""
    rng = np.random.default_rng(seed)
    idx_f, idx_p = np.where(y == 1)[0], np.where(y == 0)[0]
    diffs = []
    for _ in range(n):
        b = np.r_[rng.choice(idx_f, len(idx_f)), rng.choice(idx_p, len(idx_p))]  # keep class counts
        diffs.append(metric(y[b], s_red[b], thr_red) - metric(y[b], s_full[b], thr_full))
    diffs = np.array(diffs)
    return {"diff": float(metric(y, s_red, thr_red) - metric(y, s_full, thr_full)),
            "ci_lo": float(np.percentile(diffs, 2.5)), "ci_hi": float(np.percentile(diffs, 97.5))}


# ---------------------------------------------------------------- matching

def tost_welch(a: np.ndarray, b: np.ndarray, margin: float) -> float:
    """Two one-sided Welch t tests: H0 |mean(b) - mean(a)| >= margin. Small p = equivalent."""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1) / na, b.var(ddof=1) / nb
    se = np.sqrt(va + vb)
    if se == 0:
        return 0.0 if abs(b.mean() - a.mean()) < margin else 1.0
    dfree = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    diff = b.mean() - a.mean()
    p_lo = stats.t.sf((diff + margin) / se, dfree)   # H0: diff <= -margin
    p_hi = stats.t.cdf((diff - margin) / se, dfree)  # H0: diff >= +margin
    return float(max(p_lo, p_hi))


def match_sensor(a: np.ndarray, b: np.ndarray, delta: float) -> dict:
    """Compare period A (reference) and period B for one sensor.

    d          mean shift in pooled-sd units (b - a)
    var_ratio  sd(b) / sd(a)
    ks_p       two-sample Kolmogorov-Smirnov (whole distribution)
    levene_p   Brown-Forsythe (median-centered Levene) test of equal spread
    tost_p     equivalence of means within +/- delta pooled sd
    """
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return {"n_a": len(a), "n_b": len(b), "d": (b.mean() - a.mean()) / sp if sp > 0 else np.nan,
            "var_ratio": b.std(ddof=1) / a.std(ddof=1) if a.std(ddof=1) > 0 else np.nan,
            "ks_stat": stats.ks_2samp(a, b).statistic, "ks_p": stats.ks_2samp(a, b).pvalue,
            "levene_p": stats.levene(a, b, center="median").pvalue,
            "tost_p": tost_welch(a, b, delta * sp) if sp > 0 else np.nan}


def classify_match(r: pd.Series, d_big: float = 0.5, q: float = 0.05) -> str:
    if r["tost_q"] < q and r["levene_q"] >= q and r["ks_q"] >= q:
        return "matched"
    if abs(r["d"]) >= d_big and r["ks_q"] < q:
        return "mean shift"
    if r["levene_q"] < q or r["ks_q"] < q:
        return "spread / shape change"
    return "inconclusive"
