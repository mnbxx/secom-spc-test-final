"""Shared library: SECOM loading, data quality, fail screening, I-MR SPC, capability.

SECOM (UCI #179): 1,567 production runs x 590 process sensor features.
  secom.data         one run per line, space-separated, missing = NaN
  secom_labels.data  one line per run: -1 (pass) or 1 (fail), then a quoted date-time
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

D2 = 1.128      # d2 constant for moving range of 2 (sigma_within = MRbar / d2)
D4 = 3.267      # D4 constant: MR chart UCL = D4 * MRbar


# ---------------------------------------------------------------- loading

def load(data_path: str, labels_path: str) -> tuple[pd.DataFrame, list[str]]:
    """Return one row per run sorted by time: sample_id, time, fail, f000..f589."""
    X = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan"], engine="python")
    feats = [f"f{i:03d}" for i in range(X.shape[1])]
    X.columns = feats

    rows = []
    pat = re.compile(r'^\s*(-?1)\s+"?([^"]+?)"?\s*$')
    with open(labels_path) as fh:
        for line in fh:
            if not line.strip():
                continue
            m = pat.match(line)
            if not m:
                raise ValueError(f"unexpected label line: {line!r}")
            rows.append((int(m.group(1)), m.group(2)))
    if len(rows) != len(X):
        raise ValueError(f"{len(rows)} labels but {len(X)} data rows")
    lab = pd.DataFrame(rows, columns=["label", "time_raw"])
    lab["time"] = pd.to_datetime(lab["time_raw"], dayfirst=True)

    df = pd.concat([pd.Series(np.arange(len(X)), name="sample_id"), lab[["time"]],
                    (lab["label"] == 1).astype(int).rename("fail"), X], axis=1)
    df = df.sort_values(["time", "sample_id"], kind="stable").reset_index(drop=True)
    return df, feats


# ---------------------------------------------------------------- data quality

def quality(df: pd.DataFrame, feats: list[str], max_missing: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    q = pd.DataFrame({
        "missing_frac": df[feats].isna().mean(),
        "n_unique": df[feats].nunique(dropna=True),
        "std": df[feats].std(skipna=True),
    })
    q["drop_reason"] = ""
    q.loc[q["missing_frac"] > max_missing, "drop_reason"] = f"missing > {max_missing:.0%}"
    q.loc[(q["drop_reason"] == "") & ((q["n_unique"] <= 1) | (q["std"].fillna(0) == 0)), "drop_reason"] = "constant"
    kept = q.index[q["drop_reason"] == ""].tolist()
    return q, kept


# ---------------------------------------------------------------- fail screening

def bh_fdr(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def screen(df: pd.DataFrame, feats: list[str], min_fail: int = 10) -> pd.DataFrame:
    """Compare each feature between pass and fail runs (Mann-Whitney U).

    cliffs_delta in [-1, 1]: > 0 means fail runs tend to have higher values.
    """
    out = []
    for f in feats:
        sub = df[[f, "fail"]].dropna()
        xf, xp = sub.loc[sub["fail"] == 1, f], sub.loc[sub["fail"] == 0, f]
        if len(xf) < min_fail or len(xp) < min_fail:
            continue
        u, p = stats.mannwhitneyu(xf, xp, alternative="two-sided")
        out.append({"feature": f, "n_pass": len(xp), "n_fail": len(xf),
                    "median_pass": xp.median(), "median_fail": xf.median(),
                    "cliffs_delta": 2 * u / (len(xf) * len(xp)) - 1, "p_value": p})
    res = pd.DataFrame(out)
    res["q_value"] = bh_fdr(res["p_value"].to_numpy())
    return res.sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------- SPC: I-MR chart

@dataclass
class IMR:
    feature: str
    center: float
    sigma_within: float
    mr_bar: float
    n_baseline: int
    baseline_end: pd.Timestamp

    @property
    def ucl(self) -> float:
        return self.center + 3 * self.sigma_within

    @property
    def lcl(self) -> float:
        return self.center - 3 * self.sigma_within

    @property
    def mr_ucl(self) -> float:
        return D4 * self.mr_bar


def imr_limits(s: pd.DataFrame, feature: str, baseline_frac: float) -> IMR:
    """Phase I limits from the first `baseline_frac` of non-missing runs (time order)."""
    n_base = max(20, int(round(len(s) * baseline_frac)))
    base = s[feature].iloc[:n_base].to_numpy()
    mr_bar = np.mean(np.abs(np.diff(base)))
    return IMR(feature, float(np.mean(base)), float(mr_bar / D2), float(mr_bar), n_base,
               s["time"].iloc[n_base - 1])


def western_electric(x: np.ndarray, c: float, sigma: float) -> pd.DataFrame:
    """Flag each point that completes a Western Electric rule.

    R1: one point beyond 3 sigma
    R2: 2 of 3 consecutive points beyond 2 sigma on the same side
    R3: 4 of 5 consecutive points beyond 1 sigma on the same side
    R4: 8 consecutive points on the same side of the center line
    """
    z = (x - c) / sigma
    n = len(z)
    flags = {k: np.zeros(n, dtype=bool) for k in ("R1", "R2", "R3", "R4")}
    flags["R1"] = np.abs(z) > 3
    for i in range(n):
        for side in (1, -1):
            w3 = z[max(0, i - 2): i + 1] * side
            if len(w3) == 3 and (w3 > 2).sum() >= 2 and w3[-1] > 2:
                flags["R2"][i] = True
            w5 = z[max(0, i - 4): i + 1] * side
            if len(w5) == 5 and (w5 > 1).sum() >= 4 and w5[-1] > 1:
                flags["R3"][i] = True
            w8 = z[max(0, i - 7): i + 1] * side
            if len(w8) == 8 and (w8 > 0).all():
                flags["R4"][i] = True
    f = pd.DataFrame(flags)
    f["ooc"] = f.any(axis=1)
    f["rule"] = f[["R1", "R2", "R3", "R4"]].apply(lambda r: ",".join(r.index[r]), axis=1)
    return f


def spc_table(df: pd.DataFrame, feature: str, baseline_frac: float) -> tuple[pd.DataFrame, IMR]:
    s = df[["sample_id", "time", "fail", feature]].dropna(subset=[feature]).reset_index(drop=True)
    lim = imr_limits(s, feature, baseline_frac)
    s["phase"] = np.where(s.index < lim.n_baseline, "baseline", "later")
    s["mr"] = s[feature].diff().abs()
    s["mr_ooc"] = s["mr"] > lim.mr_ucl
    s = pd.concat([s, western_electric(s[feature].to_numpy(), lim.center, lim.sigma_within)], axis=1)
    return s, lim


# ---------------------------------------------------------------- capability

def capability(x: np.ndarray, lsl: float, usl: float) -> dict:
    """Cp / Cpk use within sigma (MRbar/d2); Pp / Ppk use the overall standard deviation."""
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    s_within = np.mean(np.abs(np.diff(x))) / D2
    s_overall = x.std(ddof=1)
    return {
        "n": len(x), "mean": mu, "sigma_within": s_within, "sigma_overall": s_overall,
        "Cp": (usl - lsl) / (6 * s_within), "Cpk": min(usl - mu, mu - lsl) / (3 * s_within),
        "Pp": (usl - lsl) / (6 * s_overall), "Ppk": min(usl - mu, mu - lsl) / (3 * s_overall),
        "frac_out_of_spec": float(((x < lsl) | (x > usl)).mean()),
        "skewness": float(stats.skew(x)),
        "Ppk_pct": percentile_ppk(x, lsl, usl),
    }


def percentile_ppk(x: np.ndarray, lsl: float, usl: float) -> float:
    """Ppk without assuming normality: the 0.135 / 99.865 percentiles replace mean -/+ 3 sigma."""
    lo, med, hi = np.percentile(x, [0.135, 50, 99.865])
    up = (usl - med) / (hi - med) if hi > med else np.inf
    dn = (med - lsl) / (med - lo) if med > lo else np.inf
    return float(min(up, dn))


# ---------------------------------------------------------------- OOC vs fail

def ooc_vs_fail(s: pd.DataFrame) -> dict:
    """Fail rate of runs flagged out of control vs in control (later phase only)."""
    later = s[s["phase"] == "later"]
    a = later[later["ooc"]]
    b = later[~later["ooc"]]
    table = [[int(a["fail"].sum()), int(len(a) - a["fail"].sum())],
             [int(b["fail"].sum()), int(len(b) - b["fail"].sum())]]
    p = stats.fisher_exact(table)[1] if len(a) and len(b) else np.nan
    return {"n_ooc": len(a), "fail_rate_ooc": a["fail"].mean() if len(a) else np.nan,
            "n_in_control": len(b), "fail_rate_in_control": b["fail"].mean() if len(b) else np.nan,
            "fisher_p": p}


# ---------------------------------------------------------------- time effects

def phase_fail(df: pd.DataFrame, baseline_frac: float) -> dict:
    """Fail rate in the first `baseline_frac` of runs (time order) vs the rest."""
    n_base = int(round(len(df) * baseline_frac))
    b, l = df["fail"].iloc[:n_base], df["fail"].iloc[n_base:]
    table = [[int(b.sum()), int(len(b) - b.sum())], [int(l.sum()), int(len(l) - l.sum())]]
    return {"n_baseline": len(b), "fails_baseline": int(b.sum()), "fail_rate_baseline": b.mean(),
            "n_later": len(l), "fails_later": int(l.sum()), "fail_rate_later": l.mean(),
            "baseline_end": df["time"].iloc[n_base - 1], "fisher_p": stats.fisher_exact(table)[1]}


def stratified_compare(x: np.ndarray, fail: np.ndarray, strata: np.ndarray) -> dict:
    """Compare fail vs pass only WITHIN each stratum (week), then combine.

    delta_within: Cliff's delta counting only pairs from the same week.
    p_within:     van Elteren test (stratified Wilcoxon rank-sum), normal approximation.
    """
    num = var = dnum = dden = 0.0
    used = 0
    for h in np.unique(strata):
        m = (strata == h) & ~np.isnan(x)
        xs, ys = x[m], fail[m]
        nf = int(ys.sum()); n = len(ys); npass = n - nf
        if nf == 0 or npass == 0 or n < 3:
            continue
        r = stats.rankdata(xs)
        w_sum = r[ys == 1].sum()
        _, t = np.unique(xs, return_counts=True)
        tie = float((t ** 3 - t).sum())
        v = nf * npass / 12 * ((n + 1) - tie / (n * (n - 1)))
        wt = 1.0 / (n + 1)
        num += wt * (w_sum - nf * (n + 1) / 2)
        var += wt * wt * v
        u = w_sum - nf * (nf + 1) / 2
        dnum += 2 * u - nf * npass
        dden += nf * npass
        used += 1
    if dden == 0 or var <= 0:
        return {"delta_within": np.nan, "p_within": np.nan, "weeks_used": used}
    z = num / np.sqrt(var)
    return {"delta_within": dnum / dden, "p_within": float(2 * stats.norm.sf(abs(z))), "weeks_used": used}


def screen_within(df: pd.DataFrame, scr: pd.DataFrame, strata_col: str = "week") -> pd.DataFrame:
    """Add time-adjusted (within-week) columns to the screening table."""
    fail = df["fail"].to_numpy()
    strata = df[strata_col].astype(str).to_numpy()
    rows = [stratified_compare(df[f].to_numpy(dtype=float), fail, strata) for f in scr["feature"]]
    out = pd.concat([scr.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    ok = out["p_within"].notna()
    out["q_within"] = np.nan
    out.loc[ok, "q_within"] = bh_fdr(out.loc[ok, "p_within"].to_numpy())
    return out


def baseline_stability(s: pd.DataFrame, feature: str, lim: IMR) -> dict:
    """sigma_overall / sigma_within in the baseline: about 1 if stable, well above 1 if it drifts."""
    base = s.loc[s["phase"] == "baseline", feature]
    later = s.loc[s["phase"] == "later", feature]
    s_over = base.std(ddof=1)
    ratio = s_over / lim.sigma_within if lim.sigma_within > 0 else np.nan
    r1_within = (np.abs(later - lim.center) > 3 * lim.sigma_within).mean()
    r1_overall = (np.abs(later - lim.center) > 3 * s_over).mean()
    return {"sigma_ratio_baseline": ratio, "baseline_stable": bool(ratio < 1.3),
            "r1_rate_later_within": r1_within, "r1_rate_later_overall": r1_overall,
            "shift_sigma": (later.mean() - lim.center) / s_over if s_over > 0 else np.nan,
            "median_shift_sigma": (later.median() - base.median()) / s_over if s_over > 0 else np.nan}
