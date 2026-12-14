"""Write synthetic files in the SECOM format, with known signals, to test the pipeline.

Planted signals (to check that the pipeline finds them):
  f059  mean shifts up after ~60 % of runs; high values raise the fail probability
  f103  fail runs read higher (association only, no drift)
  f021  slow upward drift that does NOT affect fails (out of control but harmless)
  f247  time confounder: falls over time while the fail rate also falls, but has no
        link to fails within the same week (the pooled test should flag it; the
        within-week test should drop it)

Never report results from this data.

    python make_synthetic_secom.py data/synthetic
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="writes <prefix>_secom.data and <prefix>_secom_labels.data")
    ap.add_argument("--n", type=int, default=1567)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    n, p = args.n, 590

    X = rng.normal(0, 1, (n, p)) * rng.uniform(0.5, 20, p) + rng.uniform(-50, 300, p)
    skewed = rng.choice(p, 60, replace=False)
    X[:, skewed] = np.exp(rng.normal(0, 0.6, (n, 60))) * rng.uniform(1, 10, 60)
    const = rng.choice(np.setdiff1d(np.arange(p), [21, 59, 103, 247]), 115, replace=False)
    X[:, const] = np.round(rng.uniform(0, 5, 115), 2)
    t = np.arange(n) / n

    X[:, 59] = 10 + rng.normal(0, 0.5, n) + np.where(t > 0.6, 0.9, 0.0)
    X[:, 21] = 50 + rng.normal(0, 1.0, n) + 4.0 * t
    z59 = (X[:, 59] - 10) / 0.5
    logit = -3.4 + 0.55 * np.clip(z59, -3, 4) + 1.9 * (t < 0.3)   # early period fails more
    fail = rng.random(n) < 1 / (1 + np.exp(-logit))
    X[:, 103] = 5 + rng.normal(0, 1, n) + 1.1 * fail
    X[:, 247] = 80 + 3.0 * (t < 0.3) + rng.normal(0, 1.0, n)   # steps down when the early period ends

    mostly_missing = rng.choice(np.setdiff1d(np.arange(p), np.r_[const, [21, 59, 103, 247]]), 30, replace=False)
    for j in mostly_missing:
        X[rng.random(n) < rng.uniform(0.55, 0.95), j] = np.nan
    X[rng.random((n, p)) < 0.01] = np.nan

    start = pd.Timestamp("2008-07-19 11:55:00")
    times = start + pd.to_timedelta(np.sort(rng.uniform(0, 90 * 24 * 3600, n)), unit="s")

    prefix = Path(args.prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{prefix}_secom.data", "w") as fh:
        for row in X:
            fh.write(" ".join("NaN" if np.isnan(v) else f"{v:.4f}" for v in row) + "\n")
    with open(f"{prefix}_secom_labels.data", "w") as fh:
        for f, tm in zip(fail, times):
            fh.write(f'{1 if f else -1} "{tm:%d/%m/%Y %H:%M:%S}"\n')
    print(f"wrote {n} runs, {fail.sum()} fails -> {prefix}_secom.data / {prefix}_secom_labels.data")


if __name__ == "__main__":
    main()
