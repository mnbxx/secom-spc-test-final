"""Synthetic SECOM-format data with KNOWN test-limit signals, to test run_test_limits.py.

Starts from make_synthetic_secom.py, then plants:
  limits    f410-f419  pure N(0,1) sensors: SPC +/-3 sigma should flag ~0.27 %, PAT +/-6 sigma ~0 %
       f500-f504  outlier fails: 15 later fail runs get a +10 sigma value on one of these
                  sensors -> static PAT must reject those 15 runs
  reduction f300-f309  one redundant cluster: f301-f309 are monotone copies of f300 (+ tiny noise)
                  -> redundancy step must keep exactly one of them
  matching  f400  mean +1 sd after the first 30 % of runs        -> "mean shift"
       f401  sd x 2 after the first 30 %, same mean          -> "spread / shape change"
       f402  unchanged N(0,1)                                -> "matched"
Never report results from this data.

    python make_synthetic_limits.py data/synth
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("--base-generator", default=str(Path(__file__).resolve().parent / "make_synthetic_secom.py"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    subprocess.run([sys.executable, a.base_generator, a.prefix], check=True)
    dpath, lpath = f"{a.prefix}_secom.data", f"{a.prefix}_secom_labels.data"
    X = pd.read_csv(dpath, sep=r"\s+", header=None, na_values=["NaN"], engine="python").to_numpy()
    lab = [ln.split(" ", 1) for ln in Path(lpath).read_text().splitlines() if ln.strip()]
    times = pd.to_datetime([t.strip().strip('"') for _, t in lab], dayfirst=True)
    order = np.argsort(times.values, kind="stable")           # time order, as the pipeline sorts it
    fail = np.array([int(v) == 1 for v, _ in lab])
    n = len(X)
    rng = np.random.default_rng(a.seed)
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    later = rank >= int(round(n * 0.3))

    for j in range(410, 420):
        X[:, j] = rng.normal(0, 1, n)
    for j in range(500, 505):
        X[:, j] = 20 + rng.normal(0, 1, n)
    cand = np.where(later & fail)[0]
    hit = rng.choice(cand, min(15, len(cand)), replace=False)
    for i, row in enumerate(hit):
        X[row, 500 + i % 5] = 30.0                              # +10 sigma
    base = rng.normal(0, 1, n)
    for k, j in enumerate(range(300, 310)):
        X[:, j] = (k + 1) * base + 5 * k + rng.normal(0, 0.02, n)
    X[:, 400] = rng.normal(0, 1, n) + later * 1.0
    X[:, 401] = rng.normal(0, 1, n) * np.where(later, 2.0, 1.0)
    X[:, 402] = rng.normal(0, 1, n)

    with open(dpath, "w") as fh:
        for row in X:
            fh.write(" ".join("NaN" if np.isnan(v) else f"{v:.5f}" for v in row) + "\n")
    Path(f"{a.prefix}_planted_outlier_rows.txt").write_text("\n".join(map(str, sorted(hit))))
    print(f"planted test-limit signals; outlier fail rows: {len(hit)}")


if __name__ == "__main__":
    main()
