# SPC, test limits and matching on fab sensor data (SECOM)

Personal project on public data, developed September–December 2026 and uploaded to GitHub in
December 2026. It has two analyses of the same data.

- **SPC and capability** (`run_spc.py`, [FINDINGS_spc.md](FINDINGS_spc.md)): which sensors are linked to
  fail runs, whether they are in control, and how their capability changed.
- **Test limits, test-list reduction and matching** (`run_test_limits.py`,
  [FINDINGS_test_limits.md](FINDINGS_test_limits.md)): what the process drift does to limits set on
  earlier runs, whether duplicate measurements can be dropped, and which sensors still match between
  periods. SECOM is process-sensor data, not ATE test data, so this part demonstrates the methods.

## Results in short

Twenty sensors looked linked to fails when all runs were pooled, but the fail rate itself dropped from
12.3 % to 4.2 % in late August, and within the same week none held up. The control-chart alarm flood
(80–92 % of later runs) came from an unstable baseline.

Limits set on the first 30 % of runs rejected 88–100 % of later runs without picking out fails, because
68 % of sensors had changed. Limits applied only to still-matched sensors gave less than half the false
alarms of random sensor sets of the same size, but caught proportionally fewer fails too. Merging
duplicate sensors shortened the list by 43 % while PAT kept 98.8 % of its rejections, in a setting where
PAT rejected most runs anyway. Each result's caveats are in the findings files.

![Weekly fail rate](fig1_fail_rate_over_time.png)

## Data

SECOM (UCI Machine Learning Repository, dataset 179): 1,567 production runs from a semiconductor fab,
590 anonymized sensor features, a pass/fail label and a time stamp per run (104 fails). The data files are
not committed; download them into `data/`:

```bash
mkdir -p data
wget -q -O data/secom.zip https://archive.ics.uci.edu/static/public/179/secom.zip
unzip -o data/secom.zip -d data/
```

## Run

All files sit in the repository root; run the commands from there.

```bash
pip install -r requirements.txt

# SPC and capability: synthetic data with planted signals first, then real data
python make_synthetic_secom.py data/synthetic
python run_spc.py --data data/synthetic_secom.data --labels data/synthetic_secom_labels.data --out output/test
python run_spc.py --data data/secom.data --labels data/secom_labels.data --out output

# test limits, test-list reduction and matching: same pattern
python make_synthetic_limits.py data/synth
python run_test_limits.py --data data/synth_secom.data --labels data/synth_secom_labels.data --out output_limits_synth
python run_test_limits.py --data data/secom.data --labels data/secom_labels.data --out output_limits
```

`run_spc.py` options: `--top` features to chart (default 4), `--baseline-frac` share of runs used for
Phase I limits (default 0.3), `--spec-k` assumed spec half-width in baseline within-σ (default 4).
`run_test_limits.py` options: `--ref-frac` reference period (default 0.3), `--rebase-end` end of the
re-fit window (default 0.5), `--delta` TOST margin in pooled sd (default 0.5).
`make_figures_limits.py output_limits` redraws figures 6–10 from the output CSVs alone.

## Files

- `secom_lib.py`: loading, data quality, screening, I-MR SPC and capability, shared by both analyses
- `run_spc.py`, `make_synthetic_secom.py`: SPC and capability pipeline and its synthetic test data
- `limits_lib.py`, `run_test_limits.py`, `make_synthetic_limits.py`, `make_figures_limits.py`: limits,
  PAT, redundancy and matching
- `summary_spc.md`, `summary_test_limits.md`, `fig1`–`fig10`: outputs from the real-data runs

## Method notes

The SPC analysis drops sensors that are more than half missing or constant, screens pass against fail
with Mann-Whitney U and Benjamini-Hochberg FDR, then repeats the comparison within each week (van Elteren)
because the fail rate moves over time. I-MR charts use Phase I limits from the first 30 % of runs, with
σ = MR̄ / 1.128 and Western Electric rules, plus a check of baseline stability (overall σ / within σ).
Capability uses an assumed spec of baseline mean ± 4 within-σ, so baseline Cp is 1.33 by construction;
a percentile Ppk handles skewed sensors.

The test-limit analysis fits every limit and model on earlier runs and scores it on later runs, rejects a
run if any sensor is outside its limit, and checks claims of improvement against random sensor sets of
the same size. Details are in the methods part of each findings file.

## Limits

- Sensors are anonymized: no names, units or process steps, so no cause can be named.
- SECOM sensors are in-line process data and pass/fail is a final-test outcome, so the test-limit work is
  a parametric-screen exercise, not a production test program.
- Specs, pseudo-lots (weeks) and equal test times are assumptions.
- There are few fails in the later period, so confidence intervals are wide.
