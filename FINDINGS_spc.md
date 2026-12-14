# Findings: SPC and process capability on SECOM

Numbers come from `summary_spc.md`, written by `run_spc.py`.

## Data

SECOM has 1,567 production runs from 19 July to 17 October 2008, with 104 fails (6.6 %). Of 590 sensor
features, 144 were dropped (116 constant, 28 more than half missing), leaving 446. The first 30 % of
runs in time order serve as the baseline (Phase I) period.

## The fail rate itself changed over time

The baseline fail rate was 12.3 % (58 of 470 runs) against 4.2 % (46 of 1,097) afterwards, Fisher
p < 0.001. The drop is a step around the week of 25 August, with a short return to 8.8 % in the week of
29 September (`fig1_fail_rate_over_time.png`).

I found this only because the first results contradicted each other: runs flagged out of control
failed less often than in-control runs, and one sensor's Ppk rose while its chart was alarming. If "in
control" means "like the baseline" and the baseline failed more, the fail rate itself must have moved,
and the weekly fail rate confirmed it.

## Sensor links to fails were mostly time

Comparing pass and fail runs across all runs pooled (Mann-Whitney U with Benjamini-Hochberg FDR) gave 20
significant sensors. Any sensor that drifted over the same weeks as the fail rate would look linked to
fails this way, so I repeated the comparison within each week only (van Elteren test). No sensor stayed
significant.

The effect sizes (Cliff's delta) show the same thing. f103 fell from +0.34 pooled to +0.07 within weeks,
and f247 and f519 from +0.35 to +0.10. f059 kept about 60 % of its effect (+0.38 to +0.22, q = 0.066),
which makes it the most plausible candidate, though not a proven one; weekly comparisons have little
power. f247 and f519 turned out to be duplicates: they correlate at 0.97 and are missing on exactly the
same runs (`fig2_top_features_fail_vs_pass.png`).

On synthetic data with planted signals, a sensor that only tracks time is flagged by the pooled test and
dropped by the within-week test, while a planted real fail signal survives both.

## The alarm flood came from an unstable baseline

I-MR charts with Phase I limits from the baseline put 92 % (f059) and 80 % (f103) of later runs out of
control. The baseline was not stable: overall σ over within σ was 1.37 and 1.47, so limits built on the
within σ were too tight. f059 had only 0.1 % of later points beyond 3σ; its alarms came from run rules
picking up a −0.67σ shift in the mean. f103 shifted by −1.22σ (`fig3_imr_f059.png`).

Out-of-control runs failed less, not more: 3.7 % against 10.7 % for in-control runs for f059 (p = 0.006)
and 3.5 % against 6.9 % for f103 (p = 0.037). Being "in control" meant resembling the high-fail baseline
(`fig5_ooc_vs_fail.png`).

## Capability against an assumed spec

SECOM has no specifications, so I set the spec at the baseline mean ± 4 baseline within-σ (baseline
Cp = 1.33 by construction). The capability numbers therefore compare the later period with the baseline;
they are not real product capability.

For f059, normal-theory Ppk rose from 0.98 to 2.70. A percentile-based Ppk, which does not assume normal
data, rose from 0.40 to 2.06: the baseline had a long tail that the normal-theory value hid, and the
later distribution really did narrow. For f103, Ppk fell from 0.91 to 0.54 and 2.4 % of later runs fell
outside the assumed spec. Because that spec is centered on the high-fail baseline, "out of spec" here
partly means "moved away from the period that failed more" (`fig4_capability_f059.png`,
`fig4_capability_f103.png`).

## What this means

Before trusting a correlation or a control chart, check what changed over time and whether the baseline
was stable. Limits and specs mean something only when they come from a known-good, stable period. The
useful question here is not which sensor causes fails but what changed in the week of 25 August.
`FINDINGS_test_limits.md` follows this into test limits, test-list reduction and matching.

## Limits

- Sensors are anonymized: no names, units or process steps, so no cause can be named.
- Specs are assumed; normal-theory Cpk and Ppk assume roughly normal data, hence the percentile version.
- Weekly comparisons have low power: "not significant" means "not shown", not "no effect".
