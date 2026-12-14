# Findings: test limits, test-list reduction and matching on SECOM

Numbers come from `summary_test_limits.md`, written by `run_test_limits.py`.

## Scope

`FINDINGS_spc.md` showed that the fail rate and many sensors changed over time. This analysis asks what
that does to test limits set on an earlier period, whether redundant measurements can be dropped without
losing what the limits catch, and which sensors still match between periods.

SECOM is in-line process-sensor data, not ATE test data, and its pass/fail label is a final-test result.
Each sensor stands in for a parametric test item, so this is a demonstration of the methods, not a
production test program. SECOM also has no specs, lot IDs or test times, so I assumed a spec of
reference mean ± 4 within-σ, used calendar weeks as pseudo-lots, and treated every sensor as taking the
same test time. Of the 446 sensors kept, 440 are used below; the other 6 are constant or nearly empty
within one of the compared periods.

Every limit and model is fit on earlier runs and scored on later runs, because the fail rate itself
moved and a random split would mix the two periods. Before the real data, every step was run on
synthetic data with planted signals: pure normal sensors flagged at 0.33 % by ±3σ limits (0.27 %
expected) and 0 % by ±6σ PAT, all 15 planted +10σ fails caught by static PAT, ten copies of one sensor
merged into one, and planted mean, spread and no-change sensors classified correctly.

## Most sensors changed between periods

Comparing the first 30 % of runs with the rest, sensor by sensor, with a KS test (whole distribution), a
Brown-Forsythe test (spread) and a TOST equivalence test (means within ±0.5 pooled sd), only 71 of 440
sensors (16 %) were shown to be equivalent. With hundreds of runs per period even tiny changes are
significant, so I also applied a size rule (|d| ≥ 0.2 or sd ratio outside 0.8–1.25): 297 sensors (68 %)
changed by that standard too. Re-fitting on runs 30–50 % did not help; only 90 sensors matched between that
window and the rest, so the process kept changing rather than stepping once (`fig8_matching.png`).

## Limits set on early runs did not carry over

With limits from the first 30 % of runs and a run rejected if any of 431 sensors fell outside its limit,
SPC ±3σ and the assumed spec (with guard bands of 0–2σ) rejected 99.6–100 % of later runs. Static PAT
(median ± 6 robust σ, AEC-Q001 style) and weekly dynamic PAT rejected 88 %. Rejected runs were no more
likely to fail than passed runs (4.3 % against 3.1 %, p = 0.64). Guard bands cannot fix this; the limits
came from a different process state.

Per sensor, static PAT flagged a median 0.27 % of later runs, close to the 3σ rate of stable normal data.
Across 431 sensors that still trips almost every run, so per-test limits have to be set from a run-level
overkill budget and the number of tests (`fig6_limits_overkill_vs_capture.png`,
`fig7_sensor_flag_rates.png`).

## Matched sensors raise fewer alarms but do not catch more fails

Applying limits only to matched sensors cut PAT overkill to 29 % (67 sensors, first-30 % limits) and
23 % (86 sensors, limits re-fit on runs 30–50 %). Fewer sensors alone lowers overkill under an "any
sensor" rule, and the matched sensors' own flag rates were no lower than the rest (median 0.46 % against
0.27 %), so I compared each result with 500 random sensor sets of the same size.

With re-fit limits, the matched set gave less than half the false alarms of random sets (23 % against a
median of 56 %; no random set was lower). With first-30 % limits the result could be sensor count alone
(7.8 % of random sets were lower). In both cases fail capture fell in the same proportion (27 % against
65 % with re-fit limits), so the matched set is not a better screen; it removes alarms from sensors that
drifted. A 23 % reject rate would also be far too high for production; the point is the comparison with
random sets, not the absolute level (`fig9_matched_vs_all_sensors.png`).

## Test-list reduction: merging duplicates works, model-based pruning does not

Sensors correlated at |Spearman ρ| ≥ 0.9 formed 253 clusters from 440 sensors, so keeping one per cluster
cuts the list by 43 %. Removed sensors had a median ρ² of 0.94 with the sensor kept in their cluster. On
the test runs, with re-fit static PAT, the shorter list still rejected 98.8 % of the runs the full list
rejected, with no new escapes. The removed sensors raised 41 % of all sensor-level flags, yet only 1.2 %
of rejected runs were lost, because their partner flagged the same runs. One caveat: PAT rejected about
93 % of test runs here, which makes keeping the same rejections easier than it would be in production.

A logistic model on all sensors had a test AUC of 0.49 and validation AUC of 0.46–0.50 at every
regularization strength; these sensors carry no usable fail signal in the later period. Every subset
passes the stopping rule, so model-based pruning was not used (`fig10_pruning_path.png`).

## What this means

- Check matching before moving limits to a new period, tool or source.
- With many tests and an "any test fails" rule, set per-test limits from a run-level overkill budget.
- Dropping duplicate measurements is safe when the screen still rejects the same units; removing tests
  with a model needs a fail signal to validate against.
- Before claiming that a smaller test set works better, compare it with random sets of the same size.

## Limits

- Process-sensor data standing in for test data; specs, pseudo-lots and equal test times are assumptions.
- Few fails in the later period (46, and 28 in the reduction test set), so confidence intervals are wide.
