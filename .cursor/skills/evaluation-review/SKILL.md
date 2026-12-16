---
name: evaluation-review
description: >-
  Review the output of a patientflow evaluation run (a run directory containing
  scalars.json, evaluation_run.yaml, and optional chart PNGs written by
  patientflow.evaluate.runner.run_evaluation). Use when the user asks to
  review, triage, summarise, or interpret an evaluation run, an eval-output
  folder, scalars.json, rPIT/CvM results, or flagged charts.
---

# Reviewing an Evaluation Run

An evaluation run directory (commonly under `notebooks/eval-output/` or a
site-specific `eval-output/` tree) looks like:

```
{run_dir}/
  evaluation_run.yaml        # run settings, targets, prediction_dict, charts mode
  scalars.json               # ALWAYS written - the primary review artefact
  classifiers/{flow}/        # feature importance, SHAP, discrimination, MADCAP, calibration PNGs
  distributions/{flow}/{service}/{component}.png   # EPUDD calibration panels
  arrivals/{flow}/{service}/{component}.png        # arrival-delta histograms
  survival/                  # train-vs-test admission-time survival (if present)
```

Scalars always emit; PNGs are gated by the chart policy (see below). **Base the
review on `scalars.json`; open charts only to drill into what the scalars
flag.**

## Review workflow

1. **Read `evaluation_run.yaml` first.** Note the `charts` mode
   (`none`/`flagged`/`all`), the eval split, and which targets ran. The charts
   mode changes how to interpret missing PNGs (see chart policy section).
   Older runs may lack the `charts` field; if arrival PNGs exist, treat the
   run as `all`.
2. **Load `scalars.json`** and group `evaluation_rows` by `evaluation_mode`.
   Prefer a short Python/jq pass over reading the raw file when there are many
   rows.
3. **Triage rows** using the per-mode guidance below.
4. **Check coverage** via `_service_summary.by_slice`: `n_inactive_services`
   and `inactive_service_names` show which services had nothing to evaluate.
5. **Open flagged charts only**, then write up findings.

## scalars.json structure

```json
{
  "evaluation_rows": [ { ...one dict per slice... } ],
  "_service_summary": { "by_slice": { "{mode}/{flow}/{component}": {...} } }
}
```

Every row carries identity fields: `evaluation_mode`, `flow`, `flow_type`,
`observation_mode`, `service`, `component`, `prediction_time` (`[hour, minute]`
or `null`), `model_name`. Row grain =
`(evaluation_mode, flow, service, component, prediction_time, model_name)`.
`service` is `"_all_"` for classifier and survival rows. Bookkeeping fields:
`charts_generated`, optional `skip_reason`, `reliable`, and (newer runs)
`chart_flagged`.

Do **not** look for MAE/MPE - the modern package uses rPIT/CvM for
distributions and Pearson X² for transition matrices.

## Triage by evaluation mode

### `classifier_model_diagnostics` (one row per clocked model)

- Metrics: `auroc`, `auprc`, `log_loss`, `n_samples`, `n_positive_cases`,
  scored on the run's evaluation visits (`metrics_split` = the run's
  `eval_split`) using every snapshot at the model's clock
  (`single_snapshot_per_visit: false`), the same basis as the plots.
  `n_samples` counts snapshots, not visits.
- `reliable` = `n_positive_cases >= 30`.
- There is no hard pass/fail cutoff. Compare clocks against each other and
  against previous runs; call out any clock notably worse than its siblings
  (e.g. AUROC ~0.05 below the rest) and any `reliable: false` row.
- `train_time_*` fields carry the metrics stored at training
  (`train_time_metrics_split`: `test`, `valid` or `cv_train`). Use them for
  context only. Runs made before this change have no `train_time_*` fields,
  and their `metrics_split` is the training split.

### `classifier_probability_quality`

The flow-level row is chart bookkeeping only (no metrics). If
`charts_generated`, review the discrimination/MADCAP/calibration PNGs under
`classifiers/{flow}/`.

Rows with `component: subgroup_calibration` give one row per prediction time,
MADCAP grouping (`grouping`, the column) and `subgroup`: `n_samples`,
`n_positive_cases`, `expected_positive_cases` (sum of predicted
probabilities) and `reliable` (>= 30 positive cases). They match the
MADCAP-by-group charts. Compare `expected_positive_cases` with
`n_positive_cases` to report bias by subgroup; snapshots with an unknown
subgroup are left out, as in the charts.

### `distribution` (one row per service x prediction time)

The headline metric is the randomised-PIT Cramér-von Mises statistic:

- `rpit_cvm_mean_w2` - model calibration (lower is better; under perfect
  calibration the CvM statistic averages ~0.17, so values near that are good
  and values >= 1.0 warrant a look).
- `rpit_cvm_benchmark_*` - a Binomial(n, p̄) baseline with one hospital-wide
  rate from the evaluation split; `rpit_cvm_service_rate_*` - Binomial(n,
  rate) with each service's own training-period rate (`_p` is the rate);
  `rpit_cvm_specialty_proportions_*` - a training-mix baseline (when present).
  The service-rate benchmark is the stronger one to beat, and the only one
  that sets `chart_flagged`.
- `observed_total` / `expected_total` - observed count and predicted mean,
  summed over snapshot dates. Use them to tell busy services from quiet ones.
  Windows overlap, so don't add them across prediction times as patient
  numbers.
- `rpit_cvm_*_seed` - the seed behind the randomised PIT draws; null means W²
  may differ slightly between runs.
- **`*_w2_reduction` fields are the key triage signal**: benchmark W² minus
  model W². Positive = model beats that baseline; **negative = model is worse
  than the baseline - always report these**. Only
  `rpit_cvm_service_rate_w2_reduction` drives `chart_flagged`; a negative
  hospital-wide or specialty-proportions reduction is still worth reporting,
  but it will not have produced a chart.
- `reliable` = `n_snapshots >= 30`. Note unreliable rows but don't over-read
  their W² values.
- Benchmarks only exist where a benchmark cohort or rate was registered for
  that flow. Without a service rate, `chart_flagged` uses the absolute
  `rpit_cvm_mean_w2 >= 1.0` threshold.

Rank distribution problems by: negative reduction first (most negative =
worst), then high absolute W² among reliable rows.

### `arrival_deltas`

Rows carry `observed_total` and `expected_total` (arrivals in the window and
summed arrival rates over the snapshot dates) and `rpit_cvm_*` fields: each
date's count scored against Poisson(summed rates). W² tests the arrival rates
and the Poisson assumption, not the aspirational curve or bed numbers. There
is no benchmark, so use the absolute `rpit_cvm_mean_w2 >= 1.0` threshold, and
`observed_total - expected_total` for the direction of any bias.
`chart_flagged` is always false. Runs made before these fields existed have
only identity + `reliable` + `charts_generated`; for those, assessment needs
the PNGs, which are absent under `flagged` mode.

### `transition_matrix`

- Metrics: `pearson_x2`, `p_value` (Monte Carlo goodness of fit),
  `n_departures`, plus `destinations` / `expected_counts` / `observed_counts`.
- `reliable` = `n_departures >= 30`. Low `p_value` (e.g. < 0.05) with a
  reliable sample suggests miscalibrated routing - report the row and compare
  expected vs observed counts. Expect `skip_reason` values like
  `no_observed_departures` for thin rows.

## Chart policy: interpreting `all` vs `flagged`

The `charts` mode controls PNG emission, gated by:

- **Gate A** (sample): >= 30 observations to draw a panel.
- **Gate B** (inactive): nothing to plot -> `skip_reason: inactive_service`.
- **Gate C** (flagged, distributions only):
  `rpit_cvm_service_rate_w2_reduction < 0` when the row has a service rate,
  else `rpit_cvm_mean_w2 >= 1.0`. Runs made before this rule flagged on any
  `*_w2_reduction < 0`.

| Mode                | What a missing/present PNG means                                                                                                                                                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `none`              | No PNGs ever (`skip_reason: charts_disabled`). Review scalars only.                                                                                                                                                                                                                               |
| `flagged` (default) | A **present** distribution PNG means Gate C fired - treat every PNG in the run as a problem to inspect and explain. A **missing** PNG with `skip_reason: not_flagged` is good news, not missing data. Arrival-delta PNGs are never written in this mode; do not report them as missing artefacts. |
| `all`               | Every Gate-A slice is charted, so `charts_generated: true` carries **no signal**. Use the `chart_flagged` field (or recompute Gate C from the reductions) to prioritise which PNGs to open; do not attempt to review every chart in a large run.                                                  |

In all modes, `skip_reason` distinguishes `charts_disabled`,
`insufficient_observations` (Gate A fail), `not_flagged` (Gate C pass), and
`inactive_service`. Panelled figures (EPUDD, arrivals) are one file per
service with clocks as panels; if any clock flags, all Gate-A clocks are drawn,
so an in-figure panel is not itself evidence that that clock flagged.

## Report format

Structure the write-up as:

1. **Run summary** - split, date range if available, charts mode, targets run,
   row counts per mode.
2. **Headline verdict** - is anything flagged? One or two sentences.
3. **Findings per mode** - classifier metrics table (per clock); distribution
   problems ranked by negative reduction / high W²; transition-matrix rows
   with low p-values; arrivals status.
4. **Coverage and reliability** - inactive services, unreliable slices,
   `skip_reason` counts.
5. **Chart review** - which PNGs were opened and what they showed; note
   anything (like arrivals under `flagged`) that could not be reviewed.
