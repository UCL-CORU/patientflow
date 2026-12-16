# 4d. Evaluate demand predictions

After evaluating individual model components in the 3x notebooks (group snapshots in 3b, bed demand in **3d**, yet-to-arrive in **3f**), this notebook shows how we run a **systematic evaluation** with `patientflow.evaluate`: declare targets, assemble inputs, call `run_evaluation`, and read scalars from `scalars.json`.

For manual EPUDD and baseline comparison by service, see **3d**. For arrival deltas and survival curves, see **3f**.

### Data requirements

| Cohort / target                  | Data frame           | Required columns                                        |
| -------------------------------- | -------------------- | ------------------------------------------------------- |
| ED admissions classifier         | `ed_visits`          | `is_admitted`, `prediction_time`, `snapshot_date`       |
| ED-current bed demand            | `ed_visits`          | same + `specialty`                                      |
| YTA arrival deltas               | `inpatient_arrivals` | `arrival_datetime` (filtered per service via YTA model) |
| Window-based ED admission (UCLH) | `ed_visits`          | + `departure_datetime`                                  |

Public extracts omit `departure_datetime`. Set `RUN_FABRICATED_TIME_DEMOS=True` to call `synthesise_departure_times` for local demos of window-based evaluation.

### Evaluate package in brief

- **`EvaluationTarget`** — one row per evaluation task (`evaluation_mode`, `flow_name`, `component`, and `observation_mode` for distribution targets).
- **`EvaluationInputsBuilder`** — register classifiers, PMF dicts, observation frames, and benchmarks; **`build()`** returns immutable **`EvaluationInputs`**.
- **`run_evaluation`** — dispatches each target to a handler; writes plots and **`scalars.json`**.

**This notebook evaluates:** admission classifier diagnostics and probability quality; ED-current bed demand (with three benchmarks: a rate for each service from the training data, a hospital-wide binomial rate, and a specialty-proportions router); and yet-to-arrive arrival-rate deltas. Set **`eval_split`** to `"valid"` or `"test"` on the builder to choose the holdout cohort.

## Approach

1. **Load data** — `prepare_prediction_inputs` and temporal splits (section 1; same pattern as 4c).
2. **Observation modes** — which patients count toward each observed value (section 2).
3. **Build PMF dicts** — `get_prob_dist_by_service` for ED-current bed demand (section 3).
4. **Assemble evaluation inputs** — `EvaluationInputsBuilder`, targets, and benchmarks (section 4).
5. **Run evaluation** — `run_evaluation` (section 5).
6. **Inspect output** — `evaluation_rows` in `scalars.json` (section 6).

```python
# Reload functions every time
%load_ext autoreload
%autoreload 2

```

## 1. Load data and train models

The data loading and configuration steps match notebook 4c. Here `prepare_prediction_inputs` performs training and assembly in one call.

You can request the UCLH datasets on [Zenodo](https://zenodo.org/records/14866057). If you do not have the public data, set `data_folder_name` to `'data-synthetic'`.

```python
from typing import Any

from patientflow.train.emergency_demand import prepare_prediction_inputs
from patientflow.prepare import create_temporal_splits
from patientflow.load import get_model_key
from patientflow.generate import synthesise_departure_times
from datetime import timedelta
import pandas as pd

data_folder_name = "data-public"
prediction_inputs = prepare_prediction_inputs(data_folder_name, verbose=False)

admissions_models = prediction_inputs["admission_models"]
spec_model = prediction_inputs["specialty_model"]
yta_model_by_spec = prediction_inputs["yta_model"]
ed_visits = prediction_inputs["ed_visits"]
inpatient_arrivals = prediction_inputs["inpatient_arrivals"]
params = prediction_inputs["config"]
model_name = "admissions"

x1, y1, x2, y2 = params["x1"], params["y1"], params["x2"], params["y2"]
prediction_window = timedelta(minutes=params["prediction_window"])
yta_time_interval = timedelta(minutes=params["yta_time_interval"])
prediction_times = params["prediction_times"]
prediction_dict = {tuple[Any, ...](pt): prediction_window for pt in prediction_times}

start_training_set = params["start_training_set"]
start_calibration_set = params["start_calibration_set"]
start_validation_set = params["start_validation_set"]
start_test_set = params["start_test_set"]
end_test_set = params["end_test_set"]

# Routine development: "valid". Final holdout report: "test" (same saved models).
eval_split = "valid"

train_visits_df, _, valid_visits_df, test_visits_df = create_temporal_splits(
    ed_visits,
    start_training_set,
    start_validation_set,
    start_test_set,
    end_test_set,
    col_name="snapshot_date",
    visit_col="visit_number",
    verbose=False,
    start_calibration=start_calibration_set,
)

if eval_split == "valid":
    eval_visits_df = valid_visits_df
    eval_snapshot_start = start_validation_set
    eval_snapshot_end = start_test_set
elif eval_split == "test":
    eval_visits_df = test_visits_df
    eval_snapshot_start = start_test_set
    eval_snapshot_end = end_test_set
else:
    raise ValueError(f"eval_split must be 'valid' or 'test', got {eval_split!r}")

eval_snapshot_dates = [
    d.date()
    for d in pd.date_range(
        eval_snapshot_start, eval_snapshot_end, freq="D", inclusive="left"
    )
]
print(
    f"{eval_split} cohort: {len(eval_snapshot_dates)} snapshot dates "
    f"({eval_snapshot_start} to {eval_snapshot_end}, exclusive end)"
)

inpatient_arrivals = inpatient_arrivals.copy()
inpatient_arrivals["arrival_datetime"] = pd.to_datetime(
    inpatient_arrivals["arrival_datetime"], utc=True
)
_, _, valid_inpatient_arrivals_df, test_inpatient_arrivals_df = create_temporal_splits(
    inpatient_arrivals,
    start_training_set,
    start_validation_set,
    start_test_set,
    end_test_set,
    col_name="arrival_datetime",
    verbose=False,
    start_calibration=start_calibration_set,
)

eval_inpatient_arrivals_df = (
    valid_inpatient_arrivals_df if eval_split == "valid" else test_inpatient_arrivals_df
)

# Skip when your extract already includes departure_datetime.
RUN_FABRICATED_TIME_DEMOS = False

if RUN_FABRICATED_TIME_DEMOS:
    eval_inpatient_arrivals_df = synthesise_departure_times(
        eval_inpatient_arrivals_df, kind="inpatient_arrivals", seed=42
    )
    eval_visits_df = synthesise_departure_times(eval_visits_df, kind="ed_visits", seed=43)
else:
    print(
        "Skipping synthesise_departure_times "
        "(RUN_FABRICATED_TIME_DEMOS=False)."
    )

specialties = ["medical", "surgical", "haem/onc", "paediatric"]

```

    valid cohort: 30 snapshot dates (2031-09-01 to 2031-10-01, exclusive end)
    Skipping synthesise_departure_times (RUN_FABRICATED_TIME_DEMOS=False).

## 2. Observation modes

Bed-demand evaluation compares a **predicted distribution** (how many admissions we expect) with an **observed count** (how many actually happened). For each snapshot date and prediction time, something has to define _which patients count_ toward that observed value.

**`observation_mode`** names that counting rule. For example, `admitted_at_some_point` counts patients in the ED snapshot who are eventually admitted, while `admitted_in_window` counts only those who leave for a ward before the prediction window ends. You declare the mode on each evaluation task; patientflow applies the same rule whenever it counts observed admissions from your data. Choose a mode your extract supports — `admitted_in_window` needs `departure_datetime`, which the public dataset omits (see the data-requirements table above).

| `observation_mode`               | Cohort                                          | What is counted                                             | Data frame / columns                             |
| -------------------------------- | ----------------------------------------------- | ----------------------------------------------------------- | ------------------------------------------------ |
| `admitted_at_some_point`         | Patients already in ED at the prediction moment | Eventually admitted (any time)                              | `ed_visits`, `is_admitted`                       |
| `admitted_in_window`             | Patients in the ED snapshot                     | Admitted and **leave ED for a ward** before the window ends | `ed_visits`, `is_admitted`, `departure_datetime` |
| `arrived_in_window`              | Yet-to-arrive                                   | **`arrival_datetime`** falls in the prediction window       | `inpatient_arrivals`                             |
| `arrived_and_admitted_in_window` | Yet-to-arrive (direct admission)                | Arrive and are admitted within the window (not via ED)      | `inpatient_arrivals` (often pre-filtered)        |

This notebook uses `admitted_at_some_point` for ED-current bed demand and classifiers. YTA arrival deltas (section 4) compare observed and expected arrival timing; they use filtered `inpatient_arrivals` frames rather than `count_observed`, though the target still carries an `observation_mode` label for scalar rows. Window-based bed-demand modes are common at UCLH; see notebook **3f** for survival-curve bed-demand evaluation (the public dataset uses synthesised ward timestamps for illustration). After `builder.build()` in section 4, the printed target list shows which mode each task declares.

## 3. Build ED-current PMF dicts

The evaluate package does not build predictions for you. You assemble PMF dicts first, then register them on the builder with `add_distributions_from_service_dict`.

`get_prob_dist_by_service` returns nested dicts: `service → model_key → snapshot_date → leaf`, where each **leaf** is a small dict holding `agg_predicted` (the PMF) and `agg_observed` (the count on that snapshot). Pass the same `observation_mode` here as on the bed-demand `EvaluationTarget` in section 4 (`admitted_at_some_point` in this run).

We build sequence-predictor PMFs for evaluation and a specialty-proportions baseline (training-set average routing) for benchmark comparison — the same baseline as notebook 3d. When building PMFs we use a narrow `FlowSelection` (ED-current patients only).

We also calculate a **rate for each service** from the training split: at each prediction time, the share of all ED snapshots that were admitted to that service. It is a simple average with no model in it, and it is the benchmark the model has to beat (section 4). It comes from training data, not the evaluation split, so it is a fair comparison.

```python
from patientflow.aggregate import get_prob_dist_by_service
from patientflow.model_artifacts import ServiceModels
from patientflow.predict.demand import FlowSelection
from patientflow.predictors.value_to_outcome_predictor import ConstantSpecialtyProbs

# Narrow FlowSelection for PMF building: ED-current patients only.
flow_sel_ed_current = FlowSelection.custom(
    include_ed_current=True,
    include_ed_yta=False,  # yet-to-arrive ED admissions
    include_non_ed_yta=False,
    include_elective_yta=False,
    include_transfers_in=False,
    include_departures=False,
)


def build_ed_current_by_service(spec_predictor) -> dict:
    by_service = {svc: {} for svc in specialties}
    for prediction_time, pw in prediction_dict.items():
        model_key = get_model_key(model_name, prediction_time)

        # ServiceModels: admission classifier + specialty router for this prediction time.
        service_models = ServiceModels(
            prediction_time=prediction_time,
            prediction_window=pw,
            ed_classifier=admissions_models[model_key],
            spec_model=spec_predictor,
        )

        # Returns {specialty: {snapshot_date: {agg_predicted, agg_observed}}}.
        by_specialty = get_prob_dist_by_service(
            eval_visits_df,
            eval_snapshot_dates,
            prediction_time,
            service_models,
            specialties,
            pw,
            flow_selection=flow_sel_ed_current,
            component="arrivals",
            observation_mode="admitted_at_some_point",
            use_admission_in_window_prob=False,
            verbose=False,
        )
        for specialty in specialties:
            by_service[specialty][model_key] = by_specialty[specialty]
    return by_service


ed_current_by_service = build_ed_current_by_service(spec_model)

train_inpatient_arrivals_df, _, _, _ = create_temporal_splits(
    inpatient_arrivals,
    start_training_set,
    start_validation_set,
    start_test_set,
    end_test_set,
    col_name="arrival_datetime",
    verbose=False,
    start_calibration=start_calibration_set,
)
baseline_probs = (
    train_inpatient_arrivals_df["specialty"].value_counts(normalize=True).to_dict()
)
baseline_spec_model = ConstantSpecialtyProbs(baseline_probs)
ed_current_baseline_by_service = build_ed_current_by_service(baseline_spec_model)

print(
    f"Built ED-current PMFs: {len(prediction_times)} prediction times × "
    f"{len(specialties)} specialties"
)

# Service-rate benchmark: for each prediction time, the share of all training-set
# ED snapshots admitted to each service (service -> prediction_time -> rate).
ed_current_service_rates: dict = {s: {} for s in specialties}
for prediction_time in prediction_dict:
    at_time = train_visits_df[
        train_visits_df["prediction_time"].apply(tuple) == tuple(prediction_time)
    ]
    for s in specialties:
        admitted_to_s = at_time["is_admitted"].astype(bool) & (at_time["specialty"] == s)
        ed_current_service_rates[s][prediction_time] = float(admitted_to_s.mean())

pd.DataFrame(ed_current_service_rates).round(3)

```

    Built ED-current PMFs: 5 prediction times × 4 specialties

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th></th>
      <th>medical</th>
      <th>surgical</th>
      <th>haem/onc</th>
      <th>paediatric</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>6</th>
      <th>0</th>
      <td>0.107</td>
      <td>0.040</td>
      <td>0.010</td>
      <td>0.008</td>
    </tr>
    <tr>
      <th>9</th>
      <th>30</th>
      <td>0.070</td>
      <td>0.036</td>
      <td>0.007</td>
      <td>0.005</td>
    </tr>
    <tr>
      <th>12</th>
      <th>0</th>
      <td>0.069</td>
      <td>0.032</td>
      <td>0.007</td>
      <td>0.007</td>
    </tr>
    <tr>
      <th>15</th>
      <th>30</th>
      <td>0.086</td>
      <td>0.034</td>
      <td>0.013</td>
      <td>0.009</td>
    </tr>
    <tr>
      <th>22</th>
      <th>0</th>
      <td>0.093</td>
      <td>0.035</td>
      <td>0.015</td>
      <td>0.012</td>
    </tr>
  </tbody>
</table>
</div>

## 4. Assemble evaluation inputs

With PMF dicts ready from section 3, the next step is to tell `patientflow.evaluate` **what to score and which data to use**. Each measurement is one `EvaluationTarget` row: it names the handler (`evaluation_mode`), the data block (`flow_name`), the output family (`component`), and—for distribution targets—the counting rule (`observation_mode`).

Rather than constructing those rows by hand, I call `standard_ed_targets()` from `patientflow.evaluate.inputs`. It returns a standard ED admissions target list whose `flow_name` values match the `add_*` registrations below. In this notebook I keep four targets and omit yet-to-arrive bed-demand EPUDD (`include_ed_yta_distribution=False`), which needs ward-admission timestamps that are not included in the public data:

| Target                         | `flow_name`            | `evaluation_mode`                | What it produces                                           |
| ------------------------------ | ---------------------- | -------------------------------- | ---------------------------------------------------------- |
| Classifier diagnostics         | `ed_admissions_cls`    | `classifier_model_diagnostics`   | Headline metrics and SHAP plots per prediction time        |
| Classifier probability quality | `ed_admissions_cls`    | `classifier_probability_quality` | Discrimination, MADCAP, and calibration on the visit frame |
| ED-current bed demand          | `ed_current_beds`      | `distribution`                   | EPUDD plots and rPIT+CvM scalars (with benchmarks)         |
| YTA arrival deltas             | `ed_yta_arrival_rates` | `arrival_deltas`                 | Arrival-rate delta plots per service                       |

**Wiring pattern:**

1. Get the target list.
2. Create an `EvaluationInputsBuilder` with `flow_selection`, `prediction_dict`, and `eval_split`.
3. For each target, call the matching `add_*` method using the same `flow_name`.
4. Call `build()` and then `run_evaluation` (section 5).

Register visit frames, snapshot dates, and PMF dicts for the same holdout as `eval_split` (here the validation cohort from section 1). On the builder, set `include_ed_yta=True` in `flow_selection` so the yet-to-arrive arrival-delta target is in scope.

| `flow_name`            | `add_*` registration                                                                      | What you pass                                                            |
| ---------------------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ |
| `ed_admissions_cls`    | `add_classifier`                                                                          | trained models + `eval_visits_df`                                        |
| `ed_current_beds`      | `add_distributions_from_service_dict`, `add_distribution_observations`, benchmark helpers | PMF dicts and service rates from section 3 + `ed_visits` per service     |
| `ed_yta_arrival_rates` | `add_arrival_deltas`                                                                      | filtered `inpatient_arrivals` per service, snapshot dates, YTA predictor |

For ED-current bed demand we also register three benchmarks:

- **Service rate** (`add_distribution_benchmark_rates`) — the training-set rates from section 3. Each service's observed counts are scored against Binomial(_n_, rate), where _n_ is everyone in ED at that moment. This is the main benchmark: under `charts="flagged"`, a chart is drawn when the model does worse than it.
- **Hospital-wide binomial** (`add_distribution_benchmark_cohort`) — one admission rate from the evaluation split, applied to every service. It is a weak benchmark, reported for reference only.
- **Specialty proportions** (`add_distribution_benchmark_from_service_dict`) — the PMF dict from section 3, a naive router that gives every patient the same training-set average specialty mix rather than using consult sequences (the same baseline as notebook **3d**). Also reported for reference.

When enough snapshots have observations, distribution rows include a `*_w2_reduction` for each benchmark (see section 6).

```python
from pathlib import Path

from patientflow.evaluate.inputs import EvaluationInputsBuilder, standard_ed_targets
from patientflow.predict.demand import FlowSelection

# EvaluationTarget rows: flow_name must match add_* registrations below.
evaluation_targets = standard_ed_targets(
    # Omit YTA bed-demand EPUDD (needs ward-admission times not in public data).
    include_ed_yta_distribution=False,
)

# FlowSelection on the builder: include yet-to-arrive for the arrival-delta target.
eval_flow_selection = FlowSelection.custom(
    include_ed_current=True,
    include_ed_yta=True,
    include_non_ed_yta=False,
    include_elective_yta=False,
    include_transfers_in=False,
    include_departures=False,
)

builder = (
    EvaluationInputsBuilder(
        flow_selection=eval_flow_selection,
        prediction_dict=prediction_dict,
        eval_split=eval_split,
    )
    .with_evaluation_targets(evaluation_targets)
    # ed_admissions_cls — classifier_model_diagnostics + classifier_probability_quality
    .add_classifier(
        flow_name="ed_admissions_cls",
        trained_models=admissions_models,
        visits_df=eval_visits_df,
        label_col="is_admitted",
    )
    # ed_current_beds — distribution (PMFs from section 3)
    .add_distributions_from_service_dict(
        flow_name="ed_current_beds",
        prob_dist_by_service=ed_current_by_service,
        model_name=model_name,
    )
    .add_distribution_observations(
        flow_name="ed_current_beds",
        ed_visits_by_service={s: eval_visits_df for s in specialties},
    )
    # Benchmarks for ed_current_beds: service rate (from training) drives chart
    # flagging; hospital-wide binomial and specialty proportions are for reference.
    .add_distribution_benchmark_rates("ed_current_beds", ed_current_service_rates)
    .add_distribution_benchmark_cohort(admissions_ed_visits=eval_visits_df)
    .add_distribution_benchmark_from_service_dict(
        "ed_current_beds",
        ed_current_baseline_by_service,
        benchmark_kind="specialty_proportions",
    )
)

# ed_yta_arrival_rates — one arrivals frame per service (YTA model filter)
obs_ed_yta_by_service = {
    s: yta_model_by_spec.filter_dataframe(
        eval_inpatient_arrivals_df, yta_model_by_spec.filters[s]
    )
    for s in specialties
}

builder.add_arrival_deltas(
    flow_name="ed_yta_arrival_rates",
    arrivals_by_service=obs_ed_yta_by_service,
    snapshot_dates=eval_snapshot_dates,
    yta_time_interval=yta_time_interval,
    predictors_by_service={s: yta_model_by_spec for s in specialties},
    filter_keys_by_service={s: s for s in specialties},
)

inputs = builder.build()

print(f"Targets: {len(evaluation_targets)}")
for t in evaluation_targets:
    print(f"  {t.flow_name}/{t.component}: {t.evaluation_mode} (observation_mode={t.observation_mode})")

```

    Targets: 4
      ed_admissions_cls/classifier_model_diagnostics: classifier_model_diagnostics (observation_mode=admitted_at_some_point)
      ed_admissions_cls/classifier_discrimination_madcap_calibration: classifier_probability_quality (observation_mode=admitted_at_some_point)
      ed_current_beds/bed_demand_ed_current: distribution (observation_mode=admitted_at_some_point)
      ed_yta_arrival_rates/arrival_delta: arrival_deltas (observation_mode=arrived_in_window)

## 5. Run evaluation

`run_evaluation` writes `evaluation_run.yaml`, plot directories, and `scalars.json` under a timestamped folder.

The W² scores use random draws (section 6). Passing a `seed` makes them the same on every run; the seed is recorded in `evaluation_run.yaml` and in the `rpit_cvm_*_seed` fields.

```python
from datetime import datetime

from patientflow.evaluate.runner import run_evaluation

run_name = f"notebook4d_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
out = run_evaluation(
    Path("eval-output"),
    inputs,
    run_name=run_name,
    # Small public-data demo: plot all Gate A/B passers. Large multi-service
    # runs (e.g. UCLH) should use the default charts="flagged".
    charts="all",
    # Fixes the random draws behind the W² scores, so reruns give the same values.
    seed=42,
    training_metadata={
        "start_training_set": str(start_training_set),
        "start_validation_set": str(start_validation_set),
        "start_test_set": str(start_test_set),
        "end_test_set": str(end_test_set),
        "yta_time_interval_minutes": int(yta_time_interval.total_seconds() // 60),
    },
)
out

```

    {'run_dir': PosixPath('eval-output/notebook4d_20261216_182232'),
     'scalars_path': PosixPath('eval-output/notebook4d_20261216_182232/scalars.json'),
     'manifest_path': PosixPath('eval-output/notebook4d_20261216_182232/evaluation_run.yaml'),
     'n_targets': 4}

## 6. Review outputs

Scalar rows are stored under the `evaluation_rows` key (with optional `_service_summary`).

### Bed demand

For the idea behind randomised PIT histograms, see notebook **3b**; here the same principle is combined with Cramér–von Mises as a scalar calibration score.

For each snapshot with both an observed bed count and a predicted PMF, the handler draws a randomised PIT value uniformly in \([F(k-1), F(k)]\), where \(k\) is the observed count and \(F\) is the predicted CDF. It then runs a one-sample Cramér–von Mises test of those draws against Uniform(0,1) and records \(W^2\). That randomisation step is repeated several times; `rpit_cvm_mean_w2` is the mean \(W^2\) across repetitions (per service and prediction time, when at least two snapshots qualify).

On bed-demand distribution rows, look for:

- `observed_total` and `expected_total` — the observed count and the predicted mean, summed over snapshot dates. They show which services are busy and which are quiet. Prediction windows can overlap, so don't add them across prediction times as patient numbers.
- `rpit_cvm_mean_w2` — rPIT+CvM \(W^2\) for the evaluated model. For a well-calibrated model, the transformed values should look like draws from a flat Uniform(0,1) distribution, giving a small \(W^2\) (about 0.17 on average).
- `rpit_cvm_service_rate_mean_w2` and `rpit_cvm_service_rate_w2_reduction` — the same statistic for the **service-rate** benchmark, and benchmark minus model \(W^2\). A positive reduction means the model beats that service's own simple average; a negative one means it does worse. `rpit_cvm_service_rate_p` is the rate used.
- `chart_flagged` — true when the model does worse than the service-rate benchmark. Rows with no service rate are flagged when `rpit_cvm_mean_w2` is at least 1.0 instead. Under the default `charts="flagged"`, only flagged rows get charts.
- `rpit_cvm_benchmark_mean_w2` / `rpit_cvm_w2_reduction` (hospital-wide binomial) and `rpit_cvm_specialty_proportions_mean_w2` / `rpit_cvm_specialty_proportions_w2_reduction` — the same for the two reference benchmarks. They do not affect `chart_flagged`.

Use these scalars to triage where to look (services / prediction times with negative service-rate reductions, then high \(W^2\)); then open the corresponding EPUDD plots to diagnose what is wrong.

```python
import json

from IPython.display import display

run_dir = out["run_dir"]
scalars_path = out["scalars_path"]

print("Run directory:", run_dir)
print("Scalars path:", scalars_path)

payload = json.loads(scalars_path.read_text(encoding="utf-8"))
rows = payload.get("evaluation_rows") or []
scalars_df = pd.DataFrame(rows)
print(f"Scalar rows: {len(scalars_df)}")

# Bed-demand distribution rows: model W² against the service-rate benchmark.
bed_demand_rows = scalars_df[
    (scalars_df["evaluation_mode"] == "distribution")
    & (scalars_df["flow"] != "ed_admissions_cls")
]
base_cols = [
    c
    for c in [
        "service",
        "prediction_time",
        "observed_total",
        "expected_total",
        "rpit_cvm_mean_w2",
        "rpit_cvm_service_rate_mean_w2",
        "rpit_cvm_service_rate_w2_reduction",
        "rpit_cvm_w2_reduction",
        "chart_flagged",
    ]
    if c in bed_demand_rows.columns
]
display(bed_demand_rows[base_cols].round(2))

```

    Run directory: eval-output/notebook4d_20261216_182232
    Scalars path: eval-output/notebook4d_20261216_182232/scalars.json
    Scalar rows: 61

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>service</th>
      <th>prediction_time</th>
      <th>observed_total</th>
      <th>expected_total</th>
      <th>rpit_cvm_mean_w2</th>
      <th>rpit_cvm_service_rate_mean_w2</th>
      <th>rpit_cvm_service_rate_w2_reduction</th>
      <th>rpit_cvm_w2_reduction</th>
      <th>chart_flagged</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>21</th>
      <td>medical</td>
      <td>[6, 0]</td>
      <td>136.0</td>
      <td>114.51</td>
      <td>0.50</td>
      <td>0.49</td>
      <td>-0.01</td>
      <td>2.00</td>
      <td>True</td>
    </tr>
    <tr>
      <th>22</th>
      <td>medical</td>
      <td>[9, 30]</td>
      <td>122.0</td>
      <td>122.04</td>
      <td>0.05</td>
      <td>0.33</td>
      <td>0.28</td>
      <td>3.64</td>
      <td>False</td>
    </tr>
    <tr>
      <th>23</th>
      <td>medical</td>
      <td>[12, 0]</td>
      <td>179.0</td>
      <td>183.90</td>
      <td>0.07</td>
      <td>0.05</td>
      <td>-0.02</td>
      <td>5.63</td>
      <td>True</td>
    </tr>
    <tr>
      <th>24</th>
      <td>medical</td>
      <td>[15, 30]</td>
      <td>259.0</td>
      <td>276.97</td>
      <td>0.09</td>
      <td>0.28</td>
      <td>0.19</td>
      <td>5.96</td>
      <td>False</td>
    </tr>
    <tr>
      <th>25</th>
      <td>medical</td>
      <td>[22, 0]</td>
      <td>206.0</td>
      <td>221.47</td>
      <td>0.18</td>
      <td>0.11</td>
      <td>-0.07</td>
      <td>5.50</td>
      <td>True</td>
    </tr>
    <tr>
      <th>26</th>
      <td>surgical</td>
      <td>[6, 0]</td>
      <td>47.0</td>
      <td>45.67</td>
      <td>0.06</td>
      <td>0.13</td>
      <td>0.07</td>
      <td>8.86</td>
      <td>False</td>
    </tr>
    <tr>
      <th>27</th>
      <td>surgical</td>
      <td>[9, 30]</td>
      <td>60.0</td>
      <td>55.34</td>
      <td>0.12</td>
      <td>0.08</td>
      <td>-0.04</td>
      <td>7.88</td>
      <td>True</td>
    </tr>
    <tr>
      <th>28</th>
      <td>surgical</td>
      <td>[12, 0]</td>
      <td>83.0</td>
      <td>83.10</td>
      <td>0.05</td>
      <td>0.06</td>
      <td>0.01</td>
      <td>9.19</td>
      <td>False</td>
    </tr>
    <tr>
      <th>29</th>
      <td>surgical</td>
      <td>[15, 30]</td>
      <td>113.0</td>
      <td>120.30</td>
      <td>0.07</td>
      <td>0.39</td>
      <td>0.32</td>
      <td>9.69</td>
      <td>False</td>
    </tr>
    <tr>
      <th>30</th>
      <td>surgical</td>
      <td>[22, 0]</td>
      <td>80.0</td>
      <td>109.30</td>
      <td>0.84</td>
      <td>0.09</td>
      <td>-0.76</td>
      <td>8.86</td>
      <td>True</td>
    </tr>
    <tr>
      <th>31</th>
      <td>haem/onc</td>
      <td>[6, 0]</td>
      <td>15.0</td>
      <td>17.46</td>
      <td>0.12</td>
      <td>0.17</td>
      <td>0.05</td>
      <td>9.32</td>
      <td>False</td>
    </tr>
    <tr>
      <th>32</th>
      <td>haem/onc</td>
      <td>[9, 30]</td>
      <td>14.0</td>
      <td>16.94</td>
      <td>0.21</td>
      <td>0.14</td>
      <td>-0.06</td>
      <td>9.38</td>
      <td>True</td>
    </tr>
    <tr>
      <th>33</th>
      <td>haem/onc</td>
      <td>[12, 0]</td>
      <td>22.0</td>
      <td>23.97</td>
      <td>0.13</td>
      <td>0.09</td>
      <td>-0.03</td>
      <td>9.71</td>
      <td>True</td>
    </tr>
    <tr>
      <th>34</th>
      <td>haem/onc</td>
      <td>[15, 30]</td>
      <td>26.0</td>
      <td>33.55</td>
      <td>0.28</td>
      <td>0.34</td>
      <td>0.07</td>
      <td>9.71</td>
      <td>False</td>
    </tr>
    <tr>
      <th>35</th>
      <td>haem/onc</td>
      <td>[22, 0]</td>
      <td>38.0</td>
      <td>44.65</td>
      <td>0.32</td>
      <td>0.07</td>
      <td>-0.25</td>
      <td>9.41</td>
      <td>True</td>
    </tr>
    <tr>
      <th>36</th>
      <td>paediatric</td>
      <td>[6, 0]</td>
      <td>7.0</td>
      <td>7.23</td>
      <td>0.14</td>
      <td>0.15</td>
      <td>0.01</td>
      <td>9.53</td>
      <td>False</td>
    </tr>
    <tr>
      <th>37</th>
      <td>paediatric</td>
      <td>[9, 30]</td>
      <td>9.0</td>
      <td>13.20</td>
      <td>0.34</td>
      <td>0.12</td>
      <td>-0.22</td>
      <td>9.52</td>
      <td>True</td>
    </tr>
    <tr>
      <th>38</th>
      <td>paediatric</td>
      <td>[12, 0]</td>
      <td>31.0</td>
      <td>16.99</td>
      <td>0.75</td>
      <td>0.65</td>
      <td>-0.10</td>
      <td>9.11</td>
      <td>True</td>
    </tr>
    <tr>
      <th>39</th>
      <td>paediatric</td>
      <td>[15, 30]</td>
      <td>35.0</td>
      <td>25.28</td>
      <td>0.41</td>
      <td>0.51</td>
      <td>0.10</td>
      <td>9.59</td>
      <td>False</td>
    </tr>
    <tr>
      <th>40</th>
      <td>paediatric</td>
      <td>[22, 0]</td>
      <td>29.0</td>
      <td>41.50</td>
      <td>0.64</td>
      <td>0.08</td>
      <td>-0.56</td>
      <td>9.32</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>

The model's expected totals are close to the observed totals for most services and prediction times, and its \(W^2\) is low in most rows (below 0.5 in 17 of 20). It beats the hospital-wide benchmark everywhere, by a wide margin. Against each service's own training-set rate the comparison is much closer: the model wins in 9 rows and loses in 11, which are flagged. Most of those losses are by a few hundredths, which is within the run-to-run noise of \(W^2\). The clear ones are at 22:00, where the model expects more admissions than were observed for surgical (109 expected, 80 observed), paediatric (42 against 29) and haem/onc (45 against 38). Those, and paediatric at 12:00, are the first EPUDD plots to open.

### Arrival deltas

Arrival rows (`evaluation_mode == "arrival_deltas"`) have `observed_total` and `expected_total` too, and a \(W^2\) score. For each snapshot date, the observed number of arrivals in the prediction window is scored against a Poisson distribution whose mean is the sum of the predictor's arrival rates for that weekday — the same rates as the arrival-delta plots. This tests the arrival rates and the Poisson assumption. It does not test the aspirational curve or the number of beds. `chart_flagged` is always false for arrivals; their plots are written only under `charts="all"`.

```python
arrival_rows = scalars_df[scalars_df["evaluation_mode"] == "arrival_deltas"]
arrival_cols = [
    c
    for c in [
        "service",
        "prediction_time",
        "observed_total",
        "expected_total",
        "rpit_cvm_mean_w2",
        "reliable",
    ]
    if c in arrival_rows.columns
]
display(arrival_rows[arrival_cols].round(2))

```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>service</th>
      <th>prediction_time</th>
      <th>observed_total</th>
      <th>expected_total</th>
      <th>rpit_cvm_mean_w2</th>
      <th>reliable</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>41</th>
      <td>medical</td>
      <td>[6, 0]</td>
      <td>314.0</td>
      <td>268.52</td>
      <td>0.72</td>
      <td>True</td>
    </tr>
    <tr>
      <th>42</th>
      <td>medical</td>
      <td>[9, 30]</td>
      <td>392.0</td>
      <td>382.87</td>
      <td>0.06</td>
      <td>True</td>
    </tr>
    <tr>
      <th>43</th>
      <td>medical</td>
      <td>[12, 0]</td>
      <td>341.0</td>
      <td>364.76</td>
      <td>0.14</td>
      <td>True</td>
    </tr>
    <tr>
      <th>44</th>
      <td>medical</td>
      <td>[15, 30]</td>
      <td>237.0</td>
      <td>268.92</td>
      <td>0.34</td>
      <td>True</td>
    </tr>
    <tr>
      <th>45</th>
      <td>medical</td>
      <td>[22, 0]</td>
      <td>114.0</td>
      <td>100.98</td>
      <td>0.22</td>
      <td>True</td>
    </tr>
    <tr>
      <th>46</th>
      <td>surgical</td>
      <td>[6, 0]</td>
      <td>139.0</td>
      <td>127.08</td>
      <td>0.16</td>
      <td>True</td>
    </tr>
    <tr>
      <th>47</th>
      <td>surgical</td>
      <td>[9, 30]</td>
      <td>154.0</td>
      <td>151.67</td>
      <td>0.11</td>
      <td>True</td>
    </tr>
    <tr>
      <th>48</th>
      <td>surgical</td>
      <td>[12, 0]</td>
      <td>136.0</td>
      <td>140.98</td>
      <td>0.16</td>
      <td>True</td>
    </tr>
    <tr>
      <th>49</th>
      <td>surgical</td>
      <td>[15, 30]</td>
      <td>105.0</td>
      <td>109.65</td>
      <td>0.12</td>
      <td>True</td>
    </tr>
    <tr>
      <th>50</th>
      <td>surgical</td>
      <td>[22, 0]</td>
      <td>48.0</td>
      <td>46.69</td>
      <td>0.11</td>
      <td>True</td>
    </tr>
    <tr>
      <th>51</th>
      <td>haem/onc</td>
      <td>[6, 0]</td>
      <td>39.0</td>
      <td>45.23</td>
      <td>0.10</td>
      <td>True</td>
    </tr>
    <tr>
      <th>52</th>
      <td>haem/onc</td>
      <td>[9, 30]</td>
      <td>59.0</td>
      <td>71.80</td>
      <td>0.23</td>
      <td>True</td>
    </tr>
    <tr>
      <th>53</th>
      <td>haem/onc</td>
      <td>[12, 0]</td>
      <td>61.0</td>
      <td>85.12</td>
      <td>0.60</td>
      <td>True</td>
    </tr>
    <tr>
      <th>54</th>
      <td>haem/onc</td>
      <td>[15, 30]</td>
      <td>55.0</td>
      <td>64.24</td>
      <td>0.17</td>
      <td>True</td>
    </tr>
    <tr>
      <th>55</th>
      <td>haem/onc</td>
      <td>[22, 0]</td>
      <td>18.0</td>
      <td>18.58</td>
      <td>0.07</td>
      <td>True</td>
    </tr>
    <tr>
      <th>56</th>
      <td>paediatric</td>
      <td>[6, 0]</td>
      <td>71.0</td>
      <td>46.46</td>
      <td>0.98</td>
      <td>True</td>
    </tr>
    <tr>
      <th>57</th>
      <td>paediatric</td>
      <td>[9, 30]</td>
      <td>75.0</td>
      <td>64.15</td>
      <td>0.30</td>
      <td>True</td>
    </tr>
    <tr>
      <th>58</th>
      <td>paediatric</td>
      <td>[12, 0]</td>
      <td>62.0</td>
      <td>69.05</td>
      <td>0.10</td>
      <td>True</td>
    </tr>
    <tr>
      <th>59</th>
      <td>paediatric</td>
      <td>[15, 30]</td>
      <td>47.0</td>
      <td>54.55</td>
      <td>0.18</td>
      <td>True</td>
    </tr>
    <tr>
      <th>60</th>
      <td>paediatric</td>
      <td>[22, 0]</td>
      <td>14.0</td>
      <td>16.73</td>
      <td>0.17</td>
      <td>True</td>
    </tr>
  </tbody>
</table>
</div>

\(W^2\) is low for most services and prediction times, so the arrival rates and the Poisson assumption fit well. The largest values are paediatric at 06:00 (0.98; 71 arrivals observed, 46 expected) and medical at 06:00 (0.72). Haem/onc at 12:00 (0.60) has fewer arrivals than expected (61 observed, 85 expected).

### Subgroup calibration rows

For each MADCAP grouping registered on the classifier (age group by default), the probability-quality target writes one row per prediction time and subgroup, with `component == "subgroup_calibration"`. Each row gives `n_samples`, the observed `n_positive_cases`, and `expected_positive_cases` (the sum of predicted probabilities). They use the same snapshots, calibrated model and subgroup labels as the MADCAP-by-group charts, so the numbers match the charts. `reliable` is true when there are at least 30 positive cases. Snapshots with an unknown subgroup are left out, as in the charts.

Below, one prediction time is shown, with observed minus expected admissions for each age group.

```python
subgroup_rows = scalars_df[scalars_df["component"] == "subgroup_calibration"].copy()
subgroup_rows["observed_minus_expected"] = (
    subgroup_rows["n_positive_cases"] - subgroup_rows["expected_positive_cases"]
)
first_time = subgroup_rows["prediction_time"].iloc[0]
subgroup_cols = [
    "prediction_time",
    "grouping",
    "subgroup",
    "n_samples",
    "n_positive_cases",
    "expected_positive_cases",
    "observed_minus_expected",
    "reliable",
]
display(
    subgroup_rows[subgroup_rows["prediction_time"].apply(lambda pt: pt == first_time)][
        subgroup_cols
    ].round(1)
)

```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>prediction_time</th>
      <th>grouping</th>
      <th>subgroup</th>
      <th>n_samples</th>
      <th>n_positive_cases</th>
      <th>expected_positive_cases</th>
      <th>observed_minus_expected</th>
      <th>reliable</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>6</th>
      <td>[6, 0]</td>
      <td>age_group</td>
      <td>Adults 65 or over</td>
      <td>219.0</td>
      <td>85.0</td>
      <td>63.9</td>
      <td>21.1</td>
      <td>True</td>
    </tr>
    <tr>
      <th>7</th>
      <td>[6, 0]</td>
      <td>age_group</td>
      <td>Adults &lt; 65</td>
      <td>786.0</td>
      <td>116.0</td>
      <td>111.3</td>
      <td>4.7</td>
      <td>True</td>
    </tr>
    <tr>
      <th>8</th>
      <td>[6, 0]</td>
      <td>age_group</td>
      <td>Children</td>
      <td>56.0</td>
      <td>9.0</td>
      <td>7.2</td>
      <td>1.8</td>
      <td>False</td>
    </tr>
  </tbody>
</table>
</div>

At 06:00, adults aged 65 or over have more admissions than the model expects (85 observed, about 64 expected), while adults under 65 and children are close to expected. Children have fewer than 30 admissions, so their row is marked as not reliable. The same counts underlie the MADCAP-by-age chart for this prediction time.

## Summary

In this notebook I have shown how to run a systematic evaluation with `patientflow.evaluate`. I built ED-current PMF dicts with `get_prob_dist_by_service`, registered them on `EvaluationInputsBuilder` together with admission classifiers, YTA arrival deltas, and three distribution benchmarks: a rate for each service calculated from the training data, which decides which charts are flagged, plus the hospital-wide binomial and the specialty-proportions baseline from notebook **3d** for reference. I declared the evaluation tasks with `standard_ed_targets()`, ran `run_evaluation` with a seed, and read `evaluation_rows` from `scalars.json`: observed and expected totals and \(W^2\) for bed demand and arrivals, and subgroup calibration rows for the classifier. Use those scalars to triage where to look; a next step might be to open the EPUDD plots to diagnose what is wrong.

Notebook 3d covered the same ED-current PMFs manually (EPUDD plots and scalar MAE against the specialty-proportions baseline). Notebook 3f covered yet-to-arrive arrival deltas and survival-curve bed demand in more detail. To include those components in this evaluation (YTA bed-demand EPUDD based on survival curve, for example), add the corresponding `EvaluationTarget` rows (or enable the extra flags on `standard_ed_targets()`) and wire them with matching `add_*` calls and distinct flow_name values in section 4.
