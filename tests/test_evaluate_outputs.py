"""Tests for the evaluation outputs added for UCL-CORU/patientflow#275, #276 and #279.

#275: seed, observed and expected totals, subgroup rows. #276: W² for
``arrival_deltas``. #279: benchmark rate for each service.
"""

from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from patientflow.evaluate.calibration import (
    poisson_pmf_covering,
    rpit_cvm_calibration_score,
)
from patientflow.evaluate.handlers import (
    _arrival_poisson_prob_dist_dict,
    evaluate_arrival_deltas,
    evaluate_classifier_probability_quality,
    evaluate_distribution,
)
from patientflow.evaluate.inputs import (
    EvaluationInputsBuilder,
    EvaluationTarget,
    MadcapGrouping,
)
from patientflow.evaluate.observations import count_cohort_size
from patientflow.evaluate.runner import run_evaluation
from patientflow.evaluate.scalars import (
    SUBGROUP_CALIBRATION_COMPONENT,
    ScalarsCollector,
    scalar_merge_key,
)
from patientflow.load import get_model_key
from patientflow.model_artifacts import TrainedClassifier, TrainingResults
from patientflow.predict.demand import FlowSelection
from patientflow.train.classifiers import FeatureColumnTransformer
from patientflow.viz.observed_against_expected import (
    _arrival_counts_for_clock,
    _final_arrival_deltas_for_clock,
)

PT = (10, 0)
WINDOW = timedelta(hours=2)
MODEL_NAME = "beds"


def _prediction_dict(times=(PT,)) -> dict:
    return {pt: WINDOW for pt in times}


def _builder() -> EvaluationInputsBuilder:
    return EvaluationInputsBuilder(
        flow_selection=FlowSelection.emergency_only(),
        prediction_dict=_prediction_dict(),
    )


def _dates(n: int) -> list[date]:
    return [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]


# --- Poisson support ---------------------------------------------------------


def test_poisson_pmf_covering_includes_observed_and_tail():
    pmf = poisson_pmf_covering(2.0, observed=30)
    assert len(pmf) == 31
    assert pmf.sum() == pytest.approx(1.0, abs=1e-9)

    pmf_small = poisson_pmf_covering(2.0, observed=0)
    assert 1 - pmf_small.sum() < 1e-11

    zero = poisson_pmf_covering(0.0, observed=3)
    assert list(zero) == [1.0, 0.0, 0.0, 0.0]


# --- Arrival counts, totals and W² -------------------------------------------

YTA_INTERVAL = timedelta(minutes=15)
RATE_PER_INTERVAL = 0.5  # 8 intervals in a 2-hour window: 4 expected per date


def _constant_rate_model(rate: float = RATE_PER_INTERVAL) -> SimpleNamespace:
    """Fitted-model stand-in with the same rate in every 15-minute interval."""
    by_time = {
        (datetime(2024, 1, 1) + i * YTA_INTERVAL).time(): rate for i in range(96)
    }
    return SimpleNamespace(
        yta_time_interval=YTA_INTERVAL,
        weights={
            "medical": {
                "arrival_rates_dict": by_time,
                "arrival_rates_by_weekday": {d: by_time for d in range(7)},
            }
        },
    )


def _arrivals_in_window(counts_by_date: dict[date, int]) -> pd.DataFrame:
    """Arrivals inside the 10:00–12:00 window, plus one outside it each day."""
    rows = []
    for d, n in counts_by_date.items():
        for i in range(n):
            rows.append(datetime.combine(d, time(10, 5)) + timedelta(minutes=10 * i))
        rows.append(datetime.combine(d, time(15, 0)))  # outside the window
    return pd.DataFrame({"arrival_datetime": pd.to_datetime(rows)})


def test_arrival_counts_match_deltas_and_hand_values():
    dates = _dates(3)
    counts = {dates[0]: 6, dates[1]: 0, dates[2]: 3}
    df = _arrivals_in_window(counts)
    model = _constant_rate_model()

    pairs = _arrival_counts_for_clock(
        df,
        PT,
        dates,
        WINDOW,
        YTA_INTERVAL,
        arrival_rate_model=model,
        filter_key="medical",
    )
    assert pairs == [(6.0, 4.0), (0.0, 4.0), (3.0, 4.0)]

    deltas = _final_arrival_deltas_for_clock(
        df,
        PT,
        dates,
        WINDOW,
        YTA_INTERVAL,
        arrival_rate_model=model,
        filter_key="medical",
    )
    assert deltas == [2.0, -4.0, -1.0]


def _arrival_target() -> EvaluationTarget:
    return EvaluationTarget(
        flow_name="ed_yta_arrival_rates",
        flow_type="admissions",
        evaluation_mode="arrival_deltas",
        component="arrivals",
        observation_mode="arrived_in_window",
    )


def _arrival_inputs(df: pd.DataFrame, dates: list[date], **services):
    by_service = {"medical": df, **services}
    model = _constant_rate_model()
    return (
        _builder()
        .with_evaluation_targets([_arrival_target()])
        .add_arrival_deltas(
            "ed_yta_arrival_rates",
            arrivals_by_service=by_service,
            snapshot_dates=dates,
            predictors_by_service={svc: model for svc in by_service},
            filter_keys_by_service={svc: "medical" for svc in by_service},
            yta_time_interval=YTA_INTERVAL,
        )
        .build()
    )


def test_evaluate_arrival_deltas_totals_and_w2(tmp_path: Path):
    dates = _dates(3)
    counts = {dates[0]: 6, dates[1]: 0, dates[2]: 3}
    inputs = _arrival_inputs(_arrivals_in_window(counts), dates)
    collector = ScalarsCollector()

    evaluate_arrival_deltas(
        inputs,
        _arrival_target(),
        arrivals_dir=tmp_path,
        collector=collector,
        charts="none",
        seed=11,
    )

    (row,) = collector.as_list()
    assert row["observed_total"] == 9
    assert row["expected_total"] == pytest.approx(12.0)
    # The difference of totals is the sum of the plotted deltas.
    assert row["observed_total"] - row["expected_total"] == pytest.approx(
        2.0 - 4.0 - 1.0
    )
    assert row["rpit_cvm_n_observations"] == 3
    assert row["rpit_cvm_seed"] == 11
    assert row["chart_flagged"] is False


def test_evaluate_arrival_deltas_inactive_service_has_model_expected(tmp_path: Path):
    dates = _dates(2)
    inputs = _arrival_inputs(
        _arrivals_in_window({d: 2 for d in dates}),
        dates,
        surgical=pd.DataFrame({"arrival_datetime": pd.to_datetime([])}),
    )
    collector = ScalarsCollector()

    evaluate_arrival_deltas(
        inputs, _arrival_target(), arrivals_dir=tmp_path, collector=collector
    )

    surgical = next(r for r in collector.as_list() if r["service"] == "surgical")
    assert surgical["skip_reason"] == "inactive_service"
    assert surgical["observed_total"] == 0
    assert surgical["expected_total"] == pytest.approx(8.0)
    assert "rpit_cvm_mean_w2" not in surgical


def _arrival_w2(observed: np.ndarray, expected: float) -> float:
    dates = _dates(len(observed))
    counts = [(float(x), expected) for x in observed]
    result = rpit_cvm_calibration_score(
        _arrival_poisson_prob_dist_dict(counts, dates), seed=0
    )
    assert result is not None
    return result.mean_w2


def test_arrival_w2_near_one_sixth_when_counts_follow_the_model():
    rng = np.random.default_rng(1)
    mean = 4.0
    assert _arrival_w2(rng.poisson(mean, size=400), mean) < 0.5


def test_arrival_w2_detects_overdispersion_and_shift():
    rng = np.random.default_rng(2)
    mean = 4.0
    calibrated = _arrival_w2(rng.poisson(mean, size=400), mean)
    # Same mean, variance four times the mean.
    overdispersed = rng.negative_binomial(n=mean / 3, p=1 / 4, size=400)
    assert overdispersed.mean() == pytest.approx(mean, rel=0.2)
    assert _arrival_w2(overdispersed, mean) > calibrated + 1.0
    # Mean shifted up by half.
    assert _arrival_w2(rng.poisson(mean * 1.5, size=400), mean) > calibrated + 1.0


# --- Distribution totals and seed --------------------------------------------


def _ed_current_target() -> EvaluationTarget:
    return EvaluationTarget(
        flow_name="ed_current_beds",
        flow_type="admissions",
        evaluation_mode="distribution",
        component="bed_demand_ed_current",
        observation_mode="admitted_at_some_point",
    )


def _ed_visits(admitted_by_date: dict[date, list[str | None]]) -> pd.DataFrame:
    """One row per ED patient; value is the admitting service or None."""
    rows = []
    for d, patients in admitted_by_date.items():
        for svc in patients:
            rows.append(
                {
                    "snapshot_date": d,
                    "prediction_time": PT,
                    "is_admitted": svc is not None,
                    "specialty": svc,
                }
            )
    return pd.DataFrame(rows)


def _pmf_leaves(dates: list[date], pmf: list[float]) -> dict:
    mk = get_model_key(MODEL_NAME, PT)
    return {mk: {d: {"agg_predicted": {"agg_proba": np.array(pmf)}} for d in dates}}


def _ed_current_inputs(ed_visits, prob_by_service, *, rates=None, cohort=True):
    builder = (
        _builder()
        .with_evaluation_targets([_ed_current_target()])
        .add_distributions_from_service_dict(
            "ed_current_beds",
            prob_dist_by_service=prob_by_service,
            model_name=MODEL_NAME,
        )
        .add_distribution_observations(
            "ed_current_beds",
            ed_visits_by_service={svc: ed_visits for svc in prob_by_service},
        )
    )
    if cohort:
        builder = builder.add_distribution_benchmark_cohort(
            admissions_ed_visits=ed_visits
        )
    if rates is not None:
        builder = builder.add_distribution_benchmark_rates("ed_current_beds", rates)
    return builder.build()


def _evaluate_ed_current(inputs, tmp_path: Path, seed=None) -> list[dict]:
    collector = ScalarsCollector()
    evaluate_distribution(
        inputs,
        _ed_current_target(),
        distributions_dir=tmp_path,
        collector=collector,
        charts="none",
        seed=seed,
    )
    return collector.as_list()


def test_distribution_totals_match_hand_values(tmp_path: Path):
    dates = _dates(3)
    ed_visits = _ed_visits(
        {
            dates[0]: ["medical", "medical", None],
            dates[1]: [None, None],  # a day with nothing observed
            dates[2]: ["medical", None],
        }
    )
    # Mean of [0.7, 0.2, 0.1] is 0.4 per snapshot.
    inputs = _ed_current_inputs(
        ed_visits, {"medical": _pmf_leaves(dates, [0.7, 0.2, 0.1])}
    )

    (row,) = _evaluate_ed_current(inputs, tmp_path)

    assert row["observed_total"] == 3
    assert row["expected_total"] == pytest.approx(1.2)


def test_same_seed_gives_identical_w2_and_is_recorded(tmp_path: Path):
    dates = _dates(30)
    rng = np.random.default_rng(3)
    ed_visits = _ed_visits(
        {
            d: ["medical" if rng.random() < 0.3 else None for _ in range(5)]
            for d in dates
        }
    )
    inputs = _ed_current_inputs(
        ed_visits, {"medical": _pmf_leaves(dates, [0.2, 0.3, 0.3, 0.1, 0.05, 0.05])}
    )

    first = _evaluate_ed_current(inputs, tmp_path, seed=42)[0]
    second = _evaluate_ed_current(inputs, tmp_path, seed=42)[0]

    assert first["rpit_cvm_mean_w2"] == second["rpit_cvm_mean_w2"]
    assert first["rpit_cvm_benchmark_mean_w2"] == second["rpit_cvm_benchmark_mean_w2"]
    assert first["rpit_cvm_seed"] == 42
    assert first["rpit_cvm_benchmark_seed"] == 42

    unseeded = _evaluate_ed_current(inputs, tmp_path)[0]
    assert unseeded["rpit_cvm_seed"] is None


def test_run_evaluation_passes_seed_and_records_it(tmp_path: Path):
    dates = _dates(30)
    rng = np.random.default_rng(4)
    ed_visits = _ed_visits(
        {
            d: ["medical" if rng.random() < 0.3 else None for _ in range(5)]
            for d in dates
        }
    )
    inputs = _ed_current_inputs(
        ed_visits, {"medical": _pmf_leaves(dates, [0.2, 0.3, 0.3, 0.1, 0.05, 0.05])}
    )

    w2 = []
    for name in ("a", "b"):
        out = run_evaluation(tmp_path, inputs, run_name=name, charts="none", seed=5)
        rows = json.loads(out["scalars_path"].read_text())["evaluation_rows"]
        w2.append(rows[0]["rpit_cvm_mean_w2"])
        manifest = yaml.safe_load(out["manifest_path"].read_text())
        assert manifest["evaluation"]["seed"] == 5
    assert w2[0] == w2[1]


# --- Service-rate benchmark --------------------------------------------------


def test_count_cohort_size_ed_counts_everyone_in_ed():
    d = date(2024, 1, 1)
    ed_visits = _ed_visits({d: ["medical", "surgical", None, None]})
    n = count_cohort_size(
        "admitted_at_some_point",
        snapshot_date=d,
        prediction_time=PT,
        ed_visits=ed_visits,
    )
    assert n == 4


def test_count_cohort_size_departures_filters_admission_type():
    d = date(2024, 1, 1)
    inpatients = pd.DataFrame(
        {
            "snapshot_date": [d, d, d],
            "prediction_time": [PT, PT, PT],
            "admission_type": ["elective", "emergency", "emergency"],
        }
    )
    n = count_cohort_size(
        "departed_in_window",
        snapshot_date=d,
        prediction_time=PT,
        inpatient_visits=inpatients,
        admission_type="emergency",
    )
    assert n == 2
    assert (
        count_cohort_size(
            "arrived_in_window", snapshot_date=d, prediction_time=PT, ed_visits=None
        )
        is None
    )


def _simulated_ed(dates, n_in_ed: int, p_medical: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return _ed_visits(
        {
            d: ["medical" if rng.random() < p_medical else None for _ in range(n_in_ed)]
            for d in dates
        }
    )


def test_service_rate_benchmark_near_one_sixth_with_true_rate(tmp_path: Path):
    dates = _dates(300)
    n_in_ed, p = 20, 0.15
    ed_visits = _simulated_ed(dates, n_in_ed, p, seed=5)
    # Model PMF deliberately shorter than n: the benchmark must not use it.
    inputs = _ed_current_inputs(
        ed_visits,
        {"medical": _pmf_leaves(dates, [0.1, 0.2, 0.3, 0.2, 0.1, 0.1])},
        rates={"medical": {PT: p}},
    )

    (row,) = _evaluate_ed_current(inputs, tmp_path, seed=1)

    assert row["rpit_cvm_service_rate_p"] == p
    assert row["rpit_cvm_service_rate_mean_w2"] < 0.5
    assert row["rpit_cvm_service_rate_seed"] == 1
    assert row["rpit_cvm_service_rate_w2_reduction"] == pytest.approx(
        row["rpit_cvm_service_rate_mean_w2"] - row["rpit_cvm_mean_w2"]
    )


def test_service_rate_benchmark_uses_everyone_in_ed_as_n(tmp_path: Path):
    """With n = everyone in ED, a rate of 1 predicts exactly what is observed."""
    dates = _dates(5)
    ed_visits = _ed_visits({d: ["medical"] * 3 for d in dates})
    inputs = _ed_current_inputs(
        ed_visits,
        # A collapsed one-point PMF at 0, as for large cohorts with 0/1
        # probabilities. Taking n from it would give Binomial(0, 1).
        {"medical": _pmf_leaves(dates, [1.0])},
        rates={"medical": {PT: 1.0}},
    )

    (row,) = _evaluate_ed_current(inputs, tmp_path, seed=0)

    # Binomial(3, 1) is a point mass on the observed 3, so the randomised PIT
    # is uniform and W² averages about 1/6. With n = 0 every PIT would be 1,
    # giving W² of about 1.67.
    assert row["rpit_cvm_service_rate_mean_w2"] < 0.3
    assert row["rpit_cvm_mean_w2"] > 1.5


def test_service_rate_missing_rate_and_existing_fields_unchanged(tmp_path: Path):
    dates = _dates(30)
    ed_visits = _simulated_ed(dates, 10, 0.2, seed=6)
    pmf = [0.1, 0.3, 0.3, 0.2, 0.1]
    prob = {"medical": _pmf_leaves(dates, pmf), "surgical": _pmf_leaves(dates, pmf)}
    ed_visits.loc[ed_visits.index[::7], "specialty"] = "surgical"

    without = _evaluate_ed_current(
        _ed_current_inputs(ed_visits, prob), tmp_path, seed=3
    )
    with_rates = _evaluate_ed_current(
        _ed_current_inputs(ed_visits, prob, rates={"medical": {PT: 0.2}}),
        tmp_path,
        seed=3,
    )

    by_svc = {r["service"]: r for r in with_rates}
    assert "rpit_cvm_service_rate_mean_w2" in by_svc["medical"]
    assert not any(k.startswith("rpit_cvm_service_rate") for k in by_svc["surgical"])
    for before in without:
        after = by_svc[before["service"]]
        for key, value in before.items():
            assert after[key] == value, key


def test_service_rate_rejected_for_arrival_modes(tmp_path: Path):
    target = EvaluationTarget(
        flow_name="ed_yta_beds",
        flow_type="admissions",
        evaluation_mode="distribution",
        component="bed_demand_ed_yta",
        observation_mode="arrived_in_window",
    )
    inputs = (
        _builder()
        .with_evaluation_targets([target])
        .add_distributions_from_service_dict(
            "ed_yta_beds",
            prob_dist_by_service={"medical": _pmf_leaves(_dates(2), [0.5, 0.5])},
            model_name=MODEL_NAME,
        )
        .add_distribution_benchmark_rates("ed_yta_beds", {"medical": {PT: 0.1}})
        .build()
    )
    with pytest.raises(ValueError, match="no fixed cohort"):
        evaluate_distribution(
            inputs, target, distributions_dir=tmp_path, collector=ScalarsCollector()
        )


@pytest.mark.parametrize(
    "rates, message",
    [
        ({"medical": {PT: 1.5}}, "between 0 and 1"),
        ({"medical": {(10, 0, 0): 0.1}}, "hour, minute"),
    ],
)
def test_add_distribution_benchmark_rates_validates(rates, message):
    with pytest.raises(ValueError, match=message):
        _builder().add_distribution_benchmark_rates("ed_current_beds", rates)


# --- Subgroup rows -----------------------------------------------------------


def _fitted_classifier(prediction_time=PT) -> TrainedClassifier:
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = (x + rng.normal(scale=0.5, size=200) > 0).astype(int)
    pipeline = Pipeline(
        [
            ("feature_columns", FeatureColumnTransformer()),
            ("classifier", LogisticRegression()),
        ]
    )
    pipeline.fit(pd.DataFrame({"x": x}), y)
    return TrainedClassifier(
        training_results=TrainingResults(
            prediction_time=prediction_time,
            training_info={
                "dataset_info": {
                    "train_valid_test_positive_cases": {"train": 10, "valid": 5}
                }
            },
        ),
        pipeline=pipeline,
        selected_eval_metrics={
            "auroc": 0.8,
            "auprc": 0.7,
            "log_loss": 0.4,
            "split": "valid",
        },
    )


def _classifier_visits(n: int = 60, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame(
        {
            "visit_number": np.arange(n),
            "snapshot_date": date(2024, 1, 1),
            "prediction_time": [PT] * n,
            "x": x,
            "is_admitted": (x + rng.normal(scale=0.5, size=n) > 0).astype(int),
            "sex": rng.choice(["F", "M"], size=n),
            "ethnicity": rng.choice(["A", "B", "unknown"], size=n),
        }
    )


def _subgroup_rows(visits, groupings, tmp_path: Path) -> list[dict]:
    target = EvaluationTarget(
        flow_name="admissions",
        flow_type="admissions",
        evaluation_mode="classifier_probability_quality",
        component="admissions",
        observation_mode="admitted_at_some_point",
    )
    inputs = (
        _builder()
        .add_classifier(
            "admissions",
            [_fitted_classifier()],
            visits,
            "is_admitted",
            madcap_groupings=groupings,
        )
        .with_evaluation_targets([target])
        .build()
    )
    collector = ScalarsCollector()
    evaluate_classifier_probability_quality(
        inputs, target, classifiers_dir=tmp_path, collector=collector, charts="none"
    )
    return [
        r
        for r in collector.as_list()
        if r["component"] == SUBGROUP_CALIBRATION_COMPONENT
    ]


def test_subgroup_rows_add_up_when_every_subgroup_is_known(tmp_path: Path):
    visits = _classifier_visits()
    rows = _subgroup_rows(
        visits, [MadcapGrouping("sex", "Sex", "madcap_by_sex")], tmp_path
    )

    assert sorted(r["subgroup"] for r in rows) == ["F", "M"]
    assert sum(r["n_samples"] for r in rows) == len(visits)
    assert sum(r["n_positive_cases"] for r in rows) == visits["is_admitted"].sum()

    pipeline = _fitted_classifier().pipeline
    assert pipeline is not None
    preds = pipeline.predict_proba(visits[["x"]])[:, 1]
    assert sum(r["expected_positive_cases"] for r in rows) == pytest.approx(preds.sum())
    for r in rows:
        assert r["grouping"] == "sex"
        assert r["prediction_time"] == list(PT)
        assert r["reliable"] == (r["n_positive_cases"] >= 30)
    # Each subgroup row has its own merge key.
    assert len({scalar_merge_key(r) for r in rows}) == len(rows)


def test_subgroup_rows_leave_out_unknown_as_madcap_does(tmp_path: Path):
    visits = _classifier_visits()
    rows = _subgroup_rows(
        visits, [MadcapGrouping("ethnicity", "Ethnicity", "madcap_by_eth")], tmp_path
    )

    assert sorted(r["subgroup"] for r in rows) == ["A", "B"]
    assert sum(r["n_samples"] for r in rows) == int(
        (visits["ethnicity"] != "unknown").sum()
    )


def _classifier_inputs(model, visits, groupings):
    target = EvaluationTarget(
        flow_name="admissions",
        flow_type="admissions",
        evaluation_mode="classifier_probability_quality",
        component="admissions",
        observation_mode="admitted_at_some_point",
    )
    inputs = (
        _builder()
        .add_classifier(
            "admissions", [model], visits, "is_admitted", madcap_groupings=groupings
        )
        .with_evaluation_targets([target])
        .build()
    )
    return inputs, target


def test_subgroup_rows_fail_for_a_model_with_no_pipeline(tmp_path: Path):
    model = _fitted_classifier()
    model.pipeline = None
    inputs, target = _classifier_inputs(
        model, _classifier_visits(), [MadcapGrouping("sex", "Sex", "madcap_by_sex")]
    )
    with pytest.raises(ValueError, match="no pipeline"):
        evaluate_classifier_probability_quality(
            inputs, target, classifiers_dir=tmp_path, collector=ScalarsCollector()
        )
    # Fails before any chart is drawn.
    assert not list(tmp_path.glob("*.png"))


def test_subgroup_rows_fail_without_prediction_time(tmp_path: Path):
    visits = _classifier_visits().drop(columns="prediction_time")
    inputs, target = _classifier_inputs(
        _fitted_classifier(), visits, [MadcapGrouping("sex", "Sex", "madcap_by_sex")]
    )
    with pytest.raises(ValueError, match="prediction_time"):
        evaluate_classifier_probability_quality(
            inputs,
            target,
            classifiers_dir=tmp_path,
            collector=ScalarsCollector(),
            charts="none",
        )
