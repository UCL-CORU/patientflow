"""Tests for the evaluation outputs added for UCL-CORU/patientflow#275, #276 and #279.

#275: seed, observed and expected totals, subgroup rows. #276: W² for
``arrival_deltas``. #279: benchmark rate for each service.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from patientflow.evaluate.handlers import (
    evaluate_distribution,
)
from patientflow.evaluate.inputs import (
    EvaluationInputsBuilder,
    EvaluationTarget,
)
from patientflow.evaluate.runner import run_evaluation
from patientflow.evaluate.scalars import (
    ScalarsCollector,
)
from patientflow.load import get_model_key
from patientflow.predict.demand import FlowSelection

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


# --- Seed --------------------------------------------------------------------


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


def _ed_current_inputs(ed_visits, prob_by_service, *, cohort=True):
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
