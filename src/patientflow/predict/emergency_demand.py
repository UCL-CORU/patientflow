"""Emergency demand prediction module.

This module provides functionality for predicting emergency department demand,
including specialty-specific predictions for both current patients and yet-to-arrive patients.
It handles probability calculations, model predictions, and threshold-based resource estimation.

The module integrates multiple prediction models:
- Admission prediction classifier
- Specialty sequence predictor
- Yet-to-arrive weighted Poisson predictor

Functions
---------
add_missing_columns : function
    Add missing columns required by the prediction pipeline
find_probability_threshold_index : function
    Find index where cumulative probability exceeds threshold
get_specialty_probs : function
    Calculate specialty probability distributions
create_predictions : function
    Create predictions for emergency demand

"""

import warnings
from typing import List, Dict, Tuple, Union, Optional, Any
from datetime import date, timedelta
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


from patientflow.calculate.admission_in_prediction_window import (
    calculate_probability,
    calculate_admission_probability_from_survival_curve,
)

from patientflow.aggregate import (
    model_input_to_pred_proba,
    pred_proba_to_agg_predicted,
)

from patientflow.predictors.sequence_to_outcome_predictor import (
    SequenceToOutcomePredictor,
)
from patientflow.predictors.value_to_outcome_predictor import ValueToOutcomePredictor
from patientflow.predictors.subgroup_predictor import MultiSubgroupPredictor
from patientflow.predictors.incoming_admission_predictors import (
    ParametricIncomingAdmissionPredictor,
    EmpiricalIncomingAdmissionPredictor,
)
from patientflow.model_artifacts import TrainedClassifier

# SettingWithCopyWarning was removed in pandas 3.0 (CoW is now default)
if hasattr(pd.errors, "SettingWithCopyWarning"):
    warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)


def warn_specialty_mismatch(
    requested: set,
    trained: set,
    source_label: str,
    *,
    stacklevel: int = 3,
) -> None:
    """Backward-compatible re-export; implementation in ``predict.service``."""
    from patientflow.predict.service import (
        warn_specialty_mismatch as _warn_specialty_mismatch,
    )

    return _warn_specialty_mismatch(
        requested, trained, source_label, stacklevel=stacklevel
    )


def add_missing_columns(pipeline, df):
    """Add missing columns required by the prediction pipeline from the training data.

    This is a legacy function for older model artifacts that don't include
    FeatureColumnTransformer in their pipeline. For newer models, the pipeline
    handles column selection automatically via the transformer step.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        The trained pipeline containing the feature transformer
    df : pandas.DataFrame
        Input dataframe that may be missing required columns

    Returns
    -------
    pandas.DataFrame
        DataFrame with missing columns added and filled with appropriate default values

    Notes
    -----
    Adds columns with default values based on column name patterns:
    - lab_orders_, visited_, has_ : False
    - num_, total_ : 0
    - latest_ : pd.NA
    - arrival_method : "None"
    - others : pd.NA

    For newer models with FeatureColumnTransformer in the pipeline, this function
    is not needed as the transformer handles column selection automatically.
    """
    # check input data for missing columns
    column_transformer = pipeline.named_steps["feature_transformer"]

    # Function to get feature names before one-hot encoding
    def get_feature_names_before_encoding(column_transformer):
        feature_names = []
        for name, transformer, columns in column_transformer.transformers:
            if isinstance(transformer, OneHotEncoder):
                feature_names.extend(columns)
            elif isinstance(transformer, OrdinalEncoder):
                feature_names.extend(columns)
            elif isinstance(transformer, StandardScaler):
                feature_names.extend(columns)
            else:
                feature_names.extend(columns)
        return feature_names

    feature_names_before_encoding = get_feature_names_before_encoding(
        column_transformer
    )

    added_columns = []
    for missing_col in set(feature_names_before_encoding).difference(set(df.columns)):
        if missing_col.startswith(("lab_orders_", "visited_", "has_")):
            df[missing_col] = False
        elif missing_col.startswith(("num_", "total_")):
            df[missing_col] = 0
        elif missing_col.startswith("latest_"):
            df[missing_col] = pd.NA
        elif missing_col == "arrival_method":
            df[missing_col] = "None"
        else:
            df[missing_col] = pd.NA
        added_columns.append(missing_col)

    if added_columns:
        warnings.warn(
            "The following columns were used in training, but not found in the "
            "real-time data. These have been added to the dataframe: "
            f"{', '.join(added_columns)}",
            UserWarning,
            stacklevel=2,
        )

    return df


def dataframe_for_classifier_predict_proba(pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` for ``pipeline.predict_proba``.

    Callers pass ``elapsed_los`` (and any other duration columns) as
    ``timedelta64``. Each column is converted to numeric seconds unless the
    pipeline was fitted with that column as a timedelta:

    - Pipelines with a ``feature_columns`` step (``FeatureColumnTransformer``)
      record what they were fitted on: a timedelta column has a learned
      default of ``pd.Timedelta(0)`` and is converted to seconds inside the
      column transformer, so it is passed through unchanged. A column fitted
      as numeric seconds (learned default ``0.0``) is converted to seconds
      here.
    - Legacy pipelines (no ``feature_columns`` step) expect numeric seconds
      for ``elapsed_los``.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        Trained classifier pipeline (calibrated or not).
    df : pandas.DataFrame
        Snapshot rows; ``elapsed_los`` must be timedelta when required by callers.

    Returns
    -------
    pandas.DataFrame
        Copy suitable to pass to ``predict_proba``.
    """
    out = df.copy()
    if "feature_columns" not in pipeline.named_steps:
        out["elapsed_los"] = out["elapsed_los"].dt.total_seconds()
        return out
    fitted_defaults = getattr(
        pipeline.named_steps["feature_columns"], "column_defaults_", {}
    )
    for col, default in fitted_defaults.items():
        if (
            col in out.columns
            and pd.api.types.is_timedelta64_dtype(out[col])
            and not isinstance(default, (timedelta, np.timedelta64))
        ):
            out[col] = out[col].dt.total_seconds()
    return out


def find_probability_threshold_index(sequence: List[float], threshold: float) -> int:
    """Find index k such that P(X >= k) >= threshold.

    Parameters
    ----------
    sequence : List[float]
        The probability mass function (PMF) of resource needs
    threshold : float
        The probability threshold (e.g., 0.9 for 90%)

    Returns
    -------
    int
        The index k where P(X >= k) >= threshold. This represents the minimum
        number of resources needed with the specified probability.

    Examples
    --------
    >>> pmf = [0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.05]
    >>> find_probability_threshold_index(pmf, 0.9)
    1
    # This means there is a 90% probability of needing at least 1 bed.
    # P(X >= 1) = 1 - P(X < 1) = 1 - 0.05 = 0.95 >= 0.9
    """
    cumulative_sum = 0.0
    for i, value in enumerate(sequence):
        cumulative_sum += value
        if cumulative_sum >= 1 - threshold:
            return i
    return len(sequence) - 1  # Return the last index if the threshold isn't reached


def get_specialty_probs(
    specialties,
    specialty_model,
    snapshots_df,
    special_category_func=None,
    special_category_dict=None,
):
    """Calculate specialty probability distributions for patient visits.

    Parameters
    ----------
    specialties : str
        List of specialty names for which predictions are required
    specialty_model : object
        Trained model for making specialty predictions
    snapshots_df : pandas.DataFrame
        DataFrame containing the data on which predictions are to be made. Must include
        the input_var column if no special_category_func is applied
    special_category_func : callable, optional
        A function that takes a DataFrame row (Series) as input and returns True if the row
        belongs to a special category that requires a fixed probability distribution
    special_category_dict : dict, optional
        A dictionary containing the fixed probability distribution for special category cases.
        Required if special_category_func is provided

    Returns
    -------
    pandas.Series
        A Series containing dictionaries as values. Each dictionary represents the probability
        distribution of specialties for each patient visit

    Raises
    ------
    ValueError
        If special_category_func is provided but special_category_dict is None

    """

    # Convert input_var to tuple if not already a tuple
    if len(snapshots_df[specialty_model.input_var]) > 0 and not isinstance(
        snapshots_df[specialty_model.input_var].iloc[0], tuple
    ):
        snapshots_df.loc[:, specialty_model.input_var] = snapshots_df[
            specialty_model.input_var
        ].apply(lambda x: tuple(x) if x else ())

    if special_category_func and not special_category_dict:
        raise ValueError(
            "special_category_dict must be provided if special_category_func is specified."
        )

    # Function to determine the specialty probabilities
    def determine_specialty(row):
        if special_category_func and special_category_func(row):
            return special_category_dict
        # MultiSubgroupPredictor needs the full row to determine the subgroup;
        # plain SequenceToOutcomePredictor expects just the input tuple.
        elif isinstance(specialty_model, MultiSubgroupPredictor):
            return specialty_model.predict(row)
        else:
            return specialty_model.predict(row[specialty_model.input_var])

    # Apply the determine_specialty function to each row
    specialty_prob_series = snapshots_df.apply(determine_specialty, axis=1)

    # Find all unique keys used in any dictionary within the series
    all_keys = set().union(
        *(d.keys() for d in specialty_prob_series if isinstance(d, dict))
    )

    # Combine all_keys with the specialties requested
    all_keys = set(all_keys).union(set(specialties))

    # Ensure each dictionary contains all keys found, with default values of 0 for missing keys
    specialty_prob_series = specialty_prob_series.apply(
        lambda d: (
            {key: d.get(key, 0) for key in all_keys} if isinstance(d, dict) else d
        )
    )

    return specialty_prob_series


def create_predictions(
    models: Tuple[
        TrainedClassifier,
        Union[
            SequenceToOutcomePredictor, ValueToOutcomePredictor, MultiSubgroupPredictor
        ],
        Union[
            ParametricIncomingAdmissionPredictor, EmpiricalIncomingAdmissionPredictor
        ],
    ],
    prediction_time: Tuple,
    prediction_snapshots: pd.DataFrame,
    specialties: List[str],
    prediction_window: timedelta,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cdf_cut_points: Optional[List[float]] = None,
    use_admission_in_window_prob: bool = True,
    prediction_date: Optional[date] = None,
) -> Dict[str, Dict[str, Any]]:
    """Create predictions for emergency demand for a single prediction moment.

    Parameters
    ----------
    models : Tuple[TrainedClassifier, Union[SequenceToOutcomePredictor, ValueToOutcomePredictor, MultiSubgroupPredictor], Union[ParametricIncomingAdmissionPredictor, EmpiricalIncomingAdmissionPredictor]]
        Tuple containing:
        - classifier: TrainedClassifier containing admission predictions
        - spec_model: SequenceToOutcomePredictor or ValueToOutcomePredictor or MultiSubgroupPredictor for specialty predictions
        - yet_to_arrive_model: ParametricIncomingAdmissionPredictor or EmpiricalIncomingAdmissionPredictor for yet-to-arrive predictions
    prediction_time : Tuple
        Hour and minute of time for model inference
    prediction_snapshots : pandas.DataFrame
        DataFrame containing prediction snapshots. Must have an 'elapsed_los' column of type timedelta.
    specialties : List[str]
        List of specialty names for predictions (e.g., ['surgical', 'medical'])
    prediction_window : timedelta
        Prediction window as a timedelta object
    x1 : float
        X-coordinate of first point for probability curve
    y1 : float
        Y-coordinate of first point for probability curve
    x2 : float
        X-coordinate of second point for probability curve
    y2 : float
        Y-coordinate of second point for probability curve
    cdf_cut_points : Optional[List[float]], optional
        If provided, return per-specialty lists of threshold indices for each cut point
        (e.g., [0.9, 0.7]). If omitted/None, return the raw PMFs (agg_proba) for
        both in-ED and yet-to-arrive predictions for backward compatibility.
    use_admission_in_window_prob : bool, optional
        Whether to use probability calculation for admission within prediction window for patients
        already in the ED. If False, probability is set to 1.0 for all current ED patients.
        This parameter does not affect the yet-to-arrive predictions. By default True
    prediction_date : Optional[date], optional
        Calendar date for yet-to-arrive predictions when the model was fit with
        ``stratify_by_weekday=True``. Passed through to ``predict()`` on the
        yet-to-arrive model.

    Returns
    -------
    Dict[str, Dict[str, Any]]
        If cdf_cut_points is provided:
            {
                'specialty_name': {
                    'in_ed': [int, int, ...],
                    'yet_to_arrive': [int, int, ...]
                }
            }
        Else (cdf_cut_points is None):
            {
                'specialty_name': {
                    'in_ed': agg_proba (array-like of floats),
                    'yet_to_arrive': agg_proba (array-like of floats)
                }
            }

    Raises
    ------
    TypeError
        If any of the models are not of the expected type or if prediction_window is not a timedelta
    ValueError
        If models have not been fit or if prediction parameters don't match training parameters
        If 'elapsed_los' column is missing or not of type timedelta

    Notes
    -----
    The models in the models dictionary must be ModelResults objects
    that contain either a 'pipeline' or 'calibrated_pipeline' attribute. The pipeline
    will be used for making predictions, with calibrated_pipeline taking precedence
    if both exist.

    Notes on subgroup mapping
    -------------------------
    If the specialty model exposes a 'specialty_to_subgroups' attribute
    (e.g., MultiSubgroupPredictor), that mapping is used to include patients
    for each subspecialty as a union across listed subgroups. If the mapping
    is not available, legacy filtering is used via 'special_func_map': a
    function named by the specialty if present, otherwise the 'default' filter.
    """
    # Validate model types
    classifier, spec_model, yet_to_arrive_model = models

    if not isinstance(classifier, TrainedClassifier):
        raise TypeError("First model must be of type TrainedClassifier")
    if not isinstance(
        spec_model,
        (SequenceToOutcomePredictor, ValueToOutcomePredictor, MultiSubgroupPredictor),
    ):
        raise TypeError(
            "Second model must be of type SequenceToOutcomePredictor or ValueToOutcomePredictor or MultiSubgroupPredictor"
        )
    # Check by class name to handle module reloading in Jupyter notebooks
    yet_to_arrive_class_name = type(yet_to_arrive_model).__name__
    expected_types = (
        "ParametricIncomingAdmissionPredictor",
        "EmpiricalIncomingAdmissionPredictor",
        "DirectAdmissionPredictor",  # Also accept DirectAdmissionPredictor
    )

    if yet_to_arrive_class_name not in expected_types:
        actual_module = type(yet_to_arrive_model).__module__
        raise TypeError(
            f"Third model must be of type ParametricIncomingAdmissionPredictor, "
            f"EmpiricalIncomingAdmissionPredictor, or DirectAdmissionPredictor, "
            f"but got {actual_module}.{yet_to_arrive_class_name}. "
            f"If you're using Jupyter, try restarting the kernel."
        )
    if "elapsed_los" not in prediction_snapshots.columns:
        raise ValueError("Column 'elapsed_los' not found in prediction_snapshots")
    if not pd.api.types.is_timedelta64_dtype(prediction_snapshots["elapsed_los"]):
        actual_type = prediction_snapshots["elapsed_los"].dtype
        raise ValueError(
            f"Column 'elapsed_los' must be a timedelta column, but found type: {actual_type}"
        )

    # Check that all models have been fit
    if not hasattr(classifier, "pipeline") or classifier.pipeline is None:
        raise ValueError("Classifier model has not been fit")
    # Validate specialty model has been fit
    if isinstance(spec_model, (SequenceToOutcomePredictor, ValueToOutcomePredictor)):
        if not hasattr(spec_model, "weights") or spec_model.weights is None:
            raise ValueError("Specialty model has not been fit")
    else:
        # MultiSubgroupPredictor path: require subgroup mapping to exist (set during fit)
        if not hasattr(spec_model, "specialty_to_subgroups"):
            raise ValueError("Specialty model has not been fit")
    if not hasattr(yet_to_arrive_model, "weights") or not yet_to_arrive_model.weights:
        raise ValueError("Yet-to-arrive model has not been fit")

    # Validate that the correct classifier has been passed for the requested prediction time
    if not classifier.training_results.prediction_time == prediction_time:
        raise ValueError(
            f"Requested prediction time {prediction_time} does not match the prediction time of the trained classifier {classifier.training_results.prediction_time}"
        )

    warn_specialty_mismatch(
        set(specialties),
        set(yet_to_arrive_model.filters.keys()),
        "yet-to-arrive model",
    )

    special_params = spec_model.special_params

    if special_params:
        special_category_func = special_params["special_category_func"]
        special_category_dict = special_params["special_category_dict"]
        special_func_map = special_params["special_func_map"]
    else:
        special_category_func = special_category_dict = special_func_map = None

    if special_category_dict is not None and not set(specialties) == set(
        special_category_dict.keys()
    ):
        has_mapping = (
            hasattr(spec_model, "specialty_to_subgroups")
            and isinstance(getattr(spec_model, "specialty_to_subgroups"), dict)
            and len(getattr(spec_model, "specialty_to_subgroups")) > 0
        )
        if not has_mapping:
            warn_specialty_mismatch(
                set(specialties),
                set(special_category_dict.keys()),
                "special_category_dict",
            )

    trained_yta_keys = set(yet_to_arrive_model.filters.keys())

    predictions: Dict[str, Dict[str, Any]] = {
        specialty: {"in_ed": [], "yet_to_arrive": []} for specialty in specialties
    }

    # Use calibrated pipeline if available, otherwise use regular pipeline
    if (
        hasattr(classifier, "calibrated_pipeline")
        and classifier.calibrated_pipeline is not None
    ):
        pipeline = classifier.calibrated_pipeline
    else:
        pipeline = classifier.pipeline

    # Add missing columns expected by the model
    # For new models with FeatureColumnTransformer, the pipeline handles column selection automatically.
    # For legacy models without the transformer, use the external helper function.
    if "feature_columns" not in pipeline.named_steps:
        # Legacy path: use external helper for older model artifacts
        prediction_snapshots = add_missing_columns(pipeline, prediction_snapshots)

    prediction_snapshots_temp = dataframe_for_classifier_predict_proba(
        pipeline, prediction_snapshots
    )

    # Get predictions of admissions for ED patients
    prob_admission_after_ed = model_input_to_pred_proba(
        prediction_snapshots_temp, pipeline
    )

    # Get predictions of admission to specialty using vectorized API when available
    if hasattr(spec_model, "predict_dataframe"):
        prediction_snapshots.loc[:, "specialty_prob"] = spec_model.predict_dataframe(
            prediction_snapshots
        )
    else:
        prediction_snapshots.loc[:, "specialty_prob"] = get_specialty_probs(
            specialties,
            spec_model,
            prediction_snapshots,
            special_category_func=special_category_func,
            special_category_dict=special_category_dict,
        )

    # Get probability of admission within prediction window for current ED patients
    if use_admission_in_window_prob:
        # Check if the third model is EmpiricalIncomingAdmissionPredictor and use survival curve
        if isinstance(yet_to_arrive_model, EmpiricalIncomingAdmissionPredictor):
            prob_admission_in_window = prediction_snapshots.apply(
                lambda row: calculate_admission_probability_from_survival_curve(
                    row["elapsed_los"],
                    prediction_window,
                    yet_to_arrive_model.survival_df,
                ),
                axis=1,
            )
        else:
            prob_admission_in_window = prediction_snapshots.apply(
                lambda row: calculate_probability(
                    row["elapsed_los"], prediction_window, x1, y1, x2, y2
                ),
                axis=1,
            )
    else:
        prob_admission_in_window = pd.Series(1.0, index=prediction_snapshots.index)

    if special_func_map is None:
        special_func_map = {"default": lambda row: True}

    # Resolve specialty_to_subgroups directly from the model attribute
    specialty_to_subgroups: Dict[str, List[str]] = getattr(
        spec_model, "specialty_to_subgroups", {}
    )

    # Precompute subgroup/function masks once
    masks_by_func: Dict[str, pd.Series] = {
        name: prediction_snapshots.apply(func, axis=1)
        for name, func in special_func_map.items()
    }

    for specialty in specialties:
        # Determine which subgroup functions define eligibility for this subspecialty
        if specialty_to_subgroups and specialty in specialty_to_subgroups:
            func_keys = specialty_to_subgroups[specialty]
        else:
            # Backward compatible: use a function named by the specialty if present, otherwise default
            func_keys = [specialty] if specialty in special_func_map else ["default"]

        # Combine the masks with logical OR to include patients from multiple subgroups
        combined_mask = pd.Series(False, index=prediction_snapshots.index)
        for key in func_keys:
            combined_mask = combined_mask | masks_by_func.get(
                key, pd.Series(False, index=prediction_snapshots.index)
            )

        non_zero_indices = prediction_snapshots[combined_mask].index

        filtered_prob_admission_after_ed = prob_admission_after_ed.loc[non_zero_indices]
        # Extract per-row probability for this specialty from dicts (apply indices first)
        filtered_prob_admission_to_specialty = (
            prediction_snapshots["specialty_prob"]
            .loc[non_zero_indices]
            .apply(lambda d: d.get(specialty, 0.0) if isinstance(d, dict) else 0.0)
        )
        filtered_prob_admission_in_window = prob_admission_in_window.loc[
            non_zero_indices
        ]

        filtered_weights = (
            filtered_prob_admission_to_specialty * filtered_prob_admission_in_window
        )

        agg_predicted_in_ed = pred_proba_to_agg_predicted(
            filtered_prob_admission_after_ed, weights=filtered_weights
        )

        if specialty in trained_yta_keys:
            if isinstance(yet_to_arrive_model, EmpiricalIncomingAdmissionPredictor):
                agg_predicted_yta = yet_to_arrive_model.predict(
                    prediction_time=prediction_time,
                    prediction_window=prediction_window,
                    filter_keys=specialty,
                    prediction_date=prediction_date,
                )
            else:
                agg_predicted_yta = yet_to_arrive_model.predict(
                    prediction_time=prediction_time,
                    prediction_window=prediction_window,
                    filter_keys=specialty,
                    prediction_date=prediction_date,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            yta_proba = agg_predicted_yta[specialty]["agg_proba"]
        else:
            yta_proba = pd.Series([1.0], name="agg_proba")

        if cdf_cut_points is not None:
            predictions[specialty]["in_ed"] = [
                find_probability_threshold_index(
                    agg_predicted_in_ed["agg_proba"].values, cut_point
                )
                for cut_point in cdf_cut_points
            ]
            predictions[specialty]["yet_to_arrive"] = [
                find_probability_threshold_index(yta_proba.values, cut_point)
                for cut_point in cdf_cut_points
            ]
        else:
            predictions[specialty]["in_ed"] = agg_predicted_in_ed["agg_proba"]
            predictions[specialty]["yet_to_arrive"] = yta_proba

    return predictions
