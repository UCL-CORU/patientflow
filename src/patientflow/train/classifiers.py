"""
Machine learning classifiers for patient flow prediction.

This module provides functions for training and evaluating machine learning
classifiers for patient admission prediction. It includes utilities for
data preparation, model training, hyperparameter tuning, and evaluation
using time series cross-validation.

Functions
---------
evaluate_predictions
    Calculate multiple metrics (AUC, log loss, AUPRC) for given predictions
cross_validate
    Perform stratified k-fold cross-validation with multiple metrics
initialise_model
    Initialize a model with given hyperparameters
create_column_transformer
    Create a column transformer for a dataframe with dynamic column handling
infer_feature_kind
    Classify each column for preprocessing (ordinal, numeric, timedelta, etc.)
calculate_class_balance
    Calculate class balance ratios for target labels
get_feature_metadata
    Extract feature names and importances from pipeline
get_dataset_metadata
    Get dataset sizes and class balances
create_balance_info
    Create a dictionary with balance information
evaluate_model
    Evaluate model on test set
train_classifier
    Train a single model including data preparation and balancing
train_multiple_classifiers
    Train admission prediction models for multiple prediction times
"""

from enum import Enum, auto
from typing import Dict, List, Any, Tuple, Optional, Union, TypedDict, Type
import numpy as np
import numpy.typing as npt
from xgboost import XGBClassifier
from pandas import DataFrame, Series
from collections import Counter
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score
from sklearn.model_selection import (
    ParameterGrid,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


from patientflow.prepare import prepare_patient_snapshots
from patientflow.load import get_model_key
from patientflow.model_artifacts import (
    HyperParameterTrial,
    FoldResults,
    TrainingResults,
    TrainedClassifier,
)
from patientflow.train.probability_calibrator import (
    CalibrationMethod,
    PrefitProbabilityCalibrator,
)


class FeatureKind(Enum):
    """How a column is preprocessed in ``create_column_transformer``."""

    ORDINAL = auto()
    BOOLEAN = auto()
    TIMEDELTA = auto()
    DATETIME = auto()
    NUMERIC_BINARY = auto()
    NUMERIC_SCALED = auto()
    CATEGORICAL = auto()


def _timedelta_to_float_seconds(X: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    arr = np.asarray(X)
    if not np.issubdtype(arr.dtype, np.timedelta64):
        return arr.astype(np.float64, copy=False)
    flat = arr.ravel()
    sec = pd.Series(flat).dt.total_seconds().to_numpy(dtype=np.float64)
    return sec.reshape(arr.shape[0], -1)


def _bool_to_float(X: Any) -> npt.NDArray[np.float64]:
    """Map boolean values to float: True→1.0, False→0.0, missing→NaN.

    Accepts DataFrame / Series / ndarray inputs from ``ColumnTransformer``.
    Missingness (``pd.NA``, ``None``, ``NaN``) is preserved as ``NaN`` rather
    than imputed to False.
    """
    if isinstance(X, Series):
        frame = X.to_frame()
    elif isinstance(X, DataFrame):
        frame = X
    else:
        frame = DataFrame(np.asarray(X))
    return frame.astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan)


def infer_feature_kind(
    series: Series,
    col: str,
    ordinal_mappings: Dict[str, List[Any]],
) -> FeatureKind:
    """Assign a single preprocessing role to a column.

    This is the single source of truth for both ``create_column_transformer``
    and ``FeatureColumnTransformer`` defaults. Checks are ordered from explicit
    contracts (ordinal mapping, concrete dtypes) to broad fallbacks.

    Boolean routing covers both numpy ``bool`` and pandas nullable
    ``BooleanDtype`` (``True`` / ``False`` / ``<NA>``). Object columns with
    mixed Python types (e.g. ``True`` / ``None``) remain categorical.
    """
    if col in ordinal_mappings:
        return FeatureKind.ORDINAL
    if series.dtype == "bool" or isinstance(series.dtype, pd.BooleanDtype):
        return FeatureKind.BOOLEAN
    if pd.api.types.is_timedelta64_dtype(series):
        return FeatureKind.TIMEDELTA
    if pd.api.types.is_datetime64_any_dtype(series):
        return FeatureKind.DATETIME

    if isinstance(series.dtype, pd.CategoricalDtype):
        cats = series.cat.categories.to_series()
        if pd.api.types.is_numeric_dtype(cats):
            nu = series.nunique(dropna=False)
            return FeatureKind.NUMERIC_BINARY if nu == 2 else FeatureKind.NUMERIC_SCALED
        return FeatureKind.CATEGORICAL

    if pd.api.types.is_numeric_dtype(series):
        nu = series.nunique(dropna=False)
        return FeatureKind.NUMERIC_BINARY if nu == 2 else FeatureKind.NUMERIC_SCALED

    return FeatureKind.CATEGORICAL


def _default_for_feature_kind(series: Series, kind: FeatureKind) -> Any:
    if kind == FeatureKind.BOOLEAN:
        return False
    if kind in (FeatureKind.NUMERIC_BINARY, FeatureKind.NUMERIC_SCALED):
        return 0.0
    if kind == FeatureKind.DATETIME:
        return pd.NaT
    if kind == FeatureKind.TIMEDELTA:
        return pd.Timedelta(0)
    if kind in (FeatureKind.CATEGORICAL, FeatureKind.ORDINAL):
        mode = series.mode(dropna=True)
        return mode.iloc[0] if not mode.empty else "Unknown"
    return pd.NA


def _make_transformer_for_kind(
    col: str,
    kind: FeatureKind,
    ordinal_mappings: Dict[str, List[Any]],
) -> Union[
    OrdinalEncoder, OneHotEncoder, StandardScaler, Pipeline, FunctionTransformer, str
]:
    if kind == FeatureKind.ORDINAL:
        return OrdinalEncoder(
            categories=[ordinal_mappings[col]],
            handle_unknown="use_encoded_value",
            unknown_value=np.nan,
        )
    if kind == FeatureKind.BOOLEAN:
        return FunctionTransformer(
            _bool_to_float,
            feature_names_out="one-to-one",
        )
    if kind == FeatureKind.TIMEDELTA:
        return Pipeline(
            [
                (
                    "to_seconds",
                    FunctionTransformer(
                        _timedelta_to_float_seconds,
                        feature_names_out="one-to-one",
                    ),
                ),
                ("scale", StandardScaler()),
            ]
        )
    if kind == FeatureKind.DATETIME:
        return StandardScaler()
    if kind == FeatureKind.NUMERIC_BINARY:
        return "passthrough"
    if kind == FeatureKind.NUMERIC_SCALED:
        return StandardScaler()
    if kind == FeatureKind.CATEGORICAL:
        return OneHotEncoder(handle_unknown="ignore")
    raise ValueError(f"Unhandled FeatureKind: {kind!r}")


class FeatureColumnTransformer(BaseEstimator, TransformerMixin):
    """
    Ensure that input data has exactly the columns seen during training.

    This transformer learns the set of input columns and per-column default values
    from the training data. At transform time, it:
    - Adds any missing columns with the learned defaults.
    - Drops any extra columns that weren't in training.
    - Returns only the columns that match the training feature set, in the original order.

    Defaults are derived from the training data using the same ``FeatureKind``
    classification as ``create_column_transformer`` (via ``infer_feature_kind``):
    - Boolean -> False
    - Numeric -> 0.0
    - Datetime -> pd.NaT
    - Timedelta -> pd.Timedelta(0)
    - Categorical / ordinal -> mode, or "Unknown" if empty
    - Otherwise -> pd.NA

    Parameters
    ----------
    explicit_defaults : Dict[str, Any], optional
        Optional mapping of column name -> default value. These values take
        precedence over heuristics learned from the training data.
    ordinal_mappings : Dict[str, List[Any]], optional
        Same mapping passed to ``create_column_transformer`` so ordinal
        columns get consistent kind and defaults.
    verbose : bool, default=False
        If True, prints which columns were added at transform time.
    """

    def __init__(
        self,
        explicit_defaults: Optional[Dict[str, Any]] = None,
        ordinal_mappings: Optional[Dict[str, List[Any]]] = None,
        verbose: bool = False,
    ):
        self.explicit_defaults = explicit_defaults or {}
        self.ordinal_mappings: Dict[str, List[Any]] = ordinal_mappings or {}
        self.verbose = verbose

    def fit(
        self, X: DataFrame, y: Optional[Series] = None
    ) -> "FeatureColumnTransformer":
        if not isinstance(X, DataFrame):
            X = DataFrame(X)

        self.columns_: List[str] = list(X.columns)
        self.column_defaults_: Dict[str, Any] = {}

        for col in self.columns_:
            if col in self.explicit_defaults:
                self.column_defaults_[col] = self.explicit_defaults[col]
                continue

            series = X[col]
            kind = infer_feature_kind(series, col, self.ordinal_mappings)
            self.column_defaults_[col] = _default_for_feature_kind(series, kind)

        return self

    def transform(self, X: DataFrame) -> DataFrame:
        if not isinstance(X, DataFrame):
            X = DataFrame(X)

        missing_cols = [col for col in self.columns_ if col not in X.columns]
        for col in missing_cols:
            X[col] = self.column_defaults_.get(col, pd.NA)

        if missing_cols and self.verbose:
            print(
                "FeatureColumnTransformer: added missing columns: "
                + ", ".join(missing_cols)
            )

        # Drop extra columns and return only training-time columns in original order
        extra_cols = [col for col in X.columns if col not in self.columns_]
        if extra_cols and self.verbose:
            print(
                "FeatureColumnTransformer: dropped extra columns: "
                + ", ".join(extra_cols)
            )

        return X[self.columns_]


def get_used_columns(trained_classifier: TrainedClassifier) -> List[str]:
    """Get the original input column names used during training.

    For new models with FeatureColumnTransformer, extracts from the transformer.
    For legacy models without the transformer, returns empty list.

    Parameters
    ----------
    trained_classifier : TrainedClassifier
        The trained classifier to extract feature columns from

    Returns
    -------
    List[str]
        List of original input column names used during training, or empty list
        if the transformer is not present (legacy models)
    """
    pipeline = trained_classifier.calibrated_pipeline or trained_classifier.pipeline
    if pipeline and "feature_columns" in pipeline.named_steps:
        transformer = pipeline.named_steps["feature_columns"]
        if hasattr(transformer, "columns_"):
            return list(transformer.columns_)
    return []


def evaluate_predictions(
    y_true: npt.NDArray[np.int_], y_pred: npt.NDArray[np.float64]
) -> FoldResults:
    """Calculate multiple metrics for given predictions.

    Parameters
    ----------
    y_true : npt.NDArray[np.int_]
        True binary labels
    y_pred : npt.NDArray[np.float64]
        Predicted probabilities

    Returns
    -------
    FoldResults
        Object containing AUC, log loss, and AUPRC metrics
    """
    return FoldResults(
        auc=roc_auc_score(y_true, y_pred),
        logloss=log_loss(y_true, y_pred),
        auprc=average_precision_score(y_true, y_pred),
    )


def _make_cv_splitter(
    n_splits: int = 5,
    random_state: Optional[int] = 42,
    grouped: bool = False,
) -> Union[StratifiedKFold, StratifiedGroupKFold]:
    """Return the fold splitter used by `cross_validate`.

    Parameters
    ----------
    n_splits : int, optional
        Number of folds, by default 5.
    random_state : int or None, optional
        Seed for the fold split, by default 42.
    grouped : bool, optional
        If True, return a ``StratifiedGroupKFold``; otherwise a
        ``StratifiedKFold``. By default False.

    Returns
    -------
    StratifiedKFold or StratifiedGroupKFold
        Splitter with ``shuffle=True``.
    """
    splitter_class = StratifiedGroupKFold if grouped else StratifiedKFold
    return splitter_class(n_splits=n_splits, shuffle=True, random_state=random_state)


def _describe_cv_scheme(
    n_splits: int = 5,
    random_state: Optional[int] = 42,
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Describe the cross-validation scheme for storage with a trained model.

    Parameters
    ----------
    n_splits : int, optional
        Number of folds, by default 5.
    random_state : int or None, optional
        Seed for the fold split, by default 42.
    group_col : str, optional
        Column whose values grouped the folds, or None if folds were not
        grouped. By default None.

    Returns
    -------
    Dict[str, Any]
        Keys ``splitter`` (class name), ``n_splits``, ``shuffle``,
        ``group_col`` and ``random_state``.
    """
    splitter = _make_cv_splitter(
        n_splits=n_splits, random_state=random_state, grouped=group_col is not None
    )
    return {
        "splitter": type(splitter).__name__,
        "n_splits": n_splits,
        "shuffle": True,
        "group_col": group_col,
        "random_state": random_state,
    }


def cross_validate(
    pipeline: Pipeline,
    X: DataFrame,
    y: Series,
    n_splits: int = 5,
    random_state: Optional[int] = 42,
    groups: Optional[npt.ArrayLike] = None,
) -> Dict[str, float]:
    """Perform stratified k-fold cross-validation with multiple metrics.

    When ``groups`` is given, folds are made with ``StratifiedGroupKFold`` so
    that all rows sharing a group (for example, the snapshots of one visit)
    fall in the same fold. Otherwise ``StratifiedKFold`` is used.

    Parameters
    ----------
    pipeline : Pipeline
        Sklearn pipeline to evaluate.
    X : DataFrame
        Feature matrix.
    y : Series
        Target labels.
    n_splits : int, optional
        Number of folds, by default 5.
    random_state : int or None, optional
        Seed for the fold split, by default 42.
    groups : array-like, optional
        Group label for each row of ``X``, in the same order. Rows with the
        same label are never split between training and validation folds.
        By default None (no grouping).

    Returns
    -------
    Dict[str, float]
        Dictionary containing training and validation metrics averaged
        across folds.
    """
    splitter = _make_cv_splitter(
        n_splits=n_splits, random_state=random_state, grouped=groups is not None
    )
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != len(X):
            raise ValueError(
                f"groups has {len(groups)} entries but X has {len(X)} rows; "
                "they must align row for row"
            )
        splits = splitter.split(X, y, groups)
    else:
        splits = splitter.split(X, y)

    train_metrics: List[FoldResults] = []
    valid_metrics: List[FoldResults] = []

    for train_idx, valid_idx in splits:
        X_train, X_valid = X.iloc[train_idx], X.iloc[valid_idx]
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]

        pipeline.fit(X_train, y_train)
        train_preds = pipeline.predict_proba(X_train)[:, 1]
        valid_preds = pipeline.predict_proba(X_valid)[:, 1]

        train_metrics.append(evaluate_predictions(y_train, train_preds))
        valid_metrics.append(evaluate_predictions(y_valid, valid_preds))

    def aggregate_metrics(metrics_list: List[FoldResults]) -> Dict[str, float]:
        return {
            field: np.mean([getattr(m, field) for m in metrics_list])
            for field in FoldResults.__dataclass_fields__
        }

    train_means = aggregate_metrics(train_metrics)
    valid_means = aggregate_metrics(valid_metrics)

    return {f"train_{metric}": value for metric, value in train_means.items()} | {
        f"valid_{metric}": value for metric, value in valid_means.items()
    }


# Keep old name as alias for backward compatibility
chronological_cross_validation = cross_validate


def initialise_model(
    model_class: Type,
    params: Dict[str, Any],
    xgb_specific_params: Dict[str, Any] = {
        "n_jobs": -1,
        "eval_metric": "logloss",
        "enable_categorical": True,
    },
) -> Any:
    """
    Initialize a model with given hyperparameters.

    Parameters
    ----------
    model_class : Type
        The classifier class to instantiate
    params : Dict[str, Any]
        Model-specific parameters to set
    xgb_specific_params : Dict[str, Any], optional
        XGBoost-specific default parameters

    Returns
    -------
    Any
        Initialized model instance
    """
    if model_class == XGBClassifier:
        model = model_class(**xgb_specific_params)
        model.set_params(**params)
    else:
        model = model_class(**params)

    return model


def create_column_transformer(
    df: DataFrame, ordinal_mappings: Optional[Dict[str, List[Any]]] = None
) -> ColumnTransformer:
    """Create a column transformer using `infer_feature_kind()` per column.

    Parameters
    ----------
    df : DataFrame
        Input dataframe
    ordinal_mappings : Dict[str, List[Any]], optional
        Mappings for ordinal categorical features, by default None

    Returns
    -------
    ColumnTransformer
        Configured column transformer
    """
    if ordinal_mappings is None:
        ordinal_mappings = {}

    transformers: List[
        Tuple[
            str,
            Union[
                OrdinalEncoder,
                OneHotEncoder,
                StandardScaler,
                Pipeline,
                FunctionTransformer,
                str,
            ],
            List[str],
        ]
    ] = []
    for col in df.columns:
        kind = infer_feature_kind(df[col], col, ordinal_mappings)
        trans = _make_transformer_for_kind(col, kind, ordinal_mappings)
        transformers.append((col, trans, [col]))

    return ColumnTransformer(transformers)


def calculate_class_balance(y: Series) -> Dict[Any, float]:
    """Calculate class balance ratios for target labels.

    Parameters
    ----------
    y : Series
        Target labels

    Returns
    -------
    Dict[Any, float]
        Dictionary mapping each class to its proportion
    """
    counter = Counter(y)
    total = len(y)
    return {cls: count / total for cls, count in counter.items()}


class FeatureMetadata(TypedDict):
    feature_names: List[str]
    feature_importances: List[float]


class DatasetMetadata(TypedDict):
    train_valid_test_set_no: Dict[str, Optional[int]]
    train_valid_test_class_balance: Dict[str, Optional[Dict[Any, float]]]
    train_valid_test_positive_cases: Dict[str, Optional[int]]


def get_feature_metadata(pipeline: Pipeline) -> FeatureMetadata:
    """
    Extract feature names and importances from pipeline.

    Parameters
    ----------
    pipeline : Pipeline
        Sklearn pipeline containing feature transformer and classifier

    Returns
    -------
    FeatureMetadata
        Dictionary containing feature names and their importance scores (if available)

    Raises
    ------
    AttributeError
        If the classifier doesn't support feature importance
    """
    transformed_cols = pipeline.named_steps[
        "feature_transformer"
    ].get_feature_names_out()
    classifier = pipeline.named_steps["classifier"]

    # Try different common feature importance attributes
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = (
            np.abs(classifier.coef_[0])
            if classifier.coef_.ndim > 1
            else np.abs(classifier.coef_)
        )
    else:
        raise AttributeError("Classifier doesn't provide feature importance scores")

    return {
        "feature_names": [col.split("__")[-1] for col in transformed_cols],
        "feature_importances": importances.tolist(),
    }


def get_dataset_metadata(
    X_train: DataFrame,
    X_valid: DataFrame,
    y_train: Series,
    y_valid: Series,
    X_test: Optional[DataFrame] = None,
    y_test: Optional[Series] = None,
) -> DatasetMetadata:
    """Get dataset sizes and class balances.

    Parameters
    ----------
    X_train : DataFrame
        Training features
    X_valid : DataFrame
        Validation features
    y_train : Series
        Training labels
    y_valid : Series
        Validation labels
    X_test : DataFrame, optional
        Test features. If None, test set information will be set to None.
    y_test : Series, optional
        Test labels. If None, test set information will be set to None.

    Returns
    -------
    DatasetMetadata
        Dataset sizes, class balances, and positive-case counts per split
        (``None`` for test when ``y_test`` was not supplied).
    """
    metadata: DatasetMetadata = {
        "train_valid_test_set_no": {
            "train_set_no": len(X_train),
            "valid_set_no": len(X_valid),
            "test_set_no": len(X_test) if X_test is not None else None,
        },
        "train_valid_test_class_balance": {
            "y_train_class_balance": calculate_class_balance(y_train),
            "y_valid_class_balance": calculate_class_balance(y_valid),
            "y_test_class_balance": calculate_class_balance(y_test)
            if y_test is not None
            else None,
        },
        "train_valid_test_positive_cases": {
            "train_positive_cases": int((y_train == 1).sum()),
            "valid_positive_cases": int((y_valid == 1).sum()),
            "test_positive_cases": int((y_test == 1).sum())
            if y_test is not None
            else None,
        },
    }

    return metadata


def create_balance_info(
    is_balanced: bool,
    original_size: int,
    balanced_size: int,
    original_positive_rate: float,
    balanced_positive_rate: float,
    majority_to_minority_ratio: float,
    random_state: Optional[int] = None,
) -> Dict[str, Union[bool, int, float, None]]:
    """Create a dictionary with balance information.

    Parameters
    ----------
    is_balanced : bool
        Whether the dataset was balanced
    original_size : int
        Original dataset size
    balanced_size : int
        Size after balancing
    original_positive_rate : float
        Positive class rate before balancing
    balanced_positive_rate : float
        Positive class rate after balancing
    majority_to_minority_ratio : float
        Ratio of majority to minority class samples
    random_state : int, optional
        Seed used for the undersampling draw, by default None

    Returns
    -------
    Dict[str, Union[bool, int, float, None]]
        Dictionary containing balance information
    """
    return {
        "is_balanced": is_balanced,
        "original_size": original_size,
        "balanced_size": balanced_size,
        "original_positive_rate": original_positive_rate,
        "balanced_positive_rate": balanced_positive_rate,
        "majority_to_minority_ratio": majority_to_minority_ratio,
        "random_state": random_state,
    }


def evaluate_model(
    pipeline: Pipeline, X_test: DataFrame, y_test: Series
) -> Dict[str, float]:
    """Evaluate model on test set.

    Parameters
    ----------
    pipeline : Pipeline
        Trained sklearn pipeline
    X_test : DataFrame
        Test features
    y_test : Series
        Test labels

    Returns
    -------
    Dict[str, float]
        Dictionary containing test metrics
    """
    y_test_pred = pipeline.predict_proba(X_test)[:, 1]
    return {
        "test_auc": float(roc_auc_score(y_test, y_test_pred)),
        "test_logloss": float(log_loss(y_test, y_test_pred)),
        "test_auprc": float(average_precision_score(y_test, y_test_pred)),
    }


def train_classifier(
    train_visits: DataFrame,
    valid_visits: DataFrame,
    prediction_time: Tuple[int, int],
    exclude_from_training_data: List[str],
    grid: Dict[str, List[Any]],
    ordinal_mappings: Dict[str, List[Any]],
    test_visits: Optional[DataFrame] = None,
    visit_col: Optional[str] = None,
    model_class: Type = XGBClassifier,
    use_balanced_training: bool = True,
    majority_to_minority_ratio: float = 1.0,
    calibrate_probabilities: bool = True,
    calibration_method: CalibrationMethod = "sigmoid",
    single_snapshot_per_visit: bool = True,
    single_snapshot_per_visit_train: Optional[bool] = None,
    single_snapshot_per_visit_valid: Optional[bool] = None,
    single_snapshot_per_visit_test: Optional[bool] = None,
    calibrate_on_deployment_like_validation: bool = True,
    label_col: str = "is_admitted",
    evaluate_on_test: bool = False,
    calibration_visits: Optional[DataFrame] = None,
    random_state: Optional[int] = 42,
    n_splits: int = 5,
) -> TrainedClassifier:
    """
    Train a single model including data preparation and balancing.

    Parameters
    ----------
    train_visits : DataFrame
        Training visits dataset
    valid_visits : DataFrame
        Validation visits dataset
    prediction_time : Tuple[int, int]
        The prediction time point to use
    exclude_from_training_data : List[str]
        Columns to exclude from training
    grid : Dict[str, List[Any]]
        Parameter grid for hyperparameter tuning
    ordinal_mappings : Dict[str, List[Any]]
        Mappings for ordinal categorical features
    test_visits : DataFrame, optional
        Test visits dataset. Required only when evaluate_on_test=True.
    visit_col : str, optional
        Name of the visit column. Required if single_snapshot_per_visit is True.
        When given, cross-validation folds are grouped by visit
        (``StratifiedGroupKFold``), so snapshots of one visit never appear in
        both the training and validation rows of a fold. When None, folds are
        ungrouped (``StratifiedKFold``).
    model_class : Type, optional
        The classifier class to use. Must be sklearn-compatible with fit() and predict_proba().
        Defaults to XGBClassifier.
    use_balanced_training : bool, default=True
        Whether to use balanced training data
    majority_to_minority_ratio : float, default=1.0
        Ratio of majority to minority class samples
    calibrate_probabilities : bool, default=True
        Whether to apply probability calibration to the best model
    calibration_method : str, default='sigmoid'
        Method for probability calibration ('isotonic' or 'sigmoid')
    single_snapshot_per_visit : bool, default=True
        Legacy snapshot selection flag applied to all roles unless role-specific
        overrides are provided.
    single_snapshot_per_visit_train : bool, optional
        Whether to use one snapshot per visit for training data preparation.
        Defaults to `single_snapshot_per_visit` when not provided.
    single_snapshot_per_visit_valid : bool, optional
        Whether to use one snapshot per visit for validation data preparation.
        Defaults to `single_snapshot_per_visit` when not provided.
    single_snapshot_per_visit_test : bool, optional
        Whether to use one snapshot per visit for test data preparation.
        Defaults to `single_snapshot_per_visit` when not provided.
    calibrate_on_deployment_like_validation : bool, default=True
        If True, fit probability calibration on snapshots prepared with
        `single_snapshot_per_visit=False` to preserve deployment-like prevalence and
        case mix for calibration. This governs the calibration source frame
        regardless of which window supplies it (`calibration_visits` when
        provided, otherwise `valid_visits`).
    label_col : str, default="is_admitted"
        Name of the column containing the target labels
    evaluate_on_test : bool, default=False
        Whether to evaluate the final model on the test set. Set to True only when
        satisfied with validation performance to avoid test set contamination.
    calibration_visits : DataFrame, optional
        Visits from a chronological calibration window between training and
        validation. When provided, the calibrator is fitted on this frame and
        validation remains eval-only. When omitted, the calibrator is fitted
        on validation (so validation is no longer an honest holdout for
        calibration).
    random_state : int, optional
        Seed for snapshot selection (via ``prepare_patient_snapshots``),
        stratified k-fold cross-validation, and the local generator that
        undersamples the majority class when ``use_balanced_training`` is
        True, by default 42. None draws without a seed. Recorded in the
        balance metadata and in ``training_info["cv"]``.
    n_splits : int, optional
        Number of cross-validation folds used to select hyperparameters, by
        default 5. With grouped folds there must be at least this many
        visits in the training data.

    Returns
    -------
    TrainedClassifier
        Trained model, including metrics, and feature information. The
        cross-validation scheme is recorded in
        ``training_results.training_info["cv"]``, with keys ``splitter``
        (class name), ``n_splits``, ``shuffle``, ``group_col`` and
        ``random_state``. The selected grid point is recorded in
        ``training_results.training_info["best_parameters"]`` (a copy of
        that trial's ``parameters``): lowest mean CV ``valid_logloss``,
        first ``ParameterGrid`` point on a tie.

    """
    single_snapshot_per_visit_train = (
        single_snapshot_per_visit
        if single_snapshot_per_visit_train is None
        else single_snapshot_per_visit_train
    )
    single_snapshot_per_visit_valid = (
        single_snapshot_per_visit
        if single_snapshot_per_visit_valid is None
        else single_snapshot_per_visit_valid
    )
    single_snapshot_per_visit_test = (
        single_snapshot_per_visit
        if single_snapshot_per_visit_test is None
        else single_snapshot_per_visit_test
    )

    if (
        single_snapshot_per_visit_train
        or single_snapshot_per_visit_valid
        or single_snapshot_per_visit_test
    ) and visit_col is None:
        raise ValueError(
            "visit_col must be provided when any "
            "single_snapshot_per_visit_* setting is True"
        )

    if evaluate_on_test and test_visits is None:
        raise ValueError("test_visits must be provided when evaluate_on_test=True")

    if visit_col is not None:
        # CV folds are grouped by visit, looked up by index after balancing.
        if visit_col not in train_visits.columns:
            raise ValueError(f"visit_col '{visit_col}' is not a column of train_visits")
        if not train_visits.index.is_unique:
            raise ValueError(
                "train_visits must have a unique index when visit_col is given, "
                "so that cross-validation folds can be grouped by visit"
            )

    # All datasets used here must include a `prediction_time` column, as it is
    # required by prepare_patient_snapshots for time-of-day filtering.
    missing_prediction_time = [
        name
        for name, df in [
            ("train_visits", train_visits),
            ("valid_visits", valid_visits),
            ("test_visits", test_visits if evaluate_on_test else None),
            ("calibration_visits", calibration_visits),
        ]
        if df is not None and "prediction_time" not in df.columns
    ]
    if missing_prediction_time:
        raise ValueError(
            "The following datasets are missing the required "
            "`prediction_time` column, which is needed for training: "
            f"{missing_prediction_time}"
        )

    # Get snapshots for each set
    X_train, y_train = prepare_patient_snapshots(
        train_visits,
        prediction_time,
        exclude_from_training_data,
        visit_col=visit_col,
        single_snapshot_per_visit=single_snapshot_per_visit_train,
        label_col=label_col,
        seed=random_state,
    )
    X_valid, y_valid = prepare_patient_snapshots(
        valid_visits,
        prediction_time,
        exclude_from_training_data,
        visit_col=visit_col,
        single_snapshot_per_visit=single_snapshot_per_visit_valid,
        label_col=label_col,
        seed=random_state,
    )

    # Only prepare test data if evaluation is requested
    if evaluate_on_test:
        X_test, y_test = prepare_patient_snapshots(
            test_visits,
            prediction_time,
            exclude_from_training_data,
            visit_col=visit_col,
            single_snapshot_per_visit=single_snapshot_per_visit_test,
            label_col=label_col,
            seed=random_state,
        )
    else:
        X_test, y_test = None, None

    # Get dataset metadata before any balancing
    dataset_metadata = get_dataset_metadata(
        X_train, X_valid, y_train, y_valid, X_test, y_test
    )
    single_snapshot_per_visit_calibration = (
        False
        if calibrate_on_deployment_like_validation
        else single_snapshot_per_visit_valid
    )
    snapshot_metadata = {
        "single_snapshot_per_visit": {
            "legacy": single_snapshot_per_visit,
            "train": single_snapshot_per_visit_train,
            "valid": single_snapshot_per_visit_valid,
            "test": single_snapshot_per_visit_test,
            "calibration": single_snapshot_per_visit_calibration,
        }
    }

    if calibrate_probabilities:
        if calibration_visits is not None:
            X_calibration, y_calibration = prepare_patient_snapshots(
                calibration_visits,
                prediction_time,
                exclude_from_training_data,
                visit_col=visit_col,
                single_snapshot_per_visit=single_snapshot_per_visit_calibration,
                label_col=label_col,
                seed=random_state,
            )
        elif single_snapshot_per_visit_calibration == single_snapshot_per_visit_valid:
            X_calibration, y_calibration = X_valid, y_valid
        else:
            X_calibration, y_calibration = prepare_patient_snapshots(
                valid_visits,
                prediction_time,
                exclude_from_training_data,
                visit_col=visit_col,
                single_snapshot_per_visit=single_snapshot_per_visit_calibration,
                label_col=label_col,
                seed=random_state,
            )
    else:
        X_calibration, y_calibration = X_valid, y_valid

    # Store original size and positive rate before any balancing
    original_size = len(X_train)
    original_positive_rate = y_train.mean()

    if use_balanced_training:
        pos_indices = y_train[y_train == 1].index
        neg_indices = y_train[y_train == 0].index

        n_pos = len(pos_indices)
        n_neg = int(n_pos * majority_to_minority_ratio)

        rng = np.random.default_rng(random_state)
        neg_indices_sampled = rng.choice(
            neg_indices.to_numpy(), size=min(n_neg, len(neg_indices)), replace=False
        )

        train_balanced_indices = np.concatenate([pos_indices, neg_indices_sampled])
        rng.shuffle(train_balanced_indices)

        X_train = X_train.loc[train_balanced_indices]
        y_train = y_train.loc[train_balanced_indices]

    # Create balance info after any balancing is done
    balance_info = create_balance_info(
        is_balanced=use_balanced_training,
        original_size=original_size,
        balanced_size=len(X_train),
        original_positive_rate=original_positive_rate,
        balanced_positive_rate=y_train.mean(),
        majority_to_minority_ratio=majority_to_minority_ratio
        if use_balanced_training
        else 1.0,
        random_state=random_state if use_balanced_training else None,
    )

    # Initialize best training results with default values
    best_training = TrainingResults(
        prediction_time=prediction_time,
        balance_info=balance_info,
        # Other fields will use their default empty dictionaries
    )

    # Initialize best model container
    best_model = TrainedClassifier(
        training_results=best_training,
        pipeline=None,
        calibrated_pipeline=None,
    )

    # Group CV folds by visit so snapshots of one visit stay in one fold (#269).
    cv_groups = (
        train_visits.loc[X_train.index, visit_col].to_numpy()
        if visit_col is not None
        else None
    )
    cv_scheme = _describe_cv_scheme(
        n_splits=n_splits, random_state=random_state, group_col=visit_col
    )

    trials_list: List[HyperParameterTrial] = []
    best_logloss = float("inf")
    best_cv_results: Optional[Dict[str, float]] = None
    best_parameters: Optional[Dict[str, Any]] = None

    for params in ParameterGrid(grid):
        # Initialize model based on provided class
        model = initialise_model(model_class, params)

        column_transformer = create_column_transformer(X_train, ordinal_mappings)
        feature_columns = FeatureColumnTransformer(ordinal_mappings=ordinal_mappings)
        pipeline = Pipeline(
            [
                ("feature_columns", feature_columns),
                ("feature_transformer", column_transformer),
                ("classifier", model),
            ]
        )

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            n_splits=n_splits,
            random_state=random_state,
            groups=cv_groups,
        )
        # Store trial results
        trials_list.append(
            HyperParameterTrial(
                parameters=params.copy(),  # Make a copy to ensure immutability
                cv_results=cv_results,
            )
        )

        if cv_results["valid_logloss"] < best_logloss:
            best_logloss = cv_results["valid_logloss"]
            best_cv_results = dict(cv_results)
            best_parameters = params.copy()
            best_model.pipeline = pipeline

    # Refit the best pipeline on the full (balanced) training set.
    # CV only fits on fold subsets; the returned model must see all rows.
    if best_model.pipeline is not None:
        best_model.pipeline.fit(X_train, y_train)

        # Get feature metadata after the full refit
        try:
            feature_metadata = get_feature_metadata(best_model.pipeline)
            has_feature_importance = True
        except (AttributeError, NotImplementedError):
            ct = best_model.pipeline.named_steps["feature_transformer"]
            feature_metadata = {
                "feature_names": ct.get_feature_names_out().tolist(),
                "feature_importances": [],
            }
            has_feature_importance = False

        best_training.training_info = {
            "cv_trials": trials_list,
            "cv": cv_scheme,
            "best_parameters": best_parameters,
            "features": {
                "names": feature_metadata["feature_names"],
                "importances": feature_metadata["feature_importances"],
                "has_importance_values": has_feature_importance,
            },
            "dataset_info": dataset_metadata,
            "dataset_preparation": snapshot_metadata,
        }

        if calibrate_probabilities:
            best_training.calibration_info = {
                "method": calibration_method,
                "source": {
                    "dataset": "calibration"
                    if calibration_visits is not None
                    else "validation",
                    "single_snapshot_per_visit": single_snapshot_per_visit_calibration,
                    "deployment_like_validation": calibrate_on_deployment_like_validation,
                    "n_samples": len(y_calibration),
                    "positive_rate": float(y_calibration.mean()),
                },
            }

    # Apply probability calibration to the best model if requested
    if calibrate_probabilities and best_model.pipeline is not None:
        best_feature_columns = best_model.pipeline.named_steps.get("feature_columns")
        best_feature_transformer = best_model.pipeline.named_steps[
            "feature_transformer"
        ]
        best_classifier = best_model.pipeline.named_steps["classifier"]

        if best_feature_columns is not None:
            X_calibration_preprocessed = best_feature_columns.transform(X_calibration)
        else:
            X_calibration_preprocessed = X_calibration

        X_calibration_transformed = best_feature_transformer.transform(
            X_calibration_preprocessed
        )

        calibrated_classifier = PrefitProbabilityCalibrator(
            estimator=best_classifier, method=calibration_method
        )
        calibrated_classifier.fit(X_calibration_transformed, y_calibration)

        calibrated_steps = []
        if best_feature_columns is not None:
            calibrated_steps.append(("feature_columns", best_feature_columns))
        calibrated_steps.extend(
            [
                ("feature_transformer", best_feature_transformer),
                ("classifier", calibrated_classifier),
            ]
        )

        calibrated_pipeline = Pipeline(calibrated_steps)

        best_model.calibrated_pipeline = calibrated_pipeline

        # Only evaluate on test set if requested
        if evaluate_on_test:
            best_training.test_results = evaluate_model(
                calibrated_pipeline, X_test, y_test
            )
        else:
            best_training.test_results = None

    else:
        # Only evaluate on test set if requested
        if evaluate_on_test:
            best_training.test_results = evaluate_model(
                best_model.pipeline, X_test, y_test
            )
        else:
            best_training.test_results = None

    if (
        evaluate_on_test
        and best_training.test_results is not None
        and y_test is not None
    ):
        best_model.selected_eval_metrics = {
            "split": "test",
            "log_loss": float(best_training.test_results["test_logloss"]),
            "auroc": float(best_training.test_results["test_auc"]),
            "auprc": float(best_training.test_results["test_auprc"]),
            "n_samples": int(len(y_test)),
            "n_positive_cases": int((y_test == 1).sum()),
        }
    elif calibration_visits is not None and best_model.pipeline is not None:
        # With a dedicated calibration window, validation is eval-only, so
        # headline metrics scored there are honest holdout evidence.
        final_pipeline = best_model.calibrated_pipeline or best_model.pipeline
        valid_results = evaluate_model(final_pipeline, X_valid, y_valid)
        best_model.selected_eval_metrics = {
            "split": "valid",
            "log_loss": float(valid_results["test_logloss"]),
            "auroc": float(valid_results["test_auc"]),
            "auprc": float(valid_results["test_auprc"]),
            "n_samples": int(len(y_valid)),
            "n_positive_cases": int((y_valid == 1).sum()),
        }
    elif best_cv_results is not None:
        # Headline metrics are CV-on-train (post-balancing), not held-out validation.
        best_model.selected_eval_metrics = {
            "split": "cv_train",
            "log_loss": float(best_cv_results["valid_logloss"]),
            "auroc": float(best_cv_results["valid_auc"]),
            "auprc": float(best_cv_results["valid_auprc"]),
            "n_samples": int(len(y_train)),
            "n_positive_cases": int((y_train == 1).sum()),
            "balanced": use_balanced_training,
            "majority_to_minority_ratio": (
                majority_to_minority_ratio if use_balanced_training else 1.0
            ),
        }

    return best_model


def train_multiple_classifiers(
    train_visits: DataFrame,
    valid_visits: DataFrame,
    grid: Dict[str, List[Any]],
    exclude_from_training_data: List[str],
    ordinal_mappings: Dict[str, List[Any]],
    prediction_times: List[Tuple[int, int]],
    test_visits: Optional[DataFrame] = None,
    model_name: str = "admissions",
    visit_col: str = "visit_number",
    calibrate_probabilities: bool = True,
    calibration_method: CalibrationMethod = "isotonic",
    use_balanced_training: bool = True,
    majority_to_minority_ratio: float = 1.0,
    single_snapshot_per_visit: bool = True,
    single_snapshot_per_visit_train: Optional[bool] = None,
    single_snapshot_per_visit_valid: Optional[bool] = None,
    single_snapshot_per_visit_test: Optional[bool] = None,
    calibrate_on_deployment_like_validation: bool = True,
    label_col: str = "is_admitted",
    evaluate_on_test: bool = False,
    verbose: bool = True,
    calibration_visits: Optional[DataFrame] = None,
    random_state: Optional[int] = 42,
    n_splits: int = 5,
) -> Dict[str, TrainedClassifier]:
    """Train admission prediction models for multiple prediction times.

    Parameters
    ----------
    train_visits : DataFrame
        Training visits dataset
    valid_visits : DataFrame
        Validation visits dataset
    grid : Dict[str, List[Any]]
        Parameter grid for hyperparameter tuning
    exclude_from_training_data : List[str]
        Columns to exclude from training
    ordinal_mappings : Dict[str, List[Any]]
        Mappings for ordinal categorical features
    prediction_times : List[Tuple[int, int]]
        List of prediction time points
    test_visits : DataFrame, optional
        Test visits dataset, by default None
    model_name : str, optional
        Name prefix for models, by default "admissions"
    visit_col : str, optional
        Name of the visit column, by default "visit_number"
    calibrate_probabilities : bool, optional
        Whether to calibrate probabilities, by default True
    calibration_method : str, optional
        Calibration method, by default "isotonic"
    use_balanced_training : bool, optional
        Whether to use balanced training, by default True
    majority_to_minority_ratio : float, optional
        Ratio for class balancing, by default 1.0
    single_snapshot_per_visit : bool, optional
        Legacy snapshot selection flag applied to all roles unless role-specific
        flags are provided.
    single_snapshot_per_visit_train : bool, optional
        Training snapshot selection override.
    single_snapshot_per_visit_valid : bool, optional
        Validation snapshot selection override.
    single_snapshot_per_visit_test : bool, optional
        Test snapshot selection override.
    calibrate_on_deployment_like_validation : bool, optional
        Whether to fit probability calibration on deployment-like validation
        snapshots (`single_snapshot_per_visit=False`), by default True.
    label_col : str, optional
        Name of the label column, by default "is_admitted"
    evaluate_on_test : bool, optional
        Whether to evaluate on test set, by default False
    verbose : bool, optional
        Whether to print progress messages, by default True
    calibration_visits : DataFrame, optional
        Visits from a dedicated chronological calibration window. When
        provided, probability calibration is fitted on this frame instead of
        validation for every prediction time (see `train_classifier`).
    random_state : int, optional
        Seed for snapshot selection and the undersampling draw, passed to
        ``train_classifier`` for every prediction time, by default 42.
    n_splits : int, optional
        Number of cross-validation folds, passed to ``train_classifier``, by
        default 5. Folds are grouped by ``visit_col``.

    Returns
    -------
    Dict[str, TrainedClassifier]
        Dictionary mapping model keys to trained classifiers
    """
    if evaluate_on_test and test_visits is None:
        raise ValueError("test_visits must be provided when evaluate_on_test=True")

    trained_models: Dict[str, TrainedClassifier] = {}

    for prediction_time in prediction_times:
        if verbose:
            print(f"\nProcessing: {prediction_time}")
        model_key = get_model_key(model_name, prediction_time)

        # Train model with the new simplified interface
        best_model = train_classifier(
            train_visits,
            valid_visits,
            prediction_time,
            exclude_from_training_data,
            grid,
            ordinal_mappings,
            test_visits,
            visit_col,
            use_balanced_training=use_balanced_training,
            majority_to_minority_ratio=majority_to_minority_ratio,
            calibrate_probabilities=calibrate_probabilities,
            calibration_method=calibration_method,
            single_snapshot_per_visit=single_snapshot_per_visit,
            single_snapshot_per_visit_train=single_snapshot_per_visit_train,
            single_snapshot_per_visit_valid=single_snapshot_per_visit_valid,
            single_snapshot_per_visit_test=single_snapshot_per_visit_test,
            calibrate_on_deployment_like_validation=calibrate_on_deployment_like_validation,
            label_col=label_col,
            evaluate_on_test=evaluate_on_test,
            calibration_visits=calibration_visits,
            random_state=random_state,
            n_splits=n_splits,
        )

        trained_models[model_key] = best_model

    return trained_models
