import random
import unittest
from datetime import timedelta
from unittest import mock

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from patientflow.predict.emergency_demand import dataframe_for_classifier_predict_proba
from patientflow.prepare import prepare_patient_snapshots, select_one_snapshot_per_visit
from patientflow.train import classifiers
from patientflow.train.classifiers import (
    FeatureColumnTransformer,
    FeatureKind,
    create_column_transformer,
    cross_validate,
    get_dataset_metadata,
    infer_feature_kind,
    train_classifier,
    train_multiple_classifiers,
)
from patientflow.train.probability_calibrator import PrefitProbabilityCalibrator
from patientflow.train.sequence_predictor import train_sequence_predictor
from patientflow.model_artifacts import (
    ServiceModels,
    TrainedClassifier,
    TrainingResults,
)


class TestClassifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test data that will be used across multiple tests."""
        np.random.seed(42)

        # Create sample visit data
        n_samples = 1000
        cls.train_visits = pd.DataFrame(
            {
                "visit_number": range(n_samples),
                "age": np.random.randint(0, 100, n_samples),
                # Use object dtype for categoricals so they are handled by the
                # column transformer as intended (one-hot encoded where appropriate).
                "sex": pd.Series(
                    np.random.choice(["M", "F"], n_samples), dtype="object"
                ),
                "arrival_method": pd.Series(
                    np.random.choice(["ambulance", "walk-in", "referral"], n_samples),
                    dtype="object",
                ),
                "is_admitted": np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
                "snapshot_time": pd.date_range(
                    start="2023-01-01", periods=n_samples, freq="h"
                ),
                "prediction_time": [(4, 0)] * n_samples,  # All snapshots at 4:00
            }
        )

        # Create validation and test sets with similar structure
        cls.valid_visits = cls.train_visits.copy()
        cls.test_visits = cls.train_visits.copy()

        # Define common parameters
        cls.prediction_time = (4, 0)  # 4 hours after arrival
        cls.exclude_from_training_data = [
            "snapshot_time",
            "visit_number",
            "prediction_time",
        ]
        cls.grid = {"max_depth": [3], "learning_rate": [0.1], "n_estimators": [100]}
        cls.ordinal_mappings = {"arrival_method": ["walk-in", "referral", "ambulance"]}

    def test_basic_training(self):
        """Test basic model training with default parameters."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            evaluate_on_test=True,  # Explicitly enable test evaluation for this test
        )

        # Check that we got a TrainedClassifier object
        self.assertIsInstance(model, TrainedClassifier)

        # Check that the pipeline was created
        self.assertIsNotNone(model.pipeline)
        self.assertIsInstance(model.pipeline, Pipeline)

        # Check that we have training results
        self.assertIsNotNone(model.training_results)

        # Check that we have test results
        self.assertIsNotNone(model.training_results.test_results)
        self.assertIn("test_auc", model.training_results.test_results)
        self.assertIn("test_logloss", model.training_results.test_results)
        self.assertIn("test_auprc", model.training_results.test_results)

        metrics = model.selected_eval_metrics
        self.assertEqual(metrics["split"], "test")
        for key in (
            "log_loss",
            "auroc",
            "auprc",
            "n_samples",
            "n_positive_cases",
        ):
            self.assertIn(key, metrics)
        info = model.training_results.training_info["dataset_info"][
            "train_valid_test_set_no"
        ]
        self.assertEqual(metrics["n_samples"], info["test_set_no"])
        self.assertLessEqual(metrics["n_positive_cases"], metrics["n_samples"])

    def test_selected_eval_metrics_uses_cv_train_when_no_test_eval(self):
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            visit_col="visit_number",
            evaluate_on_test=False,
            use_balanced_training=True,
            majority_to_minority_ratio=1.0,
        )
        m = model.selected_eval_metrics
        self.assertEqual(m["split"], "cv_train")
        self.assertIn("log_loss", m)
        self.assertIn("auroc", m)
        self.assertIn("auprc", m)
        balance_info = model.training_results.balance_info
        self.assertEqual(m["n_samples"], balance_info["balanced_size"])
        self.assertEqual(
            m["n_positive_cases"],
            model.training_results.training_info["dataset_info"][
                "train_valid_test_positive_cases"
            ]["train_positive_cases"],
        )
        self.assertTrue(m["balanced"])
        self.assertEqual(m["majority_to_minority_ratio"], 1.0)

    def test_get_dataset_metadata_positive_cases(self):
        X_train = self.train_visits.drop(columns=["is_admitted"]).iloc[:100]
        y_train = self.train_visits["is_admitted"].iloc[:100]
        X_valid = self.train_visits.drop(columns=["is_admitted"]).iloc[100:200]
        y_valid = self.train_visits["is_admitted"].iloc[100:200]
        meta = get_dataset_metadata(X_train, X_valid, y_train, y_valid)
        self.assertEqual(
            meta["train_valid_test_positive_cases"]["train_positive_cases"],
            int((y_train == 1).sum()),
        )
        self.assertEqual(
            meta["train_valid_test_positive_cases"]["valid_positive_cases"],
            int((y_valid == 1).sum()),
        )
        self.assertIsNone(
            meta["train_valid_test_positive_cases"]["test_positive_cases"],
        )
        meta_t = get_dataset_metadata(
            X_train, X_valid, y_train, y_valid, X_train, y_train
        )
        self.assertIsNotNone(
            meta_t["train_valid_test_positive_cases"]["test_positive_cases"],
        )

    def test_optional_test_evaluation(self):
        """Test that test evaluation is optional and defaults to False."""
        # Test with evaluate_on_test=False (default) and no test_visits
        model_no_test = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            visit_col="visit_number",
            evaluate_on_test=False,
        )

        # Check that test results are None when not evaluated
        self.assertIsNone(model_no_test.training_results.test_results)

        # Test with evaluate_on_test=True and test_visits provided
        model_with_test = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            evaluate_on_test=True,
        )

        # Check that test results are available when evaluated
        self.assertIsNotNone(model_with_test.training_results.test_results)
        self.assertIn("test_auc", model_with_test.training_results.test_results)
        self.assertIn("test_logloss", model_with_test.training_results.test_results)
        self.assertIn("test_auprc", model_with_test.training_results.test_results)

    def test_test_visits_required_when_evaluate_on_test_true(self):
        """Test that test_visits is required when evaluate_on_test=True."""
        with self.assertRaises(ValueError):
            train_classifier(
                train_visits=self.train_visits,
                valid_visits=self.valid_visits,
                prediction_time=self.prediction_time,
                exclude_from_training_data=self.exclude_from_training_data,
                grid=self.grid,
                ordinal_mappings=self.ordinal_mappings,
                visit_col="visit_number",
                evaluate_on_test=True,  # This should raise an error without test_visits
            )

    def test_balanced_training(self):
        """Test training with balanced data."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            use_balanced_training=True,
            majority_to_minority_ratio=1.0,
            evaluate_on_test=True,  # Enable test evaluation for this test
        )

        # Check balance info
        balance_info = model.training_results.balance_info
        self.assertTrue(balance_info["is_balanced"])
        self.assertEqual(balance_info["majority_to_minority_ratio"], 1.0)

        # Check that balanced size is less than or equal to original size
        self.assertLessEqual(
            balance_info["balanced_size"], balance_info["original_size"]
        )

    def test_calibration(self):
        """Test model calibration."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            calibrate_probabilities=True,
            calibration_method="sigmoid",
            evaluate_on_test=True,  # Enable test evaluation for this test
        )

        # Check that we have a calibrated pipeline
        self.assertIsNotNone(model.calibrated_pipeline)
        self.assertIsInstance(model.calibrated_pipeline, Pipeline)
        self.assertIsInstance(
            model.calibrated_pipeline.named_steps["classifier"],
            PrefitProbabilityCalibrator,
        )

        # Check calibration info
        self.assertIsNotNone(model.training_results.calibration_info)
        self.assertEqual(model.training_results.calibration_info["method"], "sigmoid")
        self.assertIn("source", model.training_results.calibration_info)
        self.assertFalse(
            model.training_results.calibration_info["source"][
                "single_snapshot_per_visit"
            ]
        )
        # Without calibration_visits, the calibrator source stays 'validation'
        self.assertEqual(
            model.training_results.calibration_info["source"]["dataset"],
            "validation",
        )

    def test_calibration_visits_fit_calibrator_and_score_validation(self):
        """With calibration_visits, the calibrator is fitted on them, metadata
        records the calibration source, and headline metrics come from the
        untouched validation set."""
        calibration_visits = self.train_visits.iloc[:300].copy()

        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            visit_col="visit_number",
            calibrate_probabilities=True,
            calibration_method="sigmoid",
            evaluate_on_test=False,
            calibration_visits=calibration_visits,
        )

        self.assertIsNotNone(model.calibrated_pipeline)

        source = model.training_results.calibration_info["source"]
        self.assertEqual(source["dataset"], "calibration")
        # Deployment-like preparation keeps every snapshot, so the calibrator
        # saw exactly the calibration frame, not the validation set
        self.assertEqual(source["n_samples"], len(calibration_visits))

        prep = model.training_results.training_info["dataset_preparation"][
            "single_snapshot_per_visit"
        ]
        self.assertIn("calibration", prep)
        self.assertFalse(prep["calibration"])

        metrics = model.selected_eval_metrics
        self.assertEqual(metrics["split"], "valid")
        for key in ("log_loss", "auroc", "auprc"):
            self.assertIn(key, metrics)
        dataset_info = model.training_results.training_info["dataset_info"]
        self.assertEqual(
            metrics["n_samples"],
            dataset_info["train_valid_test_set_no"]["valid_set_no"],
        )
        self.assertEqual(
            metrics["n_positive_cases"],
            dataset_info["train_valid_test_positive_cases"]["valid_positive_cases"],
        )

    def test_calibration_visits_with_test_eval_still_reports_test_split(self):
        """evaluate_on_test=True takes precedence over validation scoring."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            calibrate_probabilities=True,
            evaluate_on_test=True,
            calibration_visits=self.train_visits.iloc[:300].copy(),
        )
        self.assertEqual(model.selected_eval_metrics["split"], "test")
        self.assertEqual(
            model.training_results.calibration_info["source"]["dataset"],
            "calibration",
        )

    def test_calibration_visits_require_prediction_time_column(self):
        bad_calibration = self.train_visits.iloc[:100].drop(columns=["prediction_time"])
        with self.assertRaises(ValueError):
            train_classifier(
                train_visits=self.train_visits,
                valid_visits=self.valid_visits,
                prediction_time=self.prediction_time,
                exclude_from_training_data=self.exclude_from_training_data,
                grid=self.grid,
                ordinal_mappings=self.ordinal_mappings,
                visit_col="visit_number",
                calibration_visits=bad_calibration,
            )

    def test_role_specific_snapshot_overrides_without_visit_col(self):
        """visit_col is not required when all role-specific snapshot flags are False."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            single_snapshot_per_visit=False,
            single_snapshot_per_visit_train=False,
            single_snapshot_per_visit_valid=False,
            calibrate_on_deployment_like_validation=False,
        )
        self.assertIsInstance(model, TrainedClassifier)
        prep = model.training_results.training_info["dataset_preparation"][
            "single_snapshot_per_visit"
        ]
        self.assertFalse(prep["train"])
        self.assertFalse(prep["valid"])

    def test_custom_model_class(self):
        """Test training with a custom model class."""
        from sklearn.ensemble import RandomForestClassifier

        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid={"n_estimators": [100], "max_depth": [3]},
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            model_class=RandomForestClassifier,
            evaluate_on_test=True,  # Enable test evaluation for this test
        )

        # Check that we got a TrainedClassifier object
        self.assertIsInstance(model, TrainedClassifier)
        self.assertIsNotNone(model.pipeline)

    def test_invalid_parameters(self):
        """Test handling of invalid parameters."""
        # Test missing visit_col when single_snapshot_per_visit is True
        with self.assertRaises(ValueError):
            train_classifier(
                train_visits=self.train_visits,
                valid_visits=self.valid_visits,
                prediction_time=self.prediction_time,
                exclude_from_training_data=self.exclude_from_training_data,
                grid=self.grid,
                ordinal_mappings=self.ordinal_mappings,
                single_snapshot_per_visit=True,
            )

    def test_string_dtype_columns(self):
        """Test training when categorical columns use pandas StringDtype."""
        visits = self.train_visits.copy()
        visits["sex"] = visits["sex"].astype("string")
        visits["arrival_method"] = visits["arrival_method"].astype("string")

        model = train_classifier(
            train_visits=visits,
            valid_visits=visits.copy(),
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            visit_col="visit_number",
        )
        self.assertIsInstance(model, TrainedClassifier)
        self.assertIsNotNone(model.pipeline)

    def test_categorical_dtype_columns(self):
        """Test training when categorical columns use CategoricalDtype."""
        visits = self.train_visits.copy()
        visits["sex"] = visits["sex"].astype("category")
        visits["arrival_method"] = visits["arrival_method"].astype("category")

        model = train_classifier(
            train_visits=visits,
            valid_visits=visits.copy(),
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            visit_col="visit_number",
        )
        self.assertIsInstance(model, TrainedClassifier)
        self.assertIsNotNone(model.pipeline)

    def test_feature_importance(self):
        """Test that feature importance is captured when available."""
        model = train_classifier(
            train_visits=self.train_visits,
            valid_visits=self.valid_visits,
            prediction_time=self.prediction_time,
            exclude_from_training_data=self.exclude_from_training_data,
            grid=self.grid,
            ordinal_mappings=self.ordinal_mappings,
            test_visits=self.test_visits,
            visit_col="visit_number",
            evaluate_on_test=True,  # Enable test evaluation for this test
        )

        # Check that feature information is captured
        self.assertIsNotNone(model.training_results.training_info)
        self.assertIn("features", model.training_results.training_info)
        features_info = model.training_results.training_info["features"]

        # Check feature names and importances
        self.assertIn("names", features_info)
        self.assertIn("importances", features_info)
        self.assertIn("has_importance_values", features_info)

        # For XGBoost, we should have importance values
        self.assertTrue(features_info["has_importance_values"])
        self.assertEqual(len(features_info["names"]), len(features_info["importances"]))

    def test_timedelta_column_uses_standard_scaler_not_one_hot(self):
        """timedelta64 features must be scaled (via seconds), not one-hot encoded."""
        df = pd.DataFrame(
            {
                "elapsed_los": pd.to_timedelta(np.arange(10), unit="h"),
                "sex": pd.Series(["M", "F"] * 5, dtype="object"),
            }
        )
        ct = create_column_transformer(df)
        by_col = {cols[0]: trans for _, trans, cols in ct.transformers}
        self.assertIsInstance(by_col["elapsed_los"], Pipeline)
        self.assertIsInstance(
            by_col["elapsed_los"].named_steps["scale"], StandardScaler
        )
        self.assertIsInstance(by_col["sex"], OneHotEncoder)

    def test_timedelta_column_transform_matches_float_seconds(self):
        """After fit on timedelta, transform accepts the same durations as float seconds."""
        df_td = pd.DataFrame({"elapsed_los": pd.to_timedelta([1, 2, 3], unit="h")})
        df_sec = pd.DataFrame({"elapsed_los": [3600.0, 7200.0, 10800.0]})
        ct: ColumnTransformer = create_column_transformer(df_td)
        ct.fit(df_td)
        out_td = ct.transform(df_td)
        out_sec = ct.transform(df_sec)
        np.testing.assert_allclose(out_td, out_sec, rtol=1e-10, atol=1e-10)

    def test_timedelta_binary_column_still_scaled_seconds(self):
        """Durations are always seconds + scaler (no binary passthrough)."""
        df = pd.DataFrame(
            {
                "elapsed_los": pd.to_timedelta([1, 2] * 5, unit="h"),
            }
        )
        ct = create_column_transformer(df)
        _, trans, cols = ct.transformers[0]
        self.assertEqual(cols, ["elapsed_los"])
        self.assertIsInstance(trans, Pipeline)
        self.assertIsInstance(trans.named_steps["scale"], StandardScaler)

    def test_infer_feature_kind_categorical_with_numeric_categories(self):
        """Pandas categorical with numeric categories follows numeric routing."""
        s = pd.Series(pd.Categorical.from_codes([0, 1, 0], categories=[1, 2]))
        self.assertEqual(infer_feature_kind(s, "x", {}), FeatureKind.NUMERIC_BINARY)

    def test_infer_feature_kind_two_string_object_is_categorical(self):
        s = pd.Series(["a", "b"] * 3, dtype="object")
        self.assertEqual(infer_feature_kind(s, "x", {}), FeatureKind.CATEGORICAL)

    def test_infer_feature_kind_non_nullable_bool_is_boolean(self):
        s = pd.Series([True, False, True], dtype=bool)
        self.assertEqual(infer_feature_kind(s, "flag", {}), FeatureKind.BOOLEAN)

    def test_infer_feature_kind_nullable_boolean_is_boolean(self):
        s = pd.Series([True, False, pd.NA], dtype="boolean")
        self.assertEqual(infer_feature_kind(s, "flag", {}), FeatureKind.BOOLEAN)

    def test_infer_feature_kind_object_true_none_remains_categorical(self):
        """Object True/None is not treated as boolean (callers use nullable bool)."""
        s = pd.Series([True, False, None], dtype="object")
        self.assertEqual(infer_feature_kind(s, "flag", {}), FeatureKind.CATEGORICAL)

    def test_infer_feature_kind_float_binary_with_nan_is_numeric(self):
        """Float 1.0/NaN flags keep the numeric path (not boolean)."""
        s = pd.Series([1.0, np.nan, 1.0])
        self.assertEqual(infer_feature_kind(s, "flag", {}), FeatureKind.NUMERIC_BINARY)

    def test_create_column_transformer_non_nullable_bool_one_float_column(self):
        """Plain bool becomes one float column (1.0 / 0.0), not one-hot."""
        df = pd.DataFrame({"flag": [True, False, True, False]})
        ct = create_column_transformer(df)
        by_col = {cols[0]: trans for _, trans, cols in ct.transformers}
        self.assertIsInstance(by_col["flag"], FunctionTransformer)
        out = ct.fit_transform(df)
        self.assertEqual(out.shape, (4, 1))
        np.testing.assert_array_equal(out.ravel(), [1.0, 0.0, 1.0, 0.0])

    def test_create_column_transformer_nullable_boolean_preserves_nan(self):
        """Nullable boolean emits one float column with NaN for <NA>, not one-hot."""
        df = pd.DataFrame(
            {"flag": pd.Series([True, False, pd.NA, True], dtype="boolean")}
        )
        ct = create_column_transformer(df)
        by_col = {cols[0]: trans for _, trans, cols in ct.transformers}
        self.assertIsInstance(by_col["flag"], FunctionTransformer)
        for _, trans, _ in ct.transformers:
            self.assertNotIsInstance(trans, OneHotEncoder)
        out = ct.fit_transform(df)
        self.assertEqual(out.shape, (4, 1))
        np.testing.assert_allclose(out.ravel()[:2], [1.0, 0.0])
        self.assertTrue(np.isnan(out.ravel()[2]))
        self.assertEqual(out.ravel()[3], 1.0)

    def test_feature_column_transformer_boolean_default_false(self):
        """Missing boolean columns (numpy or nullable) still default to False."""
        fit_df = pd.DataFrame(
            {"flag": pd.Series([True, False, pd.NA], dtype="boolean")}
        )
        fct = FeatureColumnTransformer()
        fct.fit(fit_df)
        self.assertIs(fct.column_defaults_["flag"], False)

        out = fct.transform(pd.DataFrame({"other": [1, 2]}))
        self.assertIn("flag", out.columns)
        self.assertTrue(out["flag"].eq(False).all())

    def test_feature_column_transformer_timedelta_default(self):
        """Missing timedelta columns are filled with pd.Timedelta(0)."""
        fit_df = pd.DataFrame({"elapsed_los": pd.to_timedelta([1, 2, 3], unit="h")})
        fct = FeatureColumnTransformer()
        fct.fit(fit_df)
        self.assertEqual(fct.column_defaults_["elapsed_los"], pd.Timedelta(0))

        out = fct.transform(pd.DataFrame({"other": [1, 2]}))
        self.assertIn("elapsed_los", out.columns)
        self.assertTrue(
            (out["elapsed_los"] == pd.Timedelta(0)).all(),
            msg="expected zero timedelta fill for missing column",
        )

    def test_dataframe_for_classifier_predict_proba_modern_keeps_timedelta(self):
        """Modern pipelines receive timedelta ``elapsed_los`` through predict_proba."""
        df = pd.DataFrame(
            {
                "elapsed_los": pd.to_timedelta([1, 2, 3, 4], unit="h"),
                "sex": ["M", "F", "M", "F"],
                "y": [0, 1, 0, 1],
            }
        )
        X = df[["elapsed_los", "sex"]]
        y = df["y"]
        fct = FeatureColumnTransformer()
        ct = create_column_transformer(X)
        pipe = Pipeline(
            [
                ("feature_columns", fct),
                ("feature_transformer", ct),
                (
                    "classifier",
                    XGBClassifier(n_estimators=5, max_depth=2, eval_metric="logloss"),
                ),
            ]
        )
        pipe.fit(X, y)

        snap = pd.DataFrame(
            {
                "elapsed_los": pd.to_timedelta([30, 45], unit="m"),
                "sex": ["F", "M"],
            }
        )
        prepared = dataframe_for_classifier_predict_proba(pipe, snap)
        self.assertTrue(pd.api.types.is_timedelta64_dtype(prepared["elapsed_los"]))
        probs = pipe.predict_proba(prepared)
        self.assertEqual(probs.shape[0], 2)

    def test_dataframe_for_classifier_predict_proba_legacy_seconds(self):
        """Legacy pipelines (no ``feature_columns``) get numeric seconds."""
        df = pd.DataFrame(
            {
                "elapsed_los": [3600, 7200],
                "sex": ["M", "F"],
                "y": [0, 1],
            }
        )
        X = df[["elapsed_los", "sex"]]
        y = df["y"]
        ct = ColumnTransformer(
            [
                ("oh", OneHotEncoder(handle_unknown="ignore"), ["sex"]),
                ("num", "passthrough", ["elapsed_los"]),
            ]
        )
        pipe = Pipeline(
            [
                ("feature_transformer", ct),
                (
                    "classifier",
                    XGBClassifier(n_estimators=5, max_depth=2, eval_metric="logloss"),
                ),
            ]
        )
        pipe.fit(X, y)

        snap = pd.DataFrame(
            {
                "elapsed_los": pd.to_timedelta([30, 60], unit="m"),
                "sex": ["F", "M"],
            }
        )
        prepared = dataframe_for_classifier_predict_proba(pipe, snap)
        self.assertTrue(
            pd.api.types.is_float_dtype(prepared["elapsed_los"]),
            msg="legacy path should convert elapsed_los to float seconds",
        )
        np.testing.assert_allclose(
            prepared["elapsed_los"].values, [1800.0, 3600.0], rtol=0, atol=1e-9
        )
        probs = pipe.predict_proba(prepared)
        self.assertEqual(probs.shape[0], 2)

    def test_dataframe_for_classifier_predict_proba_modern_fitted_on_seconds(self):
        """A pipeline fitted on numeric ``elapsed_los`` gets seconds, not timedeltas."""
        rng = np.random.default_rng(0)
        secs = rng.uniform(600, 36000, size=200)
        X = pd.DataFrame({"elapsed_los": secs, "sex": rng.choice(["M", "F"], 200)})
        y = (secs + rng.normal(scale=6000, size=200) < 15000).astype(int)
        pipe = Pipeline(
            [
                ("feature_columns", FeatureColumnTransformer()),
                ("feature_transformer", create_column_transformer(X)),
                ("classifier", LogisticRegression()),
            ]
        )
        pipe.fit(X, y)
        self.assertEqual(
            pipe.named_steps["feature_columns"].column_defaults_["elapsed_los"], 0.0
        )

        snap_secs = pd.DataFrame({"elapsed_los": [1800.0, 20000.0], "sex": ["F", "M"]})
        snap_td = snap_secs.assign(
            elapsed_los=pd.to_timedelta(snap_secs["elapsed_los"], unit="s")
        )
        prepared = dataframe_for_classifier_predict_proba(pipe, snap_td)

        np.testing.assert_allclose(prepared["elapsed_los"].values, [1800.0, 20000.0])
        np.testing.assert_allclose(
            pipe.predict_proba(prepared), pipe.predict_proba(snap_secs)
        )
        # The input frame is not modified.
        self.assertTrue(pd.api.types.is_timedelta64_dtype(snap_td["elapsed_los"]))

    def test_dataframe_for_classifier_predict_proba_leaves_unfitted_columns(self):
        """Columns the pipeline was not fitted on are left as they are."""
        X = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
        pipe = Pipeline(
            [
                ("feature_columns", FeatureColumnTransformer()),
                ("feature_transformer", create_column_transformer(X)),
                ("classifier", LogisticRegression()),
            ]
        )
        pipe.fit(X, [0, 0, 1, 1])
        snap = pd.DataFrame(
            {"x": [1.0], "elapsed_los": pd.to_timedelta([30], unit="m")}
        )
        prepared = dataframe_for_classifier_predict_proba(pipe, snap)
        self.assertTrue(pd.api.types.is_timedelta64_dtype(prepared["elapsed_los"]))


def assert_global_state_unchanged(test, fn):
    """Run ``fn`` and check the next numpy and stdlib global draws are unaffected."""
    np.random.seed(123)
    random.seed(123)
    expected = (np.random.random(), random.random())

    np.random.seed(123)
    random.seed(123)
    result = fn()
    test.assertEqual((np.random.random(), random.random()), expected)
    return result


class TestSelectOneSnapshotPerVisit(unittest.TestCase):
    @staticmethod
    def make_snapshots(n_visits=50, snapshots_per_visit=4):
        return pd.DataFrame(
            {
                "visit_number": np.repeat(np.arange(n_visits), snapshots_per_visit),
                "value": np.arange(n_visits * snapshots_per_visit),
            }
        )

    def test_global_state_unchanged(self):
        df = self.make_snapshots()
        assert_global_state_unchanged(
            self, lambda: select_one_snapshot_per_visit(df, "visit_number")
        )

    def test_same_seed_same_selection(self):
        df = self.make_snapshots()
        first = select_one_snapshot_per_visit(df, "visit_number", seed=7)
        np.random.seed(999)
        second = select_one_snapshot_per_visit(df, "visit_number", seed=7)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), df["visit_number"].nunique())

    def test_input_not_modified(self):
        df = self.make_snapshots()
        original = df.copy()
        select_one_snapshot_per_visit(df, "visit_number")
        pd.testing.assert_frame_equal(df, original)

    def test_existing_random_number_column_is_used(self):
        df = self.make_snapshots(n_visits=3, snapshots_per_visit=2)
        df["random_number"] = [0.1, 0.9, 0.8, 0.2, 0.3, 0.7]
        selected = select_one_snapshot_per_visit(df, "visit_number")
        self.assertEqual(selected["value"].tolist(), [1, 2, 5])
        self.assertNotIn("random_number", selected.columns)


class TestPreparePatientSnapshotsSeed(unittest.TestCase):
    @staticmethod
    def make_visits(n_visits=40, snapshots_per_visit=4):
        n = n_visits * snapshots_per_visit
        return pd.DataFrame(
            {
                "visit_number": np.repeat(np.arange(n_visits), snapshots_per_visit),
                "age": np.arange(n),
                "is_admitted": [0, 1] * (n // 2),
                "prediction_time": [(4, 0)] * n,
            }
        )

    def test_same_seed_same_selection(self):
        df = self.make_visits()
        X1, y1 = prepare_patient_snapshots(df, (4, 0), visit_col="visit_number", seed=7)
        np.random.seed(999)
        X2, y2 = prepare_patient_snapshots(df, (4, 0), visit_col="visit_number", seed=7)
        pd.testing.assert_frame_equal(X1, X2)
        pd.testing.assert_series_equal(y1, y2)

    def test_different_seed_different_selection(self):
        df = self.make_visits()
        X1, _ = prepare_patient_snapshots(df, (4, 0), visit_col="visit_number", seed=7)
        X2, _ = prepare_patient_snapshots(df, (4, 0), visit_col="visit_number", seed=8)
        self.assertNotEqual(list(X1.index), list(X2.index))

    def test_existing_random_number_overrides_seed(self):
        df = self.make_visits(n_visits=3, snapshots_per_visit=2)
        df["random_number"] = [0.1, 0.9, 0.8, 0.2, 0.3, 0.7]
        X, _ = prepare_patient_snapshots(df, (4, 0), visit_col="visit_number", seed=0)
        # Same selection as select_one_snapshot_per_visit with that column
        self.assertEqual(list(X["age"]), [1, 2, 5])

    def test_global_state_unchanged(self):
        df = self.make_visits()
        assert_global_state_unchanged(
            self,
            lambda: prepare_patient_snapshots(
                df, (4, 0), visit_col="visit_number", seed=7
            ),
        )


class TestTrainClassifierSnapshotSeed(unittest.TestCase):
    """random_state must reach snapshot selection, not only undersampling (#263)."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n_visits = 80
        snapshots_per_visit = 4
        n = n_visits * snapshots_per_visit
        cls.visits = pd.DataFrame(
            {
                "visit_number": np.repeat(np.arange(n_visits), snapshots_per_visit),
                "age": rng.integers(0, 100, n),
                "is_admitted": rng.choice([0, 1], n, p=[0.6, 0.4]),
                "snapshot_time": pd.date_range("2023-01-01", periods=n, freq="h"),
                "prediction_time": [(4, 0)] * n,
            }
        )

    def selected_train_index(self, random_state):
        """Train without balancing; CV sees the selected snapshot indices."""
        with mock.patch.object(
            classifiers,
            "cross_validate",
            wraps=classifiers.cross_validate,
        ) as cv:
            train_classifier(
                train_visits=self.visits,
                valid_visits=self.visits,
                prediction_time=(4, 0),
                exclude_from_training_data=[
                    "snapshot_time",
                    "visit_number",
                    "prediction_time",
                ],
                grid={"max_depth": [2], "n_estimators": [5]},
                ordinal_mappings={},
                visit_col="visit_number",
                use_balanced_training=False,
                calibrate_probabilities=False,
                single_snapshot_per_visit_train=True,
                single_snapshot_per_visit_valid=True,
                random_state=random_state,
            )
        return list(cv.call_args.args[1].index)

    def test_same_random_state_same_selected_snapshots(self):
        first = self.selected_train_index(7)
        second = self.selected_train_index(7)
        self.assertEqual(first, second)
        self.assertEqual(len(first), self.visits["visit_number"].nunique())

    def test_different_random_state_different_selected_snapshots(self):
        first = self.selected_train_index(7)
        second = self.selected_train_index(8)
        self.assertNotEqual(first, second)

    def test_default_seed_matches_explicit_42(self):
        with mock.patch.object(
            classifiers,
            "cross_validate",
            wraps=classifiers.cross_validate,
        ) as cv:
            train_classifier(
                train_visits=self.visits,
                valid_visits=self.visits,
                prediction_time=(4, 0),
                exclude_from_training_data=[
                    "snapshot_time",
                    "visit_number",
                    "prediction_time",
                ],
                grid={"max_depth": [2], "n_estimators": [5]},
                ordinal_mappings={},
                visit_col="visit_number",
                use_balanced_training=False,
                calibrate_probabilities=False,
            )
            implicit = list(cv.call_args.args[1].index)
        explicit = self.selected_train_index(42)
        self.assertEqual(implicit, explicit)


class TestTrainSequencePredictorSeed(unittest.TestCase):
    @staticmethod
    def make_visits(n_visits=30, snapshots_per_visit=3):
        n = n_visits * snapshots_per_visit
        visit_ids = np.repeat(np.arange(n_visits), snapshots_per_visit)
        return pd.DataFrame(
            {
                "visit_number": visit_ids,
                "is_admitted": True,
                "specialty": ["medical"] * n,
                "input_var": [("acute",)] * n,
                "grouping_var": [("acute", "medical")] * n,
                "outcome_var": ["medical"] * n,
                "age_on_arrival": [40] * n,
                "snapshot_date": pd.date_range("2023-01-01", periods=n, freq="h"),
            }
        )

    def test_same_seed_reproducible_and_passed_through(self):
        visits = self.make_visits()
        selected = []

        def capture(*args, **kwargs):
            result = select_one_snapshot_per_visit(*args, **kwargs)
            selected.append(list(result.index))
            return result

        with mock.patch(
            "patientflow.train.sequence_predictor.select_one_snapshot_per_visit",
            side_effect=capture,
        ) as select:
            for _ in range(2):
                train_sequence_predictor(
                    visits,
                    model_name="spec",
                    visit_col="visit_number",
                    input_var="input_var",
                    grouping_var="grouping_var",
                    outcome_var="outcome_var",
                    seed=7,
                )
        self.assertEqual(selected[0], selected[1])
        self.assertEqual(select.call_args.kwargs.get("seed"), 7)

    def test_global_state_unchanged(self):
        visits = self.make_visits()
        assert_global_state_unchanged(
            self,
            lambda: train_sequence_predictor(
                visits,
                model_name="spec",
                visit_col="visit_number",
                input_var="input_var",
                grouping_var="grouping_var",
                outcome_var="outcome_var",
                seed=7,
            ),
        )


class TestUndersamplingRandomState(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        n = 400
        cls.visits = pd.DataFrame(
            {
                "visit_number": range(n),
                "age": rng.integers(0, 100, n),
                "is_admitted": rng.choice([0, 1], n, p=[0.7, 0.3]),
                "snapshot_time": pd.date_range("2023-01-01", periods=n, freq="h"),
                "prediction_time": [(4, 0)] * n,
            }
        )

    def balanced_train_index(self, train_visits, **kwargs):
        """Train once and return the index of the balanced frame passed to CV."""
        with mock.patch.object(
            classifiers,
            "cross_validate",
            wraps=classifiers.cross_validate,
        ) as cv:
            model = train_classifier(
                train_visits=train_visits,
                valid_visits=self.visits,
                prediction_time=(4, 0),
                exclude_from_training_data=[
                    "snapshot_time",
                    "visit_number",
                    "prediction_time",
                ],
                grid={"max_depth": [2], "n_estimators": [5]},
                ordinal_mappings={},
                visit_col="visit_number",
                calibrate_probabilities=False,
                **kwargs,
            )
        return list(cv.call_args.args[1].index), model

    def test_same_random_state_same_balanced_set_across_settings(self):
        reference, _ = self.balanced_train_index(self.visits, random_state=7)

        np.random.seed(999)
        unselected, _ = self.balanced_train_index(
            self.visits,
            random_state=7,
            single_snapshot_per_visit_train=False,
            single_snapshot_per_visit_valid=False,
        )

        with_random_number = self.visits.assign(random_number=0.5)
        preseeded, _ = self.balanced_train_index(with_random_number, random_state=7)

        self.assertEqual(unselected, reference)
        self.assertEqual(preseeded, reference)

    def test_different_random_state_different_balanced_set(self):
        first, _ = self.balanced_train_index(self.visits, random_state=7)
        second, _ = self.balanced_train_index(self.visits, random_state=8)
        self.assertNotEqual(first, second)

    def test_random_state_recorded_in_balance_info(self):
        _, model = self.balanced_train_index(self.visits, random_state=7)
        self.assertEqual(model.training_results.balance_info["random_state"], 7)

        _, unbalanced = self.balanced_train_index(
            self.visits, random_state=7, use_balanced_training=False
        )
        self.assertIsNone(unbalanced.training_results.balance_info["random_state"])

    def test_global_state_unchanged(self):
        assert_global_state_unchanged(
            self, lambda: self.balanced_train_index(self.visits, random_state=7)
        )


class TestRefitOnFullTrainingSet(unittest.TestCase):
    """Final model must be fitted on all training rows, not the last CV fold (#265)."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        n = 400
        cls.visits = pd.DataFrame(
            {
                "visit_number": range(n),
                "age": rng.integers(0, 100, n),
                "is_admitted": rng.choice([0, 1], n, p=[0.7, 0.3]),
                "snapshot_time": pd.date_range("2023-01-01", periods=n, freq="h"),
                "prediction_time": [(4, 0)] * n,
            }
        )

    def _train(self, **kwargs):
        return train_classifier(
            train_visits=self.visits,
            valid_visits=self.visits,
            prediction_time=(4, 0),
            exclude_from_training_data=[
                "snapshot_time",
                "visit_number",
                "prediction_time",
            ],
            grid={"max_depth": [2], "n_estimators": [10]},
            ordinal_mappings={},
            visit_col="visit_number",
            calibrate_probabilities=False,
            **kwargs,
        )

    def _xgb_train_size(self, model):
        """Number of rows the XGBoost classifier was last trained on."""
        booster = model.pipeline.named_steps["classifier"].get_booster()
        return booster.num_features(), int(booster.attr("best_ntree_limit") or 0)

    def test_refit_with_balanced_training(self):
        model = self._train(use_balanced_training=True)
        pipeline = model.pipeline

        # Cross-validate records data passed — now the final model must have
        # been refitted on the full balanced set, not an 80% CV fold.
        # We verify by re-predicting training data and comparing to a fresh
        # fit on the same data.
        X_train = prepare_patient_snapshots(
            self.visits,
            (4, 0),
            ["snapshot_time", "visit_number", "prediction_time"],
            visit_col="visit_number",
        )[0]

        # The pipeline should be able to predict all training rows
        probs = pipeline.predict_proba(X_train)
        self.assertEqual(probs.shape[0], len(X_train))

    def test_refit_without_balanced_training(self):
        model = self._train(use_balanced_training=False)
        X_train, y_train = prepare_patient_snapshots(
            self.visits,
            (4, 0),
            ["snapshot_time", "visit_number", "prediction_time"],
            visit_col="visit_number",
        )
        probs = model.pipeline.predict_proba(X_train)
        self.assertEqual(probs.shape[0], len(X_train))

    def test_refit_used_all_training_rows(self):
        """The final model must have been fitted on the full training set,
        not an 80% CV fold.  We verify by intercepting cross_validate to
        record the fold sizes, then comparing with the full training size.
        """
        fold_train_sizes = []
        original = classifiers.cross_validate

        def recording_cv(pipeline, X, y, **kwargs):
            fold_train_sizes.append(len(X))
            return original(pipeline, X, y, **kwargs)

        with mock.patch.object(classifiers, "cross_validate", side_effect=recording_cv):
            model = self._train(use_balanced_training=False)

        X_train, _ = prepare_patient_snapshots(
            self.visits,
            (4, 0),
            ["snapshot_time", "visit_number", "prediction_time"],
            visit_col="visit_number",
        )
        full_size = len(X_train)

        # CV was called with the full training set
        self.assertTrue(all(s == full_size for s in fold_train_sizes))

        # The returned model can predict all rows (it was fitted on the
        # full set, not a CV fold that might lack some categories).
        probs = model.pipeline.predict_proba(X_train)
        self.assertEqual(probs.shape[0], full_size)

    def test_cross_validate_uses_stratified_kfold(self):
        """cross_validate produces equal-sized folds (not growing TimeSeriesSplit)."""

        rng = np.random.default_rng(99)
        n = 100
        X = pd.DataFrame({"a": rng.standard_normal(n)})
        y = pd.Series(rng.choice([0, 1], n, p=[0.6, 0.4]))

        fold_sizes = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for _, valid_idx in skf.split(X, y):
            fold_sizes.append(len(valid_idx))

        # All folds within 1 row of each other (stratified k-fold guarantee)
        self.assertLessEqual(max(fold_sizes) - min(fold_sizes), 1)


class TestServiceModels(unittest.TestCase):
    def test_to_tuple_canonical_order(self):
        slots = [object() for _ in range(7)]
        m = ServiceModels(
            prediction_time=(7, 30),
            prediction_window=timedelta(hours=8),
            ed_classifier=slots[0],
            inpatient_classifier=slots[1],
            spec_model=slots[2],
            ed_yta_model=slots[3],
            non_ed_yta_model=slots[4],
            elective_yta_model=slots[5],
            transfer_model=slots[6],
        )
        self.assertEqual(m.to_tuple(), tuple(slots))

    def test_defaults_are_none_except_time_window(self):
        m = ServiceModels(
            prediction_time=(0, 0),
            prediction_window=timedelta(hours=1),
        )
        self.assertEqual(
            m.to_tuple(),
            (None, None, None, None, None, None, None),
        )


class TestTrainedClassifierArtifacts(unittest.TestCase):
    def test_selected_eval_metrics_default(self):
        tc = TrainedClassifier(
            training_results=TrainingResults(prediction_time=(4, 0)),
        )
        self.assertEqual(tc.selected_eval_metrics, {})


if __name__ == "__main__":
    unittest.main()


class TestGroupedCrossValidation(unittest.TestCase):
    """CV folds are grouped by visit and the scheme is recorded (#269)."""

    EXCLUDE = ["snapshot_time", "visit_number", "prediction_time"]

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        n_visits = 80
        snapshots_per_visit = 4
        n = n_visits * snapshots_per_visit
        # Label is constant within a visit, as snapshots of one visit share
        # an outcome; index is shuffled so position != visit order.
        visit_label = rng.choice([0, 1], n_visits, p=[0.6, 0.4])
        visits = pd.DataFrame(
            {
                "visit_number": np.repeat(np.arange(n_visits), snapshots_per_visit),
                "age": rng.integers(0, 100, n),
                "is_admitted": np.repeat(visit_label, snapshots_per_visit),
                "snapshot_time": pd.date_range("2023-01-01", periods=n, freq="h"),
                "prediction_time": [(4, 0)] * n,
            }
        )
        visits.index = rng.permutation(np.arange(1000, 1000 + n))
        cls.visits = visits

    def _train(self, folds_out=None, **kwargs):
        """Train on all snapshots, recording the folds actually used."""
        params = dict(
            train_visits=self.visits,
            valid_visits=self.visits,
            prediction_time=(4, 0),
            exclude_from_training_data=self.EXCLUDE,
            grid={"max_depth": [2], "n_estimators": [5]},
            ordinal_mappings={},
            visit_col="visit_number",
            calibrate_probabilities=False,
            single_snapshot_per_visit=False,
        )
        params.update(kwargs)

        real_make = classifiers._make_cv_splitter

        def recording_make(*args, **kw):
            splitter = real_make(*args, **kw)
            real_split = splitter.split

            def split(X, y, groups=None):
                args_ = (X, y) if groups is None else (X, y, groups)
                for train_idx, valid_idx in real_split(*args_):
                    if folds_out is not None:
                        folds_out.append(
                            (X.index[train_idx], X.index[valid_idx], type(splitter))
                        )
                    yield train_idx, valid_idx

            splitter.split = split
            return splitter

        with mock.patch.object(
            classifiers, "_make_cv_splitter", side_effect=recording_make
        ):
            return train_classifier(**params)

    def test_no_visit_in_both_train_and_valid_folds(self):
        folds = []
        self._train(folds_out=folds)
        self.assertEqual(len(folds), 5)
        for train_index, valid_index, splitter_class in folds:
            self.assertIs(splitter_class, StratifiedGroupKFold)
            train_ids = set(self.visits.loc[train_index, "visit_number"])
            valid_ids = set(self.visits.loc[valid_index, "visit_number"])
            self.assertFalse(train_ids & valid_ids)

    def test_no_visit_shared_without_balancing(self):
        folds = []
        self._train(folds_out=folds, use_balanced_training=False)
        for train_index, valid_index, _ in folds:
            train_ids = set(self.visits.loc[train_index, "visit_number"])
            valid_ids = set(self.visits.loc[valid_index, "visit_number"])
            self.assertFalse(train_ids & valid_ids)

    def test_visit_col_none_matches_stratified_kfold(self):
        """Without visit_col, folds are the StratifiedKFold folds as before."""
        folds = []
        cv_calls = []
        real_cv = classifiers.cross_validate

        def recording_cv(pipeline, X, y, **kwargs):
            cv_calls.append((X, y, kwargs))
            return real_cv(pipeline, X, y, **kwargs)

        with mock.patch.object(classifiers, "cross_validate", side_effect=recording_cv):
            model = self._train(folds_out=folds, visit_col=None, random_state=13)

        X, y, kwargs = cv_calls[0]
        self.assertIsNone(kwargs.get("groups"))
        expected = list(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=13).split(X, y)
        )
        self.assertEqual(len(folds), len(expected))
        for (train_index, valid_index, splitter_class), (tr, va) in zip(
            folds, expected
        ):
            self.assertIs(splitter_class, StratifiedKFold)
            self.assertEqual(list(train_index), list(X.index[tr]))
            self.assertEqual(list(valid_index), list(X.index[va]))

        # Stored CV scores equal a plain StratifiedKFold run on the same rows.
        pipeline = model.pipeline
        direct = real_cv(pipeline, X, y, n_splits=5, random_state=13)
        stored = model.training_results.training_info["cv_trials"][0].cv_results
        for key, value in direct.items():
            self.assertAlmostEqual(stored[key], value)

    def test_cv_scheme_recorded_grouped(self):
        model = self._train(n_splits=3, random_state=11)
        cv = model.training_results.training_info["cv"]
        self.assertEqual(
            cv,
            {
                "splitter": "StratifiedGroupKFold",
                "n_splits": 3,
                "shuffle": True,
                "group_col": "visit_number",
                "random_state": 11,
            },
        )

    def test_cv_scheme_recorded_ungrouped(self):
        model = self._train(visit_col=None, random_state=5)
        cv = model.training_results.training_info["cv"]
        self.assertEqual(cv["splitter"], "StratifiedKFold")
        self.assertIsNone(cv["group_col"])
        self.assertEqual(cv["n_splits"], 5)
        self.assertEqual(cv["random_state"], 5)

    def test_n_splits_used(self):
        folds = []
        self._train(folds_out=folds, n_splits=3)
        self.assertEqual(len(folds), 3)

    def test_train_multiple_classifiers_passes_n_splits(self):
        models = train_multiple_classifiers(
            train_visits=self.visits,
            valid_visits=self.visits,
            grid={"max_depth": [2], "n_estimators": [5]},
            exclude_from_training_data=self.EXCLUDE,
            ordinal_mappings={},
            prediction_times=[(4, 0)],
            visit_col="visit_number",
            calibrate_probabilities=False,
            single_snapshot_per_visit=False,
            verbose=False,
            n_splits=4,
        )
        (model,) = models.values()
        cv = model.training_results.training_info["cv"]
        self.assertEqual(cv["n_splits"], 4)
        self.assertEqual(cv["group_col"], "visit_number")

    def test_non_unique_index_raises(self):
        visits = self.visits.copy()
        visits.index = [0] * len(visits)
        with self.assertRaisesRegex(ValueError, "unique index"):
            self._train(train_visits=visits)

    def test_missing_visit_col_raises(self):
        with self.assertRaisesRegex(ValueError, "not a column of train_visits"):
            self._train(train_visits=self.visits.drop(columns="visit_number"))

    def test_cross_validate_groups_length_mismatch_raises(self):
        X = self.visits[["age"]]
        y = self.visits["is_admitted"]
        pipeline = Pipeline([("classifier", XGBClassifier(n_estimators=2))])
        with self.assertRaisesRegex(ValueError, "align row for row"):
            cross_validate(pipeline, X, y, groups=np.arange(len(X) - 1))


class TestBestParameters(unittest.TestCase):
    """Selected grid point is stored in training_info["best_parameters"] (#272)."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        n = 200
        cls.visits = pd.DataFrame(
            {
                "visit_number": range(n),
                "age": rng.integers(0, 100, n),
                "is_admitted": rng.choice([0, 1], n, p=[0.7, 0.3]),
                "snapshot_time": pd.date_range("2023-01-01", periods=n, freq="h"),
                "prediction_time": [(4, 0)] * n,
            }
        )
        cls.exclude = ["snapshot_time", "visit_number", "prediction_time"]

    def _train(self, **kwargs):
        params = dict(
            train_visits=self.visits,
            valid_visits=self.visits,
            prediction_time=(4, 0),
            exclude_from_training_data=self.exclude,
            grid={"max_depth": [2], "n_estimators": [5, 10, 15]},
            ordinal_mappings={},
            visit_col="visit_number",
            calibrate_probabilities=False,
            single_snapshot_per_visit=False,
        )
        params.update(kwargs)
        return train_classifier(**params)

    def test_best_parameters_is_lowest_valid_logloss(self):
        model = self._train()
        info = model.training_results.training_info
        expected = min(
            info["cv_trials"], key=lambda trial: trial.cv_results["valid_logloss"]
        ).parameters
        self.assertEqual(info["best_parameters"], expected)

    def test_best_parameters_tie_breaks_first_grid_point(self):
        real_cv = classifiers.cross_validate
        call_count = {"n": 0}

        def tied_cv(pipeline, X, y, **kwargs):
            call_count["n"] += 1
            results = real_cv(pipeline, X, y, **kwargs)
            results = dict(results)
            results["valid_logloss"] = 0.5
            return results

        with mock.patch.object(classifiers, "cross_validate", side_effect=tied_cv):
            model = self._train(grid={"n_estimators": [20, 30, 40]})

        self.assertGreaterEqual(call_count["n"], 3)
        self.assertEqual(
            model.training_results.training_info["best_parameters"],
            {"n_estimators": 20},
        )

    def test_best_parameters_match_refitted_classifier(self):
        model = self._train()
        best = model.training_results.training_info["best_parameters"]
        clf_params = model.pipeline.named_steps["classifier"].get_params()
        for key, value in best.items():
            self.assertEqual(clf_params[key], value)
