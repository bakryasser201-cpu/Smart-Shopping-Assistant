"""Train, save, and verify the locked Step 05.2 Random Forest pipeline."""

import json
import platform
import sys
from pathlib import Path
from typing import TypedDict

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from final_optimize_model import build_expanded_preprocessor
from model_functions import ModelConfig, load_model_config


PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "data" / "expanded_processed_data.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "split_indices.json"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
RESULTS_PATH = PROJECT_ROOT / "reports" / "model_saving_results.json"
TARGET_COLUMN = "Revenue"


class VerificationResult(TypedDict):
    predictions_match: bool
    scores_match: bool
    loaded_pipeline_is_fitted: bool
    expected_feature_names_match: bool
    classifier_parameters_match: bool
    trained_tree_count: int
    threshold_rule_verified: bool


def load_expanded_training_data(config: ModelConfig) -> tuple[pd.DataFrame, pd.Series]:
    """Load the expanded data and return the configured features and target."""
    data = pd.read_csv(DATA_PATH)
    selected_features = config["selected_features"]
    required_columns = [*selected_features, TARGET_COLUMN]
    missing = sorted(set(required_columns).difference(data.columns))
    if missing:
        raise ValueError(f"Expanded dataset is missing columns: {missing}")
    if data[TARGET_COLUMN].dtype != bool:
        raise TypeError("Revenue must be a boolean target column.")
    if data[required_columns].isna().any().any():
        raise ValueError("The expanded dataset contains missing values.")
    return data[selected_features].copy(), data[TARGET_COLUMN].copy()


def load_saved_training_indices() -> pd.Index:
    """Load the existing training row labels without changing the saved split."""
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    indices = split_data.get("train_indices")
    if not isinstance(indices, list) or not all(isinstance(index, int) for index in indices):
        raise ValueError("The saved split has invalid train_indices.")
    return pd.Index(indices, dtype="int64")


def validate_training_partition(
    features: pd.DataFrame,
    target: pd.Series,
    train_indices: pd.Index,
    config: ModelConfig,
) -> None:
    """Check that training uses exactly the configured saved rows and features."""
    if len(train_indices) != 9864:
        raise ValueError(f"Expected 9,864 saved training rows, found {len(train_indices)}.")
    if not train_indices.isin(features.index).all():
        raise ValueError("The saved training indices contain a row outside the dataset.")
    if list(features.columns) != config["selected_features"]:
        raise ValueError("Feature order does not match final_model_config.json.")
    if TARGET_COLUMN in features.columns:
        raise ValueError("Revenue must not be included among model input features.")
    if not target.loc[train_indices].isin([False, True]).all():
        raise ValueError("Training target contains values other than True and False.")


def build_final_pipeline(config: ModelConfig) -> Pipeline:
    """Rebuild the exact configured preprocessing and Random Forest pipeline."""
    if config["algorithm"] != "RandomForestClassifier":
        raise ValueError("The final configuration must use RandomForestClassifier.")
    classifier = RandomForestClassifier(**config["random_forest_parameters"])
    return Pipeline(
        steps=[
            ("preprocessor", build_expanded_preprocessor()),
            ("classifier", classifier),
        ]
    )


def train_final_model() -> tuple[Pipeline, ModelConfig, pd.DataFrame, pd.Index]:
    """Fit the locked pipeline on the saved training partition only."""
    config = load_model_config()
    features, target = load_expanded_training_data(config)
    train_indices = load_saved_training_indices()
    validate_training_partition(features, target, train_indices, config)
    pipeline = build_final_pipeline(config)
    pipeline.fit(features.loc[train_indices], target.loc[train_indices])
    return pipeline, config, features, train_indices


def _positive_scores(pipeline: Pipeline, features: pd.DataFrame, positive_class: bool) -> pd.Series:
    """Return scores from the fitted classifier column for the configured class."""
    classifier = pipeline.named_steps["classifier"]
    if not isinstance(classifier, RandomForestClassifier):
        raise TypeError("The saved pipeline classifier is not RandomForestClassifier.")
    positive_position = list(classifier.classes_).index(positive_class)
    scores = pipeline.predict_proba(features)[:, positive_position]
    return pd.Series(scores, index=features.index, dtype="float64")


def verify_serialization(
    pipeline: Pipeline,
    config: ModelConfig,
    features: pd.DataFrame,
    train_indices: pd.Index,
) -> VerificationResult:
    """Verify identical predictions and scores before and after Joblib serialization."""
    sample_indices = train_indices[:5]
    sample_features = features.loc[sample_indices]
    before_predictions = pipeline.predict(sample_features)
    before_scores = _positive_scores(pipeline, sample_features, config["positive_class"])
    loaded = joblib.load(MODEL_PATH)
    if not isinstance(loaded, Pipeline):
        raise TypeError("The saved artifact is not an sklearn Pipeline.")
    after_predictions = loaded.predict(sample_features)
    after_scores = _positive_scores(loaded, sample_features, config["positive_class"])
    classifier = loaded.named_steps["classifier"]
    if not isinstance(classifier, RandomForestClassifier):
        raise TypeError("The loaded classifier is not RandomForestClassifier.")
    threshold = config["decision_threshold"]
    before_threshold_predictions = before_scores >= threshold
    after_threshold_predictions = after_scores >= threshold
    threshold_rule_verified = bool(
        (before_threshold_predictions.to_numpy() == (before_scores.to_numpy() >= threshold)).all()
        and (after_threshold_predictions.to_numpy() == (after_scores.to_numpy() >= threshold)).all()
    )
    expected_parameters = config["random_forest_parameters"]
    actual_parameters = classifier.get_params()
    return {
        "predictions_match": all(
            before == after for before, after in zip(before_predictions, after_predictions, strict=True)
        ),
        "scores_match": bool((before_scores - after_scores).abs().max() <= 1e-12),
        "loaded_pipeline_is_fitted": hasattr(classifier, "estimators_"),
        "expected_feature_names_match": list(features.columns) == config["selected_features"],
        "classifier_parameters_match": all(
            actual_parameters[key] == value for key, value in expected_parameters.items()
        ),
        "trained_tree_count": len(classifier.estimators_),
        "threshold_rule_verified": threshold_rule_verified,
    }


def save_final_model() -> dict[str, object]:
    """Train, save, verify, and report the final model artifact."""
    pipeline, config, features, train_indices = train_final_model()
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    verification = verify_serialization(pipeline, config, features, train_indices)
    if not all(
        verification[key]
        for key in (
            "predictions_match",
            "scores_match",
            "loaded_pipeline_is_fitted",
            "expected_feature_names_match",
            "classifier_parameters_match",
            "threshold_rule_verified",
        )
    ):
        raise AssertionError("Model serialization verification failed.")
    report: dict[str, object] = {
        "saved_model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
        "file_size_bytes": MODEL_PATH.stat().st_size,
        "algorithm": config["algorithm"],
        "training_row_count": len(train_indices),
        "selected_features": config["selected_features"],
        "feature_count": len(config["selected_features"]),
        "model_hyperparameters": config["random_forest_parameters"],
        "positive_class": config["positive_class"],
        "decision_threshold": config["decision_threshold"],
        "decision_rule": config["decision_rule"],
        "library_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "serialization_verification": verification,
        "limitations": [
            "The model was fitted only on the saved training partition.",
            "The original held-out test partition was not evaluated in Step 06.",
            "Purchase scores are uncalibrated model scores, not guaranteed real-world probabilities.",
            "Joblib model files must be loaded only from trusted sources.",
        ],
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = save_final_model()
    print(json.dumps(result, indent=2))
