"""Reusable loading, validation, and prediction functions for the saved model."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal, Mapping, TypedDict

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).parent
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
CONFIG_PATH = PROJECT_ROOT / "reports" / "final_model_config.json"
DATA_PATH = PROJECT_ROOT / "data" / "expanded_processed_data.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "split_indices.json"
TARGET_COLUMN = "Revenue"


class RandomForestParameters(TypedDict):
    n_estimators: int
    max_depth: int
    min_samples_leaf: int
    class_weight: Literal["balanced"]
    random_state: int
    n_jobs: int


class ModelConfig(TypedDict):
    algorithm: str
    selected_features: list[str]
    random_forest_parameters: RandomForestParameters
    positive_class: bool
    decision_threshold: float
    decision_rule: str


class PredictionResult(TypedDict):
    prediction: bool
    prediction_label: str
    purchase_score: float
    decision_threshold: float


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object.")
    return value


def _string_list(value: object, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a list of strings.")
    return value


@lru_cache(maxsize=1)
def load_model_config() -> ModelConfig:
    """Load and validate the locked final model configuration."""
    raw = _mapping(json.loads(CONFIG_PATH.read_text(encoding="utf-8")), "final model config")
    algorithm = raw.get("algorithm")
    if algorithm != "RandomForestClassifier":
        raise ValueError("The final model configuration must use RandomForestClassifier.")
    selected_features = _string_list(raw.get("selected_features"), "selected_features")
    parameter_data = _mapping(raw.get("random_forest_parameters"), "random_forest_parameters")
    integer_parameters: dict[str, int] = {}
    for key in ("n_estimators", "max_depth", "min_samples_leaf", "random_state", "n_jobs"):
        value = parameter_data.get(key)
        if not isinstance(value, int):
            raise ValueError(f"random_forest_parameters[{key!r}] must be an integer.")
        integer_parameters[key] = value
    class_weight = parameter_data.get("class_weight")
    if class_weight != "balanced":
        raise ValueError('class_weight must be "balanced".')
    parameters: RandomForestParameters = {
        "n_estimators": integer_parameters["n_estimators"],
        "max_depth": integer_parameters["max_depth"],
        "min_samples_leaf": integer_parameters["min_samples_leaf"],
        "class_weight": "balanced",
        "random_state": integer_parameters["random_state"],
        "n_jobs": integer_parameters["n_jobs"],
    }
    positive_class = raw.get("positive_class")
    threshold = raw.get("decision_threshold")
    decision_rule = raw.get("decision_rule")
    if not isinstance(positive_class, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("positive_class and decision_threshold have invalid types.")
    if not isinstance(decision_rule, str) or threshold != 0.5:
        raise ValueError("The final decision threshold must remain 0.50.")
    config: ModelConfig = {
        "algorithm": "RandomForestClassifier",
        "selected_features": selected_features,
        "random_forest_parameters": parameters,
        "positive_class": positive_class,
        "decision_threshold": float(threshold),
        "decision_rule": decision_rule,
    }
    return config


@lru_cache(maxsize=1)
def load_model() -> Pipeline:
    """Load the trusted fitted pipeline without training or optimization."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
    if not isinstance(model, Pipeline):
        raise TypeError("The saved artifact is not an sklearn Pipeline.")
    classifier = model.named_steps.get("classifier")
    if not isinstance(classifier, RandomForestClassifier) or not hasattr(classifier, "estimators_"):
        raise TypeError("The saved pipeline does not contain a fitted Random Forest classifier.")
    return model


def _supported_categories() -> dict[str, set[int | str]]:
    """Read supported categorical values from the project dataset."""
    data = pd.read_csv(DATA_PATH, usecols=["VisitorType", "Month", "TrafficType"])
    return {
        "VisitorType": {str(value) for value in data["VisitorType"].dropna()},
        "Month": {str(value) for value in data["Month"].dropna()},
        "TrafficType": {int(value) for value in data["TrafficType"].dropna()},
    }


def _numeric(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite.")
    return number


def validate_input(customer_data: Mapping[str, object]) -> pd.DataFrame:
    """Validate one customer session and return the configured feature order."""
    config = load_model_config()
    required = set(config["selected_features"])
    provided = set(customer_data)
    if TARGET_COLUMN in provided:
        raise ValueError("Revenue is the target and must not be supplied as an input feature.")
    missing = sorted(required.difference(provided))
    unexpected = sorted(provided.difference(required))
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    if unexpected:
        raise ValueError(f"Unexpected features: {unexpected}")

    integer_features = {"Administrative", "Informational", "ProductRelated", "TrafficType"}
    duration_features = {"ProductRelated_Duration", "Administrative_Duration", "Informational_Duration"}
    rate_features = {"BounceRates", "ExitRates"}
    values: dict[str, object] = {}
    categories = _supported_categories()
    for feature in config["selected_features"]:
        value = customer_data[feature]
        if feature in integer_features:
            number = _numeric(value, feature)
            if number < 0 or number != int(number):
                raise ValueError(f"{feature} must be a non-negative integer.")
            if feature == "TrafficType" and int(number) not in categories[feature]:
                raise ValueError(f"TrafficType must be one of {list(categories[feature])}.")
            values[feature] = int(number)
        elif feature in duration_features:
            number = _numeric(value, feature)
            if number < 0:
                raise ValueError(f"{feature} must be non-negative.")
            values[feature] = number
        elif feature in rate_features:
            number = _numeric(value, feature)
            if not 0 <= number <= 1:
                raise ValueError(f"{feature} must be between 0 and 1.")
            values[feature] = number
        elif feature == "SpecialDay":
            number = _numeric(value, feature)
            if not 0 <= number <= 1:
                raise ValueError("SpecialDay must be between 0 and 1.")
            values[feature] = number
        elif feature == "Weekend":
            if isinstance(value, bool):
                values[feature] = int(value)
            elif isinstance(value, int) and value in (0, 1):
                values[feature] = value
            else:
                raise ValueError("Weekend must be True, False, 0, or 1.")
        elif feature in {"VisitorType", "Month"}:
            if not isinstance(value, str) or value not in categories[feature]:
                raise ValueError(f"{feature} must be one of {list(categories[feature])}.")
            values[feature] = value
        else:
            raise ValueError(f"Unsupported configured feature: {feature}")
    return pd.DataFrame([values], columns=config["selected_features"])


def predict_purchase(customer_data: Mapping[str, object]) -> PredictionResult:
    """Return a JSON-ready purchase decision using the configured threshold."""
    config = load_model_config()
    model = load_model()
    features = validate_input(customer_data)
    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, RandomForestClassifier):
        raise TypeError("The saved classifier is not RandomForestClassifier.")
    positive_position = list(classifier.classes_).index(config["positive_class"])
    score = float(model.predict_proba(features)[0, positive_position])
    prediction = bool(score >= config["decision_threshold"])
    return {
        "prediction": prediction,
        "prediction_label": "Purchase" if prediction else "No purchase",
        "purchase_score": score,
        "decision_threshold": config["decision_threshold"],
    }


def get_model_info() -> dict[str, object]:
    """Return actual saved-model metadata and configuration."""
    config = load_model_config()
    model = load_model()
    classifier = model.named_steps["classifier"]
    if not isinstance(classifier, RandomForestClassifier):
        raise TypeError("The saved classifier is not RandomForestClassifier.")
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_indices = split_data.get("train_indices")
    if not isinstance(train_indices, list):
        raise ValueError("The saved split has invalid train_indices.")
    return {
        "algorithm": config["algorithm"],
        "model_parameters": classifier.get_params(),
        "selected_features": config["selected_features"],
        "feature_count": len(config["selected_features"]),
        "decision_threshold": config["decision_threshold"],
        "training_row_count": len(train_indices),
        "positive_class": config["positive_class"],
    }
