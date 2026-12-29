"""Optimize the Random Forest with feature expansion and threshold tuning."""

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from optimize_models import (
    CrossValidationSummary,
    Fold,
    Scoring,
    build_scoring,
    summarize_cross_validation as summarize_cv_results,
)

from preprocess_data import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    RAW_DATA_PATH,
    SELECTED_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)
from train_model import (
    DATA_PATH,
    SPLIT_PATH,
    create_feature_groups,
)


PROJECT_ROOT = Path(__file__).parent
EXPANDED_DATA_PATH = PROJECT_ROOT / "data" / "expanded_processed_data.csv"
REPORTS_PATH = PROJECT_ROOT / "reports"
CHARTS_PATH = PROJECT_ROOT / "charts"
FINAL_RESULTS_PATH = REPORTS_PATH / "final_optimization_results.json"
FINAL_CONFIG_PATH = REPORTS_PATH / "final_model_config.json"
RANDOM_STATE = 42
N_SPLITS = 3
POSITIVE_CLASS = True
ADDITIONAL_FEATURES = [
    "Administrative_Duration",
    "Informational_Duration",
    "TrafficType",
    "SpecialDay",
]
ORIGINAL_FEATURES = SELECTED_FEATURES.copy()
EXPANDED_FEATURES = ORIGINAL_FEATURES + ADDITIONAL_FEATURES
EXPANDED_NUMERICAL_FEATURES = NUMERICAL_FEATURES + [
    "Administrative_Duration",
    "Informational_Duration",
    "SpecialDay",
]
EXPANDED_CATEGORICAL_FEATURES = CATEGORICAL_FEATURES + ["TrafficType"]
THRESHOLDS = [round(value / 100, 2) for value in range(20, 81, 5)]
CURRENT_RANDOM_FOREST_CONFIG: dict[str, int | str] = {
    "classifier__n_estimators": 200,
    "classifier__max_depth": 10,
    "classifier__class_weight": "balanced",
}


MetricName = Literal["accuracy", "precision", "recall", "f1"]
COMPARISON_METRICS: tuple[MetricName, ...] = ("accuracy", "precision", "recall", "f1")


class ThresholdMetricValues(TypedDict):
    """Classification metrics calculated at one decision threshold."""

    accuracy: float
    precision: float
    recall: float
    f1: float


class FoldThresholdMetrics(ThresholdMetricValues):
    """Threshold metrics for one validation fold."""

    fold: int
    threshold: float


class ThresholdSummaryRow(TypedDict):
    """Mean and standard deviation of threshold metrics across folds."""

    threshold: float
    folds: list[FoldThresholdMetrics]
    accuracy_mean: float
    accuracy_std: float
    precision_mean: float
    precision_std: float
    recall_mean: float
    recall_std: float
    f1_mean: float
    f1_std: float


class SelectedThresholdSummary(TypedDict):
    """Selected threshold and its fold and pooled OOF metrics."""

    selected_threshold: float
    selected_threshold_metrics: ThresholdSummaryRow
    pooled_oof_metrics_at_selected_threshold: ThresholdMetricValues
    selection_rule: str


class SplitData(TypedDict):
    """The row-index fields needed from the saved split JSON."""

    train_indices: list[int]
    test_indices: list[int]


JSONValue: TypeAlias = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
JSONDict: TypeAlias = dict[str, JSONValue]


def load_and_validate_feature_sets() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, int]:
    """Load aligned original and processed data and create both feature sets."""
    raw_data = pd.read_csv(RAW_DATA_PATH)
    processed_data = pd.read_csv(DATA_PATH)
    required_raw_columns = set(EXPANDED_FEATURES + [TARGET_COLUMN, "PageValues"])
    missing_raw_columns = required_raw_columns.difference(raw_data.columns)
    if missing_raw_columns:
        raise ValueError(f"Original dataset is missing columns: {sorted(missing_raw_columns)}")
    required_processed_columns = set(ORIGINAL_FEATURES + [TARGET_COLUMN])
    missing_processed_columns = required_processed_columns.difference(processed_data.columns)
    if missing_processed_columns:
        raise ValueError(f"Processed dataset is missing columns: {sorted(missing_processed_columns)}")
    if len(raw_data) != len(processed_data):
        raise ValueError("Original and processed datasets have different row counts.")
    if not raw_data.index.equals(processed_data.index):
        raise ValueError("Original and processed datasets do not preserve row order.")
    if not raw_data[TARGET_COLUMN].equals(processed_data[TARGET_COLUMN]):
        raise ValueError("Revenue values are not aligned between original and processed data.")
    if raw_data.isna().any().any() or processed_data.isna().any().any():
        raise ValueError("The source data contains missing values.")
    if not pd.api.types.is_bool_dtype(raw_data[TARGET_COLUMN]):
        raise TypeError("Revenue in the original dataset must be boolean.")
    if not pd.api.types.is_bool_dtype(processed_data[TARGET_COLUMN]):
        raise TypeError("Revenue in the processed dataset must be boolean.")
    numerical_source_features = [
        "Administrative",
        "Informational",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "Administrative_Duration",
        "Informational_Duration",
        "TrafficType",
        "SpecialDay",
    ]
    for feature in numerical_source_features:
        if not pd.api.types.is_numeric_dtype(raw_data[feature]):
            raise TypeError(f"{feature} must be numeric in the original dataset.")
    if not pd.api.types.is_bool_dtype(raw_data["Weekend"]):
        raise TypeError("Weekend must be boolean in the original dataset.")
    for feature in ["VisitorType", "Month"]:
        if not pd.api.types.is_string_dtype(raw_data[feature]):
            raise TypeError(f"{feature} must be categorical text in the original dataset.")
    if list(processed_data[ORIGINAL_FEATURES].columns) != ORIGINAL_FEATURES:
        raise ValueError("The processed dataset does not contain the expected feature order.")

    for feature in ORIGINAL_FEATURES:
        raw_values = raw_data[feature]
        processed_values = processed_data[feature]
        if feature == "Weekend":
            raw_values = raw_values.astype(int)
        if not raw_values.equals(processed_values):
            raise ValueError(f"Feature values are not aligned for {feature}.")

    original_features = processed_data[ORIGINAL_FEATURES].copy()
    expanded_features = raw_data[EXPANDED_FEATURES].copy()
    expanded_features["Weekend"] = expanded_features["Weekend"].astype(int)
    target = processed_data[TARGET_COLUMN].copy()
    duplicate_count = int(raw_data.duplicated().sum())
    print(f"Original duplicate rows retained: {duplicate_count}")
    if "PageValues" in expanded_features.columns:
        raise ValueError("PageValues must not be included in the expanded feature set.")
    return original_features, expanded_features, target, duplicate_count


def save_expanded_dataset(
    expanded_features: pd.DataFrame,
    target: pd.Series,
    output_path: Path = EXPANDED_DATA_PATH,
) -> None:
    """Save the expanded unencoded feature set without changing prior datasets."""
    expanded_data = expanded_features.copy()
    expanded_data[TARGET_COLUMN] = target
    if expanded_data.shape != (12330, 14):
        raise ValueError("The expanded dataset must contain 12,330 rows and 13 features plus Revenue.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    expanded_data.to_csv(output_path, index=False)
    print(f"Saved expanded dataset to: {output_path}")


def load_saved_split() -> tuple[pd.Index, pd.Index]:
    """Load the existing train and held-out test row indices without changing them."""
    split_data = cast(SplitData, json.loads(SPLIT_PATH.read_text(encoding="utf-8")))
    return pd.Index(split_data["train_indices"]), pd.Index(split_data["test_indices"])


def validate_saved_split(
    train_indices: pd.Index,
    test_indices: pd.Index,
    dataset_size: int,
) -> None:
    """Verify that saved split indices are valid, disjoint, and complete."""
    expected = set(range(dataset_size))
    train_set = set(train_indices)
    test_set = set(test_indices)
    if len(train_set) != len(train_indices) or len(test_set) != len(test_indices):
        raise ValueError("The saved split contains duplicate indices.")
    if not train_set.issubset(expected) or not test_set.issubset(expected):
        raise ValueError("The saved split contains an invalid index.")
    if train_set.intersection(test_set):
        raise ValueError("The saved training and test indices overlap.")
    if train_set.union(test_set) != expected:
        raise ValueError("The saved split does not cover the complete dataset.")


def build_expanded_preprocessor() -> ColumnTransformer:
    """Create the preprocessor for the 13-feature set with categorical TrafficType."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", EXPANDED_NUMERICAL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                EXPANDED_CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def build_random_forest_pipeline(expanded: bool) -> Pipeline:
    """Build a Random Forest pipeline for either feature set."""
    preprocessor = build_expanded_preprocessor() if expanded else build_preprocessor()
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            ),
        ]
    )


def build_group_aware_folds(
    training_features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    saved_train_indices: pd.Index,
    saved_test_indices: pd.Index,
) -> list[Fold]:
    """Materialize and verify the same three folds for both feature sets."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds: list[Fold] = list(splitter.split(training_features, target, groups))
    saved_test_set = set(saved_test_indices)
    saved_train_set = set(saved_train_indices)
    for fold_number, (fold_train, fold_validation) in enumerate(folds, start=1):
        train_groups = set(groups.iloc[fold_train])
        validation_groups = set(groups.iloc[fold_validation])
        if train_groups.intersection(validation_groups):
            raise AssertionError(f"Fold {fold_number} contains overlapping feature groups.")
        fold_train_rows = set(saved_train_indices.take(fold_train))
        fold_validation_rows = set(saved_train_indices.take(fold_validation))
        if not fold_train_rows.issubset(saved_train_set) or not fold_validation_rows.issubset(saved_train_set):
            raise AssertionError(f"Fold {fold_number} contains a row outside the saved training partition.")
        if fold_train_rows.intersection(saved_test_set) or fold_validation_rows.intersection(saved_test_set):
            raise AssertionError(f"Fold {fold_number} contains a held-out test row.")
    print(f"Verified {len(folds)} shared folds with no group overlap and no held-out rows.")
    return folds


def evaluate_pipeline_cv(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    folds: list[Fold],
    scoring: Scoring,
) -> CrossValidationSummary:
    """Evaluate a pipeline using the already materialized shared folds."""
    cv_results = cross_validate(
        pipeline,
        features,
        target,
        groups=groups,
        cv=folds,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )
    return summarize_cv_results(cv_results)


def run_grid_search(
    expanded: bool,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    folds: list[Fold],
    scoring: Scoring,
) -> tuple[GridSearchCV, CrossValidationSummary]:
    """Run the required 16-configuration Random Forest GridSearchCV."""
    parameter_grid = {
        "classifier__n_estimators": [200, 300],
        "classifier__max_depth": [10, 15],
        "classifier__min_samples_leaf": [1, 5],
        "classifier__class_weight": ["balanced", "balanced_subsample"],
    }
    grid_search = GridSearchCV(
        estimator=build_random_forest_pipeline(expanded),
        param_grid=parameter_grid,
        scoring=scoring["f1"],
        refit=True,
        cv=folds,
        n_jobs=1,
        return_train_score=False,
    )
    grid_search.fit(features, target, groups=groups)
    best_cv = evaluate_pipeline_cv(
        grid_search.best_estimator_,
        features,
        target,
        groups,
        folds,
        scoring,
    )
    return grid_search, best_cv


def get_positive_scores(pipeline: Pipeline, features: pd.DataFrame) -> pd.Series:
    """Return positive-class scores by locating True in the fitted classes_."""
    classifier = cast(RandomForestClassifier, pipeline.named_steps["classifier"])
    positive_position = list(classifier.classes_).index(POSITIVE_CLASS)
    scores = pipeline.predict_proba(features)[:, positive_position]
    return pd.Series(scores, index=features.index, dtype="float64")


def generate_oof_scores(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
    folds: list[Fold],
) -> tuple[pd.Series, list[dict[str, JSONValue]]]:
    """Generate exactly one out-of-fold positive score for every training row."""
    oof_scores = pd.Series([float("nan")] * len(features), index=features.index, dtype="float64")
    prediction_counts = pd.Series([0] * len(features), index=features.index, dtype="int64")
    fold_scores: list[dict[str, JSONValue]] = []
    for fold_number, (fold_train, fold_validation) in enumerate(folds, start=1):
        fold_pipeline = clone(pipeline)
        fold_pipeline.fit(features.iloc[fold_train], target.iloc[fold_train])
        validation_features = features.iloc[fold_validation]
        validation_scores = get_positive_scores(fold_pipeline, validation_features)
        oof_scores.iloc[fold_validation] = validation_scores
        prediction_counts.iloc[fold_validation] += 1
        fold_scores.append(
            {
                "fold": fold_number,
                "validation_positions": [int(position) for position in fold_validation],
                "validation_rows": int(len(fold_validation)),
            }
        )
    if prediction_counts.ne(1).any():
        raise AssertionError("Every training row must receive exactly one OOF prediction.")
    if oof_scores.isna().any():
        raise AssertionError("OOF scores contain missing values.")
    print(f"Generated one OOF score for each of {len(oof_scores)} training rows.")
    return oof_scores, fold_scores


def calculate_threshold_metrics(
    actual: pd.Series,
    scores: pd.Series,
    threshold: float,
) -> ThresholdMetricValues:
    """Calculate threshold-based metrics using score >= threshold as positive."""
    predictions = scores >= threshold
    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
    }


def evaluate_thresholds(
    target: pd.Series,
    oof_scores: pd.Series,
    folds: list[Fold],
) -> tuple[list[ThresholdSummaryRow], SelectedThresholdSummary]:
    """Calculate per-fold and mean/std metrics for every requested threshold."""
    rows: list[ThresholdSummaryRow] = []
    for threshold in THRESHOLDS:
        fold_metrics: list[FoldThresholdMetrics] = []
        for fold_number, (_, fold_validation) in enumerate(folds, start=1):
            fold_target = target.iloc[fold_validation]
            fold_scores = oof_scores.iloc[fold_validation]
            metrics = calculate_threshold_metrics(fold_target, fold_scores, threshold)
            fold_metrics.append(
                {
                    **metrics,
                    "fold": fold_number,
                    "threshold": threshold,
                }
            )
        metric_values = {
            metric: pd.Series([item[metric] for item in fold_metrics], dtype="float64")
            for metric in COMPARISON_METRICS
        }
        metric_summary: ThresholdSummaryRow = {
            "threshold": threshold,
            "folds": fold_metrics,
            "accuracy_mean": float(metric_values["accuracy"].mean()),
            "accuracy_std": float(metric_values["accuracy"].std(ddof=0)),
            "precision_mean": float(metric_values["precision"].mean()),
            "precision_std": float(metric_values["precision"].std(ddof=0)),
            "recall_mean": float(metric_values["recall"].mean()),
            "recall_std": float(metric_values["recall"].std(ddof=0)),
            "f1_mean": float(metric_values["f1"].mean()),
            "f1_std": float(metric_values["f1"].std(ddof=0)),
        }
        rows.append(metric_summary)

    selected = max(
        rows,
        key=lambda row: (
            float(row["f1_mean"]),
            float(row["precision_mean"]),
            -abs(float(row["threshold"]) - 0.50),
        ),
    )
    pooled_metrics = calculate_threshold_metrics(target, oof_scores, float(selected["threshold"]))
    summary: SelectedThresholdSummary = {
        "selected_threshold": float(selected["threshold"]),
        "selected_threshold_metrics": selected,
        "pooled_oof_metrics_at_selected_threshold": pooled_metrics,
        "selection_rule": "highest mean fold F1, then higher mean precision, then closest to 0.50",
    }
    return rows, summary


def comparison_means(summary: CrossValidationSummary) -> ThresholdMetricValues:
    return {
        "accuracy": summary["accuracy"]["mean"],
        "precision": summary["precision"]["mean"],
        "recall": summary["recall"]["mean"],
        "f1": summary["f1"]["mean"],
    }


def build_comparison_candidates(
    reference_cv: CrossValidationSummary,
    original_cv: CrossValidationSummary,
    expanded_cv: CrossValidationSummary,
    threshold_summary: SelectedThresholdSummary,
) -> dict[str, ThresholdMetricValues]:
    """Create comparable candidate metrics for final feature and threshold selection."""
    selected_threshold = threshold_summary["selected_threshold_metrics"]
    return {
        "current_random_forest_threshold_0.50": comparison_means(reference_cv),
        "optimized_original_features_threshold_0.50": comparison_means(original_cv),
        "optimized_expanded_features_threshold_0.50": comparison_means(expanded_cv),
        "selected_optimized_features_tuned_threshold": {
            "accuracy": float(selected_threshold["accuracy_mean"]),
            "precision": float(selected_threshold["precision_mean"]),
            "recall": float(selected_threshold["recall_mean"]),
            "f1": float(selected_threshold["f1_mean"]),
        },
    }


def select_final_configuration(candidates: dict[str, ThresholdMetricValues]) -> str:
    """Select the final configuration using mean purchasing-class F1-score."""
    return max(candidates, key=lambda name: candidates[name]["f1"])


def save_final_comparison_chart(candidates: dict[str, ThresholdMetricValues]) -> None:
    """Save a chart comparing accuracy, precision, recall, and F1-score."""
    rows = []
    labels = {
        "current_random_forest_threshold_0.50": "Current RF\n9 features, 0.50",
        "optimized_original_features_threshold_0.50": "Optimized RF\n9 features, 0.50",
        "optimized_expanded_features_threshold_0.50": "Optimized RF\n13 features, 0.50",
        "selected_optimized_features_tuned_threshold": "Selected RF\ntuned threshold",
    }
    for candidate, metrics in candidates.items():
        for metric in COMPARISON_METRICS:
            rows.append(
                {
                    "Configuration": labels[candidate],
                    "Metric": metric.title() if metric != "f1" else "F1-score",
                    "Mean score": metrics[metric],
                }
            )
    chart_data = pd.DataFrame(rows)
    plt.figure(figsize=(12, 6))
    sns.barplot(data=chart_data, x="Metric", y="Mean score", hue="Configuration")
    plt.title("Random Forest Feature and Threshold Optimization")
    plt.xlabel("Metric")
    plt.ylabel("Mean cross-validation score")
    plt.ylim(0, 1)
    plt.legend(title="Configuration")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "final_model_comparison.png", dpi=150)
    plt.close()


def save_threshold_chart(threshold_rows: list[ThresholdSummaryRow], selected_threshold: float) -> None:
    """Save precision, recall, and F1-score across the tested thresholds."""
    chart_rows = []
    for row in threshold_rows:
        for metric, mean in (
            ("precision", row["precision_mean"]),
            ("recall", row["recall_mean"]),
            ("f1", row["f1_mean"]),
        ):
            chart_rows.append(
                {
                    "Threshold": row["threshold"],
                    "Metric": metric.title() if metric != "f1" else "F1-score",
                    "Mean score": mean,
                }
            )
    chart_data = pd.DataFrame(chart_rows)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=chart_data, x="Threshold", y="Mean score", hue="Metric", marker="o")
    plt.axvline(selected_threshold, color="black", linestyle="--", label=f"Selected threshold = {selected_threshold:.2f}")
    plt.title("Threshold Tuning Using Group-Aware Out-of-Fold Scores")
    plt.xlabel("Decision threshold")
    plt.ylabel("Mean fold score")
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "threshold_tuning.png", dpi=150)
    plt.close()


def convert_to_jsonable(value: object) -> JSONValue:
    """Convert nested Pandas or NumPy scalar values into JSON-compatible values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(key): convert_to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [convert_to_jsonable(item) for item in value]
    item_method = getattr(value, "item", None)
    if callable(item_method):
        return convert_to_jsonable(cast(object, item_method()))
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def convert_to_json_dict(value: Mapping[str, object]) -> JSONDict:
    """Convert a mapping into a validated JSON object."""
    converted = convert_to_jsonable(value)
    if not isinstance(converted, dict):
        raise TypeError("The report must be a JSON object.")
    return cast(JSONDict, converted)


def save_reports(
    report: JSONDict,
    final_config: JSONDict,
) -> None:
    """Save the optimization report and exact final pipeline configuration."""
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    FINAL_RESULTS_PATH.write_text(
        json.dumps(convert_to_jsonable(report), indent=2),
        encoding="utf-8",
    )
    FINAL_CONFIG_PATH.write_text(
        json.dumps(convert_to_jsonable(final_config), indent=2),
        encoding="utf-8",
    )
    print(f"Saved final optimization reports to: {REPORTS_PATH}")


def run_final_optimization() -> JSONDict:
    """Run feature expansion, Random Forest tuning, threshold tuning, and reporting."""
    original_features, expanded_features, target, duplicate_count = load_and_validate_feature_sets()
    save_expanded_dataset(expanded_features, target)
    train_indices, test_indices = load_saved_split()
    validate_saved_split(train_indices, test_indices, len(target))

    training_original = original_features.loc[train_indices].reset_index(drop=True)
    training_expanded = expanded_features.loc[train_indices].reset_index(drop=True)
    training_target = target.loc[train_indices].reset_index(drop=True)
    original_groups = create_feature_groups(training_original)
    folds = build_group_aware_folds(
        training_original,
        training_target,
        original_groups,
        train_indices,
        test_indices,
    )
    scoring = build_scoring()

    current_pipeline = build_random_forest_pipeline(expanded=False)
    current_pipeline.set_params(**CURRENT_RANDOM_FOREST_CONFIG)
    reference_cv = evaluate_pipeline_cv(
        current_pipeline,
        training_original,
        training_target,
        original_groups,
        folds,
        scoring,
    )

    original_grid, original_best_cv = run_grid_search(
        False,
        training_original,
        training_target,
        original_groups,
        folds,
        scoring,
    )
    expanded_grid, expanded_best_cv = run_grid_search(
        True,
        training_expanded,
        training_target,
        original_groups,
        folds,
        scoring,
    )

    best_feature_set = "original_9_features"
    best_grid = original_grid
    best_cv = original_best_cv
    best_expanded = False
    if float(expanded_best_cv["f1"]["mean"]) > float(original_best_cv["f1"]["mean"]):
        best_feature_set = "expanded_13_features"
        best_grid = expanded_grid
        best_cv = expanded_best_cv
        best_expanded = True

    threshold_pipeline = best_grid.best_estimator_
    if not isinstance(threshold_pipeline, Pipeline):
        raise TypeError("Expected the grid search to return a fitted pipeline.")
    threshold_features = training_expanded if best_expanded else training_original
    oof_scores, oof_fold_info = generate_oof_scores(
        threshold_pipeline,
        threshold_features,
        training_target,
        original_groups,
        folds,
    )
    threshold_rows, threshold_summary = evaluate_thresholds(
        training_target,
        oof_scores,
        folds,
    )
    candidates = build_comparison_candidates(
        reference_cv,
        original_best_cv,
        expanded_best_cv,
        threshold_summary,
    )
    selected_candidate = select_final_configuration(candidates)

    if selected_candidate == "current_random_forest_threshold_0.50":
        final_feature_set = "original_9_features"
        final_expanded = False
        final_params = CURRENT_RANDOM_FOREST_CONFIG.copy()
        final_threshold = 0.50
    else:
        final_feature_set = best_feature_set
        final_expanded = best_expanded
        final_params = {str(key): value for key, value in best_grid.best_params_.items()}
        final_threshold = float(threshold_summary["selected_threshold"])

    final_pipeline = build_random_forest_pipeline(expanded=final_expanded)
    final_pipeline.set_params(**final_params)
    final_training_features = expanded_features if final_expanded else original_features
    final_pipeline.fit(final_training_features.loc[train_indices], target.loc[train_indices])
    smoke_features = final_training_features.loc[train_indices].iloc[[0]]
    smoke_score = float(get_positive_scores(final_pipeline, smoke_features).iloc[0])
    smoke_prediction = bool(smoke_score >= final_threshold)
    print(f"Selected final configuration: {selected_candidate}")
    print(f"Selected feature set: {final_feature_set}")
    print(f"Selected hyperparameters: {final_params}")
    print(f"Selected threshold: {final_threshold:.2f}")
    print(f"Training-example smoke test: score={smoke_score:.4f}, prediction={smoke_prediction}")

    comparison = {
        "current_random_forest_threshold_0.50": {
            **candidates["current_random_forest_threshold_0.50"],
            "source": "current Random Forest configuration",
        },
        "optimized_original_features_threshold_0.50": {
            **candidates["optimized_original_features_threshold_0.50"],
            "source": "best GridSearchCV configuration using original nine features",
        },
        "optimized_expanded_features_threshold_0.50": {
            **candidates["optimized_expanded_features_threshold_0.50"],
            "source": "best GridSearchCV configuration using expanded thirteen features",
        },
        "selected_optimized_features_tuned_threshold": {
            **candidates["selected_optimized_features_tuned_threshold"],
            "source": "selected feature set with threshold selected from OOF scores",
        },
    }
    raw_report = {
        "dataset": {
            "original_path": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
            "processed_path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
            "expanded_path": str(EXPANDED_DATA_PATH.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(target)),
            "training_rows": int(len(train_indices)),
            "held_out_test_rows": int(len(test_indices)),
            "original_duplicate_rows": duplicate_count,
            "duplicates_removed": 0,
            "page_values_included": False,
        },
        "feature_sets": {
            "original_9_features": ORIGINAL_FEATURES,
            "expanded_13_features": EXPANDED_FEATURES,
            "original_numerical_features": NUMERICAL_FEATURES,
            "original_categorical_features": CATEGORICAL_FEATURES,
            "expanded_numerical_features": EXPANDED_NUMERICAL_FEATURES,
            "expanded_categorical_features": EXPANDED_CATEGORICAL_FEATURES,
            "traffic_type_treated_as": "categorical",
        },
        "cross_validation_protocol": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "group_features": ORIGINAL_FEATURES,
            "same_materialized_folds_for_both_feature_sets": True,
            "held_out_test_used_in_optimization": False,
            "oof_rows_with_exactly_one_score": int(len(oof_scores)),
        },
        "current_random_forest_reference": {
            "hyperparameters": CURRENT_RANDOM_FOREST_CONFIG,
            "cross_validation": reference_cv,
        },
        "best_original_feature_configuration": {
            "best_hyperparameters": original_grid.best_params_,
            "cross_validation": original_best_cv,
            "grid_configurations": 16,
        },
        "best_expanded_feature_configuration": {
            "best_hyperparameters": expanded_grid.best_params_,
            "cross_validation": expanded_best_cv,
            "grid_configurations": 16,
        },
        "threshold_tuning": {
            "feature_set_used_for_oof_scores": best_feature_set,
            "thresholds_tested": THRESHOLDS,
            "oof_fold_info": oof_fold_info,
            "per_threshold_metrics": threshold_rows,
            **threshold_summary,
            "positive_class": True,
            "decision_rule": "score >= threshold",
            "scores_are_not_claimed_to_be_calibrated_probabilities": True,
        },
        "configuration_comparison": comparison,
        "selected_model": {
            "candidate": selected_candidate,
            "feature_set": final_feature_set,
            "hyperparameters": final_params,
            "threshold": final_threshold,
            "smoke_test": {
                "used_held_out_test": False,
                "score": smoke_score,
                "prediction": smoke_prediction,
            },
        "performance_differences_vs_current_reference": {
            candidate: {
                metric: float(candidates[candidate][metric] - candidates["current_random_forest_threshold_0.50"][metric])
                for metric in COMPARISON_METRICS
            }
            for candidate in candidates
        },
        },
        "limitations": [
            "All optimization and threshold selection used only the saved training partition.",
            "The original held-out test set was not evaluated again in Step 05.2.",
            "Threshold tuning uses development out-of-fold scores, so its CV performance may be optimistic.",
            "Random Forest scores are not claimed to be calibrated real-world purchase probabilities.",
            "Session-level features may not all be available early in a live shopping session.",
            "The dataset supports session-level predictions and does not prove real-time performance for a specific company.",
            "An independent final performance estimate requires genuinely unseen data.",
            "No model was permanently serialized; that is reserved for Step 06.",
        ],
    }
    raw_final_config = {
        "algorithm": "RandomForestClassifier",
        "feature_set": final_feature_set,
        "selected_features": EXPANDED_FEATURES if final_expanded else ORIGINAL_FEATURES,
        "numerical_features": EXPANDED_NUMERICAL_FEATURES if final_expanded else NUMERICAL_FEATURES,
        "categorical_features": EXPANDED_CATEGORICAL_FEATURES if final_expanded else CATEGORICAL_FEATURES,
        "preprocessing": {
            "encoder": "OneHotEncoder(handle_unknown='ignore')",
            "pipeline_step": "preprocessor",
            "fit_scope": "all saved training rows only",
        },
        "random_forest_parameters": {
            "n_estimators": int(final_params["classifier__n_estimators"]),
            "max_depth": int(final_params["classifier__max_depth"]),
            "min_samples_leaf": int(final_params.get("classifier__min_samples_leaf", 1)),
            "class_weight": final_params["classifier__class_weight"],
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
        },
        "positive_class": True,
        "decision_threshold": final_threshold,
        "decision_rule": "positive if positive_class_score >= decision_threshold",
        "dataset_reference": str((EXPANDED_DATA_PATH if final_expanded else DATA_PATH).relative_to(PROJECT_ROOT)),
        "split_reference": str(SPLIT_PATH.relative_to(PROJECT_ROOT)),
        "library_versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    report = convert_to_json_dict(raw_report)
    final_config = convert_to_json_dict(raw_final_config)
    CHARTS_PATH.mkdir(parents=True, exist_ok=True)
    save_final_comparison_chart(candidates)
    save_threshold_chart(threshold_rows, float(threshold_summary["selected_threshold"]))
    save_reports(report, final_config)
    return report


if __name__ == "__main__":
    run_final_optimization()
