"""Evaluate the selected Decision Tree on the untouched held-out test set."""

import json
from collections.abc import Mapping
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from train_model import (
    DATA_PATH,
    SPLIT_PATH,
    create_feature_groups,
    load_processed_data,
    train_selected_pipeline,
    verify_group_separation,
)


PROJECT_ROOT = Path(__file__).parent
CHARTS_PATH = PROJECT_ROOT / "charts"
REPORTS_PATH = PROJECT_ROOT / "reports"
REPORT_PATH = REPORTS_PATH / "evaluation_results.json"
POSITIVE_CLASS = True
SPLIT_LABELS = [False, True]
PREVIOUS_VALIDATION_METRICS = {
    "accuracy": 0.5869,
    "precision": 0.2498,
    "recall": 0.8301,
    "f1": 0.3840,
}


def load_saved_split(split_path: Path = SPLIT_PATH) -> tuple[pd.Index, pd.Index]:
    """Load the saved train and test row indices without regenerating them."""
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    return pd.Index(split_data["train_indices"]), pd.Index(split_data["test_indices"])


def validate_saved_split(
    train_indices: pd.Index,
    test_indices: pd.Index,
    dataset_size: int,
) -> None:
    """Verify that saved indices are valid, disjoint, and complete."""
    expected_indices = set(range(dataset_size))
    train_set = set(train_indices)
    test_set = set(test_indices)
    if len(train_set) != len(train_indices) or len(test_set) != len(test_indices):
        raise ValueError("The saved split contains duplicate row indices.")
    if not train_set.issubset(expected_indices) or not test_set.issubset(expected_indices):
        raise ValueError("The saved split contains an invalid row index.")
    if train_set.intersection(test_set):
        raise ValueError("The saved train and test indices overlap.")
    if train_set.union(test_set) != expected_indices:
        raise ValueError("The saved train and test indices do not cover the dataset.")
    print("Verified saved indices are valid, disjoint, and cover the complete dataset.")


def verify_saved_feature_groups(
    features: pd.DataFrame,
    train_indices: pd.Index,
    test_indices: pd.Index,
) -> None:
    """Verify that identical feature groups do not cross the saved split."""
    groups = create_feature_groups(features)
    verify_group_separation(train_indices, test_indices, groups)


def calculate_metrics(
    actual: pd.Series,
    predictions: pd.Series,
    positive_scores: pd.Series,
) -> dict[str, float]:
    """Calculate the requested binary classification metrics as Python floats."""
    return {
        "accuracy": float(accuracy_score(actual, predictions)),
        "precision": float(precision_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "recall": float(recall_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "f1": float(f1_score(actual, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predictions)),
        "roc_auc": float(roc_auc_score(actual, positive_scores)),
        "average_precision": float(average_precision_score(actual, positive_scores)),
    }


def calculate_confusion_counts(
    actual: pd.Series,
    predictions: pd.Series,
) -> dict[str, object]:
    """Calculate the labeled confusion matrix and TN, FP, FN, and TP counts."""
    matrix = confusion_matrix(actual, predictions, labels=SPLIT_LABELS)
    return {
        "labels": [False, True],
        "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        "TN": int(matrix[0, 0]),
        "FP": int(matrix[0, 1]),
        "FN": int(matrix[1, 0]),
        "TP": int(matrix[1, 1]),
    }


def calculate_class_counts(target: pd.Series) -> dict[str, int]:
    """Return actual no-purchase and purchase counts as JSON-ready integers."""
    counts = target.value_counts().reindex(SPLIT_LABELS, fill_value=0)
    return {"False": int(counts[False]), "True": int(counts[True])}


def calculate_classification_report(
    actual: pd.Series,
    predictions: pd.Series,
) -> dict[str, object]:
    """Create a classification report with explicit no-purchase and purchase labels."""
    raw_report = classification_report(
        actual,
        predictions,
        labels=SPLIT_LABELS,
        target_names=["No purchase", "Purchase"],
        output_dict=True,
        zero_division=0,
    )
    if not isinstance(raw_report, Mapping):
        raise TypeError("classification_report did not return a mapping.")

    report: dict[str, object] = {}
    for label, raw_metrics in raw_report.items():
        if not isinstance(label, str):
            raise TypeError("classification_report returned a non-string label.")
        if isinstance(raw_metrics, Mapping):
            metrics: dict[str, int | float] = {}
            for metric, raw_value in raw_metrics.items():
                if not isinstance(metric, str):
                    raise TypeError("classification_report returned a non-string metric.")
                numeric_value = _python_number(raw_value, f"classification_report[{label}][{metric}]")
                metrics[metric] = int(numeric_value) if metric == "support" else float(numeric_value)
            report[label] = metrics
        else:
            report[label] = float(_python_number(raw_metrics, f"classification_report[{label}]"))
    return report


def _python_number(value: object, name: str) -> float:
    """Convert a Python or NumPy numeric scalar to a checked Python float."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be numeric, not bool.")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, np.integer):
        return float(int(value))
    if isinstance(value, np.floating):
        return float(value)
    raise TypeError(f"{name} must be numeric.")


def get_positive_class_scores(
    pipeline: Pipeline,
    features: pd.DataFrame,
) -> pd.Series:
    """Get positive-class probabilities using the fitted classifier class order."""
    classifier = pipeline.named_steps["classifier"]
    positive_position = list(classifier.classes_).index(POSITIVE_CLASS)
    probabilities = pipeline.predict_proba(features)[:, positive_position]
    scores = [float(score) for score in probabilities]
    return pd.Series(scores, index=features.index, dtype="float64")


def save_confusion_matrix_chart(confusion_counts: dict[str, object]) -> None:
    """Save a labeled heatmap of the final test confusion matrix."""
    raw_matrix = confusion_counts.get("matrix")
    if not isinstance(raw_matrix, list) or not all(isinstance(row, list) for row in raw_matrix):
        raise TypeError("The confusion matrix must be a list of rows.")
    matrix: list[list[int]] = []
    for row in raw_matrix:
        if not all(isinstance(value, int) and not isinstance(value, bool) for value in row):
            raise TypeError("The confusion matrix must contain integer counts.")
        matrix.append(list(row))
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        pd.DataFrame(matrix),
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No purchase", "Purchase"],
        yticklabels=["No purchase", "Purchase"],
    )
    plt.title("Confusion Matrix - Held-Out Test Set")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "confusion_matrix.png", dpi=150)
    plt.close()


def save_evaluation_metrics_chart(metrics: dict[str, float]) -> None:
    """Save a bar chart of the final test metrics."""
    metric_labels = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "Balanced accuracy",
        "ROC-AUC",
        "Average precision",
    ]
    metric_keys = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "roc_auc",
        "average_precision",
    ]
    values = [metrics[key] for key in metric_keys]
    plt.figure(figsize=(10, 5))
    bars = plt.bar(metric_labels, values, color="#4C72B0")
    plt.title("Final Test Evaluation Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=35, ha="right")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "evaluation_metrics.png", dpi=150)
    plt.close()


def save_roc_curve_chart(actual: pd.Series, positive_scores: pd.Series) -> None:
    """Save the final test ROC curve with a random-classifier reference line."""
    false_positive_rate, true_positive_rate, _ = roc_curve(
        actual,
        positive_scores,
        pos_label=POSITIVE_CLASS,
    )
    auc_score = roc_auc_score(actual, positive_scores)
    plt.figure(figsize=(6, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"Decision Tree (AUC = {auc_score:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Random classifier")
    plt.title("ROC Curve - Held-Out Test Set")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "roc_curve.png", dpi=150)
    plt.close()


def save_feature_importance_chart(pipeline: Pipeline) -> None:
    """Save feature importances matched to the fitted transformed feature names."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_
    if len(feature_names) != len(importances):
        raise ValueError("Transformed feature names and feature importances have different lengths.")

    feature_name_values = [str(name) for name in feature_names]
    importance_values = [float(value) for value in importances]
    importance_data = pd.DataFrame(
        {"feature": feature_name_values, "importance": importance_values}
    ).sort_values("importance", ascending=True)
    plt.figure(figsize=(10, 8))
    plt.barh(importance_data["feature"], importance_data["importance"], color="#55A868")
    plt.title("Decision Tree Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Transformed feature")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "feature_importance.png", dpi=150)
    plt.close()


def convert_to_jsonable(value: object) -> object:
    """Convert nested NumPy or Pandas scalar values to JSON-compatible values."""
    if isinstance(value, Mapping):
        return {str(key): convert_to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [convert_to_jsonable(item) for item in value]
    if value is pd.NA:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def save_evaluation_report(report: dict[str, object], report_path: Path = REPORT_PATH) -> None:
    """Save all evaluation results and limitations as formatted JSON."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    json_ready_report = convert_to_jsonable(report)
    report_path.write_text(json.dumps(json_ready_report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to: {report_path}")


def evaluate_model() -> dict[str, object]:
    """Rebuild the selected model, evaluate the held-out test set, and save outputs."""
    features, target = load_processed_data(DATA_PATH)
    train_indices, test_indices = load_saved_split()
    validate_saved_split(train_indices, test_indices, len(features))
    verify_saved_feature_groups(features, train_indices, test_indices)

    selected_pipeline = train_selected_pipeline(
        features,
        target,
        train_indices,
        selected_name="balanced_tree",
    )
    test_features = features.loc[test_indices]
    test_target = target.loc[test_indices]
    predictions = pd.Series(selected_pipeline.predict(test_features), index=test_indices)
    positive_scores = get_positive_class_scores(selected_pipeline, test_features)
    final_metrics = calculate_metrics(test_target, predictions, positive_scores)
    confusion_counts = calculate_confusion_counts(test_target, predictions)
    test_classification_report = calculate_classification_report(test_target, predictions)

    majority_class = target.loc[train_indices].mode().iloc[0]
    baseline_predictions = pd.Series(majority_class, index=test_indices)
    baseline_scores = pd.Series(float(majority_class), index=test_indices)
    baseline_metrics = calculate_metrics(test_target, baseline_predictions, baseline_scores)

    CHARTS_PATH.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_chart(confusion_counts)
    save_evaluation_metrics_chart(final_metrics)
    save_roc_curve_chart(test_target, positive_scores)
    save_feature_importance_chart(selected_pipeline)

    report = {
        "dataset": {
            "path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
            "total_rows": int(len(features)),
            "selected_feature_count": int(features.shape[1]),
        },
        "split": {
            "train_rows": int(len(train_indices)),
            "test_rows": int(len(test_indices)),
            "feature_group_overlap": 0,
            "split_indices_path": str(SPLIT_PATH.relative_to(PROJECT_ROOT)),
        },
        "selected_model": {
            "name": "balanced_tree",
            "classifier": {
                "type": "DecisionTreeClassifier",
                "max_depth": 5,
                "random_state": 42,
                "class_weight": "balanced",
            },
            "preprocessing": "ColumnTransformer with OneHotEncoder(handle_unknown='ignore')",
        },
        "positive_class": {"value": True, "meaning": "purchasing session"},
        "final_test_metrics": final_metrics,
        "majority_baseline_metrics": baseline_metrics,
        "confusion_matrix": confusion_counts,
        "test_class_counts": calculate_class_counts(test_target),
        "classification_report": test_classification_report,
        "previous_validation_metrics": PREVIOUS_VALIDATION_METRICS,
        "limitations": [
            "The held-out test set was evaluated once after model selection.",
            "predict_proba scores are not claimed to be calibrated real-world purchase probabilities, especially with class weighting.",
            "Feature importance describes model usage and does not establish causation.",
            "The dataset supports session-level evaluation, not verified real-time performance for a specific company.",
            "No permanent model serialization was created; that is reserved for Step 06.",
        ],
    }
    save_evaluation_report(report)

    print("\nFinal held-out test metrics:")
    for metric, value in final_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nMajority baseline test metrics:")
    for metric, value in baseline_metrics.items():
        print(f"{metric}: {value:.4f}")
    print("\nClassification report:")
    print(classification_report(test_target, predictions, labels=SPLIT_LABELS, target_names=["No purchase", "Purchase"], zero_division=0))
    print(f"Confusion counts: TN={confusion_counts['TN']}, FP={confusion_counts['FP']}, FN={confusion_counts['FN']}, TP={confusion_counts['TP']}")
    return report


if __name__ == "__main__":
    evaluate_model()
