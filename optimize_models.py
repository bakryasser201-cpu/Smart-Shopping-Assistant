"""Compare the existing Decision Tree with optimized tree-based models."""

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import NotRequired, TypedDict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer

from preprocess_data import build_preprocessor
from train_model import (
    DATA_PATH,
    SPLIT_PATH,
    build_candidate_pipeline,
    create_feature_groups,
    load_processed_data,
    train_selected_pipeline,
    verify_group_separation,
)


PROJECT_ROOT = Path(__file__).parent
REPORTS_PATH = PROJECT_ROOT / "reports"
CHARTS_PATH = PROJECT_ROOT / "charts"
COMPARISON_JSON_PATH = REPORTS_PATH / "model_comparison.json"
COMPARISON_CSV_PATH = REPORTS_PATH / "model_comparison.csv"
BEST_CONFIG_PATH = REPORTS_PATH / "best_model_config.json"
PREVIOUS_EVALUATION_PATH = REPORTS_PATH / "evaluation_results.json"
RANDOM_STATE = 42
N_SPLITS = 3
POSITIVE_CLASS = True
METRIC_NAMES = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "roc_auc",
    "average_precision",
]


Fold = tuple[NDArray[np.intp], NDArray[np.intp]]
Scoring = dict[str, str | Callable[..., float]]
CrossValidationSummary = dict[str, dict[str, float]]


class ModelResult(TypedDict):
    algorithm: str
    cross_validation: CrossValidationSummary
    best_hyperparameters: dict[str, object]
    optimized: bool
    grid_configurations: NotRequired[int]
    reference_only: NotRequired[bool]


class HoldoutResult(TypedDict):
    metrics: dict[str, float]
    confusion_matrix: dict[str, object]
    test_rows: int
    evaluation_type: str


def load_saved_training_data() -> tuple[pd.DataFrame, pd.Series, pd.Index, pd.Index]:
    """Load processed data and the existing train/test indices."""
    features, target = load_processed_data(DATA_PATH)
    split_data = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_indices = pd.Index(split_data["train_indices"])
    test_indices = pd.Index(split_data["test_indices"])
    return features, target, train_indices, test_indices


def validate_saved_indices(
    train_indices: pd.Index,
    test_indices: pd.Index,
    dataset_size: int,
) -> None:
    """Verify that the saved split is valid, disjoint, and complete."""
    expected_indices = set(range(dataset_size))
    train_set = set(train_indices)
    test_set = set(test_indices)
    if len(train_set) != len(train_indices) or len(test_set) != len(test_indices):
        raise ValueError("Saved split indices contain duplicates.")
    if not train_set.issubset(expected_indices) or not test_set.issubset(expected_indices):
        raise ValueError("Saved split indices contain an invalid row index.")
    if train_set.intersection(test_set):
        raise ValueError("Saved train and test indices overlap.")
    if train_set.union(test_set) != expected_indices:
        raise ValueError("Saved train and test indices do not cover the complete dataset.")


def build_group_aware_folds(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    training_groups: pd.Series,
) -> list[Fold]:
    """Create and verify the same three group-aware folds for every model."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    folds: list[Fold] = list(splitter.split(training_features, training_target, training_groups))
    for fold_number, (fold_train, fold_validation) in enumerate(folds, start=1):
        train_group_ids = set(training_groups.iloc[fold_train])
        validation_group_ids = set(training_groups.iloc[fold_validation])
        overlap = train_group_ids.intersection(validation_group_ids)
        if overlap:
            raise AssertionError(f"Fold {fold_number} has overlapping feature groups.")
    print(f"Verified {len(folds)} folds with no feature-group overlap.")
    return folds


def build_random_forest_pipeline() -> Pipeline:
    """Build the Random Forest pipeline with shared preprocessing."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            ),
        ]
    )


def build_gradient_boosting_pipeline() -> Pipeline:
    """Build the Gradient Boosting pipeline with shared preprocessing."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ]
    )


def build_scoring() -> Scoring:
    """Create the common scoring definitions with True as the positive class."""
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, pos_label=POSITIVE_CLASS, zero_division=0),
        "recall": make_scorer(recall_score, pos_label=POSITIVE_CLASS, zero_division=0),
        "f1": make_scorer(f1_score, pos_label=POSITIVE_CLASS, zero_division=0),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }


def summarize_cross_validation(
    cv_results: Mapping[str, NDArray[np.float64] | Sequence[float]],
) -> CrossValidationSummary:
    """Convert cross-validation scores and fit times to JSON-ready summaries."""
    summary: CrossValidationSummary = {}
    for metric in [*METRIC_NAMES, "fit_time"]:
        key = "fit_time" if metric == "fit_time" else f"test_{metric}"
        values = pd.Series(cv_results[key], dtype="float64")
        summary[metric] = {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return summary


def evaluate_with_same_folds(
    pipeline: Pipeline,
    training_features: pd.DataFrame,
    training_target: pd.Series,
    training_groups: pd.Series,
    folds: list[Fold],
    scoring: Scoring,
) -> CrossValidationSummary:
    """Evaluate one fixed pipeline using the shared group-aware folds."""
    cv_results = cross_validate(
        pipeline,
        training_features,
        training_target,
        groups=training_groups,
        cv=folds,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False,
    )
    return summarize_cross_validation(cv_results)


def optimize_with_grid_search(
    pipeline: Pipeline,
    parameter_grid: dict[str, list[object]],
    training_features: pd.DataFrame,
    training_target: pd.Series,
    training_groups: pd.Series,
    folds: list[Fold],
    scoring: Scoring,
) -> tuple[GridSearchCV, CrossValidationSummary]:
    """Run one eight-configuration GridSearchCV using the shared folds."""
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=scoring["f1"],
        refit=True,
        cv=folds,
        n_jobs=1,
        return_train_score=False,
    )
    grid_search.fit(training_features, training_target, groups=training_groups)
    summary = evaluate_with_same_folds(
        grid_search.best_estimator_,
        training_features,
        training_target,
        training_groups,
        folds,
        scoring,
    )
    return grid_search, summary


def evaluate_majority_baseline(
    training_target: pd.Series,
    folds: list[Fold],
) -> CrossValidationSummary:
    """Evaluate a majority-class reference using training labels in each fold."""
    fold_metrics: list[dict[str, float]] = []
    fit_times = []
    for fold_train, fold_validation in folds:
        fold_training_target = training_target.iloc[fold_train]
        fold_validation_target = training_target.iloc[fold_validation]
        majority_class = fold_training_target.mode().iloc[0]
        predictions = pd.Series(majority_class, index=fold_validation_target.index)
        scores = pd.Series(float(majority_class), index=fold_validation_target.index)
        fold_metrics.append(
            {
                "accuracy": float(accuracy_score(fold_validation_target, predictions)),
                "precision": float(precision_score(fold_validation_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
                "recall": float(recall_score(fold_validation_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
                "f1": float(f1_score(fold_validation_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
                "balanced_accuracy": float(balanced_accuracy_score(fold_validation_target, predictions)),
                "roc_auc": float(roc_auc_score(fold_validation_target, scores)),
                "average_precision": float(average_precision_score(fold_validation_target, scores)),
            }
        )
        fit_times.append(0.0)

    summary: CrossValidationSummary = {}
    for metric in METRIC_NAMES:
        values = [fold_metric[metric] for fold_metric in fold_metrics]
        summary[metric] = {
            "mean": float(pd.Series(values).mean()),
            "std": float(pd.Series(values).std(ddof=0)),
        }
    summary["fit_time"] = {"mean": 0.0, "std": 0.0}
    return summary


def get_best_hyperparameters(
    algorithm: str,
    grid_search: GridSearchCV | None,
) -> dict[str, object]:
    """Return the exact selected classifier configuration for one algorithm."""
    if algorithm == "decision_tree":
        return {
            "classifier__max_depth": 5,
            "classifier__random_state": RANDOM_STATE,
            "classifier__class_weight": "balanced",
        }
    if grid_search is None:
        raise ValueError("Grid search results are required for optimized algorithms.")
    return {str(key): value for key, value in grid_search.best_params_.items()}


def select_best_algorithm(results: dict[str, ModelResult]) -> str:
    """Select the algorithm with the highest mean cross-validation F1-score."""
    return max(
        results,
        key=lambda algorithm: float(results[algorithm]["cross_validation"]["f1"]["mean"]),
    )


def refit_winning_pipeline(
    algorithm: str,
    features: pd.DataFrame,
    target: pd.Series,
    train_indices: pd.Index,
    best_params: dict[str, object],
) -> Pipeline:
    """Refit the locked winning configuration on all saved training rows."""
    if algorithm == "decision_tree":
        return train_selected_pipeline(features, target, train_indices, "balanced_tree")

    if algorithm == "random_forest":
        pipeline = build_random_forest_pipeline()
    elif algorithm == "gradient_boosting":
        pipeline = build_gradient_boosting_pipeline()
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    pipeline.set_params(**best_params)
    pipeline.fit(features.loc[train_indices], target.loc[train_indices])
    return pipeline


def evaluate_reused_holdout(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    test_indices: pd.Index,
) -> HoldoutResult:
    """Evaluate the locked winner once on the previously held-out test rows."""
    test_features = features.loc[test_indices]
    test_target = target.loc[test_indices]
    predictions = pd.Series(pipeline.predict(test_features), index=test_indices)
    classifier = pipeline.named_steps["classifier"]
    positive_position = list(classifier.classes_).index(POSITIVE_CLASS)
    scores = pd.Series(
        pipeline.predict_proba(test_features)[:, positive_position],
        index=test_indices,
    )
    matrix = confusion_matrix(test_target, predictions, labels=[False, True])
    return {
        "metrics": {
            "accuracy": float(accuracy_score(test_target, predictions)),
            "precision": float(precision_score(test_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
            "recall": float(recall_score(test_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
            "f1": float(f1_score(test_target, predictions, pos_label=POSITIVE_CLASS, zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(test_target, predictions)),
            "roc_auc": float(roc_auc_score(test_target, scores)),
            "average_precision": float(average_precision_score(test_target, scores)),
        },
        "confusion_matrix": {
            "labels": [False, True],
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
            "TN": int(matrix[0, 0]),
            "FP": int(matrix[0, 1]),
            "FN": int(matrix[1, 0]),
            "TP": int(matrix[1, 1]),
        },
        "test_rows": int(len(test_indices)),
        "evaluation_type": "reused held-out evaluation after model selection",
    }


def load_previous_holdout_results() -> dict[str, object]:
    """Load the original Decision Tree held-out results for comparison only."""
    previous_report = json.loads(PREVIOUS_EVALUATION_PATH.read_text(encoding="utf-8"))
    return {
        "metrics": previous_report["final_test_metrics"],
        "confusion_matrix": previous_report["confusion_matrix"],
        "evaluation_type": "previous Decision Tree held-out evaluation",
    }


def save_model_comparison_chart(results: dict[str, ModelResult]) -> None:
    """Save a chart comparing cross-validation mean scores for all references."""
    rows = []
    metric_labels = {
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1-score",
        "balanced_accuracy": "Balanced accuracy",
        "roc_auc": "ROC-AUC",
        "average_precision": "Average precision",
    }
    for algorithm, result in results.items():
        for metric in METRIC_NAMES:
            rows.append(
                {
                    "Algorithm": algorithm,
                    "Metric": metric_labels[metric],
                    "Mean score": result["cross_validation"][metric]["mean"],
                }
            )
    chart_data = pd.DataFrame(rows)
    plt.figure(figsize=(13, 6))
    sns.barplot(data=chart_data, x="Metric", y="Mean score", hue="Algorithm")
    plt.title("Model Comparison Using Group-Aware Cross-Validation")
    plt.xlabel("Metric")
    plt.ylabel("Cross-validation mean score")
    plt.ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.legend(title="Algorithm")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "model_comparison.png", dpi=150)
    plt.close()


def save_reports(
    results: dict[str, ModelResult],
    baseline: ModelResult,
    selected_algorithm: str,
    selected_config: dict[str, object],
    reused_holdout: HoldoutResult,
    previous_holdout: dict[str, object],
    train_rows: int,
    test_rows: int,
) -> None:
    """Save JSON and CSV reports without serializing the trained model."""
    REPORTS_PATH.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": {
            "path": str(DATA_PATH.relative_to(PROJECT_ROOT)),
            "training_rows": train_rows,
            "held_out_test_rows": test_rows,
            "selected_feature_count": 9,
        },
        "cross_validation_protocol": {
            "method": "StratifiedGroupKFold",
            "n_splits": N_SPLITS,
            "shuffle": True,
            "random_state": RANDOM_STATE,
            "primary_scoring": "purchasing-class F1-score",
            "positive_class": True,
            "same_folds_for_all_algorithms": True,
        },
        "models": results,
        "majority_baseline": baseline,
        "selected_model": {
            "algorithm": selected_algorithm,
            "best_hyperparameters": selected_config,
            "preprocessing": "build_preprocessor() inside sklearn Pipeline",
        },
        "secondary_reused_holdout_evaluation": reused_holdout,
        "previous_decision_tree_holdout_evaluation": previous_holdout,
        "limitations": [
            "Cross-validation results use only the saved training partition; they must not be directly compared with held-out test metrics.",
            "The reused held-out evaluation was performed after locking the winner and was not used to change the model.",
            "Genuinely independent evaluation requires new unseen data.",
            "The dataset supports session-level predictions and does not prove real-time performance for a specific company.",
            "No SMOTE, oversampling, undersampling, voting ensemble, or stacking was used.",
            "The model was not permanently serialized; model saving is reserved for Step 06.",
        ],
    }
    COMPARISON_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    rows = []
    all_results = {**results, "majority_baseline": baseline}
    for algorithm, result in all_results.items():
        row = {"algorithm": algorithm, "selected": algorithm == selected_algorithm}
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = result["cross_validation"][metric]["mean"]
            row[f"{metric}_std"] = result["cross_validation"][metric]["std"]
        row["mean_fit_time"] = result["cross_validation"]["fit_time"]["mean"]
        row["hyperparameters"] = json.dumps(result.get("best_hyperparameters", {}), sort_keys=True)
        rows.append(row)
    pd.DataFrame(rows).to_csv(COMPARISON_CSV_PATH, index=False)

    best_config = {
        "selected_algorithm": selected_algorithm,
        "best_hyperparameters": selected_config,
        "preprocessing": {
            "function": "build_preprocessor",
            "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
            "fit_scope": "complete saved training partition after model selection",
        },
        "recreate_without_grid_search": True,
    }
    BEST_CONFIG_PATH.write_text(json.dumps(best_config, indent=2), encoding="utf-8")
    print(f"Saved model comparison reports to: {REPORTS_PATH}")


def run_optimization() -> dict[str, object]:
    """Run fair model comparison, select the winner, and save all Step 05.1 outputs."""
    features, target, train_indices, test_indices = load_saved_training_data()
    validate_saved_indices(train_indices, test_indices, len(features))
    verify_group_separation(train_indices, test_indices, create_feature_groups(features))

    training_features = features.loc[train_indices].reset_index(drop=True)
    training_target = target.loc[train_indices].reset_index(drop=True)
    training_groups = create_feature_groups(training_features)
    folds = build_group_aware_folds(training_features, training_target, training_groups)
    scoring = build_scoring()

    results: dict[str, ModelResult] = {}
    decision_tree_results = evaluate_with_same_folds(
        build_candidate_pipeline("balanced"),
        training_features,
        training_target,
        training_groups,
        folds,
        scoring,
    )
    results["decision_tree"] = {
        "algorithm": "DecisionTreeClassifier",
        "cross_validation": decision_tree_results,
        "best_hyperparameters": get_best_hyperparameters("decision_tree", None),
        "optimized": False,
    }

    random_forest_grid, random_forest_results = optimize_with_grid_search(
        build_random_forest_pipeline(),
        {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10],
            "classifier__class_weight": [None, "balanced"],
        },
        training_features,
        training_target,
        training_groups,
        folds,
        scoring,
    )
    results["random_forest"] = {
        "algorithm": "RandomForestClassifier",
        "cross_validation": random_forest_results,
        "best_hyperparameters": get_best_hyperparameters("random_forest", random_forest_grid),
        "optimized": True,
        "grid_configurations": 8,
    }

    gradient_boosting_grid, gradient_boosting_results = optimize_with_grid_search(
        build_gradient_boosting_pipeline(),
        {
            "classifier__n_estimators": [100, 150],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [2, 3],
        },
        training_features,
        training_target,
        training_groups,
        folds,
        scoring,
    )
    results["gradient_boosting"] = {
        "algorithm": "GradientBoostingClassifier",
        "cross_validation": gradient_boosting_results,
        "best_hyperparameters": get_best_hyperparameters("gradient_boosting", gradient_boosting_grid),
        "optimized": True,
        "grid_configurations": 8,
    }

    baseline: ModelResult = {
        "algorithm": "Majority-class baseline",
        "cross_validation": evaluate_majority_baseline(training_target, folds),
        "best_hyperparameters": {},
        "optimized": False,
        "reference_only": True,
    }
    selected_algorithm = select_best_algorithm(results)
    selected_config = results[selected_algorithm]["best_hyperparameters"]
    winning_pipeline = refit_winning_pipeline(
        selected_algorithm,
        features,
        target,
        train_indices,
        selected_config,
    )
    smoke_features = features.loc[train_indices].iloc[[0]]
    smoke_prediction = winning_pipeline.predict(smoke_features)[0]
    print(f"Selected algorithm: {selected_algorithm}")
    print(f"Selected configuration: {selected_config}")
    print(f"Training-example smoke test prediction: {smoke_prediction}")

    reused_holdout = evaluate_reused_holdout(winning_pipeline, features, target, test_indices)
    previous_holdout = load_previous_holdout_results()
    save_model_comparison_chart({**results, "majority_baseline": baseline})
    save_reports(
        results,
        baseline,
        selected_algorithm,
        selected_config,
        reused_holdout,
        previous_holdout,
        len(train_indices),
        len(test_indices),
    )

    print("\nCross-validation mean F1-scores:")
    for algorithm, result in results.items():
        print(f"{algorithm}: {result['cross_validation']['f1']['mean']:.4f}")
    print("\nReused-holdout evaluation for the locked winner:")
    for metric, value in reused_holdout["metrics"].items():
        print(f"{metric}: {value:.4f}")
    return {
        "selected_algorithm": selected_algorithm,
        "results": results,
        "majority_baseline": baseline,
        "reused_holdout_evaluation": reused_holdout,
    }


if __name__ == "__main__":
    run_optimization()
