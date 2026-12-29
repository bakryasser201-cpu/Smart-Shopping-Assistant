"""Train and compare two group-aware Decision Tree candidates."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from preprocess_data import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    build_preprocessor,
)


PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "data" / "processed_data.csv"
SPLIT_PATH = PROJECT_ROOT / "data" / "split_indices.json"
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
RANDOM_STATE = 42
N_SPLITS = 5


def load_processed_data(file_path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the processed data and separate feature columns from the target."""
    data = pd.read_csv(file_path)
    return data[FEATURE_COLUMNS].copy(), data[TARGET_COLUMN].copy()


def create_feature_groups(features: pd.DataFrame) -> pd.Series:
    """Assign one group id to rows with identical values across all features."""
    return features.groupby(FEATURE_COLUMNS, sort=False, dropna=False).ngroup()


def create_grouped_split(
    features: pd.DataFrame,
    target: pd.Series,
    groups: pd.Series,
) -> tuple[pd.Index, pd.Index]:
    """Create the approximately 80/20 stratified group-aware train/test split."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_positions, test_positions = next(splitter.split(features, target, groups))
    return features.index[train_positions], features.index[test_positions]


def verify_group_separation(
    train_indices: pd.Index,
    test_indices: pd.Index,
    groups: pd.Series,
) -> None:
    """Verify that no identical feature group occurs in both partitions."""
    train_groups = set(groups.loc[train_indices])
    test_groups = set(groups.loc[test_indices])
    overlap = train_groups.intersection(test_groups)
    if overlap:
        raise AssertionError(f"Feature groups overlap between train and test: {overlap}")
    print(f"Verified no feature-group overlap; groups in both sets: {len(overlap)}")


def save_split_indices(
    train_indices: pd.Index,
    test_indices: pd.Index,
    output_path: Path = SPLIT_PATH,
) -> None:
    """Save the final train and held-out test row indices as JSON."""
    split_data = {
        "random_state": RANDOM_STATE,
        "n_splits": N_SPLITS,
        "train_indices": train_indices.tolist(),
        "test_indices": test_indices.tolist(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(split_data, indent=2), encoding="utf-8")
    print(f"Saved reproducible split indices to: {output_path}")


def print_class_distribution(label: str, target: pd.Series) -> None:
    """Print class counts and percentages for a target subset."""
    counts = target.value_counts().reindex([False, True], fill_value=0)
    print(f"{label} class distribution:")
    for purchased, count in counts.items():
        outcome = "Purchase" if purchased else "No purchase"
        print(f"  {outcome}: {int(count):,} ({count / len(target):.2%})")


def create_validation_split(
    training_features: pd.DataFrame,
    training_target: pd.Series,
    training_groups: pd.Series,
) -> tuple[pd.Index, pd.Index]:
    """Create a group-aware approximately 80/20 validation split inside training data."""
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    train_positions, validation_positions = next(
        splitter.split(training_features, training_target, training_groups)
    )
    return (
        training_features.index[train_positions],
        training_features.index[validation_positions],
    )


def build_candidate_pipeline(class_weight: str | None) -> Pipeline:
    """Build one preprocessing plus Decision Tree pipeline candidate."""
    classifier = DecisionTreeClassifier(
        max_depth=5,
        random_state=RANDOM_STATE,
        class_weight=class_weight,
    )
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def evaluate_candidate(
    pipeline: Pipeline,
    training_features: pd.DataFrame,
    training_target: pd.Series,
    validation_features: pd.DataFrame,
    validation_target: pd.Series,
) -> dict[str, float]:
    """Fit a candidate on the training subset and score it on validation data."""
    pipeline.fit(training_features, training_target)
    predictions = pipeline.predict(validation_features)
    return {
    "accuracy": float(accuracy_score(validation_target, predictions)),
    "precision": float(precision_score(validation_target, predictions, zero_division=0)),
    "recall": float(recall_score(validation_target, predictions, zero_division=0)),
    "f1": float(f1_score(validation_target, predictions, zero_division=0)),
}


def evaluate_majority_baseline(
    training_target: pd.Series,
    validation_target: pd.Series,
) -> dict[str, float]:
    """Evaluate a baseline that always predicts the majority training class."""
    majority_class = training_target.mode().iloc[0]
    predictions = pd.Series(majority_class, index=validation_target.index)
    return {
    "accuracy": float(accuracy_score(validation_target, predictions)),
    "precision": float(precision_score(validation_target, predictions, zero_division=0)),
    "recall": float(recall_score(validation_target, predictions, zero_division=0)),
    "f1": float(f1_score(validation_target, predictions, zero_division=0)),
}


def select_best_candidate(results: dict[str, dict[str, float]]) -> str:
    """Select the candidate with the best purchasing-class F1-score."""
    return max(
        results,
        key=lambda name: (results[name]["f1"], results[name]["recall"], results[name]["accuracy"]),
    )


def format_metrics(metrics: dict[str, float]) -> str:
    """Format evaluation metrics for readable console output."""
    return (
        f"accuracy={metrics['accuracy']:.4f}, "
        f"precision={metrics['precision']:.4f}, "
        f"recall={metrics['recall']:.4f}, "
        f"f1={metrics['f1']:.4f}"
    )


def train_selected_pipeline(
    features: pd.DataFrame,
    target: pd.Series,
    train_indices: pd.Index,
    selected_name: str,
) -> Pipeline:
    """Refit the selected candidate on the complete final training partition."""
    class_weight = "balanced" if selected_name == "balanced_tree" else None
    selected_pipeline = build_candidate_pipeline(class_weight)
    selected_pipeline.fit(features.loc[train_indices], target.loc[train_indices])
    return selected_pipeline


def run_training() -> Pipeline:
    """Run Step 04 splitting, validation comparison, and final training refit."""
    features, target = load_processed_data()
    groups = create_feature_groups(features)
    print(f"Dataset shape: {features.shape[0]:,} rows and {features.shape[1]} features")
    print(f"Unique feature groups: {groups.nunique():,}")

    train_indices, test_indices = create_grouped_split(features, target, groups)
    verify_group_separation(train_indices, test_indices, groups)
    save_split_indices(train_indices, test_indices)
    print(f"Training rows: {len(train_indices):,}; held-out test rows: {len(test_indices):,}")
    print_class_distribution("Training", target.loc[train_indices])
    print_class_distribution("Held-out test", target.loc[test_indices])

    validation_train_indices, validation_indices = create_validation_split(
        features.loc[train_indices],
        target.loc[train_indices],
        groups.loc[train_indices],
    )
    print(f"Validation-training rows: {len(validation_train_indices):,}; validation rows: {len(validation_indices):,}")
    print_class_distribution("Validation-training", target.loc[validation_train_indices])
    print_class_distribution("Validation", target.loc[validation_indices])

    validation_results = {
        "unweighted_tree": evaluate_candidate(
            build_candidate_pipeline(None),
            features.loc[validation_train_indices],
            target.loc[validation_train_indices],
            features.loc[validation_indices],
            target.loc[validation_indices],
        ),
        "balanced_tree": evaluate_candidate(
            build_candidate_pipeline("balanced"),
            features.loc[validation_train_indices],
            target.loc[validation_train_indices],
            features.loc[validation_indices],
            target.loc[validation_indices],
        ),
    }
    baseline_metrics = evaluate_majority_baseline(
        target.loc[validation_train_indices], target.loc[validation_indices]
    )
    print("\nValidation results for the purchasing class:")
    print(f"Majority baseline: {format_metrics(baseline_metrics)}")
    for name, metrics in validation_results.items():
        print(f"{name}: {format_metrics(metrics)}")

    selected_name = select_best_candidate(validation_results)
    selected_pipeline = train_selected_pipeline(features, target, train_indices, selected_name)
    print(f"Selected model: {selected_name} (max_depth=5, random_state=42)")
    print("Final held-out test set was not evaluated.")

    smoke_features = features.loc[train_indices].iloc[[0]]
    smoke_prediction = selected_pipeline.predict(smoke_features)[0]
    print(f"Training-example smoke test: predicted={smoke_prediction}; actual={target.loc[smoke_features.index[0]]}")
    return selected_pipeline


if __name__ == "__main__":
    run_training()
