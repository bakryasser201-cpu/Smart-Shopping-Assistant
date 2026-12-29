"""Prepare the online shopping dataset for the later model-training step."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "online_shoppers_intention.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed_data.csv"

SELECTED_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "VisitorType",
    "Weekend",
    "Month",
]
TARGET_COLUMN = "Revenue"
NUMERICAL_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "Weekend",
]
CATEGORICAL_FEATURES = ["VisitorType", "Month"]


def load_dataset(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original CSV without changing it on disk."""
    return pd.read_csv(file_path)


def validate_dataset_structure(data: pd.DataFrame) -> None:
    """Check the expected columns, missing values, and target data type."""
    expected_columns = set(SELECTED_FEATURES + [TARGET_COLUMN, "PageValues"])
    missing_expected = expected_columns.difference(data.columns)
    if missing_expected:
        raise ValueError(f"Missing expected columns: {sorted(missing_expected)}")

    if data.isna().any().any():
        raise ValueError("The dataset contains missing values.")

    if data[TARGET_COLUMN].dtype != "bool":
        raise TypeError("Revenue must be a boolean target column.")

    if set(data[TARGET_COLUMN].unique()) != {True, False}:
        raise ValueError("Revenue must contain both True and False values only.")


def analyze_duplicates(data: pd.DataFrame) -> int:
    """Report exact duplicate rows and return the number of duplicate rows."""
    duplicate_count = int(data.duplicated().sum())
    print(f"Duplicate rows excluding first occurrences: {duplicate_count:,}")
    print(
        "Duplicate decision: retain exact duplicates because each row represents a "
        "session and there is no evidence that identical sessions are data errors."
    )
    print(f"Rows retained: {len(data):,}; rows removed: 0")
    return duplicate_count


def build_preprocessor() -> ColumnTransformer:
    """Create the reusable encoder for fitting on training data in Step 04."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERICAL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def select_and_clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """Select candidate features, convert boolean inputs, and keep Revenue."""
    processed = data[SELECTED_FEATURES + [TARGET_COLUMN]].copy()
    processed["Weekend"] = processed["Weekend"].astype(int)
    return processed


def preprocess_data(
    input_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Validate, prepare, and save the selected unencoded dataset."""
    data = load_dataset(input_path)
    print(f"Original dataset shape: {data.shape}")
    print("Column data types:")
    print(data.dtypes.to_string())
    print(f"Total missing values: {int(data.isna().sum().sum())}")
    validate_dataset_structure(data)
    analyze_duplicates(data)

    processed = select_and_clean_data(data)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    print(f"Processed dataset shape: {processed.shape}")
    print(f"Saved selected, cleaned, unencoded data to: {output_path}")
    print("PageValues excluded as a precaution against potential target leakage.")
    print("Preprocessor created but not fitted; fitting is reserved for Step 04 training data.")
    return processed


def main() -> None:
    """Run the Step 03 preprocessing workflow."""
    preprocess_data()


if __name__ == "__main__":
    main()
