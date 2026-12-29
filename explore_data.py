from pathlib import Path

import pandas as pd


def explore_data():
    """Load and explore the dataset without modifying it"""
    path = Path(__file__).parent / "data" / "online_shoppers_intention.csv"
    data = pd.read_csv(path)
    print("Dataset shape (rows, columns):", data.shape)
    print("\nFirst five rows:")
    print(data.head().to_string(index=False))
    print("\nColumn names and data types:")
    print(data.dtypes)
    print("\nMissing values per column:")
    print(data.isna().sum())
    print("\nDuplicate rows (excluding first occurrence):", data.duplicated().sum())

    X = data.drop(columns="Revenue")
    y = data["Revenue"]
    print("\nFeatures (X):", ", ".join(X.columns))
    print("Target (y):", y.name)
    print("\nPurchase distribution:")
    for purchased, count in y.value_counts().items():
        print(f"Revenue={purchased}: {count:,} sessions ({count / len(y):.2%})")


if __name__ == "__main__":
    explore_data()
