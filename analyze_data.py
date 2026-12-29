"""Create descriptive exploratory charts for the online shopping dataset."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "data" / "processed_data.csv"
CHARTS_PATH = PROJECT_ROOT / "charts"

NUMERICAL_FEATURES = [
    "Administrative",
    "Informational",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "Weekend",
]
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_processed_data(file_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the cleaned selected data for descriptive analysis."""
    return pd.read_csv(file_path)


def save_purchase_distribution(data: pd.DataFrame) -> None:
    """Save counts of purchased and non-purchased sessions."""
    counts = data["Revenue"].map({False: "No purchase", True: "Purchase"}).value_counts()
    counts = counts.reindex(["No purchase", "Purchase"])
    counts.plot(kind="bar", color=["#4C72B0", "#DD8452"])
    plt.title("Purchase Distribution")
    plt.xlabel("Session outcome")
    plt.ylabel("Number of sessions")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "purchase_distribution.png", dpi=150)
    plt.close()


def save_correlation_heatmap(data: pd.DataFrame) -> None:
    """Save a heatmap of correlations among numerical candidate features."""
    correlation = data[NUMERICAL_FEATURES].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(correlation, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap of Numerical Features")
    plt.xlabel("Numerical feature")
    plt.ylabel("Numerical feature")
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "numerical_feature_correlation_heatmap.png", dpi=150)
    plt.close()


def save_purchase_rate_by_visitor_type(data: pd.DataFrame) -> None:
    """Save the purchased-session rate for each visitor type."""
    rates = data.groupby("VisitorType", sort=True)["Revenue"].mean().mul(100)
    rates.plot(kind="bar", color="#55A868")
    plt.title("Purchase Rate by Visitor Type")
    plt.xlabel("Visitor type")
    plt.ylabel("Purchase rate (%)")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "purchase_rate_by_visitor_type.png", dpi=150)
    plt.close()


def save_monthly_purchase_rate(data: pd.DataFrame) -> None:
    """Save the purchased-session rate for each month."""
    rates = data.groupby("Month", sort=False)["Revenue"].mean().mul(100)
    rates = rates.reindex([month for month in MONTH_ORDER if month in rates.index])
    rates.plot(kind="bar", color="#C44E52")
    plt.title("Monthly Purchase Rate")
    plt.xlabel("Month")
    plt.ylabel("Purchase rate (%)")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(CHARTS_PATH / "monthly_purchase_rate.png", dpi=150)
    plt.close()


def print_descriptive_results(data: pd.DataFrame) -> None:
    """Print actual class counts and group purchase rates."""
    purchase_counts = data["Revenue"].value_counts().reindex([False, True])
    print("Class distribution:")
    for purchased, count in purchase_counts.items():
        label = "Purchase" if purchased else "No purchase"
        print(f"{label}: {int(count):,} sessions ({count / len(data):.2%})")
    print("\nPurchase rate by visitor type (%):")
    print(data.groupby("VisitorType")["Revenue"].mean().mul(100).round(2).to_string())
    print("\nMonthly purchase rate (%):")
    print(data.groupby("Month", sort=False)["Revenue"].mean().mul(100).round(2).to_string())


def analyze_data() -> None:
    """Run the descriptive EDA workflow and save all requested charts."""
    data = load_processed_data()
    CHARTS_PATH.mkdir(parents=True, exist_ok=True)
    print_descriptive_results(data)
    save_purchase_distribution(data)
    save_correlation_heatmap(data)
    save_purchase_rate_by_visitor_type(data)
    save_monthly_purchase_rate(data)
    print(f"Saved charts to: {CHARTS_PATH}")


if __name__ == "__main__":
    analyze_data()
