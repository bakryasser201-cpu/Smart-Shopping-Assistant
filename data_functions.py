"""Reusable historical dataset statistics and model-report functions."""

import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).parent
DATA_PATH = PROJECT_ROOT / "data" / "online_shoppers_intention.csv"
FINAL_RESULTS_PATH = PROJECT_ROOT / "reports" / "final_optimization_results.json"
TARGET_COLUMN = "Revenue"
MONTH_ORDER = ("Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def load_dataset() -> pd.DataFrame:
    """Load the original historical UCI session dataset without changing it."""
    return pd.read_csv(DATA_PATH)


def _purchase_counts(data: pd.DataFrame) -> dict[str, int | float]:
    total = int(len(data))
    purchases = int(data[TARGET_COLUMN].sum())
    return {
        "total_sessions": total,
        "purchase_sessions": purchases,
        "no_purchase_sessions": total - purchases,
        "purchase_rate": float(purchases / total) if total else 0.0,
    }


def get_purchase_statistics() -> dict[str, int | float]:
    """Calculate overall purchase counts and rate from the historical dataset."""
    return _purchase_counts(load_dataset())


def get_visitor_statistics() -> list[dict[str, int | float | str]]:
    """Calculate purchase statistics grouped by VisitorType."""
    data = load_dataset()
    rows: list[dict[str, int | float | str]] = []
    for visitor_type, group in data.groupby("VisitorType", sort=True):
        rows.append({"visitor_type": str(visitor_type), **_purchase_counts(group)})
    return rows


def get_monthly_statistics() -> list[dict[str, int | float | str]]:
    """Calculate monthly statistics in the dataset's calendar order."""
    data = load_dataset()
    grouped = data.groupby("Month", sort=False)
    rows: list[dict[str, int | float | str]] = []
    for month in MONTH_ORDER:
        if month in grouped.groups:
            rows.append({"month": month, **_purchase_counts(grouped.get_group(month))})
    return rows


def get_model_performance() -> dict[str, object]:
    """Read the final model's development CV metrics with their protocol label."""
    report = json.loads(FINAL_RESULTS_PATH.read_text(encoding="utf-8"))
    selected = report["best_expanded_feature_configuration"]
    return {
        "model": "RandomForestClassifier with expanded 13-feature configuration",
        "evaluation_protocol": "saved-training-partition development cross-validation",
        "metrics": selected["cross_validation"],
        "independent_held_out_test_evaluated_here": False,
    }
