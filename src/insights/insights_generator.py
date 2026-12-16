"""
Phase 3 - turn raw EDA numbers into human-readable insight sentences.
"""

# Named threshold - tune these here, not buried in the logic below.
HIGH_UNIQUENESS_RATIO = 0.9
MIN_ROWS_FOR_IDENTIFIER_CHECK = 50
HIGH_VARIATION_CV = 0.3
BALANCED_DOMINANCE_PCT = 60
MODERATE_DOMINANCE_PCT = 80
STRONG_CORRELATION = 0.70

def generate_insights(report: dict) -> dict:
    overview_insights = []
    data_quality_insights = []
    numerical_insights = []
    categorical_insights = []
    relationship_insights = []

    rows = report["shape"]["rows"]
    cols = report["shape"]["columns"]
    overview_insights.append(f"Dataset contains {rows} & {cols} columns")

    # --- Data Quality ---
    total_missing = sum(report["missing_values"].values())
    if total_missing == 0:
        data_quality_insights.append("No missing values found in dataset")
    else:
        worst_col = max(report["missing_values"], key=report["missing_values"].get)
        worst_count = report["missing_values"][worst_col]
        data_quality_insights.append(f"{total_missing} missing values were identified.")
        data_quality_insights.append(f"Column {worst_col} has the highest missing values ({worst_count}) values")


    # --- Numerical columns ---
    for col, stats in report["numerical_summary"].items():
        numerical_insights.append(f"Average {col} is {stats['mean']:.2f}")
        numerical_insights.append(
            f"{col} ranges from {int(stats['min'])} to {int(stats['max'])}"
        )

        denom = abs(stats["mean"]) if stats["mean"] != 0 else 1.0
        coefficient_of_variation = stats["std"] / denom
        if coefficient_of_variation > HIGH_VARIATION_CV:
            numerical_insights.append(f"{col} shows high variation")
        else:
            numerical_insights.append(f"{col} shows low variation")


    # --- Categorical columns ---
    for col, stats in report["categorical_summary"].items():
        uniqueness_ratio = stats["unique"] / rows if rows else 0

        if uniqueness_ratio > HIGH_UNIQUENESS_RATIO and rows > MIN_ROWS_FOR_IDENTIFIER_CHECK:
            categorical_insights.append(f"Column {col} appears to contain highly unique identifier-like values")
            continue

        categorical_insights.append