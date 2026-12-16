"""
Phase 2 - EDA Engine.

Pure function: DataFrame in, a JSON-serializable report dict out.
No ML, no LLM, no side effects - this make it trivial to unit test
with small hardcoded DataFrames.
"""
import pandas as pd

# Named thresholds instead of magic numbers scattered through the 
# function body - easy to find and tune later.
HEALTH_SCORE_FLOOR  = 0.0

def analyze_data(df: pd.DataFrame) -> dict:
    """
    Compute a structured profile of a DataFrame.

    Returns a dict with:
        shape, columns, missing_values, numerical_summary,
        categorical_summary, correlation, health_score, missing_pct,
        total_missing
    """
    report: dict = {}

    report["shape"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    report["columns"] = df.columns.tolist()
    report["missing_values"] = {k: int(v) for k, v in df.isnull().sum().to_dict().items()}

    numerical_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=["number"]).columns.tolist()

    numerical_summary = {}
    for col in numerical_cols:
        series = df[col]
        numerical_summary[col] = {
            "mean": float(series.mean()) if not series.empty else 0.0,
            "median": float(series.median()) if not series.empty else 0.0,
            "max": float(series.max()) if not series.empty else 0.0,
            "min": float(series.min()) if not series.empty else 0.0,
            "std": float(series.std()) if not series.empty else 0.0,
        }
    report["numerical_summary"] = numerical_summary

    categorical_summary = {}
    for col in categorical_cols:
        counts = df[col].value_counts()
        mode_vals = df[col].mode()

        if len(mode_vals) > 0:
            top = mode_vals.iloc[0]
            top_count = int(counts.get(top, 0))

        else:
            # Guard against an all-null column crashing this loop.
            top = None
            top_count = 0

        categorical_summary[col] = {
            "unique": int(df[col].nunique()),
            "top": top,
            "top_count": top_count,
        }
    report["categorical_summary"]  = categorical_summary

    report["correlation"] = df.select_dtypes(include=["number"]).corr().fillna(0).to_dict()


    # --- Composite health score ---
    total_cells = report["shape"]["rows"] * report["shape"]["columns"]
    total_missing = int(df.isnull().sum().sum())
    missing_pct = (total_missing / total_cells * 100) if total_cells else 0.0

    duplicate_rows = int(df.duplicated().sum())
    duplicate_pct = (duplicate_rows / report["shape"]["columns"] * 100) if total_cells else 0.0

    constant_cols = sum(1 for col in df.columns if df[col].nunique() <= 1)
    constant_pct = (constant_cols / report["shape"]["columns"] * 100) if report["shape"]["rows"] else 0.0

    health_score = 100 - missing_pct - duplicate_pct - constant_pct

    report["health_score"]  = max(HEALTH_SCORE_FLOOR, round(health_score, 1))
    report["missing_pct"] = round(missing_pct, 1)
    report["total_missing"] = total_missing

    return report
