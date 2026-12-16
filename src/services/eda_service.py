from math import isclose, isfinite

from src.eda.eda import analyze_data


MEAN_MEDIAN_GAP_THRESHOLD = 0.25


def run_eda(data):
    report = analyze_data(data)
    numeric_summary = []
    flags = []
    for column, stats in report["numerical_summary"].items():
        if report["missing_values"][column] == report["shape"]["rows"]:
            continue

        mean, median = stats["mean"], stats["median"]
        flagged = False
        if median != 0 and isfinite(mean) and isfinite(median):
            gap = abs(mean - median)
            threshold = MEAN_MEDIAN_GAP_THRESHOLD * abs(median)
            flagged = gap >= threshold or isclose(gap, threshold)
        if flagged:
            flags.append({
                "column": column,
                "mean": mean,
                "median": median,
                "threshold_percent": MEAN_MEDIAN_GAP_THRESHOLD * 100,
            })

        values = {key: stats[key] if isfinite(stats[key]) else None
                  for key in ("min", "max", "mean", "median")}
        numeric_summary.append({"column": column, **values, "flagged": flagged})

    return {
        "shape": report["shape"],
        "columns": report["columns"],
        "total_missing": report["total_missing"],
        "missing_values": report["missing_values"],
        "numeric_summary": numeric_summary,
        "flags": flags,
    }
