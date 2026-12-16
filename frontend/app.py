import os

import requests
import streamlit as st
from dotenv import load_dotenv


def request_backend(path, **kwargs):
    backend_url = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
    try:
        response = requests.post(f"{backend_url}{path}", timeout=60, **kwargs)
        if response.status_code == 400:
            st.error(response.json()["detail"])
            return None
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError, KeyError):
        st.error("Could not get a response from the analysis backend. Check that it is running and try again.")
        return None


def render_summary(report, sheet):
    st.subheader("Dataset summary")
    st.metric("Rows", report["shape"]["rows"])
    st.metric("Columns", report["shape"]["columns"])
    st.metric("Missing values", report["total_missing"])

    st.subheader("Missing values by column")
    missing_counts = [
        (column, count) for column, count in report["missing_values"].items() if count > 0
    ]
    if missing_counts:
        missing_counts.sort(key=lambda item: item[1], reverse=True)
        st.table([{"Column": column, "Missing values": count} for column, count in missing_counts])
    else:
        st.info("No missing values found.")

    st.subheader("Numeric summary")
    if report["numeric_summary"]:
        st.table([
            {
                "Column": row["column"],
                "Lowest": row["min"],
                "Highest": row["max"],
                "Mean": row["mean"],
                "Median": row["median"],
                "Flag": "Large mean–median gap" if row["flagged"] else "",
            }
            for row in report["numeric_summary"]
        ])
    else:
        st.info("No numeric columns with values found.")

    if report["flags"] and st.button("Explain flags", key=f"explain-flags-{sheet}" if sheet is not None else None):
        result = request_backend("/eda/explain-flags", json={"flags": report["flags"]})
        if result is not None:
            st.text(result["explanation"])


def clear_model_selection():
    st.session_state.pop("model_sheet", None)
    st.session_state.pop("prediction_target", None)


def render_model_setup(summaries, all_sheets):
    reports = {summary["sheet"]: summary["report"] for summary in summaries if summary["report"] is not None}
    if not reports:
        return

    st.subheader("Model setup")
    if all_sheets:
        model_sheet = st.selectbox(
            "Worksheet for modeling",
            list(reports),
            index=None,
            key="model_sheet",
            on_change=lambda: st.session_state.pop("prediction_target", None),
        )
        if model_sheet is None:
            return
        report = reports[model_sheet]
    else:
        report = next(iter(reports.values()))

    st.selectbox("Prediction target", report["columns"], index=None, key="prediction_target")


def main():
    load_dotenv()
    st.title("AI Business Analyst")
    uploaded_file = st.file_uploader(
        "Upload a CSV or Excel file", type=["csv", "xlsx"], on_change=clear_model_selection
    )
    if uploaded_file is None:
        return

    files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
    selected_sheet = None
    is_excel = uploaded_file.name.lower().endswith(".xlsx")
    if is_excel:
        workbook = request_backend("/eda/worksheets", files=files)
        if workbook is None:
            return
        selected_sheet = st.selectbox(
            "Choose a worksheet",
            [None, *workbook["worksheets"]],
            format_func=lambda name: "All sheets" if name is None else f"Sheet: {name}",
            on_change=clear_model_selection,
        )

    form = {} if selected_sheet is None else {"sheet": selected_sheet}
    result = request_backend("/eda", files=files, data=form)
    if result is None:
        return
    for summary in result["summaries"]:
        sheet = summary["sheet"]
        if sheet is not None:
            st.subheader(f"Worksheet: {sheet}")
        if summary["report"] is None:
            st.info("This worksheet has no data rows.")
        else:
            render_summary(summary["report"], sheet)
    render_model_setup(result["summaries"], is_excel and selected_sheet is None)


if __name__ == "__main__":
    main()
