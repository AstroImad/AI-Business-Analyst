from zipfile import BadZipFile

import pandas as pd
from fastapi import FastAPI, Form, HTTPException, UploadFile
from openpyxl.utils.exceptions import InvalidFileException
from pydantic import BaseModel, Field, FiniteFloat

from src.data_loader import load_csv
from src.insights.flag_explainer import explain_flags
from src.services.eda_service import run_eda
from src.services.model_service import train_baseline


app = FastAPI(title="AI Business Analyst")
WORKBOOK_ERRORS = (ValueError, BadZipFile, InvalidFileException, KeyError, SyntaxError, OSError)


def open_workbook(file: UploadFile):
    return pd.ExcelFile(file.file, engine="openpyxl")


def workbook_error():
    return HTTPException(400, "Could not read this Excel workbook. Please upload a valid .xlsx file.")


@app.post("/eda/worksheets")
def list_worksheets(file: UploadFile):
    if not (file.filename or "").lower().endswith(".xlsx"):
        raise HTTPException(400, "Please upload an .xlsx file.")
    try:
        with open_workbook(file) as workbook:
            return {"worksheets": workbook.sheet_names}
    except WORKBOOK_ERRORS as error:
        raise workbook_error() from error


@app.post("/eda")
def analyze_upload(file: UploadFile, sheet: str | None = Form(None)):
    filename = (file.filename or "").lower()
    if filename.endswith(".csv"):
        try:
            data = load_csv(file.file)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return {"summaries": [{"sheet": None, "report": run_eda(data)}]}

    if not filename.endswith(".xlsx"):
        raise HTTPException(400, "Please upload a CSV or .xlsx file.")

    summaries = []
    try:
        with open_workbook(file) as workbook:
            if sheet is not None and sheet not in workbook.sheet_names:
                raise HTTPException(400, "The selected worksheet was not found.")
            for name in workbook.sheet_names if sheet is None else [sheet]:
                data = workbook.parse(name)
                summaries.append({"sheet": name, "report": None if data.empty else run_eda(data)})
    except WORKBOOK_ERRORS as error:
        raise workbook_error() from error
    return {"summaries": summaries}


@app.post("/model/train")
def train_upload(file: UploadFile, target_index: int = Form(), sheet: str | None = Form(None)):
    filename = (file.filename or "").lower()
    if filename.endswith(".xlsx"):
        try:
            with open_workbook(file) as workbook:
                if sheet not in workbook.sheet_names:
                    raise HTTPException(400, "Choose a worksheet from this workbook to train a model.")
                data = workbook.parse(sheet)
        except WORKBOOK_ERRORS as error:
            raise workbook_error() from error
    elif filename.endswith(".csv"):
        try:
            data = load_csv(file.file)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    else:
        raise HTTPException(400, "Please upload a CSV or .xlsx file.")

    try:
        return train_baseline(data, target_index)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


class GapFlag(BaseModel):
    column: str
    mean: FiniteFloat
    median: FiniteFloat
    threshold_percent: FiniteFloat


class ExplainRequest(BaseModel):
    flags: list[GapFlag] = Field(min_length=1)


@app.post("/eda/explain-flags")
def explain_gap_flags(request: ExplainRequest):
    return {"explanation": explain_flags([flag.model_dump() for flag in request.flags])}
