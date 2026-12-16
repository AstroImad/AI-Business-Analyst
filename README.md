# AI Business Analyst

The project follows the Streamlit → FastAPI → services structure of [Business_Analyst](https://github.com/winnermarvi/Business_Analyst/tree/7e31d6653f8a31208d585ec2823242ba88d9ddce). Upload a CSV or Excel workbook to see dataset counts, missing values, and numeric summaries. Select one Excel worksheet or **All sheets** to get a separate summary for each worksheet.

From the project root, start the backend in one PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Start the frontend in another:

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py
```

The original `streamlit run app.py` command also starts the frontend. The frontend uses `http://127.0.0.1:8000` by default. Set `BACKEND_URL` in `.env` if you use a different backend address.

**Explain flags** uses `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `OPENAI_MODEL` from `.env` when configured. The model receives only the names, means, medians, and threshold for flagged columns. The backend supplies a local explanation if the provider is unavailable.

The EDA API is separate from the reference's target-based modeling workflow. The standalone median imputer is in `src/preprocessing/missing_handler.py` and learns from labeled training rows only.
