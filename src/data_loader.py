from typing import BinaryIO, TextIO

import pandas as pd


def load_csv(csv_file: BinaryIO | TextIO) -> pd.DataFrame:
    """Read an open CSV file and require at least one data row."""
    df = pd.read_csv(csv_file)
    if df.empty:
        raise ValueError("This CSV has no data rows. Please upload a file with at least one row.")
    return df
