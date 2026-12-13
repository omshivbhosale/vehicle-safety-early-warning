"""Build the cleaned complaints table from the raw NHTSA file and report its quality.

    python -m pipelines.build

Reads data/raw/FLAT_CMPL.txt and writes data/processed/complaints_clean.parquet.
"""

from pathlib import Path

import pandas as pd

from pipelines.clean import clean_complaints
from pipelines.load import load_complaints

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "FLAT_CMPL.txt"
CLEAN = ROOT / "data" / "processed" / "complaints_clean.parquet"
KEY_COLUMNS = ["MAKE", "MODEL", "YEAR", "COMPONENT", "FAILDATE_DT"]


def data_quality_report(df: pd.DataFrame) -> dict:
    """Summarize row count, missing values, duplicate IDs, and date range."""
    report = {
        "rows": len(df),
        "duplicate_CMPLID": int(df["CMPLID"].duplicated().sum()),
        "missing_share": {c: round(float(df[c].isna().mean()), 4) for c in KEY_COLUMNS},
    }
    dates = df["FAILDATE_DT"].dropna()
    if len(dates):
        report["failure_date_min"] = str(dates.min().date())
        report["failure_date_max"] = str(dates.max().date())
    return report


def build(raw: Path = RAW, out: Path = CLEAN) -> dict:
    """Load, clean and save the complaints; return the quality report."""
    complaints = clean_complaints(load_complaints(raw))
    out.parent.mkdir(parents=True, exist_ok=True)
    complaints.to_parquet(out, index=False)
    return data_quality_report(complaints)


if __name__ == "__main__":
    print(build())
    print("saved:", CLEAN)
