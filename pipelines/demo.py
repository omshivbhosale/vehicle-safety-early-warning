"""Build the small demo_data/ folder that the hosted dashboard reads.

    python -m pipelines.demo

Takes the full outputs in data/ and keeps only what the dashboard and agent need:
- results/: backtest, classifier and current-alert result files;
- processed/recall_panel.parquet: the monthly panel, only the columns used for
  vehicle history and the risk-history tool;
- processed/complaints_clean.parquet: every complaint without its text (so
  counts are exact), plus the text of complaints filed in the last year (for
  search).

Every month pipelines.refresh updates the alerts and the panel, and writes only the
newer complaints to processed/complaints_recent.parquet, so the large file above does
not change (and the repository does not grow by 24 MB a month).
"""

import json
import shutil
from pathlib import Path

import duckdb

from pipelines.paths import DEMO_DATA, FULL_DATA, RECENT_NAME

RESULT_FILES = [
    "current_alerts.json",
    "early_warning_recall_final.json",
    "classifier_baseline_full.json",
    "classifier_distilbert_300k.json",
    "classifier_distilbert_full.json",
]
HISTORY = "alert_history.csv"
PANEL_COLUMNS = [
    "MAKE", "MODEL", "COMP", "MONTH", "COMPLAINTS", "c1", "RECALLS",
    "inv_open", "OPENED_INV", "LABEL",
]  # fmt: skip
TEXT_DAYS = 365
TEXT_CHARS = 600


def slim_panel(con, source: Path, target: Path) -> None:
    panel = source / "processed" / "recall_panel.parquet"
    con.execute(
        f"COPY (SELECT {', '.join(PANEL_COLUMNS)} FROM read_parquet('{panel}')) "
        f"TO '{target / 'processed' / 'recall_panel.parquet'}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )


def slim_complaints(con, source: Path, target: Path, after: str = "") -> None:
    """Complaints added to NHTSA's file after `after` (YYYYMMDD; "" = all), with recent text only."""
    con.execute(
        f"""
        COPY (
            WITH c AS (SELECT * FROM read_parquet('{source}')),
                 latest AS (SELECT MAX(TRY_STRPTIME(DATEA, '%Y%m%d')) AS d FROM c)
            SELECT MAKE, MODEL, YEAR, COMPONENT, FAILDATE_DT, DATEA,
                   CASE WHEN TRY_STRPTIME(DATEA, '%Y%m%d') > latest.d - INTERVAL {TEXT_DAYS} DAY
                        THEN LEFT(CDESCR, {TEXT_CHARS}) END AS CDESCR
            FROM c, latest
            WHERE COALESCE(DATEA, '') >= '{after}' AND COALESCE(DATEA, '') <> '{after or "-"}'
            ORDER BY MAKE, MODEL, COMPONENT
        ) TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )


def build(source=FULL_DATA, target=DEMO_DATA) -> dict:
    (target / "results").mkdir(parents=True, exist_ok=True)
    (target / "processed").mkdir(parents=True, exist_ok=True)
    for name in RESULT_FILES:
        result = json.loads((source / "results" / name).read_text())
        if "best_checkpoint" in result:  # a local path: keep only the folder name
            result["best_checkpoint"] = (
                "data/distilbert_multilabel/" + Path(result["best_checkpoint"]).name
            )
        (target / "results" / name).write_text(json.dumps(result, indent=2))

    shutil.copy(source / "results" / HISTORY, target / "results" / HISTORY)
    con = duckdb.connect()
    slim_panel(con, source, target)
    complaints = source / "processed" / "complaints_clean.parquet"
    slim_complaints(con, complaints, target / "processed" / "complaints_clean.parquet")
    (target / "processed" / RECENT_NAME).unlink(missing_ok=True)
    sizes = {p.relative_to(target).as_posix(): round(p.stat().st_size / 1e6, 1)
             for p in sorted(target.rglob("*")) if p.is_file()}  # fmt: skip
    return sizes


if __name__ == "__main__":
    for name, mb in build().items():
        print(f"{mb:7.1f} MB  {name}")
