"""The monthly refresh: month choice, the small file of newer complaints, and the published data."""

import json

import duckdb
import pandas as pd
import pytest

from agent.tools import count_complaints
from models.early_warning.recall_model import REPEAT_GAP
from pipelines import demo, refresh
from pipelines.paths import DEMO_DATA, RECENT_NAME


@pytest.mark.parametrize(
    "newest, month",
    [
        ("2027-01-03", "2026-12-01"),
        ("2026-12-30", "2026-11-01"),
        ("2026-12-31", "2026-12-01"),
    ],
)
def test_only_complete_months_are_scored(newest, month):
    assert refresh.last_complete_month(pd.Timestamp(newest)) == pd.Timestamp(month)


def test_newer_complaints_go_to_a_small_file_and_are_counted_once(tmp_path):
    full = pd.DataFrame(
        {
            "MAKE": "FORD",
            "MODEL": "F-150",
            "YEAR": 2020.0,
            "COMPONENT": "ENGINE",
            "FAILDATE_DT": pd.Timestamp("2026-01-01"),
            "DATEA": ["20261201", "20261211", "20261212", "20270102"],
            "CDESCR": "text",
        }
    )
    full.to_parquet(tmp_path / "full.parquet")
    base = tmp_path / "complaints_clean.parquet"
    con = duckdb.connect()
    full[full["DATEA"] <= "20261211"].to_parquet(tmp_path / "december.parquet")
    demo.slim_complaints(con, tmp_path / "december.parquet", base)
    assert count_complaints("Ford", path=base) == 2

    demo.slim_complaints(
        con, tmp_path / "full.parquet", tmp_path / RECENT_NAME, "20261211"
    )
    assert len(pd.read_parquet(tmp_path / RECENT_NAME)) == 2
    assert count_complaints("Ford", path=base) == 4


def test_incomplete_alerts_are_not_published():
    alerts = [{"LIST": "A"}] * 25 + [{"LIST": "B"}] * 24
    month = pd.Timestamp("2026-12-01")
    with pytest.raises(SystemExit):
        refresh.check({"month": "2026-12-01", "alerts": alerts}, month, "2026-11-01")
    refresh.check(
        {"month": "2026-12-01", "alerts": alerts + [{"LIST": "B"}]}, month, "2026-12-01"
    )


def test_published_alerts_match_the_history():
    current = json.loads((DEMO_DATA / "results" / "current_alerts.json").read_text())
    history = pd.read_csv(DEMO_DATA / "results" / demo.HISTORY)
    latest = history[history["MONTH"] == history["MONTH"].max()]
    assert latest["MONTH"].iloc[0] == current["month"]
    assert len(latest) == len(current["alerts"]) == 50

    new = history[history["LIST"] == "B"].copy()
    new["M"] = (
        pd.to_datetime(new["MONTH"]).dt.year * 12
        + pd.to_datetime(new["MONTH"]).dt.month
    )
    gaps = new.sort_values("M").groupby(["MAKE", "MODEL", "COMP"])["M"].diff().dropna()
    assert (gaps > REPEAT_GAP).all()
