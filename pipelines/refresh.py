"""Monthly refresh: new NHTSA data in, this month's alerts out.

    python -m pipelines.refresh                  # download, then refresh demo_data/
    python -m pipelines.refresh --skip-download  # use the files already in data/raw/

Run by GitHub Actions (.github/workflows/refresh.yml) early each month. It scores the
last complete month, so every alert is based on a full month of complaints. The models
are retrained on all labelled history; the backtest is not repeated.
"""

import argparse
import json
import shutil
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import requests

from models.early_warning import run_recall
from pipelines import build, demo
from pipelines.paths import DEMO_DATA, FULL_DATA, RECENT_NAME

BASE = "https://static.nhtsa.gov/odi/ffdd"
FILES = {
    "FLAT_CMPL.zip": f"{BASE}/cmpl/FLAT_CMPL.zip",
    "FLAT_RCL_POST_2010.zip": f"{BASE}/rcl/FLAT_RCL_POST_2010.zip",
    "FLAT_INV.zip": f"{BASE}/inv/FLAT_INV.zip",
}


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(raw / name, "wb") as f:
                f.writelines(response.iter_content(1 << 20))
        if not zipfile.is_zipfile(raw / name):
            size = (raw / name).stat().st_size
            with open(raw / name, "rb") as f:
                start = f.read(200)
            raise SystemExit(f"{url}: not a zip file ({size:,} bytes): {start!r}")
        with zipfile.ZipFile(raw / name) as z:
            for member in z.namelist():
                (raw / Path(member).name).write_bytes(b"")
                with z.open(member) as src, open(raw / Path(member).name, "wb") as out:
                    shutil.copyfileobj(src, out)
        (raw / name).unlink()
        print("downloaded", name, flush=True)


def last_complete_month(newest: pd.Timestamp) -> pd.Timestamp:
    """The last month whose final day is covered by complaints filed up to `newest`.

    NHTSA adds complaints daily, so data reaching into a month means the one before is complete.
    """
    month = newest.to_period("M")
    if newest.normalize() < month.end_time.normalize():
        month -= 1
    return month.to_timestamp()


def check(current: dict, month: pd.Timestamp, previous: str) -> None:
    """Stop before anything is published if the new alerts do not look right."""
    alerts = pd.DataFrame(current["alerts"])
    if current["month"] != str(month.date()) or current["month"] < previous:
        raise SystemExit(f"unexpected month {current['month']} (was {previous})")
    if alerts.groupby("LIST").size().to_dict() != {"A": 25, "B": 25}:
        raise SystemExit("expected 25 alerts in each list")


def update_demo(source: Path, target: Path) -> None:
    """Copy the new alerts and panel, and store complaints newer than the committed file."""
    con = duckdb.connect()
    base = target / "processed" / "complaints_clean.parquet"
    newest = con.execute(f"SELECT MAX(DATEA) FROM read_parquet('{base}')").fetchone()[0]
    for name in ("current_alerts.json", demo.HISTORY):
        shutil.copy(source / "results" / name, target / "results" / name)
    demo.slim_panel(con, source, target)
    complaints = source / "processed" / "complaints_clean.parquet"
    recent = target / "processed" / RECENT_NAME
    demo.slim_complaints(con, complaints, recent, after=newest)


def main(skip_download: bool = False) -> None:
    if not skip_download:
        download(FULL_DATA / "raw")
    print(build.build())
    newest = duckdb.execute(
        "SELECT MAX(TRY_STRPTIME(DATEA, '%Y%m%d')) FROM read_parquet(?)",
        [str(build.CLEAN)],
    ).fetchone()[0]
    month = last_complete_month(pd.Timestamp(newest))

    # Alerts issued in earlier months, so the same vehicle is not flagged again too soon.
    (FULL_DATA / "results").mkdir(parents=True, exist_ok=True)
    shutil.copy(DEMO_DATA / "results" / demo.HISTORY, run_recall.HISTORY)
    previous = json.loads((DEMO_DATA / "results" / "current_alerts.json").read_text())
    done = previous.get("data_through", "") > str(month.to_period("M").end_time.date())
    if str(month.date()) < previous["month"] or (
        str(month.date()) == previous["month"] and done
    ):
        print(f"no new complete month yet (data through {newest:%Y-%m-%d})")
        return

    run_recall.main(["--alerts-only", "--end", str(month.date())])
    current = json.loads(run_recall.CURRENT.read_text())
    check(current, month, previous["month"])
    current["data_through"] = f"{newest:%Y-%m-%d}"
    run_recall.CURRENT.write_text(json.dumps(current, indent=2))
    update_demo(FULL_DATA, DEMO_DATA)
    print(f"demo_data/ now shows {month:%B %Y}, data through {newest:%Y-%m-%d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    main(parser.parse_args().skip_download)
