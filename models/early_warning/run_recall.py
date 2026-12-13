"""Build the recall early-warning panel, backtest it, and save the results.

Example (from the project folder):
    python -m models.early_warning.run_recall
    python -m models.early_warning.run_recall --k 100 --tag k100

Writes data/processed/recall_panel.parquet and
data/results/early_warning_recall[_<tag>].json.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from models.early_warning.recall_model import (
    HORIZON,
    METHODS,
    MIN_COMPLAINTS,
    attach_series_ids,
    backtest,
    build_panel,
    caught_examples,
    complaint_months,
    current_alerts,
    investigation_events,
    recall_events,
    recent_complaints,
)
from pipelines.load import load_investigations, load_recalls

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "processed" / "complaints_clean.parquet"
RECALLS = ROOT / "data" / "raw" / "FLAT_RCL_POST_2010.txt"
INVESTIGATIONS = ROOT / "data" / "raw" / "FLAT_INV.txt"
PANEL = ROOT / "data" / "processed" / "recall_panel.parquet"
RESULTS = ROOT / "data" / "results"
CURRENT = RESULTS / "current_alerts.json"
MODELS = ROOT / "data" / "models" / "early_warning"

COMPLAINT_COLUMNS = ["ODINO", "MAKE", "MODEL", "YEAR", "COMPONENT", "DATEA"]
COMPLAINT_COLUMNS += ["CRASH", "FIRE", "INJURED", "CDESCR"]
YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
METRICS = [
    "precision_at_k",
    "pr_auc",
    "recall_catch_rate",
    "median_lead_months",
    "new_catch_rate",
    "new_median_lead_months",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=50, help="alerts per month")
    parser.add_argument("--horizon", type=int, default=HORIZON, help="months ahead")
    parser.add_argument("--min-complaints", type=int, default=MIN_COMPLAINTS)
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--no-text", action="store_true", help="skip text signals")
    parser.add_argument(
        "--no-investigations", action="store_true", help="skip NHTSA investigations"
    )
    parser.add_argument("--tag", default=None, help="added to the result file name")
    args = parser.parse_args()
    start = time.time()

    columns = [c for c in COMPLAINT_COLUMNS if not (args.no_text and c == "CDESCR")]
    complaints = pd.read_parquet(CLEAN, columns=columns)
    monthly = complaint_months(complaints)
    del complaints  # the complaint text takes a lot of memory
    events = recall_events(load_recalls(RECALLS))
    investigations = None
    if not args.no_investigations:
        if INVESTIGATIONS.exists():
            investigations = investigation_events(load_investigations(INVESTIGATIONS))
        else:
            print(f"note: {INVESTIGATIONS} not found, running without investigations")
    panel = build_panel(
        monthly,
        events,
        min_complaints=args.min_complaints,
        horizon=args.horizon,
        investigations=investigations,
    )
    events = attach_series_ids(events, panel)
    panel.to_parquet(PANEL, index=False)
    info = {
        "series": int(panel["SID"].nunique()),
        "panel_rows": len(panel),
        "months": f"{panel['MONTH'].min().date()} to {panel['MONTH'].max().date()}",
        "recall_events_in_panel": len(events),
        "new_problem_events": int(events["NEW_PROBLEM"].sum()),
        "investigations": 0 if investigations is None else len(investigations),
        "positive_rate": round(float(panel["LABEL"].mean()), 4),
    }
    print("panel:", info)

    result = backtest(panel, events, args.years, k=args.k, horizon=args.horizon)
    table = result["per_year"]
    summary = {
        m: {x: round(float(table[f"{m}_{x}"].mean()), 4) for x in METRICS}
        for m in METHODS
    }
    alerts = result["two_list_alerts"]
    examples = caught_examples(panel, alerts, events, horizon=args.horizon)
    new_examples = caught_examples(
        panel, alerts, events, horizon=args.horizon, new_only=True
    )

    pd.set_option("display.width", 220)
    print("\naverage over years:")
    print(pd.DataFrame(summary).T.to_string())
    counts = ["recalls", "recalls_caught", "new_recalls", "new_caught"]
    for method in ["model", "two_list"]:
        cols = ["year"] + [f"{method}_{x}" for x in METRICS + counts]
        print(f"\nper year ({method}):")
        print(table[cols].round(3).to_string(index=False))
    print("\nmost important features (full model):")
    print(result["importance"].head(12).to_string())
    print("\nmost important features (new-problem model):")
    print(result["importance_new"].head(12).to_string())
    print("\nexamples of recalls flagged early (two lists):")
    print(examples.to_string(index=False))
    print("\nexamples of NEW-PROBLEM recalls flagged early:")
    print(new_examples.to_string(index=False))

    out = {
        "settings": vars(args),
        "panel": info,
        "summary": summary,
        "per_year": table.round(4).to_dict(orient="records"),
        "importance": result["importance"].to_dict(),
        "importance_new": result["importance_new"].to_dict(),
        "examples": examples.astype(str).to_dict(orient="records"),
        "new_problem_examples": new_examples.astype(str).to_dict(orient="records"),
        "minutes": round((time.time() - start) / 60, 1),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    save_current_alerts(panel, k=args.k, horizon=args.horizon)
    name = "early_warning_recall" + (f"_{args.tag}" if args.tag else "")
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\nsaved:", path)


def save_current_alerts(panel: pd.DataFrame, k: int, horizon: int) -> None:
    """Train on all history, score the latest month, and save the alert lists."""
    alerts = current_alerts(panel, k=k, horizon=horizon, save_dir=MODELS)
    text = pd.read_parquet(
        CLEAN, columns=["MAKE", "MODEL", "COMPONENT", "DATEA", "CDESCR"]
    )
    examples = recent_complaints(text, alerts)
    month = alerts["MONTH"].max().date()
    print(f"\ncurrent alerts for {month} (top 10 of each list):")
    shown = ["LIST", "RANK", "MAKE", "MODEL", "COMP", "SCORE", "c3", "inv_open"]
    shown = [c for c in shown if c in alerts.columns]
    print(alerts.groupby("LIST").head(10)[shown].round(3).to_string(index=False))
    out = {
        "month": str(month),
        "alerts": alerts.astype({"MONTH": str}).round(4).to_dict(orient="records"),
        "complaints": examples.astype({"FILED": str}).to_dict(orient="records"),
    }
    CURRENT.write_text(json.dumps(out, indent=2, default=str))
    print("saved:", CURRENT)
    print("saved models:", MODELS)


if __name__ == "__main__":
    main()
