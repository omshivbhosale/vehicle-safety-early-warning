"""Export tidy CSV files for a Tableau Public dashboard.

    python -m reports.tableau_export

Reads the project outputs in data/ and writes tableau/*.csv (see docs/tableau_guide.md
for how to build the dashboard). Run models.early_warning.run_recall and
reports.case_study first.

Files:
- complaints_monthly.csv: one row per make, model, component and month with any
  complaint or recall (series with 30+ complaints since 2010), full months only.
  A complaint that names two components counts once for each.
- top_components.csv: the 10 components with most complaints in the last 12 months.
- precision_by_year.csv: alert precision by year: final method, two rules, random.
- alerts_current.csv: this month's 50 alerts with their top 3 reasons.
- alert_reasons.csv: the same reasons in long form (one row per reason), for bars.
- backtest_by_year.csv: precision and catch rates per test year and method.
- caught_examples.csv: recalls the alerts flagged early in the backtest.
- ioniq5_case_study.csv: the Ioniq 5 electrical system's monthly list B rank.
- classifier_by_component.csv: DistilBERT F1 per component on the test set.
- feature_importance.csv: what each early-warning model relies on overall.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "tableau"

METHOD_NAMES = {
    "two_list": "Two lists (final)",
    "two_list_rule_b": "Two lists, rule-based list B",
    "model": "One model, all features",
    "model_complaints_only": "One model, complaints only",
    "rule_volume": "Rule: most complaints",
    "rule_growth": "Rule: fastest growth",
}
FEATURE_NAMES = {
    "c1": "Complaints last month",
    "c3": "Complaints, last 3 months",
    "c12": "Complaints, last 12 months",
    "growth": "Complaint growth vs 12-month average",
    "zscore": "Last month vs usual (z-score)",
    "crash3": "Crash complaints, 3 months",
    "fire3": "Fire complaints, 3 months",
    "injured3": "Injury complaints, 3 months",
    "severe_share3": "Share with crash, fire or injury",
    "age3": "Vehicle age at complaint",
    "cum": "Complaints since 2010",
    "months_active": "Months of complaint history",
    "make_growth": "Brand-wide complaint growth",
    "comp_growth": "Component-wide complaint growth",
    "share_of_make3": "Share of the brand's complaints",
    "prior_recalls": "Past recalls",
    "months_since_recall": "Months since last recall",
    "kw_fire3": "Text: fire or smoke",
    "kw_stall3": "Text: stalling",
    "kw_no_deploy3": "Text: airbag did not deploy",
    "kw_steering3": "Text: loss of steering",
    "kw_accel3": "Text: sudden acceleration",
    "kw_known3": "Text: service bulletin or known issue",
    "text_severe_share3": "Text: share describing a serious failure",
    "inv_open": "Open NHTSA investigations",
    "inv_opened6": "Investigations opened, 6 months",
    "months_since_inv": "Months since investigation opened",
    "make_comp_inv_open": "Open investigations, brand + component",
}
LIST_NAMES = {"A": "A: follow-up risk", "B": "B: possible new problem"}


def _json(name: str) -> dict:
    return json.loads((DATA / "results" / name).read_text())


def complaints_monthly() -> pd.DataFrame:
    columns = ["MAKE", "MODEL", "COMP", "MONTH", "COMPLAINTS", "CRASH", "FIRE"]
    columns += ["INJURED", "RECALLS", "inv_open"]
    p = pd.read_parquet(DATA / "processed" / "recall_panel.parquet", columns=columns)
    # The latest month is only partly filed when the data is pulled: leave it out.
    p = p[
        (p["MONTH"] < p["MONTH"].max()) & ((p["COMPLAINTS"] > 0) | (p["RECALLS"] > 0))
    ]
    out = pd.DataFrame(
        {
            "month": p["MONTH"].dt.date,
            "make": p["MAKE"],
            "model": p["MODEL"],
            "component": p["COMP"],
            "complaints": p["COMPLAINTS"].astype(int),
            "crash_complaints": p["CRASH"].astype(int),
            "fire_complaints": p["FIRE"].astype(int),
            "injury_complaints": p["INJURED"].astype(int),
            "recalls": p["RECALLS"].astype(int),
            "open_investigations": p["inv_open"].fillna(0).astype(int),
        }
    )
    return out.sort_values(["month", "make", "model", "component"])


def alerts() -> tuple[pd.DataFrame, pd.DataFrame]:
    a = pd.DataFrame(_json("current_alerts.json")["alerts"])
    wide = pd.DataFrame(
        {
            "alert_month": a["MONTH"].str[:7],
            "list": a["LIST"].map(LIST_NAMES),
            "rank": a["RANK"],
            "make": a["MAKE"],
            "model": a["MODEL"],
            "component": a["COMP"],
            "vehicle": a["MAKE"] + " " + a["MODEL"] + " | " + a["COMP"],
            "risk_score": a["SCORE"].round(3),
            "complaints_3mo": a["c3"].astype(int),
            "crashes_3mo": a["crash3"].astype(int),
            "past_recalls": a["prior_recalls"].astype(int),
            "open_investigations": a["inv_open"].fillna(0).astype(int),
            "why_flagged": a.get("WHY", ""),
        }
    )
    long_rows = []
    for i, reasons in enumerate(a.get("REASONS", [[]] * len(a))):
        for order, r in enumerate(reasons, start=1):
            wide.loc[i, f"reason_{order}"] = r["text"]
            long_rows.append(
                {
                    "list": wide.loc[i, "list"],
                    "rank": wide.loc[i, "rank"],
                    "vehicle": wide.loc[i, "vehicle"],
                    "why_flagged": wide.loc[i, "why_flagged"],
                    "risk_score": wide.loc[i, "risk_score"],
                    "reason_order": order,
                    "reason": r["text"],
                    "signal": FEATURE_NAMES.get(r["feature"], r["feature"]),
                    "shap_impact": r["impact"],
                }
            )
    return wide, pd.DataFrame(long_rows)


def backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    result = _json("early_warning_recall_final.json")
    base_rate = result["panel"]["positive_rate"]
    rows = []
    for y in result["per_year"]:
        for method, name in METHOD_NAMES.items():
            rows.append(
                {
                    "year": y["year"],
                    "method": name,
                    "final_method": method == "two_list",
                    "precision_at_50": y[f"{method}_precision_at_k"],
                    "base_rate": base_rate,
                    "recalls": y[f"{method}_recalls"],
                    "recalls_caught": y[f"{method}_recalls_caught"],
                    "recall_catch_rate": y[f"{method}_recall_catch_rate"],
                    "new_problem_recalls": y[f"{method}_new_recalls"],
                    "new_problems_caught": y[f"{method}_new_caught"],
                    "new_problem_catch_rate": y[f"{method}_new_catch_rate"],
                    "median_lead_months": y[f"{method}_median_lead_months"],
                }
            )
    examples = []
    for kind, key in (
        ("Follow-up", "examples"),
        ("New problem", "new_problem_examples"),
    ):
        for e in result.get(key, []):
            examples.append(
                {
                    "kind": kind,
                    "make": e["MAKE"],
                    "model": e["MODEL"],
                    "component": e["COMP"],
                    "recall_campaign": e["CAMPNO"],
                    "first_alert": e["FIRST_ALERT"][:7],
                    "recall_month": e["RECALL_MONTH"][:7],
                    "lead_months": int(float(e["LEAD"])),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(examples)


def top_components(
    monthly: pd.DataFrame, months: int = 12, top: int = 10
) -> pd.DataFrame:
    """Components with the most complaints in the last `months` full months."""
    last = pd.to_datetime(monthly["month"]).max()
    since = last - pd.DateOffset(months=months - 1)
    recent = monthly[pd.to_datetime(monthly["month"]) >= since]
    table = (
        recent.groupby("component", as_index=False)[
            ["complaints", "crash_complaints", "fire_complaints", "injury_complaints"]
        ]
        .sum()
        .sort_values("complaints", ascending=False)
        .head(top)
    )
    table["period"] = f"{since:%b %Y} to {last:%b %Y}"
    return table


def precision_lines(per_year: pd.DataFrame) -> pd.DataFrame:
    """Precision by year for the final method, two rules, and random alerts."""
    keep = ["Two lists (final)", "Rule: most complaints", "Rule: fastest growth"]
    lines = per_year[per_year["method"].isin(keep)][
        ["year", "method", "precision_at_50"]
    ]
    base = per_year.drop_duplicates("year")[["year", "base_rate"]]
    base = base.rename(columns={"base_rate": "precision_at_50"}).assign(
        method="Random alerts (base rate)"
    )
    return pd.concat([lines, base], ignore_index=True)


def case_study() -> pd.DataFrame:
    result = _json("case_study_ioniq5.json")
    months = pd.DataFrame(result["months"])
    events = {
        result["investigation_opened"]: "NHTSA investigation PE23011 opened",
        result["recall_filed"]: f"Recall {result['recall']} filed",
        result["first_alert"]: "First list B alert",
    }
    months["event"] = months["month"].map(events).fillna("")
    months["month"] = months["month"] + "-01"  # a full date for Tableau
    months["list_b_cutoff"] = result["list_b_size"]
    return months.rename(columns={"complaints_last_3_months": "complaints_3mo"})


def classifier() -> pd.DataFrame:
    result = _json("classifier_distilbert_full.json")
    table = pd.DataFrame(result["per_label"]).rename(columns={"label": "component"})
    return table.sort_values("f1", ascending=False)


def importance() -> pd.DataFrame:
    result = _json("early_warning_recall_final.json")
    rows = []
    for model, key in (
        ("List A model", "importance"),
        ("List B model", "importance_new"),
    ):
        for feature, value in result[key].items():
            rows.append(
                {
                    "model": model,
                    "feature": feature,
                    "signal": FEATURE_NAMES.get(feature, feature),
                    "importance_share": value,
                }
            )
    return pd.DataFrame(rows)


def main(out: Path = OUT) -> dict[str, int]:
    out.mkdir(exist_ok=True)
    wide, long = alerts()
    per_year, examples = backtest()
    monthly = complaints_monthly()
    tables = {
        "complaints_monthly": monthly,
        "top_components": top_components(monthly),
        "precision_by_year": precision_lines(per_year),
        "alerts_current": wide,
        "alert_reasons": long,
        "backtest_by_year": per_year,
        "caught_examples": examples,
        "ioniq5_case_study": case_study(),
        "classifier_by_component": classifier(),
        "feature_importance": importance(),
    }
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    return {name: len(table) for name, table in tables.items()}


if __name__ == "__main__":
    for name, rows in main().items():
        size = (OUT / f"{name}.csv").stat().st_size / 1e6
        print(f"{rows:>9,} rows  {size:6.1f} MB  tableau/{name}.csv")
