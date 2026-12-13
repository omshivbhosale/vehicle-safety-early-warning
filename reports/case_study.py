"""Case study: would complaints alone have flagged the Hyundai Ioniq 5 ICCU defect early?

Recall 24V204000 (filed 2024-03-15): the Integrated Charging Control Unit can stop
charging the 12-volt battery, causing loss of drive power. NHTSA opened preliminary
evaluation PE23011 into the same problem on 2023-06-08.

This script retrains the "new problems" model (list B) for the 2023 backtest year on
data before July 2022, using complaint counts and complaint-text signals only: no
recall history and no investigation features, so the result cannot lean on NHTSA
already looking. It then tracks where the Ioniq 5 electrical system ranks each month
among quiet series (no recall in 2 years, at least 3 complaints in 3 months).

    python -m reports.case_study
Writes docs/case_study_ioniq5.png and data/results/case_study_ioniq5.json.
"""

import json
from pathlib import Path

import pandas as pd

from models.early_warning import recall_model as rm

PANEL = Path("data/processed/recall_panel.parquet")
OUT_JSON = Path("data/results/case_study_ioniq5.json")
OUT_PNG = Path("docs/case_study_ioniq5.png")
SERIES = ("HYUNDAI", "IONIQ 5", "ELECTRICAL SYSTEM")
YEAR = 2023
LIST_B_SIZE = round(50 * rm.NEW_SHARE)
INVESTIGATION_OPENED = "2023-06"  # PE23011
RECALL_FILED = "2024-03"  # 24V204000


def complaint_only_ranks(
    panel: pd.DataFrame, series=SERIES, year: int = YEAR
) -> pd.DataFrame:
    features = [f for f in rm.FEATURES + rm.TEXT_FEATURES if f in panel.columns]
    features = [f for f in features if f not in rm.RECALL_FEATURES]
    start = pd.Timestamp(f"{year}-01-01")
    cutoff = start - pd.DateOffset(months=rm.HORIZON)
    train = panel[(panel["MONTH"] < cutoff) & panel["LABEL"].notna()]
    quiet_train = train[rm.is_quiet(train)]
    model = rm._lgbm(42).fit(quiet_train[features], quiet_train["LABEL"])

    scored = panel[
        (panel["MONTH"] >= start) & (panel["MONTH"] < start + pd.DateOffset(months=15))
    ].copy()
    scored["score"] = model.predict_proba(scored[features])[:, 1]
    make, model_name, comp = series
    rows = []
    for month, group in scored.groupby("MONTH"):
        target = group[
            (group["MAKE"] == make)
            & (group["MODEL"] == model_name)
            & (group["COMP"] == comp)
        ]
        if target.empty:
            continue
        row = target.iloc[0]
        eligible = group[(group["c3"] >= rm.MIN_RECENT_COMPLAINTS) & rm.is_quiet(group)]
        rank = int((eligible["score"] > row["score"]).sum() + 1)
        rows.append(
            {
                "month": month.strftime("%Y-%m"),
                "complaints": int(row["COMPLAINTS"]),
                "complaints_last_3_months": int(row["c3"]),
                "rank": rank,
                "quiet_series": len(eligible),
                "alerted": bool(
                    rm.is_quiet(target).iloc[0]
                    and row["c3"] >= rm.MIN_RECENT_COMPLAINTS
                    and rank <= LIST_B_SIZE
                ),
            }
        )
    return pd.DataFrame(rows)


def figure(trace: pd.DataFrame):
    """The case-study chart: monthly complaints, alerted months in red."""
    import matplotlib.pyplot as plt

    months = pd.to_datetime(trace["month"])
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    colors = ["#c0392b" if a else "#9aa5b1" for a in trace["alerted"]]
    ax.bar(months, trace["complaints"], width=20, color=colors)
    ax.set_ylabel("Complaints filed")
    ax.set_ylim(0, trace["complaints"].max() * 1.3)
    ax.set_title(
        "Hyundai Ioniq 5 electrical complaints, Jan 2023 to Mar 2024 (red = in the new-problem alerts)",
        fontsize=10,
        loc="left",
    )
    for when, label in (
        (INVESTIGATION_OPENED, "NHTSA opens\ninvestigation"),
        (RECALL_FILED, "Recall filed"),
    ):
        x = pd.Timestamp(when + "-08")
        ax.axvline(x, color="#34495e", linestyle="--", linewidth=1)
        ax.text(
            x,
            ax.get_ylim()[1] * 0.97,
            label,
            va="top",
            ha="right",
            fontsize=8,
            color="#34495e",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    first = trace[trace["alerted"]].iloc[0] if trace["alerted"].any() else None
    if first is not None:
        ax.annotate(
            f"First alert: {first['month']}\nrank {first['rank']} of {first['quiet_series']}",
            xy=(pd.Timestamp(first["month"]), first["complaints"]),
            xytext=(
                pd.Timestamp(first["month"]) - pd.DateOffset(days=40),
                ax.get_ylim()[1] * 0.6,
            ),
            fontsize=8,
            arrowprops={"arrowstyle": "->", "color": "#c0392b"},
        )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def plot(trace: pd.DataFrame, path: Path = OUT_PNG) -> None:
    """Save the case-study chart as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = figure(trace)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    trace = complaint_only_ranks(pd.read_parquet(PANEL))
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    first = trace[trace["alerted"]]["month"].min() if trace["alerted"].any() else None
    OUT_JSON.write_text(
        json.dumps(
            {
                "series": " ".join(SERIES),
                "recall": "24V204000",
                "recall_filed": RECALL_FILED,
                "investigation_opened": INVESTIGATION_OPENED,
                "first_alert": first,
                "list_b_size": LIST_B_SIZE,
                "months": trace.to_dict(orient="records"),
            },
            indent=2,
        )
    )
    plot(trace)
    print(trace.to_string(index=False))
    print(
        f"\nfirst alert: {first}; investigation opened {INVESTIGATION_OPENED}; recall filed {RECALL_FILED}"
    )


if __name__ == "__main__":
    main()
