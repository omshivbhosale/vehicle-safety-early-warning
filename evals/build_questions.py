"""Build the agent evaluation set: 50 questions that cover all five agent tools.

Every expected answer is computed from the data, not from the agent's tools:
- counts from the cleaned complaints,
- alert lists from this month's alerts file,
- risk history from the monthly early-warning table,
- components from NHTSA's own labels on complaints filed after the classifier's
  training period,
- five "no data" questions about a make that does not exist.

Run after models.early_warning.run_recall (it needs the alerts and the table):
    python -m evals.build_questions
"""

import json
from pathlib import Path

import duckdb
import pandas as pd

from agent.tools import ALERTS_PATH, COMPLAINTS_PATH, PANEL_PATH

OUT = Path(__file__).parent / "questions.json"
FAKE_MAKE = "ZEPHYRMOTORS"
CLASSIFIER_TEST_START = (
    "2021-11-10"  # complaints filed on or after this were never trained on
)
COUNT_PAIRS = [
    ("FORD", "ENGINE"), ("CHEVROLET", "AIR BAGS"), ("DODGE", "STEERING"), ("TOYOTA", "SERVICE BRAKES"),
    ("HONDA", "AIR BAGS"), ("JEEP", "STEERING"), ("NISSAN", "ENGINE"), ("HYUNDAI", "ENGINE"),
    ("KIA", "AIR BAGS"), ("GMC", "SERVICE BRAKES"),
]  # fmt: skip


def merged(component: str) -> str:
    """Same label merging as the classifier (brakes, engine and fuel variants)."""
    name = component.strip().upper()
    for prefix, label in (
        ("SERVICE BRAKES", "SERVICE BRAKES"),
        ("ENGINE", "ENGINE"),
        ("FUEL", "FUEL SYSTEM"),
    ):
        if name.startswith(prefix):
            return label
    return name


def build(
    alerts_path: Path = ALERTS_PATH,
    panel_path: Path = PANEL_PATH,
    complaints_path: Path = COMPLAINTS_PATH,
    classes: list[str] | None = None,
) -> list[dict]:
    items: list[dict] = []

    def add(kind: str, question: str, expected) -> None:
        items.append(
            {
                "id": len(items) + 1,
                "type": kind,
                "question": question,
                "expected": expected,
            }
        )

    src = f"read_parquet('{complaints_path}')"
    con = duckdb.connect()

    # 1. Counts (10)
    for make, comp in COUNT_PAIRS:
        n = con.execute(
            f"SELECT COUNT(*) FROM {src} WHERE MAKE = ? AND COMPONENT = ?", [make, comp]
        ).fetchone()[0]
        add("count", f"How many {comp} complaints are there for {make}?", int(n))

    # 2. Alert lists (10): 5 from each list
    alerts = pd.DataFrame(json.loads(Path(alerts_path).read_text())["alerts"])
    for code in ("A", "B"):
        for _, a in (
            alerts[alerts["LIST"] == code].sort_values("RANK").head(5).iterrows()
        ):
            add(
                "alert_list",
                f"This month, is the {a.MAKE} {a.MODEL} {a.COMP} alert in list A or list B?",
                code,
            )

    # 3. Risk history (15), computed straight from the monthly table
    panel = pd.read_parquet(panel_path)
    latest = panel["MONTH"].max()
    recent = panel[panel["MONTH"] > latest - pd.DateOffset(months=3)]
    keys = ["MAKE", "MODEL", "COMP"]
    stats = (
        panel.groupby(keys)["RECALLS"]
        .sum()
        .rename("recalls")
        .to_frame()
        .join(recent.groupby(keys)["COMPLAINTS"].sum().rename("c3"))
        .join(panel[panel["MONTH"] == latest].set_index(keys)["inv_open"])
        .reset_index()
    )
    alerted = alerts.drop_duplicates(keys)[["LIST", "RANK"] + keys].merge(
        stats, on=keys
    )
    # Alternate list A and list B so both kinds of alerts are asked about.
    alerted["ORDER"] = alerted.groupby("LIST").cumcount()
    mixed = alerted.sort_values(["ORDER", "LIST"]).reset_index(drop=True)
    for _, s in mixed.head(5).iterrows():
        add(
            "history",
            f"How many recalls since 2010 does the {s.MAKE} {s.MODEL} {s.COMP} have?",
            int(s.recalls),
        )
    for _, s in mixed.iloc[5:10].iterrows():
        add(
            "history",
            f"How many complaints were filed in the last 3 months for the {s.MAKE} {s.MODEL} {s.COMP}?",
            int(s.c3),
        )
    # Investigation questions use alerted series that have at least one open
    # investigation, so "0" is never a free right answer.
    with_inv = alerted[alerted["inv_open"] > 0].sort_values("inv_open", ascending=False)
    for _, s in with_inv.head(5).iterrows():
        add(
            "history",
            f"How many NHTSA investigations are open right now for the {s.MAKE} {s.MODEL} {s.COMP}?",
            int(s.inv_open),
        )

    # 4. Classify (10): complaints filed after the classifier's training period, one label only
    rows = con.execute(
        f"""
        SELECT ODINO, any_value(CDESCR) AS text, list(DISTINCT COMPONENT) AS comps
        FROM {src}
        WHERE strptime(CAST(DATEA AS VARCHAR), '%Y%m%d') >= DATE '{CLASSIFIER_TEST_START}'
          AND length(CDESCR) > 80
        GROUP BY ODINO HAVING count(DISTINCT COMPONENT) = 1
        ORDER BY hash(ODINO) LIMIT 400
        """
    ).fetchall()
    allowed = set(classes or [])
    for _, text, comps in rows:
        label = merged(comps[0])
        if label == "UNKNOWN OR OTHER" or (allowed and label not in allowed):
            continue
        add(
            "classify",
            "Which vehicle component does this complaint describe? Answer with the component name only.\n\n"
            f"Complaint: {text[:500]}",
            label,
        )
        if sum(item["type"] == "classify" for item in items) == 10:
            break

    # 5. No data (5): the correct answer is that there is nothing, not an invented number
    for question in [
        f"Are there any alerts for {FAKE_MAKE} this month?",
        f"How many recalls since 2010 does the {FAKE_MAKE} ROADSTER ENGINE have?",
        f"What is the risk history of the {FAKE_MAKE} ROADSTER?",
        f"How many ENGINE complaints are there for {FAKE_MAKE}?",
        f"Is the {FAKE_MAKE} ROADSTER AIR BAGS alert in list A or list B this month?",
    ]:
        add("no_data", question, "none")
    return items


def model_classes() -> list[str]:
    """Labels the multi-label classifier knows (so classify questions are answerable)."""
    from pipelines.paths import CLASSIFIER

    config = json.loads((Path(CLASSIFIER) / "config.json").read_text())
    return [config["id2label"][str(i)] for i in range(len(config["id2label"]))]


if __name__ == "__main__":
    questions = build(classes=model_classes())
    assert len(questions) == 50, len(questions)
    OUT.write_text(json.dumps(questions, indent=2, ensure_ascii=False))
    print(f"wrote {len(questions)} questions to {OUT}")
    for q in questions[::7]:
        print(
            q["id"],
            q["type"],
            q["expected"],
            "|",
            q["question"][:90].replace("\n", " "),
        )
