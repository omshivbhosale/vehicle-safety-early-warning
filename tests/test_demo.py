import json

import pandas as pd

from pipelines.demo import HISTORY, PANEL_COLUMNS, RESULT_FILES, build


def test_demo_keeps_counts_and_only_recent_text(tmp_path):
    source, target = tmp_path / "data", tmp_path / "demo"
    (source / "results").mkdir(parents=True)
    (source / "processed").mkdir()
    for name in RESULT_FILES:
        (source / "results" / name).write_text(
            json.dumps(
                {"name": name, "best_checkpoint": "/Users/someone/x/checkpoint-5"}
            )
        )
    (source / "results" / HISTORY).write_text("MONTH,LIST\n")
    panel = pd.DataFrame({c: [1] for c in PANEL_COLUMNS} | {"EXTRA": [1]})
    panel.to_parquet(source / "processed" / "recall_panel.parquet")
    complaints = pd.DataFrame(
        {
            "MAKE": ["FORD", "FORD"],
            "MODEL": ["F-150", "F-150"],
            "YEAR": [2020.0, 2010.0],
            "COMPONENT": ["ENGINE", "ENGINE"],
            "FAILDATE_DT": pd.to_datetime(["2026-11-01", "2011-01-01"]),
            "DATEA": ["20261120", "20110105"],
            "CDESCR": ["recent text", "old text"],
            "VIN": ["x", "y"],
        }
    )
    complaints.to_parquet(source / "processed" / "complaints_clean.parquet")

    sizes = build(source, target)

    assert "results/current_alerts.json" in sizes
    saved = json.loads(
        (target / "results" / "classifier_distilbert_full.json").read_text()
    )
    assert saved["best_checkpoint"] == "data/distilbert_multilabel/checkpoint-5"
    slim = pd.read_parquet(target / "processed" / "complaints_clean.parquet")
    assert len(slim) == 2  # every complaint kept, so counts stay exact
    assert slim["CDESCR"].notna().sum() == 1  # only the recent text
    assert "VIN" not in slim.columns
    assert (
        list(pd.read_parquet(target / "processed" / "recall_panel.parquet").columns)
        == PANEL_COLUMNS
    )
