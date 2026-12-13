import json

import pandas as pd

from reports import tableau_export as te


def test_export_writes_every_table(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "results").mkdir(parents=True)
    (data / "processed").mkdir()
    pd.DataFrame(
        {
            "MAKE": ["MK"] * 3, "MODEL": ["M1"] * 3, "COMP": ["ENGINE"] * 3,
            "MONTH": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01"]),
            "COMPLAINTS": [3, 0, 2], "CRASH": [1, 0, 0], "FIRE": [0, 0, 0],
            "INJURED": [0, 0, 0], "RECALLS": [0, 0, 0], "inv_open": [0, 0, 0],
        }
    ).to_parquet(data / "processed" / "recall_panel.parquet")  # fmt: skip
    reason = {
        "feature": "c3",
        "value": 3.0,
        "impact": 0.5,
        "text": "3 complaints in 3 mo",
    }
    alert = {"MONTH": "2020-02-01", "LIST": "B", "RANK": 1, "MAKE": "MK", "MODEL": "M1",
             "COMP": "ENGINE", "SCORE": 0.2, "c3": 3, "crash3": 1, "prior_recalls": 0,
             "inv_open": 0, "WHY": reason["text"], "REASONS": [reason]}  # fmt: skip
    (data / "results" / "current_alerts.json").write_text(
        json.dumps({"month": "2020-02-01", "alerts": [alert], "complaints": []})
    )
    year = {"year": 2020}
    for method in te.METHOD_NAMES:
        for field in (
            "precision_at_k",
            "recalls",
            "recalls_caught",
            "recall_catch_rate",
            "new_recalls",
            "new_caught",
            "new_catch_rate",
            "median_lead_months",
        ):
            year[f"{method}_{field}"] = 1  # fmt: skip
    (data / "results" / "early_warning_recall_final.json").write_text(
        json.dumps(
            {
                "panel": {"positive_rate": 0.04},
                "per_year": [year],
                "importance": {"c3": 1.0},
                "importance_new": {"c3": 1.0},
                "examples": [
                    {
                        "MAKE": "MK",
                        "MODEL": "M1",
                        "COMP": "ENGINE",
                        "CAMPNO": "20V1",
                        "FIRST_ALERT": "2020-01-01",
                        "RECALL_MONTH": "2020-06-01",
                        "LEAD": "5",
                    }
                ],
            }
        )
    )
    (data / "results" / "case_study_ioniq5.json").write_text(
        json.dumps(
            {
                "recall": "24V204000",
                "recall_filed": "2024-03",
                "investigation_opened": "2023-06",
                "first_alert": "2023-03",
                "list_b_size": 25,
                "months": [
                    {
                        "month": "2023-03",
                        "complaints": 10,
                        "complaints_last_3_months": 14,
                        "rank": 5,
                        "quiet_series": 1196,
                        "alerted": True,
                    }
                ],
            }
        )
    )
    (data / "results" / "classifier_distilbert_full.json").write_text(
        json.dumps({"per_label": [{"label": "ENGINE", "f1": 0.8, "support": 10}]})
    )
    monkeypatch.setattr(te, "DATA", data)
    rows = te.main(tmp_path / "out")
    # the empty month and the partial last month are dropped
    assert rows["complaints_monthly"] == 1
    assert rows["top_components"] == 1
    assert rows["precision_by_year"] == 4  # 3 methods + random
    assert rows["alert_reasons"] == 1
    alerts = pd.read_csv(tmp_path / "out" / "alerts_current.csv")
    assert alerts.loc[0, "reason_1"] == "3 complaints in 3 mo"
    case = pd.read_csv(tmp_path / "out" / "ioniq5_case_study.csv")
    assert case.loc[0, "event"] == "First list B alert"
