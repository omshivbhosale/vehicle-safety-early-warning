import numpy as np
import pandas as pd

from models.early_warning.recall_model import (
    FEATURES,
    METHODS,
    attach_series_ids,
    backtest,
    build_panel,
    complaint_months,
    evaluate_alerts,
    is_quiet,
    months_between,
    recall_events,
    two_list_alerts,
)


def complaints_frame() -> pd.DataFrame:
    rows = []
    # Series A: 1 complaint a month, then a surge in Mar-Apr 2015.
    for month in pd.date_range("2014-01-01", "2015-06-01", freq="MS"):
        n = (
            8
            if month in (pd.Timestamp("2015-03-01"), pd.Timestamp("2015-04-01"))
            else 1
        )
        for i in range(n):
            rows.append(
                (
                    "FORD",
                    "F-150",
                    2013,
                    "SERVICE BRAKES, HYDRAULIC",
                    month,
                    "Y" if i == 0 else "N",
                )
            )
    # Series B: steady, never recalled.
    for month in pd.date_range("2014-01-01", "2015-06-01", freq="MS"):
        rows.append(("HONDA", "CIVIC", 2012, "AIR BAGS", month, "N"))
    df = pd.DataFrame(
        rows, columns=["MAKE", "MODEL", "YEAR", "COMPONENT", "DAY", "CRASH"]
    )
    df["ODINO"] = [str(i) for i in range(len(df))]
    df["DATEA"] = df["DAY"].dt.strftime("%Y%m%d")
    df["FIRE"] = "N"
    df["INJURED"] = "0"
    df["YEAR"] = df["YEAR"].astype(str)
    return df.drop(columns="DAY")


def recalls_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CAMPNO": ["15V100000", "15V100000", "99E000001"],
            "MAKETXT": ["FORD", "FORD", "ACME"],
            "MODELTXT": ["F-150", "F-150", "TIRE"],
            "COMPNAME": [
                "SERVICE BRAKES, HYDRAULIC:FOUNDATION",
                "SERVICE BRAKES, HYDRAULIC",
                "TIRES",
            ],
            "RCLTYPECD": ["V", "V", "E"],
            "RCDATE": ["20150520", "20150520", "20150101"],
        }
    )


def test_complaint_months_counts_by_filing_month_and_merges_components():
    monthly = complaint_months(complaints_frame(), start="2014-01-01")
    ford = monthly[monthly["MAKE"] == "FORD"]
    march = ford[ford["MONTH"] == pd.Timestamp("2015-03-01")].iloc[0]

    assert set(monthly["COMP"]) == {"SERVICE BRAKES", "AIR BAGS"}
    assert march["COMPLAINTS"] == 8
    assert march["CRASH"] == 1


def test_recall_events_keeps_vehicle_recalls_once_per_campaign():
    events = recall_events(recalls_frame())
    assert len(events) == 1
    assert events.iloc[0]["COMP"] == "SERVICE BRAKES"
    assert events.iloc[0]["MONTH"] == pd.Timestamp("2015-05-01")


def panel_and_events(horizon: int = 3):
    monthly = complaint_months(complaints_frame(), start="2014-01-01")
    events = recall_events(recalls_frame())
    panel = build_panel(
        monthly,
        events,
        min_complaints=10,
        horizon=horizon,
        end=pd.Timestamp("2015-12-01"),
    )
    return panel, attach_series_ids(events, panel)


def test_label_marks_months_before_the_recall_only():
    panel, _ = panel_and_events(horizon=3)
    ford = panel[panel["MAKE"] == "FORD"].set_index("MONTH")

    assert ford.loc["2015-02-01", "LABEL"] == 1.0  # recall in May is 3 months ahead
    assert ford.loc["2015-04-01", "LABEL"] == 1.0
    assert ford.loc["2015-01-01", "LABEL"] == 0.0  # 4 months ahead: outside the window
    assert (
        ford.loc["2015-05-01", "LABEL"] == 0.0
    )  # the recall month itself is not "future"
    assert np.isnan(ford.loc["2015-10-01", "LABEL"])  # last 3 months: future unknown


def test_features_use_only_the_past():
    panel, _ = panel_and_events()
    ford = panel[panel["MAKE"] == "FORD"].set_index("MONTH")

    assert ford.loc["2015-03-01", "c1"] == 8
    assert ford.loc["2015-02-01", "c3"] == 3  # the surge has not happened yet
    assert ford.loc["2015-05-01", "prior_recalls"] == 1
    assert ford.loc["2015-04-01", "prior_recalls"] == 0
    assert ford.loc["2015-07-01", "months_since_recall"] == 2
    assert set(FEATURES) <= set(panel.columns)


def test_rows_continue_after_complaints_stop():
    panel, _ = panel_and_events()
    honda = panel[panel["MAKE"] == "HONDA"]
    assert honda["MONTH"].max() == pd.Timestamp("2015-12-01")
    assert honda.loc[honda["MONTH"] == pd.Timestamp("2015-12-01"), "c1"].iloc[0] == 0


def test_evaluate_alerts_counts_caught_recall_and_lead_time():
    panel, events = panel_and_events(horizon=3)
    scored = panel.assign(score=panel["c3"])  # FORD outranks HONDA during the surge
    result = evaluate_alerts(
        scored,
        "score",
        events,
        (pd.Timestamp("2015-01-01"), pd.Timestamp("2015-03-01")),
        k=1,
        horizon=3,
    )
    assert result["recalls"] == 1
    assert result["recalls_caught"] == 1
    assert result["median_lead_months"] == 3  # first alert Feb 2015, recall May 2015


def test_months_between():
    later = pd.Series(pd.to_datetime(["2015-05-01"]))
    earlier = pd.Series(pd.to_datetime(["2014-11-01"]))
    assert months_between(later, earlier).iloc[0] == 6


def test_backtest_runs_and_reports_all_methods():
    rng = np.random.default_rng(0)
    months = pd.date_range("2012-01-01", "2016-12-01", freq="MS")
    rows = []
    for s in range(40):
        recalled = s < 10
        for i, m in enumerate(months):
            rate = 2 + (6 if recalled and 20 <= i % 24 < 23 else 0)
            rows.append(("MK", f"M{s}", "ENGINE", m, rng.poisson(rate)))
    monthly = pd.DataFrame(
        rows, columns=["MAKE", "MODEL", "COMP", "MONTH", "COMPLAINTS"]
    )
    for col in ["CRASH", "FIRE", "INJURED", "AGE_SUM", "AGE_N"]:
        monthly[col] = 0
    ev = [("MK", f"M{s}", "ENGINE", m) for s in range(10) for m in months[23::24]]
    events = pd.DataFrame(ev, columns=["MAKE", "MODEL", "COMP", "MONTH"])
    panel = build_panel(monthly, events, min_complaints=10, horizon=3)
    result = backtest(
        panel, attach_series_ids(events, panel), years=[2015], k=5, horizon=3
    )

    row = result["per_year"].iloc[0]
    for method in METHODS:
        assert 0.0 <= row[f"{method}_precision_at_k"] <= 1.0
    assert abs(result["importance"].sum() - 1) < 1e-6
    assert set(result["scores"].columns) == {"SID", "MONTH", "model", "model_new"}
    assert set(result["two_list_alerts"]["LIST"]) <= {"A", "B"}


def test_text_signals_count_complaints_that_mention_them():
    df = complaints_frame()
    df["CDESCR"] = "car was fine"
    df.loc[df.index[:3], "CDESCR"] = "Smoke came from the dash and the engine STALLED"
    monthly = complaint_months(df, start="2014-01-01")

    assert monthly["kw_fire"].sum() == 3
    assert monthly["kw_stall"].sum() == 3
    assert monthly["kw_no_deploy"].sum() == 0
    panel = build_panel(monthly, recall_events(recalls_frame()), min_complaints=10)
    assert {"kw_fire3", "text_severe_share3"} <= set(panel.columns)


def test_new_problem_flag_needs_a_quiet_gap():
    monthly = complaint_months(complaints_frame(), start="2014-01-01")
    events = pd.DataFrame(
        {
            "MAKE": ["FORD", "FORD"],
            "MODEL": ["F-150", "F-150"],
            "COMP": ["SERVICE BRAKES", "SERVICE BRAKES"],
            "MONTH": pd.to_datetime(["2014-06-01", "2015-03-01"]),
        }
    )
    panel = build_panel(monthly, events, min_complaints=10)
    ford = panel[(panel["MAKE"] == "FORD") & (panel["RECALLS"] > 0)].set_index("MONTH")

    assert bool(ford.loc["2014-06-01", "NEW_PROBLEM"])  # first recall ever
    assert not bool(ford.loc["2015-03-01", "NEW_PROBLEM"])  # 9 months after another
    flagged = attach_series_ids(events, panel)
    assert flagged["NEW_PROBLEM"].tolist() == [True, False]


def test_two_list_alerts_split_the_budget_by_recall_history():
    scored = pd.DataFrame(
        {
            "SID": [1, 2, 3, 4],
            "MONTH": pd.to_datetime(["2020-01-01"] * 4),
            "months_since_recall": [3.0, 5.0, np.nan, 40.0],
            "a": [0.9, 0.8, 0.99, 0.95],
            "b": [0.0, 0.0, 0.2, 0.7],
            "LABEL": [1.0, 0.0, 0.0, 1.0],
            "c3": [5, 5, 5, 5],
        }
    )
    assert is_quiet(scored).tolist() == [False, False, True, True]
    alerts = two_list_alerts(scored, "a", "b", k=2)
    assert dict(zip(alerts["SID"], alerts["LIST"])) == {1: "A", 4: "B"}


def test_investigation_features_use_open_and_close_dates_only():
    from models.early_warning.recall_model import investigation_events

    raw = pd.DataFrame(
        {
            "ACTION_NUMBER": ["PE15001", "PE15001", "EA14002"],
            "MAKE": ["FORD", "FORD", "HONDA"],
            "MODEL": ["F-150", "F-150", "CIVIC"],
            "YEAR": ["2013", "2014", "2012"],
            "COMPNAME": [
                "SERVICE BRAKES, HYDRAULIC",
                "SERVICE BRAKES, HYDRAULIC",
                "AIR BAGS",
            ],
            "ODATE": ["20150115", "20150115", "20130301"],
            "CDATE": ["20150410", "20150410", ""],
            "CAMPNO": ["15V100000", "15V100000", ""],
        }
    )
    inv = investigation_events(raw)
    assert len(inv) == 2  # one row per investigation and series
    assert "CAMPNO" not in inv.columns  # the outcome is never used

    monthly = complaint_months(complaints_frame(), start="2014-01-01")
    panel = build_panel(
        monthly,
        recall_events(recalls_frame()),
        min_complaints=10,
        end=pd.Timestamp("2015-12-01"),
        investigations=inv,
    )
    ford = panel[panel["MAKE"] == "FORD"].set_index("MONTH")
    honda = panel[panel["MAKE"] == "HONDA"].set_index("MONTH")

    assert ford.loc["2014-12-01", "inv_open"] == 0
    assert ford.loc["2015-01-01", "inv_open"] == 1
    assert ford.loc["2015-04-01", "inv_open"] == 1  # closed during April
    assert ford.loc["2015-05-01", "inv_open"] == 0
    assert ford.loc["2015-03-01", "inv_opened6"] == 1
    assert ford.loc["2015-03-01", "months_since_inv"] == 2
    # Opened before the panel starts and never closed: open in every month.
    assert (honda["inv_open"] == 1).all()
    assert (honda["make_comp_inv_open"] == 1).all()


def test_current_alerts_scores_the_latest_month_in_two_lists(tmp_path):
    from models.early_warning.recall_model import current_alerts, recent_complaints

    rng = np.random.default_rng(0)
    months = pd.date_range("2012-01-01", "2016-12-01", freq="MS")
    rows = []
    for s in range(40):
        for i, m in enumerate(months):
            rate = 2 + (6 if s < 10 and 20 <= i % 24 < 23 else 0)
            rows.append(("MK", f"M{s}", "ENGINE", m, rng.poisson(rate)))
    monthly = pd.DataFrame(
        rows, columns=["MAKE", "MODEL", "COMP", "MONTH", "COMPLAINTS"]
    )
    for col in ["CRASH", "FIRE", "INJURED", "AGE_SUM", "AGE_N"]:
        monthly[col] = 0
    ev = [("MK", f"M{s}", "ENGINE", m) for s in range(10) for m in months[23::24]]
    events = pd.DataFrame(ev, columns=["MAKE", "MODEL", "COMP", "MONTH"])
    panel = build_panel(monthly, events, min_complaints=10, horizon=3)

    alerts = current_alerts(panel, k=6, horizon=3, save_dir=tmp_path / "models")
    assert (alerts["MONTH"] == months[-1]).all()
    saved = sorted(p.name for p in (tmp_path / "models").iterdir())
    assert saved == ["list_a_model.txt", "list_b_model.txt", "manifest.json"]
    assert len(alerts) == 6
    assert set(alerts["LIST"]) <= {"A", "B"}
    assert alerts.groupby("LIST")["RANK"].min().eq(1).all()
    # every alert carries up to 3 reasons, each one raising its score
    assert alerts["REASONS"].map(len).between(1, 3).all()
    assert all(r["impact"] > 0 for rs in alerts["REASONS"] for r in rs)
    assert (alerts["WHY"].str.len() > 0).all()

    # the saved models give the same scores and reasons as the in-memory ones
    import json

    from models.early_warning.explain import explain_saved_alerts

    path = tmp_path / "current_alerts.json"
    plain = alerts.drop(columns=["REASONS", "WHY"]).astype({"MONTH": str})
    path.write_text(
        json.dumps(
            {"month": str(months[-1].date()), "alerts": plain.to_dict("records")}
        )
    )
    panel_path = tmp_path / "panel.parquet"
    panel.to_parquet(panel_path)
    again = explain_saved_alerts(path, panel_path, tmp_path / "models")
    assert again["WHY"].tolist() == alerts["WHY"].tolist()

    complaints = pd.DataFrame(
        {
            "MAKE": ["MK", "MK"],
            "MODEL": [alerts["MODEL"].iloc[0]] * 2,
            "COMPONENT": ["ENGINE AND ENGINE COOLING", "ENGINE"],
            "DATEA": ["20161115", "20100101"],
            "CDESCR": ["engine stalled on highway", "old complaint"],
        }
    )
    texts = recent_complaints(complaints, alerts)
    assert texts["CDESCR"].tolist() == ["engine stalled on highway"]


def test_two_list_alerts_skip_series_without_recent_complaints():
    scored = pd.DataFrame(
        {
            "SID": [1, 2],
            "MONTH": pd.to_datetime(["2020-01-01"] * 2),
            "months_since_recall": [3.0, 4.0],
            "a": [0.99, 0.5],
            "b": [0.0, 0.0],
            "LABEL": [0.0, 0.0],
            "c3": [0, 10],  # series 1: high score from recall history, no complaints
        }
    )
    alerts = two_list_alerts(scored, "a", "b", k=2)
    assert alerts["SID"].tolist() == [2]


def test_new_problem_alerts_do_not_repeat_a_series_too_soon():
    from models.early_warning.recall_model import new_problem_alerts

    months = pd.date_range("2020-01-01", periods=4, freq="MS")
    scored = pd.DataFrame(
        [(s, m, 1 - s / 10) for m in months for s in (1, 2, 3)],
        columns=["SID", "MONTH", "score"],
    )
    picked = new_problem_alerts(scored, "score", k=1, gap=2)
    assert picked["SID"].tolist() == [1, 2, 3, 1]
    assert new_problem_alerts(scored, "score", k=1, gap=0)["SID"].tolist() == [1] * 4

    earlier = pd.DataFrame({"SID": [1], "MONTH": ["2019-12-01"]})
    picked = new_problem_alerts(scored, "score", k=1, gap=2, history=earlier)
    assert picked["SID"].tolist() == [2, 3, 1, 2]


def test_peer_recalls_count_other_vehicles_only_and_never_the_future():
    from models.early_warning.recall_model import add_peer_recalls

    months = pd.date_range("2020-01-01", periods=14, freq="MS")
    rows = [
        (sid, "FORD", model, "ENGINE", m)
        for sid, model in enumerate(("F-150", "EDGE"))
        for m in months
    ]
    panel = pd.DataFrame(rows, columns=["SID", "MAKE", "MODEL", "COMP", "MONTH"])
    recalled = (panel["MODEL"] == "EDGE") & (panel["MONTH"] == "2020-02-01")
    panel["RECALLS"] = recalled.astype(float)
    out = add_peer_recalls(panel)

    f150 = out[out["MODEL"] == "F-150"]["peer_make_comp12"].tolist()
    assert f150 == [0] + [1] * 12 + [0]  # from the recall month, for 12 months
    assert (out[out["MODEL"] == "EDGE"]["peer_make_comp12"] == 0).all()  # not its own
    assert (out["peer_model12"] == 0).all()
