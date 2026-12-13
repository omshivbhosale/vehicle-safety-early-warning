import json

import duckdb
import pytest

from agent.agent import run_agent
from agent.llm import load_api_key
from agent.tools import (
    TOOL_SCHEMAS,
    count_complaints,
    dispatch,
    get_current_alerts,
    search_complaints,
    vehicle_risk_history,
)


def _make_parquet(tmp_path):
    path = tmp_path / "complaints.parquet"
    con = duckdb.connect()
    con.sql(
        """
        CREATE TABLE c AS SELECT * FROM (VALUES
            ('FORD', 'F150', 2004.0, 'AIR BAGS', DATE '2005-01-03', 'airbag light stays on'),
            ('FORD', 'F150', 2004.0, 'AIR BAGS', DATE '2006-02-01', 'air bag did not deploy'),
            ('FORD', 'ESCAPE', 2005.0, 'TIRES', DATE '2005-03-01', 'tire lost pressure'),
            ('KIA', 'SEPHIA', 1998.0, 'ENGINE', DATE '2005-01-03', 'engine stalls')
        ) AS t(MAKE, MODEL, YEAR, COMPONENT, FAILDATE_DT, CDESCR)
        """
    )
    con.sql(f"COPY c TO '{path}' (FORMAT PARQUET)")
    con.close()
    return path


def test_count_complaints_filters(tmp_path):
    path = _make_parquet(tmp_path)

    assert count_complaints("ford", path=path) == 3
    assert count_complaints("Ford", model="f150", path=path) == 2
    assert (
        count_complaints("FORD", component="AIR BAGS", since="2006-01-01", path=path)
        == 1
    )


def test_search_complaints_finds_text(tmp_path):
    path = _make_parquet(tmp_path)
    hits = search_complaints("air", path=path)

    assert len(hits) == 2
    assert all("air" in h["description"].lower() for h in hits)


def test_tool_schemas_name_every_dispatch_target():
    names = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    assert names == {
        "count_complaints",
        "search_complaints",
        "predict_component",
        "get_current_alerts",
        "vehicle_risk_history",
    }


def test_dispatch_returns_error_for_unknown_tool():
    assert json.loads(dispatch("nope", {})) == {"error": "Unknown tool: nope"}


def test_load_api_key_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("# comment\nGROQ_API_KEY=test-key-123\n")

    assert load_api_key(env) == "test-key-123"


def test_load_api_key_raises_when_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError):
        load_api_key(tmp_path / "missing.env")


def test_run_agent_calls_tool_then_answers():
    replies = [
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "count_complaints",
                        "arguments": json.dumps({"make": "FORD"}),
                    },
                }
            ],
        },
        {"content": "Ford has 3 complaints.", "tool_calls": None},
    ]
    seen_tool_results = []

    def fake_chat(messages, tools):
        return replies.pop(0)

    def fake_tool(name, args):
        seen_tool_results.append((name, args))
        return json.dumps({"count": 3})

    answer = run_agent("How many Ford complaints?", fake_chat, fake_tool, TOOL_SCHEMAS)

    assert answer == "Ford has 3 complaints."
    assert seen_tool_results == [("count_complaints", {"make": "FORD"})]


def test_run_agent_stops_at_step_limit():
    def always_tool(messages, tools):
        return {
            "content": None,
            "tool_calls": [
                {"id": "c", "function": {"name": "count_complaints", "arguments": "{}"}}
            ],
        }

    answer = run_agent(
        "loop", always_tool, lambda n, a: "{}", TOOL_SCHEMAS, max_steps=2
    )

    assert answer.startswith("Stopped")


def _make_alerts(tmp_path):
    path = tmp_path / "current_alerts.json"
    rows = [
        {
            "LIST": "A",
            "RANK": 1,
            "MAKE": "FORD",
            "MODEL": "F-150",
            "COMP": "POWER TRAIN",
            "SCORE": 0.6,
            "c3": 200,
            "prior_recalls": 20,
            "inv_open": 1,
        },
        {
            "LIST": "B",
            "RANK": 2,
            "MAKE": "HONDA",
            "MODEL": "ACCORD",
            "COMP": "ENGINE",
            "SCORE": 0.4,
            "c3": 30,
            "prior_recalls": 1,
            "inv_open": 1,
        },
        {
            "LIST": "B",
            "RANK": 1,
            "MAKE": "HONDA",
            "MODEL": "PASSPORT",
            "COMP": "ENGINE",
            "SCORE": 0.5,
            "c3": 25,
            "prior_recalls": 0,
            "inv_open": 2,
        },
    ]
    path.write_text(
        json.dumps({"month": "2026-12-01", "alerts": rows, "complaints": []})
    )
    return path


def test_get_current_alerts_filters_and_orders_new_problems_first(tmp_path):
    path = _make_alerts(tmp_path)

    result = get_current_alerts(path=path)
    assert result["month"] == "2026-12"
    assert [a["model"] for a in result["alerts"]] == ["PASSPORT", "ACCORD", "F-150"]
    assert [a["model"] for a in get_current_alerts("A", path=path)["alerts"]] == [
        "F-150"
    ]
    assert len(get_current_alerts(make="honda", limit=1, path=path)["alerts"]) == 1


def test_get_current_alerts_explains_missing_file(tmp_path):
    with pytest.raises(RuntimeError):
        get_current_alerts(path=tmp_path / "missing.json")


def test_vehicle_risk_history_sums_recent_months(tmp_path):
    path = tmp_path / "panel.parquet"
    con = duckdb.connect()
    con.sql(
        """
        CREATE TABLE p AS SELECT * FROM (VALUES
            ('HONDA', 'PASSPORT', 'ENGINE', DATE '2026-09-01', 5.0, 0.0, 0.0),
            ('HONDA', 'PASSPORT', 'ENGINE', DATE '2026-11-01', 7.0, 0.0, 1.0),
            ('HONDA', 'PASSPORT', 'ENGINE', DATE '2026-12-01', 3.0, 0.0, 1.0),
            ('HONDA', 'PASSPORT', 'AIR BAGS', DATE '2020-07-01', 2.0, 1.0, 0.0),
            ('HONDA', 'PASSPORT', 'AIR BAGS', DATE '2026-12-01', 1.0, 0.0, 0.0)
        ) AS t(MAKE, MODEL, COMP, MONTH, COMPLAINTS, RECALLS, inv_open)
        """
    )
    con.sql(f"COPY p TO '{path}' (FORMAT PARQUET)")
    con.close()

    result = vehicle_risk_history("honda", "passport", path=path)
    engine = next(c for c in result["components"] if c["component"] == "ENGINE")
    airbags = next(c for c in result["components"] if c["component"] == "AIR BAGS")
    assert engine["complaints_last_3_months"] == 10  # Nov + Dec
    assert engine["complaints_last_12_months"] == 15
    assert engine["open_investigations"] == 1
    assert airbags["recalls_since_2010"] == 1
    assert airbags["last_recall_month"] == "2020-07"


def test_component_names_match_loosely(tmp_path):
    path = _make_parquet(tmp_path)
    assert count_complaints("FORD", component="air-bags", path=path) == 2
    assert count_complaints("FORD", component="Airbags", path=path) == 2

    panel = tmp_path / "panel.parquet"
    con = duckdb.connect()
    con.sql(
        """
        CREATE TABLE p AS SELECT * FROM (VALUES
            ('FORD', 'F-150', 'POWER TRAIN', DATE '2026-12-01', 9.0, 0.0, 1.0),
            ('FORD', 'F-150', 'SERVICE BRAKES', DATE '2026-12-01', 4.0, 0.0, 0.0),
            ('FORD', 'F-150', 'PARKING BRAKE', DATE '2026-12-01', 1.0, 0.0, 0.0)
        ) AS t(MAKE, MODEL, COMP, MONTH, COMPLAINTS, RECALLS, inv_open)
        """
    )
    con.sql(f"COPY p TO '{panel}' (FORMAT PARQUET)")
    con.close()

    power = vehicle_risk_history("Ford", "F-150", component="Powertrain", path=panel)
    assert [c["component"] for c in power["components"]] == ["POWER TRAIN"]
    brakes = vehicle_risk_history(
        "Ford", "F-150", component="service brakes", path=panel
    )
    assert [c["component"] for c in brakes["components"]] == ["SERVICE BRAKES"]
    # "brake" matches two components, so it is not guessed
    assert (
        vehicle_risk_history("Ford", "F-150", component="brake", path=panel)[
            "components"
        ]
        == []
    )
    assert (
        vehicle_risk_history("Ford", "F-150", component="wipers", path=panel)[
            "components"
        ]
        == []
    )


def test_model_names_match_loosely(tmp_path):
    panel = tmp_path / "panel.parquet"
    con = duckdb.connect()
    con.sql(
        """
        CREATE TABLE p AS SELECT * FROM (VALUES
            ('FORD', 'F-250', 'ENGINE', DATE '2026-12-01', 2.0, 0.0, 0.0),
            ('FORD', 'F-250 SD', 'ENGINE', DATE '2026-12-01', 5.0, 0.0, 0.0),
            ('FORD', 'F-250 SD', 'BACK OVER PREVENTION', DATE '2026-12-01', 3.0, 0.0, 1.0),
            ('FORD', 'F-350 SD', 'ENGINE', DATE '2026-12-01', 4.0, 0.0, 0.0)
        ) AS t(MAKE, MODEL, COMP, MONTH, COMPLAINTS, RECALLS, inv_open)
        """
    )
    con.sql(f"COPY p TO '{panel}' (FORMAT PARQUET)")
    con.close()

    # exact model wins when it has the component
    assert (
        vehicle_risk_history("Ford", "F-250", "engine", path=panel)["model"] == "F-250"
    )
    # the component only exists on the longer name, so that one is used and noted
    backover = vehicle_risk_history("Ford", "F-250", "Back Over Prevention", path=panel)
    assert backover["model"] == "F-250 SD"
    assert backover["components"][0]["open_investigations"] == 1
    assert "note" in backover
    # spaces and hyphens do not matter
    assert vehicle_risk_history("Ford", "f250sd", path=panel)["model"] == "F-250 SD"
    # an unknown model returns nothing rather than a guess
    assert vehicle_risk_history("Ford", "Ranger", path=panel)["components"] == []
