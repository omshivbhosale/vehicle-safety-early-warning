"""Tools the agent can call: complaint counts and search, component prediction,
this month's recall-risk alerts, and a vehicle's risk history."""

import json
import re
from pathlib import Path

import duckdb

from pipelines import paths
from pipelines.normalize import normalize_make

COMPLAINTS_PATH = paths.COMPLAINTS
RESULTS_DIR = paths.RESULTS
ALERTS_PATH = paths.ALERTS
PANEL_PATH = paths.PANEL

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "count_complaints",
            "description": "Count complaints for a make, optionally narrowed by model, component, and start date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "make": {"type": "string"},
                    "model": {"type": "string"},
                    "component": {"type": "string"},
                    "since": {
                        "type": "string",
                        "description": (
                            "Start date as YYYY-MM-DD. Filters by the date the failure happened, not the "
                            "filing date. For complaints in the last 3 or 12 months for one make and model, "
                            "use vehicle_risk_history instead."
                        ),
                    },
                },
                "required": ["make"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_complaints",
            "description": "Find complaint descriptions that contain a word or phrase. Returns up to 5 examples.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "predict_component",
            "description": "Predict which vehicle component a complaint description is about.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_alerts",
            "description": (
                "This month's early-warning alerts: vehicle model/component series most likely "
                "to get a recall in the next 6 months. List B = possible new problems (no recall "
                "in 2 years), list A = follow-up risk (recent recall). Each alert includes "
                "why_flagged: the top 3 reasons behind its score. Alerts are risk signals, "
                "not confirmed defects."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "alert_list": {"type": "string", "enum": ["A", "B", "both"]},
                    "make": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 25},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vehicle_risk_history",
            "description": (
                "Recent complaints, recalls since 2010 and open NHTSA investigations for a make "
                "and model, by component."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "make": {"type": "string"},
                    "model": {"type": "string"},
                    "component": {"type": "string"},
                },
                "required": ["make", "model"],
            },
        },
    },
]


def _squash(text: str) -> str:
    """Upper-case letters and digits only, so "Powertrain" matches "POWER TRAIN"."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def _model_candidates(asked: str, known: list[str]) -> list[str]:
    """Stored model names for what was asked, ignoring spaces and hyphens: the exact
    name first, then names that start with it ("F-250" -> "F-250", "F-250 SD")."""
    wanted = _squash(asked)
    if not wanted:
        return []
    exact = [k for k in known if _squash(k) == wanted]
    longer = sorted(
        k for k in known if _squash(k).startswith(wanted) and k not in exact
    )
    return exact + longer


def _match_component(asked: str, known: list[str]) -> str | None:
    """Pick the stored component name for what was asked: exact (ignoring spaces), then contains."""
    wanted = _squash(asked)
    exact = [k for k in known if _squash(k) == wanted]
    if exact:
        return exact[0]
    partial = [k for k in known if wanted and wanted in _squash(k)]
    return partial[0] if len(partial) == 1 else None


def _files(path: Path) -> str:
    """The complaints file, plus the newer complaints the monthly refresh keeps next to it."""
    recent = Path(path).with_name(paths.RECENT_NAME)
    return str(
        Path(path).with_name("complaints_*.parquet") if recent.exists() else path
    )


def count_complaints(
    make: str,
    model: str | None = None,
    component: str | None = None,
    since: str | None = None,
    path: Path = COMPLAINTS_PATH,
) -> int:
    """Count complaints matching the filters."""
    sql = "SELECT COUNT(*) FROM read_parquet(?) WHERE MAKE = ?"
    params: list = [_files(path), normalize_make(make) or make.strip().upper()]
    if model:
        sql += " AND MODEL = ?"
        params.append(model.strip().upper())
    if component:
        sql += " AND regexp_replace(upper(COMPONENT), '[^A-Z0-9]', '', 'g') = ?"
        params.append(_squash(component))
    if since:
        sql += " AND FAILDATE_DT >= CAST(? AS DATE)"
        params.append(since)
    return int(duckdb.execute(sql, params).fetchone()[0])


def search_complaints(
    text: str, limit: int = 5, path: Path = COMPLAINTS_PATH
) -> list[dict]:
    """Return up to `limit` complaints whose description contains the text."""
    rows = duckdb.execute(
        "SELECT MAKE, MODEL, YEAR, COMPONENT, CAST(FAILDATE_DT AS VARCHAR), CDESCR "
        "FROM read_parquet(?) WHERE CDESCR ILIKE ? LIMIT ?",
        [_files(path), f"%{text}%", limit],
    ).fetchall()
    return [
        {
            "make": r[0],
            "model": r[1],
            "year": r[2],
            "component": r[3],
            "failure_date": r[4],
            "description": (r[5] or "")[:400],
        }
        for r in rows
    ]


_model_cache: dict = {}


def _classifier_cutoff(results_dir: Path = RESULTS_DIR) -> float:
    """The cutoff tuned on validation data for the multi-label model (0.5 if unknown)."""
    path = results_dir / "classifier_distilbert_full.json"
    if path.exists():
        return float(json.loads(path.read_text()).get("threshold", 0.5))
    return 0.5


def predict_component(text: str) -> dict:
    """Predict the component(s) a complaint is about with the fine-tuned DistilBERT model.

    The model is multi-label (one complaint can name several components): every label
    whose probability passes the cutoff tuned on validation data is predicted.
    """
    if not paths.classifier_available():
        raise RuntimeError(
            "The complaint classifier is not available in this deployment "
            "(it runs in the local version). Run: python -m models.classifier.run distilbert --tag full"
        )
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not _model_cache:
        model = AutoModelForSequenceClassification.from_pretrained(paths.CLASSIFIER)
        model.eval()
        _model_cache["tokenizer"] = AutoTokenizer.from_pretrained(paths.CLASSIFIER)
        _model_cache["model"] = model
        _model_cache["labels"] = [
            model.config.id2label[i] for i in range(model.config.num_labels)
        ]
        _model_cache["cutoff"] = _classifier_cutoff()

    inputs = _model_cache["tokenizer"](
        text, truncation=True, max_length=256, return_tensors="pt"
    )
    with torch.no_grad():
        probs = torch.sigmoid(_model_cache["model"](**inputs).logits[0])
    labels = _model_cache["labels"]
    top = torch.topk(probs, k=3)
    chosen = [
        labels[i] for i, p in enumerate(probs.tolist()) if p >= _model_cache["cutoff"]
    ]
    return {
        "top_components": [
            {"component": labels[int(i)], "probability": round(float(p), 3)}
            for p, i in zip(top.values, top.indices)
        ],
        "predicted_components": chosen or [labels[int(top.indices[0])]],
    }


def get_current_alerts(
    alert_list: str = "both",
    make: str | None = None,
    limit: int = 10,
    path: Path = ALERTS_PATH,
) -> dict:
    """This month's alerts from the early-warning model (see models/early_warning)."""
    if not path.exists():
        raise RuntimeError(
            "No alerts yet. Run: python -m models.early_warning.run_recall"
        )
    data = json.loads(path.read_text())
    alerts = data["alerts"]
    if alert_list in ("A", "B"):
        alerts = [a for a in alerts if a["LIST"] == alert_list]
    if make:
        wanted = normalize_make(make) or make.strip().upper()
        alerts = [a for a in alerts if a["MAKE"] == wanted]
    alerts = sorted(alerts, key=lambda a: (a["LIST"] != "B", a["RANK"]))[
        : max(1, min(int(limit), 25))
    ]
    keep = [
        "LIST",
        "RANK",
        "MAKE",
        "MODEL",
        "COMP",
        "SCORE",
        "c3",
        "prior_recalls",
        "inv_open",
        "WHY",
    ]
    names = {
        "COMP": "component",
        "SCORE": "risk_score",
        "c3": "complaints_last_3_months",
        "prior_recalls": "recalls_since_2010",
        "inv_open": "open_investigations",
        "WHY": "why_flagged",
        "LIST": "list",
        "RANK": "rank",
        "MAKE": "make",
        "MODEL": "model",
    }
    rows = [{names[k]: a.get(k) for k in keep if k in a} for a in alerts]
    return {
        "month": data["month"][:7],
        "alerts": rows,
        "note": "List B = possible new problems, list A = follow-up risk. Risk signals, not confirmed defects.",
    }


def vehicle_risk_history(
    make: str, model: str, component: str | None = None, path: Path = PANEL_PATH
) -> dict:
    """Recent complaints, recalls and open investigations for a make and model, by component."""
    if not path.exists():
        raise RuntimeError(
            "No panel yet. Run: python -m models.early_warning.run_recall"
        )
    columns = set(
        duckdb.execute("SELECT * FROM read_parquet(?) LIMIT 0", [str(path)])
        .df()
        .columns
    )
    inv = "inv_open" if "inv_open" in columns else "0"
    make_name = normalize_make(make) or make.strip().upper()
    models = [
        r[0]
        for r in duckdb.execute(
            "SELECT DISTINCT MODEL FROM read_parquet(?) WHERE MAKE = ?",
            [str(path), make_name],
        ).fetchall()
    ]
    asked_model = model.strip().upper()
    candidates = _model_candidates(model, models)
    if not candidates:
        return {"make": make_name, "model": asked_model, "components": []}
    if component:
        chosen = None
        for name in candidates:  # exact name first, then longer names ("F-250 SD")
            comps = duckdb.execute(
                "SELECT DISTINCT COMP FROM read_parquet(?) WHERE MAKE = ? AND MODEL = ?",
                [str(path), make_name, name],
            ).fetchall()
            found = _match_component(component, [c[0] for c in comps])
            if found is not None:
                chosen, component = name, found
                break
        if chosen is None:
            return {
                "make": make_name,
                "model": asked_model,
                "components": [],
                "models_checked": candidates[:10],
            }
        model = chosen
    elif _squash(candidates[0]) == _squash(model) or len(candidates) == 1:
        model = candidates[0]
    else:
        return {
            "make": make_name,
            "model": asked_model,
            "components": [],
            "did_you_mean": candidates[:10],
        }
    sql = f"""
        WITH s AS (SELECT * FROM read_parquet(?) WHERE MAKE = ? AND MODEL = ?{" AND COMP = ?" if component else ""}),
             latest AS (SELECT MAX(MONTH) AS m FROM s)
        SELECT COMP,
               SUM(CASE WHEN MONTH > latest.m - INTERVAL 3 MONTH THEN COMPLAINTS ELSE 0 END),
               SUM(CASE WHEN MONTH > latest.m - INTERVAL 12 MONTH THEN COMPLAINTS ELSE 0 END),
               SUM(RECALLS),
               CAST(MAX(CASE WHEN RECALLS > 0 THEN MONTH END) AS VARCHAR),
               MAX(CASE WHEN MONTH = latest.m THEN {inv} END)
        FROM s, latest GROUP BY COMP ORDER BY 3 DESC
    """
    params: list = [str(path), make_name, model]
    if component:
        params.append(component)
    rows = duckdb.execute(sql, params).fetchall()
    return {
        "make": params[1],
        "model": params[2],
        **(
            {"note": f"matched model {model} for {asked_model}"}
            if model != asked_model
            else {}
        ),
        "components": [
            {
                "component": r[0],
                "complaints_last_3_months": int(r[1] or 0),
                "complaints_last_12_months": int(r[2] or 0),
                "recalls_since_2010": int(r[3] or 0),
                "last_recall_month": (r[4] or "")[:7] or None,
                "open_investigations": int(r[5] or 0),
            }
            for r in rows
        ],
    }


def dispatch(name: str, args: dict) -> str:
    """Run a tool by name and return its result as JSON text."""
    try:
        if name == "count_complaints":
            result = {"count": count_complaints(**args)}
        elif name == "search_complaints":
            result = {"examples": search_complaints(**args)}
        elif name == "predict_component":
            result = predict_component(**args)
        elif name == "get_current_alerts":
            result = get_current_alerts(**args)
        elif name == "vehicle_risk_history":
            result = vehicle_risk_history(**args)
        else:
            result = {"error": f"Unknown tool: {name}"}
    except Exception as exc:  # noqa: BLE001 - return the problem to the model instead of crashing
        result = {"error": str(exc)}
    return json.dumps(result)
