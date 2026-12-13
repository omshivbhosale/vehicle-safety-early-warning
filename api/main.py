"""HTTP API: health, component classification, complaint counts, recall-risk alerts, and the agent."""

import duckdb
import requests
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from agent.agent import run_agent
from agent.llm import chat
from agent.tools import (
    TOOL_SCHEMAS,
    count_complaints,
    dispatch,
    get_current_alerts,
    predict_component,
)

app = FastAPI(title="Vehicle Safety Early-Warning API", version="0.2.0")


class TextIn(BaseModel):
    text: str = Field(min_length=3, max_length=5000)


class CountIn(BaseModel):
    make: str = Field(min_length=1, max_length=60)
    model: str | None = None
    component: str | None = None
    since: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/classify")
def classify(body: TextIn) -> dict:
    """Return the three most likely vehicle components for a complaint."""
    try:
        return predict_component(body.text)
    except RuntimeError as exc:  # no trained checkpoint found
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/counts")
def counts(body: CountIn) -> dict:
    """Count complaints for a make, optionally by model, component, and start date."""
    try:
        return {"count": count_complaints(**body.model_dump())}
    except duckdb.Error as exc:
        raise HTTPException(
            status_code=503, detail=f"Complaint data unavailable: {exc}"
        ) from exc


@app.get("/alerts")
def alerts(
    alert_list: str = Query("both", pattern="^(A|B|both)$"),
    make: str | None = Query(None, max_length=60),
    limit: int = Query(10, ge=1, le=25),
) -> dict:
    """This month's recall-risk alerts. List B = possible new problems, list A = follow-up risk."""
    try:
        return get_current_alerts(alert_list=alert_list, make=make, limit=limit)
    except RuntimeError as exc:  # alerts not generated yet
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/ask")
def ask(body: QuestionIn) -> dict:
    """Answer a question with the agent. Returns the answer and the tool calls it made."""
    trace: list = []
    try:
        answer = run_agent(body.question, chat, dispatch, TOOL_SCHEMAS, trace=trace)
    except RuntimeError as exc:  # missing GROQ_API_KEY
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except requests.RequestException as exc:  # Groq unreachable or rejected
        raise HTTPException(
            status_code=502, detail=f"Language model request failed: {exc}"
        ) from exc
    return {
        "answer": answer,
        "tool_calls": [{"name": n, "args": a} for n, a, _ in trace],
    }
