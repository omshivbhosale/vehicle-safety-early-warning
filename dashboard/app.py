"""Vehicle Safety Early-Warning dashboard.

Run from the project folder:
    streamlit run dashboard/app.py

Needs the outputs of:
    python -m models.early_warning.run_recall      (alerts, panel, backtest results)
    python -m models.classifier.run distilbert ... (the classifier in data/distilbert_multilabel/best)
"""

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "data" / "results"
PANEL = ROOT / "data" / "processed" / "recall_panel.parquet"
CLASSIFIER = ROOT / "data" / "distilbert_multilabel" / "best"
KEY = ["MAKE", "MODEL", "COMP"]

st.set_page_config(page_title="Vehicle Safety Early-Warning", layout="wide")


def read_json(name: str) -> dict | None:
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def load_panel() -> pd.DataFrame:
    columns = KEY + ["MONTH", "c1", "RECALLS", "inv_open", "OPENED_INV", "LABEL"]
    available = pd.read_parquet(PANEL, columns=None).columns
    return pd.read_parquet(PANEL, columns=[c for c in columns if c in available])


def latest_early_warning_results() -> tuple[str, dict] | tuple[None, None]:
    for name in [
        "early_warning_recall_inv.json",
        "early_warning_recall_twolist.json",
        "early_warning_recall.json",
    ]:
        result = read_json(name)
        if result:
            return name, result
    return None, None


# ---------------------------------------------------------------- pages


def page_alerts() -> None:
    current = read_json("current_alerts.json")
    if not current:
        st.warning("No alerts yet. Run: python -m models.early_warning.run_recall")
        return
    alerts = pd.DataFrame(current["alerts"])
    complaints = pd.DataFrame(current["complaints"])
    st.header(f"Alerts for {current['month'][:7]}")
    st.caption(
        "Each month the system flags the vehicle model/component series most likely "
        "to get a recall in the next 6 months. List A covers series with a recent "
        "recall (follow-up risk); list B covers series with no recall in 2 years "
        "(possible new problems)."
    )

    left, right = st.columns(2)
    shown = ["RANK", "MAKE", "MODEL", "COMP", "SCORE", "c3", "crash3", "inv_open"]
    shown = [c for c in shown if c in alerts.columns]
    names = {
        "c3": "complaints (3 mo)",
        "crash3": "crashes (3 mo)",
        "inv_open": "open investigations",
    }
    for column, (code, title) in zip(
        (left, right),
        (("B", "List B: possible new problems"), ("A", "List A: follow-up risk")),
    ):
        with column:
            st.subheader(title)
            table = alerts[alerts["LIST"] == code][shown].rename(columns=names)
            st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Recent complaints for an alerted vehicle")
    labels = alerts.apply(
        lambda r: f"{r.MAKE} {r.MODEL} | {r.COMP} (list {r.LIST})", axis=1
    )
    choice = st.selectbox("Vehicle", labels.tolist())
    row = alerts.iloc[labels.tolist().index(choice)]
    texts = complaints[
        (complaints["MAKE"] == row.MAKE)
        & (complaints["MODEL"] == row.MODEL)
        & (complaints["COMP"] == row.COMP)
    ]
    if texts.empty:
        st.info("No complaint text in the last 6 months.")
    for _, t in texts.iterrows():
        st.markdown(f"**Filed {t.FILED[:10]}**: {t.CDESCR[:600]}")


def page_history() -> None:
    st.header("Complaint history by vehicle")
    if not PANEL.exists():
        st.warning("No panel yet. Run: python -m models.early_warning.run_recall")
        return
    panel = load_panel()
    makes = sorted(panel["MAKE"].unique())
    make = st.selectbox(
        "Make", makes, index=makes.index("FORD") if "FORD" in makes else 0
    )
    models = sorted(panel.loc[panel["MAKE"] == make, "MODEL"].unique())
    model = st.selectbox("Model", models)
    comps = sorted(
        panel.loc[(panel["MAKE"] == make) & (panel["MODEL"] == model), "COMP"].unique()
    )
    comp = st.selectbox("Component", comps)
    series = panel[
        (panel["MAKE"] == make) & (panel["MODEL"] == model) & (panel["COMP"] == comp)
    ]

    base = alt.Chart(series).encode(x=alt.X("MONTH:T", title="Filing month"))
    line = base.mark_line().encode(y=alt.Y("c1:Q", title="Complaints per month"))
    layers = [line]
    recalls = series[series["RECALLS"] > 0]
    if len(recalls):
        layers.append(
            alt.Chart(recalls)
            .mark_rule(color="red", strokeDash=[4, 2])
            .encode(x="MONTH:T", tooltip=["MONTH:T", "RECALLS:Q"])
        )
    if "OPENED_INV" in series.columns:
        opened = series[series["OPENED_INV"] > 0]
        if len(opened):
            layers.append(
                alt.Chart(opened)
                .mark_rule(color="orange")
                .encode(x="MONTH:T", tooltip=["MONTH:T"])
            )
    st.altair_chart(alt.layer(*layers).properties(height=350), width="stretch")
    st.caption(
        "Red dashed lines: recall reports received. Orange lines: NHTSA investigations opened."
    )
    st.metric("Recalls since 2010", int(series["RECALLS"].sum()))


def page_results() -> None:
    st.header("How well does it work? (backtests 2019 to 2025)")
    name, result = latest_early_warning_results()
    if not result:
        st.warning("No results yet. Run: python -m models.early_warning.run_recall")
        return
    st.caption(
        f"From {name}. Each year the models are trained only on earlier data, then "
        "used month by month with 50 alerts per month."
    )
    summary = pd.DataFrame(result["summary"]).T
    labels = {
        "model": "One model, all features",
        "model_complaints_only": "One model, no recall history",
        "rule_volume": "Rule: complaint volume",
        "rule_growth": "Rule: complaint growth",
        "two_list": "Two lists (final system)",
        "two_list_rule_b": "Two lists, rule in list B",
    }
    summary.index = [labels.get(i, i) for i in summary.index]
    pretty = summary.rename(
        columns={
            "precision_at_k": "Precision@50",
            "pr_auc": "PR-AUC",
            "recall_catch_rate": "Recalls caught",
            "median_lead_months": "Median lead (months)",
            "new_catch_rate": "New problems caught",
            "new_median_lead_months": "New-problem lead (months)",
        }
    )
    st.dataframe(pretty.style.format("{:.3f}"), width="stretch")

    per_year = pd.DataFrame(result["per_year"])
    cols = [
        c
        for c in [
            "model_precision_at_k",
            "two_list_precision_at_k",
            "rule_volume_precision_at_k",
        ]
        if c in per_year
    ]
    long = per_year.melt(
        id_vars="year", value_vars=cols, var_name="method", value_name="precision"
    )
    long["method"] = long["method"].str.replace("_precision_at_k", "")
    chart = (
        alt.Chart(long)
        .mark_line(point=True)
        .encode(
            x="year:O", y=alt.Y("precision:Q", title="Precision@50"), color="method:N"
        )
    )
    st.altair_chart(chart.properties(height=300), width="stretch")

    st.subheader("Recalls the system flagged early (new problems)")
    examples = pd.DataFrame(
        result.get("new_problem_examples") or result.get("examples") or []
    )
    st.dataframe(examples, hide_index=True, width="stretch")

    st.subheader("Complaint classifier")
    rows = []
    for label, file in [
        ("TF-IDF + logistic regression", "classifier_baseline_full.json"),
        ("DistilBERT (300k)", "classifier_distilbert_300k.json"),
        ("DistilBERT (full)", "classifier_distilbert_full.json"),
    ]:
        r = read_json(file)
        if r:
            scores = r.get("tuned", r)
            rows.append(
                {
                    "model": label,
                    **{k: scores[k] for k in ("micro_f1", "macro_f1", "top1", "top3")},
                }
            )
    if rows:
        st.dataframe(
            pd.DataFrame(rows).set_index("model").style.format("{:.3f}"),
            width="stretch",
        )


@st.cache_resource
def load_classifier():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER)
    model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER)
    model.eval()
    return tokenizer, model, torch


def page_classifier() -> None:
    st.header("Which component is this complaint about?")
    if not CLASSIFIER.exists():
        st.warning(
            "No classifier yet. Run: python -m models.classifier.run distilbert ..."
        )
        return
    text = st.text_area(
        "Paste a complaint",
        "While driving on the highway the car suddenly lost power and the engine shut off. "
        "The dashboard lights flickered before it happened.",
        height=140,
    )
    if st.button("Classify") and text.strip():
        tokenizer, model, torch = load_classifier()
        with torch.no_grad():
            enc = tokenizer(text, truncation=True, max_length=256, return_tensors="pt")
            probs = torch.sigmoid(model(**enc).logits)[0].numpy()
        labels = [model.config.id2label[i] for i in range(len(probs))]
        result = read_json("classifier_distilbert_full.json") or {}
        cutoff = float(result.get("threshold", 0.5))
        order = np.argsort(-probs)
        table = pd.DataFrame(
            {"component": [labels[i] for i in order], "probability": probs[order]}
        ).head(5)
        table["predicted"] = table["probability"] >= cutoff
        table.loc[0, "predicted"] = True
        st.dataframe(table.style.format({"probability": "{:.2f}"}), hide_index=True)
        st.caption(
            f"A component is predicted when its probability is at least {cutoff} (tuned on validation data)."
        )


EXAMPLE_QUESTIONS = [
    "What are this month's top new-problem alerts?",
    "Are there any alerts for Honda this month?",
    "What is the risk history of the Ford F-150 power train?",
    "Which component is this complaint about: the airbag light is on and the seat belt will not latch?",
]
MAX_QUESTIONS = 5  # per visitor session, to protect the API key's free quota


def _use_secret_key() -> None:
    """On Streamlit Cloud the Groq key comes from the app's secrets, never from the repo."""
    import os

    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file when running locally
        key = None
    if key and not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = key


def page_agent() -> None:
    st.header("Ask the agent")
    st.caption(
        "An LLM agent answers by calling tools on the data and models: this month's alerts, "
        "a vehicle's risk history, complaint counts and search, and the component classifier. "
        "Every tool call is shown below the answer. Alerts are risk signals, not confirmed defects."
    )
    _use_secret_key()
    used = st.session_state.setdefault("questions_used", 0)

    cols = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, key=f"example_{i}"):
            st.session_state["question"] = example
    question = st.text_input("Your question", key="question", max_chars=300)
    left = MAX_QUESTIONS - used
    counter = st.empty()
    counter.caption(f"{left} of {MAX_QUESTIONS} questions left in this session.")

    if not st.button("Ask", type="primary", disabled=left <= 0) or not question.strip():
        return
    import requests

    from agent.agent import run_agent
    from agent.llm import chat
    from agent.tools import TOOL_SCHEMAS, dispatch

    trace: list = []
    with st.spinner("Thinking and calling tools..."):
        try:
            answer = run_agent(
                question.strip(), chat, dispatch, TOOL_SCHEMAS, trace=trace
            )
        except RuntimeError as exc:  # missing GROQ_API_KEY
            st.warning(f"The agent is not configured here: {exc}")
            return
        except requests.RequestException:
            st.error(
                "The language model service is busy or its free quota is used up. Try again later."
            )
            return
    st.session_state["questions_used"] = used + 1
    counter.caption(f"{left - 1} of {MAX_QUESTIONS} questions left in this session.")
    st.markdown(answer)
    if trace:
        st.subheader(f"Tool calls ({len(trace)})")
        for i, (name, args, preview) in enumerate(trace, start=1):
            with st.expander(
                f"{i}. {name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
            ):
                st.code(preview, language="json")
    else:
        st.caption("The agent answered without calling a tool.")


PAGES = {
    "This month's alerts": page_alerts,
    "Vehicle history": page_history,
    "Model results": page_results,
    "Complaint classifier": page_classifier,
    "Ask the agent": page_agent,
}

st.sidebar.title("Vehicle Safety Early-Warning")
st.sidebar.caption("NHTSA complaints, recalls and investigations")
page = st.sidebar.radio("Page", list(PAGES))
PAGES[page]()
