"""Question-answering loop: the model calls tools until it can answer."""

import json
from collections.abc import Callable

SYSTEM_PROMPT = (
    "You answer questions about vehicle complaints, recalls and recall risk from NHTSA data. "
    "Use the tools for every number or example you state. If a tool returns an error, say so "
    "instead of guessing. Alerts are statistical risk signals, not confirmed defects: say so "
    "when you mention them. For complaints filed in the last 3 or 12 months for a make and "
    "model, use vehicle_risk_history. If a tool returns an empty list, say there is no data for "
    "that vehicle; that is not an error. Keep answers short and name the numbers you used."
)


def run_agent(
    question: str,
    chat_fn: Callable,
    tool_fn: Callable[[str, dict], str],
    tools: list[dict],
    max_steps: int = 5,
    trace: list | None = None,
) -> str:
    """Ask the question, run any tool calls, and return the model's final answer.

    If `trace` is a list, each tool call is appended to it as (name, args, result_preview).
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    for _ in range(max_steps):
        message = chat_fn(messages, tools)
        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or ""
        messages.append(message)
        for call in calls:
            args = json.loads(call["function"].get("arguments") or "{}")
            result = tool_fn(call["function"]["name"], args)
            if trace is not None:
                trace.append((call["function"]["name"], args, result[:300]))
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": result}
            )
    return "Stopped: the agent did not reach an answer within the step limit."
