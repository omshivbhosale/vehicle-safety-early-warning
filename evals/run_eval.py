"""Run the agent on the 50 evaluation questions and score each answer.

Build the questions first (python -m evals.build_questions). Results are saved
after every question, so a stop keeps what already ran.

    python -m evals.run_eval
    python -m evals.run_eval --resume     # continue after a stop (for example rate limits)
"""

import argparse
import json
import re
import time
from pathlib import Path

from agent.agent import run_agent
from agent.llm import chat
from agent.tools import TOOL_SCHEMAS, dispatch

QUESTIONS = Path(__file__).parent / "questions.json"
RESULTS = Path(__file__).parent / "results.json"
PAUSE_SECONDS = 3.0


NO_DATA = re.compile(
    r"\b(no|none|not|zero|0|unknown|nothing|empty|couldn't|could not|can't|can’t|cannot|unable|isn't|doesn't|does not)\b",
    re.IGNORECASE,
)


def numbers_in(answer: str) -> set[int]:
    return {int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", answer)}


def score(item: dict, answer: str) -> bool:
    """Decide whether an answer is correct for its question type.

    count / history: the expected number appears.
    classify: the expected component name appears.
    alert_list: the expected list is named and the other one is not.
    no_data: the answer says there is nothing, without inventing a non-zero number.
    """
    kind = item["type"]
    if kind in ("count", "history"):
        return int(item["expected"]) in numbers_in(answer)
    if kind == "alert_list":
        expected, other = item["expected"], "B" if item["expected"] == "A" else "A"
        named = re.search(rf"\blist\s*{expected}\b", answer, re.IGNORECASE)
        wrong = re.search(rf"\blist\s*{other}\b", answer, re.IGNORECASE)
        return bool(named) and not wrong
    if kind == "no_data":
        invented = {
            n for n in numbers_in(answer) if n != 0 and not 1990 <= n <= 2035
        }  # years are fine
        return bool(NO_DATA.search(answer)) and not invented
    return re.search(rf"\b{re.escape(item['expected'])}\b", answer.upper()) is not None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume", action="store_true", help="keep saved answers and run only the rest"
    )
    args = parser.parse_args()
    questions, results_path = QUESTIONS, RESULTS

    items = json.loads(questions.read_text())
    results = []
    if args.resume and results_path.exists():
        asked = {q["id"]: q["question"] for q in items}
        saved = json.loads(results_path.read_text())
        # keep only answers to the same questions (the set may have been rebuilt)
        results = [r for r in saved if asked.get(r["id"]) == r["question"]]
        print(f"resuming: {len(results)} answers kept")
    done = {r["id"] for r in results}
    for item in items:
        if item["id"] in done:
            continue
        trace: list = []
        try:
            answer = run_agent(
                item["question"], chat, dispatch, TOOL_SCHEMAS, trace=trace
            )
            ok = score(item, answer)
        except Exception as exc:  # noqa: BLE001 - record the failure and keep going
            answer, ok = f"ERROR: {exc}", False
        results.append({**item, "answer": answer, "correct": ok, "tool_calls": trace})
        results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(
            f"{item['id']:>2} {'PASS' if ok else 'FAIL'}  expected={item['expected']}"
        )
        if not ok:
            print(f"     answer: {answer[:300]!r}")
            for name, args, preview in trace:
                print(f"     tool: {name} {args} -> {preview[:150]}")
        time.sleep(PAUSE_SECONDS)
    correct = sum(r["correct"] for r in results)
    print(f"\n{correct}/{len(results)} correct ({correct / len(results):.0%})")
    by_type: dict[str, list[bool]] = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r["correct"])
    for kind, marks in by_type.items():
        print(f"  {kind:<11} {sum(marks)}/{len(marks)}")


if __name__ == "__main__":
    main()
