"""Read-only multi-tool LangGraph workflow for the Olist research assistant.

The graph does not grant the LLM tool execution privileges. Tool selection is
allowlisted and deterministic, and every response includes raw source evidence.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import assistant_service as service


class AssistantState(TypedDict, total=False):
    question: str
    previous_question: str | None
    use_llm: bool
    raw_dir: Path
    db_path: Path | None
    resolved_question: str
    tools: list[str]
    evidence: dict
    answer: str
    answer_mode: str


def _reject_write_requests(question: str) -> None:
    # Match commands, not substrings: "approved" and "rejected" are safe to query.
    if re.search(r"\b(?:delete|drop|update|modify|approve|reject|execute|write)\b", question.lower()):
        raise service.UnsupportedQuestion("The assistant is read-only and cannot perform actions.")


def select_tools(question: str) -> list[str]:
    """Retrieve all explicitly requested categories; never accept arbitrary tools."""
    q = question.lower().strip()
    if not q or len(q) > 500:
        raise service.UnsupportedQuestion("Enter a question of 1–500 characters.")
    _reject_write_requests(q)

    names: list[str] = []
    uuid = re.search(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", q)
    if uuid and re.search(r"\b(case|investigation|decision)\b", q):
        names.append("case_detail")
    elif re.search(r"\b(cases?|pending|approved|rejected|queue|investigations?)\b", q):
        names.append("cases")
    if re.search(r"\b(states?|regions?|geograph\w*|deliveries|shipping)\b", q) and re.search(
        r"\b(states?|regions?|geograph\w*)\b", q
    ):
        names.append("regions")
    if re.search(r"\b(reviews?|ratings?|satisfaction|unhappy|dissatisfaction)\b", q):
        names.append("reviews")
    if re.search(r"\b(sales|revenue|monthly|item value)\b", q):
        names.append("sales")
    if not names:
        raise service.UnsupportedQuestion(
            "Ask about case status, regional late deliveries, customer ratings, or monthly sales."
        )
    return names


def resolve_followup(question: str, previous_question: str | None) -> str:
    """Add prior question only for short, explicitly referential follow-ups."""
    if not previous_question:
        return question
    q = question.strip()
    if len(q) > 500:
        raise service.UnsupportedQuestion("Enter a question of 1–500 characters.")
    if not re.search(r"\b(them|those|that|these|it|their|same)\b", q.lower()):
        return question
    # Do not let a previous question smuggle write requests or lengthy context.
    _reject_write_requests(previous_question)
    combined = f"{previous_question.strip()} {q}"
    if len(combined) > 500:
        raise service.UnsupportedQuestion("Follow-up context is too long.")
    return combined


def route_node(state: AssistantState) -> dict:
    q = resolve_followup(state["question"], state.get("previous_question"))
    return {"resolved_question": q, "tools": select_tools(q)}


def retrieve_node(state: AssistantState) -> dict:
    question = state["resolved_question"]
    evidence: dict = {}
    for name in state["tools"]:
        args = {}
        if name == "case_detail":
            args["case_id"] = re.search(
                r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", question.lower()
            ).group(0)
        evidence[name] = service.run_tool(
            name, args, raw_dir=state["raw_dir"], db_path=state.get("db_path")
        )
    return {"evidence": evidence}


def compose_node(state: AssistantState) -> dict:
    # Deterministic prose always remains available as a fallback.
    sections = [service.explain(name, state["evidence"][name]) for name in state["tools"]]
    fallback = "\n\n".join(sections)
    if state.get("use_llm"):
        response, mode = service._qwen_paraphrase(
            state["resolved_question"], ", ".join(state["tools"]), state["evidence"], fallback
        )
    else:
        response, mode = fallback, "deterministic"
    return {"answer": response, "answer_mode": mode}


def build_workflow():
    graph = StateGraph(AssistantState)
    graph.add_node("route", route_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("compose", compose_node)
    graph.add_edge(START, "route")
    graph.add_edge("route", "retrieve")
    graph.add_edge("retrieve", "compose")
    graph.add_edge("compose", END)
    return graph.compile()


WORKFLOW = build_workflow()


def answer_multi_question(
    question: str,
    raw_dir: Path = service.DEFAULT_RAW_DIR,
    db_path: Path | None = None,
    use_llm: bool = False,
    previous_question: str | None = None,
) -> dict:
    result = WORKFLOW.invoke({
        "question": question, "previous_question": previous_question,
        "raw_dir": Path(raw_dir), "db_path": db_path, "use_llm": use_llm,
    })
    return {
        "answer": result["answer"], "answer_mode": result["answer_mode"],
        "tools": result["tools"], "evidence": result["evidence"],
        "limitations": [
            "Read-only historical research; no live carrier information or external actions.",
            "Associations do not establish causes; model scores are not calibrated probabilities.",
            "Optional Qwen3 wording is unverified. Inspect evidence for each tool.",
            "Previous question is used only for explicit referential follow-ups.",
        ],
    }
