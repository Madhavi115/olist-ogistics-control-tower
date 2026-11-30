"""Read-only multi-tool Olist business assistant with per-session conversation history."""
from __future__ import annotations

import os

import requests
import streamlit as st

st.set_page_config(page_title="Olist | Business Assistant", page_icon="💬", layout="wide")
st.title("💬 Business assistant")
st.caption("Read-only LangGraph retrieval from historical Olist metrics and local case records.")
st.info("Evidence is deterministic. Optional Qwen3 phrasing is unverified. No live carrier data or actions.")

api_url = st.text_input("FastAPI base URL", os.environ.get("OLIST_API_URL", "http://127.0.0.1:8000")).rstrip("/")
use_llm = st.checkbox("Use local Qwen3 to phrase the answer (optional)", value=False)
examples = [
    "Which states have the most late deliveries, and how are delays associated with low reviews?",
    "How many cases are pending, approved, rejected, or need information?",
    "Show monthly item sales value and customer review patterns",
]
example = st.selectbox("Example question", examples)
if st.button("Ask example"):
    st.session_state["assistant_pending_question"] = example
if st.button("Clear conversation"):
    st.session_state["assistant_history"] = []
    st.session_state.pop("assistant_pending_question", None)
    st.rerun()

history = st.session_state.setdefault("assistant_history", [])
for turn in history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        st.caption(f"Mode: {turn['mode']} · Tools: {', '.join(turn['tools'])}")
        with st.expander("Source evidence"):
            st.json(turn["evidence"])
            for note in turn["limitations"]:
                st.caption(note)

question = st.chat_input("Ask about cases, regional delays, reviews, or monthly sales")
if question is None:
    question = st.session_state.pop("assistant_pending_question", None)
if question:
    previous_question = history[-1]["question"] if history else None
    try:
        with st.spinner("Retrieving read-only evidence..."):
            response = requests.post(
                f"{api_url}/assistant/ask/multi",
                json={"question": question, "previous_question": previous_question, "use_llm": use_llm},
                timeout=45,
            )
            response.raise_for_status()
            result = response.json()
        history.append({
            "question": question, "answer": result["answer"], "mode": result["answer_mode"],
            "tools": result["tools"], "evidence": result["evidence"],
            "limitations": result.get("limitations", []),
        })
        st.rerun()
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Assistant request failed: {exc}")
