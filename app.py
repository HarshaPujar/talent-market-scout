"""Minimal Streamlit UI that handles both pauses.  Run: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("Talent Market Scout")
ss = st.session_state
for key, default in (("graph", None), ("cfg", None), ("pending", None), ("result", None)):
    ss.setdefault(key, default)
if ss.graph is None:
    ss.graph = build_graph()


def advance(graph_input):
    with st.spinner("Working..."):
        out = ss.graph.invoke(graph_input, ss.cfg)
    if "__interrupt__" in out:
        ss.pending, ss.result = out["__interrupt__"][0].value, None
    else:
        ss.pending, ss.result = None, out


if ss.cfg is None:
    st.write("Describe the role you are hiring for, e.g. *Data Analyst, Bangalore*.")
    req = st.text_input("Hiring request", key="request")
    approve = st.checkbox("Let me approve the search plan first", key="approve")
    if st.button("Run", key="start") and req.strip():
        ss.cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
        advance({"request": req.strip(), "approve_plan": approve})
        st.rerun()

elif ss.pending and ss.pending["type"] == "clarify":
    st.info("I need a bit more information to search properly.")
    answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(ss.pending["questions"])]
    if st.button("Submit answers", key="answer"):
        advance(Command(resume=answers))
        st.rerun()

elif ss.pending and ss.pending["type"] == "approve_plan":
    st.info("Here is the search plan. Approve it, or type different titles (comma-separated).")
    st.json(ss.pending["plan"])
    titles = st.text_input("Titles (leave blank to approve)", key="titles")
    if st.button("Continue", key="approve_btn"):
        advance(Command(resume=titles))
        st.rerun()

elif ss.result:
    st.markdown(ss.result["brief_markdown"])
    st.download_button("Download JSON", json.dumps(ss.result["brief"], indent=2), "brief.json")
    st.download_button("Download Markdown", ss.result["brief_markdown"], "brief.md")
    if st.button("New request", key="reset"):
        for k in ("cfg", "pending", "result"):
            ss[k] = None
        st.rerun()
