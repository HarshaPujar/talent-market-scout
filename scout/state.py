"""Typed graph state. Every field is documented because we have to explain them one by one.

Reducers: fields wrapped in Annotated[..., operator.add] APPEND when several nodes (or parallel
branches) write them. All other fields are simply overwritten by the last writer.
"""
import operator
from typing import Annotated, Optional, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- input ----
    request: str                 # raw hiring request, e.g. "Data Analyst, Bangalore"
    approve_plan: bool           # if True, pause a 2nd time so the user can approve/edit the plan

    # ---- intake / clarify ----
    role: Optional[str]
    location: Optional[str]
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]      # currency the user asked for (we do not do FX conversion)
    questions: list[str]         # pending clarifying questions; empty means "request is clear"
    clarify_rounds: int          # how many times we paused to ask (capped)
    clarifications: Annotated[list[dict], operator.add]   # [{"question","answer"}, ...]

    # ---- plan / fetch ----
    plan: dict                   # SearchPlan as dict
    postings: list[dict]         # deduplicated postings accumulated across retries
    fetched_raw: int             # raw postings returned by the API, before dedupe (cumulative)
    relevant_count: int          # postings whose title matches a title variant
    search_retries: int          # number of "broaden and fetch again" loops used

    # ---- analysis ----
    batch_results: Annotated[list[dict], operator.add]    # one entry per parallel batch (Send API)
    stats: dict                  # computed numbers (demand, pay, skills)

    # ---- output ----
    brief: dict                  # MarketBrief as dict
    brief_markdown: str
    run_notes: Annotated[list[str], operator.add]         # assumptions and degraded-mode notes
