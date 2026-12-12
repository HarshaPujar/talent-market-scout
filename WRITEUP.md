# Talent Market Scout: write-up

> DRAFT: edit this after your real runs so it describes what actually happened. Keep it to one page.

## Architecture
A LangGraph `StateGraph` over one typed state (`ScoutState`). Nodes: `intake`, `clarify`, `plan`,
`approve_plan` (optional), `fetch`, `broaden`, `analyse_batch` (parallel), `merge_analysis`, `write_brief`.
Routing lives in the graph as conditional edges: *clear or ask* after intake, and *enough postings or
broaden* after fetch (max 2 retries, then continue and say so in the brief). I split work by who is
reliable at it: Python computes every number (counts, median and quartiles, skill counts, confidence tags)
so each figure traces to postings; the LLM only extracts skills per posting and writes the narrative.
Analysis fans out with the Send API (40 postings per batch) and merges in `merge_analysis`.
Reducers (`operator.add`) on `clarifications`, `batch_results` and `run_notes` let parallel nodes append safely.

## Human-in-the-loop
`clarify` calls `interrupt({"questions": ...})`. The run stops, the checkpointer (MemorySaver) saves state under
a thread id, and the caller (CLI or Streamlit) shows the questions. Resuming with `Command(resume=answers)` on
the same thread id makes `interrupt()` return the answers; the node records them and routes back to `intake`
to re-parse. Because the node restarts on resume, nothing before `interrupt()` has side effects. After 2 rounds
the agent stops asking and proceeds with assumptions listed in the run notes. An optional second pause lets
the user approve or edit the search titles before any API call.

## Failure modes (honest)
- Sparse pay data: few postings disclose salary, so pay estimates often have Low or Medium confidence.
- Dedupe by (title, company, location) can merge separate openings; relevance is a word-overlap heuristic.
- Skill extraction works on short snippets, so it undercounts skills; synonyms beyond my alias list can split.
- The hiring outlook is an LLM judgement from demand-only data; it can be wrong about supply.
- LLM prose is not machine-checked against the stats (the numbers in the structured fields are).
- ADD: anything you saw go wrong in your real sample runs.

## What's next
Check LLM text for numbers not present in the stats; add supply-side data; use full job-page text; add currency
conversion and a LangGraph Store for remembered preferences (currency, usual locations); deploy the UI;
add evaluation runs on a fixed set of roles to catch regressions.
