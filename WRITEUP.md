# Talent Market Scout: write-up

## Architecture
A LangGraph `StateGraph` over one typed state (`ScoutState`). Nodes: `intake`, `clarify`, `plan`,
`approve_plan` (optional), `fetch`, `broaden`, `analyse_batch` (parallel), `merge_analysis`, `write_brief`.
Routing is done by conditional edges in the graph: *clear or ask* after intake, and *enough postings or
broaden* after fetch (max 2 retries, then continue and say so in the brief). I split the work by what each
part is reliable at: Python computes every number (counts, median and quartiles, skill counts, confidence
tags) so each figure traces back to postings; the LLM only extracts skills per posting and writes the
narrative. The jobs API is a LangChain `@tool` bound to the model, but the code forces the search arguments
the plan owns (country, location, recency) and makes sure every planned title is searched, because the model
did not always call the tool for every title. Analysis fans out with the Send API (40 postings per batch) and
merges in `merge_analysis`. Reducers (`operator.add`) on `clarifications`, `batch_results` and `run_notes`
let parallel nodes append safely. All LLM outputs are Pydantic models, with retries and a fallback model.

## Human-in-the-loop
`clarify` calls `interrupt()` with the questions. The run stops, the checkpointer (MemorySaver) saves the
state under a thread id, and the caller (CLI or Streamlit) shows the questions. Resuming with
`Command(resume=answers)` on the same thread id makes `interrupt()` return the answers; the node records them
and routes back to `intake` to re-parse. Because the node restarts on resume, nothing before `interrupt()`
has side effects. The agent only asks about the role and the location, and after 2 rounds it stops asking
and proceeds with assumptions listed in the run notes. An optional second pause lets the user approve or
edit the search titles before any API call.

## Failure modes (honest)
- Sparse pay data: in the Bangalore run only 6 of 66 relevant postings disclosed salary, so pay figures are
  Low confidence. The brief says so.
- The model under-used the search tool: it