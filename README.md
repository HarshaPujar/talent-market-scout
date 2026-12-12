# Talent Market Scout

A human-in-the-loop AI agent (LangGraph + LangChain) that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role is to hire for. Postings come from the
Adzuna jobs API.

## How it works

```
START -> intake --(unclear)--> clarify [interrupt] --> intake (re-parse with answers)
            |(clear)
            v
          plan --(optional)--> approve_plan [interrupt] --> fetch
            |                                                 ^
            v                                                 |
          fetch --(too few, retries < 2)--> broaden ----------+
            |(enough, or retries used up)
            v  Send() fan-out, one branch per batch of 40 postings
       analyse_batch (parallel) --> merge_analysis --> write_brief --> END
```

- **State** (`scout/state.py`): one typed `ScoutState`; every field is documented there.
- **Pause 1 (`clarify`)**: `interrupt()` asks 1-3 questions; `Command(resume=answers)` resumes the same
  thread via the `MemorySaver` checkpointer. Capped at 2 rounds, then the agent proceeds with recorded assumptions.
- **Pause 2 (`approve_plan`, optional)**: `--approve-plan` lets the user approve or edit the search titles.
- **Routing**: conditional edges for *clear or ask* (`route_after_intake`) and *enough postings or broaden*
  (`route_after_fetch`, max 2 retries; the last retry drops the location filter).
- **Tool calling**: the Adzuna API is a LangChain `@tool` (`search_jobs`) bound to the model. The model chooses
  the calls; the code clamps country/location/recency to the plan. Retries with backoff on 429/5xx/timeouts.
- **Structured output**: all LLM outputs are Pydantic models, with 2 retries then a fallback model
  (`scout/llm.py`). The final brief is a `MarketBrief` model rendered to JSON and Markdown.
- **Numbers are computed in Python** (`scout/analysis.py`), not by the LLM: counts, recency, top employers,
  salary median and quartiles, skill counts (once per posting, variants merged such as Postgres = PostgreSQL).
  The LLM only extracts skills per posting and phrases the narrative.
- **Confidence tags** (set in code): High >= 30 postings behind the insight, Medium 10-29, Low < 10.
  Pay insights are capped at Medium when under 20% of postings disclose pay.
- **Hiring outlook** is a single LLM judgement from the computed stats using the Favourable / Competitive /
  Hard to fill rubric. It is an estimate: we only see demand (postings), not candidate supply.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then fill in the keys
```
You need a free Adzuna key (https://developer.adzuna.com/) and an LLM key (Groq by default). Python 3.10+.
Models are set with `LLM_MODEL` / `LLM_FALLBACK_MODEL` as `provider:model`; update them if Groq retires a name.

## Run

```bash
python run.py "Data Analyst, Bangalore" --out samples/clear_data_analyst_bangalore
python run.py "Engineer, Texas"         --out samples/ambiguous_engineer_texas     # triggers the pause
python run.py "Backend Developer, Pune" --approve-plan                             # second pause
streamlit run app.py                                                               # minimal web UI
pytest                                                                             # offline tests
```
Each `--out` folder gets `brief.json`, `brief.md` and `questions.json`.

## Tests

`pytest` runs fully offline using a scripted fake LLM and a fake Adzuna API. It covers the straight-through
run, pause and resume on the same thread, vague answers, retry-twice-then-continue, API timeouts and auth
errors, more than 200 postings (batching), malformed LLM output, the plan-approval pause, the CLI and the UI.

## Known limitations

- Adzuna salary data is sparse (especially in India) and API-estimated salaries are excluded, so pay figures
  often rest on few postings; the confidence tag shows this.
- Adzuna descriptions are short snippets, so skill counts are undercounts.
- Deduplication uses id and (title, company, location), which can merge genuinely separate openings.
- Relevance is a title-word overlap heuristic; odd title wording can be missed or included.
- Hourly pay is detected by a per-currency threshold; no currency conversion is done.
- The hiring outlook is based on postings only, with no supply-side data.
- The LLM text is not automatically checked for numbers that are not in the stats.
