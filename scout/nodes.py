"""Graph nodes and routing functions."""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send, interrupt

from . import config, prompts
from .analysis import (build_brief, compute_stats, dedupe, is_relevant, render_markdown,
                       stats_for_llm)
from .llm import LLMError, get_model, structured_invoke
from .schemas import BatchSkills, BriefDraft, IntakeResult, SearchPlan, TitleVariants
from .tools import search_jobs


# =============================================================== 1. intake + clarify
def intake(state: dict) -> dict:
    """Parse the raw request (plus any clarification answers) and decide if we must ask more."""
    rounds = state.get("clarify_rounds", 0)
    qa = state.get("clarifications", [])
    human = f"Request: {state['request']}\n"
    if qa:
        human += "Clarification Q&A so far:\n" + "\n".join(f"Q: {x['question']}\nA: {x['answer'] or '(blank)'}" for x in qa)
    notes: list[str] = []
    try:
        res = structured_invoke(IntakeResult, [SystemMessage(prompts.INTAKE_SYS), HumanMessage(human)])
    except LLMError:
        # Degraded mode: treat "role, location" literally and carry on.
        parts = [p.strip() for p in state["request"].split(",", 1)]
        res = IntakeResult(role=parts[0] or None, location=parts[1] if len(parts) > 1 else None)
        notes.append("Request parsing model failed; split the request on the first comma instead.")

    questions = [q.strip() for q in (res.role_question, res.location_question) if q and q.strip()]
    if not res.role and not questions and rounds < config.MAX_CLARIFY_ROUNDS:
        questions = ["What job title or role are you hiring for?"]
    if rounds >= config.MAX_CLARIFY_ROUNDS and questions:   # stop asking; proceed with assumptions
        notes.append("Clarification limit reached; proceeded with best assumptions.")
        questions = []
    role, location = res.role, res.location
    if not questions:                  # final pass: settle fallbacks and keep notes (not for provisional passes)
        parts = [p.strip() for p in state["request"].split(",", 1)]
        if not role:
            role = parts[0] or state["request"].strip()
            notes.append(f"Role was never made specific; used '{role}' from the request.")
        if not location and len(parts) > 1 and parts[1]:
            location = parts[1]
            notes.append(f"Location taken directly from the request text: '{location}'.")
    return {"role": role, "location": location, "seniority": res.seniority,
            "work_mode": res.work_mode, "currency": res.currency,
            "questions": questions, "run_notes": notes if not questions else []}


def route_after_intake(state: dict) -> str:
    """Decision 1: is the request clear? If not, pause to ask."""
    return "clarify" if state.get("questions") else "plan"


def clarify(state: dict) -> dict:
    """HUMAN-IN-THE-LOOP pause. interrupt() halts the graph and surfaces the questions to the caller.
    When the caller resumes with Command(resume=answers), interrupt() RETURNS those answers and the
    node continues. NOTE: on resume LangGraph re-runs this node from its start, so nothing before
    interrupt() may have side effects."""
    questions = state["questions"]
    answers = interrupt({"type": "clarify", "questions": questions})
    if isinstance(answers, str):
        answers = [answers]
    qa = [{"question": q, "answer": str(answers[i]).strip() if i < len(answers) else ""}
          for i, q in enumerate(questions)]
    return {"clarifications": qa, "clarify_rounds": state.get("clarify_rounds", 0) + 1, "questions": []}


# =============================================================== 2. plan (+ optional 2nd pause)
def plan(state: dict) -> dict:
    notes: list[str] = []
    human = (f"Role: {state['role']}\nLocation: {state.get('location') or 'not specified'}\n"
             f"Seniority: {state.get('seniority')}\nWork mode: {state.get('work_mode')}")
    try:
        p = structured_invoke(SearchPlan, [SystemMessage(prompts.PLAN_SYS), HumanMessage(human)])
    except LLMError:
        p = SearchPlan(title_variants=[state["role"]], location_query=state.get("location") or "",
                       country=config.DEFAULT_COUNTRY)
        notes.append("Planning model failed; searched the plain role title only.")
    country = p.country.lower().strip()
    if country not in config.ADZUNA_COUNTRIES:
        notes.append(f"Country '{p.country}' is not supported by the jobs API; assumed '{config.DEFAULT_COUNTRY}'.")
        country = config.DEFAULT_COUNTRY
    elif not state.get("location"):
        notes.append(f"No location given; assumed country-wide search in '{country}'.")
    titles = list(dict.fromkeys([state["role"], *[t.strip() for t in p.title_variants if t.strip()]]))[:5]
    plan_dict = {"title_variants": titles, "location_query": p.location_query.strip(), "country": country,
                 "max_days_old": min(max(p.max_days_old, 7), 365),
                 "target_postings": config.DEFAULT_TARGET}   # set by code, not the LLM, so coverage is consistent
    if state.get("currency") and state["currency"].upper() != config.COUNTRY_CURRENCY[country]:
        notes.append(f"Requested currency {state['currency'].upper()} but postings are in "
                     f"{config.COUNTRY_CURRENCY[country]}; no FX conversion applied.")
    return {"plan": plan_dict, "postings": [], "search_retries": 0, "fetched_raw": 0, "run_notes": notes}


def route_after_plan(state: dict) -> str:
    return "approve_plan" if state.get("approve_plan") else "fetch"


def approve_plan(state: dict) -> dict:
    """Optional 2nd HUMAN-IN-THE-LOOP pause: the user approves the plan or overrides the titles."""
    resp = interrupt({"type": "approve_plan", "plan": state["plan"]})
    new_plan = dict(state["plan"])
    note = "User approved the search plan."
    titles = None
    if isinstance(resp, dict) and resp.get("titles"):
        titles = resp["titles"]
    elif isinstance(resp, str) and resp.strip().lower() not in {"", "ok", "yes", "y", "approve", "approved"}:
        titles = [t.strip() for t in resp.split(",")]
    elif isinstance(resp, list) and resp:
        titles = resp
    if titles:
        new_plan["title_variants"] = [t for t in titles if t][:5]
        note = f"User edited the search titles to: {', '.join(new_plan['title_variants'])}."
    return {"plan": new_plan, "run_notes": [note]}


# =============================================================== 3. fetch (tool calling) + retry loop
def fetch(state: dict) -> dict:
    """The MODEL decides how to call the search_jobs tool; we execute the calls. Two guard rails:
    (1) the arguments the plan owns (country, location, recency) are forced, and
    (2) every title in the plan is searched, even if the model only called the tool for some of them."""
    pl, notes, errors = state["plan"], [], []
    calls: list[dict] = []
    try:
        model = get_model().bind_tools([search_jobs])
        ai = model.invoke([SystemMessage(prompts.FETCH_SYS), HumanMessage(json.dumps(pl))])
        calls = [dict(tc["args"]) for tc in (ai.tool_calls or [])]
    except Exception as e:  # noqa: BLE001
        notes.append(f"Tool-calling model failed ({type(e).__name__}); called the search tool directly.")
    model_calls = len(calls)
    asked = {str(c.get("what", "")).strip().lower() for c in calls}
    missing = [t for t in pl["title_variants"] if t.strip().lower() not in asked]
    calls += [{"what": t} for t in missing]
    if missing and model_calls:
        notes.append(f"Model searched {model_calls} of {len(pl['title_variants'])} planned titles; "
                     "the remaining titles were searched directly from the plan.")
    elif missing and not any("called the search tool directly" in n for n in notes):
        notes.append("Model made no tool calls; called the search tool directly from the plan.")
    calls = calls[: config.MAX_TOOL_CALLS]
    # Every search may fetch up to the full target: the main title can be large and narrow variants
    # simply run out of results. Dedupe removes overlaps. (Splitting the target evenly starved the main title.)
    per_call = max(10, pl["target_postings"])

    raw, merged = 0, list(state.get("postings", []))
    for args in calls:
        try:
            wanted = int(args.get("results_wanted") or 0)
        except (TypeError, ValueError):
            wanted = 0
        safe = {"what": str(args.get("what") or pl["title_variants"][0]),
                "where": pl["location_query"], "country": pl["country"],
                "max_days_old": pl["max_days_old"], "results_wanted": min(max(wanted, per_call), 200)}
        result = search_jobs.invoke(safe)
        raw += len(result["postings"])
        merged = dedupe(merged, result["postings"])
        notes.append(f"Search '{safe['what']}' ({safe['where'] or 'country-wide'}, {safe['country']}): "
                     f"{len(result['postings'])} postings returned, {result.get('total_available', 0)} available.")
        if result.get("error"):
            errors.append(f"Jobs API issue while searching '{safe['what']}': {result['error']}")

    for p in merged:
        p["relevant"] = is_relevant(p["title"], pl["title_variants"])
    relevant = sum(p["relevant"] for p in merged)
    return {"postings": merged, "fetched_raw": state.get("fetched_raw", 0) + raw,
            "relevant_count": relevant, "run_notes": notes + errors}


def broaden(state: dict) -> dict:
    """Retry step: widen titles + date range, and on the last retry drop the location filter."""
    pl = dict(state["plan"])
    retries = state.get("search_retries", 0) + 1
    notes = []
    try:
        extra = structured_invoke(TitleVariants, [
            SystemMessage(prompts.TITLES_SYS),
            HumanMessage(f"Role: {state['role']}\nAlready searched: {pl['title_variants']}")]).titles
    except LLMError:
        extra = []
    pl["title_variants"] = list(dict.fromkeys(pl["title_variants"] + [t.strip() for t in extra if t.strip()]))[:8]
    pl["max_days_old"] = min(pl["max_days_old"] * 2, 90)
    msg = (f"Retry {retries}: only {state.get('relevant_count', 0)} relevant postings; widened titles and "
           f"extended the date range to {pl['max_days_old']} days")
    if retries >= 2 and pl["location_query"]:
        msg += f"; dropped the location filter '{pl['location_query']}' (country-wide results)"
        pl["location_query"] = ""
    return {"plan": pl, "search_retries": retries, "run_notes": [msg + "."]}


def route_after_fetch(state: dict):
    """Decision 2: enough postings? If not (and retries remain) broaden. Otherwise fan out the
    analysis in parallel batches with the Send API."""
    n, retries = state.get("relevant_count", 0), state.get("search_retries", 0)
    if n < config.MIN_POSTINGS and retries < config.MAX_RETRIES:
        return "broaden"
    relevant = [p for p in state["postings"] if p.get("relevant")]
    if not relevant:
        return "merge_analysis"
    size = config.BATCH_SIZE
    return [Send("analyse_batch", {"batch_idx": i, "postings": relevant[i:i + size]})
            for i in range(0, len(relevant), size)]


# =============================================================== 4. analyse (parallel batches) + merge
def analyse_batch(payload: dict) -> dict:
    """One parallel branch: LLM extracts skills per posting. Fails soft (the batch is skipped)."""
    batch = payload["postings"]
    text = "\n\n".join(f"[posting_id={p['id']}] {p['title']} @ {p['company']}\n{p['description'][:600]}" for p in batch)
    ids = {p["id"] for p in batch}
    try:
        out = structured_invoke(BatchSkills, [SystemMessage(prompts.SKILLS_SYS), HumanMessage(text)])
        skills = {it.posting_id: it.skills for it in out.items if it.posting_id in ids}
        return {"batch_results": [{"idx": payload["batch_idx"], "ok": True, "n": len(batch), "skills": skills}]}
    except LLMError:
        return {"batch_results": [{"idx": payload["batch_idx"], "ok": False, "n": len(batch), "skills": {}}]}


def merge_analysis(state: dict) -> dict:
    """Merge batch outputs and compute all numbers deterministically in Python."""
    relevant = [p for p in state.get("postings", []) if p.get("relevant")]
    country = state["plan"]["country"]
    stats = compute_stats(relevant, state.get("batch_results", []), state.get("fetched_raw", 0),
                          config.COUNTRY_CURRENCY[country])
    notes = []
    failed = [r for r in state.get("batch_results", []) if not r["ok"]]
    if failed:
        notes.append(f"{len(failed)} analysis batch(es) failed ({sum(r['n'] for r in failed)} postings); "
                     "their skills are not counted.")
    c = stats["compensation"]
    if c["hourly_converted"]:
        notes.append(f"{c['hourly_converted']} hourly salaries were converted to annual (x{2080} hours).")
    if c["predicted_excluded"]:
        notes.append(f"{c['predicted_excluded']} API-estimated salaries were excluded (not employer-disclosed).")
    if c["outliers_dropped"]:
        notes.append(f"{c['outliers_dropped']} implausible salary outliers were dropped.")
    return {"stats": stats, "run_notes": notes}


# =============================================================== 5. write the brief
def write_brief(state: dict) -> dict:
    stats, notes = state["stats"], []
    draft = None
    if stats["relevant"] > 0:
        try:
            draft = structured_invoke(BriefDraft, [
                SystemMessage(prompts.BRIEF_SYS),
                HumanMessage(json.dumps({"role": state["role"], "location": state.get("location"),
                                         "title_variants": state["plan"]["title_variants"],
                                         "stats": stats_for_llm(stats)}))])
        except LLMError:
            notes.append("Narrative model failed; the brief uses template wording (numbers are unaffected).")
    if stats["relevant"] and stats["relevant"] < config.MIN_POSTINGS:
        notes.append(f"Only {stats['relevant']} relevant postings after {state.get('search_retries', 0)} "
                     "retries; continued with what was found, so treat findings as directional.")
    assumptions = list(state.get("run_notes", [])) + notes
    brief = build_brief(draft, stats, role=state["role"], location=state.get("location") or "",
                        plan=state["plan"], qa=state.get("clarifications", []),
                        retries=state.get("search_retries", 0), assumptions=assumptions)
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief), "run_notes": notes}
