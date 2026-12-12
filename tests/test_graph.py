import uuid

from langgraph.types import Command

from scout.graph import build_graph


def run(request, **extra):
    g = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return g, cfg, g.invoke({"request": request, **extra}, cfg)


def test_clear_request_goes_straight_through(brain, api):
    fake = api({"Bangalore": 60})
    _, _, out = run("Data Analyst, Bangalore")
    assert "__interrupt__" not in out
    b = out["brief"]
    assert b["role"] == "Data Analyst" and b["hiring_outlook"]["rating"] == "Competitive"
    assert b["run_notes"]["questions_and_answers"] == []
    assert b["run_notes"]["search_retries"] == 0
    assert {i["topic"] for i in b["insights"]} == {"demand", "compensation", "skills", "employers"}
    # LLM wording used for demand, but the count behind it is computed, not LLM-supplied
    demand = next(i for i in b["insights"] if i["topic"] == "demand")
    assert demand["finding"] == "LLM demand text"
    assert demand["postings_behind"] == b["run_notes"]["postings_relevant"] > 0
    # skill variants merged and counted once per posting
    skills = {s["skill"]: s for s in b["recommendations"]["top_skills"]}
    assert set(skills) == {"PostgreSQL", "SQL", "Python"}
    assert skills["SQL"]["postings"] == b["run_notes"]["postings_analysed"]
    assert b["recommendations"]["salary_band"]["currency"] == "INR"
    assert all(c["where"] == "Bangalore" for c in fake.calls)
    assert "# Talent Market Brief" in out["brief_markdown"]


def test_ambiguous_request_pauses_then_resumes_on_same_thread(brain, api):
    api({"Texas": 60})
    g, cfg, out = run("Engineer, Texas")
    assert "__interrupt__" in out and "brief" not in out
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "clarify" and len(payload["questions"]) == 2
    out = g.invoke(Command(resume=["Software", "Whole state"]), cfg)
    assert "__interrupt__" not in out
    qa = out["brief"]["run_notes"]["questions_and_answers"]
    assert [x["answer"] for x in qa] == ["Software", "Whole state"]
    assert out["brief"]["role"] == "Software Engineer"


def test_vague_answers_stop_after_two_rounds(brain, api, monkeypatch):
    api({"": 60, "Texas": 60})
    monkeypatch.setattr(brain, "structured", lambda schema, m: __import__("scout.schemas", fromlist=["x"]).IntakeResult(
        role_question="Which role?") if schema.__name__ == "IntakeResult" else type(brain).structured(brain, schema, m))
    g, cfg, out = run("Engineer, Texas")
    for _ in range(2):
        assert "__interrupt__" in out
        out = g.invoke(Command(resume=["not sure"]), cfg)
    assert "__interrupt__" not in out            # gave up asking, proceeded with assumptions
    assert any("Clarification limit" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_too_few_postings_retries_twice_then_continues(brain, api):
    fake = api({"Bangalore": 1, "": 2})
    _, _, out = run("Data Analyst, Bangalore")
    n = out["brief"]["run_notes"]
    assert n["search_retries"] == 2
    assert any("dropped the location filter" in a for a in n["assumptions"])
    assert any("directional" in a for a in n["assumptions"])
    assert fake.calls[-1].get("where") is None       # last attempt was country-wide
    assert out["brief"]["insights"][0]["confidence"] == "Low"


def test_api_failure_does_not_crash(brain, api):
    api({}, status="timeout")
    _, _, out = run("Data Analyst, Bangalore")
    b = out["brief"]
    assert b["run_notes"]["postings_relevant"] == 0
    assert "No relevant postings" in b["summary"]
    assert any("Jobs API issue" in a for a in b["run_notes"]["assumptions"])


def test_auth_error_is_reported(brain, api):
    api({}, status=401)
    _, _, out = run("Data Analyst, Bangalore")
    assert any("credentials" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_over_200_postings_are_batched(brain, api):
    brain.results_wanted = 200
    api({"Bangalore": 200})
    _, _, out = run("Data Analyst, Bangalore")
    results = [r for r in out["batch_results"]]
    assert len(results) >= 6 and all(r["ok"] for r in results)       # 40 per batch
    assert out["brief"]["run_notes"]["postings_analysed"] == out["brief"]["run_notes"]["postings_relevant"] > 200


def test_malformed_llm_output_degrades_gracefully(brain, api):
    api({"Bangalore": 60})
    brain.fail_schemas = {"BriefDraft", "BatchSkills"}
    _, _, out = run("Data Analyst, Bangalore")
    b = out["brief"]
    assert "template-based" in b["summary"] and b["hiring_outlook"]["rating"] == "Competitive"
    assert b["recommendations"]["top_skills"] == []
    assert any("analysis batch" in a for a in b["run_notes"]["assumptions"])
    assert b["recommendations"]["salary_band"] is not None      # numbers unaffected by LLM failure


def test_plan_approval_pause_with_edit(brain, api):
    fake = api({"Bangalore": 60})
    g, cfg, out = run("Data Analyst, Bangalore", approve_plan=True)
    assert out["__interrupt__"][0].value["type"] == "approve_plan"
    out = g.invoke(Command(resume="Data Scientist, ML Analyst"), cfg)
    assert {c["what"] for c in fake.calls} == {"Data Scientist", "ML Analyst"}
    assert any("edited the search titles" in a for a in out["brief"]["run_notes"]["assumptions"])


def test_location_falls_back_to_request_text_and_provisional_notes_are_not_kept(monkeypatch):
    from scout import nodes
    from scout.schemas import IntakeResult

    # model forgets the location after "Whole state": we keep 'Texas' from the request
    monkeypatch.setattr(nodes, "structured_invoke",
                        lambda schema, msgs: IntakeResult(role="Software Engineer", location=None))
    out = nodes.intake({"request": "Engineer, Texas", "clarify_rounds": 1,
                        "clarifications": [{"question": "city?", "answer": "Whole state"}]})
    assert out["location"] == "Texas" and out["questions"] == []
    assert any("Location taken directly" in n for n in out["run_notes"])

    # a provisional pass (still asking) must not leave notes behind
    monkeypatch.setattr(nodes, "structured_invoke",
                        lambda schema, msgs: IntakeResult(role=None, role_question="Which discipline?"))
    out = nodes.intake({"request": "Engineer, Texas"})
    assert out["questions"] == ["Which discipline?"] and out["run_notes"] == []


def test_every_planned_title_is_searched_even_if_model_calls_the_tool_once(brain, api):
    brain.tool_calls = lambda messages: [{"name": "search_jobs", "id": "c0",
                                          "args": {"what": "Data Analyst", "results_wanted": 20}}]
    fake = api({"Bangalore": 200})
    _, _, out = run("Data Analyst, Bangalore")
    assert {c["what"] for c in fake.calls} == {"Data Analyst", "Business Analyst"}
    assert out["brief"]["run_notes"]["postings_fetched"] >= 100
    notes = out["brief"]["run_notes"]["assumptions"]
    assert any("remaining titles were searched directly" in n for n in notes)
    assert any(n.startswith("Search 'Data Analyst'") for n in notes)


def test_main_title_is_not_starved_by_splitting_the_target(brain, api):
    fake = api({"Bangalore": 213})
    _, _, out = run("Data Analyst, Bangalore")
    assert out["plan"]["target_postings"] == 100
    assert out["brief"]["run_notes"]["postings_fetched"] >= 200   # up to 100 per title, 2 titles
    assert out["brief"]["run_notes"]["postings_analysed"] >= 100
