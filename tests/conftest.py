"""Fakes so the whole graph can be tested offline: a scripted LLM and a fake Adzuna API."""
import re
from datetime import datetime, timedelta, timezone

import pytest
import requests
from langchain_core.messages import AIMessage

from scout import nodes
from scout.schemas import (BatchSkills, BriefDraft, InsightDraft, IntakeResult, PostingSkills,
                           SearchPlan, TitleVariants)


class Brain:
    """Scripted 'LLM'. Override attributes per test."""
    results_wanted = 50
    fail_schemas: set = set()          # schema class names that should raise
    skills = ["Postgres", "PostgreSQL", "sql", "SQL", "Python"]

    def structured(self, schema, messages):
        if schema.__name__ in self.fail_schemas:
            raise ValueError("malformed output")
        text = "\n".join(m.content for m in messages)
        if schema is IntakeResult:
            req = re.search(r"Request: (.*)", text).group(1)
            role, _, loc = [s.strip() for s in req.partition(",")]
            if role.lower() == "engineer":
                if "Q:" not in text:
                    return IntakeResult(role_question="Which kind of engineer (software, civil, mechanical)?",
                                        location_question="Whole state or a specific city?")
                return IntakeResult(role="Software Engineer", location=loc or "Texas")
            return IntakeResult(role=role, location=loc or None)
        if schema is SearchPlan:
            role = re.search(r"Role: (.*)", text).group(1)
            loc = re.search(r"Location: (.*)", text).group(1)
            loc = "" if loc == "not specified" else loc
            return SearchPlan(title_variants=[role, "Business " + role.split()[-1]], location_query=loc,
                              country="us" if "Texas" in loc else "in")
        if schema is TitleVariants:
            return TitleVariants(titles=["Reporting Analyst", "BI Analyst"])
        if schema is BatchSkills:
            ids = re.findall(r"posting_id=(\S+?)\]", text)
            return BatchSkills(items=[PostingSkills(posting_id=i, skills=list(self.skills)) for i in ids])
        if schema is BriefDraft:
            return BriefDraft(summary="Test summary.", recommended_title="Data Analyst",
                              insights=[InsightDraft(topic="demand", finding="LLM demand text")],
                              outlook="Competitive", outlook_reason="Many employers, similar profile.")
        raise AssertionError(f"unexpected schema {schema}")

    def tool_calls(self, messages):
        import json
        plan = json.loads(messages[-1].content)
        return [{"name": "search_jobs", "id": f"c{i}", "args": {"what": t, "results_wanted": self.results_wanted}}
                for i, t in enumerate(plan["title_variants"])]


class _Structured:
    def __init__(self, brain, schema): self.brain, self.schema = brain, schema
    def invoke(self, messages): return self.brain.structured(self.schema, messages)


class _Tools:
    def __init__(self, brain): self.brain = brain
    def invoke(self, messages):
        return AIMessage(content="", tool_calls=self.brain.tool_calls(messages))


class FakeModel:
    def __init__(self, brain): self.brain = brain
    def with_structured_output(self, schema): return _Structured(self.brain, schema)
    def bind_tools(self, tools): return _Tools(self.brain)


class FakeAdzuna:
    """Fake requests.get. `supply` maps a 'where' value ('' for country-wide) to postings available per query."""
    def __init__(self, supply, status=200, page_size=50):
        self.supply, self.status, self.calls, self.page_size = supply, status, [], page_size

    def __call__(self, url, params=None, timeout=None):
        self.calls.append(dict(params))
        if self.status == "timeout":
            raise requests.Timeout()
        resp = type("R", (), {})()
        resp.status_code = self.status
        total = self.supply.get(params.get("where", ""), 0)
        page = int(url.rsplit("/", 1)[1])
        start = (page - 1) * self.page_size
        what = params["what"]
        now = datetime.now(timezone.utc)
        results = []
        for i in range(start, min(start + self.page_size, total)):
            # postings are 'Data Analyst'-style titles; ids overlap across variants to test dedupe
            title = f"{what.title()} (Team {i})"
            salary = {}
            if i % 3 == 0:
                salary = {"salary_min": 600000 + i * 1000, "salary_max": 900000 + i * 1000, "salary_is_predicted": "0"}
            elif i % 7 == 0:
                salary = {"salary_min": 1, "salary_max": 1, "salary_is_predicted": "1"}
            results.append({"id": f"{what[:3]}-{i}", "title": title, "company": {"display_name": f"Company {i % 12}"},
                            "location": {"display_name": "Bangalore"}, "description": f"We need SQL and Python. #{i}",
                            "created": (now - timedelta(days=i % 20)).isoformat(), **salary})
        resp.json = lambda: {"count": total, "results": results}
        return resp


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setenv("LLM_RETRY_DELAY", "0")
    monkeypatch.setenv("JOBS_BACKOFF_BASE", "0")
    monkeypatch.setattr("scout.tools.time.sleep", lambda s: None)


@pytest.fixture
def brain(env, monkeypatch):
    b = Brain()
    b.fail_schemas = set()
    monkeypatch.setattr("scout.llm.get_model", lambda fallback=False: FakeModel(b))
    monkeypatch.setattr(nodes, "get_model", lambda fallback=False: FakeModel(b))
    return b


@pytest.fixture
def api(monkeypatch):
    def install(supply, status=200, page_size=50):
        fake = FakeAdzuna(supply, status, page_size)
        monkeypatch.setattr("scout.tools.requests.get", fake)
        return fake
    return install
