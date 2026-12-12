from scout.analysis import (annual_salary, canonical_skill, compute_stats, confidence_for, dedupe, is_relevant)


def test_skill_variants_merge():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("ms excel") == "Excel" and canonical_skill("JS") == "JavaScript"


def test_relevance_ignores_seniority_and_requires_core_words():
    assert is_relevant("Senior Data Analyst - Pricing", ["Data Analyst"])
    assert is_relevant("Data Analysts", ["Data Analyst"])
    assert not is_relevant("Sales Manager", ["Data Analyst"])


def test_dedupe_by_id_and_by_title_company_location():
    a = {"id": "1", "title": "Data Analyst", "company": "X", "location": "Pune"}
    dup_id = {"id": "1", "title": "Other", "company": "Y", "location": "Z"}
    dup_key = {"id": "2", "title": "data  analyst", "company": "x", "location": "PUNE"}
    new = {"id": "3", "title": "Data Analyst", "company": "X", "location": "Delhi"}
    assert len(dedupe([a], [dup_id, dup_key, new])) == 2


def test_salary_normalisation():
    assert annual_salary({"salary_min": 600000, "salary_max": 800000}, "INR") == (700000, "ok")
    assert annual_salary({"salary_min": 500, "salary_max": 500}, "INR")[1] == "hourly"
    assert annual_salary({"salary_min": 30, "salary_max": 40}, "USD") == (35 * 2080, "hourly")
    assert annual_salary({"salary_min": 5, "salary_max": 9, "salary_is_predicted": True}, "USD") == (None, "predicted")
    assert annual_salary({}, "USD") == (None, "none")


def test_confidence_thresholds():
    assert confidence_for(30, "skills") == "High" and confidence_for(29, "skills") == "Medium"
    assert confidence_for(9, "skills") == "Low"
    assert confidence_for(50, "compensation", 0.1) == "Medium"     # low disclosure caps pay insights


def test_stats_counts_skill_once_per_posting_and_handles_empty():
    ps = [{"id": "a", "title": "t", "company": "A", "created": "2026-12-01T00:00:00Z", "salary_min": None},
          {"id": "b", "title": "t", "company": "A", "created": "bad-date"}]
    batches = [{"ok": True, "n": 2, "skills": {"a": ["SQL", "sql", "Postgres"], "b": ["postgresql"]}}]
    s = compute_stats(ps, batches, 5, "INR")
    top = {x["skill"]: x["postings"] for x in s["skills"]}
    assert top == {"SQL": 1, "PostgreSQL": 2}
    assert s["compensation"]["median"] is None
    empty = compute_stats([], [], 0, "INR")
    assert empty["skills"] == [] and empty["demand"]["top_employers"] == []


def test_stats_for_llm_uses_unambiguous_percentages():
    from scout.analysis import stats_for_llm
    stats = compute_stats([{"id": "a", "title": "t", "company": "A", "created": "2026-12-10T00:00:00Z"}],
                          [{"ok": True, "n": 1, "skills": {"a": ["SQL"]}}], 1, "INR")
    out = stats_for_llm(stats)
    assert out["demand"]["percent_last_30_days"] == 100 and "share_last_30_days" not in out["demand"]
    assert out["compensation"]["disclosure_percent"] == 0
    assert out["skills"][0]["percent_of_postings"] == 100
