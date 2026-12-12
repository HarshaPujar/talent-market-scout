from scout.tools import search_jobs


def test_pagination_continues_when_api_returns_short_pages(env, api):
    fake = api({"Pune": 300}, page_size=20)          # API gives 20 rows per page, not 50
    out = search_jobs.invoke({"what": "data analyst", "where": "Pune", "country": "in", "results_wanted": 100})
    assert len(out["postings"]) == 100 and out["error"] is None
    assert len(fake.calls) == 5


def test_stops_when_results_run_out(env, api):
    fake = api({"Pune": 30}, page_size=20)
    out = search_jobs.invoke({"what": "data analyst", "where": "Pune", "country": "in", "results_wanted": 100})
    assert len(out["postings"]) == 30 and len(fake.calls) == 2
