"""Jobs API exposed as a LangChain tool (Adzuna). Handles pagination, retries and errors."""
import os
import time

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
PAGE_SIZE = 50
MAX_PAGES = 8   # hard cap on API calls per search (free-tier rate limits)


class JobsAPIError(RuntimeError):
    pass


class SearchArgs(BaseModel):
    what: str = Field(description="Job title keywords to search, e.g. 'data analyst'")
    where: str = Field(default="", description="City or region; empty for country-wide")
    country: str = Field(default="in", description="2-letter country code, e.g. in, us, gb")
    max_days_old: int = Field(default=30, ge=1, le=365, description="Only postings newer than this")
    results_wanted: int = Field(default=50, ge=10, le=200, description="How many postings to fetch")


def _get_with_retry(url: str, params: dict, attempts: int = 3) -> dict:
    """GET with exponential backoff on timeouts, 429 and 5xx. Fails fast on auth errors."""
    base = float(os.getenv("JOBS_BACKOFF_BASE", "1.5"))
    last = "unknown error"
    for i in range(attempts):
        try:
            resp = requests.get(url, params=params, timeout=15)
        except (requests.Timeout, requests.ConnectionError) as e:
            last = f"network error: {type(e).__name__}"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()
                except ValueError:
                    last = "invalid JSON from jobs API"
            elif resp.status_code in (401, 403):
                raise JobsAPIError("Adzuna rejected the credentials (check ADZUNA_APP_ID / ADZUNA_APP_KEY)")
            elif resp.status_code == 429 or resp.status_code >= 500:
                last = f"HTTP {resp.status_code} (rate limited or server error)"
            else:
                raise JobsAPIError(f"Adzuna returned HTTP {resp.status_code}")
        time.sleep(base * (2 ** i))
    raise JobsAPIError(f"Jobs API failed after {attempts} attempts: {last}")


def _normalise(r: dict) -> dict:
    return {
        "id": str(r.get("id", "")),
        "title": (r.get("title") or "").strip(),
        "company": ((r.get("company") or {}).get("display_name") or "").strip(),
        "location": ((r.get("location") or {}).get("display_name") or "").strip(),
        "description": (r.get("description") or "")[:1200],
        "created": r.get("created"),
        "salary_min": r.get("salary_min"),
        "salary_max": r.get("salary_max"),
        # Adzuna sometimes ESTIMATES salaries ("1"). Those are not employer-disclosed pay.
        "salary_is_predicted": str(r.get("salary_is_predicted", "0")) == "1",
        "contract_type": r.get("contract_type"),
        "url": r.get("redirect_url"),
    }


@tool(args_schema=SearchArgs)
def search_jobs(what: str, where: str = "", country: str = "in",
                max_days_old: int = 30, results_wanted: int = 50) -> dict:
    """Search real job postings on Adzuna for one title query. Returns postings (title, company,
    location, description, created date, salary fields) plus an 'error' string if the API failed
    part-way. Call once per job title variant."""
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"postings": [], "total_available": 0,
                "error": "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set"}
    postings: list[dict] = []
    total, error = 0, None
    try:
        for page in range(1, MAX_PAGES + 1):
            params = {"app_id": app_id, "app_key": app_key, "what": what,
                      "results_per_page": PAGE_SIZE, "max_days_old": max_days_old}
            if where:
                params["where"] = where
            data = _get_with_retry(f"{BASE_URL}/{country}/search/{page}", params)
            total = data.get("count", total)
            results = data.get("results", [])
            if not results:                       # no more pages
                break
            postings.extend(_normalise(r) for r in results)
            # The API may return fewer rows per page than we ask for, so we stop on the
            # NUMBER collected, not on a short page.
            if len(postings) >= results_wanted or (total and len(postings) >= total):
                break
            time.sleep(0.3)  # be polite to the free tier
    except JobsAPIError as e:
        error = str(e)       # keep whatever we already fetched; the graph decides what to do
    return {"postings": postings[:results_wanted], "total_available": total, "error": error}
