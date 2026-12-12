"""Deterministic logic: relevance, dedupe, salary normalisation, skill merging, stats, brief assembly.

The LLM only (a) extracts skills per posting and (b) phrases the narrative. Every NUMBER in the
brief is computed here from the postings, so it is traceable.
"""
import json
import re
import statistics
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from . import config
from .schemas import (HiringOutlook, Insight, MarketBrief, QA, Recommendations, RunNotes,
                      SalaryBand, SkillStat)

# ---------------------------------------------------------------- relevance + dedupe
_SENIORITY = {"senior", "junior", "sr", "jr", "lead", "principal", "staff", "associate",
              "entry", "level", "intern", "trainee", "head", "chief", "i", "ii", "iii"}
_STOP = {"the", "a", "an", "and", "of", "for", "in", "at", "to"}


def _tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9+#]+", (text or "").lower())
    return [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in toks]


def is_relevant(posting_title: str, title_variants: list[str]) -> bool:
    """A posting is relevant if >=60% of the core words of any title variant appear in its title."""
    ptoks = set(_tokens(posting_title))
    for variant in title_variants:
        all_toks = _tokens(variant)
        core = {t for t in all_toks if t not in _SENIORITY and t not in _STOP} or set(all_toks)
        if core and len(core & ptoks) / len(core) >= 0.6:
            return True
    return False


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def dedupe(existing: list[dict], new: list[dict]) -> list[dict]:
    """Merge `new` into `existing`, dropping repeats by id and by (title, company, location)."""
    seen_ids = {p["id"] for p in existing if p.get("id")}
    seen_keys = {(_norm(p["title"]), _norm(p["company"]), _norm(p["location"])) for p in existing}
    out = list(existing)
    for p in new:
        key = (_norm(p["title"]), _norm(p["company"]), _norm(p["location"]))
        if (p.get("id") and p["id"] in seen_ids) or key in seen_keys:
            continue
        seen_ids.add(p.get("id"))
        seen_keys.add(key)
        out.append(p)
    return out


# ---------------------------------------------------------------- skills
_ALIASES = {
    "postgres": "postgresql", "postgre sql": "postgresql", "psql": "postgresql",
    "js": "javascript", "java script": "javascript", "ecmascript": "javascript",
    "ts": "typescript", "py": "python", "python3": "python", "python 3": "python",
    "ms excel": "excel", "microsoft excel": "excel", "advanced excel": "excel",
    "powerbi": "power bi", "microsoft power bi": "power bi", "ms power bi": "power bi",
    "my sql": "mysql", "mongo": "mongodb", "mongo db": "mongodb",
    "scikit learn": "scikit-learn", "sklearn": "scikit-learn",
    "amazon web services": "aws", "gcp": "google cloud", "google cloud platform": "google cloud",
    "k8s": "kubernetes", "reactjs": "react", "react js": "react", "node": "node.js",
    "nodejs": "node.js", "node js": "node.js", "ml": "machine learning",
    "rest api": "rest apis", "restful apis": "rest apis", "restful api": "rest apis",
    "tableau desktop": "tableau", "ms sql server": "sql server", "mssql": "sql server",
}
_DISPLAY = {
    "sql": "SQL", "postgresql": "PostgreSQL", "mysql": "MySQL", "mongodb": "MongoDB",
    "aws": "AWS", "javascript": "JavaScript", "typescript": "TypeScript", "power bi": "Power BI",
    "excel": "Excel", "python": "Python", "scikit-learn": "scikit-learn", "node.js": "Node.js",
    "rest apis": "REST APIs", "sql server": "SQL Server", "google cloud": "Google Cloud",
    "machine learning": "Machine Learning", "kubernetes": "Kubernetes", "react": "React",
    "tableau": "Tableau", "fastapi": "FastAPI", "django": "Django", "docker": "Docker",
    "git": "Git", "etl": "ETL", "nosql": "NoSQL", "pandas": "pandas", "numpy": "NumPy",
}


def _skill_key(skill: str) -> str:
    key = re.sub(r"[^a-z0-9+#.\- ]", " ", skill.lower())
    key = re.sub(r"\s+", " ", key).strip()
    return _ALIASES.get(key, key)


def canonical_skill(skill: str) -> str:
    key = _skill_key(skill)
    if key in _DISPLAY:
        return _DISPLAY[key]
    return skill.strip() if any(c.isupper() for c in skill) else key.title()


# ---------------------------------------------------------------- salary
_HOURLY_BELOW = {"INR": 3000, "JPY": 10000}   # a yearly figure below this is really hourly
HOURS_PER_YEAR = 2080


def annual_salary(p: dict, currency: str) -> tuple[Optional[float], str]:
    """Return (annual salary or None, status). status in {"ok","hourly","predicted","none"}."""
    if p.get("salary_is_predicted"):
        return None, "predicted"             # estimated by the API, NOT employer-disclosed
    vals = [v for v in (p.get("salary_min"), p.get("salary_max")) if v and v > 0]
    if not vals:
        return None, "none"
    mid = sum(vals) / len(vals)
    if mid < _HOURLY_BELOW.get(currency, 500):
        return mid * HOURS_PER_YEAR, "hourly"
    return mid, "ok"


# ---------------------------------------------------------------- stats
def _quartiles(data: list[float]) -> tuple[float, float, float]:
    if len(data) == 1:
        return data[0], data[0], data[0]
    q = statistics.quantiles(data, n=4, method="inclusive")
    return q[0], q[1], q[2]


def compute_stats(postings: list[dict], batch_results: list[dict], fetched_raw: int,
                  currency: str, now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    n = len(postings)

    # demand
    ages = []
    for p in postings:
        try:
            created = datetime.fromisoformat(str(p.get("created")).replace("Z", "+00:00"))
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            ages.append(max((now - created).days, 0))
        except (ValueError, TypeError):
            continue
    employers: Counter = Counter()
    display: dict[str, str] = {}
    for p in postings:
        name = p.get("company", "").strip()
        if name and _norm(name) not in {"confidential", "unknown", ""}:
            employers[_norm(name)] += 1
            display.setdefault(_norm(name), name)
    demand = {
        "relevant_postings": n,
        "median_age_days": statistics.median(ages) if ages else None,
        "share_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 2) if ages else None,
        "share_last_30_days": round(sum(a <= 30 for a in ages) / len(ages), 2) if ages else None,
        "distinct_employers": len(employers),
        "top_employers": [{"name": display[k], "postings": c} for k, c in employers.most_common(5)],
    }

    # compensation
    annuals, hourly, predicted = [], 0, 0
    for p in postings:
        val, status = annual_salary(p, currency)
        predicted += status == "predicted"
        hourly += status == "hourly"
        if val:
            annuals.append(val)
    dropped = 0
    if len(annuals) >= 5:                     # drop obvious junk (e.g. 1, or 99999999)
        med = statistics.median(annuals)
        kept = [a for a in annuals if med / 10 <= a <= med * 10]
        dropped, annuals = len(annuals) - len(kept), kept
    comp = {"currency": currency, "period": "annual", "postings_with_pay": len(annuals),
            "disclosure_share": round(len(annuals) / n, 2) if n else 0.0,
            "hourly_converted": hourly, "predicted_excluded": predicted, "outliers_dropped": dropped,
            "p25": None, "median": None, "p75": None}
    if annuals:
        p25, med, p75 = _quartiles(sorted(annuals))
        comp.update(p25=round(p25), median=round(med), p75=round(p75))

    # skills: counted ONCE per posting, variants merged
    counts: Counter = Counter()
    analysed = 0
    for r in batch_results:
        if not r.get("ok"):
            continue
        analysed += r["n"]
        for _pid, skills in r["skills"].items():
            counts.update({canonical_skill(s) for s in skills if s and s.strip()})
    skills = [{"skill": s, "postings": c, "share": round(c / analysed, 2)}
              for s, c in counts.most_common(15)] if analysed else []

    return {"fetched_raw": fetched_raw, "relevant": n, "analysed": analysed,
            "demand": demand, "compensation": comp, "skills": skills}


def stats_for_llm(stats: dict) -> dict:
    """Copy of the stats where every fraction is a clearly named PERCENT, so the LLM cannot misread
    0.37 or 1.0 as '0.37%' or '1%'."""
    out = json.loads(json.dumps(stats))
    d, c = out["demand"], out["compensation"]
    for key in ("share_last_7_days", "share_last_30_days"):
        v = d.pop(key, None)
        d[key.replace("share_", "percent_")] = None if v is None else round(v * 100)
    c["disclosure_percent"] = round(c.pop("disclosure_share") * 100)
    out["skills"] = [{"skill": x["skill"], "postings": x["postings"], "percent_of_postings": round(x["share"] * 100)}
                     for x in out["skills"]]
    return out


# ---------------------------------------------------------------- confidence + brief
def confidence_for(n: int, topic: str, disclosure_share: Optional[float] = None) -> str:
    """High >= 30 postings behind the insight; Medium 10-29; Low < 10.
    Pay insights are capped at Medium when under 20% of postings disclose pay (unrepresentative)."""
    level = "High" if n >= 30 else "Medium" if n >= 10 else "Low"
    if topic == "compensation" and level == "High" and (disclosure_share or 0) < 0.20:
        level = "Medium"
    return level


def deterministic_insights(stats: dict) -> dict[str, str]:
    d, c, s = stats["demand"], stats["compensation"], stats["skills"]
    out = {
        "demand": f"{d['relevant_postings']} relevant postings found"
                  + (f", median age {d['median_age_days']:g} days." if d["median_age_days"] is not None else "."),
        "employers": ("Top employers: " + ", ".join(f"{e['name']} ({e['postings']})" for e in d["top_employers"]) + ".")
                     if d["top_employers"] else "No employer names available.",
        "skills": ("Most requested skills: " + ", ".join(f"{x['skill']} ({x['postings']})" for x in s[:6]) + ".")
                  if s else "No skill data could be extracted.",
        "compensation": (f"Median {c['currency']} {c['median']:,} per year (middle 50%: {c['p25']:,}-{c['p75']:,}); "
                         f"{c['postings_with_pay']} postings ({c['disclosure_share']:.0%}) disclose pay.")
                        if c["median"] else "Too few postings disclose pay to estimate a salary range.",
    }
    return out


def build_brief(draft, stats: dict, *, role: str, location: str, plan: dict, qa: list[dict],
                retries: int, assumptions: list[str]) -> MarketBrief:
    """Combine the LLM narrative (draft, may be None) with Python-computed numbers."""
    det = deterministic_insights(stats)
    c = stats["compensation"]
    n_rel, n_an = stats["relevant"], stats["analysed"]
    behind = {"demand": n_rel, "employers": n_rel, "skills": n_an, "compensation": c["postings_with_pay"]}

    text = dict(det)
    if draft is not None:                       # prefer the LLM wording where it provided one
        for ins in draft.insights:
            if ins.finding.strip():
                text[ins.topic] = ins.finding.strip()

    insights = [Insight(topic=t, finding=text[t], postings_behind=behind[t],
                        confidence=confidence_for(behind[t], t, c["disclosure_share"]))
                for t in ("demand", "compensation", "skills", "employers")]

    band = (SalaryBand(currency=c["currency"], low=c["p25"], median=c["median"], high=c["p75"],
                       postings_with_pay=c["postings_with_pay"]) if c["median"] else None)
    top_skills = [SkillStat(**s) for s in stats["skills"][:8]]

    if n_rel == 0:
        summary = (f"No relevant postings were found for {role} in {location or 'the selected area'} "
                   "even after broadening the search, so no market conclusions can be drawn.")
        outlook = HiringOutlook(rating="Hard to fill",
                                reason="No postings found; this may reflect a niche role or thin API coverage "
                                       "rather than true scarcity. Treat as unknown.")
    elif draft is not None:
        summary = draft.summary
        outlook = HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason)
    else:
        summary = (f"{n_rel} relevant postings were analysed for {role} in {location or 'the selected area'}. "
                   "The narrative model was unavailable, so this summary is template-based.")
        outlook = HiringOutlook(rating="Competitive",
                                reason="Default rating because the LLM was unavailable; review manually.")

    title = (draft.recommended_title if draft else None) or (plan.get("title_variants") or [role])[0]
    return MarketBrief(
        role=role, location=location, summary=summary, insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band, top_skills=top_skills),
        hiring_outlook=outlook,
        run_notes=RunNotes(
            questions_and_answers=[QA(**x) for x in qa],
            postings_fetched=stats["fetched_raw"], postings_relevant=n_rel, postings_analysed=n_an,
            search_retries=retries, assumptions=assumptions),
    )


def render_markdown(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role}" + (f", {b.location}" if b.location else ""), "", "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        L.append(f"- **{i.topic.title()}** ({i.confidence} confidence, {i.postings_behind} postings): {i.finding}")
    r = b.recommendations
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band ({s.currency}, {s.period}):** {s.low:,} - {s.high:,} "
                 f"(median {s.median:,}; based on {s.postings_with_pay} postings that disclose pay)")
    else:
        L.append("- **Salary band:** not enough postings disclose pay")
    if r.top_skills:
        L.append("- **Lead the job description with:** " + ", ".join(
            f"{x.skill} ({x.share:.0%})" for x in r.top_skills))
    L += ["", f"## Hiring outlook: {b.hiring_outlook.rating}", b.hiring_outlook.reason, "", "## Run notes"]
    n = b.run_notes
    for qa in n.questions_and_answers:
        L.append(f"- Asked: {qa.question} Answer: {qa.answer or '(no answer)'}")
    L.append(f"- Postings fetched: {n.postings_fetched}; relevant: {n.postings_relevant}; "
             f"analysed for skills: {n.postings_analysed}; search retries: {n.search_retries}")
    L += [f"- {a}" for a in n.assumptions]
    return "\n".join(L) + "\n"
