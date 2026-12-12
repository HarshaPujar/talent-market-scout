"""Pydantic models: LLM structured outputs (drafts) and the final market brief."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- LLM outputs ----------
class IntakeResult(BaseModel):
    """Parsed hiring request plus any clarifying questions we still need answered."""
    role: Optional[str] = Field(default=None, description="Specific job title, or null if too generic/missing")
    location: Optional[str] = Field(default=None, description="City/state/country, or null if missing/ambiguous")
    seniority: Optional[str] = None
    work_mode: Optional[Literal["remote", "onsite", "hybrid"]] = None
    currency: Optional[str] = Field(default=None, description="ISO currency code if the user asked for one")
    role_question: Optional[str] = Field(
        default=None, description="Ask ONLY if the role is a generic title with no discipline (e.g. 'Engineer'); else null")
    location_question: Optional[str] = Field(
        default=None, description="Ask ONLY if the location is missing or ambiguous (e.g. a state could mean one city or all of it); else null")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="1-5 job title variants to search")
    location_query: str = Field(description="City or region for the search; empty string if country-wide")
    country: str = Field(description="2-letter country code, lowercase (e.g. in, us, gb)")
    max_days_old: int = Field(default=30, description="Only postings newer than this many days")
    target_postings: int = Field(default=100, description="Total postings wanted across all searches")


class TitleVariants(BaseModel):
    titles: list[str] = Field(description="Extra related job titles for the same role")


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkills(BaseModel):
    items: list[PostingSkills]


class InsightDraft(BaseModel):
    topic: Literal["demand", "compensation", "skills", "employers"]
    finding: str


class BriefDraft(BaseModel):
    summary: str
    insights: list[InsightDraft]
    recommended_title: str
    outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    outlook_reason: str


# ---------- Final brief ----------
class Insight(BaseModel):
    topic: str
    finding: str
    confidence: Literal["High", "Medium", "Low"]
    postings_behind: int


class SkillStat(BaseModel):
    skill: str
    postings: int
    share: float


class SalaryBand(BaseModel):
    currency: str
    period: str = "annual"
    low: int       # 25th percentile
    median: int
    high: int      # 75th percentile
    postings_with_pay: int


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    top_skills: list[SkillStat]


class HiringOutlook(BaseModel):
    rating: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA]
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    search_retries: int
    assumptions: list[str]


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
