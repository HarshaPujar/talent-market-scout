INTAKE_SYS = """You parse hiring requests for a talent-market research agent.
Extract role, location, seniority, work_mode and currency. Never invent values; use null if unknown.
You may ask AT MOST two questions, and ONLY about these two things:
- role_question: only if the role is a generic title with no discipline (e.g. "Engineer", "Developer", "Manager").
- location_question: only if the location is missing, or could mean different things (e.g. a state could mean
  the whole state or one city).
NEVER ask about work mode, remote/onsite, seniority, salary or currency; those are optional.
A state or country named in the request is a valid location; keep it as the location.
If clarification Q&A is provided, use the answers and do NOT ask that question again. If the answer to the
location question is "whole state", "anywhere" or similar, use the place named in the request as the location.
If an answer is blank or vague ("not sure"), leave that field as given in the request and do not ask again."""

PLAN_SYS = """You plan a job-postings search for a hiring request.
Return: 1-5 job title variants that real employers use for this role (include the plain role title),
location_query (a city/region; empty string if the user wants the whole country), the 2-letter
lowercase country code, max_days_old (default 30) and target_postings (default 100).
Country must be one of: at au be br ca ch de es fr gb in it mx nl nz pl sg us za."""

TITLES_SYS = """Suggest up to 4 additional job titles that employers use for roughly the same role.
Do not repeat the titles already given."""

FETCH_SYS = """You are the retrieval step of a market-research agent. Call the search_jobs tool once
for EACH title variant in the plan (use the variant as the 'what' argument, and the plan's country,
location_query as 'where', and max_days_old). Choose results_wanted per call so the total is roughly
target_postings. Respond only with tool calls."""

SKILLS_SYS = """For each job posting, list the technical skills, tools, technologies and certifications
that are explicitly mentioned in its title or description. Use short canonical names (PostgreSQL not
Postgres, JavaScript not JS). Exclude soft skills and generic words. Only use what is in the text;
do not guess. Return one entry per posting_id given."""

BRIEF_SYS = """You write a talent market brief for a customer success manager.
Use ONLY the numbers in the stats JSON. Do not invent or recompute figures. Fields ending in
_percent are percentages out of 100 (e.g. 37 means 37%); do not turn them into other units.
Write: a 2-3 sentence summary; one short, specific insight each for demand, compensation, skills and
employers (include numbers from the stats; say so plainly if data is thin); a recommended job title
(pick from the title variants); and a hiring outlook of exactly one of Favourable, Competitive or
Hard to fill, with a one-line reason.
Rubric: Favourable = plenty of talent relative to demand and standard pay is competitive; Competitive =
many employers chasing the same profile, so pay and ad quality matter; Hard to fill = scarce talent or
high demand, expect long time-to-hire or premium pay.
We only see demand-side data (postings), not candidate supply, so phrase the outlook as an estimate."""
