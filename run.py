"""CLI: python run.py "Data Analyst, Bangalore" --out samples/clear_data_analyst_bangalore"""
import argparse
import json
import os
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from scout import config  # noqa: F401  (loads .env)
from scout.graph import build_graph


def check_env() -> list[str]:
    missing = [k for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY") if not os.getenv(k)]
    if os.getenv("LLM_MODEL", "groq:").startswith("groq") and not os.getenv("GROQ_API_KEY"):
        missing.append("GROQ_API_KEY")
    return missing


def handle_interrupt(payload: dict, ask=input):
    """Show what the paused graph is asking and return the user's answer for Command(resume=...)."""
    if payload["type"] == "clarify":
        print("\nI need a bit more information:")
        return [ask(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
    plan = payload["plan"]
    print("\nProposed search plan:")
    print(json.dumps(plan, indent=2))
    return ask("Press Enter to approve, or type comma-separated job titles to search instead > ")


def run_request(request: str, approve_plan: bool = False, ask=input) -> dict:
    graph = build_graph()                                   # in-memory checkpointer
    config_ = {"configurable": {"thread_id": str(uuid.uuid4())}}   # same thread id = same paused run
    result = graph.invoke({"request": request, "approve_plan": approve_plan}, config_)
    while "__interrupt__" in result:                        # paused: ask the human, then resume
        answer = handle_interrupt(result["__interrupt__"][0].value, ask)
        result = graph.invoke(Command(resume=answer), config_)
    return result


def save(result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(result["brief_markdown"], encoding="utf-8")
    (out / "questions.json").write_text(json.dumps(result["brief"]["run_notes"]["questions_and_answers"], indent=2), encoding="utf-8")


def main(argv=None, ask=input) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout agent")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--approve-plan", action="store_true", help="pause to approve/edit the search plan")
    ap.add_argument("--out", type=Path, help="folder to save brief.json, brief.md, questions.json")
    args = ap.parse_args(argv)
    try:                                    # Windows consoles default to cp1252; keep unicode safe
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass
    missing = check_env()
    if missing:
        print("Missing environment variables: " + ", ".join(missing) + "\nCopy .env.example to .env and fill them in.")
        return 1
    result = run_request(args.request, args.approve_plan, ask)
    print("\n" + result["brief_markdown"])
    if args.out:
        save(result, args.out)
        print(f"Saved to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
