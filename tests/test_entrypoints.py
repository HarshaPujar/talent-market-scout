from pathlib import Path

from streamlit.testing.v1 import AppTest

import run


def test_cli_asks_questions_and_saves_files(brain, api, tmp_path, monkeypatch, capsys):
    api({"Texas": 60})
    monkeypatch.setenv("GROQ_API_KEY", "z")
    answers = iter(["Software", "Whole state"])
    code = run.main(["Engineer, Texas", "--out", str(tmp_path / "s")], ask=lambda prompt: next(answers))
    assert code == 0
    assert (tmp_path / "s" / "brief.json").exists() and (tmp_path / "s" / "brief.md").exists()
    assert "Whole state" in (tmp_path / "s" / "questions.json").read_text()


def test_cli_reports_missing_keys(monkeypatch, capsys):
    for k in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert run.main(["Data Analyst, Pune"]) == 1
    assert "ADZUNA_APP_ID" in capsys.readouterr().out


def test_streamlit_ui_handles_the_pause(brain, api):
    api({"Texas": 60})
    at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"), default_timeout=30).run()
    at.text_input(key="request").set_value("Engineer, Texas")
    at.button(key="start").click().run()
    assert len(at.text_input) == 2 and not at.exception        # two clarifying questions shown
    at.text_input(key="q0").set_value("Software")
    at.text_input(key="q1").set_value("Whole state")
    at.button(key="answer").click().run()
    assert not at.exception
    assert any("Talent Market Brief" in m.value for m in at.markdown)
