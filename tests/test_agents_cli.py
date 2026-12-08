import json

import pytest

from culinary_kb.__main__ import main
from culinary_kb.agents.cli import DryRunLLM
from culinary_kb.agents.specs import TASKS


@pytest.fixture
def user_file(tmp_path):
    path = tmp_path / "history.txt"
    path.write_text("Visited Green Earth Cafe (Vegan) 3 times.", encoding="utf-8")
    return path


def test_dry_run_needs_no_api_key_and_makes_no_calls(user_file, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("culinary_kb.llm.build_llm", lambda s: pytest.fail("must not build a model"))

    code = main(["--env-file", "does-not-exist.env", "recommend", str(user_file), "--dry-run"])

    out = capsys.readouterr().out
    assert code == 0
    assert f"Dry run: {len(TASKS)} model calls would be made." in out
    assert "Recommendation Expert" in out


def test_dry_run_show_prompts_prints_the_user_data(user_file, capsys):
    code = main(["recommend", str(user_file), "--dry-run", "--show-prompts"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Visited Green Earth Cafe" in out
    assert "--- system ---" in out


def test_missing_file_is_reported(tmp_path, capsys):
    code = main(["recommend", str(tmp_path / "nope.txt"), "--dry-run"])
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_empty_file_is_reported(tmp_path, capsys):
    empty = tmp_path / "empty.txt"
    empty.write_text("   \n", encoding="utf-8")
    code = main(["recommend", str(empty), "--dry-run"])
    assert code == 2
    assert "empty" in capsys.readouterr().err


def test_live_run_without_key_reports_configuration_error(user_file, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = main(["--env-file", "does-not-exist.env", "recommend", str(user_file)])
    assert code == 2
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_live_run_writes_every_output_to_json(user_file, monkeypatch, tmp_path, capsys):
    counter = {"n": 0}  # shared by the light and heavy clients, so the calls number 1 to 6 overall

    class FakeClaude:
        def chat(self, system_msg, user_msg):
            counter["n"] += 1
            return f"answer {counter['n']}"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("culinary_kb.llm.build_llm", lambda settings, model_id=None: FakeClaude())
    out_file = tmp_path / "out" / "result.json"

    code = main(["--env-file", "none.env", "recommend", str(user_file), "--out", str(out_file)])

    assert code == 0
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert list(saved) == [task.key for task in TASKS]
    assert saved["generate_recommendations"] == "answer 6"
    assert "answer 6" in capsys.readouterr().out


def test_steps_flag_prints_every_task(user_file, monkeypatch, capsys):
    class FakeClaude:
        def chat(self, system_msg, user_msg):
            return "ok"

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("culinary_kb.llm.build_llm", lambda settings, model_id=None: FakeClaude())
    main(["--env-file", "none.env", "recommend", str(user_file), "--steps"])
    out = capsys.readouterr().out
    for title in ("1. User profile", "4. Food styles", "6. Recommendations"):
        assert title in out


def test_dry_run_llm_records_calls():
    llm = DryRunLLM()
    assert llm.chat("sys", "user") == "[dry run: output of call 1]"
    assert llm.calls == [("sys", "user")]


def test_all_six_tasks_run_on_the_light_client():
    from culinary_kb.agents import run_recommendation_workflow

    class Named:
        def __init__(self, name):
            self.name = name
            self.calls = []

        def chat(self, system_msg, user_msg):
            self.calls.append(system_msg)
            return self.name

    heavy, light = Named("heavy"), Named("light")
    result = run_recommendation_workflow(heavy, "data", light_llm=light)

    assert result.recommendations == "light"
    assert heavy.calls == []
    assert len(light.calls) == 7


def test_dry_run_labels_which_model_each_task_uses(user_file, capsys):
    main(["recommend", str(user_file), "--dry-run", "--light-model", "claude-haiku-5-5", "--heavy-model", "claude-opus-5-5"])
    out = capsys.readouterr().out
    assert "[1. User profile] agent: User Profile Generator  model: claude-haiku-5-5" in out
    assert "[6. Recommendations] agent: Recommendation Expert  model: claude-haiku-5-5" in out
