from __future__ import annotations

import env.controller as controller_mod
from harness.cli import main


class _AlwaysUnavailableController:
    """Stand-in for DesktopController that fails at reset() the same way a
    real one does on a headless box (DisplayUnavailableError), but
    deterministically -- not by actually depending on this machine lacking
    a display. Relying on that was a real bug: on any machine that *does*
    have one, the previous version of this test let execution reach a real,
    unmocked DesktopController.reset(), which sends two real Escape
    keypresses to whatever window has focus during a routine `pytest` run."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def reset(self, seed=None):
        raise controller_mod.DisplayUnavailableError("simulated: no display available")


def test_evaluate_fixtures_writes_report_and_returns_zero(tmp_path, capsys):
    rc = main([
        "evaluate", "--source", "fixtures",
        "--out-dir", str(tmp_path), "--out-label", "cli_test",
    ])

    assert rc == 0
    assert (tmp_path / "cli_test" / "results.json").exists()
    assert (tmp_path / "cli_test" / "summary.md").exists()

    out = capsys.readouterr().out
    assert "find_patient_demographics" in out
    assert "open_patient_chart" in out
    assert "wrote" in out


def test_evaluate_live_requires_task_or_all_tasks(tmp_path, capsys):
    rc = main([
        "evaluate", "--source", "live",
        "--out-dir", str(tmp_path),
    ])

    assert rc == 2
    err = capsys.readouterr().err
    assert "--task" in err


def test_evaluate_live_fails_cleanly_when_controller_not_implemented(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(controller_mod, "DesktopController", _AlwaysUnavailableController)

    rc = main([
        "evaluate", "--source", "live",
        "--task", "open_patient_chart",
        "--n", "1",
        "--out-dir", str(tmp_path),
    ])

    assert rc == 1
    err = capsys.readouterr().err
    assert "no display available" in err
    # should not have written a report, and should not have crashed with a
    # raw traceback bubbling out of main()
    assert not any(tmp_path.iterdir())


def test_evaluate_live_frontier_agent_fails_cleanly_without_api_key(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    rc = main([
        "evaluate", "--source", "live", "--agent", "frontier",
        "--task", "open_patient_chart",
        "--n", "1",
        "--out-dir", str(tmp_path),
    ])

    assert rc == 1
    err = capsys.readouterr().err
    assert "API key" in err
    assert "Traceback" not in err
    assert not any(tmp_path.iterdir())
