from __future__ import annotations

import numpy as np
import pytest

from agent.scripted_agent import ScriptedAgent
from env.actions import Click, Done
from env.observation import Observation
from harness.evaluate import load_fixture_results, run_episode, run_task
from harness.metrics import aggregate


# ---------------------------------------------------------------------------
# Fakes for exercising the live-style loop without a real desktop/model
# ---------------------------------------------------------------------------

_BLANK_OBS = Observation(screenshot=np.zeros((10, 10, 3), dtype=np.uint8))

_TASK = {
    "id": "fake_task",
    "goal": "do the thing",
    "max_steps": 5,
    "reset_seed": "seed_a",
    "expected_outcome": {
        "description": "the thing is done",
        "observable_text_hints": ["Done Screen"],
        "failure_hints": ["Error"],
    },
}


class FakeController:
    def __init__(self, screenshots_after_reset=None, raise_on_apply=False):
        self.applied = []
        self.reset_calls = []
        self._raise_on_apply = raise_on_apply
        self._screen_text = "Done Screen"

    def reset(self, seed):
        self.reset_calls.append(seed)
        return _BLANK_OBS

    def apply(self, action):
        if self._raise_on_apply:
            raise RuntimeError("simulated controller failure")
        self.applied.append(action)

    def screenshot(self):
        return _BLANK_OBS


class NeverDoneAgent:
    """Always returns Click; never emits Done -- used to exercise the
    max_steps timeout path."""

    def reset(self, task):
        pass

    def act(self, observation):
        return Click(x=1, y=1)


def _text_extractor_always_success(observation):
    return ["Done Screen"]


def _text_extractor_always_failure(observation):
    return ["Nothing here"]


# ---------------------------------------------------------------------------
# Live-style loop mechanics
# ---------------------------------------------------------------------------


def test_run_episode_success_path():
    agent = ScriptedAgent([Click(x=1, y=2), Done(success=True)])
    controller = FakeController()

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r1",
        text_extractor=_text_extractor_always_success,
    )

    assert result.status == "completed"
    assert result.agent_claimed_success is True
    assert result.verified_success is True
    assert result.failure_bucket is None
    assert result.steps_taken == 1  # one Click applied before Done
    assert controller.reset_calls == ["seed_a"]
    assert len(controller.applied) == 1


def test_run_episode_catches_false_success_claim():
    """Agent claims success but the screen doesn't back it up -- the whole
    point of independent verification."""
    agent = ScriptedAgent([Click(x=1, y=2), Done(success=True)])
    controller = FakeController()

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r2",
        text_extractor=_text_extractor_always_failure,
    )

    assert result.agent_claimed_success is True
    assert result.verified_success is False
    assert result.failure_bucket is not None


def test_run_episode_timeout_when_agent_never_calls_done():
    agent = NeverDoneAgent()
    controller = FakeController()

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r3",
        text_extractor=_text_extractor_always_failure,
    )

    assert result.status == "timeout"
    assert result.steps_taken == _TASK["max_steps"]
    assert result.failure_bucket == "timeout"


def test_run_episode_marks_controller_exceptions_as_error(capsys):
    agent = ScriptedAgent([Click(x=1, y=2), Done(success=True)])
    controller = FakeController(raise_on_apply=True)

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r4",
        text_extractor=_text_extractor_always_failure,
    )

    assert result.status == "error"
    assert result.failure_bucket == "env_flake"
    # The actual bug this guards against: the exception used to be silently
    # discarded entirely (no message, no logging, nowhere). Confirm it's
    # both captured on the result AND printed immediately to stderr.
    assert result.error_message is not None
    assert "simulated controller failure" in result.error_message
    err = capsys.readouterr().err
    assert "r4" in err
    assert "simulated controller failure" in err


def test_run_episode_error_verified_success_does_not_hide_error_message():
    """The exact scenario found live: a run that errors mid-episode but
    still verifies successful (e.g. the crash happens right after a click
    that had already reached the goal) must still carry error_message --
    a clean verified_success=True must not be allowed to make the error
    invisible on the RunResult itself, even though failure_bucket ends up
    None for it (see harness/metrics.py's n_errored for why that's tracked
    separately)."""
    agent = ScriptedAgent([Click(x=1, y=2), Done(success=True)])
    controller = FakeController(raise_on_apply=True)

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r5",
        text_extractor=_text_extractor_always_success,  # verifier says success anyway
    )

    assert result.status == "error"
    assert result.verified_success is True
    assert result.failure_bucket is None  # correct per current taxonomy design
    assert result.error_message is not None  # but the error itself must still be visible
    assert "simulated controller failure" in result.error_message


def test_run_task_default_seed_repeats_task_reset_seed():
    agent = ScriptedAgent([Done(success=True)])
    controller = FakeController()

    results = run_task(
        agent, controller, _TASK, n=3,
        text_extractor=_text_extractor_always_success,
    )

    assert len(results) == 3
    assert controller.reset_calls == ["seed_a", "seed_a", "seed_a"]
    assert {r.run_id for r in results} == {"fake_task-000", "fake_task-001", "fake_task-002"}


def test_run_task_requires_n_or_seeds():
    agent = ScriptedAgent([Done(success=True)])
    controller = FakeController()
    with pytest.raises(ValueError):
        run_task(agent, controller, _TASK, text_extractor=_text_extractor_always_success)


def test_run_episode_writes_artifacts_when_root_given(tmp_path):
    agent = ScriptedAgent([Click(x=1, y=2), Done(success=True)])
    controller = FakeController()

    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r5",
        text_extractor=_text_extractor_always_success,
        artifacts_root=tmp_path,
    )

    assert result.artifacts_dir == str(tmp_path / "r5")
    run_dir = tmp_path / "r5"
    assert (run_dir / "trace.json").exists()
    assert (run_dir / "final.png").exists()
    assert (run_dir / "screenshots" / "step_000.png").exists()


def test_run_episode_artifacts_dir_is_none_without_root():
    agent = ScriptedAgent([Done(success=True)])
    controller = FakeController()
    result = run_episode(
        agent, controller, _TASK, seed="seed_a", run_id="r6",
        text_extractor=_text_extractor_always_success,
    )
    assert result.artifacts_dir is None


# ---------------------------------------------------------------------------
# Offline fixture replay
# ---------------------------------------------------------------------------


def test_load_fixture_results_matches_fixture_count():
    results = load_fixture_results()
    assert len(results) == 5
    assert {r.run_id for r in results} == {
        "fpd-001", "fpd-002", "fpd-003", "opc-001", "opc-002",
    }


def test_load_fixture_results_feeds_metrics_end_to_end():
    results = load_fixture_results()
    metrics = aggregate(results)

    assert set(metrics.keys()) == {"find_patient_demographics", "open_patient_chart"}
    fpd = metrics["find_patient_demographics"]
    opc = metrics["open_patient_chart"]

    assert fpd.n == 3
    assert fpd.n_verified_success == 1  # only fpd-001
    assert opc.n == 2
    assert opc.n_verified_success == 1  # only opc-001
