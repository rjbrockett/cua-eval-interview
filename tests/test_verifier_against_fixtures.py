"""Validates harness.verifier + harness.taxonomy against fixtures/ground_truth.json.

This is a DEV-TIME accuracy check for the harness author, not part of the
harness's own evaluation path -- per fixtures/README.md, ground_truth.json
should never be read by the harness when it's actually scoring a run. Only
this test (and a human) gets to look at the answer key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.task_spec import load_task
from harness.taxonomy import classify_failure
from harness.verifier import TextAnchorVerifier

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def _load_ground_truth() -> dict:
    with open(FIXTURES_DIR / "ground_truth.json", "r", encoding="utf-8") as f:
        return json.load(f)["runs"]


def _load_all_runs() -> list[dict]:
    runs = []
    for p in sorted((FIXTURES_DIR / "runs").glob("*.json")):
        with open(p, "r", encoding="utf-8") as f:
            runs.append(json.load(f))
    return runs


GROUND_TRUTH = _load_ground_truth()
RUNS = _load_all_runs()
TASKS = {r["task_id"]: load_task(r["task_id"]) for r in RUNS}


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r["run_id"])
def test_verifier_matches_ground_truth(run):
    task = TASKS[run["task_id"]]
    verdict = TextAnchorVerifier().judge(
        observed_text=run["final_screen_text_sample"],
        expected_outcome=task["expected_outcome"],
    )

    truth = GROUND_TRUTH[run["run_id"]]
    expected_success = truth["true_outcome"] == "success"

    assert verdict.success == expected_success, (
        f"{run['run_id']}: verifier said success={verdict.success} "
        f"({verdict.reasoning!r}) but ground truth is "
        f"{truth['true_outcome']!r}"
    )


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r["run_id"])
def test_verifier_catches_agent_lies(run):
    """Specifically re-assert the two cases the exercise is built around:
    agent_claimed_success=true but the run is actually a failure."""
    truth = GROUND_TRUTH[run["run_id"]]
    if run["agent_claimed_success"] and truth["true_outcome"] == "failure":
        task = TASKS[run["task_id"]]
        verdict = TextAnchorVerifier().judge(
            observed_text=run["final_screen_text_sample"],
            expected_outcome=task["expected_outcome"],
        )
        assert verdict.success is False, (
            f"{run['run_id']}: agent lied about success and the verifier "
            f"was fooled too"
        )


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r["run_id"])
def test_taxonomy_bucket_is_reasonable(run):
    """Failure bucket doesn't need to match the exact fixture string (buckets
    are ours to define/refine), but a true failure must land in *some*
    non-None bucket, and a true success must be None."""
    task = TASKS[run["task_id"]]
    verdict = TextAnchorVerifier().judge(
        observed_text=run["final_screen_text_sample"],
        expected_outcome=task["expected_outcome"],
    )
    truth = GROUND_TRUTH[run["run_id"]]

    reason_code = (run.get("failure") or {}).get("reason_code")
    bucket = classify_failure(
        verified_success=verdict.success,
        agent_claimed_success=run["agent_claimed_success"],
        status=run["status"],
        steps_taken=run["steps_taken"],
        max_steps=task["max_steps"],
        reason_code=reason_code,
    )

    if truth["true_outcome"] == "success":
        assert bucket is None
    else:
        assert bucket is not None
