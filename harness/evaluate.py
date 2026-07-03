"""Orchestrates running a task N times and turning the results into
RunResults ready for harness.metrics.aggregate() / harness.report.

Two entry points:
  - load_fixture_results()  -- offline: replays fixtures/runs/*.json through
    the verifier+taxonomy. No agent, no controller, no live session needed.
    This is how metrics/taxonomy/report get built and demoed without DCV
    access (see PROMPT.md).
  - run_task() / run_episode() -- live: drives a real Agent against a real
    DesktopController for N episodes. Requires DesktopController to be
    implemented and a text_extractor (e.g. OCR) wired in, since Tier-1
    verification needs on-screen text and fixtures are the only place that
    text currently comes pre-supplied.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

from agent.base import Agent
from env.actions import Done
from env.controller import DesktopController
from env.observation import Observation
from harness.artifacts import RunArtifacts
from harness import ocr
from harness.task_spec import load_task
from harness.taxonomy import classify_failure
from harness.types import RunResult
from harness.verifier import TextAnchorVerifier

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"

TextExtractor = Callable[[Observation], list[str]]


def _live_ocr_text_extractor(observation: Observation) -> list[str]:
    """Default live text source. Backed by harness.ocr (local Tesseract via
    pytesseract) -- see that module for engine choice and granularity
    rationale. Raises OcrNotAvailableError (a RuntimeError) if pytesseract
    or the tesseract binary aren't installed, rather than silently
    returning an empty list -- that would make a misconfigured live run
    verify everything as "missing hints -> failure" with no indication why.
    Pass a different `text_extractor` to run_episode()/run_task() to use a
    different OCR/vision source instead."""
    return ocr.extract_text(observation)


# ---------------------------------------------------------------------------
# Offline path: replay recorded fixtures
# ---------------------------------------------------------------------------


def load_fixture_results(fixtures_dir: Path = FIXTURES_DIR) -> list[RunResult]:
    """Replays every fixtures/runs/*.json through the real verifier +
    taxonomy (NOT ground_truth.json -- that stays author-only, see
    fixtures/README.md). Lets metrics/report be built and demoed without a
    live session."""
    verifier = TextAnchorVerifier()
    results: list[RunResult] = []

    for run_path in sorted((fixtures_dir / "runs").glob("*.json")):
        with open(run_path, "r", encoding="utf-8") as f:
            run = json.load(f)

        task = load_task(run["task_id"], tasks_dir=fixtures_dir.parent / "tasks")
        verdict = verifier.judge(run["final_screen_text_sample"], task["expected_outcome"])
        reason_code = (run.get("failure") or {}).get("reason_code")

        bucket = classify_failure(
            verified_success=verdict.success,
            agent_claimed_success=run["agent_claimed_success"],
            status=run["status"],
            steps_taken=run["steps_taken"],
            max_steps=task["max_steps"],
            reason_code=reason_code,
        )

        results.append(
            RunResult(
                task_id=run["task_id"],
                run_id=run["run_id"],
                seed=run.get("seed"),
                status=run["status"],
                steps_taken=run["steps_taken"],
                max_steps=task["max_steps"],
                latency_seconds=run["latency_seconds"],
                cost_usd=run.get("cost_usd"),
                agent_claimed_success=run["agent_claimed_success"],
                verified_success=verdict.success,
                verifier_method=verdict.method,
                verifier_reasoning=verdict.reasoning,
                failure_bucket=bucket,
            )
        )

    return results


# ---------------------------------------------------------------------------
# Live path: drive a real agent against a real controller
# ---------------------------------------------------------------------------


def run_episode(
    agent: Agent,
    controller: DesktopController,
    task: dict[str, Any],
    seed: Optional[str],
    run_id: str,
    text_extractor: TextExtractor = _live_ocr_text_extractor,
    artifacts_root: Optional[Path] = None,
) -> RunResult:
    """Screenshot -> agent.act -> apply -> repeat, until Done or max_steps.
    Verifies independently from observed text once the loop ends; never
    trusts the agent's own Done(success=...) claim.

    If `artifacts_root` is given, writes `artifacts_root/run_id/` with a
    step-by-step trace.json (every action + a timestamp) and a screenshot
    per step + a final screenshot -- PROMPT.md deliverable #5. Best-effort:
    a failure to save artifacts never fails the run itself (see
    harness.artifacts.RunArtifacts)."""

    max_steps = task["max_steps"]
    agent.reset(task)
    observation = controller.reset(seed)

    artifacts = RunArtifacts(artifacts_root, run_id) if artifacts_root is not None else None

    status = "completed"
    agent_claimed_success = False
    steps_taken = 0
    error_message: Optional[str] = None
    start = time.monotonic()

    try:
        for steps_taken in range(max_steps):
            action = agent.act(observation)
            if artifacts is not None:
                artifacts.record_step(steps_taken, observation, action)
            if isinstance(action, Done):
                agent_claimed_success = action.success
                break
            controller.apply(action)
            observation = controller.screenshot()
        else:
            # loop exhausted max_steps without the agent ever calling Done
            status = "timeout"
            steps_taken = max_steps
    except Exception as exc:
        status = "error"
        error_message = f"{type(exc).__name__}: {exc}"
        # Previously silent -- this is a real bug found the hard way: a
        # live --agent frontier run errored on 2 of 3 episodes and the
        # exception was discarded entirely, leaving zero visibility into
        # why (not printed, not in trace.json, not in RunResult). A quick
        # console print here at least surfaces it live, at the moment it's
        # actually actionable, rather than only after the fact in a JSON
        # file that doesn't even contain the information.
        print(f"[{run_id}] episode errored: {error_message}", file=sys.stderr)
        try:
            observation = controller.screenshot()
        except Exception:
            pass  # best-effort -- verify against whatever observation we last had

    latency_seconds = time.monotonic() - start

    observed_text = text_extractor(observation)
    verdict = TextAnchorVerifier().judge(observed_text, task["expected_outcome"])

    bucket = classify_failure(
        verified_success=verdict.success,
        agent_claimed_success=agent_claimed_success,
        status=status,
        steps_taken=steps_taken,
        max_steps=max_steps,
        reason_code=None,  # live sessions don't have fixture-style reason codes (yet)
    )

    cost_usd = getattr(agent, "last_run_cost_usd", None)

    artifacts_dir = None
    if artifacts is not None:
        artifacts_dir = artifacts.finalize(
            final_observation=observation,
            summary={
                "task_id": task["id"],
                "run_id": run_id,
                "seed": seed,
                "status": status,
                "agent_claimed_success": agent_claimed_success,
                "verified_success": verdict.success,
                "verifier_method": verdict.method,
                "verifier_reasoning": verdict.reasoning,
                "failure_bucket": bucket,
                "error_message": error_message,
            },
        )

    return RunResult(
        task_id=task["id"],
        run_id=run_id,
        seed=seed,
        status=status,
        steps_taken=steps_taken,
        max_steps=max_steps,
        latency_seconds=latency_seconds,
        cost_usd=cost_usd,
        agent_claimed_success=agent_claimed_success,
        verified_success=verdict.success,
        verifier_method=verdict.method,
        verifier_reasoning=verdict.reasoning,
        failure_bucket=bucket,
        artifacts_dir=artifacts_dir,
        error_message=error_message,
    )


def run_task(
    agent: Agent,
    controller: DesktopController,
    task: dict[str, Any],
    n: Optional[int] = None,
    seeds: Optional[list[Optional[str]]] = None,
    text_extractor: TextExtractor = _live_ocr_text_extractor,
    artifacts_root: Optional[Path] = None,
) -> list[RunResult]:
    """Run a task N times.

    Default (seeds=None): repeat the task's own `reset_seed` N times -- true
    replication, isolating agent-driven variance since the starting state is
    nominally identical each run (see DESIGN.md, "Non-determinism and
    reproducibility"). Pass an explicit `seeds` list instead to sweep across
    named scenario variants (e.g. the fixtures' "demographics_flaky",
    "demographics_timeout") rather than repeating one.

    Pass `artifacts_root` to have every run write its trace/screenshots
    under `artifacts_root/<run_id>/` (see run_episode).
    """
    if seeds is None:
        if n is None:
            raise ValueError("run_task requires either n or seeds")
        seeds = [task.get("reset_seed")] * n

    return [
        run_episode(
            agent,
            controller,
            task,
            seed=seed,
            run_id=f"{task['id']}-{i:03d}",
            text_extractor=text_extractor,
            artifacts_root=artifacts_root,
        )
        for i, seed in enumerate(seeds)
    ]
