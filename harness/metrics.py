"""Aggregate RunResults into per-task reliability metrics.

Core question this answers: "how reliably does this agent complete this
task" -- which needs to be a rate with an N attached, not a single
pass/fail, and not presented with false-equivalent confidence when N is
small (typical for a time-boxed eval) vs large (typical in steady-state
production).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Optional

from harness.types import RunResult


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Chosen over a naive normal-approximation interval (mean +/- z*stderr)
    because that one produces nonsensical bounds outside [0, 1] exactly in
    the small-N / extreme-rate regime this harness expects to run in (e.g.
    3/3 or 0/5) -- which is the common case for a handful of runs per task
    in a time-boxed eval, not an edge case to shrug off.
    z=1.96 -> ~95% interval.
    """
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denom = 1 + z**2 / n
    center = p + z**2 / (2 * n)
    spread = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    low = (center - spread) / denom
    high = (center + spread) / denom
    return (max(0.0, low), min(1.0, high))


@dataclass(frozen=True)
class TaskMetrics:
    task_id: str
    n: int
    n_verified_success: int
    pass_rate: float
    pass_rate_ci95: tuple[float, float]
    n_agent_claimed_success: int
    claim_disagreement_rate: float  # fraction of runs where agent's claim != verifier's verdict
    n_errored: int  # count of status=="error", REGARDLESS of verified_success. See note below.
    mean_latency_seconds: Optional[float]
    mean_steps_taken: Optional[float]
    total_cost_usd: Optional[float]
    failure_bucket_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pass_rate_ci95"] = list(self.pass_rate_ci95)
        return d


def _mean(values: list[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def aggregate_task(task_id: str, results: Iterable[RunResult]) -> TaskMetrics:
    results = list(results)
    n = len(results)
    n_success = sum(1 for r in results if r.verified_success)
    n_claimed = sum(1 for r in results if r.agent_claimed_success)
    n_disagree = sum(1 for r in results if r.agent_claimed_success != r.verified_success)
    # Tracked independently of failure_bucket_counts on purpose: a run whose
    # agent.act()/controller.apply() raised mid-episode but which still
    # happened to verify successful (e.g. a crash right after a click that
    # had already reached the goal) gets failure_bucket=None -- correctly,
    # since the outcome genuinely succeeded -- but that would make
    # failure_bucket_counts alone claim "zero failures" while hiding that
    # the agent actually errored. Found for real, not hypothetically: a
    # live --agent frontier run errored on 2 of 3 episodes and initially
    # looked like a clean 3/3 pass rate until status was checked directly.
    n_errored = sum(1 for r in results if r.status == "error")

    bucket_counts: dict[str, int] = {}
    for r in results:
        if r.failure_bucket:
            bucket_counts[r.failure_bucket] = bucket_counts.get(r.failure_bucket, 0) + 1

    costs = [r.cost_usd for r in results if r.cost_usd is not None]

    return TaskMetrics(
        task_id=task_id,
        n=n,
        n_verified_success=n_success,
        pass_rate=(n_success / n) if n else 0.0,
        pass_rate_ci95=wilson_interval(n_success, n),
        n_agent_claimed_success=n_claimed,
        claim_disagreement_rate=(n_disagree / n) if n else 0.0,
        n_errored=n_errored,
        mean_latency_seconds=_mean([r.latency_seconds for r in results]),
        mean_steps_taken=_mean([float(r.steps_taken) for r in results]),
        total_cost_usd=sum(costs) if costs else None,
        failure_bucket_counts=bucket_counts,
    )


def aggregate(results: Iterable[RunResult]) -> dict[str, TaskMetrics]:
    """Group by task_id and compute TaskMetrics for each."""
    by_task: dict[str, list[RunResult]] = {}
    for r in results:
        by_task.setdefault(r.task_id, []).append(r)
    return {task_id: aggregate_task(task_id, rs) for task_id, rs in by_task.items()}
