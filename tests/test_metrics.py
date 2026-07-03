from __future__ import annotations

from harness.metrics import aggregate_task, wilson_interval
from harness.types import RunResult


def _run(task_id="t", run_id="r", success=True, claimed=None, bucket=None,
         latency=10.0, steps=5, cost=0.05, status=None) -> RunResult:
    if claimed is None:
        claimed = success
    return RunResult(
        task_id=task_id,
        run_id=run_id,
        seed="seed",
        status=status or ("completed" if success else "failed"),
        steps_taken=steps,
        max_steps=25,
        latency_seconds=latency,
        cost_usd=cost,
        agent_claimed_success=claimed,
        verified_success=success,
        verifier_method="text_anchor",
        verifier_reasoning="test",
        failure_bucket=bucket,
    )


def test_wilson_interval_bounds_stay_in_unit_range():
    for successes, n in [(0, 0), (0, 5), (5, 5), (3, 5), (1, 1)]:
        low, high = wilson_interval(successes, n)
        assert 0.0 <= low <= high <= 1.0


def test_wilson_interval_widens_with_small_n():
    # Same observed rate (3/5 vs 60/100), smaller N should give a wider interval.
    low_small, high_small = wilson_interval(3, 5)
    low_large, high_large = wilson_interval(60, 100)
    assert (high_small - low_small) > (high_large - low_large)


def test_aggregate_task_pass_rate_and_counts():
    results = [
        _run(run_id="a", success=True),
        _run(run_id="b", success=True),
        _run(run_id="c", success=False, claimed=True, bucket="verification_failed"),
        _run(run_id="d", success=False, claimed=False, bucket="timeout"),
    ]
    m = aggregate_task("t", results)

    assert m.n == 4
    assert m.n_verified_success == 2
    assert m.pass_rate == 0.5
    # only run "c" disagrees (claimed True, verified False)
    assert m.claim_disagreement_rate == 0.25
    assert m.failure_bucket_counts == {"verification_failed": 1, "timeout": 1}
    assert m.total_cost_usd == 4 * 0.05
    assert m.mean_latency_seconds == 10.0


def test_aggregate_task_empty():
    m = aggregate_task("t", [])
    assert m.n == 0
    assert m.pass_rate == 0.0
    assert m.pass_rate_ci95 == (0.0, 1.0)
    assert m.mean_latency_seconds is None
    assert m.total_cost_usd is None
    assert m.n_errored == 0


def test_aggregate_task_n_errored_counts_status_error_directly():
    results = [
        _run(run_id="a", success=True, status="completed"),
        _run(run_id="b", success=False, status="error", bucket="env_flake"),
        _run(run_id="c", success=False, status="error", bucket="env_flake"),
    ]
    m = aggregate_task("t", results)
    assert m.n_errored == 2


def test_aggregate_task_n_errored_survives_lucky_verified_success():
    """The exact scenario found live: a run that errored mid-episode but
    still ended up verified_success=True (failure_bucket=None, correctly,
    since the outcome genuinely succeeded) must still be counted in
    n_errored -- otherwise a crash-then-lucky-recovery run is
    indistinguishable from a genuinely clean one in the aggregated
    metrics, even though failure_bucket_counts alone would show zero
    failures for a run that actually crashed."""
    results = [
        _run(run_id="a", success=True, status="completed"),
        _run(run_id="b", success=True, status="error", bucket=None),  # crashed but verified True
    ]
    m = aggregate_task("t", results)
    assert m.n_verified_success == 2  # both "passed"
    assert m.failure_bucket_counts == {}  # nothing bucketed -- bucket is None for both
    assert m.n_errored == 1  # but this is what reveals run "b" actually crashed
