from __future__ import annotations

import json

from harness.evaluate import load_fixture_results
from harness.metrics import aggregate
from harness.report import render_markdown_summary, write_report


def test_write_report_creates_both_files(tmp_path):
    results = load_fixture_results()
    metrics = aggregate(results)

    json_path, md_path = write_report(results, metrics, out_dir=tmp_path, label="test_run")

    assert json_path == tmp_path / "test_run" / "results.json"
    assert md_path == tmp_path / "test_run" / "summary.md"
    assert json_path.exists()
    assert md_path.exists()


def test_json_report_roundtrips_all_runs_and_tasks(tmp_path):
    results = load_fixture_results()
    metrics = aggregate(results)

    json_path, _ = write_report(results, metrics, out_dir=tmp_path, label="test_run")
    payload = json.loads(json_path.read_text())

    assert len(payload["runs"]) == len(results)
    assert set(payload["tasks"].keys()) == set(metrics.keys())
    # spot check a run made it through with its verifier reasoning intact
    fpd002 = next(r for r in payload["runs"] if r["run_id"] == "fpd-002")
    assert fpd002["agent_claimed_success"] is True
    assert fpd002["verified_success"] is False
    assert "reasoning" not in fpd002  # field name is verifier_reasoning, not reasoning
    assert fpd002["verifier_reasoning"]


def test_markdown_summary_flags_agent_lies():
    results = load_fixture_results()
    metrics = aggregate(results)

    md = render_markdown_summary(results, metrics)

    assert "find_patient_demographics" in md
    assert "open_patient_chart" in md
    # both lie cases should show up in the disagreement table
    assert "fpd-002" in md
    assert "opc-002" in md
    # a true success should NOT show up as a disagreement
    assert "fpd-001" not in md.split("## Runs where the agent's claim disagreed")[1]


def test_markdown_summary_handles_no_failures():
    from harness.metrics import aggregate_task
    from harness.types import RunResult

    r = RunResult(
        task_id="t", run_id="only", seed="s", status="completed",
        steps_taken=1, max_steps=5, latency_seconds=1.0, cost_usd=0.01,
        agent_claimed_success=True, verified_success=True,
        verifier_method="text_anchor", verifier_reasoning="ok",
        failure_bucket=None,
    )
    metrics = {"t": aggregate_task("t", [r])}
    md = render_markdown_summary([r], metrics)
    assert "No failures recorded." in md
    assert "None." in md  # no disagreements either
