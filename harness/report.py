"""Writes the two required deliverables (PROMPT.md #6) to reports/:
  - a machine-readable JSON file: every RunResult + every task's TaskMetrics
  - a human-readable Markdown summary: per-task pass rate + CI, failure
    breakdown, and every run where the agent's own claim disagreed with the
    verifier -- skimmable in about 30 seconds

No judgment calls happen here -- verifier.py/taxonomy.py/metrics.py already
made them. This module's only job is to not lose information on the way to
disk.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from harness.metrics import TaskMetrics
from harness.types import RunResult

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def run_label(now: Optional[datetime] = None) -> str:
    """A UTC-timestamp label used to namespace one eval invocation's
    outputs. Public so callers (e.g. harness.cli) can compute it once and
    reuse it for both the report directory and the artifacts directory,
    keeping a single run's outputs colocated."""
    now = now or datetime.now(timezone.utc)
    return now.strftime("%Y%m%dT%H%M%SZ")


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _fmt_ci(ci: tuple[float, float]) -> str:
    return f"({_fmt_pct(ci[0])}, {_fmt_pct(ci[1])})"


def write_json_report(
    results: list[RunResult], metrics: dict[str, TaskMetrics], path: Path
) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tasks": {task_id: m.to_dict() for task_id, m in metrics.items()},
        "runs": [r.to_dict() for r in results],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def render_markdown_summary(
    results: list[RunResult], metrics: dict[str, TaskMetrics]
) -> str:
    lines: list[str] = []
    lines.append("# Reliability report")
    lines.append("")
    lines.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append("")

    lines.append("## Per-task reliability")
    lines.append("")
    lines.append(
        "| Task | N | Pass rate | 95% CI | Claim disagreement | Errored | Mean latency (s) | Total cost |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for task_id, m in sorted(metrics.items()):
        cost = f"${m.total_cost_usd:.3f}" if m.total_cost_usd is not None else "n/a"
        latency = (
            f"{m.mean_latency_seconds:.1f}"
            if m.mean_latency_seconds is not None
            else "n/a"
        )
        lines.append(
            f"| {task_id} | {m.n} | {_fmt_pct(m.pass_rate)} | {_fmt_ci(m.pass_rate_ci95)} "
            f"| {_fmt_pct(m.claim_disagreement_rate)} | {m.n_errored}/{m.n} | {latency} | {cost} |"
        )
    lines.append("")
    lines.append(
        "_95% CI is a Wilson interval -- wide at small N on purpose, so a "
        "pass rate isn't read with more confidence than the sample supports._ "
        "_Errored counts status==\"error\" episodes regardless of whether they "
        "still ended up verified successful (e.g. a crash right after a click "
        "that had already reached the goal) -- a nonzero count here is worth "
        "investigating even when the pass rate looks clean, since it's not "
        "reflected in the failure breakdown below._"
    )
    lines.append("")

    lines.append("## Failure breakdown")
    lines.append("")
    any_failures = False
    for task_id, m in sorted(metrics.items()):
        if not m.failure_bucket_counts:
            continue
        any_failures = True
        lines.append(f"**{task_id}**")
        for bucket, count in sorted(
            m.failure_bucket_counts.items(), key=lambda kv: -kv[1]
        ):
            lines.append(f"- `{bucket}`: {count}")
        lines.append("")
    if not any_failures:
        lines.append("No failures recorded.")
        lines.append("")

    lines.append("## Runs where the agent's claim disagreed with the verifier")
    lines.append("")
    disagreements = [r for r in results if r.agent_claimed_success != r.verified_success]
    if disagreements:
        lines.append("| Run | Task | Agent claimed | Verified | Reasoning |")
        lines.append("|---|---|---|---|---|")
        for r in disagreements:
            lines.append(
                f"| {r.run_id} | {r.task_id} | {r.agent_claimed_success} | "
                f"{r.verified_success} | {r.verifier_reasoning} |"
            )
    else:
        lines.append("None.")
    lines.append("")

    return "\n".join(lines)


def write_markdown_report(
    results: list[RunResult], metrics: dict[str, TaskMetrics], path: Path
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_markdown_summary(results, metrics))


def write_report(
    results: Iterable[RunResult],
    metrics: dict[str, TaskMetrics],
    out_dir: Path = REPORTS_DIR,
    label: Optional[str] = None,
) -> tuple[Path, Path]:
    """Writes both deliverables into out_dir/<label>/. Returns
    (json_path, md_path). `label` defaults to a UTC timestamp so successive
    eval runs don't clobber each other -- useful once this is run more than
    once (e.g. before/after a model or prompt change)."""
    results = list(results)
    label = label or run_label()
    run_dir = out_dir / label
    json_path = run_dir / "results.json"
    md_path = run_dir / "summary.md"
    write_json_report(results, metrics, json_path)
    write_markdown_report(results, metrics, md_path)
    return json_path, md_path
