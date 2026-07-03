"""Shared result/verdict types used across harness/.

Kept as plain dataclasses (JSON-serializable via dataclasses.asdict) rather
than pydantic etc., since nothing here needs validation beyond what Python's
type hints already document -- one less dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass(frozen=True)
class VerifierVerdict:
    """An independent judgment of whether a run actually succeeded.

    Deliberately separate from the agent's own Done(success=...) claim --
    see harness/verifier.py for why that claim can't be trusted on its own.
    """

    success: bool
    method: str  # e.g. "text_anchor", "vlm_judge"
    confidence: float  # 0..1, method-defined; not calibrated across methods
    reasoning: str  # short human-readable justification, goes straight into reports
    matched_hints: list[str] = field(default_factory=list)
    matched_failure_hints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunResult:
    """One episode's outcome. Shape follows harness/README.md's suggested
    result schema so it maps directly onto fixture run records too."""

    task_id: str
    run_id: str
    seed: Optional[str]
    status: str  # completed | failed | timeout | error
    steps_taken: int
    max_steps: Optional[int]
    latency_seconds: float
    cost_usd: Optional[float]
    agent_claimed_success: bool
    verified_success: bool
    verifier_method: str
    verifier_reasoning: str
    failure_bucket: Optional[str]
    artifacts_dir: Optional[str] = None
    error_message: Optional[str] = None  # populated when status == "error"; see
    # harness/evaluate.py run_episode's except block. Previously this was
    # silently discarded entirely -- a real run (open_patient_chart_live,
    # --agent frontier) errored on 2 of 3 episodes with zero visibility into
    # why, only recoverable because verified_success happened to still be
    # true from a lucky earlier click. Never trust "no failures reported"
    # without also checking status/error_message directly.

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
