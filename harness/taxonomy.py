"""Bucket failures so they're actionable instead of just "failed".

Two sources of evidence, used in priority order:

1. A structured reason_code, when the environment/telemetry provides one.
   fixtures/README.md notes recorded runs "mirror the production run-status
   schema" -- i.e. in a real deployment the app or your own instrumentation
   may emit a reason_code already (ECW_PATIENT_SEARCH_NOT_OPEN /
   MAX_STEPS_EXCEEDED / WRONG_TARGET, etc, as seen in fixtures/runs/*.json).
   When present, trust it -- it's closer to ground truth than anything we
   can infer after the fact.
2. A fallback heuristic over status/steps/verifier-vs-claim, for the (live,
   real) case where no such reason_code exists and all we have is our own
   run metadata.

Buckets (matches fixtures/README.md's recommended set):
  wrong_target, timeout, verification_failed, env_flake, model_error
"""

from __future__ import annotations

from typing import Optional

# Recorded reason codes we've actually seen (fixtures/runs/*.json) mapped to
# buckets. Extend as new reason codes show up in live telemetry.
REASON_CODE_TO_BUCKET: dict[str, str] = {
    "ANCHOR_TEXT_MISSING": "verification_failed",
    "MAX_STEPS_EXCEEDED": "timeout",
    "WRONG_TARGET": "wrong_target",
}


def classify_failure(
    *,
    verified_success: bool,
    agent_claimed_success: bool,
    status: str,
    steps_taken: int,
    max_steps: Optional[int],
    reason_code: Optional[str] = None,
) -> Optional[str]:
    """Returns None for a verified success (not a failure), else a bucket."""

    if verified_success:
        return None

    if reason_code and reason_code in REASON_CODE_TO_BUCKET:
        return REASON_CODE_TO_BUCKET[reason_code]

    if status == "timeout" or (max_steps is not None and steps_taken >= max_steps):
        return "timeout"

    if status == "error":
        # Harness/controller-level error (e.g. screenshot capture failed,
        # DCV connection dropped) rather than the agent doing something
        # wrong -- keep it separate so it doesn't pollute the agent's own
        # reliability numbers.
        return "env_flake"

    if agent_claimed_success and not verified_success:
        # The agent thought it was done and wasn't. Without a more specific
        # reason_code we can't tell wrong_target from some other pixel-level
        # mismatch -- that's exactly what reason_code / trace analysis is
        # for. This is the honest catch-all, not a dumping ground: it should
        # shrink over time as more specific reason codes get wired in.
        return "verification_failed"

    return "verification_failed"
