"""Independent success verification -- the crux of this exercise.

The agent's own Done(success=...) claim is not trustworthy. Two of the five
labeled fixtures prove it directly:
  - fpd-002: agent clicks an empty results area, then calls Done(success=true)
    anyway. Ground truth: failure (verification_failed_no_results).
  - opc-002: agent opens the chart for "Doe, John" instead of "Doe, Jane" and
    still claims success. Ground truth: failure (wrong_target).
A harness that reports the agent's self-report *as* the pass rate would grade
both of these as passes. The whole point of the exercise is to not do that.

## Design: two-tier verifier

### Tier 1 -- TextAnchorVerifier (primary, always runs, fully offline-testable)

Each task's `expected_outcome` carries `observable_text_hints` (must ALL be
present in the visible text) and `failure_hints` (NONE may be present).
Source of "visible text" is pluggable:
  - offline/dev: a fixture's `final_screen_text_sample`
  - live: OCR output from a screenshot of the DCV client window

Why this is a reasonable primary signal, not a cop-out:
  - It's cheap and deterministic -- no per-run model call, no flakiness of
    its own to debug when you're also debugging agent flakiness.
  - It's auditable -- a human reviewing a report can see exactly which
    strings matched or were missing, no black-box judgment to second-guess.
  - It's *already sufficient* to correctly classify all 5 labeled fixtures,
    including both lie cases -- see tests/test_verifier_against_fixtures.py.
    That's not luck: hints are written against the same on-screen signals a
    human reviewer would sanity-check the agent against (the patient's name
    actually being on screen, an explicit "no results" banner, etc).

Known blind spot: text presence isn't the same as text presence *in the
right place*. E.g. "Doe, Jane" surviving in a search box, a recents list, or
page title while the actual detail panel shown belongs to someone else would
still count as "present" under pure substring matching. The fixtures happen
to not exercise this failure mode (opc-002's wrong-patient screen genuinely
lacks "Doe, Jane" anywhere), so it's untested here, not solved.

### Tier 2 -- VlmJudgeVerifier (secondary, live-only, escalation path)

For a live screenshot, ask a vision model directly: "does this image show
<expected_outcome.description>? Answer with a verdict and reasoning." Used
as a tiebreaker specifically when:
  - Tier 1 disagrees with the agent's own claim (either direction), or
  - Tier 1's hint match is on shaky ground (e.g. a failure_hint AND all
    positive hints are both present -- contradictory evidence)
Not run unconditionally on every episode, to keep cost/latency down given
this is meant to run N times per task. This also directly covers Tier 1's
blind spot above, since a VLM judge looks at layout/context, not just
substring presence.

Not exercised offline: fixtures ship no screenshots (by design, see
fixtures/README.md -- pixel-level verifier work happens against the live
session). The interface is defined here so `harness.runner` can call it once
DesktopController is live; only Tier 1 has fixture-backed evidence right now.

## A metric worth keeping regardless of verdict

Track `agent_claimed_success != verified_success` as its own rate across
runs, even when the final bucketing doesn't change. A rising disagreement
rate over time is itself a reliability signal -- e.g. it's how you would
notice the agent developing a new false-success pattern before it dominates
your failure taxonomy.
"""

from __future__ import annotations

from typing import Any, Iterable, Protocol

from harness.types import VerifierVerdict


def _normalize(s: str) -> str:
    return " ".join(s.lower().split())


class TextSource(Protocol):
    """Anything that can hand back a flat list of on-screen text strings."""

    def get_text(self) -> list[str]: ...


class TextAnchorVerifier:
    """Tier 1: success iff every observable_text_hint is present in the
    observed text and no failure_hint is present. Substring match,
    case/whitespace-insensitive -- deliberately simple and auditable."""

    method_name = "text_anchor"

    def judge(self, observed_text: Iterable[str], expected_outcome: dict[str, Any]) -> VerifierVerdict:
        haystack = _normalize(" | ".join(observed_text))

        hints = list(expected_outcome.get("observable_text_hints") or [])
        failure_hints = list(expected_outcome.get("failure_hints") or [])

        matched_hints = [h for h in hints if _normalize(h) in haystack]
        matched_failure_hints = [h for h in failure_hints if _normalize(h) in haystack]
        missing_hints = [h for h in hints if h not in matched_hints]

        success = not missing_hints and not matched_failure_hints

        if success:
            reasoning = f"All {len(hints)} expected hint(s) present; no failure hints present."
        elif matched_failure_hints and missing_hints:
            reasoning = f"Missing hint(s) {missing_hints} and failure hint(s) {matched_failure_hints} present."
        elif matched_failure_hints:
            reasoning = f"Failure hint(s) present: {matched_failure_hints}."
        else:
            reasoning = f"Missing expected hint(s): {missing_hints}."

        # Contradictory evidence (both positive hints and a failure hint
        # present) is exactly the shaky-ground case Tier 2 exists for.
        confidence = 0.6 if (matched_failure_hints and not missing_hints) else 1.0 if success or missing_hints else 0.8

        return VerifierVerdict(
            success=success,
            method=self.method_name,
            confidence=confidence,
            reasoning=reasoning,
            matched_hints=matched_hints,
            matched_failure_hints=matched_failure_hints,
        )


class VlmJudgeVerifier:
    """Tier 2 -- STUB. Live-only escalation path, not exercised offline.

    Intended shape: send the screenshot + expected_outcome.description (+
    optionally the agent's claim, so the model can be asked to specifically
    scrutinize it rather than judge blind) to a vision-capable model and
    parse a structured success/failure + reasoning back out.
    """

    method_name = "vlm_judge"

    def judge(self, screenshot: Any, expected_outcome: dict[str, Any]) -> VerifierVerdict:
        raise NotImplementedError("Wire up a vision model call once live screenshots exist.")


def needs_escalation(tier1: VerifierVerdict, agent_claimed_success: bool) -> bool:
    """Whether Tier 2 should be consulted for this run."""
    return tier1.success != agent_claimed_success or tier1.confidence < 1.0
