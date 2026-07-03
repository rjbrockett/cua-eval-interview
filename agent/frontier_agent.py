"""Frontier computer-use agent (the system under test).

Vision-mode: given a screenshot + goal, asks a multimodal model to choose
one Action, in exactly the schema `env.actions` defines. No DOM/accessibility
info reaches the model -- only pixels, matching the eval's whole premise.

## CRITICAL: the model never sees `expected_outcome`

`act()` is only ever given `task["goal"]` (plain text), never
`task["expected_outcome"]` (the verifier's observable_text_hints /
failure_hints). Leaking those to the agent would let it learn to produce
whatever text satisfies the verifier rather than actually completing the
task -- defeating the entire point of independent verification. The
verifier and the agent must stay epistemically separate.

## Provider choice: plain vision + JSON-action prompting, not a dedicated
   "computer use" tool-use API

Anthropic (and others) ship a purpose-built computer-use tool with its own
action vocabulary and screen-resizing conventions. Deliberately NOT used
here:
  - it carries its own coordinate/resizing contract that would need
    reconciling with DesktopController's "no scaling, 1:1 pixels" contract
    (see env/controller.py) -- doable, but a second coordinate-mapping layer
    to get right and debug.
  - it's provider-specific; swapping providers would mean re-deriving the
    whole tool-use loop, not just swapping a client call.
  - the exercise explicitly hands you Action/Observation types to target --
    asking any vision-capable model for JSON matching that schema is a
    strictly smaller, provider-agnostic surface, and the parser is pure and
    unit-testable independent of any model call.

Trade-off, stated plainly: a purpose-built computer-use mode is likely
better *tuned* for raw GUI-navigation success rate than asking a general
vision model for JSON. This optimizes for a harness that's easy to reason
about, test, and swap providers in -- not for squeezing out the best
possible number from one specific provider's specialized mode. Worth
revisiting if raw pass rate becomes the bottleneck rather than harness
correctness.

## No SDK dependency

Talks to the Anthropic Messages API directly over `urllib` (stdlib) rather
than depending on the `anthropic` package, so this stays a single
`_call_anthropic_messages()` function that's trivial to monkeypatch in
tests and doesn't add an SDK dependency to a project that may want to swap
providers later. Only optional dependency is Pillow, for PNG-encoding the
screenshot (`pip install -e ".[frontier]"`).

## Cost tracking

`last_run_cost_usd` accumulates across a `reset()` -> `act()`...`act()`
episode and is read by `harness.evaluate.run_episode()` afterwards (see its
`getattr(agent, "last_run_cost_usd", None)` convention). Stays `None` unless
`price_per_1k_input_tokens`/`price_per_1k_output_tokens` are supplied --
deliberately not hardcoding a $/token figure here, since pricing changes
over time and a stale number silently baked into a report is worse than an
honest `None`.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any, Optional

import numpy as np

from agent.base import Agent
from env.actions import Action, Click, Done, Press, Scroll, TypeText, Wait
from env.observation import Observation

DEFAULT_MODEL = "claude-sonnet-5"
ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

SYSTEM_PROMPT = """You are operating a desktop application through a single \
screenshot at a time. You have no access to the DOM or accessibility tree \
-- only pixels -- and act only by clicking, typing, pressing keys, \
scrolling, or waiting.

Given the current screenshot and the task goal, choose exactly ONE next \
action. Respond with ONLY a single JSON object -- no prose, no markdown \
fences -- matching one of:
{"action": "click", "x": <int>, "y": <int>}
{"action": "type_text", "text": <string>}
{"action": "press", "key": <string>}
{"action": "scroll", "amount": <int>}
{"action": "wait", "seconds": <number>}
{"action": "done", "success": <bool>, "note": <string, optional>}

Coordinates are pixel coordinates in the screenshot image, top-left origin. \
"press" accepts a single key ("enter", "tab", "escape") or a "+"-joined \
combo ("ctrl+a"). Only call "done" when the task is actually complete, or \
you are certain it cannot be completed -- state which in "note"."""


class ActionParseError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Parsing: pure, provider-independent, fully unit-testable without a model call
# ---------------------------------------------------------------------------

_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_action(raw_text: str) -> Action:
    text = _CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    match = _JSON_OBJECT_RE.search(text)
    if not match:
        raise ActionParseError(f"No JSON object found in model output: {raw_text!r}")

    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ActionParseError(f"Could not parse JSON from model output: {raw_text!r}") from exc

    kind = obj.get("action")
    try:
        if kind == "click":
            return Click(x=int(obj["x"]), y=int(obj["y"]))
        if kind == "type_text":
            return TypeText(text=str(obj["text"]))
        if kind == "press":
            return Press(key=str(obj["key"]))
        if kind == "scroll":
            return Scroll(amount=int(obj["amount"]))
        if kind == "wait":
            return Wait(seconds=float(obj["seconds"]))
        if kind == "done":
            return Done(success=bool(obj["success"]), note=obj.get("note"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ActionParseError(f"Malformed {kind!r} action fields in: {obj!r}") from exc

    raise ActionParseError(f"Unknown action kind {kind!r} in: {obj!r}")


def _encode_png_base64(screenshot: np.ndarray) -> str:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Pillow is required to encode screenshots for FrontierAgent. "
            "Install it with: pip install -e '.[frontier]'"
        ) from exc
    buf = io.BytesIO()
    Image.fromarray(screenshot).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_text(response: dict[str, Any]) -> str:
    for block in response.get("content", []):
        if block.get("type") == "text":
            return block["text"]

    # Found live, not hypothetical: a real run hit this exact case --
    # stop_reason="max_tokens" with only a "thinking" block present (299 of
    # a 300 max_tokens budget spent on thinking, zero left for the actual
    # answer). Diagnose it specifically rather than making every future
    # occurrence require re-reading a full raw response dump to figure out.
    if response.get("stop_reason") == "max_tokens":
        usage = response.get("usage", {})
        thinking_tokens = usage.get("output_tokens_details", {}).get("thinking_tokens")
        has_thinking_block = any(
            b.get("type") == "thinking" for b in response.get("content", [])
        )
        if has_thinking_block:
            raise ActionParseError(
                f"Model response was cut off by max_tokens before producing "
                f"a text block -- extended thinking consumed the entire "
                f"budget ({thinking_tokens} thinking tokens out of "
                f"{usage.get('output_tokens')} output_tokens, max_tokens="
                f"{usage.get('output_tokens')}). Increase FrontierAgent's "
                f"max_tokens (constructor arg) to leave room for both "
                f"thinking and the final answer."
            )

    raise ActionParseError(f"No text block in model response: {response!r}")


# ---------------------------------------------------------------------------
# Network call -- isolated in its own function so tests can monkeypatch it
# without touching a real API
# ---------------------------------------------------------------------------


def _call_anthropic_messages(
    *, model: str, api_key: str, system: str, image_b64: str, user_text: str, max_tokens: int
) -> dict[str, Any]:
    import urllib.error
    import urllib.request

    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": image_b64},
                    },
                    {"type": "text", "text": user_text},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        ANTHROPIC_API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Anthropic API error {exc.code}: {body}") from exc


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------


class FrontierAgent(Agent):
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = 1024,
        max_parse_retries: int = 1,
        price_per_1k_input_tokens: Optional[float] = None,
        price_per_1k_output_tokens: Optional[float] = None,
    ):
        self._model = model or os.environ.get("FRONTIER_MODEL") or DEFAULT_MODEL
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._max_tokens = max_tokens
        self._max_parse_retries = max_parse_retries
        self._price_in = price_per_1k_input_tokens
        self._price_out = price_per_1k_output_tokens

        self._task: Optional[dict[str, Any]] = None
        self._action_history: list[str] = []
        self.last_run_cost_usd: Optional[float] = None

    def reset(self, task: Any) -> None:
        if not self._api_key:
            raise RuntimeError(
                "No Anthropic API key configured. Pass api_key=... or set "
                "ANTHROPIC_API_KEY (see .env.example)."
            )
        self._task = task
        self._action_history = []
        self.last_run_cost_usd = 0.0 if self._pricing_configured() else None

    def act(self, observation: Observation) -> Action:
        if self._task is None:
            raise RuntimeError("act() called before reset(task)")

        image_b64 = _encode_png_base64(observation.screenshot)
        # Only the plain-text goal reaches the model -- never expected_outcome.
        goal = self._task.get("goal", "")
        history = (
            "Actions taken so far: " + "; ".join(self._action_history)
            if self._action_history
            else "No actions taken yet."
        )
        user_text = f"Task goal: {goal}\n{history}\nWhat is the next action?"

        last_error: Optional[Exception] = None
        for attempt in range(self._max_parse_retries + 1):
            response = _call_anthropic_messages(
                model=self._model,
                api_key=self._api_key,
                system=SYSTEM_PROMPT,
                image_b64=image_b64,
                user_text=user_text,
                max_tokens=self._max_tokens,
            )
            self._accumulate_cost(response.get("usage"))
            try:
                raw_text = _extract_text(response)
                action = parse_action(raw_text)
            except ActionParseError as exc:
                last_error = exc
                user_text = (
                    f"{user_text}\n\nYour previous response could not be "
                    f"parsed ({exc}). Respond with ONLY the JSON object, "
                    f"nothing else."
                )
                continue
            self._action_history.append(raw_text.strip())
            return action

        raise ActionParseError(
            f"Model did not return a parseable action after "
            f"{self._max_parse_retries + 1} attempt(s): {last_error}"
        )

    def _pricing_configured(self) -> bool:
        return self._price_in is not None and self._price_out is not None

    def _accumulate_cost(self, usage: Optional[dict[str, Any]]) -> None:
        if not usage or not self._pricing_configured():
            return
        cost = (
            usage.get("input_tokens", 0) / 1000 * self._price_in
            + usage.get("output_tokens", 0) / 1000 * self._price_out
        )
        self.last_run_cost_usd = (self.last_run_cost_usd or 0.0) + cost
