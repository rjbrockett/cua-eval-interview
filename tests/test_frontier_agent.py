from __future__ import annotations

import numpy as np
import pytest

import agent.frontier_agent as fa
from agent.frontier_agent import ActionParseError, FrontierAgent, parse_action
from env.actions import Click, Done, Press, Scroll, TypeText, Wait

_TASK = {
    "id": "fake_task",
    "goal": "Find patient Doe, Jane and open demographics.",
    "max_steps": 10,
    "expected_outcome": {
        "description": "demographics panel shown",
        "observable_text_hints": ["SUPER SECRET HINT: Doe, Jane", "DOB: 01/01/1980"],
        "failure_hints": ["No matching patients found"],
    },
}

_BLANK_OBS_SCREENSHOT = np.zeros((10, 10, 3), dtype=np.uint8)


class _FakeObservation:
    screenshot = _BLANK_OBS_SCREENSHOT


def _response(text: str, input_tokens=100, output_tokens=20) -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }


# ---------------------------------------------------------------------------
# parse_action -- pure, no model/network involved
# ---------------------------------------------------------------------------


def test_parse_click():
    a = parse_action('{"action": "click", "x": 12, "y": 34}')
    assert a == Click(x=12, y=34)


def test_parse_type_text():
    a = parse_action('{"action": "type_text", "text": "Doe, Jane"}')
    assert a == TypeText(text="Doe, Jane")


def test_parse_press():
    a = parse_action('{"action": "press", "key": "enter"}')
    assert a == Press(key="enter")


def test_parse_scroll():
    a = parse_action('{"action": "scroll", "amount": -3}')
    assert a == Scroll(amount=-3)


def test_parse_wait():
    a = parse_action('{"action": "wait", "seconds": 1.5}')
    assert a == Wait(seconds=1.5)


def test_parse_done_with_note():
    a = parse_action('{"action": "done", "success": true, "note": "all set"}')
    assert a == Done(success=True, note="all set")


def test_parse_strips_markdown_fences():
    a = parse_action('```json\n{"action": "click", "x": 1, "y": 2}\n```')
    assert a == Click(x=1, y=2)


def test_parse_tolerates_extra_keys():
    a = parse_action('{"action": "click", "x": 1, "y": 2, "reasoning": "because"}')
    assert a == Click(x=1, y=2)


def test_parse_unknown_action_raises():
    with pytest.raises(ActionParseError):
        parse_action('{"action": "teleport", "x": 1, "y": 2}')


def test_parse_missing_field_raises():
    with pytest.raises(ActionParseError):
        parse_action('{"action": "click", "x": 1}')


def test_parse_no_json_raises():
    with pytest.raises(ActionParseError):
        parse_action("I think I should click somewhere.")


def test_extract_text_diagnoses_max_tokens_consumed_by_thinking():
    """Real failure mode, found live via a --agent frontier run: extended
    thinking consumed the entire max_tokens budget, leaving no text block
    at all. The generic 'No text block' error used to be all you'd get;
    confirm the specific, actionable diagnosis now fires instead."""
    response = {
        "content": [{"type": "thinking", "thinking": "reasoning...", "signature": "x"}],
        "stop_reason": "max_tokens",
        "usage": {
            "output_tokens": 300,
            "output_tokens_details": {"thinking_tokens": 299},
        },
    }
    with pytest.raises(ActionParseError, match="extended thinking consumed the entire budget"):
        fa._extract_text(response)


def test_extract_text_falls_back_to_generic_error_without_thinking_block():
    """Same stop_reason, but no thinking block present -- shouldn't claim a
    specific diagnosis it can't actually support."""
    response = {
        "content": [],
        "stop_reason": "max_tokens",
        "usage": {"output_tokens": 300, "output_tokens_details": {}},
    }
    with pytest.raises(ActionParseError, match="No text block in model response"):
        fa._extract_text(response)


def test_default_max_tokens_leaves_room_for_thinking():
    """Locks in the fix for the real bug: 300 was too small once extended
    thinking is involved (a live run spent 299/300 tokens on thinking
    alone, leaving zero for the actual answer). Not asserting an exact
    value beyond "meaningfully larger than the old default" -- the point
    is headroom, not a specific number."""
    agent = FrontierAgent(api_key="sk-test")
    assert agent._max_tokens >= 1024


def test_act_retries_after_max_tokens_thinking_cutoff(monkeypatch):
    """Extraction failures (e.g. the thinking-consumed-max_tokens case)
    used to crash the episode immediately -- _extract_text() was called
    outside the retry try/except. Confirm it now gets the same retry
    chance as any other parse failure, since a higher max_tokens default
    reduces but doesn't guarantee this never recurs."""
    cutoff_response = {
        "content": [{"type": "thinking", "thinking": "...", "signature": "x"}],
        "stop_reason": "max_tokens",
        "usage": {"output_tokens": 300, "output_tokens_details": {"thinking_tokens": 299}},
    }
    responses = [cutoff_response, _response('{"action": "done", "success": true}')]
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(fa, "_call_anthropic_messages", lambda **kwargs: responses.pop(0))

    agent = FrontierAgent(api_key="sk-test", max_parse_retries=1)
    agent.reset(_TASK)
    action = agent.act(_FakeObservation())

    assert action == Done(success=True, note=None)
    assert responses == []  # both calls consumed -- confirms the retry actually happened


# ---------------------------------------------------------------------------
# FrontierAgent.reset / act plumbing
# ---------------------------------------------------------------------------


def test_reset_requires_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    agent = FrontierAgent(api_key=None)
    with pytest.raises(RuntimeError, match="No Anthropic API key"):
        agent.reset(_TASK)


def test_act_before_reset_raises():
    agent = FrontierAgent(api_key="sk-test")
    with pytest.raises(RuntimeError, match="before reset"):
        agent.act(_FakeObservation())


def test_act_returns_parsed_action(monkeypatch):
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(
        fa, "_call_anthropic_messages",
        lambda **kwargs: _response('{"action": "click", "x": 5, "y": 6}'),
    )

    agent = FrontierAgent(api_key="sk-test")
    agent.reset(_TASK)
    action = agent.act(_FakeObservation())

    assert action == Click(x=5, y=6)


def test_act_retries_once_on_parse_error_then_succeeds(monkeypatch):
    responses = [
        _response("not json at all"),
        _response('{"action": "done", "success": true}'),
    ]
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(fa, "_call_anthropic_messages", lambda **kwargs: responses.pop(0))

    agent = FrontierAgent(api_key="sk-test", max_parse_retries=1)
    agent.reset(_TASK)
    action = agent.act(_FakeObservation())

    assert action == Done(success=True, note=None)
    assert responses == []  # both calls consumed


def test_act_gives_up_after_max_retries(monkeypatch):
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(
        fa, "_call_anthropic_messages", lambda **kwargs: _response("garbage, not json")
    )

    agent = FrontierAgent(api_key="sk-test", max_parse_retries=1)
    agent.reset(_TASK)
    with pytest.raises(ActionParseError):
        agent.act(_FakeObservation())


def test_cost_accumulates_when_pricing_configured(monkeypatch):
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(
        fa, "_call_anthropic_messages",
        lambda **kwargs: _response('{"action": "wait", "seconds": 1}', input_tokens=1000, output_tokens=1000),
    )

    agent = FrontierAgent(
        api_key="sk-test",
        price_per_1k_input_tokens=3.0,
        price_per_1k_output_tokens=15.0,
    )
    agent.reset(_TASK)
    agent.act(_FakeObservation())
    agent.act(_FakeObservation())

    # 2 calls x (1000/1000 input * $3 + 1000/1000 output * $15) = 2 * 18.0
    assert agent.last_run_cost_usd == pytest.approx(36.0)


def test_cost_stays_none_without_pricing_configured(monkeypatch):
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(
        fa, "_call_anthropic_messages",
        lambda **kwargs: _response('{"action": "wait", "seconds": 1}'),
    )

    agent = FrontierAgent(api_key="sk-test")
    agent.reset(_TASK)
    agent.act(_FakeObservation())

    assert agent.last_run_cost_usd is None


def test_cost_resets_to_zero_on_new_episode(monkeypatch):
    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(
        fa, "_call_anthropic_messages",
        lambda **kwargs: _response('{"action": "wait", "seconds": 1}', input_tokens=1000, output_tokens=1000),
    )

    agent = FrontierAgent(
        api_key="sk-test", price_per_1k_input_tokens=1.0, price_per_1k_output_tokens=1.0,
    )
    agent.reset(_TASK)
    agent.act(_FakeObservation())
    assert agent.last_run_cost_usd > 0

    agent.reset(_TASK)  # new episode
    assert agent.last_run_cost_usd == 0.0


# ---------------------------------------------------------------------------
# The important one: expected_outcome must never reach the model
# ---------------------------------------------------------------------------


def test_expected_outcome_never_sent_to_model(monkeypatch):
    captured_calls = []

    def fake_call(**kwargs):
        captured_calls.append(kwargs)
        return _response('{"action": "done", "success": true}')

    monkeypatch.setattr(fa, "_encode_png_base64", lambda screenshot: "b64==")
    monkeypatch.setattr(fa, "_call_anthropic_messages", fake_call)

    agent = FrontierAgent(api_key="sk-test")
    agent.reset(_TASK)
    agent.act(_FakeObservation())

    assert len(captured_calls) == 1
    sent_text = captured_calls[0]["user_text"] + captured_calls[0]["system"]
    for hint in _TASK["expected_outcome"]["observable_text_hints"]:
        assert hint not in sent_text
    for hint in _TASK["expected_outcome"]["failure_hints"]:
        assert hint not in sent_text
    # the goal itself SHOULD be present -- only expected_outcome is withheld
    assert _TASK["goal"] in sent_text
