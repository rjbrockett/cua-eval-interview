"""Deterministic baseline agent.

Replays a fixed list of actions regardless of what it sees. It calls no
model and costs nothing.

Purpose:
- Validate YOUR harness: a scripted run that should pass must show pass=true.
  If it doesn't, the bug is in the harness, not the model.
- Act as a control/floor: if a fixed action sequence is flaky across N runs,
  that variance is coming from the environment, not the agent -- a signal the
  harness should surface.
"""

from __future__ import annotations

from typing import Any

from agent.base import Agent
from env.actions import Action, Done
from env.observation import Observation


class ScriptedAgent(Agent):
    def __init__(self, script: list[Action]):
        self._script = list(script)
        self._i = 0

    def reset(self, task: Any) -> None:
        self._i = 0

    def act(self, observation: Observation) -> Action:
        if self._i >= len(self._script):
            return Done(success=True, note="script exhausted")
        action = self._script[self._i]
        self._i += 1
        return action
