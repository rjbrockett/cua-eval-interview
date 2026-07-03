"""Smoke tests for the provided env/agent scaffold.

These don't need a display or a model key -- they just confirm the interfaces
and types are importable and behave.
"""

from __future__ import annotations

import numpy as np

from agent.scripted_agent import ScriptedAgent
from env.actions import Click, Done, TypeText
from env.observation import Observation


def test_observation_dimensions():
    obs = Observation(screenshot=np.zeros((720, 1280, 3), dtype=np.uint8))
    assert obs.width == 1280
    assert obs.height == 720


def test_scripted_agent_replays_in_order():
    agent = ScriptedAgent([Click(x=1, y=2), TypeText(text="hi")])
    agent.reset(task=None)
    obs = Observation(screenshot=np.zeros((10, 10, 3), dtype=np.uint8))
    assert isinstance(agent.act(obs), Click)
    assert isinstance(agent.act(obs), TypeText)
    # Past the end of the script it declares Done.
    assert isinstance(agent.act(obs), Done)
