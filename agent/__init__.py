"""Agent layer: things that decide what action to take given an observation.

PROVIDED. Two implementations:
- ScriptedAgent  -> deterministic baseline; validates the harness + env floor.
- FrontierAgent  -> stub adapter for the vision CUA model under test.
"""

from agent.base import Agent
from agent.frontier_agent import FrontierAgent
from agent.scripted_agent import ScriptedAgent

__all__ = ["Agent", "FrontierAgent", "ScriptedAgent"]
