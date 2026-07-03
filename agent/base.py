"""The Agent contract."""

from __future__ import annotations

import abc
from typing import Any

from env.actions import Action
from env.observation import Observation


class Agent(abc.ABC):
    @abc.abstractmethod
    def reset(self, task: Any) -> None:
        """Prepare for a new task/episode. `task` is the loaded task spec
        (see tasks/schema.md). Called once before the first act()."""

    @abc.abstractmethod
    def act(self, observation: Observation) -> Action:
        """Choose the next action given the current screenshot."""
