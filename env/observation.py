"""What the agent (and the verifier) sees after each step: a screenshot.

Shape confirmed by tests/test_env_smoke.py:
    obs = Observation(screenshot=np.zeros((720, 1280, 3), dtype=np.uint8))
    obs.width == 1280
    obs.height == 720
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    screenshot: np.ndarray  # HxWx3, uint8, RGB

    @property
    def height(self) -> int:
        return int(self.screenshot.shape[0])

    @property
    def width(self) -> int:
        return int(self.screenshot.shape[1])
