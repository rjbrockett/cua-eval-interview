"""Action vocabulary the agent can emit and the controller must apply.

Kept deliberately small and coordinate-based -- this mirrors a vision-only
computer-use agent, which has no DOM/accessibility tree to target elements
by id, only pixel coordinates and keystrokes.

Shapes are inferred from:
- tests/test_env_smoke.py  (Click(x=1, y=2), TypeText(text="hi"), Done(...))
- fixtures/runs/*.json traces (Click(x=..,y=..), TypeText('..'), Press('..'),
  Scroll(amount=..), Wait(seconds=..), Done(success=..))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union


@dataclass(frozen=True)
class Click:
    x: int
    y: int


@dataclass(frozen=True)
class TypeText:
    text: str


@dataclass(frozen=True)
class Press:
    key: str


@dataclass(frozen=True)
class Scroll:
    amount: int  # positive = up/toward start, negative = down; controller-defined sign


@dataclass(frozen=True)
class Wait:
    seconds: float


@dataclass(frozen=True)
class Done:
    """Agent's own claim that the task is finished.

    NOT ground truth -- see PROMPT.md / fixtures/README.md. The harness must
    verify success independently from the screenshot before trusting this.
    """

    success: bool
    note: Optional[str] = None


Action = Union[Click, TypeText, Press, Scroll, Wait, Done]
