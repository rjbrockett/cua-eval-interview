"""DesktopController -- operates on the DCV client window on the local
machine (never the remote OS directly, see PROMPT.md/README.md). Captures
that window's pixels and sends synthetic mouse/keyboard input into it.

## Architecture (per README.md, not a guess)

local machine: DCV client window <-- pyautogui/mss --> this controller
                    |
                    v (streamed pixels, DCV's own protocol)
              remote Windows session (Chrome, logged into the EHR)

Nothing here ever touches the remote OS, a DOM, or an API -- the only
channel is pixels in, synthetic input out. That's also why this is
naturally compliant with an "eval integrity" rule set that forbids
DevTools/API-navigation/JS-console shortcuts: this interface is
*incapable* of doing any of those, not merely instructed not to.

## Open design decisions, made explicit rather than silently assumed

- **Capture region**: defaults to an entire monitor (`monitor` index into
  mss.monitors), optionally cropped to a `region` rect. This assumes the DCV
  client window is maximized on that monitor. Use `save_calibration_shot()`
  below to dump a screenshot and measure a crop rect if you need to exclude
  window chrome / a taskbar.
- **Coordinate space**: `Observation.screenshot` is always 1:1 pixels with
  the captured region -- this controller performs no scaling. If an agent
  resizes the image before sending it to a model API, translating returned
  coordinates back to this pixel space is that agent's responsibility,
  before it returns the `Click`/etc action -- not this controller's.
- **`reset(seed)`**: there is no generic, app-agnostic way to "reset to a
  known state" through pixels alone, and nothing in tasks/schema.md defines
  one operationally. Default behavior here is intentionally conservative:
  press Escape a couple of times (closes stray modals/dropdowns without
  risking a destructive action) and re-screenshot. This is a best-effort
  fallback, NOT a guarantee of a consistent starting state -- pass
  `on_reset` to plug in real per-task reset logic once you know what that
  should be for a given task.
- **pyautogui is imported lazily** (inside methods, not at module import
  time) because it crashes on import on any machine without a live display
  (it probes for one via `mouseinfo`/Xlib at import time) -- this keeps
  `env`/`harness` importable everywhere, and only fails loudly, at the
  point of actual use, on a headless box.
"""

from __future__ import annotations

import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

import mss
import numpy as np

from env.actions import Action, Click, Done, Press, Scroll, TypeText, Wait
from env.observation import Observation

# Best-effort, same-machine-only guard against running two harness
# processes into the same shared DCV session at once. Can't enforce across
# teammates on other machines -- coordinate in your team's shared channel
# per the access guide's house rules.
_LOCK_PATH = Path(tempfile.gettempdir()) / "cua_eval_desktop_controller.lock"


class SessionInUseError(RuntimeError):
    pass


def _acquire_lock() -> None:
    if _LOCK_PATH.exists():
        raise SessionInUseError(
            f"{_LOCK_PATH} already exists -- another DesktopController may be "
            f"running on this machine against the shared DCV session. If "
            f"you're sure that's not the case (e.g. a previous run crashed "
            f"without cleaning up), delete this file and retry."
        )
    _LOCK_PATH.write_text(str(os.getpid()))


def _release_lock() -> None:
    _LOCK_PATH.unlink(missing_ok=True)


_KEY_ALIASES = {
    "return": "enter",
    "esc": "escape",
}


class DisplayUnavailableError(RuntimeError):
    """pyautogui couldn't initialize -- almost always means no live local
    display is attached (headless box/CI/container). Distinguished from a
    bare RuntimeError so callers (e.g. harness/cli.py) can catch this
    specific, expected-in-some-environments failure mode without also
    swallowing unrelated bugs."""


def _pyautogui():
    try:
        import pyautogui  # noqa: F401  (imported lazily -- see module docstring)
    except Exception as exc:  # pragma: no cover -- exercised only on headless boxes
        raise DisplayUnavailableError(
            "pyautogui could not be initialized (no display available?). "
            "DesktopController requires a live local display to control the "
            "DCV client window."
        ) from exc
    return pyautogui


class DesktopController:
    def __init__(
        self,
        monitor: int = 1,
        region: Optional[tuple[int, int, int, int]] = None,  # (left, top, width, height)
        on_reset: Optional[Callable[["DesktopController", Optional[str]], None]] = None,
        acquire_lock: bool = True,
    ):
        self._monitor = monitor
        self._region = region
        self._on_reset = on_reset
        self._locked = False
        if acquire_lock:
            _acquire_lock()
            self._locked = True

    def close(self) -> None:
        if self._locked:
            _release_lock()
            self._locked = False

    def __enter__(self) -> "DesktopController":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _capture_rect(self) -> dict[str, int]:
        with mss.mss() as sct:
            mon = sct.monitors[self._monitor]
        if self._region is None:
            return mon
        left, top, width, height = self._region
        return {
            "left": mon["left"] + left,
            "top": mon["top"] + top,
            "width": width,
            "height": height,
        }

    def screenshot(self) -> Observation:
        rect = self._capture_rect()
        with mss.mss() as sct:
            raw = sct.grab(rect)
        frame = np.array(raw)[:, :, :3][:, :, ::-1]  # BGRA -> RGB, drop alpha
        return Observation(screenshot=np.ascontiguousarray(frame))

    def _to_screen_coords(self, x: int, y: int) -> tuple[int, int]:
        rect = self._capture_rect()
        return rect["left"] + x, rect["top"] + y

    def click(self, x: int, y: int) -> None:
        pyautogui = _pyautogui()
        sx, sy = self._to_screen_coords(x, y)
        pyautogui.click(sx, sy)

    def type_text(self, text: str) -> None:
        pyautogui = _pyautogui()
        pyautogui.write(text, interval=0.02)

    def press(self, key: str) -> None:
        pyautogui = _pyautogui()
        parts = [p.strip().lower() for p in key.split("+")]
        parts = [_KEY_ALIASES.get(p, p) for p in parts]
        if len(parts) > 1:
            pyautogui.hotkey(*parts)
        else:
            pyautogui.press(parts[0])

    def scroll(self, amount: int) -> None:
        pyautogui = _pyautogui()
        pyautogui.scroll(amount)

    def wait(self, seconds: float) -> None:
        time.sleep(seconds)

    def reset(self, seed: Optional[str] = None) -> Observation:
        if self._on_reset is not None:
            self._on_reset(self, seed)
        else:
            warnings.warn(
                "DesktopController.reset() has no on_reset hook configured; "
                "falling back to pressing Escape twice, which is NOT a "
                "guaranteed return to a consistent starting state. See "
                "DESIGN.md 'Known limitations'.",
                stacklevel=2,
            )
            self.press("escape")
            self.press("escape")
        return self.screenshot()

    def apply(self, action: Action) -> None:
        if isinstance(action, Click):
            self.click(action.x, action.y)
        elif isinstance(action, TypeText):
            self.type_text(action.text)
        elif isinstance(action, Press):
            self.press(action.key)
        elif isinstance(action, Scroll):
            self.scroll(action.amount)
        elif isinstance(action, Wait):
            self.wait(action.seconds)
        elif isinstance(action, Done):
            pass  # no desktop side effect -- exit signal only
        else:
            raise ValueError(f"Unhandled action type: {action!r}")


def save_calibration_shot(path: str = "calibration.png", monitor: int = 1) -> str:
    """Dump a full-monitor screenshot to disk (no lock, no display-window
    dependency on pyautogui) so you can measure a crop `region` rect for
    DesktopController by opening the image in any viewer. Run this once
    after connecting to the DCV session and positioning its window."""
    with mss.mss() as sct:
        mon = sct.monitors[monitor]
        raw = sct.grab(mon)
        mss.tools.to_png(raw.rgb, raw.size, output=path)
    return path
