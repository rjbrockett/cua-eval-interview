from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

import env.controller as controller_mod
from env.actions import Click, Done, Press, Scroll, TypeText, Wait
from env.controller import DesktopController, SessionInUseError


@pytest.fixture(autouse=True)
def _clean_lock():
    """Make sure a stray lock file from a crashed test doesn't poison others."""
    controller_mod._LOCK_PATH.unlink(missing_ok=True)
    yield
    controller_mod._LOCK_PATH.unlink(missing_ok=True)


def _controller(**kwargs) -> DesktopController:
    return DesktopController(acquire_lock=False, **kwargs)


# ---------------------------------------------------------------------------
# Real (unmocked) check: pyautogui genuinely can't import on this headless
# sandbox -- prove the lazy-import wrapper turns that into a clear error
# instead of an import-time crash of the whole module.
# ---------------------------------------------------------------------------


def test_pyautogui_failure_is_a_clear_runtime_error_not_an_import_crash(monkeypatch):
    """Simulates the import failure rather than relying on this machine
    actually lacking a display. Relying on real absence of a display was a
    real bug: on any machine that *does* have one (i.e. any real developer
    machine doing live DCV work), the old version of this test caused a
    genuine pyautogui import to succeed and then attempted a real mouse
    click during a routine `pytest` run -- triggering an OS permission
    prompt and moving the mouse. Never depend on the environment for a
    negative-path test like this."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyautogui":
            raise ImportError("simulated: no display available")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    c = _controller()
    with pytest.raises(controller_mod.DisplayUnavailableError, match="pyautogui could not be initialized"):
        c.click(1, 1)


# ---------------------------------------------------------------------------
# Lock guard
# ---------------------------------------------------------------------------


def test_lock_prevents_concurrent_controllers():
    c1 = DesktopController(acquire_lock=True)
    with pytest.raises(SessionInUseError):
        DesktopController(acquire_lock=True)
    c1.close()
    # released -- a second one can now be created
    c2 = DesktopController(acquire_lock=True)
    c2.close()


def test_context_manager_releases_lock():
    with DesktopController(acquire_lock=True):
        assert controller_mod._LOCK_PATH.exists()
    assert not controller_mod._LOCK_PATH.exists()


# ---------------------------------------------------------------------------
# Coordinate offsetting (region crop applied before dispatching to pyautogui)
# ---------------------------------------------------------------------------


def test_click_applies_region_offset(monkeypatch):
    c = _controller(region=(100, 50, 800, 600))
    monkeypatch.setattr(c, "_capture_rect", lambda: {"left": 1000, "top": 200, "width": 800, "height": 600})

    fake_pyautogui = MagicMock()
    monkeypatch.setattr(controller_mod, "_pyautogui", lambda: fake_pyautogui)

    c.click(10, 20)

    fake_pyautogui.click.assert_called_once_with(1010, 220)


def test_press_splits_hotkeys(monkeypatch):
    c = _controller()
    fake_pyautogui = MagicMock()
    monkeypatch.setattr(controller_mod, "_pyautogui", lambda: fake_pyautogui)

    c.press("ctrl+a")
    fake_pyautogui.hotkey.assert_called_once_with("ctrl", "a")

    c.press("Enter")
    fake_pyautogui.press.assert_called_once_with("enter")


def test_press_key_aliases(monkeypatch):
    c = _controller()
    fake_pyautogui = MagicMock()
    monkeypatch.setattr(controller_mod, "_pyautogui", lambda: fake_pyautogui)

    c.press("return")
    fake_pyautogui.press.assert_called_once_with("enter")


def test_type_text_and_scroll(monkeypatch):
    c = _controller()
    fake_pyautogui = MagicMock()
    monkeypatch.setattr(controller_mod, "_pyautogui", lambda: fake_pyautogui)

    c.type_text("Doe, Jane")
    fake_pyautogui.write.assert_called_once_with("Doe, Jane", interval=0.02)

    c.scroll(-3)
    fake_pyautogui.scroll.assert_called_once_with(-3)


# ---------------------------------------------------------------------------
# screenshot() -- mocked mss backend
# ---------------------------------------------------------------------------


def test_screenshot_returns_observation_with_expected_shape(monkeypatch):
    c = _controller()
    fake_frame = np.zeros((100, 200, 4), dtype=np.uint8)  # BGRA, h=100 w=200

    class FakeSct:
        monitors = [{}, {"left": 0, "top": 0, "width": 200, "height": 100}]

        def grab(self, rect):
            return fake_frame

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(controller_mod.mss, "mss", lambda: FakeSct())

    obs = c.screenshot()
    assert obs.height == 100
    assert obs.width == 200
    assert obs.screenshot.shape == (100, 200, 3)  # alpha dropped


# ---------------------------------------------------------------------------
# apply() dispatch
# ---------------------------------------------------------------------------


def test_apply_dispatches_each_action_type(monkeypatch):
    c = _controller()
    calls = []
    monkeypatch.setattr(c, "click", lambda x, y: calls.append(("click", x, y)))
    monkeypatch.setattr(c, "type_text", lambda t: calls.append(("type_text", t)))
    monkeypatch.setattr(c, "press", lambda k: calls.append(("press", k)))
    monkeypatch.setattr(c, "scroll", lambda a: calls.append(("scroll", a)))
    monkeypatch.setattr(c, "wait", lambda s: calls.append(("wait", s)))

    c.apply(Click(x=1, y=2))
    c.apply(TypeText(text="hi"))
    c.apply(Press(key="enter"))
    c.apply(Scroll(amount=-3))
    c.apply(Wait(seconds=0.01))
    c.apply(Done(success=True))  # no-op, should not raise or dispatch anywhere

    assert calls == [
        ("click", 1, 2),
        ("type_text", "hi"),
        ("press", "enter"),
        ("scroll", -3),
        ("wait", 0.01),
    ]


# ---------------------------------------------------------------------------
# reset()
# ---------------------------------------------------------------------------


def test_reset_without_hook_warns_and_presses_escape_twice(monkeypatch):
    c = _controller()
    presses = []
    monkeypatch.setattr(c, "press", lambda k: presses.append(k))
    monkeypatch.setattr(c, "screenshot", lambda: "OBS")

    with pytest.warns(UserWarning, match="no on_reset hook"):
        result = c.reset("some_seed")

    assert presses == ["escape", "escape"]
    assert result == "OBS"


def test_reset_with_hook_calls_hook_instead(monkeypatch):
    calls = []
    c = _controller(on_reset=lambda ctrl, seed: calls.append((ctrl is c, seed)))
    monkeypatch.setattr(c, "screenshot", lambda: "OBS")

    result = c.reset("demographics_default")

    assert calls == [(True, "demographics_default")]
    assert result == "OBS"
