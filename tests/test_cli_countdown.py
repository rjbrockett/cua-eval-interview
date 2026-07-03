from __future__ import annotations

from unittest.mock import patch

from harness.cli import _countdown


def test_countdown_zero_is_instant(capsys):
    with patch("time.sleep") as mock_sleep:
        _countdown(0)
    mock_sleep.assert_not_called()
    assert capsys.readouterr().out == ""


def test_countdown_prints_and_sleeps_for_each_second(capsys):
    with patch("time.sleep") as mock_sleep:
        _countdown(3)
    assert mock_sleep.call_count == 3
    out = capsys.readouterr().out
    assert "3" in out
    assert "2" in out
    assert "1" in out
    assert "Go." in out
