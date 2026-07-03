from __future__ import annotations

from unittest.mock import MagicMock, call, patch

from env.reset_hooks import reset_to_charts_list


def test_reset_to_charts_list_clicks_nav_then_clears_filter_chip():
    controller = MagicMock()
    with patch("time.sleep"):
        reset_to_charts_list(controller, seed="some_seed")

    assert controller.click.call_args_list == [
        call(40, 304),   # Charts nav icon
        call(661, 133),  # filter chip clear icon
    ]


def test_reset_to_charts_list_ignores_seed_value():
    """No per-seed reset variants exist for this live task -- confirm the
    hook behaves identically regardless of what seed is passed."""
    controller_a = MagicMock()
    controller_b = MagicMock()
    with patch("time.sleep"):
        reset_to_charts_list(controller_a, seed=None)
        reset_to_charts_list(controller_b, seed="anything")

    assert controller_a.click.call_args_list == controller_b.click.call_args_list
