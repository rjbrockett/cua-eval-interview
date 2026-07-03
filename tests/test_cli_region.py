from __future__ import annotations

import pytest

from harness.cli import _parse_region


def test_parse_region_none_passthrough():
    assert _parse_region(None) is None


def test_parse_region_valid():
    assert _parse_region("0,126,1710,941") == (0, 126, 1710, 941)


def test_parse_region_rejects_wrong_arity():
    with pytest.raises(ValueError, match="4 comma-separated"):
        _parse_region("0,126,1710")


def test_parse_region_rejects_non_int():
    with pytest.raises(ValueError):
        _parse_region("a,b,c,d")


def test_resolve_reset_hook_none_passthrough():
    from harness.cli import _resolve_reset_hook
    assert _resolve_reset_hook(None) is None


def test_resolve_reset_hook_known_name():
    from harness.cli import _resolve_reset_hook
    from env.reset_hooks import reset_to_charts_list

    assert _resolve_reset_hook("charts_list") is reset_to_charts_list


def test_resolve_reset_hook_unknown_name_raises():
    from harness.cli import _resolve_reset_hook

    with pytest.raises(ValueError, match="Unknown --reset-hook"):
        _resolve_reset_hook("not_a_real_hook")
