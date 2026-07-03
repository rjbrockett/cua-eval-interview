"""Real, verified on_reset hooks for DesktopController -- as opposed to
the controller's own conservative default (press Escape twice), which is a
safe no-op, not a real reset (see env/controller.py's module docstring).

Coordinates below assume DesktopController(region=(0, 126, 1710, 941)) with
the local Chrome window fullscreen -- this project's calibrated live PF
sandbox arrangement. Re-verify before trusting if that window's
size/position/fullscreen state ever changes; see DESIGN.md for how
silently that kind of drift has broken coordinates before in this project.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from env.controller import DesktopController

# Region-relative coordinates for the left-nav "Charts" icon, confirmed
# consistent across two independent screenshots taken at different points
# in the app (an open chart, and a filtered patient list) -- (23,413)/
# (23,414), width~34, height~30-34, center ~(40, 303-304).
_CHARTS_NAV_XY = (40, 304)

# Region-relative coordinates for the "x" clear icon on an active search
# filter chip (e.g. "Name: Wars, Xena x"), inside the search box on the
# Charts list page. Confirmed via OCR (faint match, read as "«" at low
# confidence -- small icon glyphs are exactly the kind of thing Tesseract
# struggles with, consistent with the fuzzy-matching gap noted in
# harness/ocr.py) against a screenshot where that chip was actually present.
_CLEAR_FILTER_CHIP_XY = (661, 133)


def reset_to_charts_list(controller: "DesktopController", seed: Optional[str]) -> None:
    """Clicks the left-nav "Charts" icon, then clears any leftover search
    filter chip from a previous episode.

    The "Charts" click alone is NOT sufficient to reach a clean state: it
    returns to the patient list, but a filter chip from a previous
    episode's search (e.g. "Name: Wars, Xena x") persists across that
    navigation and stays active. Confirmed by observation, not just a
    theoretical gap -- running two episodes back to back without this step
    left the second episode's search colliding with the first's leftover
    filter. Clicking the chip's "x" clears it, whether or not a chip is
    actually present -- if there's no chip, that coordinate falls inside
    the empty search box's placeholder area, which is a harmless focus
    click, not a destructive action.

    `seed` is accepted (per DesktopController's on_reset signature) but
    unused: this project's live task doesn't have per-seed reset variants,
    unlike the fixtures' seed-specific scenarios (demographics_flaky,
    demographics_timeout, etc.) -- there's exactly one "known state" this
    hook returns to."""
    controller.click(*_CHARTS_NAV_XY)
    time.sleep(1.0)
    controller.click(*_CLEAR_FILTER_CHIP_XY)
    time.sleep(0.5)
