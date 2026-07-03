"""OCR-based text extraction for live verification.

Tier 1 of the verifier (harness/verifier.py, TextAnchorVerifier) needs a
flat list of on-screen text strings. Offline, that comes pre-supplied by
fixtures (`final_screen_text_sample`). Live, it has to come from OCR over
an actual screenshot -- this module is that adapter.

## Engine choice: local Tesseract (via pytesseract), not a cloud/vision-
   model call

Tesseract runs entirely locally against the screenshot pyautogui/mss
already captured -- no extra network round-trip, no extra per-step cost,
no extra latency beyond a local CPU OCR pass. This matters specifically
because Tier 1 is meant to be the *cheap, deterministic* signal that runs
on every single episode (see harness/verifier.py's docstring) -- reaching
for a paid vision-model call just to extract text would undercut that
design, and would make Tier 1 and Tier 2 (the actual VLM judge) redundant
with each other rather than complementary.

Requires the `tesseract` binary installed locally -- `pip install -e
".[ocr]"` only installs the Python wrapper (pytesseract), which just shells
out to that binary and does nothing without it:
  macOS:   brew install tesseract
  Ubuntu:  apt-get install tesseract-ocr
  Windows: https://github.com/UB-Mannheim/tesseract/wiki

## Granularity: reconstructed lines, not raw words

Tesseract's word-level output (`image_to_data`) is grouped back into full
lines (by block/paragraph/line number) rather than returned as individual
words. This matters for correctness, not just tidiness: TextAnchorVerifier
does substring matching against `observed_text` joined with " | ", so a
multi-word hint like "No matching patients found" can only match if that
phrase survives as contiguous text with real spaces -- returning one word
per list entry (space replaced by " | ") would silently break every
multi-word hint. Line-level grouping keeps this consistent with how the
fixtures' `final_screen_text_sample` was already shaped (full phrases, not
tokens), so Tier 1's matching logic doesn't need two code paths for
offline vs. live text.

`image_to_data` (not `image_to_string`) is used specifically because it
carries a per-word confidence score, letting low-confidence noise (stray
single-character misreads off icons/borders) be filtered before it can
pollute matching -- `image_to_string` gives no such signal.

## Preprocessing: upscale before OCR

Empirically necessary, not optional -- confirmed against a real failure,
not speculation. A live run's `final.png` showed the correct patient
banner ("Xena Wars | PRN: WX103447 | ...") rendered cleanly on screen, but
full-page OCR at native resolution returned zero lines containing either
"Xena Wars" or "WX103447": the banner text was either misread as garbage
("cinene", "rrotie") or dropped from the page-segmentation pass entirely,
even though a tight crop of just that region read it correctly at
confidence 70-80. This wasn't a confidence-filter problem (the words score
fine in isolation) -- it's Tesseract's layout analysis losing accuracy on
small text competing with a large, dense, mixed-content dashboard. The fix
is upscaling the *whole page* before OCR, which gives Tesseract more
pixels to resolve small text against. Empirically: 2x recovered the
patient's name ("Xena Wars", larger heading text); the smaller "PRN:
WX103447" subline needed 4x. Default is 4x here since a false "missing
hint" (silently wrong) is worse than ~7s of extra latency per verification
call (this runs once per episode, not per step, so the cost is bounded).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from env.observation import Observation


class OcrNotAvailableError(RuntimeError):
    """pytesseract isn't installed, or it is but the `tesseract` binary it
    shells out to isn't on PATH. Distinguished from a bare RuntimeError so
    callers (e.g. harness/cli.py, which already catches RuntimeError
    broadly for "environment not ready" conditions) get a message that
    actually says what to install, not just a generic failure."""


def _pytesseract():
    try:
        import pytesseract
    except ImportError as exc:
        raise OcrNotAvailableError(
            "pytesseract is required for live OCR text extraction. Install "
            "it with: pip install -e '.[ocr]' -- and separately install the "
            "tesseract binary itself (see harness/ocr.py module docstring "
            "for platform-specific commands; pip alone does not install it)."
        ) from exc
    return pytesseract


def _upscale(screenshot: np.ndarray, factor: int):
    """Returns a PIL Image, upscaled by `factor`. Pillow is a transitive
    dependency of pytesseract itself (it shells out to tesseract via a temp
    file written through PIL), so this doesn't need its own separate extra
    -- if pytesseract is installed, Pillow already is too."""
    from PIL import Image

    img = Image.fromarray(screenshot)
    if factor == 1:
        return img
    return img.resize((img.width * factor, img.height * factor), Image.LANCZOS)


def extract_text(
    observation: Observation, min_confidence: int = 40, upscale: int = 4
) -> list[str]:
    """Returns on-screen text as a list of reconstructed lines (words on
    the same Tesseract-detected line joined with spaces), filtered to a
    minimum per-word OCR confidence (0-100) to cut down on noise.

    `upscale` (default 4x) is not cosmetic -- see this module's docstring
    for the real failure it fixes. Pass `upscale=1` to disable if you've
    confirmed it's unnecessary for a particular screen and want the
    latency back.

    Raises OcrNotAvailableError if pytesseract/tesseract aren't available --
    deliberately not a silent empty-list fallback, since that would make a
    misconfigured live run verify everything as "missing hints -> failure"
    without any indication why.
    """
    pytesseract = _pytesseract()
    image = _upscale(observation.screenshot, upscale)

    try:
        data: dict[str, list[Any]] = pytesseract.image_to_data(
            image, output_type=pytesseract.Output.DICT
        )
    except pytesseract.TesseractNotFoundError as exc:
        raise OcrNotAvailableError(
            "pytesseract is installed but the tesseract binary itself "
            "could not be found on PATH. See harness/ocr.py module "
            "docstring for platform-specific install commands."
        ) from exc

    lines: dict[tuple[int, int, int], list[str]] = {}
    n = len(data.get("text", []))
    for i in range(n):
        text = data["text"][i].strip()
        if not text:
            continue
        try:
            confidence = int(data["conf"][i])
        except (TypeError, ValueError):
            continue
        if confidence < min_confidence:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(text)

    # dict preserves insertion order (Python 3.7+); Tesseract emits words in
    # reading order, so sorting by the same grouping key keeps lines in the
    # order they appear on screen rather than in confidence or hash order.
    return [" ".join(words) for _key, words in sorted(lines.items())]
