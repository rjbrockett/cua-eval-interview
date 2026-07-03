from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import harness.ocr as ocr_mod
from env.observation import Observation
from harness.ocr import OcrNotAvailableError, extract_text


def _render_text_image(lines: list[str], width=600, height=200) -> np.ndarray:
    """Renders real text onto a blank white image using PIL, for a genuine
    OCR round-trip test (not mocked) -- this is what actually proves the
    line-reconstruction logic works against real Tesseract output, not just
    against a hand-built fake data dict."""
    PIL_Image = pytest.importorskip("PIL.Image")
    PIL_ImageDraw = pytest.importorskip("PIL.ImageDraw")

    img = PIL_Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = PIL_ImageDraw.Draw(img)
    y = 10
    for line in lines:
        draw.text((10, y), line, fill=(0, 0, 0))
        y += 30
    return np.array(img)


# ---------------------------------------------------------------------------
# Real OCR round-trip (skipped automatically if tesseract isn't installed)
# ---------------------------------------------------------------------------


def _tesseract_available() -> bool:
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


requires_tesseract = pytest.mark.skipif(
    not _tesseract_available(), reason="tesseract binary not installed"
)


@requires_tesseract
def test_extract_text_reads_real_rendered_text():
    lines = ["Patient Information", "Doe, Jane", "DOB: 01/01/1980"]
    image = _render_text_image(lines)
    obs = Observation(screenshot=image)

    result = extract_text(obs, min_confidence=0)  # low bar -- rendered text is clean but small

    joined = " | ".join(result).lower()
    # OCR on small rendered text isn't pixel-perfect, but the key words should survive
    assert "patient" in joined
    assert "information" in joined
    assert "jane" in joined


@requires_tesseract
def test_extract_text_reconstructs_multiword_lines_not_tokens():
    """The specific bug this module exists to avoid: a multi-word phrase
    must survive as ONE list entry with real spaces, not get split into
    separate single-word entries (which would break TextAnchorVerifier's
    substring matching against multi-word hints)."""
    image = _render_text_image(["No matching patients found"])
    obs = Observation(screenshot=image)

    result = extract_text(obs, min_confidence=0)

    # at least one returned line should contain multiple of these words
    # together, not each isolated in its own single-word entry
    assert any(
        sum(w in line.lower() for w in ["no", "matching", "patients", "found"]) >= 2
        for line in result
    )


@requires_tesseract
def test_extract_text_filters_low_confidence():
    image = _render_text_image(["Patient Information"])
    obs = Observation(screenshot=image)

    # min_confidence=101 is impossible to meet (confidence is 0-100) --
    # should filter everything out without erroring
    result = extract_text(obs, min_confidence=101)
    assert result == []


@requires_tesseract
def test_extract_text_handles_blank_image():
    blank = np.full((100, 100, 3), 255, dtype=np.uint8)
    obs = Observation(screenshot=blank)
    result = extract_text(obs)
    assert result == []


# ---------------------------------------------------------------------------
# Unavailability path -- simulated import failure, not dependent on this
# machine's actual pytesseract install (same pattern as env/controller.py's
# DisplayUnavailableError tests, for the same reason: must be deterministic
# regardless of what's actually installed on the machine running the tests)
# ---------------------------------------------------------------------------


def test_ocr_not_available_error_on_missing_pytesseract(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pytesseract":
            raise ImportError("simulated: pytesseract not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    obs = Observation(screenshot=np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(OcrNotAvailableError, match="pip install -e"):
        extract_text(obs)


def test_ocr_not_available_error_is_a_runtime_error():
    # cli.py's live-mode error handling catches RuntimeError broadly --
    # confirm this stays compatible with that without cli.py needing to
    # know about OCR specifically.
    assert issubclass(OcrNotAvailableError, RuntimeError)


# ---------------------------------------------------------------------------
# Real-world regression: the actual screenshot that surfaced the upscaling
# requirement (see harness/ocr.py's module docstring for the full story)
# ---------------------------------------------------------------------------


@requires_tesseract
def test_extract_text_reads_real_failing_screenshot():
    """This is the real captured final.png from a live open_patient_chart_
    live episode where the chart genuinely showed "Xena Wars | PRN:
    WX103447 | ..." on screen, but native-resolution OCR returned zero
    lines containing either string -- verified_success=false even though
    the run had actually succeeded. Not a synthetic recreation.

    Note: this test proves WX103447 *can* be read from this exact image at
    upscale=4 -- but tasks/live/open_patient_chart_live.yaml's
    observable_text_hints deliberately does NOT require it anymore.
    Further investigation (see DESIGN.md) found WX103447 failed on two
    separate live runs despite reading fine here in isolation -- genuine
    run-to-run variability on this specific tightly-kerned string, not
    something upscale=4 reliably fixes. This test still has value: it
    confirms the upscale fix genuinely helps (vs. the original bug, where
    this same string was misread as garbage), it just doesn't mean the
    string is safe to depend on as a *required* hint."""
    from PIL import Image

    path = Path(__file__).parent / "assets" / "xena_wars_chart_real_capture.png"
    image = np.array(Image.open(path).convert("RGB"))
    obs = Observation(screenshot=image)

    result = extract_text(obs)  # default upscale=4

    joined = " | ".join(result)
    assert "Xena" in joined and "Wars" in joined
    assert "WX103447" in joined


def test_extract_text_default_upscale_is_four():
    """Locks in the specific factor the real regression test above depends
    on -- if this default ever changes, the real-screenshot test should be
    the thing that catches a regression, not a silent behavior change."""
    import inspect

    sig = inspect.signature(extract_text)
    assert sig.parameters["upscale"].default == 4
