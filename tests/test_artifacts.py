from __future__ import annotations

import json

import numpy as np
import pytest

from env.actions import Click, Done
from env.observation import Observation
from harness.artifacts import RunArtifacts, save_png


def _gradient_image(h=20, w=30) -> np.ndarray:
    """A non-trivial image (not all-zero) so a round-trip decode actually
    proves pixel data survived, not just that a file got written."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            arr[y, x] = [(x * 7) % 256, (y * 11) % 256, (x + y) % 256]
    return arr


# ---------------------------------------------------------------------------
# save_png -- real round-trip via Pillow (skipped if Pillow isn't installed,
# since the artifacts feature itself has no Pillow dependency)
# ---------------------------------------------------------------------------


def test_save_png_round_trips_pixel_data(tmp_path):
    Image = pytest.importorskip("PIL.Image")

    original = _gradient_image()
    path = tmp_path / "shot.png"
    save_png(original, path)

    decoded = np.array(Image.open(path).convert("RGB"))
    assert decoded.shape == original.shape
    assert np.array_equal(decoded, original)


def test_save_png_rejects_non_rgb_shape(tmp_path):
    with pytest.raises(ValueError):
        save_png(np.zeros((10, 10, 4), dtype=np.uint8), tmp_path / "bad.png")


def test_save_png_creates_parent_dirs(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    path = tmp_path / "nested" / "dir" / "shot.png"
    save_png(_gradient_image(5, 5), path)
    assert path.exists()
    Image.open(path).convert("RGB")  # doesn't raise


# ---------------------------------------------------------------------------
# RunArtifacts
# ---------------------------------------------------------------------------


def test_run_artifacts_writes_trace_and_screenshots(tmp_path):
    obs = Observation(screenshot=_gradient_image())
    artifacts = RunArtifacts(tmp_path, "run-001")

    artifacts.record_step(0, obs, Click(x=1, y=2))
    artifacts.record_step(1, obs, Done(success=True, note="looks done"))

    result_dir = artifacts.finalize(
        final_observation=obs,
        summary={"task_id": "t", "verified_success": True},
    )

    run_dir = tmp_path / "run-001"
    assert run_dir.exists()
    assert (run_dir / "trace.json").exists()
    assert (run_dir / "screenshots" / "step_000.png").exists()
    assert (run_dir / "screenshots" / "step_001.png").exists()
    assert (run_dir / "final.png").exists()

    payload = json.loads((run_dir / "trace.json").read_text())
    assert payload["summary"]["task_id"] == "t"
    assert payload["summary"]["verified_success"] is True
    assert payload["summary"]["final_screenshot"] == "final.png"
    assert len(payload["steps"]) == 2
    assert payload["steps"][0]["action"] == {"type": "Click", "x": 1, "y": 2}
    assert payload["steps"][1]["action"] == {
        "type": "Done", "success": True, "note": "looks done",
    }
    assert payload["steps"][0]["screenshot"] == "screenshots/step_000.png"
    assert payload["errors"] == []


def test_run_artifacts_is_best_effort_on_screenshot_failure(tmp_path, monkeypatch):
    import harness.artifacts as artifacts_mod

    def _boom(*a, **kw):
        raise RuntimeError("disk full")

    monkeypatch.setattr(artifacts_mod, "save_png", _boom)

    obs = Observation(screenshot=_gradient_image())
    artifacts = RunArtifacts(tmp_path, "run-002")
    artifacts.record_step(0, obs, Click(x=1, y=2))  # must not raise
    result_dir = artifacts.finalize(final_observation=obs, summary={})  # must not raise

    payload = json.loads((tmp_path / "run-002" / "trace.json").read_text())
    assert len(payload["errors"]) == 2  # one from record_step, one from finalize
    assert "screenshot" not in payload["steps"][0]  # save failed, so key is absent
    assert result_dir == str(tmp_path / "run-002")


def test_run_artifacts_handles_no_final_observation(tmp_path):
    artifacts = RunArtifacts(tmp_path, "run-003")
    artifacts.finalize(final_observation=None, summary={"status": "error"})

    payload = json.loads((tmp_path / "run-003" / "trace.json").read_text())
    assert "final_screenshot" not in payload["summary"]
    assert not (tmp_path / "run-003" / "final.png").exists()
