"""Per-run debuggable artifacts: action trace + screenshots (PROMPT.md #5).

Kept in harness/ (not env/) since this is eval-harness bookkeeping, not part
of the desktop-control contract. Uses a small stdlib-only PNG writer
(`save_png`) rather than depending on Pillow, so artifact-saving works
regardless of which agent you're running -- Pillow is only actually needed
by FrontierAgent (see pyproject.toml's `frontier` extra), and artifacts
shouldn't require it just to record a ScriptedAgent run.

Every write here is best-effort: a failure to save a *debugging* artifact
must never take down the actual measurement. Failures are collected into
the trace's `errors` list instead of raised.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from env.actions import Action
from env.observation import Observation


def save_png(array: np.ndarray, path: Path) -> None:
    """Write an (H, W, 3) uint8 RGB array as a PNG file using only stdlib
    (zlib for compression) -- no Pillow dependency required."""
    if array.dtype != np.uint8:
        array = array.astype(np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB array, got shape {array.shape}")
    height, width, _ = array.shape

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit depth, color type 2 = RGB
    raw_scanlines = b"".join(b"\x00" + row.tobytes() for row in array)  # filter byte 0 per row
    idat = zlib.compress(raw_scanlines, level=6)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(signature)
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def _action_to_dict(action: Action) -> dict[str, Any]:
    return {"type": type(action).__name__, **asdict(action)}


class RunArtifacts:
    """Accumulates one episode's step-by-step trace + screenshots in memory,
    flushed to `root/run_id/` by finalize()."""

    def __init__(self, root: Path, run_id: str):
        self.dir = root / run_id
        self.screenshots_dir = self.dir / "screenshots"
        self._steps: list[dict[str, Any]] = []
        self._errors: list[str] = []

    def record_step(self, step: int, observation: Observation, action: Action) -> None:
        entry: dict[str, Any] = {
            "step": step,
            "action": _action_to_dict(action),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            shot_path = self.screenshots_dir / f"step_{step:03d}.png"
            save_png(observation.screenshot, shot_path)
            entry["screenshot"] = str(shot_path.relative_to(self.dir))
        except Exception as exc:  # pragma: no cover -- best-effort by design
            self._errors.append(f"step {step}: failed to save screenshot: {exc}")
        self._steps.append(entry)

    def finalize(
        self, *, final_observation: Optional[Observation], summary: dict[str, Any]
    ) -> str:
        self.dir.mkdir(parents=True, exist_ok=True)

        if final_observation is not None:
            try:
                save_png(final_observation.screenshot, self.dir / "final.png")
                summary = {**summary, "final_screenshot": "final.png"}
            except Exception as exc:  # pragma: no cover -- best-effort by design
                self._errors.append(f"final: failed to save screenshot: {exc}")

        payload = {"summary": summary, "steps": self._steps, "errors": self._errors}
        with open(self.dir / "trace.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return str(self.dir)
