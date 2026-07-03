"""Loads task specs (tasks/*.yaml, see tasks/schema.md) into plain dicts.

No DSL/engine per schema.md -- this is intentionally thin. `expected_outcome`
stays a dict; harness.verifier consumes it directly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

TASKS_DIR = Path(__file__).resolve().parent.parent / "tasks"


def load_task(task_id: str, tasks_dir: Path = TASKS_DIR) -> dict[str, Any]:
    path = tasks_dir / f"{task_id}.yaml"
    with open(path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    if spec.get("id") != task_id:
        raise ValueError(f"{path}: id field {spec.get('id')!r} != filename-derived {task_id!r}")
    return spec


def load_all_tasks(tasks_dir: Path = TASKS_DIR) -> dict[str, dict[str, Any]]:
    return {
        p.stem: load_task(p.stem, tasks_dir)
        for p in sorted(tasks_dir.glob("*.yaml"))
    }
