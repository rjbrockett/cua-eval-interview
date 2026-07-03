"""Command-line entrypoint: `python -m harness evaluate ...`

Ties harness.evaluate (produces RunResults) to harness.report (writes
reports/) behind a single runnable command, per PROMPT.md's "runs
end-to-end" engineering bar. Two sources:

  --source fixtures (default)  replays fixtures/runs/*.json -- no live
                                session needed, this is what's demoable today
  --source live                drives a real agent against DesktopController
                                -- requires env/controller.py to be
                                implemented; fails with a clear message
                                (not a traceback) until then
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional

from harness.evaluate import load_fixture_results, run_task
from harness.metrics import TaskMetrics, aggregate
from harness.report import REPORTS_DIR, run_label, write_report
from harness.task_spec import load_all_tasks, load_task


def _print_summary(metrics: dict[str, TaskMetrics]) -> None:
    for task_id, m in sorted(metrics.items()):
        lo, hi = m.pass_rate_ci95
        print(
            f"{task_id}: {m.n_verified_success}/{m.n} passed "
            f"({m.pass_rate * 100:.0f}%, 95% CI {lo * 100:.0f}-{hi * 100:.0f}%)"
        )


# Maps task id -> a real, verified ScriptedAgent script for that task (see
# agent/live_scripts.py). Falls back to a trivial placeholder for any task
# without one -- e.g. a task not yet scouted live.
_LIVE_SCRIPTS = {}


def _load_live_scripts() -> dict:
    if not _LIVE_SCRIPTS:
        from agent import live_scripts

        _LIVE_SCRIPTS["open_patient_chart_live"] = live_scripts.OPEN_XENA_WARS_CHART
    return _LIVE_SCRIPTS


def _build_agent(name: str, task_id: Optional[str] = None):
    if name == "scripted":
        from env.actions import Done
        from agent.scripted_agent import ScriptedAgent

        script = _load_live_scripts().get(task_id)
        if script is None:
            # Placeholder single-step script. Real usage should pass a
            # script matched to the task (ScriptedAgent exists as a
            # reproducibility control, not a policy -- see DESIGN.md) or
            # use --agent frontier.
            script = [Done(success=True)]
        return ScriptedAgent(list(script))
    if name == "frontier":
        from agent.frontier_agent import FrontierAgent

        return FrontierAgent()
    raise ValueError(f"Unknown agent: {name!r}")


def _load_task_any_dir(task_id: str) -> dict:
    """tasks/*.yaml (fixture-backed originals) and tasks/live/*.yaml (live
    variants, see tasks/live/README or DESIGN.md for why they're kept
    separate) are both valid places a --task id might live."""
    try:
        return load_task(task_id)
    except FileNotFoundError:
        return load_task(task_id, tasks_dir=Path("tasks/live"))


def _countdown(seconds: int) -> None:
    """Gives the person running this time to switch focus to the DCV
    window before real input starts firing. Without this, the very first
    action (often DesktopController.reset()'s Escape-twice fallback) fires
    while the terminal itself still has OS focus -- which doesn't error,
    it just silently sends real input to the wrong window (or, for
    Escape specifically, can even show up as a literal control character
    echoed into the terminal). Confirmed, not hypothetical -- see
    DESIGN.md."""
    if seconds <= 0:
        return
    print(f"Switch to the DCV browser window now — starting in {seconds}s...")
    for i in range(seconds, 0, -1):
        print(i)
        time.sleep(1)
    print("Go.")


# Maps a --reset-hook name to a real hook function (see env/reset_hooks.py).
# None (the default) preserves DesktopController's own conservative
# fallback (Escape twice) rather than silently assuming any particular
# reset behavior is correct for whatever task is being run.
_RESET_HOOKS = {
    "charts_list": "reset_to_charts_list",
}


def _resolve_reset_hook(name: Optional[str]):
    if name is None:
        return None
    attr = _RESET_HOOKS.get(name)
    if attr is None:
        raise ValueError(
            f"Unknown --reset-hook {name!r}. Known: {sorted(_RESET_HOOKS)}"
        )
    from env import reset_hooks

    return getattr(reset_hooks, attr)


def _parse_region(raw: Optional[str]) -> Optional[tuple[int, int, int, int]]:
    if raw is None:
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise ValueError(
            f"--region must be 'left,top,width,height' (4 comma-separated "
            f"ints), got {raw!r}"
        )
    return tuple(int(p) for p in parts)  # type: ignore[return-value]


def cmd_evaluate(args: argparse.Namespace) -> int:
    # Shared across the report and (live-mode) artifacts, so one invocation's
    # outputs land colocated under the same label instead of two different
    # auto-generated timestamps.
    label = args.out_label or run_label()

    if args.source == "fixtures":
        results = load_fixture_results()
    else:
        from env.controller import DesktopController

        if args.all_tasks:
            tasks = load_all_tasks()
        elif args.task:
            tasks = {args.task: _load_task_any_dir(args.task)}
        else:
            print(
                "error: --task TASK_ID is required for --source live "
                "unless --all-tasks is set",
                file=sys.stderr,
            )
            return 2

        agent = _build_agent(args.agent, task_id=args.task)
        seeds = args.seeds.split(",") if args.seeds else None
        artifacts_root = None if args.no_artifacts else Path(args.out_dir) / label / "artifacts"

        try:
            region = _parse_region(args.region)
            reset_hook = _resolve_reset_hook(args.reset_hook)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        _countdown(args.countdown)

        try:
            with DesktopController(region=region, on_reset=reset_hook) as controller:
                results = []
                for task in tasks.values():
                    results.extend(
                        run_task(
                            agent, controller, task, n=args.n, seeds=seeds,
                            artifacts_root=artifacts_root,
                        )
                    )
        except (NotImplementedError, RuntimeError) as exc:
            # Covers: DesktopController stub gaps, no live display
            # (DisplayUnavailableError), the shared-session lock
            # (SessionInUseError), a missing model API key, etc. -- all
            # "environment/config not ready for a live run" conditions,
            # not bugs, so a clean one-line message beats a traceback.
            print(f"error: live evaluation isn't ready to run -- {exc}", file=sys.stderr)
            return 1

    metrics = aggregate(results)
    json_path, md_path = write_report(
        results, metrics, out_dir=Path(args.out_dir), label=label
    )

    _print_summary(metrics)
    print(f"\nwrote {json_path}")
    print(f"wrote {md_path}")
    if args.source == "live" and not args.no_artifacts:
        print(f"wrote per-run artifacts under {Path(args.out_dir) / label / 'artifacts'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness", description="CUA reliability eval harness"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run tasks N times and write a report")
    p_eval.add_argument(
        "--source",
        choices=["fixtures", "live"],
        default="fixtures",
        help="fixtures: replay fixtures/runs/*.json (default, no live session "
        "needed). live: drive a real agent against DesktopController.",
    )
    p_eval.add_argument(
        "--task", help="Task id (tasks/<id>.yaml) -- live mode, unless --all-tasks"
    )
    p_eval.add_argument(
        "--all-tasks", action="store_true", help="Run every task in tasks/ (live mode)"
    )
    p_eval.add_argument(
        "--agent",
        choices=["scripted", "frontier"],
        default="scripted",
        help="Agent to drive live runs with (live mode only)",
    )
    p_eval.add_argument(
        "--n", type=int, default=5, help="Number of runs per task (live mode only)"
    )
    p_eval.add_argument(
        "--seeds",
        help="Comma-separated seed list, overrides repeating the task's "
        "reset_seed (live mode only)",
    )
    p_eval.add_argument(
        "--no-artifacts",
        action="store_true",
        help="Skip writing per-run screenshots/trace.json (live mode only; "
        "on by default otherwise, see PROMPT.md deliverable #5)",
    )
    p_eval.add_argument(
        "--reset-hook",
        default=None,
        choices=sorted(["charts_list"]),
        help="Name of a real on_reset hook to use before each episode "
        "(live mode only). Without this, DesktopController falls back to "
        "its conservative default (press Escape twice), which is NOT a "
        "guaranteed return to a consistent state -- needed for --n > 1 to "
        "mean anything. See env/reset_hooks.py.",
    )
    p_eval.add_argument(
        "--region",
        default=None,
        help="Capture/click region as 'left,top,width,height' (live mode "
        "only). REQUIRED in practice for any coordinates calibrated "
        "against a cropped capture -- e.g. this project's live scripts "
        "assume '0,126,1710,941'. Omitting this captures/clicks against "
        "the full uncropped monitor, which will silently misalign every "
        "coordinate a script was calibrated against.",
    )
    p_eval.add_argument(
        "--countdown",
        type=int,
        default=4,
        help="Seconds to wait before a live run starts, so you can switch "
        "focus to the DCV window first (live mode only; 0 to disable -- "
        "not recommended, see harness/cli.py's _countdown docstring). "
        "Halved from an earlier default of 8 on request -- if you find "
        "yourself not making it to the DCV window in time, raise this back "
        "up rather than fighting it with --countdown 8 every invocation.",
    )
    p_eval.add_argument(
        "--out-dir", default=str(REPORTS_DIR), help="Directory to write the report into"
    )
    p_eval.add_argument(
        "--out-label",
        default=None,
        help="Subfolder name for this report run (default: UTC timestamp)",
    )
    p_eval.set_defaults(func=cmd_evaluate)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
