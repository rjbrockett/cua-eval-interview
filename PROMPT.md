# Take-home: Reliability evaluation harness for a vision-based computer-use agent

## Context

We automate workflows in desktop EHR software by driving the UI the way a
person would: looking at the screen and clicking/typing. The agent under test
is a **frontier model in computer-use (vision) mode** — it sees a screenshot
and emits coordinate-based actions. There is no DOM and no accessibility tree;
**everything is judged from pixels.**

Frontier CUA agents are non-deterministic: the same task can pass on one run
and fail on the next. To ship this safely we need to *measure* reliability, not
eyeball a single happy-path demo.

## Your task

Build an **evaluation harness** that measures how reliably the agent completes
the tasks in `tasks/`, and produces an actionable report.

You are given the plumbing (environment, agent interfaces, a baseline agent, a
frontier-agent stub, task specs, and labeled fixtures). You build everything in
`harness/`.

## Environment

The target is a Windows session you reach via the DCV client (we provide
credentials). Your harness runs on your local machine and drives the remote
session by operating on the DCV client window: it screenshots that window and
sends clicks/keystrokes into it. Nothing crosses into the remote OS — the only
channel is streamed pixels and synthetic input — which is why the task is
vision-based. `env/controller.py` gives you a `DesktopController` with method
stubs (`screenshot`, `click`, `type_text`, `press`, `scroll`, ...); implement
them with pyautogui/mss against the DCV client window.

You can build and validate the offline parts of the harness (metrics, taxonomy,
reporting) against the labeled runs in `fixtures/` before connecting to the
session.

## What we provide

- `env/` — `Action` / `Observation` types and a `DesktopController` with method
  stubs for you to implement.
- `agent/` — `Agent` interface, `ScriptedAgent` (a fixed-action baseline),
  `FrontierAgent` (stub for the model under test — you wire the model call).
- `tasks/` — declarative task specs (+ `schema.md`). No DSL/engine to learn.
- `fixtures/` — labeled recorded runs (+ `ground_truth.json`) to develop and
  validate your metrics/taxonomy offline.
- `tests/test_env_smoke.py` — sanity checks for the scaffold.

## What you build (in `harness/`)

1. **Controller + run loop** — implement `DesktopController`, then loop:
   screenshot → `agent.act` → apply the action → repeat, until done or
   `max_steps`.
2. **Independent success verification from pixels.** *This is the crux.* The
   agent's `Done(success=...)` is a *claim*, not truth (see `fpd-002`,
   `opc-002` in fixtures). **You decide how to verify** — OCR, a VLM-as-judge,
   template/image matching, pixel diff, etc. **No verification method is shipped
   and OCR is not assumed.** Justify your choice and its tradeoffs.
3. **Reliability over N runs** per task, with deterministic seeds. Report a
   **pass rate** (e.g. pass@k / pass^k) and variance — not a single pass/fail.
4. **Failure taxonomy** — bucket failures into actionable categories (e.g.
   wrong-target, timeout, verification-failed, env-flake, model-error).
5. **Artifacts** per run — screenshots / action trace / a structured result
   record — so any run can be debugged after the fact.
6. **Report** — machine-readable + human-readable summary of per-task
   reliability and failure breakdown, written to `reports/`.
7. **`DESIGN.md`** — a short writeup: your verification approach and why, how
   you handle non-determinism and reproducibility, what you'd add for
   production, and known limitations.

## Constraints & notes

- Time-box: aim for ~4–6 focused hours. Prioritize correctness of the
  measurement over breadth of features.
- Bring your own model key for `FrontierAgent` to run live. If you run low on
  time, it's fine to lean on the `fixtures/` runs to demonstrate the
  metrics/taxonomy/reporting layers — but keep the design production-honest.
- Reproducibility matters: runs should be repeatable and seeded where possible.
- Don't read `fixtures/ground_truth.json` during evaluation — only to validate
  your harness's accuracy.

## How we evaluate

| area | what we look for |
|---|---|
| Verification design | Sound, justified way to judge success from pixels; catches the agent's false-success claims |
| Reliability methodology | Multi-run, seeded, meaningful aggregate metrics + variance |
| Failure analysis | Failures are bucketed and actionable, not just "failed" |
| Engineering | Clean interfaces, runs end-to-end, reasonable tests, good artifacts |
| Reproducibility | Deterministic, documented, easy to re-run |
| Communication | `DESIGN.md` clearly explains decisions and tradeoffs |

## Optional stretch (not required)

- **Self-healing loop:** when a run fails, automatically diagnose the failure
  bucket and propose/apply a remediation (e.g. retarget, retry with backoff,
  re-plan) and measure whether reliability improves.
- **Cost/latency budgets** with pass/fail gating for CI.

## Getting started

See `README.md` for setup. Quick check:

```bash
pip install -e ".[dev]"
pytest             # scaffold sanity checks
```

Submit the repo with your `harness/` implementation, generated `reports/`, and
`DESIGN.md`.
