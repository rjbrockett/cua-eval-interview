# harness/ — build this

This package is yours. Build an evaluation harness that measures how reliably
a **vision-based computer-use agent** completes the tasks in `tasks/`.

You decide the module structure. A typical shape (not prescriptive):

```
harness/
  runner.py      # run one episode: screenshot -> agent.act -> apply action -> verify
  verifier.py    # YOUR design: judge success from the screenshot (no method is mandated)
  evaluate.py    # orchestrate N runs/task with seeds; collect results
  metrics.py     # pass@k / pass^k, latency, cost, variance
  taxonomy.py    # classify failures into buckets
  report.py      # write reports/ (machine-readable + human-readable)
  cli.py         # `python -m harness ...`
```

## Minimum bar (see PROMPT.md for the full rubric)

1. **Controller + run loop** — implement `DesktopController`, then
   screenshot → act → apply → verify.
2. **Independent success verification** from pixels. The agent's `Done(success=...)`
   claim is NOT trustworthy. Decide and justify your verification approach.
3. **Reliability over N runs** per task with deterministic seeds — report a
   pass rate, not a single pass/fail.
4. **Failure taxonomy** — bucket failures (e.g. wrong-element, timeout,
   verification-failed, env-flake) so failures are actionable.
5. **Artifacts** per run (screenshots / action trace / result record) for debugging.
6. **A report** summarizing per-task reliability + failure breakdown.
7. **A short writeup** (DESIGN.md) of your decisions and tradeoffs.

## Suggested result shape

Mirror something like this per run (aligns with the production status schema):

```yaml
task_id: find_patient_demographics
run_id: <uuid>
seed: demographics_default
status: completed | failed | timeout | error
steps_taken: 14
latency_seconds: 42.1
cost_usd: 0.07            # if you track model cost
verified_success: true   # YOUR verifier's verdict
agent_claimed_success: true
failure_bucket: null      # or e.g. "verification_failed"
artifacts_dir: reports/<run_id>/
```

You can build and validate the metrics/taxonomy/reporting layers against the
labeled runs in `fixtures/` (no DCV needed), then run the full loop locally
against your `DesktopController`, which captures and drives the DCV client
window.
