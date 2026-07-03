# fixtures/

Recorded, ground-truth-labeled runs you can use to build and validate the
metrics/taxonomy/reporting parts of your harness without the DCV session or a
model key.

- `runs/*.json` — telemetry from prior agent episodes (action trace, timings,
  status, and, where it failed, an error/reason code). Shapes mirror the
  production run-status schema so your metrics/taxonomy/report code is directly
  reusable.
- `ground_truth.json` — the **true** outcome label for each recorded run
  (`success` / `failure`) plus the true failure category. Use this to:
  - validate your **verifier** (does your pixel-based judgment agree with the
    label?), and
  - validate your **failure taxonomy** (do your buckets match the true cause?).

These recorded runs do not include screenshots; they're for exercising the
aggregation/metrics/taxonomy/reporting layers against known answers. Pixel-level
verifier work happens against the live desktop in the DCV session.

Treat `ground_truth.json` as the answer key: your harness should not read it at
evaluation time — only when you (the author) check your harness's accuracy.
