# Task spec schema

A task spec is a small, declarative YAML file describing *what* should be
accomplished and *how to know it worked* -- but **not** how to verify it. The
verification method is yours to design (see PROMPT.md).

This is intentionally a thin, neutral subset: there is no execution engine or
DSL to learn. You consume these specs in your harness however you like.

## Fields

| field | type | required | meaning |
|---|---|---|---|
| `id` | string | yes | stable identifier for the task |
| `goal` | string | yes | natural-language objective handed to the agent |
| `inputs` | map | no | parameters (e.g. the patient to search for) |
| `max_steps` | int | yes | hard cap on agent actions before the run is a timeout |
| `reset_seed` | string | no | scenario seed for deterministic resets across runs |
| `expected_outcome` | map | yes | how the end state is described; see below |

### `expected_outcome`

| field | type | meaning |
|---|---|---|
| `description` | string | human description of the success end-state |
| `observable_text_hints` | list[string] | text you'd *expect* to see on screen on success. **Hints only** -- you are free to verify via OCR, a VLM judge, template matching, pixel diff, or anything else. You may ignore these entirely. |
| `failure_hints` | list[string] | optional text associated with known failure screens |

> The hints exist so a verifier *can* be simple if you want, but choosing and
> justifying the verification strategy is the point of the exercise. Do not
> assume OCR is required.

## Example

```yaml
id: find_patient_demographics
goal: "Open the demographics view for patient Doe, Jane."
inputs:
  patient_query: "Doe, Jane"
max_steps: 25
reset_seed: demographics_default
expected_outcome:
  description: "The demographics panel is open showing the patient's identity."
  observable_text_hints: ["Patient Information", "Doe, Jane"]
  failure_hints: ["No matching patients found"]
```
