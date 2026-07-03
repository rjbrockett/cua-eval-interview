# cua-eval-interview

Take-home project: build an evaluation harness that measures how reliably a
vision-based computer-use agent completes desktop tasks.

The assignment is in [PROMPT.md](PROMPT.md). This file covers setup and layout.

## What's in here

```
cua-eval-interview/
├── PROMPT.md       the assignment + rubric
├── env/            environment layer (provided)
├── agent/          agent interfaces + a baseline and a model stub (provided)
├── tasks/          task specs you'll run, plus schema.md
├── fixtures/       recorded runs with ground-truth labels (provided)
├── harness/        you build this
├── tests/          a couple of smoke tests
└── reports/        where your harness writes output
```

A few files worth knowing about:

- `env/controller.py` is a `DesktopController` with method stubs (screenshot,
  click, type, etc.). You implement these to capture and drive the DCV client
  window on your local machine with pyautogui/mss.
- `agent/scripted_agent.py` is a fixed-action baseline (no model). Useful as a
  control while building the harness.
- `agent/frontier_agent.py` is a stub for the model under test. Wiring it up is
  part of the task.
- `fixtures/` holds labeled recorded runs so you can build the metrics and
  reporting layers without the live session.

## Setup

You'll need Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # only needed if you run the live model
```

Quick check that everything imports (no DCV or API key required):

```bash
pytest
```

## Running against the real environment

We'll give you DCV credentials to a Windows session that already has the EHR
app open.

1. Connect with the Amazon DCV client on your local machine.
2. Run the harness locally (this repo, on your box).
3. Your `DesktopController` operates on the DCV client window: it screenshots
   that window and sends clicks/keystrokes into it via pyautogui. The agent
   never touches the remote machine directly — it works entirely off the pixels
   streamed into the client window.

## Things to keep in mind

- Everything crosses the DCV pixel boundary: the agent only sees the DCV client
  window as an image and acts by moving/clicking/typing into it. There's no DOM
  or accessibility bridge into the remote machine, which is why success must be
  judged from pixels. How you do that is up to you — we don't ship an OCR engine
  or a verifier, and OCR isn't the only reasonable choice.
- `fixtures/ground_truth.json` is the answer key. Use it to check whether your
  harness got things right, not as an input during evaluation.
