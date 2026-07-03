"""Real, verified ScriptedAgent scripts for live tasks -- as opposed to
agent/scripted_agent.py's own docstring, which is careful to say a script
should be *matched to the task*. These are that match, for the specific
live tasks this project has actually scouted against the real PF sandbox.

Every coordinate below was confirmed against real screenshots (search box,
autocomplete suggestion, name link in the filtered results row) during the
live calibration session -- not guessed. Region assumed:
DesktopController(region=(0, 126, 1710, 941)), with the local Chrome window
fullscreen. If that window's fullscreen state or size ever changes, these
coordinates need to be re-verified before trusting them again -- this
project's own history is a good demonstration of exactly how silently that
kind of drift breaks a run (see DESIGN.md).
"""

from __future__ import annotations

from env.actions import Click, Done, TypeText, Wait

# For tasks/live/open_patient_chart_live.yaml
OPEN_XENA_WARS_CHART = [
    Click(x=600, y=129),  # search box
    Wait(seconds=0.5),
    TypeText(text="Wars, Xena"),
    Wait(seconds=1.0),
    Click(x=620, y=156),  # "Name: Wars, Xena" autocomplete suggestion -> filters list
    Wait(seconds=1.0),
    Click(x=292, y=196),  # "Xena" name link in the filtered row -> opens chart
    Wait(seconds=1.5),
    Done(success=True, note="Navigated to Xena Wars's chart summary."),
]
