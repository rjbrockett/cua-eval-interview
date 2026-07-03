"""Env layer: the world the agent acts in.

- actions.py      -> the vocabulary of things an agent can do
- observation.py   -> what the agent sees after each step
- controller.py     -> the actuator that turns actions into real input on a
                       live desktop/DCV session and captures screenshots

Reconstructed from usage across agent/, tests/test_env_smoke.py, and the
recorded traces in fixtures/runs/*.json (per interviewer guidance: this
package is the candidate's to build).
"""

from env.actions import Action, Click, Done, Press, Scroll, TypeText, Wait
from env.observation import Observation

__all__ = [
    "Action",
    "Click",
    "Done",
    "Press",
    "Scroll",
    "TypeText",
    "Wait",
    "Observation",
]
