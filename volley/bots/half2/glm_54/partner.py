"""Partner bot for the solo (individual) squad — written by glm_54.

Role: a steady setter/defender.  Builds on my own engine (player.py core, same author) but
plays a different role: deeper defensive base, never attacks on the 2nd touch (always sets the
ball up for the spiker), passes slightly closer to the net and keeps a wider gap from the mate.
"""
from __future__ import annotations

import importlib.util
import os
from typing import Any, Dict

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("glm_player_core", os.path.join(_here, "player.py"))
_core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_core)


class PlayerBot(_core.PlayerBot):
    SERVE_POWER = 0.88
    SPIKE_POWER = 1.0
    BLOCK = True
    ATTACK_2ND = False     # setter: give the 3rd-touch combo spike to the mate
    BASE_X = 3.2           # deeper base to cover the back court
    PASS_X1 = 5.9
    PASS_X2 = 6.0
    SEP = 2.1

    def __init__(self, name: str, config: dict) -> None:
        super().__init__(name, config)

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        act = super().decide(state)
        # as a non-attacker on the 2nd touch, tag the mate that the ball is coming (msg 3)
        b = state["ball"]
        if act["action"] == "set" and b["touches_on_side"] == 1 and b["last_touch_team"] == 0:
            act["msg"] = 3
        return act
