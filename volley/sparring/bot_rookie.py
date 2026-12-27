"""Tier 1 Single-Player Bot: Rookie Chaser (菜鸟单人版) - ignores teammate & msg, often double-hits or bonks!"""
from __future__ import annotations

import math
from typing import Any, Dict


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        slot = state["slot"]

        # Only barely respects can_touch; blindly chases ball on our half -> frequent bonks!
        if b["x"] < 9.2 and state["can_touch"]:
            tx = max(-0.4, min(7.3, b["x"] - 0.1))
            ty = max(0.3, min(7.7, b["y"]))
        else:
            tx = 3.2 if slot == 0 else 5.2
            ty = 2.6 if slot == 0 else 5.4

        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        mx = (dx / d) * min(1.0, d * 2.2) if d > 1e-4 else 0.0
        my = (dy / d) * min(1.0, d * 2.2) if d > 1e-4 else 0.0
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 + (b["z"] - (me["z"] + 0.74)) ** 2)
        jmp = state["can_touch"] and b["x"] < 8.3 and d3 < 2.2 and b["z"] > 1.5 and b["vz"] < 2.0

        return {
            "move_x": mx, "move_y": my, "jump": jmp, "action": "none",
            "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.35,
            "power": 0.85, "spin_top": 0.0, "spin_side": 0.0, "msg": 0,
        }
