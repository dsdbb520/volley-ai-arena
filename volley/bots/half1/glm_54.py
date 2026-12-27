"""Starter single-player template for AI 3D 2v2 Cooperative Volleyball."""
from __future__ import annotations

import math
from typing import Any, Dict

from engine.sim import predict_ball_3d


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        slot = state["slot"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        can_touch = state["can_touch"]

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 150)
        lx, ly, lt = b["x"], b["y"], 1.0
        for t, x, y, z, _, _, vz in traj:
            if z <= 1.25 and vz <= 0:
                lx, ly, lt = x, y, t
                break

        if not can_touch:
            # Back off immediately after touching so we never commit a double-hit fault!
            tx, ty = (2.4 if b["x"] > 4.0 else 5.8), (6.2 if ly < 4.0 else 1.8)
            msg = 2
        elif -0.5 <= lx <= 8.2 and ((ly < 4.0 and slot == 0) or (ly >= 4.0 and slot == 1)):
            tx, ty = max(0.4, min(7.2, lx - 0.2)), max(0.3, min(7.7, ly))
            msg = 1
        else:
            tx, ty = (3.0 if slot == 0 else 5.6), (2.2 if slot == 0 else 5.8)
            msg = 0

        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        mx = (dx / d) * min(1.0, d * 2.4) if d > 1e-4 else 0.0
        my = (dy / d) * min(1.0, d * 2.4) if d > 1e-4 else 0.0
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 + (b["z"] - (me["z"] + 0.74)) ** 2)

        jmp = can_touch and b["x"] < 8.1 and d < 0.9 and lt < 0.36 and b["z"] > 1.6
        act = "spike" if (can_touch and not me["on_ground"] and d3 <= state["rules"]["spike_reach"] and b["x"] < 8.0) else "none"
        return {
            "move_x": mx, "move_y": my, "jump": jmp, "action": act,
            "aim_x": 12.2 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 4.2,
            "power": 0.78, "spin_top": 0.35, "spin_side": 0.0, "msg": msg,
        }
