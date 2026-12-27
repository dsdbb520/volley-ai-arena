"""Tier 2 Single-Player Bot: Split-Lane Defender (左右分工单人版) - respects can_touch & lane split."""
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
        mate = state["teammate"]
        rules = state["rules"]
        slot = state["slot"]
        can_touch = state["can_touch"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 170)
        lx, ly, lt = b["x"], b["y"], 1.0
        for t, x, y, z, _, _, vz in traj:
            if z <= 1.25 and vz <= 0:
                lx, ly, lt = x, y, t
                break

        in_half = (-0.6 <= lx <= 8.2) and (-0.6 <= ly <= 8.6)
        my_lane = (ly < 4.0) if slot == 0 else (ly >= 4.0)
        mate_cannot = (b["last_touch_team"] == 0 and b["last_touch_slot"] == mate["slot"] and not b["last_touch_was_block"])
        should_go = in_half and can_touch and (my_lane or mate_cannot)

        if should_go:
            tx = max(0.3, min(7.2, lx - 0.2))
            ty = max(0.3, min(7.7, ly))
            msg = 1  # Claiming ball
        elif not can_touch:
            # Step clear so we NEVER commit an accidental double-hit fault!
            tx = 2.2 if slot == 0 else 5.8
            ty = 1.6 if ly > 4.0 else 6.4
            msg = 2  # Backed off after my touch
        else:
            tx = 3.2 if slot == 0 else 5.2
            ty = 2.2 if slot == 0 else 5.8
            msg = 0

        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        mx = (dx / d) * min(1.0, d * 2.5) if d > 1e-4 else 0.0
        my = (dy / d) * min(1.0, d * 2.5) if d > 1e-4 else 0.0
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 + (b["z"] - (me["z"] + 0.74)) ** 2)

        jmp = should_go and d < 0.85 and lt < 0.38 and b["z"] > 1.65
        act = "none"
        ax, ay, az, pwr = 1.0, 0.0, 0.35, 0.78
        if can_touch and not me["on_ground"] and d3 <= rules["spike_reach"] and b["x"] < 8.1 and me["hit_cd"] <= 0.0:
            act = "spike"
            ax, ay, az = 12.2 - b["x"], 4.0 - b["y"], 4.4
            pwr = 0.78

        return {
            "move_x": mx, "move_y": my, "jump": jmp, "action": act,
            "aim_x": ax, "aim_y": ay, "aim_z": az, "power": pwr,
            "spin_top": 0.3, "spin_side": 0.0, "msg": msg,
        }
