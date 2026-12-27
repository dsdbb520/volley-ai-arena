"""Tier 3 Single-Player Bot: 3D Net Spiker & Blocker (重扣拦网单人版) - wind-compensated spikes, blocks & 1-byte msg."""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from engine.sim import predict_ball_3d


def _solve_shot(
    bx: float, by: float, bz: float, tx: float, ty: float,
    base_spd: float, spin_top: float, wind_x: float, wind_y: float, rules: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    dx = max(0.8, tx - bx)
    dy = ty - by
    dist_xy = math.hypot(dx, dy)
    g_eff = rules["gravity_ball"] + max(0.0, spin_top) * rules["magnus_top"] * 0.85
    t_flight = max(0.60, min(1.32, dist_xy / max(7.5, base_spd * 0.82)))
    vx = (dx - 0.5 * wind_x * t_flight * t_flight) / t_flight
    vy = (dy - 0.5 * wind_y * t_flight * t_flight) / t_flight
    vz = (0.38 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight

    t_net = (rules["net_x"] - bx) / max(0.8, vx)
    if 0.0 < t_net < t_flight:
        z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
        if z_net < 3.12:
            t_flight = min(1.52, t_flight * 1.18)
            vx = (dx - 0.5 * wind_x * t_flight * t_flight) / t_flight
            vy = (dy - 0.5 * wind_y * t_flight * t_flight) / t_flight
            vz = (0.38 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight
            t_net = (rules["net_x"] - bx) / max(0.8, vx)
            z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
            if z_net < 3.08:
                vz += (3.12 - z_net) / max(0.15, t_net)

    spd = math.sqrt(vx * vx + vy * vy + vz * vz)
    pwr = max(0.45, min(1.0, spd / max(1.0, base_spd)))
    return vx / max(1e-5, spd), vy / max(1e-5, spd), vz / max(1e-5, spd), pwr


class PlayerBot:
    """1-byte MSG protocol: 1=claiming ball, 2=setting to net, 3=blocking net."""

    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        rules = state["rules"]
        slot = state["slot"]
        can_touch = state["can_touch"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        mate_msg = state["teammate_msg"]

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 180)
        land_pt: Optional[Tuple[float, float, float]] = None
        spike_pt: Optional[Tuple[float, float, float, float]] = None
        for t, x, y, z, _, _, vz in traj:
            if spike_pt is None and 3.6 <= x <= 7.4 and 0.4 <= y <= 7.6 and 2.15 <= z <= 3.7 and vz < 3.0:
                spike_pt = (t, x, y, z)
            if land_pt is None and z <= 1.25 and vz <= 0:
                land_pt = (t, x, y)
                break
        if land_pt is None and traj:
            land_pt = (traj[-1][0], traj[-1][1], traj[-1][2])

        ball_in = land_pt is not None and (-0.25 <= land_pt[1] <= 8.15) and (-0.25 <= land_pt[2] <= 8.25)
        mate_cannot = (b["last_touch_team"] == 0 and b["last_touch_slot"] == mate["slot"] and not b["last_touch_was_block"])

        tx, ty = (2.6, 2.4) if slot == 0 else (6.6, 5.4)
        chasing = False
        want_spike = False
        want_block = False
        my_msg = 0

        if not can_touch:
            # Strictly clear away from ball to prevent double-hit fault!
            lx = land_pt[1] if land_pt else b["x"]
            ly = land_pt[2] if land_pt else b["y"]
            tx = 2.4 if lx > 4.2 else 6.2
            ty = 6.4 if ly < 4.0 else 1.6
            my_msg = 2
        elif ball_in and land_pt is not None:
            lt, lx, ly = land_pt
            d_me = math.hypot(me["x"] - lx, me["y"] - ly)
            d_mate = math.hypot(mate["x"] - lx, mate["y"] - ly)
            i_am_closer = (d_me < d_mate - 0.15) or (abs(d_me - d_mate) <= 0.15 and slot == 0)
            if mate_cannot or (i_am_closer and mate_msg != 1):
                chasing = True
                my_msg = 1
                if spike_pt is not None and spike_pt[1] >= 4.4 and math.hypot(me["x"] - spike_pt[1], me["y"] - spike_pt[2]) <= spike_pt[0] * 6.0 + 0.9:
                    want_spike = True
                    tx = max(0.5, min(7.25, spike_pt[1] - 0.25))
                    ty = max(0.4, min(7.6, spike_pt[2]))
                else:
                    tx = max(-0.5, min(7.25, lx - 0.2))
                    ty = max(-0.5, min(8.5, ly))
            else:
                # Support opposite side of court
                tx = 6.3 if lx < 4.5 else 2.6
                ty = 6.0 if ly < 4.0 else 2.0
        elif b["x"] >= 7.8:
            attacker = min(opps, key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"]))
            # Closer player to the net blocks; partner covers open cross-court diagonal!
            am_blocker = (me["x"] > mate["x"] + 0.1) or (abs(me["x"] - mate["x"]) <= 0.1 and slot == 1)
            if am_blocker and mate_msg != 3:
                tx, ty = 7.25, max(1.0, min(7.0, attacker["y"]))
                my_msg = 3
                if attacker["x"] < 11.2 and (not attacker["on_ground"] or b["z"] > 2.2) and abs(me["y"] - b["y"]) < 1.3 and b["x"] < 10.6:
                    want_block = True
            else:
                tx, ty = 2.6, (6.2 if attacker["y"] < 4.0 else 1.8)

        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        mx = (dx / d) * min(1.0, d * 2.8) if d > 1e-4 else 0.0
        my = (dy / d) * min(1.0, d * 2.8) if d > 1e-4 else 0.0
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 + (b["z"] - (me["z"] + 0.74)) ** 2)

        jmp = False
        act = "none"
        ax, ay, az, pwr, st, ss = 1.0, 0.0, 0.2, 0.85, 0.75, 0.0

        if want_block:
            if me["on_ground"] and me["stamina"] > 30 and d < 0.9:
                jmp = True
            if not me["on_ground"]:
                act = "block"
        elif chasing and land_pt is not None:
            lt, lx, ly = land_pt
            need_spd = math.hypot(lx - me["x"], ly - me["y"]) / max(0.08, lt)
            if me["on_ground"] and me["dive_cd"] <= 0.0 and me["stamina"] > 28 and lt < 0.44 and need_spd > 6.5 and math.hypot(lx - me["x"], ly - me["y"]) > 1.3:
                act = "dive"
                dm = max(1e-4, math.hypot(lx - me["x"], ly - me["y"]))
                mx, my = (lx - me["x"]) / dm, (ly - me["y"]) / dm
            elif want_spike and spike_pt is not None:
                if me["on_ground"] and spike_pt[0] <= 0.40 and d < 1.1:
                    jmp = True
            elif me["on_ground"] and lt <= 0.36 and d < 0.85 and b["z"] > 1.65:
                jmp = True

        if can_touch and not me["on_ground"] and act != "block" and d3 <= rules["spike_reach"] and b["x"] < 8.1 and me["hit_cd"] <= 0.0:
            corners = [(9.8, 1.3), (9.8, 6.7), (14.5, 1.3), (14.5, 6.7), (12.8, 4.0)]
            tc = max(corners, key=lambda c: min(math.hypot(c[0] - o["x"], c[1] - o["y"]) for o in opps))
            is_combo = (b["last_touch_team"] == 0) and (b["last_touch_slot"] != slot)
            eff_spd = rules["spike_speed"] * state["rally_speed_mult"] * (rules["combo_spike_mult"] if is_combo else 1.0)
            st = 0.85
            ss = 0.35 if tc[1] > 4.0 else -0.35
            ax, ay, az, pwr = _solve_shot(b["x"], b["y"], b["z"], tc[0], tc[1], eff_spd, st, wx, wy, rules)
            act = "spike"

        return {
            "move_x": mx, "move_y": my, "jump": jmp, "action": act,
            "aim_x": ax, "aim_y": ay, "aim_z": az, "power": pwr,
            "spin_top": st, "spin_side": ss, "msg": my_msg,
        }
