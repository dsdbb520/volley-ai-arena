"""Tier 4 Single-Player Bot: 3D Pro Combo Setter/Spiker (3D 暗号配合单人版) - true 1-byte MSG protocol!

1-byte MSG protocol (0..255):
- bits 0..1: intent (0=idle, 1=claiming/setting, 2=spiking/finishing, 3=net-blocking)
- bits 2..4: target set lane Y quantized into 0..7 (meters 0.5..7.5)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import predict_ball_3d


def _encode_msg(intent: int, target_y: float) -> int:
    q = max(0, min(7, int(round(target_y - 0.5))))
    return (intent & 3) | ((q & 7) << 2)


def _decode_msg(msg: int) -> Tuple[int, float]:
    return (msg & 3), ((msg >> 2) & 7) + 0.5


def _choose_smart_target(bx: float, by: float, opps: List[Dict[str, Any]]) -> Tuple[float, float, float, float]:
    blocker = min(opps, key=lambda o: o["x"])
    defender = max(opps, key=lambda o: o["x"])
    blocker_at_net = blocker["x"] < 10.2 and abs(blocker["y"] - by) < 1.8

    if blocker_at_net:
        cross_y = 6.7 if by < 4.0 else 1.3
        if defender["x"] < 12.2:
            return 14.6, cross_y, -0.65, (0.45 if cross_y > 4.0 else -0.45)
        return 11.2, cross_y, 0.90, (0.65 if cross_y > 4.0 else -0.65)

    spots = [(9.7, 1.4), (9.7, 6.6), (12.4, 1.3), (12.4, 6.7), (14.6, 1.4), (14.6, 6.6)]
    tx, ty = max(spots, key=lambda s: min(math.hypot(s[0] - o["x"], s[1] - o["y"]) for o in opps))
    return tx, ty, (0.85 if tx > 11.5 else 0.55), (0.45 if ty > by else -0.45)


def _solve_shot(
    bx: float, by: float, bz: float, tx: float, ty: float,
    base_spd: float, spin_top: float, spin_side: float, wind_x: float, wind_y: float, rules: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    dx = max(0.8, tx - bx)
    dy = ty - by
    dist_xy = math.hypot(dx, dy)
    g_eff = max(6.5, rules["gravity_ball"] + spin_top * rules["magnus_top"] * 0.80)
    t_flight = max(0.58, min(1.36, dist_xy / max(7.2, base_spd * (0.86 if spin_top > 0 else 0.72))))
    ay_est = spin_side * rules["magnus_side"] * 0.75 + wind_y
    vx = (dx - 0.5 * wind_x * t_flight * t_flight) / t_flight
    vy = (dy - 0.5 * ay_est * t_flight * t_flight) / t_flight
    vz = (0.38 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight

    t_net = (rules["net_x"] - bx) / max(0.8, vx)
    if 0.0 < t_net < t_flight:
        z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
        if z_net < 3.12:
            t_flight = min(1.55, t_flight * 1.18)
            vx = (dx - 0.5 * wind_x * t_flight * t_flight) / t_flight
            vy = (dy - 0.5 * ay_est * t_flight * t_flight) / t_flight
            vz = (0.38 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight
            t_net = (rules["net_x"] - bx) / max(0.8, vx)
            z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
            if z_net < 3.08:
                vz += (3.12 - z_net) / max(0.15, t_net)

    spd = math.sqrt(vx * vx + vy * vy + vz * vz)
    pwr = max(0.45, min(1.0, spd / max(1.0, base_spd)))
    return vx / max(1e-5, spd), vy / max(1e-5, spd), vz / max(1e-5, spd), pwr


class PlayerBot:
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
        mate_intent, mate_set_y = _decode_msg(state["teammate_msg"])

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 190)
        land_pt: Optional[Tuple[float, float, float]] = None
        spike_pt: Optional[Tuple[float, float, float, float]] = None
        for t, x, y, z, _, _, vz in traj:
            if spike_pt is None and 3.8 <= x <= 7.45 and 0.4 <= y <= 7.6 and 2.15 <= z <= 3.75 and vz < 2.8:
                spike_pt = (t, x, y, z)
            if land_pt is None and z <= 1.25 and vz <= 0:
                land_pt = (t, x, y)
                break
        if land_pt is None and traj:
            land_pt = (traj[-1][0], traj[-1][1], traj[-1][2])

        touches = b["touches_on_side"]
        ball_in = land_pt is not None and (-0.25 <= land_pt[1] <= 8.15) and (-0.25 <= land_pt[2] <= 8.25)
        mate_cannot = (b["last_touch_team"] == 0 and b["last_touch_slot"] == mate["slot"] and not b["last_touch_was_block"])

        tx, ty = (2.6, 2.2) if slot == 0 else (6.5, 5.6)
        role = "support"   # set | finish | block | support | clear
        set_dest = (6.3, 4.0)
        my_msg = _encode_msg(0, 4.0)

        if not can_touch:
            # Clear away cleanly so we never commit double-hit fault!
            role = "clear"
            ly = land_pt[2] if land_pt else b["y"]
            tx = 2.4 if b["x"] > 4.2 else 6.0
            ty = 6.5 if ly < 4.0 else 1.5
            my_msg = _encode_msg(0, 4.0)
        elif ball_in and land_pt is not None:
            lt, lx, ly = land_pt
            if mate_cannot and touches < 3:
                # Teammate just set/passed -> I MUST finish with a 🔥 Combo Spike!
                role = "finish"
                if spike_pt is not None:
                    tx = max(0.9, min(7.25, spike_pt[1] - 0.30))
                    ty = max(0.5, min(7.5, spike_pt[2]))
                else:
                    tx = max(0.5, min(7.25, lx - 0.25))
                    ty = max(0.5, min(7.5, ly))
                my_msg = _encode_msg(2, ty)
            else:
                # Touch 0: closer player sets to the other player near the net!
                d_me = math.hypot(me["x"] - lx, me["y"] - ly)
                d_mate = math.hypot(mate["x"] - lx, mate["y"] - ly)
                i_take = (d_me < d_mate - 0.15) or (abs(d_me - d_mate) <= 0.15 and slot == 0)
                if i_take and mate_intent != 1:
                    if spike_pt is not None and spike_pt[1] >= 5.7 and math.hypot(me["x"] - spike_pt[1], me["y"] - spike_pt[2]) < spike_pt[0] * 5.8:
                        role = "finish"
                        tx = max(4.2, min(7.25, spike_pt[1] - 0.28))
                        ty = max(0.5, min(7.5, spike_pt[2]))
                        my_msg = _encode_msg(2, ty)
                    else:
                        role = "set"
                        tx = max(-0.5, min(7.2, lx - 0.15))
                        ty = max(-0.5, min(8.5, ly))
                        # Tell teammate via 1-byte MSG which lane (2.4 or 5.6) to run to for the Combo Spike!
                        target_set_y = 5.6 if ly < 4.0 else 2.4
                        set_dest = (6.2, target_set_y)
                        my_msg = _encode_msg(1, target_set_y)
                else:
                    # Teammate is setting! Read their 1-byte MSG target lane and position for run-up!
                    role = "support"
                    want_y = mate_set_y if mate_intent == 1 else (5.6 if ly < 4.0 else 2.4)
                    tx, ty = 5.6, want_y
                    my_msg = _encode_msg(2, want_y)
        elif b["x"] >= 7.8:
            attacker = min(opps, key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"]))
            am_blocker = (me["x"] > mate["x"] + 0.1) or (abs(me["x"] - mate["x"]) <= 0.1 and slot == 1)
            if am_blocker and mate_intent != 3:
                tx, ty = 7.28, max(0.9, min(7.1, attacker["y"]))
                my_msg = _encode_msg(3, ty)
                if attacker["x"] < 11.4 and (not attacker["on_ground"] or b["z"] > 2.1) and abs(me["y"] - b["y"]) < 1.35 and b["x"] < 10.8:
                    role = "block"
            else:
                tx, ty = 2.4, (6.3 if attacker["y"] < 4.0 else 1.7)
                my_msg = _encode_msg(0, ty)

        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        mx = (dx / d) * min(1.0, d * 2.9) if d > 1e-4 else 0.0
        my = (dy / d) * min(1.0, d * 2.9) if d > 1e-4 else 0.0
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 + (b["z"] - (me["z"] + 0.74)) ** 2)

        jmp = False
        act = "none"
        ax, ay, az, pwr, st, ss = 1.0, 0.0, 0.25, 0.85, 0.0, 0.0

        if role == "block":
            if me["on_ground"] and me["stamina"] > 28 and d < 0.95:
                jmp = True
            if not me["on_ground"]:
                act = "block"
        elif role in ("set", "finish") and land_pt is not None:
            lt, lx, ly = land_pt
            need_spd = math.hypot(lx - me["x"], ly - me["y"]) / max(0.08, lt)
            if me["on_ground"] and me["dive_cd"] <= 0.0 and me["stamina"] > 26 and lt < 0.45 and need_spd > 6.4 and math.hypot(lx - me["x"], ly - me["y"]) > 1.25:
                act = "dive"
                dm = max(1e-4, math.hypot(lx - me["x"], ly - me["y"]))
                mx, my = (lx - me["x"]) / dm, (ly - me["y"]) / dm
            elif role == "finish" and spike_pt is not None:
                if me["on_ground"] and spike_pt[0] <= 0.42 and d < 1.25:
                    jmp = True
            elif role == "finish" and me["on_ground"] and lt <= 0.36 and d < 0.9 and b["z"] > 1.65:
                jmp = True

        if can_touch and role == "set" and d3 <= rules["spike_reach"] and b["x"] < 8.1 and me["hit_cd"] <= 0.0 and touches == 0:
            act = "set"
            sx = set_dest[0] - b["x"] - 0.5 * wx * 0.85
            sy = set_dest[1] - b["y"] - 0.5 * wy * 0.85
            sz = 7.8
            sm = math.sqrt(sx * sx + sy * sy + sz * sz)
            ax, ay, az = sx / sm, sy / sm, sz / sm
            pwr = 0.56
        elif can_touch and not me["on_ground"] and act != "block" and d3 <= rules["spike_reach"] and b["x"] < 8.1 and me["hit_cd"] <= 0.0:
            is_combo = (b["last_touch_team"] == 0) and (b["last_touch_slot"] != slot)
            eff_spd = rules["spike_speed"] * state["rally_speed_mult"] * (rules["combo_spike_mult"] if is_combo else 1.0)
            gx, gy, st, ss = _choose_smart_target(b["x"], b["y"], opps)
            ax, ay, az, pwr = _solve_shot(b["x"], b["y"], b["z"], gx, gy, eff_spd, st, ss, wx, wy, rules)
            act = "spike"

        return {
            "move_x": mx, "move_y": my, "jump": jmp, "action": act,
            "aim_x": ax, "aim_y": ay, "aim_z": az, "power": pwr,
            "spin_top": st, "spin_side": ss, "msg": my_msg,
        }
