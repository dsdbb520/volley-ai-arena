"""Team_5 predictive setter / hitter.

The two bots use the low three message bits for intent and the high five bits
for a quarter-metre Y coordinate.  All decisions use the same rotated view as
the referee: our court is x=0..8 and we attack towards +x.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import predict_ball_3d

Point = Tuple[float, float, float, float]  # time, x, y, z


def _msg(intent: int, y: float) -> int:
    return (intent & 7) | (max(0, min(31, int(round(y * 4.0)))) << 3)


def _mate_msg(value: int) -> Tuple[int, float]:
    return value & 7, ((value >> 3) & 31) / 4.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _distance(p: Dict[str, Any], x: float, y: float) -> float:
    # A little velocity look-ahead prevents two defenders from aiming at where
    # each other used to be rather than where they will be at contact.
    return math.hypot(x - p["x"] - 0.13 * p["vx"], y - p["y"] - 0.13 * p["vy"])


def _set_solution(b: Dict[str, Any], tx: float, ty: float,
                  wind: Dict[str, float]) -> Tuple[float, float, float, float]:
    """Solve a high, controllable set which descends near (tx, ty, 3.72)."""
    best = None
    # Integrate the engine's drag exactly.  A is the position response to an
    # initial velocity and B to constant acceleration over n 60 Hz frames.
    q = 0.9982
    for n in (66, 60, 72, 78, 84):
        a = q * (1.0 - q ** n) / 60.0 / (1.0 - q)
        bb = q / (1.0 - q) / 60.0 * (n / 60.0 - a)
        vx = (tx - b["x"] - bb * wind["x"]) / a
        vy = (ty - b["y"] - bb * wind["y"]) / a
        vz = (3.72 - b["z"] + 12.2 * bb) / a
        if vz < 6.0:
            continue
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if not 6.5 <= speed <= 11.35:
            continue
        score = abs(n - 66) / 60.0 + abs(speed - 9.4) * 0.025
        if best is None or score < best[0]:
            best = (score, vx, vy, vz, speed)
    if best is None:
        dx, dy = tx - b["x"], ty - b["y"]
        mag = math.sqrt(dx * dx + dy * dy + 7.8 * 7.8)
        return dx / mag, dy / mag, 7.8 / mag, 0.60
    _, vx, vy, vz, speed = best
    return vx / speed, vy / speed, vz / speed, _clamp((speed - 6.2) / 5.2, 0.35, 1.0)


def _shot_solution(b: Dict[str, Any], opps: List[Dict[str, Any]],
                   rules: Dict[str, Any], wind: Dict[str, float],
                   speed_multiplier: float) -> Tuple[float, float, float, float, float, float]:
    """Search legal, wind-compensated shots and prefer open sand.

    Unlike a fixed aim vector, this checks the actual net and gravity model.
    The returned power includes approach/apex/rally/combo multipliers.
    """
    bx, by, bz = b["x"], b["y"], b["z"]
    base = rules["spike_speed"] * max(0.55, speed_multiplier)
    spots = [(9.8, 1.0), (9.8, 7.0), (12.2, 1.1), (12.2, 6.9),
             (14.7, 1.2), (14.7, 6.8), (13.8, 4.0)]
    # Evaluate open corners first, but retain all candidates for blocked lanes.
    spots.sort(key=lambda q: min(math.hypot(q[0] - o["x"], q[1] - o["y"]) for o in opps), reverse=True)
    best = None
    for gx, gy in spots:
        openness = min(math.hypot(gx - o["x"], gy - o["y"]) for o in opps)
        for top, side in ((0.72, 0.20 if gy > by else -0.20), (0.35, 0.0)):
            for flight in (0.52, 0.62, 0.72, 0.84, 0.98, 1.14):
                # A low contact needs a longer, higher arc over the net.
                vx = (gx - bx - 0.5 * wind["x"] * flight * flight) / flight
                ay = side * rules["magnus_side"] * 0.75 + wind["y"]
                vy = (gy - by - 0.5 * ay * flight * flight) / flight
                geff = rules["gravity_ball"] + top * rules["magnus_top"] * 0.80
                vz = (0.38 - bz + 0.5 * geff * flight * flight) / flight
                required = math.sqrt(vx * vx + vy * vy + vz * vz)
                power = required / max(1.0, base)
                if required < 5.0 or power > 1.015:
                    continue
                power = _clamp(power, 0.35, 1.0)
                actual = base * power
                scale = actual / max(required, 1e-6)
                traj = predict_ball_3d(bx, by, bz, vx * scale, vy * scale, vz * scale,
                                       top, side, wind["x"], wind["y"], 105)
                if not traj:
                    continue
                legal = True
                for _, x, _, z, _, _, _ in traj:
                    if 7.48 <= x <= 8.42 and z < 2.73:
                        legal = False
                        break
                if not legal:
                    continue
                land = traj[-1]
                lx, ly = land[1], land[2]
                if not (8.25 <= lx <= 15.75 and 0.25 <= ly <= 7.75):
                    continue
                score = math.hypot(lx - gx, ly - gy) * 1.4 - openness * 0.24
                score += 0.10 * flight + (0.25 if power > 0.99 else 0.0)
                if best is None or score < best[0]:
                    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
                    best = (score, vx / mag, vy / mag, vz / mag, power, top, side)
    if best is not None:
        return best[1], best[2], best[3], best[4], best[5], best[6]

    # Safe fallback: a high deep shot is preferable to hitting the net or out.
    gx, gy = max(spots, key=lambda q: min(math.hypot(q[0] - o["x"], q[1] - o["y"]) for o in opps))
    dx, dy = gx - bx, gy - by
    flight = 1.12
    vx = (dx - 0.5 * wind["x"] * flight * flight) / flight
    vy = (dy - 0.5 * wind["y"] * flight * flight) / flight
    vz = (0.40 - bz + 0.5 * 15.0 * flight * flight) / flight
    mag = math.sqrt(vx * vx + vy * vy + vz * vz)
    return vx / mag, vy / mag, vz / mag, 0.94, 0.55, 0.0


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b, me, mate = state["ball"], state["self"], state["teammate"]
        opps, rules = state["opponents"], state["rules"]
        slot, can = state["slot"], state["can_touch"]
        wind = state["wind"]
        intent, mate_y = _mate_msg(state["teammate_msg"])

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wind["x"], wind["y"], 190)
        receive: Optional[Point] = None
        attacks: List[Point] = []
        for t, x, y, z, _, _, vz in traj:
            if receive is None and z <= 1.25 and vz <= 0.0:
                receive = (t, x, y, z)
            if 3.35 <= x <= 7.78 and -0.2 <= y <= 8.2 and 2.10 <= z <= 3.92 and vz < 3.2:
                attacks.append((t, x, y, z))
        if receive is None and traj:
            q = traj[-1]
            receive = (q[0], q[1], q[2], q[3])
        if receive is None:
            receive = (1.0, b["x"], b["y"], b["z"])
        land = traj[-1] if traj else (0.0, b["x"], b["y"], b["z"], 0, 0, 0)
        rt, rx, ry, _ = receive

        mate_cannot = (b["last_touch_team"] == 0 and b["last_touch_slot"] == mate["slot"]
                       and not b["last_touch_was_block"])
        opponent_out = (b["last_touch_team"] == 1 and
                        (land[1] < 0.0 or land[1] > 16.0 or land[2] < 0.0 or land[2] > 8.0))
        reachable_half = -1.7 <= rx <= 8.18 and -1.7 <= ry <= 9.7

        d_me = _distance(me, rx, ry)
        d_mate = _distance(mate, rx, ry)
        penalty_me = 1.5 if me["recovering"] or me["bonked"] else 0.0
        penalty_mate = 1.5 if mate["recovering"] or mate["bonked"] else 0.0
        take = (d_me + penalty_me < d_mate + penalty_mate - 0.12 or
                (abs(d_me + penalty_me - d_mate - penalty_mate) <= 0.12 and slot == 0))
        if intent == 1 and d_mate + penalty_mate < d_me + penalty_me + 0.45:
            take = False
        if mate_cannot or intent == 2:
            take = True
        if state["is_serving_team"] and b["last_touch_team"] < 0:
            take = slot == state["serving_slot"]

        # Home lanes follow current Y, not permanently the slot: this avoids
        # cross-court collisions after the serving formation swaps positions.
        home_y = 2.0 if me["y"] <= mate["y"] else 6.0
        mate_home_y = 6.0 if home_y < 4.0 else 2.0
        tx, ty = (4.2, home_y)
        role = "support"
        raw_set_y = mate_y if intent == 4 else mate["y"] + 0.35 * mate["vy"]
        set_y = _clamp(raw_set_y, 2.0, 3.0) if raw_set_y < 4.0 else _clamp(raw_set_y, 5.0, 6.0)
        set_x = 7.62
        out_intent = 0

        if not can:
            role = "clear"
            tx = 3.15 if b["x"] > 3.8 else 5.4
            ty = 6.65 if ry < 4.0 else 1.35
            out_intent = 2
        elif opponent_out and b["x"] < 9.0:
            # Never turn an opponent's out into our own touch.
            role = "avoid"
            tx, ty = 3.4, home_y
            if abs(me["y"] - b["y"]) < 1.25:
                ty = 1.0 if b["y"] > 4.0 else 7.0
        elif reachable_half and (take or mate_cannot):
            attack = self._choose_attack(attacks, me)
            direct = (attack is not None and attack[1] >= 5.35 and
                      _distance(me, attack[1], attack[2]) <= attack[0] * 6.0 + 0.75)
            if mate_cannot or direct:
                role = "finish"
                out_intent = 4
                if attack is not None:
                    tx, ty = attack[1] - 0.30, attack[2]
                else:
                    tx, ty = rx - 0.22, ry
            else:
                role = "set"
                out_intent = 3
                tx, ty = rx - 0.10, ry
        elif reachable_half:
            role = "support"
            if intent in (1, 3):
                ty = mate_y
            else:
                ty = _clamp(me["y"] + 0.20 * me["vy"], 1.1, 6.9)
            tx = 6.10 if rx < 5.0 else 3.25
            out_intent = 4 if intent in (1, 3) else 0
        elif b["x"] >= 7.7:
            tx, ty = 4.2, home_y

        # The non-receiver becomes the net blocker on an opponent attack.
        net_point = None
        for q in traj:
            if q[4] < -0.2 and q[1] <= 8.05:
                net_point = q
                break
        attack_threat = (b["last_touch_team"] != 0 and b["x"] >= 7.65 and
                         (b["vx"] < -3.0 or any(not o["on_ground"] for o in opps)))
        if (role == "support" and can and attack_threat and not opponent_out and
                (me["x"] >= mate["x"] - 0.35 or _distance(me, 7.25, b["y"]) < _distance(mate, 7.25, b["y"]))):
            role = "block"
            out_intent = 5
            tx = 7.22
            ty = _clamp(net_point[2] if net_point is not None else b["y"], 0.65, 7.35)

        tx = _clamp(tx, -1.75, 7.28)
        ty = _clamp(ty, -1.75, 9.75)
        dx, dy = tx - me["x"], ty - me["y"]
        dist = math.hypot(dx, dy)
        if dist > 1e-5:
            move_scale = min(1.0, dist * 2.75)
            mx, my = dx / dist * move_scale, dy / dist * move_scale
        else:
            mx = my = 0.0

        # Brake before two full-speed runs become a bonk.  Looking 0.20 s ahead
        # is important: at sprint speed, reacting only inside the body radius is
        # already too late even though the requested movement immediately turns.
        sx, sy = me["x"] - mate["x"], me["y"] - mate["y"]
        separation = math.hypot(sx, sy)
        rvx, rvy = me["vx"] - mate["vx"], me["vy"] - mate["vy"]
        future_sep = math.hypot(sx + 0.20 * rvx, sy + 0.20 * rvy)
        if separation < 2.25 and (future_sep < 1.32 or separation < 1.18):
            if separation > 1e-5:
                away_x, away_y = sx / separation, sy / separation
            else:
                away_x, away_y = (0.0, -1.0 if slot == 0 else 1.0)
            toward = mx * away_x + my * away_y
            if toward < 0.0:
                mx -= toward * away_x
                my -= toward * away_y
            urgency = _clamp((1.45 - future_sep) / 1.10 + (2.10 - separation) * 0.20, 0.25, 1.0)
            mx = mx * (1.0 - urgency) + away_x * urgency
            my = my * (1.0 - urgency) + away_y * urgency
            mm = math.hypot(mx, my)
            if mm > 1.0:
                mx, my = mx / mm, my / mm

        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 +
                       (b["z"] - (me["z"] + 0.74)) ** 2)
        jump = False
        action = "none"
        ax, ay, az, power, top, side = 1.0, 0.0, 0.35, 0.80, 0.45, 0.0

        attack = self._choose_attack(attacks, me)
        if role == "block":
            if me["on_ground"] and me["stamina"] >= 12.0 and dist < 1.20:
                imminent = ((net_point is not None and net_point[0] < 0.48) or
                            (b["x"] < 10.4 and any(not o["on_ground"] for o in opps)))
                jump = imminent
            if not me["on_ground"] and b["x"] < 10.9:
                action = "block"
        elif role in ("set", "finish") and can:
            need_speed = d_me / max(0.08, rt)
            if (me["on_ground"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 28.0 and
                    rt < 0.43 and d_me > 1.20 and need_speed > 5.9):
                action = "dive"
                mx, my = (rx - me["x"]) / max(d_me, 1e-5), (ry - me["y"]) / max(d_me, 1e-5)
            elif role == "finish" and me["on_ground"] and attack is not None:
                jump = (attack[0] <= 0.43 and dist < 1.30 and me["stamina"] >= 12.0)

        if can and role != "block" and b["x"] < 8.12 and me["hit_cd"] <= 0.0:
            if not me["on_ground"] and d3 <= 1.52 and b["touches_on_side"] < rules["max_touches"]:
                approach = math.hypot(me["vx"], me["vy"]) / rules["move_speed"]
                momentum = 0.78 + 0.28 * _clamp(approach, 0.0, 1.0)
                apex = max(0.0, abs(me["vz"]) - 2.3) / 6.0
                timing = _clamp(1.0 - apex * 0.24 - max(0.0, 1.0 - me["z"]) * 0.22, 0.72, 1.0)
                mult = state["rally_speed_mult"] * momentum * timing
                if b["last_touch_team"] == 0 and b["last_touch_slot"] != slot:
                    mult *= rules["combo_spike_mult"]
                ax, ay, az, power, top, side = _shot_solution(b, opps, rules, wind, mult)
                action = "spike"
            elif (action != "dive" and (me["on_ground"] or me["diving"]) and d3 <= 2.35 and
                  (role == "set" or (role == "finish" and (attack is None or me["stamina"] < 12.0))) and
                  b["touches_on_side"] < rules["max_touches"]):
                # Keep requesting set while approaching.  Otherwise the next
                # decision can switch to none and the smaller natural-dig radius
                # touches the ball before our precise set on the following frame.
                ax, ay, az, power = _set_solution(b, set_x, set_y, wind)
                top, side = 0.0, 0.0
                action = "set"
                out_intent = 3

        return {
            "move_x": mx, "move_y": my, "jump": jump, "action": action,
            "aim_x": ax, "aim_y": ay, "aim_z": az, "power": power,
            "spin_top": top, "spin_side": side, "msg": _msg(out_intent, ty if out_intent != 3 else set_y),
        }

    @staticmethod
    def _choose_attack(attacks: List[Point], me: Dict[str, Any]) -> Optional[Point]:
        best = None
        for p in attacks:
            t, x, y, z = p
            travel = _distance(me, x - 0.28, y)
            if travel > t * 6.0 + 0.95:
                continue
            score = t + 0.12 * abs(z - 3.25) + (0.22 if z < 2.45 else 0.0)
            if best is None or score < best[0]:
                best = (score, p)
        return best[1] if best is not None else None
