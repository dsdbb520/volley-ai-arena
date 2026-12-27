"""Team_5 predictive setter / hitter.

The two bots use the low three message bits for intent and the high five bits
for a quarter-metre Y coordinate.  All decisions use the same rotated view as
the referee: our court is x=0..8 and we attack towards +x.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_AIR_DRAG, predict_ball_3d, step_ball_3d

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
        self.paired = False
        self.individual = IndividualBot(name + "_individual", config)

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if state["step"] == 1:
            self.paired = (state["teammate_msg"] & 7) == 7
        if self.paired:
            return self.individual.decide(state)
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


# Individual-event strategy, activated only by the partner handshake.
Contact = Tuple[float, float, float, float]  # release time, x, y, z


def bound(v: float, low: float, high: float) -> float:
    return low if v < low else high if v > high else v


def encode(kind: int, y: float) -> int:
    return (kind & 7) | (int(bound(round(y * 4.0), 0, 31)) << 3)


def gap(p: Dict[str, Any], x: float, y: float) -> float:
    return math.hypot(x - p["x"] - 0.11 * p["vx"],
                      y - p["y"] - 0.11 * p["vy"])


def response(frames: int) -> Tuple[float, float]:
    """Drag-integrated initial-velocity and acceleration responses."""
    q = BALL_AIR_DRAG
    velocity = q * (1.0 - q ** frames) / (60.0 * (1.0 - q))
    acceleration = q * (frames / 60.0 - velocity) / (60.0 * (1.0 - q))
    return velocity, acceleration


DRAG_TABLE = [response(i) for i in range(161)]


def steer(p: Dict[str, Any], x: float, y: float, urgent: bool = False) -> Tuple[float, float]:
    dx, dy = x - p["x"], y - p["y"]
    if not urgent:
        dx -= 0.095 * p["vx"]
        dy -= 0.095 * p["vy"]
    d = math.hypot(dx, dy)
    if d < 0.001:
        return 0.0, 0.0
    cap = 1.0 if urgent or d > 2.1 else 0.70
    gain = 2.30 if urgent else 1.15
    scale = min(cap / d, gain)
    return dx * scale, dy * scale


def below(path: List[Tuple[float, ...]], height: float) -> Contact:
    for p in path:
        if p[3] <= height and p[6] < 0.0:
            return (p[0], p[1], p[2], p[3])
    p = path[-1]
    return (p[0], p[1], p[2], p[3])


def claim_cost(p: Dict[str, Any], x: float, y: float) -> float:
    handicap = 1.50 if p["recovering"] or p["bonked"] else 0.0
    # Claims use the observed landing point without velocity look-ahead; the
    # steering controller already compensates for the receiver's inertia.
    return math.hypot(x - p["x"], y - p["y"]) + handicap + 0.12 * p["slot"]


def next_contact(p: Dict[str, Any], path: List[Tuple[float, ...]],
                 movement: Tuple[float, float], wants_jump: bool):
    """Predict the first reachable ball tick under this exact movement input."""
    x, y, z = p["x"], p["y"], p["z"]
    vx, vy, vz = p["vx"], p["vy"], p["vz"]
    stamina = p["stamina"]
    for tick, point in enumerate(path[:4]):
        if p["diving"]:
            vx *= 0.95
            vy *= 0.95
        elif not p["bonked"]:
            top_speed = 6.3 * (0.70 + 0.003 * stamina)
            ax = top_speed * movement[0] - vx
            ay = top_speed * movement[1] - vy
            scale = min(1.0, (25.0 / 60.0) / max(0.001, math.hypot(ax, ay)))
            vx += ax * scale
            vy += ay * scale
            if z <= 0.02:
                drain = -11.0 if math.hypot(*movement) > 0.72 else 28.0
                stamina = bound(stamina + drain / 60.0, 0.0, 100.0)
                if wants_jump and stamina >= 10.0:
                    vz = 9.4 * (0.80 + 0.002 * stamina)
                    stamina = max(0.0, stamina - 16.0)
        vz -= 0.4
        x = min(7.3, x + vx / 60.0)
        y += vy / 60.0
        z = max(0.0, z + vz / 60.0)
        if z <= 0.0:
            vz = max(0.0, vz)
        if point[0] + 0.004 < p["hit_cd"]:
            continue
        squared = ((x - point[1]) ** 2 + (y - point[2]) ** 2 +
                   (z + 0.74 - point[3]) ** 2)
        if squared <= 1.38 ** 2:
            hit = (point[0], point[1], point[2], point[3])
            return hit, z, vz, math.hypot(vx, vy)
    return None


def pass_ball(hit: Contact, target: Tuple[float, float, float],
              wind: Dict[str, float]) -> Dict[str, float]:
    """Choose a controllable set, aligned to the receiver's next decision."""
    tx, ty, tz = target
    _, x, y, z = hit
    first = 88 - (round(hit[0] * 60.0) - 1) % 4
    vx = vy = vz = 0.0
    speed = 11.2
    for frames in range(first, 47, -4):
        a, c = DRAG_TABLE[frames]
        vx = (tx - x - c * wind["x"]) / a
        vy = (ty - y - c * wind["y"]) / a
        vz = max(6.0, (tz - z + 12.2 * c) / a)
        speed = math.sqrt(vx * vx + vy * vy + vz * vz)
        if speed < 11.38:
            break
    if speed > 11.35 or speed < 6.4:
        dx, dy, dz = tx - x, ty - y, 8.8
        norm = math.sqrt(dx * dx + dy * dy + dz * dz)
        vx, vy, vz = (dx * 11.1 / norm, dy * 11.1 / norm, dz * 11.1 / norm)
        speed = 11.1
    return {"action": "set", "aim_x": vx, "aim_y": vy, "aim_z": vz,
            "power": bound((speed - 6.2) / 5.2, 0.35, 1.0)}


def defender_zones(opponents: List[Dict[str, Any]], release: float):
    """Conservative running/diving reach envelopes at each future ball tick."""
    delay = 4 - round(release * 60.0)
    zones = [[] for _ in range(86)]
    for p in opponents:
        grounded = p["on_ground"] and not p["recovering"]
        dive_ready = grounded and not p["diving"] and p["dive_cd"] <= 0.05 and p["stamina"] > 16.0
        for i in range(1, len(zones)):
            ticks = max(0, i - delay)
            t = ticks / 60.0
            elapsed = release + i / 60.0
            inertia = min(0.20, elapsed)
            px = p["x"] + p["vx"] * inertia
            py = p["y"] + p["vy"] * inertia
            height = max(0.0, p["z"] + p["vz"] * elapsed - 12.0 * elapsed * elapsed)
            if grounded:
                height = min(1.75, 9.4 * t - 12.0 * t * t) if t < 0.39 else 1.75
            if t < 0.25:
                run = 12.5 * t * (t + 1.0 / 60.0)
            else:
                run = 6.2 * (t - 0.116)
            if p["recovering"] or p["bonked"]:
                run *= 0.5
            slide = jump_height = 0.0
            if dive_ready and ticks:
                j = min(19, ticks)
                slide = 9.8 / 3.0 * (1.0 - 0.95 ** j) + 6.0 * max(0.0, t - j / 60.0 - 0.12)
                jump_height = max(0.0, j * (3.6 - 0.2 * (j + 1)) / 60.0)
            zones[i].append((px, py, height + 0.74, run, slide, jump_height + 0.74))
    return zones


def shot_clearance(start: Contact, velocity: Tuple[float, float, float],
                   spin: float, wind: Dict[str, float], frames: int, zones,
                   incumbent: float) -> Optional[float]:
    """Roll out a candidate and return its worst defender clearance."""
    _, x, y, z = start
    vx, vy, vz = velocity
    initial_speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    margin = 20.0
    for i in range(1, frames + 4):
        x, y, z, vx, vy, vz, spin, _, net = step_ball_3d(
            x, y, z, vx, vy, vz, spin, 0.0, wind["x"], wind["y"])
        if net:
            return None
        if z <= 0.36:
            if 8.03 < x < 15.97 and 0.025 < y < 7.975:
                return margin - 0.018 * i + 0.023 * initial_speed
            return -1000.0
        if x < 7.3:
            continue
        for px, py, h, run, slide, dive_h in zones[i]:
            horizontal = math.hypot(x - px, y - py)
            clearance = math.hypot(max(0.0, horizontal - run), max(0.0, z - h))
            if slide > run and z < 2.45:
                clearance = min(clearance,
                                math.hypot(max(0.0, horizontal - slide), z - dive_h))
            if px < 9.65 and h > 1.12 and z > 1.55 and abs(y - py) > 0.64 + run:
                # A shot wide of a blocker's shoulder can rebound behind them.
                clearance = max(clearance, 1.47)
            margin = min(margin, clearance - 1.38)
        if margin - 0.018 * i + 0.023 * initial_speed <= incumbent:
            return -1000.0
    return -1000.0


def hit_ball(hit_data, rally_multiplier: float, opponents: List[Dict[str, Any]],
             wind: Dict[str, float]) -> Dict[str, float]:
    """Search sideline, short-angle and seam attacks at the actual contact."""
    hit, height, vertical, approach = hit_data
    _, x, y, z = hit
    timing = max(0.72, 1.0 - 0.04 * max(0.0, abs(vertical) - 2.3)
                 - 0.22 * max(0.0, 1.0 - height))
    momentum = 0.78 + 0.28 * min(1.0, approach / 6.3)
    full = 14.4 * momentum * timing * rally_multiplier * 1.22
    cap = min(20.45, full)
    zones = defender_zones(opponents, hit[0])
    seam = bound((opponents[0]["y"] + opponents[1]["y"]) * 0.5, 0.5, 7.5)
    best_score = -1000.0
    best = None
    if y < 0.0 or y > 8.0:
        line = 0.06 if y < 0.0 else 7.94
        targets = [(tx, line) for tx in (8.74, 8.82, 8.95, 9.15, 9.45)]
        targets += [(tx, ty) for tx in (15.88, 13.0, 11.0, 10.0, 9.65)
                    for ty in (line, 8.0 - line, seam, 2.0, 6.0)]
    else:
        targets_x = (15.90, 9.28, 9.45, 9.60, 9.72, 9.85, 9.96, 10.04,
                     10.10, 10.16, 10.21, 10.26, 10.31, 10.40, 10.70, 11.40, 12.75)
        targets = [(tx, ty) for tx in targets_x for ty in (0.065, 7.935, seam, 2.0, 6.0)]
    for tx, ty in targets:
            horizontal = math.hypot(tx - x, ty - y)
            minimum = max(7, int(horizontal * 60.0 / cap))
            for frames in range(minimum, min(78, minimum + 18)):
                a, c = DRAG_TABLE[frames]
                if ty == seam and frames > 1:
                    ay, cy = DRAG_TABLE[frames - 1]
                else:
                    ay, cy = a, c
                vx = (tx - x - c * wind["x"]) / a
                vy = (ty - y - cy * wind["y"]) / ay
                gravity = 12.2 + timing * 4.6 * min(1.35, math.hypot(vx, vy) * 0.098) * (1.0 - 0.0013 * frames)
                vz = (0.326 - z + c * gravity) / a
                speed = math.sqrt(vx * vx + vy * vy + vz * vz)
                if speed > cap:
                    continue
                if speed < full * 0.35 or vx < 0.05:
                    break
                if x < 8.14 and -0.25 < y < 8.25:
                    net_t = (8.14 - x) / vx
                    if z + net_t * (vz - 0.5 * gravity * net_t) < 2.76:
                        break
                score = shot_clearance(hit, (vx, vy, vz), timing, wind, frames,
                                       zones, best_score)
                if score is None:
                    break
                if score > best_score:
                    best_score = score
                    best = {"action": "spike", "aim_x": vx * 100.0,
                            "aim_y": vy * 100.0, "aim_z": vz * 100.0,
                            "power": speed / full, "spin_top": 1.0,
                            "spin_side": 0.0}
                if best_score > 0.74 and best is not None:
                    return best
                break
    if best is not None:
        return best
    return pass_ball(hit, (13.0, 4.0, 0.26), wind)


def reception_plan(p: Dict[str, Any], path: List[Tuple[float, ...]]):
    """Score all standing, jumping and diving ways to reach the trajectory."""
    target_x, target_y = below(path, 1.25)[1:3]
    dist = math.hypot(target_x - p["x"] - 0.13 * p["vx"],
                      target_y - p["y"] - 0.13 * p["vy"])
    if p["recovering"] or p["bonked"]:
        dist += 1.5
    if path[-1][0] > 0.63:
        return 4.0 - dist, steer(p, target_x, target_y, dist > 4.0), False, False
    if p["diving"]:
        return 3.0, (0.0, 0.0), False, False
    can_jump = p["on_ground"] and not (p["recovering"] or p["bonked"])
    can_dive = can_jump and p["dive_cd"] <= 0.01 and p["stamina"] >= 17.0
    jump_speed = 9.4 * (0.80 + 0.002 * p["stamina"])
    top_speed = 6.3 * (0.70 + 0.003 * p["stamina"])
    best = -100.0
    dive = jump = False
    for i, point in enumerate(path, 1):
        t, x, y, z = point[:4]
        if z <= 0.36 or z > 3.9 or t < p["hit_cd"] - 0.004:
            continue
        dx, dy = x - p["x"], y - p["y"]
        acceleration_time = min(t, top_speed / 25.0)
        run = (12.5 * acceleration_time * (acceleration_time + 1.0 / 60.0) +
               (t - acceleration_time) * top_speed)
        inertia = min(t, 0.15)
        rx, ry = dx - inertia * p["vx"], dy - inertia * p["vy"]
        remaining = max(0.0, math.hypot(rx, ry) - run)
        height = max(0.0, p["z"] + t * (p["vz"] - 0.2 - 12.0 * t))
        margin = 1.38 - math.hypot(remaining, z - 0.74 - height)
        if margin > best:
            best, dive, jump = margin, False, False
            target_x, target_y = p["x"] + rx, p["y"] + ry
        if can_jump and z > 1.55:
            height = max(0.0, t * (jump_speed - 0.2 - 12.0 * t))
            margin = 1.29 - math.hypot(remaining, z - height - 0.74)
            if margin > best:
                best, dive, jump = margin, False, True
                target_x, target_y = p["x"] + rx, p["y"] + ry
        if can_dive and i < 20:
            height = max(0.0, i * (3.6 - 0.2 * (i + 1)) / 60.0)
            reach = 1.08 if i <= 4 else 1.38
            slide = 9.8 / 3.0 * (1.0 - 0.95 ** i)
            margin = reach - math.hypot(math.hypot(dx, dy) - slide, z - height - 0.74)
            if margin - 0.04 > best:
                best, dive, jump = margin - 0.04, True, False
                target_x, target_y = x, y
    return best, steer(p, target_x, target_y, True), dive, jump


class IndividualBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b, p, mate = state["ball"], state["self"], state["teammate"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        wind = state["wind"]
        path = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wx, wy, 155)
        end_t, end_x, end_y = path[-1][:3]
        receive_x, receive_y = below(path, 1.25)[1:3]
        high_t, high_x, high_y, high_z = below(path, 3.76)
        low_lane = (p["y"], p["slot"]) < (mate["y"], mate["slot"])
        home_y = 2.0 if low_lane else 6.0
        previous = b["last_touch_team"]
        own = previous == 0
        touches = b["touches_on_side"] if own else 0
        serving = previous < 0 and state["is_serving_team"]
        mine = claim_cost(p, receive_x, receive_y) < claim_cost(mate, receive_x, receive_y)
        landing_in = -0.025 <= end_x <= 8.025 and -0.025 <= end_y <= 8.025
        grounded = p["on_ground"] and not (p["diving"] or p["recovering"] or p["bonked"])
        msg = state["teammate_msg"]
        kind, called_y = msg & 7, (msg >> 3) / 4.0

        def output(move, role, y, jump=False, **fields):
            return {"move_x": move[0], "move_y": move[1], "jump": jump,
                    "msg": encode(role, y), **fields}

        # Hold a passing lane while the opponents still control their set.
        threat = (previous == 1 and b["x"] > 8.0 and high_x > 8.0 and high_z > 3.1
                  and b["touches_on_side"] < 3 and not b["combo_fire"] and b["vx"] > -7.0)
        if threat or previous < 0 and not state["is_serving_team"]:
            side_y = high_y if low_lane else 8.0 - high_y
            station_y = bound(2.17 + 0.09 * (side_y - 4.0), 1.76, 2.48)
            station_x = 4.76 if high_x < 8.55 else 4.43
            if side_y < 0.0:
                station_x, station_y = 5.8, 1.0
            elif side_y > 8.0:
                station_x, station_y = 4.6, 2.8
            lane_y = station_y if low_lane else 8.0 - station_y
            return output(steer(p, station_x, lane_y), 0, lane_y)

        plan = None
        if serving:
            active = state["slot"] == state["serving_slot"]
        elif own:
            active = (state["can_touch"] and touches < 3 and
                      (end_x < 8.0 or (high_x < 8.23 and b["x"] < 8.2 and high_z > 3.0)) and
                      (not b["last_touch_was_block"] or mine))
        else:
            if landing_in:
                own_plan = reception_plan(p, path)
                mate_plan = reception_plan(mate, path)
                active = ((own_plan[0], -p["slot"]) > (mate_plan[0], -mate["slot"])
                          or p["diving"])
                if active:
                    plan = own_plan
            else:
                active = False

        if not active:
            role = 0 if state["can_touch"] else 2
            tx, ty = 4.42, home_y
            if serving:
                ty = -1.18 if low_lane else 9.18
                return output(steer(p, 4.84, ty), 4, ty)
            if not own and landing_in:
                tx = 4.84
                if math.hypot(tx - receive_x, ty - receive_y) < 2.0:
                    ty = 6.4 if receive_y < 4.0 else 1.6
            if own and (end_x < 8.0 or high_x < 8.23) and touches < 3:
                tx, ty = 4.84, -1.18 if low_lane else 9.18
            if not own and not landing_in and end_x < 8.0 and end_t < 0.55:
                tx = p["x"] + (p["x"] - receive_x)
                ty = p["y"] + (p["y"] - receive_y)
            return output(steer(p, tx, ty), role, ty)

        attacking = own and not b["last_touch_was_block"] and (
            touches >= 2 or (high_x >= 5.1 and high_z > 3.0 and
                             math.hypot(high_x - p["x"], high_y - p["y"]) < high_t * 5.8 + 1.2))
        if attacking:
            attack_t, attack_x, attack_y = below(path, 3.71)[:3]
            if attack_t > 0.49:
                stage = min(attack_x - 0.10, 7.07) - 2.23
                if math.hypot(attack_x - p["x"], attack_y - p["y"]) > 5.5 * (attack_t - 0.12):
                    stage = min(attack_x, 7.10)
                move = steer(p, stage, attack_y)
            else:
                move = steer(p, attack_x + 0.65, attack_y, urgent=True)
            jump = grounded and 0.115 < attack_t <= 0.42
            contact = next_contact(p, path, move, jump)
            if contact and contact[1] > 0.38:
                if contact[0][0] > 0.05 and contact[0][3] > 3.68:
                    return output(move, 4, attack_y, jump)
                shot = hit_ball(contact, state["rally_speed_mult"], state["opponents"], wind)
                return output(move, 4, attack_y, jump, **shot)
            if attack_t > 0.08 or not p["on_ground"]:
                return output(move, 4, attack_y, jump, action="spike")

        if plan is None:
            plan = reception_plan(p, path)
        _, move, dive, receive_jump = plan
        target_y = 5.3 if low_lane else 2.7
        if dive:
            return output(move, 6, receive_y, action="dive")
        contact = next_contact(p, path, move, receive_jump)
        if contact:
            remaining = state["max_steps"] - state["step"]
            if touches >= 2 or remaining < 30:
                target = (13.0, 4.0, 0.26)
            elif touches == 0 and remaining > 63:
                target = (2.45, target_y, 2.01)
            else:
                target = (7.25, target_y, 3.72)
            fields = pass_ball(contact[0], target, wind)
            return output(move, 3, target[1], receive_jump, **fields)
        return output(move, 3, target_y, receive_jump, action="set",
                      aim_x=7.18 - receive_x, aim_y=target_y - receive_y,
                      aim_z=9.0, power=0.85)
