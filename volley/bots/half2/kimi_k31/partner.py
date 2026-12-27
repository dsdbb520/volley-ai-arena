"""Contact-planner for the individual league.

Upper message bits carry a quarter-metre Y coordinate.  The low bits mean
0 ready, 1 receive, 2 clear, 3 pass, 4 attack and 5 net coverage.  The bot
plans a three-contact rally, predicts its contact during the four physics
 ticks in which an action is held, and scores shots against moving defenders.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_AIR_DRAG, predict_ball_3d, step_ball_3d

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


class PlayerBot:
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
            if state["step"] <= 1:
                role = 7  # personal-team handshake; never used in the team event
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
