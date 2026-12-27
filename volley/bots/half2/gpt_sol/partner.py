"""Independent partner bot for Team_2's 3D volleyball pair."""
from __future__ import annotations

import math

from engine.sim import (
    BALL_R,
    BALL_AIR_DRAG,
    COMBO_SPIKE_MULT,
    GRAVITY_BALL,
    MOVE_SPEED,
    SIM_DT,
    SPIKE_BASE_SPEED,
    clamp,
    predict_ball_3d,
    step_ball_3d,
)

WAIT, RECEIVE, YIELD, APPROACH, SETTING = range(5)
PLAYER_MIN_X = -1.84
PLAYER_MAX_X = 7.30


def _flight_table():
    rows = [(0.0, 0.0)]
    velocity = 1.0
    acceleration = 0.0
    distance = 0.0
    wind_drift = 0.0
    for _ in range(125):
        velocity *= BALL_AIR_DRAG
        acceleration = (acceleration + SIM_DT) * BALL_AIR_DRAG
        distance += velocity * SIM_DT
        wind_drift += acceleration * SIM_DT
        rows.append((distance, wind_drift))
    return rows


FLIGHT = _flight_table()


def _path(ball, wind):
    return predict_ball_3d(
        ball["x"], ball["y"], ball["z"],
        ball["vx"], ball["vy"], ball["vz"],
        ball["spin_top"], ball["spin_side"], wind[0], wind[1], 190,
    )


def _move_toward(player, target, strength=1.0):
    dx = clamp(target[0], PLAYER_MIN_X, PLAYER_MAX_X) - player["x"]
    dy = clamp(target[1], PLAYER_MIN_X, PLAYER_MAX_X) - player["y"]
    dx = dx * 1.65 - player["vx"] * 0.11
    dy = dy * 1.65 - player["vy"] * 0.11
    length = math.hypot(dx, dy)
    if length > strength:
        dx *= strength / length
        dy *= strength / length
    return dx, dy


def _reach_time(player, point):
    dx = point[1] - player["x"]
    dy = point[2] - player["y"]
    distance = math.hypot(dx, dy)
    speed = MOVE_SPEED * (0.70 + 0.003 * player["stamina"])
    if player["recovering"] or player["bonked"]:
        speed *= 0.45
    closing = (player["vx"] * dx + player["vy"] * dy) / max(0.25, distance)
    usable_speed = max(2.6, speed + 0.35 * closing)
    return max(0.0, distance - 0.72) / usable_speed + 0.075


def _receiver(path, player):
    best = None
    best_score = -100.0
    for point in path[::2]:
        t, x, y, z, _, _, vz = point
        if x > 8.12 or not 0.68 <= z <= 2.25 or vz > 1.35:
            continue
        slack = t - _reach_time(player, point)
        score = slack - 0.065 * abs(z - 1.35) - 0.018 * t
        if score > best_score:
            best_score = score
            best = point
    return best, best_score


def _set_for_teammate(point, mate, wind):
    _, x, y, z = point[:4]
    target_x = 6.08
    target_y = clamp(mate["y"] + 0.28 * mate["vy"], 0.85, 7.15)
    if abs(target_y - y) < 0.65:
        target_y = clamp(target_y + (1.25 if target_y < 4.0 else -1.25), 0.85, 7.15)

    candidates = []
    for ticks in range(48, 103, 3):
        travel, drift = FLIGHT[ticks]
        vx = (target_x - x - wind[0] * drift) / travel
        vy = (target_y - y - wind[1] * drift) / travel
        vz = (3.05 - z + GRAVITY_BALL * drift) / travel
        magnitude = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vz < 6.0 or not 8.0 <= magnitude <= 11.4:
            continue
        score = abs(ticks - 72) * 0.022 + 0.12 * abs(vy)
        candidates.append((score, vx, vy, vz, magnitude))

    if not candidates:
        return {
            "action": "set", "aim_x": max(2.0, target_x - x),
            "aim_y": target_y - y, "aim_z": 6.0,
            "power": 0.88, "msg": SETTING,
        }

    _, vx, vy, vz, magnitude = min(candidates)
    return {
        "action": "set", "aim_x": vx, "aim_y": vy, "aim_z": vz,
        "power": (magnitude - 6.2) / 5.2, "msg": SETTING,
    }


def _spike_choice(point, state, wind):
    _, x, y, z = point[:4]
    me = state["self"]
    ball = state["ball"]
    combo = ball["last_touch_team"] == 0 and ball["last_touch_slot"] != me["slot"]
    approach = min(1.0, math.hypot(me["vx"], me["vy"]) / MOVE_SPEED)
    jump_error = max(0.0, abs(me["vz"]) - 2.3) / 6.0
    height_error = max(0.0, 1.0 - me["z"]) * 0.22
    timing = clamp(1.0 - 0.24 * jump_error - height_error, 0.72, 1.0)
    speed = SPIKE_BASE_SPEED * (0.78 + 0.28 * approach) * timing
    speed *= state["rally_speed_mult"]
    if combo:
        speed *= COMBO_SPIKE_MULT
    top = 0.76 * timing

    targets_y = (0.75, 1.8, 3.0, 5.0, 6.2, 7.25)
    targets_x = (9.25, 11.4, 13.4, 15.0)
    directions = []
    for target_x in targets_x:
        for target_y in targets_y:
            dx = max(0.8, target_x - x)
            dy = target_y - y
            for slope in (-0.34, -0.20, -0.08, 0.06):
                length = math.sqrt(dx * dx + dy * dy + (dx * slope) ** 2)
                directions.append((dx / length, dy / length, dx * slope / length))

    best = None
    for direction in directions:
        for power in (0.68, 0.82, 0.96):
            vx, vy, vz = (component * speed * power for component in direction)
            bx, by, bz = x, y, z
            ball_vx, ball_vy, ball_vz = vx, vy, vz
            spin = top
            crossed_net = x >= 8.0
            landed = None
            for tick in range(1, 116):
                bx, by, bz, ball_vx, ball_vy, ball_vz, spin, _, hit_net = step_ball_3d(
                    bx, by, bz, ball_vx, ball_vy, ball_vz, spin, 0.0,
                    wind[0], wind[1],
                )
                if hit_net:
                    break
                if bx >= 8.0:
                    crossed_net = True
                if bz <= BALL_R:
                    landed = (bx, by, tick * SIM_DT)
                    break
            if landed is None or not crossed_net:
                continue
            land_x, land_y, flight_time = landed
            if not 8.35 <= land_x <= 15.65 or not 0.25 <= land_y <= 7.75:
                continue
            defender_distance = min(
                math.hypot(land_x - defender["x"], land_y - defender["y"])
                for defender in state["opponents"]
            )
            score = defender_distance - 4.8 * flight_time - 0.22 * flight_time
            score += 0.18 * min(2.0, abs(land_y - 4.0))
            if best is None or score > best[0]:
                best = (score, direction, power)

    if best is None:
        direction = (1.0, (4.0 - y) * 0.10, -0.12)
        length = math.sqrt(sum(value * value for value in direction))
        return {
            "action": "spike", "aim_x": direction[0] / length,
            "aim_y": direction[1] / length, "aim_z": direction[2] / length,
            "power": 0.68, "spin_top": 0.72,
        }

    _, direction, power = best
    return {
        "action": "spike", "aim_x": direction[0],
        "aim_y": direction[1], "aim_z": direction[2],
        "power": power, "spin_top": 0.76,
    }


class PlayerBot:
    def __init__(self, name: str, config: dict):
        self.rally = -1
        self.last_msg = WAIT

    def _command(self, move, msg, jump=False, shot=None):
        result = {
            "move_x": move[0], "move_y": move[1], "jump": jump,
            "action": "none", "msg": msg,
        }
        if shot:
            result.update(shot)
        self.last_msg = result["msg"]
        return result

    def decide(self, state: dict) -> dict:
        if state["rally"] != self.rally:
            self.rally = state["rally"]
            self.last_msg = WAIT

        me, mate, ball = state["self"], state["teammate"], state["ball"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        path = _path(ball, wind)
        landing = path[-1]
        last_team = ball["last_touch_team"]
        own_touches = ball["touches_on_side"] if last_team == 0 else 0

        if not state["can_touch"] or own_touches >= 3:
            escape_y = 1.25 if mate["y"] > 4.0 else 6.75
            target = (min(4.2, me["x"] - 1.25), escape_y)
            return self._command(_move_toward(me, target, 0.84), YIELD)

        ball_on_us = ball["x"] < 8.15 or landing[1] < 8.0
        my_point, my_score = _receiver(path, me)
        mate_point, mate_score = _receiver(path, mate)
        own_last_touch_by_mate = last_team == 0 and ball["last_touch_slot"] == mate["slot"]
        own_last_touch_by_me = last_team == 0 and ball["last_touch_slot"] == me["slot"]

        claim = False
        if own_last_touch_by_mate:
            claim = True
        elif last_team != 0 and ball_on_us and my_point is not None:
            if my_score > mate_score + 0.13:
                claim = True
            elif my_score >= mate_score - 0.13:
                claim = me["slot"] == 0
        elif own_last_touch_by_me and ball["last_touch_was_block"]:
            claim = True

        if not claim:
            anchor_y = my_point[2] if my_point is not None else landing[2]
            support_y = 6.0 if anchor_y < 4.0 else 2.0
            target = (6.12, support_y)
            move = _move_toward(me, target, 0.88)
            return self._command(move, APPROACH if ball_on_us else WAIT)

        point = my_point
        if own_last_touch_by_mate:
            spike_points = [
                item for item in path
                if 4.6 <= item[1] <= 8.12 and 2.20 <= item[3] <= 3.95
                and item[0] <= 0.72 and item[6] <= 2.2
            ]
            if spike_points:
                point = min(spike_points, key=lambda item: abs(item[3] - 3.1) + 0.35 * item[0])
        if point is None:
            point = landing

        t, x, y, z = point[:4]
        target = (x - 0.08, y)
        move = _move_toward(me, target, 1.0)
        distance = math.sqrt(
            (ball["x"] - me["x"]) ** 2 +
            (ball["y"] - me["y"]) ** 2 +
            (ball["z"] - me["z"] - 0.74) ** 2
        )

        can_jump = (
            me["on_ground"] and not me["recovering"] and not me["bonked"]
            and me["stamina"] >= 10.0
        )
        jump = False
        if can_jump and z >= 2.25 and 0.22 <= t <= 0.43:
            jump = math.hypot(x - me["x"], y - me["y"]) <= 1.95

        if me["z"] > 0.38 and distance <= 1.36 and ball["x"] <= 8.20 and ball["z"] >= 1.55:
            return self._command(
                move, APPROACH, False, _spike_choice(path[0], state, wind),
            )

        if distance <= 1.33 and not me["recovering"]:
            if own_touches < 2:
                set_shot = _set_for_teammate((0.0, ball["x"], ball["y"], ball["z"]), mate, wind)
                return self._command(move, APPROACH, jump, set_shot)

        if not own_last_touch_by_me and not own_last_touch_by_mate:
            msg = RECEIVE
        else:
            msg = APPROACH
        return self._command(move, msg, jump)
