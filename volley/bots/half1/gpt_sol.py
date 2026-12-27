"""Team_2 player for the 3D beach volleyball arena."""
from __future__ import annotations

import math

from engine.sim import (
    BALL_AIR_DRAG, BALL_MAX_SPEED, BALL_R, BLOCK_REACH, COMBO_SPIKE_MULT,
    DECISION_SUBSTEPS, DIVE_DURATION, DIVE_SPEED, DIVE_VZ, GRAVITY_BALL,
    GRAVITY_PLAYER, JUMP_VZ, MAGNUS_TOP_ACCEL, MOVE_ACCEL, MOVE_SPEED, SIM_DT, SPIKE_BASE_SPEED,
    SPIKE_REACH, clamp, predict_ball_3d, step_ball_3d,
)

WAIT, RECEIVE, YIELD, APPROACH, SETTING = range(5)
MAX_X = 7.30
MIN_X = -1.84
MIN_Y, MAX_Y = -1.84, 9.84
NATURAL_REACH = 1.08
ATTACK_TOPSPIN = 0.90


def flight_coefficients():
    """Displacement coefficients for initial velocity and constant acceleration."""
    coefficients = [(0.0, 0.0)]
    velocity, acceleration = 1.0, 0.0
    travel, drift = 0.0, 0.0
    for _ in range(125):
        velocity *= BALL_AIR_DRAG
        acceleration = (acceleration + SIM_DT) * BALL_AIR_DRAG
        travel += velocity * SIM_DT
        drift += acceleration * SIM_DT
        coefficients.append((travel, drift))
    return coefficients


FLIGHT = flight_coefficients()


def ball_path(ball, wind):
    return predict_ball_3d(
        ball["x"], ball["y"], ball["z"],
        ball["vx"], ball["vy"], ball["vz"], ball["spin_top"], ball["spin_side"],
        wind[0], wind[1],
    )


def direction(dx, dy, limit=1.0):
    length = math.hypot(dx, dy)
    scale = min(1.0, limit / max(1e-9, length))
    return dx * scale, dy * scale


def speed(player):
    return MOVE_SPEED * (0.70 + 0.003 * player["stamina"])


def steer(player, x, y, limit=1.0):
    dx = clamp(x, MIN_X, MAX_X) - player["x"]
    dy = clamp(y, MIN_Y, MAX_Y) - player["y"]
    return direction(dx * 1.40 - player["vx"] * 0.095,
                     dy * 1.40 - player["vy"] * 0.095, limit)


def movement_margin(player, x, y, t):
    dx, dy = x - player["x"], y - player["y"]
    distance = math.hypot(dx, dy)
    if distance < 0.025:
        return -distance
    along = (player["vx"] * dx + player["vy"] * dy) / distance
    vmax = speed(player)
    if player["recovering"] or player["bonked"]:
        vmax *= 0.45
    accelerating = clamp((vmax - along) / MOVE_ACCEL, 0.0, t)
    travel = (along + MOVE_ACCEL * accelerating * 0.5) * accelerating + vmax * (t - accelerating)
    return distance - max(0.0, travel)


def receive_scores(path, me, mate):
    best_me = best_mate = -10.0
    for t, x, y, z, _, _, vz in path:
        if x > 8.05 or vz > 0.6 or not 0.7 <= z <= 2.1:
            continue
        best_me = max(best_me, t - math.hypot(x - me["x"], y - me["y"]) / 5.3 - 0.10)
        best_mate = max(best_mate, t - math.hypot(x - mate["x"], y - mate["y"]) / 5.3 - 0.10)
    if best_me == -10.0:
        t, x, y = path[-1][:3]
        best_me = t - math.hypot(x - me["x"], y - me["y"]) / 5.3 - 0.10
        best_mate = t - math.hypot(x - mate["x"], y - mate["y"]) / 5.3 - 0.10
    return best_me, best_mate


def intercepts(path, player, rising=False):
    ground = air = block = None
    jump_velocity = JUMP_VZ * (0.80 + 0.002 * player["stamina"])
    peak_delay = jump_velocity / GRAVITY_PLAYER - SIM_DT * 0.5
    can_jump = (player["on_ground"] and not player["recovering"] and
                not player["bonked"] and not player["diving"] and player["stamina"] >= 10.0)

    for point in path[::2]:
        t, x, y, z, vx, _, vz = point
        if x > 8.55 or z > 3.91 or t + 0.015 < player["hit_cd"]:
            continue
        px = clamp(x - 0.06, MIN_X, MAX_X)
        py = clamp(y, MIN_Y, MAX_Y)
        excess = max(0.0, movement_margin(player, px, py, t))
        horizontal = math.hypot(excess + abs(x - px), y - py)

        if ground is None and z <= 2.10 and horizontal * horizontal + (z - 0.74) ** 2 <= 1.32 ** 2:
            ground = point
        if can_jump:
            delay = min(t, peak_delay)
            elevation = (jump_velocity - GRAVITY_PLAYER * (delay + SIM_DT) * 0.5) * delay
        else:
            elevation = max(0.0, player["z"] + (
                player["vz"] - GRAVITY_PLAYER * (t + SIM_DT) * 0.5
            ) * t)
        gap = horizontal * horizontal + (z - elevation - 0.74) ** 2
        if elevation <= 0.41 or gap > 1.31 ** 2:
            continue
        if air is None and (vz < 1.0 or rising or not player["on_ground"]):
            air = point
        if block is None and x >= 7.28 and z >= 1.85 and vx < -1.2:
            lateral = abs(y - player["y"])
            if lateral <= speed(player) * max(0.0, t - 0.06) + 0.48:
                block = point
    return ground, air, block, peak_delay


def player_path(player, move, jump, ticks, dive=False):
    """Project the player during a command at the engine's physics rate."""
    x, y, z = player["x"], player["y"], player["z"]
    vx, vy, vz = player["vx"], player["vy"], player["vz"]
    stamina = player["stamina"]
    mx, my = move
    remaining_dive = DIVE_DURATION if player["diving"] else 0.0

    for i in range(ticks):
        on_ground = z <= 0.02
        if remaining_dive > 0.0:
            remaining_dive -= SIM_DT
            vx, vy = vx * 0.95, vy * 0.95
        elif player["recovering"]:
            vx += clamp(mx * MOVE_SPEED * 0.36 - vx, -0.2, 0.2)
            vy += clamp(my * MOVE_SPEED * 0.36 - vy, -0.2, 0.2)
        elif not player["bonked"]:
            vmax = MOVE_SPEED * (0.70 + 0.003 * stamina)
            dvx, dvy = direction(mx * vmax - vx, my * vmax - vy, MOVE_ACCEL * SIM_DT)
            vx, vy = vx + dvx, vy + dvy
            if on_ground:
                if math.hypot(mx, my) > 0.72:
                    stamina = max(0.0, stamina - 11.0 * SIM_DT)
                else:
                    stamina = min(100.0, stamina + 28.0 * SIM_DT)
                if dive and i == 0:
                    norm = max(0.001, math.hypot(mx, my))
                    vx, vy, vz = mx * DIVE_SPEED / norm, my * DIVE_SPEED / norm, DIVE_VZ
                    remaining_dive = DIVE_DURATION
                elif jump and stamina >= 10.0:
                    vz = JUMP_VZ * (0.80 + 0.002 * stamina)
                    stamina = max(0.0, stamina - 16.0)

        vz -= GRAVITY_PLAYER * SIM_DT
        x = clamp(x + vx * SIM_DT, MIN_X, MAX_X)
        y = clamp(y + vy * SIM_DT, MIN_Y, MAX_Y)
        z = max(0.0, z + vz * SIM_DT)
        if (x == MIN_X and vx < 0.0) or (x == MAX_X and vx > 0.0):
            vx = 0.0
        if (y == MIN_Y and vy < 0.0) or (y == MAX_Y and vy > 0.0):
            vy = 0.0
        if z == 0.0:
            vz = max(0.0, vz)
        yield x, y, z, vx, vy, vz


def contact(path, player, move, jump, action, ticks=DECISION_SUBSTEPS, dive=False):
    """Find the first touch the command would produce, including natural contact."""
    for point, pose in zip(path[:ticks], player_path(player, move, jump, ticks, dive)):
        t, x, y, z = point[:4]
        if t + 0.002 < player["hit_cd"] or player["bonked"]:
            continue
        px, py, pz = pose[:3]
        dx, dy, dz = x - px, y - py, z - pz - 0.74
        d2 = dx * dx + dy * dy + dz * dz
        airborne = pz > 0.38 and not player["recovering"]
        if action == "spike" and airborne and d2 <= SPIKE_REACH ** 2:
            return point, pose, (dx, dy, dz), True
        if action == "set" and not player["recovering"] and d2 <= SPIKE_REACH ** 2:
            return point, pose, (dx, dy, dz), True
        if (action == "block" and airborne and px > 6.35 and z >= 1.55
                and d2 <= BLOCK_REACH ** 2):
            return point, pose, (dx, dy, dz), True
        if d2 <= NATURAL_REACH ** 2:
            return point, pose, (dx, dy, dz), False
    return None


def pass_shot(point, mate, wind):
    """Send a descending ball through the teammate's approach window."""
    _, x, y, z = point[:4]
    tx = clamp(6.08 + 0.22 * (mate["x"] - 5.4), 5.45, 6.48)
    ty = clamp(mate["y"] + 0.13 * mate["vy"], 0.85, 7.15)
    if math.hypot(tx - x, ty - y) < 1.55:
        ty = clamp(y + (1.85 if y < 4.0 else -1.85), 0.85, 7.15)

    best = None
    for ticks in range(52, 107, 2):
        travel, drift = FLIGHT[ticks]
        vx = (tx - x - wind[0] * drift) / travel
        vy = (ty - y - wind[1] * drift) / travel
        vz = (3.12 - z + GRAVITY_BALL * drift) / travel
        magnitude = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vz < 6.02 or not 8.05 <= magnitude <= 11.37:
            continue
        rating = abs(ticks - 72) * 0.025 + math.hypot(vx, vy) * 0.13
        if best is None or rating < best[0]:
            best = rating, vx, vy, vz, magnitude

    if best is None:
        return None
    _, vx, vy, vz, magnitude = best
    return {
        "action": "set", "aim_x": vx, "aim_y": vy, "aim_z": vz,
        "power": (magnitude - 6.2) / 5.2, "msg": SETTING,
    }


def shot_exposure(x, y, z, t, opponents):
    """Estimate how far a ball is outside either defender's contact envelope."""
    margin = 20.0
    for player in opponents:
        drift = min(t * 0.5, 0.12)
        px = clamp(player["x"] + player["vx"] * drift, 8.70, 17.84)
        py = clamp(player["y"] + player["vy"] * drift, MIN_Y, MAX_Y)
        jump_time = min(t, 0.37)
        reach_height = 0.74 + max(
            0.0, player["z"] + player["vz"] * t - 12.0 * t * t,
            9.1 * jump_time - 12.0 * jump_time * jump_time,
        )
        gap = max(0.0, z - reach_height, 0.74 - z)
        if gap >= SPIKE_REACH:
            continue
        reach = math.sqrt(SPIKE_REACH ** 2 - gap ** 2)
        run = speed(player) * max(0.0, t - 0.12)
        if px < 9.2 and x < 8.7 and z > 2.0:
            run *= 0.65
        margin = min(margin, math.hypot(x - px, y - py) - run - reach)
    return margin


def shot_lands(x, y, z, vx, vy, vz, wind, top):
    for _ in range(125):
        x, y, z, vx, vy, vz, top, _, hit_net = step_ball_3d(
            x, y, z, vx, vy, vz, top, 0.0, wind[0], wind[1],
        )
        if hit_net:
            return False
        if z <= BALL_R:
            return 8.35 <= x <= 15.8 and 0.18 <= y <= 7.82
    return False


def attack_shot(touch, state, wind, spike):
    point, pose, offset, _ = touch
    _, x, y, z = point[:4]
    ball = state["ball"]
    if spike:
        approach = 0.78 + 0.28 * min(1.0, math.hypot(pose[3], pose[4]) / MOVE_SPEED)
        apex_error = max(0.0, abs(pose[5]) - 2.3) / 6.0
        height_penalty = max(0.0, 1.0 - pose[2]) * 0.22
        timing = clamp(1.0 - apex_error * 0.24 - height_penalty, 0.72, 1.0)
        imperfection = clamp(apex_error * 0.35 + height_penalty * 0.4, 0.0, 0.32)
        combo = (COMBO_SPIKE_MULT if ball["last_touch_team"] == 0 and
                 ball["last_touch_slot"] != state["slot"] else 1.0)
        limit = SPIKE_BASE_SPEED * approach * timing * combo * state["rally_speed_mult"]
        minimum, maximum = 0.35 * limit, min(BALL_MAX_SPEED, limit)
        top = ATTACK_TOPSPIN * timing
    else:
        minimum, maximum = 8.03, 11.4
        top = 0.0

    # Use average Magnus acceleration to seed aim, then verify with the exact rollout.
    top_gravity = MAGNUS_TOP_ACCEL * top * 0.91
    times = list(range(20, 102, 3))
    floor_tick = 0
    if not spike:
        floor_tick = next(n for n in range(20, len(FLIGHT))
                          if z + 6.0 * FLIGHT[n][0] - GRAVITY_BALL * FLIGHT[n][1] <= 0.30)
        if floor_tick not in times:
            times.append(floor_tick)

    candidates = []
    for tx in (9.18, 10.45, 12.05, 13.8, 15.38):
        for ticks in times:
            t = ticks * SIM_DT
            travel, drift = FLIGHT[ticks]
            vx = (tx - x - wind[0] * drift) / travel
            floor_shot = ticks == floor_tick
            gravity = GRAVITY_BALL + top_gravity * min(1.35, abs(vx) * 0.097)
            vz = 6.0 if floor_shot else (0.30 - z + gravity * drift) / travel
            radial = vx * vx + (0.0 if floor_shot else vz * vz)
            if vx < 0.3 or radial > maximum * maximum or (not spike and vz < 6.0):
                continue
            net_sample = clamp((8.31 - x) / (tx - x), 0.0, 1.0) * ticks
            if x < 8.31:
                n = int(net_sample + 0.5)
                advance, bend = FLIGHT[n]
                if z + vz * advance - gravity * bend < 2.81:
                    continue
            for ty in (0.58, 1.48, 2.85, 4.0, 5.15, 6.52, 7.42):
                vy = (ty - y - wind[1] * drift) / travel
                if floor_shot:
                    horizontal2 = radial + vy * vy
                    magnitude = max(minimum, math.sqrt(horizontal2 + 0.35 ** 2))
                    az = math.sqrt(max(0.35 ** 2, magnitude * magnitude - horizontal2))
                    if az > 6.0:
                        continue
                else:
                    magnitude = math.sqrt(radial + vy * vy)
                    az = vz
                if not minimum <= magnitude <= maximum:
                    continue
                landing = shot_exposure(tx, ty, 0.36, t, state["opponents"])
                candidates.append((landing - 0.62 * t, ticks, vx, vy, vz, magnitude, az))

    if not candidates:
        return None

    finalists = sorted(candidates, reverse=True)[:22]
    ranked = []
    for score, ticks, vx, vy, vz, magnitude, az in finalists:
        pressure = 20.0
        gravity = GRAVITY_BALL + top_gravity * min(1.35, math.hypot(vx, vy) * 0.1)
        for fraction in (0.36, 0.54, 0.72, 0.87):
            n = int(ticks * fraction)
            travel, drift = FLIGHT[n]
            xx = x + vx * travel + wind[0] * drift
            yy = y + vy * travel + wind[1] * drift
            zz = z + vz * travel - gravity * drift
            if xx >= 7.95 and zz < 3.97:
                pressure = min(pressure, shot_exposure(xx, yy, zz, n * SIM_DT, state["opponents"]))
        ranked.append((score + 0.64 * clamp(pressure, -4.0, 2.5), vx, vy, vz, magnitude, az))

    for _, vx, vy, vz, magnitude, az in sorted(ranked, reverse=True):
        if not shot_lands(x, y, z, vx, vy, vz, wind, top):
            continue
        if spike:
            norm = math.sqrt(sum(component * component for component in offset))
            blend = imperfection / norm if imperfection > 0.02 and norm > 1e-4 else 0.0
            aim = tuple(v / magnitude - d * blend for v, d in zip((vx, vy, vz), offset))
            if aim[0] / (1.0 - imperfection) < 0.12:
                continue
            return {
                "action": "spike",
                "aim_x": aim[0] / (1.0 - imperfection),
                "aim_y": aim[1] / (1.0 - imperfection),
                "aim_z": aim[2] / (1.0 - imperfection),
                "power": magnitude / limit, "spin_top": ATTACK_TOPSPIN,
            }
        return {
            "action": "set", "aim_x": vx, "aim_y": vy, "aim_z": az,
            "power": (magnitude - 6.2) / 5.2, "msg": SETTING,
        }
    return None


def support_position(mate, anchor):
    y = anchor[2]
    ty = 6.15 if y < 4.0 else 1.85
    tx = 6.20
    if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.4:
        ty = clamp(ty + (1.25 if ty >= mate["y"] else -1.25), 0.9, 7.1)
    return tx, ty


def avoid_partner(me, mate, target, limit):
    move = steer(me, *target, limit)
    dx, dy = mate["x"] - me["x"], mate["y"] - me["y"]
    distance = math.hypot(dx, dy)
    if distance >= 3.75 or abs(me["z"] - mate["z"]) >= 1.2:
        return move
    nx, ny = dx / max(0.01, distance), dy / max(0.01, distance)

    def clearance(command):
        closest = 20.0
        for i, (x, y, z, _, _, _) in enumerate(player_path(me, command, False, 19), 1):
            if i not in (5, 11, 19):
                continue
            t = i * SIM_DT
            mate_x = clamp(mate["x"] + mate["vx"] * t, MIN_X, MAX_X)
            mate_y = clamp(mate["y"] + mate["vy"] * t, MIN_Y, MAX_Y)
            mate_z = max(0.0, mate["z"] + (mate["vz"] - 12.0 * t) * t)
            if abs(z - mate_z) < 1.25:
                closest = min(closest, (mate_x - x) ** 2 + (mate_y - y) ** 2)
        return min(closest, 1.38 ** 2)

    if clearance(move) >= 1.36 ** 2:
        return move
    options = (move, (0.0, 0.0), (-nx * limit, -ny * limit),
               direction(move[0] - 0.55 * nx + 0.80 * ny,
                         move[1] - 0.55 * ny - 0.80 * nx, limit),
               direction(move[0] - 0.55 * nx - 0.80 * ny,
                         move[1] - 0.55 * ny + 0.80 * nx, limit))
    return max(options, key=lambda option: clearance(option) -
               0.14 * ((option[0] - move[0]) ** 2 + (option[1] - move[1]) ** 2))


def retreat(me, mate, home, path):
    move = avoid_partner(me, mate, home, 0.94)
    ticks = min(len(path), 29)
    if ticks * SIM_DT <= me["hit_cd"] or all(
            p[3] > 3.65 or abs(p[1] - me["x"]) > 3.5 or abs(p[2] - me["y"]) > 3.5
            for p in path[:ticks]):
        return move

    def clearance(command):
        closest = 100.0
        for point, pose in zip(path[:ticks], player_path(me, command, False, ticks)):
            if point[0] + 0.018 >= me["hit_cd"]:
                dx, dy, dz = point[1] - pose[0], point[2] - pose[1], point[3] - pose[2] - 0.74
                closest = min(closest, dx * dx + dy * dy + dz * dz)
        return closest

    original = clearance(move)
    if original >= 1.43 ** 2:
        return move
    candidates = (move, (0.0, 0.0), (-1.0, 0.0), (1.0, 0.0),
                  (0.0, -1.0), (0.0, 1.0), (-0.71, -0.71), (-0.71, 0.71))
    return max(candidates, key=lambda command: clearance(command))


class PlayerBot:
    def __init__(self, name: str, config: dict):
        self.rally = None
        self.last_msg = WAIT

    def _return(self, move, msg, jump=False, shot=None):
        command = {"move_x": move[0], "move_y": move[1], "msg": msg,
                   "jump": jump, "action": "none"}
        if shot:
            command.update(shot)
        self.last_msg = command["msg"]
        return command

    def _owner(self, state, path):
        me, mate, ball = state["self"], state["teammate"], state["ball"]
        if ball["last_touch_team"] == 0 and not ball["last_touch_was_block"]:
            return ball["last_touch_slot"] == mate["slot"]
        if ball["last_touch_team"] == -1 and state["is_serving_team"]:
            return state["serving_slot"] == me["slot"]

        mine, theirs = receive_scores(path, me, mate)
        claimed = state["teammate_msg"] == RECEIVE
        if claimed and theirs > -0.20 and (self.last_msg != RECEIVE or mine < theirs + 0.22):
            return self.last_msg == RECEIVE and me["slot"] == 0 and abs(mine - theirs) < 0.12
        if abs(mine - theirs) < 0.12:
            if (self.last_msg == RECEIVE) != claimed:
                return self.last_msg == RECEIVE
            return me["slot"] == 0
        return mine > theirs

    def decide(self, state: dict) -> dict:
        if state["rally"] != self.rally:
            self.rally = state["rally"]
            self.last_msg = WAIT
        me, mate, ball = state["self"], state["teammate"], state["ball"]
        wind = state["wind"]["x"], state["wind"]["y"]
        trajectory = ball_path(ball, wind)
        landing = trajectory[-1]
        _, lx, ly = landing[:3]
        last_team = ball["last_touch_team"]
        touches = ball["touches_on_side"] if last_team == 0 else 0
        base_y = 2.20 if me["slot"] == 0 else 5.80
        mate_y = mate["y"] + clamp(mate["vy"] * 0.21, -0.9, 0.9)
        if abs(mate_y - base_y) < 2.15:
            base_y = clamp(8.0 - mate_y, 2.15, 5.85)
        home = (4.2 if mate["x"] > 5.45 else 4.65,
                base_y + 0.11 * (clamp(ball["y"], 0.0, 8.0) - 4.0))

        if not state["can_touch"] or touches >= 3:
            if ball["x"] > 8.65 and lx > 8.0:
                return self._return(avoid_partner(me, mate, home, 0.73), YIELD)
            escape_y = 1.35 if (ly + mate["y"]) * 0.5 > 4.0 else 6.65
            back = (min(4.25, max(0.75, me["x"] - 1.7)), escape_y)
            return self._return(retreat(me, mate, back, trajectory), YIELD)

        out = lx < -0.06 or lx > 16.06 or ly < -0.06 or ly > 8.06
        friendly_pass = (last_team == 0 and ball["last_touch_slot"] == mate["slot"]
                         and abs(ball["spin_top"]) < 0.1 and abs(ball["spin_side"]) < 0.1
                         and ball["x"] < 8.10 and not ball["last_touch_was_block"])
        overpass = lx > 8.0 and not out and friendly_pass
        if (out and last_team != 0) or (lx > 8.0 and not out and not overpass) or ball["x"] > 8.6 and lx > 8.0:
            return self._return(avoid_partner(me, mate, home, 0.73), WAIT)

        if not self._owner(state, trajectory):
            anchor = next((p for p in trajectory if 0.7 <= p[3] <= 2.1 and p[6] <= 0.6
                           and p[1] <= 8.05 and
                           math.hypot(p[1] - mate["x"], p[2] - mate["y"]) <= (p[0] - 0.07) * 5.3),
                          landing)
            target = support_position(mate, anchor)
            return self._return(avoid_partner(me, mate, target, 0.81), APPROACH)

        attack_path = trajectory
        if overpass:
            attack_path = [p for p in trajectory if 4.75 <= p[1] <= 8.05 and p[3] >= 2.65]
        ground, air, net, peak_delay = intercepts(attack_path, me, rising=friendly_pass)
        if overpass and air is None:
            return self._return(avoid_partner(me, mate, home, 0.73), WAIT)
        if last_team != 1:
            net = None
        wants_attack = last_team == 0
        wants_air = air is not None and (
            wants_attack or ground is None or
            (ground[0] - air[0] > 0.24 and ball["vx"] < -5.2)
        )
        target = (net if net is not None and net[0] < 0.67 else None)
        placing_block = target is not None
        target = target or (air if wants_air else ground) or air or landing
        t, tx, ty, tz = target[:4]
        jump = (me["on_ground"] and not me["recovering"] and not me["bonked"]
                and me["stamina"] >= 10.0 and t <= peak_delay + 0.033 and
                (wants_air or placing_block) and tz >= 1.60)
        move = steer(me, tx - (0.03 if placing_block else 0.10), ty)
        if t > 0.36:
            move = avoid_partner(me, mate, (tx - 0.10, ty), 1.0)
        msg = APPROACH if wants_attack else RECEIVE

        if placing_block:
            block = contact(trajectory, me, move, jump, "block")
            if block and block[3] and abs(block[2][1]) <= 0.55:
                return self._return(move, msg, jump, {"action": "block"})

        spike = contact(trajectory, me, move, jump, "spike") if (jump or not me["on_ground"]) else None
        if spike and spike[3]:
            shot = attack_shot(spike, state, wind, True)
            if shot:
                return self._return(move, msg, jump, shot)

        if overpass:
            return self._return(move, msg, jump)

        setting = contact(trajectory, me, move, jump, "set")
        if setting and setting[3]:
            can_wait_for_air = (wants_air and 0.07 < air[0] < 0.33 and
                                (jump or me["vz"] > 0.0))
            if not can_wait_for_air or contact(trajectory, me, move, jump, "none"):
                if touches < 2:
                    shot = pass_shot(setting[0], mate, wind)
                    if shot:
                        return self._return(move, msg, jump, shot)
                shot = attack_shot(setting, state, wind, False)
                if shot:
                    return self._return(move, msg, jump, shot)
                return self._return(move, msg, jump, {
                    "action": "set", "aim_x": 1.0, "aim_y": (4.0 - ball["y"]) * 0.16,
                    "aim_z": 1.1, "power": 1.0, "msg": SETTING,
                })

        if (ground is None and me["on_ground"] and not jump and not me["recovering"]
                and not me["bonked"] and me["stamina"] >= 17.0 and me["dive_cd"] <= 0.015
                and (air is None or air[0] > 0.27)):
            for point in trajectory[3:17:4]:
                _, x, y, z = point[:4]
                if z > 1.9 or x > 7.9:
                    continue
                dive_move = direction(x - me["x"], y - me["y"])
                if math.hypot(*dive_move) > 0.1 and contact(
                        trajectory, me, dive_move, False, "none", 19, dive=True):
                    return self._return(dive_move, msg, False, {"action": "dive"})

        return self._return(move, msg, jump)
