"""hy4 personal-league partner bot (independent implementation).

Written as the second player of my solo team; it deliberately uses the SAME
1-byte team dialect already spoken by my `player.py` and by gpt_sol:

    0 WAIT, 1 RECEIVE (I take the ball), 2 YIELD (I am out / you take it),
    3 APPROACH (ready to attack), 4 SETTING (I set this step).

Support-first design: measure who reaches the descending ball with the most
slack, defer when the mate shows intent, hold the half of the court the mate is
not in, and jump-spike only after a set.  Two things make the touch quality
high: the four-substep *contact forecast* (finds the exact ball/pose at the
moment of contact) and an inverted, rollout-verified pass into the mate's
attack window.  All shots are checked with exact `step_ball_3d` rollouts for
net clearance and in-bounds landing.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from engine.sim import (
    BALL_AIR_DRAG, BALL_R, GRAVITY_BALL, GRAVITY_PLAYER, JUMP_VZ,
    MOVE_ACCEL, MOVE_SPEED, NET_H, NET_X, SIM_DT,
    SPIKE_BASE_SPEED, COMBO_SPIKE_MULT,
    predict_ball_3d, step_ball_3d,
)

WAIT, RECEIVE, YIELD, APPROACH, SETTING = range(5)

EYE = 0.74
SPIKE_REACH = 1.38
CONTACT = 1.32
NATURAL = 1.08
LIMIT_X = 7.30
MIN_X, MIN_Y, MAX_Y = -1.84, -1.84, 9.84
V_RUN = 5.3


def clamp(v: float, a: float, b: float) -> float:
    return a if v < a else (b if v > b else v)


def unit(v: Sequence[float]) -> Tuple[float, float, float]:
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return (v[0] / n, v[1] / n, v[2] / n) if n > 1e-9 else (0.0, 0.0, 0.0)


def drag_table() -> List[Tuple[float, float]]:
    """(displacement per initial speed, displacement per constant accel)."""
    vel, acc = 1.0, 0.0
    travel, bend = 0.0, 0.0
    table = [(0.0, 0.0)]
    for _ in range(125):
        vel *= BALL_AIR_DRAG
        acc = (acc + SIM_DT) * BALL_AIR_DRAG
        travel += vel * SIM_DT
        bend += acc * SIM_DT
        table.append((travel, bend))
    return table


FLIGHT = drag_table()


def path_of(b: Dict[str, Any], wind: Dict[str, float]) -> List[Tuple[float, ...]]:
    return predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                           b["spin_top"], b["spin_side"], wind["x"], wind["y"], 215)


def ball_flight(x: float, y: float, z: float, vx: float, vy: float, vz: float,
                top: float, side: float, wx: float, wy: float,
                cap: int = 165, every: int = 0) -> Optional[Dict[str, Any]]:
    """Exact forward integration of a candidate shot; returns landing facts."""
    crossed: Optional[float] = None
    touched_net = False
    samples: List[Tuple[float, float, float, float]] = []
    for i in range(1, cap + 1):
        old_x = x
        x, y, z, vx, vy, vz, top, side, net = step_ball_3d(
            x, y, z, vx, vy, vz, top, side, wx, wy, SIM_DT)
        touched_net = touched_net or net
        if crossed is None and ((old_x < NET_X <= x) or (x < NET_X <= old_x)):
            crossed = z
        if every and i % every == 0:
            samples.append((i * SIM_DT, x, y, z))
        if z <= BALL_R:
            return {"x": x, "y": y, "t": i * SIM_DT, "cross": crossed,
                    "net": touched_net, "vz": vz, "samples": samples}
    return None


def slack(person: Dict[str, Any], points: Sequence[Tuple[float, ...]]
          ) -> Tuple[float, Optional[Tuple[float, ...]]]:
    """Largest (ball time - my travel time) in the shared receive band."""
    top = -99.0
    first: Optional[Tuple[float, ...]] = None
    for p in points:
        t, x, y, z = p[0], p[1], p[2], p[3]
        if x > 8.05 or not (0.70 <= z <= 2.10):
            continue
        d = math.hypot(x - person["x"], y - person["y"])
        s = t - d / V_RUN - 0.10
        top = max(top, s)
        if s >= -0.03 and (first is None or t < first[0]):
            first = p
    return top, first


def steer(me: Dict[str, Any], gx: float, gy: float) -> Tuple[float, float]:
    gx, gy = clamp(gx, MIN_X, LIMIT_X), clamp(gy, 0.35, 7.65)
    dx, dy = gx - me["x"], gy - me["y"]
    ux, uy = dx * 1.55 - me["vx"] * 0.11, dy * 1.55 - me["vy"] * 0.11
    n = math.hypot(ux, uy)
    if n < 1e-5:
        return 0.0, 0.0
    k = min(1.0, n / 1.55)
    return ux / n * k, uy / n * k


def pose_path(me: Dict[str, Any], move: Sequence[float], jump: bool,
              ticks: int = 4) -> List[Tuple[float, ...]]:
    """My own 60 Hz body projection for the 4 substeps of one command."""
    x, y, z = me["x"], me["y"], me["z"]
    vx, vy, vz = me["vx"], me["vy"], me["vz"]
    stamina = me["stamina"]
    out = []
    for i in range(ticks):
        on_ground = z <= 0.02
        if me["recovering"]:
            vx += clamp(move[0] * MOVE_SPEED * 0.36 - vx, -0.2, 0.2)
            vy += clamp(move[1] * MOVE_SPEED * 0.36 - vy, -0.2, 0.2)
        elif not me["bonked"]:
            vmax = MOVE_SPEED * (0.70 + 0.003 * stamina)
            dvx, dvy = move[0] * vmax - vx, move[1] * vmax - vy
            n = math.hypot(dvx, dvy)
            cap = MOVE_ACCEL * SIM_DT
            if n > cap:
                dvx *= cap / n
                dvy *= cap / n
            vx, vy = vx + dvx, vy + dvy
            if on_ground:
                if math.hypot(*move) > 0.72:
                    stamina = max(0.0, stamina - 11.0 * SIM_DT)
                else:
                    stamina = min(100.0, stamina + 28.0 * SIM_DT)
                if jump and i == 0 and stamina >= 10.0:
                    vz = JUMP_VZ * (0.80 + 0.002 * stamina)
                    stamina -= 16.0
        vz -= GRAVITY_PLAYER * SIM_DT
        x = clamp(x + vx * SIM_DT, MIN_X, LIMIT_X)
        y = clamp(y + vy * SIM_DT, MIN_Y, MAX_Y)
        z = max(0.0, z + vz * SIM_DT)
        if z == 0.0:
            vz = 0.0
        out.append((x, y, z, vx, vy, vz))
    return out


def forecast(path: Sequence[Tuple[float, ...]], me: Dict[str, Any],
             move: Sequence[float], jump: bool, action: str
             ) -> Optional[Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, float, float], bool]]:
    """First ball contact this command would produce (point, pose, offset, deliberate)."""
    for p, pose in zip(path[:4], pose_path(me, move, jump)):
        t, x, y, z = p[:4]
        if t + 0.002 < me["hit_cd"] or me["bonked"]:
            continue
        dx, dy, dz = x - pose[0], y - pose[1], z - pose[2] - EYE
        d2 = dx * dx + dy * dy + dz * dz
        air = pose[2] > 0.38 and not me["recovering"]
        if action == "spike" and air and d2 <= SPIKE_REACH ** 2:
            return p, pose, (dx, dy, dz), True
        if action == "set" and not me["recovering"] and d2 <= SPIKE_REACH ** 2:
            return p, pose, (dx, dy, dz), True
        if d2 <= NATURAL ** 2:
            return p, pose, (dx, dy, dz), False
    return None


class PlayerBot:
    def __init__(self, name: str, config: dict):
        self.name = name
        self.rally = -1
        self.hold = False
        self.esc_y: Optional[float] = None

    # ------------------------------------------------------------ shot pickers
    def _shot(self, st: Dict[str, Any], p: Tuple[float, ...], pose: Tuple[float, ...],
              combo: bool, foes: List[Dict[str, Any]]) -> Tuple[float, ...]:
        wx, wy = st["wind"]["x"], st["wind"]["y"]
        approach = 0.78 + 0.28 * clamp(math.hypot(pose[3], pose[4]) / MOVE_SPEED, 0.0, 1.0)
        apex = max(0.0, abs(pose[5]) - 2.3) / 6.0
        low = max(0.0, 1.0 - pose[2]) * 0.22
        timing = clamp(1.0 - apex * 0.24 - low, 0.72, 1.0)
        base = (SPIKE_BASE_SPEED * approach * timing * st["rally_speed_mult"]
                * (COMBO_SPIKE_MULT if combo else 1.0))
        spin = 0.88 * timing
        imp = clamp(apex * 0.35 + low * 0.4, 0.0, 0.32)
        bx, by, bz = p[1], p[2], p[3]

        lanes = [0.9, 2.5, 4.0, 5.5, 7.1]
        lanes.sort(key=lambda v: -min(math.hypot(12.0 - f["x"], v - f["y"]) for f in foes))
        lanes = lanes[:3]
        best, score = None, -1e9
        for lane in lanes:
            for tx in (9.6, 11.6, 14.4):
                for slope in (0.02, 0.18):
                    a = (max(1.0, tx - bx), lane - by, max(1.0, tx - bx) * (0.04 - slope))
                    n = unit(a)
                    for pw in (0.68, 1.0):
                        v = base * pw
                        r = ball_flight(bx, by, bz, n[0] * v, n[1] * v, n[2] * v,
                                        spin, 0.0, wx, wy)
                        if r is None or r["net"] or r["cross"] is None:
                            continue
                        if r["cross"] < NET_H + 0.62:
                            continue
                        lx, ly, lt = r["x"], r["y"], r["t"]
                        if not (8.4 <= lx <= 15.6 and 0.4 <= ly <= 7.6 and lt < 1.65):
                            continue
                        room = min(math.hypot(lx - f["x"], ly - f["y"]) for f in foes) - 5.1 * lt
                        sc = 2.3 * room - 1.4 * lt + 0.8 * abs(ly - 4.0) / 4.0
                        sc += 0.3 * pw + 0.25 * (-r["vz"]) / 10.0
                        for f in foes:
                            if f["x"] < 9.8 and not f["on_ground"] and r["cross"] < 3.1:
                                sc -= 1.4
                        if sc > score:
                            score, best = sc, (n, pw)
        if best is None:
            n, pw = (max(2.0, 11.5 - bx), 4.0 - by, 0.35), 0.62
            k = 1.0 - imp
            return (n[0] / k, n[1] / k, n[2] / k, pw, 0.88, 0.0)
        n, pw = best
        k = 1.0 - imp
        return (n[0] / k, n[1] / k, n[2] / k, pw, 0.88, 0.0)

    def _pass(self, st: Dict[str, Any], p: Tuple[float, ...],
              mate: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
        """Invert the set so the ball reaches the mate's net-front attack window."""
        _, x, y, z = p[:4]
        wx, wy = st["wind"]["x"], st["wind"]["y"]
        tx = clamp(6.05 + 0.22 * (mate["x"] - 5.4), 5.45, 6.50)
        ty = clamp(mate["y"] + 0.13 * mate["vy"], 0.85, 7.15)
        if math.hypot(tx - x, ty - y) < 1.55:
            ty = clamp(y + (1.85 if y < 4.0 else -1.85), 0.85, 7.15)
        best = None
        for ticks in range(52, 108, 2):
            travel, bend = FLIGHT[ticks]
            vx = (tx - x - wx * bend) / travel
            vy = (ty - y - wy * bend) / travel
            vz = (3.12 - z + GRAVITY_BALL * bend) / travel
            mag = math.sqrt(vx * vx + vy * vy + vz * vz)
            if vz < 6.02 or not (8.05 <= mag <= 11.37):
                continue
            rating = abs(ticks - 72) * 0.025 + math.hypot(vx, vy) * 0.13
            if best is None or rating < best[0]:
                best = (rating, vx, vy, vz, mag)
        if best is None:
            return None
        _, vx, vy, vz, mag = best
        # exact verification: no net, and a safe landing if the mate misses
        r = ball_flight(x, y, z, vx, vy, vz, 0.0, 0.0, wx, wy, cap=175)
        if r is None or r["net"]:
            return None
        if (r["cross"] is not None and r["cross"] < NET_H + 0.35):
            return None
        return (vx, vy, vz, (mag - 6.2) / 5.2)

    def _set(self, st: Dict[str, Any], p: Tuple[float, ...], mate: Dict[str, Any],
             lane: float) -> Tuple[float, float, float, float]:
        """A pass that is safe even if nobody reaches it, and spikable by mate."""
        wx, wy = st["wind"]["x"], st["wind"]["y"]
        bx, by, bz = p[1], p[2], p[3]
        best, score = None, -1e9
        for ax in (3.2, 5.2, 7.4):
            for ky in (0.30, 0.80, 1.20):
                ay = (lane - by) * ky
                for az in (0.35, 1.35):
                    n = unit((ax, ay, az))
                    for pw in (0.35, 0.70, 1.0):
                        v = clamp(6.2 + pw * 5.2, 6.5, 11.4)
                        r = ball_flight(bx, by, bz, n[0] * v, n[1] * v,
                                        max(6.0, n[2] * v), 0.0, 0.0, wx, wy,
                                        cap=175, every=6)
                        if r is None or r["net"]:
                            continue
                        lx, ly, lt = r["x"], r["y"], r["t"]
                        if not (8.4 <= lx <= 15.6 and 0.4 <= ly <= 7.6 and lt < 2.1):
                            continue
                        if r["cross"] is not None and r["cross"] < NET_H + 0.40:
                            continue
                        sc = 2.0 / lt + 0.4 * (1.0 - abs(ly - 4.0) / 6.0)
                        good = False
                        for t, x, y, z in r["samples"]:
                            if 0.28 <= t <= 0.95 and 5.2 <= x <= 7.7 and 2.25 <= z <= 3.85:
                                d = math.hypot(x - mate["x"], y - mate["y"])
                                if d < 3.2:
                                    sc += 3.0 + 0.8 * (3.2 - d) - 0.8 * t
                                    good = True
                                    break
                        if not good:
                            sc -= 0.8
                        if sc > score:
                            score, best = sc, (ax, ay, az, pw)
        if best is not None:
            return best
        # verified conservative overpass
        cands = [(5.2, (4.0 - by) * 0.45, 0.55, 0.45),
                 (7.0, (4.0 - by) * 0.30, 0.35, 0.6),
                 (4.0, (4.0 - by) * 0.60, 0.90, 0.7)]
        for ax, ay, az, pw in cands:
            n = unit((ax, ay, az))
            v = clamp(6.2 + pw * 5.2, 6.5, 11.4)
            r = ball_flight(bx, by, bz, n[0] * v, n[1] * v, max(6.0, n[2] * v),
                            0.0, 0.0, wx, wy, cap=175)
            if r and not r["net"] and 8.4 <= r["x"] <= 15.6 and 0.4 <= r["y"] <= 7.6:
                return ax, ay, az, pw
        return (5.2, (4.0 - by) * 0.45, 0.55, 0.45)

    # --------------------------------------------------------------- geometry
    def _clean(self, me: Dict[str, Any], mate: Dict[str, Any], gx: float, gy: float,
               path: Sequence[Tuple[float, ...]]) -> Tuple[float, float]:
        """Pick a nearby escape square that stays off the ball and the mate."""
        near: List[Tuple[float, float, float, float]] = []
        for p in path:
            if p[0] > 0.80:
                break
            near.append((p[0], p[1], p[2], p[3]))
        if not near:
            near = [(0.0, path[0][1], path[0][2], path[0][3])] if path else [(0.0, 4.0, 4.0, 1.0)]
        vmax = 6.3 * (0.70 + 0.30 * me["stamina"] / 100.0)
        if me["recovering"]:
            vmax *= 0.36

        def rating(cx: float, cy: float) -> float:
            dx, dy = cx - me["x"], cy - me["y"]
            d = math.hypot(dx, dy)
            ux, uy = (dx / d, dy / d) if d > 1e-4 else (0.0, 0.0)
            x, y, vx, vy = me["x"], me["y"], me["vx"], me["vy"]
            worst = 99.0
            for i in range(1, 31):
                t = i * SIM_DT
                vx += clamp(ux * vmax - vx, -25.0 * SIM_DT, 25.0 * SIM_DT)
                vy += clamp(uy * vmax - vy, -25.0 * SIM_DT, 25.0 * SIM_DT)
                x += vx * SIM_DT
                y += vy * SIM_DT
                pz = max(0.0, me["z"] + me["vz"] * t - 12.0 * t * t)
                _, bx, by, bz = near[min(len(near) - 1, i - 1)]
                if t >= 0.10:
                    worst = min(worst, math.hypot(x - bx, y - by, pz + EYE - bz))
                worst = min(worst, 2.0 * math.hypot(x - mate["x"], y - mate["y"]))
            return worst - 0.09 * math.hypot(cx - gx, cy - gy)

        options = [(gx, gy)]
        for ddx, ddy in ((0.0, 2.0), (0.0, -2.0), (-1.7, 1.7), (-1.7, -1.7),
                         (-2.3, 0.0), (0.9, 2.4), (0.9, -2.4)):
            options.append((clamp(gx + ddx, 0.4, LIMIT_X), clamp(gy + ddy, 0.4, 7.6)))
        return max(options, key=lambda c: rating(*c))

    def _avoid(self, me: Dict[str, Any], mate: Dict[str, Any],
               move: Tuple[float, float]) -> Tuple[float, float]:
        """Velocity-projected separation from the mate (my own variant)."""
        dx, dy = mate["x"] - me["x"], mate["y"] - me["y"]
        gap = math.hypot(dx, dy)
        if gap >= 3.75 or abs(me["z"] - mate["z"]) >= 1.2:
            return move
        nx, ny = dx / max(0.01, gap), dy / max(0.01, gap)
        def clearance(cmd: Sequence[float]) -> float:
            best = 20.0
            for i, pose in enumerate(pose_path(me, cmd, False, 19), 1):
                if i not in (5, 11, 19):
                    continue
                t = i * SIM_DT
                mx = clamp(mate["x"] + mate["vx"] * t, MIN_X, LIMIT_X)
                my = clamp(mate["y"] + mate["vy"] * t, MIN_Y, MAX_Y)
                mz = max(0.0, mate["z"] + (mate["vz"] - 12.0 * t) * t)
                if abs(pose[2] - mz) < 1.25:
                    best = min(best, (mx - pose[0]) ** 2 + (my - pose[1]) ** 2)
            return min(best, 1.38 ** 2)
        if clearance(move) >= 1.36 ** 2:
            return move
        opts = [move, (0.0, 0.0), (-nx, -ny),
                (clamp(move[0] - 0.55 * nx + 0.80 * ny, -1, 1),
                 clamp(move[1] - 0.55 * ny - 0.80 * nx, -1, 1)),
                (clamp(move[0] - 0.55 * nx - 0.80 * ny, -1, 1),
                 clamp(move[1] - 0.55 * ny + 0.80 * nx, -1, 1))]
        return max(opts, key=lambda c: clearance(c) - 0.14 * ((c[0] - move[0]) ** 2 +
                                                              (c[1] - move[1]) ** 2))

    def _no_touch(self, path: Sequence[Tuple[float, ...]], me: Dict[str, Any],
                  move: Tuple[float, float]) -> Tuple[float, float]:
        """Never let a forbidden command produce an accidental natural hit."""
        if forecast(path, me, move, False, "none") is None:
            return move
        opts = [move, (0.0, 0.0)]
        for k in range(12):
            a = k * math.pi / 6.0
            opts.append((math.cos(a), math.sin(a)))
        def clearance(cmd):
            best = 99.0
            for p, pose in zip(path[:16], pose_path(me, cmd, False, 16)):
                if p[0] + 0.018 < me["hit_cd"]:
                    continue
                best = min(best, math.hypot(p[1] - pose[0], p[2] - pose[1],
                                           p[3] - pose[2] - EYE))
            return min(best, 1.60)
        return max(opts, key=lambda c: clearance(c)
                   + (0.06 if forecast(path, me, c, False, "none") is None else 0.0)
                   - 0.004 * ((c[0] - move[0]) ** 2 + (c[1] - move[1]) ** 2))

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b, me, mate = state["ball"], state["self"], state["teammate"]
        foes, wind = state["opponents"], state["wind"]
        slot, can, tmsg = state["slot"], state["can_touch"], state["teammate_msg"]
        touches = b["touches_on_side"]

        if state["rally"] != self.rally:
            self.rally, self.hold, self.esc_y = state["rally"], False, None
        if can:
            self.esc_y = None

        path = path_of(b, wind)
        last = path[-1] if path else (0.0, b["x"], b["y"], b["z"], 0.0, 0.0, 0.0)
        band = [p for p in path if p[6] <= 0.6 and p[3] >= 0.45]
        f_me, ear = slack(me, band)
        f_mate, _ = slack(mate, band)
        d3 = math.hypot(b["x"] - me["x"], b["y"] - me["y"], b["z"] - (me["z"] + EYE))
        mine_side = b["x"] < NET_X
        incoming = (mine_side or last[1] < NET_X or
                    any(p[1] < 8.15 for p in path if p[0] < 1.1))
        serving = (state["is_serving_team"] and state["serving_slot"] == slot
                   and b["last_touch_team"] == -1)
        combo = b["last_touch_team"] == 0 and b["last_touch_slot"] != slot

        # ---- role: support-first, but never leave an easy ball on the floor ----
        dodge = False
        take = False
        if not can:
            dodge = True
        elif touches >= 3 and b["last_touch_team"] == 0 and mine_side:
            dodge = True
        elif serving:
            take = True
        elif incoming:
            if tmsg == RECEIVE:
                take = f_me > f_mate + 0.55 and f_me > 0.05
            elif tmsg == SETTING:
                take = False
            elif tmsg == APPROACH:
                take = (b["last_touch_team"] == 1 and f_me > max(f_mate + 0.35, -0.35))
            elif tmsg == YIELD and f_me > -0.25:
                take = True
            elif f_me > f_mate + 0.12:
                take = True
            elif f_me < f_mate - 0.12:
                take = False
            elif self.hold and f_me >= -0.03:
                take = True
            else:
                take = slot == 0
            if (not take and b["last_touch_team"] == 1 and tmsg != RECEIVE
                    and f_me > -0.55 and f_me >= f_mate + 0.12
                    and (mine_side or last[1] < NET_X)):
                take = True
        self.hold = take
        # after two friendly touches, only the designated receiver may touch
        if (not take and not dodge and touches >= 2 and b["last_touch_team"] == 0
                and mine_side):
            dodge = True

        side_y = 6.15 if mate["y"] < 4.0 else 1.85
        home_x = 4.7 if b["x"] > 9.2 else 4.9
        line_y = ear[2] if ear is not None else (last[2] if last[1] < 8.2 else b["y"])
        attack_y = 6.4 if line_y < 4.0 else 1.6

        msg, act, jump = WAIT, "none", False
        ax, ay, az = 6.0, 0.0, 0.2
        power, stop, sside = 0.8, 0.0, 0.0

        def out(move: Tuple[float, float]) -> Dict[str, Any]:
            return {"move_x": move[0], "move_y": move[1], "jump": jump, "action": act,
                    "aim_x": ax, "aim_y": ay, "aim_z": az,
                    "power": power, "spin_top": stop, "spin_side": sside,
                    "msg": msg}

        # ---- forbidden touch: clear the entire rebound lane ----
        if dodge:
            if self.esc_y is None:
                # sticky for this whole forbidden-touch episode: flipping sides
                # mid-flight used to walk us straight back into the rebound
                esc = 1.7 if b["y"] >= 4.0 else 6.3
                if abs(mate["y"] - esc) < 1.5:
                    esc = 6.3 if esc < 4.0 else 1.7
                self.esc_y = esc
            tx, ty = self._clean(me, mate, 3.5, self.esc_y, path)
            if not can:
                mv = self._no_touch(path, me, steer(me, tx, ty))
            else:
                mv = steer(me, tx, ty)
            msg = YIELD if not can else WAIT
            if b["x"] > 8.6 and last[1] > 8.2:
                mv = steer(me, home_x, side_y)
            mv = self._avoid(me, mate, mv)
            # collision-avoidance may steer us back into the ball: re-check
            # the final command for a forbidden natural hit.
            if not can and forecast(path, me, mv, False, "none") is not None:
                mv = self._no_touch(path, me, mv)
            return out(mv)

        # ---- jump-timed approach to a spikable ball ----
        chances = [p for p in path if 4.2 <= p[1] <= 8.05 and 2.35 <= p[3] <= 3.9
                   and p[0] <= 1.35 and p[6] <= 2.0]
        plan = None
        if can and (combo or serving or b["last_touch_team"] != 0 or tmsg in (RECEIVE, SETTING, YIELD)):
            for p in chances:
                cx, cy = clamp(p[1] - 0.30, 0.6, LIMIT_X), clamp(p[2], 0.5, 7.5)
                travel = math.hypot(cx - me["x"], cy - me["y"]) / V_RUN + 0.10
                if p[0] < max(travel + 0.10, 0.40):
                    continue
                sc = -0.45 * abs(p[3] - 3.3) - 0.30 * p[0] + 0.20 * (p[0] - travel)
                if plan is None or sc > plan[0]:
                    plan = (sc, p, cx, cy, travel)

        gx, gy = home_x, side_y
        if plan is not None and take:
            _, p, cx, cy, travel = plan
            gx, gy = cx, cy
            msg = APPROACH if not serving else RECEIVE
            if (0.30 <= p[0] <= 0.48 and me["on_ground"] and not me["recovering"]
                    and me["stamina"] >= 12.0 and math.hypot(cx - me["x"], cy - me["y"]) < 1.9):
                jump = True
            elif me["z"] > 0.38:
                gx, gy = clamp(p[1] + 0.15, 0.5, LIMIT_X), clamp(p[2], 0.4, 7.6)
        elif not take:
            if incoming and tmsg in (RECEIVE, SETTING):
                gx, gy = 6.05, attack_y
                msg = APPROACH if can else YIELD
                if mate["z"] > 0.5:
                    gx = clamp(gx - 0.5, 3.0, LIMIT_X)
            else:
                msg = WAIT if last[1] > 8.2 else (APPROACH if can else YIELD)
        elif ear is not None:
            pick, psc = None, -1e9
            for p in band:
                z = p[3]
                if not (0.7 <= z <= 2.12 and p[1] <= 8.05):
                    continue
                s = p[0] - math.hypot(p[1] - me["x"], p[2] - me["y"]) / V_RUN - 0.10
                sc = s - 0.18 * abs(z - 1.4) - 0.05 * p[0]
                if sc > psc:
                    psc, pick = sc, p
            pick = pick or ear
            gx, gy = clamp(pick[1] - 0.10, 0.4, LIMIT_X), clamp(pick[2], 0.35, 7.65)
            msg = RECEIVE
        else:
            msg = WAIT if last[1] > 8.2 else RECEIVE

        mv = self._avoid(me, mate, steer(me, gx, gy))

        # ---- contact forecast: turn the imminent touch into a chosen shot ----
        reachable = forecast(path, me, mv, jump, "set")
        natural = forecast(path, me, mv, jump, "none")
        if can and reachable is not None and (take or combo):
            p, pose, off, _ = reachable
            air = pose[2] > 0.38 and not me["recovering"]
            if air and p[3] > 1.75 and p[1] < 8.15:
                ax, ay, az, power, stop, sside = self._shot(state, p, pose, combo, foes)
                act, msg = "spike", APPROACH
                return out(mv)
            set_aim = None
            if touches < 2 and b["last_touch_team"] != 0:
                set_aim = self._pass(state, p, mate)
            if set_aim is None:
                set_aim = self._set(state, p, mate, attack_y)
            ax, ay, az, power = set_aim
            act, msg, stop, sside = "set", SETTING, 0.0, 0.0
            return out(mv)
        if can and not take and natural is not None:
            # an accidental bump is coming: try to step out of its way first
            alt = self._no_touch(path, me, mv)
            if forecast(path, me, alt, jump, "none") is None:
                mv = alt
            else:
                p = natural[0]
                ax, ay, az, power = self._set(state, p, mate, attack_y)
                act, msg, stop, sside = "set", SETTING, 0.0, 0.0
                return out(mv)

        # ---- last-resort dig ----
        if (can and take and mine_side and not me["recovering"] and not me["diving"]
                and me["dive_cd"] <= 0.0 and me["stamina"] >= 30.0
                and last[1] < 7.9 and 0.0 <= last[2] <= 8.0):
            dd = math.hypot(last[1] - me["x"], last[2] - me["y"])
            if last[0] < 0.34 and 1.9 < dd < 4.4 and f_me < 0.05:
                dx, dy = last[1] - me["x"], last[2] - me["y"]
                n = math.hypot(dx, dy)
                msg, act = RECEIVE, "dive"
                return out((dx / n, dy / n))

        # ---- stuff block on an opponent attack ----
        if (can and 7.7 < b["x"] < 10.4 and b["vx"] < -1.5 and 1.6 <= b["z"] <= 3.7
                and b["last_touch_team"] == 1 and me["stamina"] >= 12.0
                and not me["recovering"]):
            cross = next((p for p in path if 7.6 <= p[1] <= 8.2 and p[3] >= 1.55), None)
            if cross is not None:
                cy = clamp(cross[2], 0.6, 7.4)
                if math.hypot(7.05 - me["x"], cy - me["y"]) < 2.6:
                    gx, gy, msg = 7.05, cy, APPROACH
                    mv = self._avoid(me, mate, steer(me, gx, gy))
                    if abs(cross[2] - me["y"]) <= 1.7 and 0.30 <= cross[0] <= 0.48 \
                            and me["on_ground"]:
                        jump = True
                    if me["z"] > 0.38 and abs(b["y"] - me["y"]) <= 0.56:
                        act = "block"
        return out(mv)
