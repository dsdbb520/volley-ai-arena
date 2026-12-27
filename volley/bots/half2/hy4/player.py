"""Team_2 / hy4 -- 3D 2v2 beach-volleyball player bot.

Design goals (in priority order):
  1. Never lose a point to a rules error (double hit / 4 touch / out / timeout).
  2. Exact-physics interception: use engine.sim to predict the incoming ball and
     steer to a reachable contact point with a feasible-time comparison to mate.
  3. Controlled first touch (`set`, verified by rollout to be an in-bounds
     overpass) placed so that the mate can jump for a +22% combo spike.
  4. Ballistic-inversion spike / serve: search aim+power+topspin with exact
     step_ball_3d rollouts, land in bounds, clear the net, aim at open space.
  5. 1-byte coordination protocol agreed with gpt_sol:
     0 routine, 1 I receive, 2 I yield / just touched, 3 I prepare attack,
     4 I issue a set this step.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    BALL_R,
    NET_H,
    NET_X,
    SIM_DT,
    predict_ball_3d,
    step_ball_3d,
)

DEC_DT = 4.0 / 60.0
CENTER_Z = 0.74
SET_REACH = 1.38
NAT_REACH = 1.08
MAX_PX = 7.30
SPIKE_SPD = 14.4
COMBO_MULT = 1.22


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _rollout(x: float, y: float, z: float, vx: float, vy: float, vz: float,
             st: float, ss: float, wx: float, wy: float,
             max_steps: int = 165, sample: bool = False) -> Optional[Dict[str, Any]]:
    """Exact ball rollout until sand; returns landing / net / sampled path."""
    hit_net = False
    net_z: Optional[float] = None
    pts: List[Tuple[float, float, float, float]] = []
    for i in range(1, max_steps + 1):
        px = x
        nx, ny, nz, vx, vy, vz, st, ss, hn = step_ball_3d(
            x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT)
        if hn:
            hit_net = True
        if net_z is None and ((px < NET_X <= nx) or (nx < NET_X <= px)):
            net_z = nz
        x, y, z = nx, ny, nz
        if sample and i % 6 == 0:
            pts.append((i * SIM_DT, x, y, z))
        if z <= BALL_R:
            return {"x": x, "y": y, "t": i * SIM_DT, "net_z": net_z,
                    "hit_net": hit_net, "vx": vx, "vy": vy, "vz": vz, "pts": pts}
    return None


def _drag_table() -> List[Tuple[float, float]]:
    """(displacement per initial speed, displacement per constant accel)."""
    vel, acc, travel, bend = 1.0, 0.0, 0.0, 0.0
    table = [(0.0, 0.0)]
    for _ in range(125):
        vel *= 0.9982
        acc = (acc + SIM_DT) * 0.9982
        travel += vel * SIM_DT
        bend += acc * SIM_DT
        table.append((travel, bend))
    return table


_FLIGHT = _drag_table()


def _target_pass(state: Dict[str, Any], b: Dict[str, Any],
                 mate: Dict[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    """Invert a set into the mate's net-front combo-spike window."""
    x, y, z = b["x"], b["y"], b["z"]
    wx, wy = state["wind"]["x"], state["wind"]["y"]
    tx = _clamp(6.05 + 0.22 * (mate["x"] - 5.4), 5.45, 6.50)
    ty = _clamp(mate["y"] + 0.13 * mate["vy"], 0.85, 7.15)
    if math.hypot(tx - x, ty - y) < 1.55:
        ty = _clamp(y + (1.85 if y < 4.0 else -1.85), 0.85, 7.15)
    best = None
    for ticks in range(52, 108, 2):
        travel, bend = _FLIGHT[ticks]
        vx = (tx - x - wx * bend) / travel
        vy = (ty - y - wy * bend) / travel
        vz = (3.12 - z + 12.2 * bend) / travel
        mag = math.sqrt(vx * vx + vy * vy + vz * vz)
        if vz < 6.02 or not (8.05 <= mag <= 11.37):
            continue
        rating = abs(ticks - 72) * 0.025 + math.hypot(vx, vy) * 0.13
        if best is None or rating < best[0]:
            best = (rating, vx, vy, vz, mag)
    if best is None:
        return None
    _, vx, vy, vz, mag = best
    r = _rollout(x, y, z, vx, vy, vz, 0.0, 0.0, wx, wy, max_steps=175)
    if r is None or r["hit_net"]:
        return None
    if r["net_z"] is not None and r["net_z"] < NET_H + 0.35:
        return None
    return (vx, vy, vz, (mag - 6.2) / 5.2)


def _body_path(me: Dict[str, Any], move: Tuple[float, float],
               jump: bool) -> List[Tuple[float, ...]]:
    """My own 60 Hz body projection for the 4 substeps of one decision."""
    x, y, z = me["x"], me["y"], me["z"]
    vx, vy, vz = me["vx"], me["vy"], me["vz"]
    stamina = me["stamina"]
    out: List[Tuple[float, ...]] = []
    for i in range(4):
        on_ground = z <= 0.02
        if me["recovering"]:
            vx += _clamp(move[0] * 6.3 * 0.36 - vx, -0.2, 0.2)
            vy += _clamp(move[1] * 6.3 * 0.36 - vy, -0.2, 0.2)
        elif not me["bonked"]:
            vmax = 6.3 * (0.70 + 0.003 * stamina)
            dvx, dvy = move[0] * vmax - vx, move[1] * vmax - vy
            n = math.hypot(dvx, dvy)
            cap = 25.0 * SIM_DT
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
                    vz = 9.4 * (0.80 + 0.002 * stamina)
                    stamina -= 16.0
        vz -= 24.0 * SIM_DT
        x = _clamp(x + vx * SIM_DT, -1.84, 7.30)
        y = _clamp(y + vy * SIM_DT, -1.84, 9.84)
        z = max(0.0, z + vz * SIM_DT)
        if z == 0.0:
            vz = 0.0
        out.append((x, y, z, vx, vy, vz))
    return out


def _contact_forecast(pts: List[Tuple[float, ...]], me: Dict[str, Any]
                      ) -> Optional[Tuple[Tuple[float, ...], Tuple[float, ...]]]:
    """First controllable contact during this decision step (ball point, body pose)."""
    for p, pose in zip(pts[:4], _body_path(me, (0.0, 0.0), False)):
        if p[0] + 0.002 < me["hit_cd"] or me["bonked"]:
            continue
        dx, dy, dz = p[1] - pose[0], p[2] - pose[1], p[3] - pose[2] - CENTER_Z
        if dx * dx + dy * dy + dz * dz <= 1.38 ** 2:
            return p, pose
    return None


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.rally = -1
        self.claim = False
        self.last_tmsg = 0
        self.prev_can = True

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _feas(person: Dict[str, Any], pts: List[Tuple[float, ...]],
              zlo: float, zhi: float) -> Tuple[float, Optional[Tuple[float, ...]]]:
        """max slack f=t_ball-t_player over the shared candidate band."""
        best = -99.0
        earliest: Optional[Tuple[float, ...]] = None
        for p in pts:
            t, x, y, z = p[0], p[1], p[2], p[3]
            if not (zlo <= z <= zhi and x <= 8.05):
                continue
            d = math.hypot(x - person["x"], y - person["y"])
            tp = d / 5.3 + 0.10
            f = t - tp
            if f > best:
                best = f
            if f >= -0.03 and (earliest is None or t < earliest[0]):
                earliest = p
        return best, earliest

    @staticmethod
    def _move(me: Dict[str, Any], tx: float, ty: float, gain: float = 2.3) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 1e-5:
            return 0.0, 0.0
        s = min(1.0, d * gain)
        return dx / d * s, dy / d * s

    def _safe(self, tx: float, ty: float, me: Dict[str, Any], b: Dict[str, Any],
              traj: List[Tuple[float, ...]]) -> Tuple[float, float]:
        """Velocity-projected retreat: keep the whole run-out clear of the ball.

        Net rebounds hang right where the last toucher was standing, so it is
        not enough to check the *destination*: sample our accelerating path
        against the exact ball path over the first 0.5 s.
        """
        path = [(p[0], p[1], p[2], p[3]) for p in traj if p[0] <= 0.80]
        if not path:
            path = [(0.0, b["x"], b["y"], b["z"])]

        vmax = 6.3 * (0.70 + 0.30 * me["stamina"] / 100.0)
        if me["recovering"]:
            vmax *= 0.36

        def route_clear(gx: float, gy: float) -> float:
            dx, dy = gx - me["x"], gy - me["y"]
            d = math.hypot(dx, dy)
            ux, uy = (dx / d, dy / d) if d > 1e-4 else (0.0, 0.0)
            x, y = me["x"], me["y"]
            vx, vy = me["vx"], me["vy"]
            worst = 99.0
            for i in range(1, 31):
                t = i * SIM_DT
                vx += _clamp(ux * vmax - vx, -25.0 * SIM_DT, 25.0 * SIM_DT)
                vy += _clamp(uy * vmax - vy, -25.0 * SIM_DT, 25.0 * SIM_DT)
                x += vx * SIM_DT
                y += vy * SIM_DT
                pz = max(0.0, me["z"] + me["vz"] * t - 12.0 * t * t)
                k = min(len(path) - 1, i - 1)
                _, bx, by, bz = path[k]
                if t >= 0.10:
                    worst = min(worst, math.hypot(x - bx, y - by, (pz + CENTER_Z) - bz))
            return worst

        cands = [(tx, ty)]
        for ddx, ddy in ((0.0, 2.2), (0.0, -2.2), (-1.6, 1.8), (-1.6, -1.8),
                         (-2.2, 0.0), (1.0, 2.4), (1.0, -2.4), (-2.6, 2.6), (-2.6, -2.6)):
            cands.append((_clamp(tx + ddx, 0.4, MAX_PX), _clamp(ty + ddy, 0.4, 7.6)))
        best = (tx, ty)
        bsc = -1e9
        for cx, cy in cands:
            sc = route_clear(cx, cy) - 0.10 * math.hypot(cx - tx, cy - ty)
            if sc > bsc:
                bsc, best = sc, (cx, cy)
        return best

    # ------------------------------------------------------------ attack search
    def _search_spike(self, state: Dict[str, Any], b: Dict[str, Any], me: Dict[str, Any],
                      combo: bool, opps: List[Dict[str, Any]]) -> Tuple[float, ...]:
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        approach = math.hypot(me["vx"], me["vy"])
        mom = 0.78 + 0.28 * _clamp(approach / 6.3, 0.0, 1.0)
        apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - me["z"]) * 0.22
        timing = _clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        unit = SPIKE_SPD * mom * timing * state["rally_speed_mult"] * (COMBO_MULT if combo else 1.0)
        bx, by, bz = b["x"], b["y"], b["z"]
        st = 0.88 * timing
        imp = _clamp(apex_err * 0.35 + height_pen * 0.4, 0.0, 0.32)
        ox, oy, oz = bx - me["x"], by - me["y"], bz - (me["z"] + CENTER_Z)
        on = math.sqrt(ox * ox + oy * oy + oz * oz)

        # prefer open lanes: start from y values far from the opponents
        tys = [0.9, 2.4, 4.0, 5.6, 7.1]
        tys.sort(key=lambda v: -min(math.hypot(12.0 - o["x"], v - o["y"]) for o in opps))
        tys = tys[:4]
        targets = [(tx, ty) for tx in (9.3, 11.3, 13.3, 15.0) for ty in tys]
        slopes = (0.0, 0.11, 0.23)
        powers = (0.60, 0.80, 1.00)

        best: Optional[Tuple[float, ...]] = None
        best_sc = -1e9
        for tx, ty in targets:
            ddx = max(1.0, tx - bx)
            ddy = ty - by
            for slope in slopes:
                ax, ay, az = ddx, ddy, ddx * (0.04 - slope)
                m = math.sqrt(ax * ax + ay * ay + az * az)
                nx, ny, nz = ax / m, ay / m, az / m
                for pw in powers:
                    spd = unit * pw
                    r = _rollout(bx, by, bz, nx * spd, ny * spd, nz * spd, st, 0.0, wx, wy)
                    if r is None or r["hit_net"]:
                        continue
                    lx, ly, lt = r["x"], r["y"], r["t"]
                    if not (8.35 <= lx <= 15.65 and 0.35 <= ly <= 7.65 and lt < 1.7):
                        continue
                    if r["net_z"] is not None and r["net_z"] < NET_H + 0.68:
                        continue
                    d_opp = min(math.hypot(lx - o["x"], ly - o["y"]) for o in opps)
                    margin = d_opp - 5.1 * lt
                    sc = 2.4 * margin - 1.6 * lt
                    sc += 0.9 * (abs(ly - 4.0) / 4.0)
                    sc += 0.35 * (-r["vz"]) / 10.0
                    sc += 0.25 * pw
                    # blockers near the net punish low crossings; deep
                    # landings are much harder to stuff.
                    net_front = any(o["x"] < 10.6 for o in opps)
                    if net_front and r["net_z"] is not None and r["net_z"] < 3.85:
                        sc -= 0.45 * (3.85 - r["net_z"])
                    sc += 0.30 * (lx - 11.5) / 4.0
                    for o in opps:
                        if o["x"] < 9.8 and not o["on_ground"] and r["net_z"] is not None and r["net_z"] < 3.1:
                            sc -= 1.5
                    if sc > best_sc:
                        best_sc = sc
                        ux, uy, uz = (ox / on, oy / on, oz / on) if on > 1e-4 else (0.0, 0.0, 0.0)
                        k = 1.0 - imp
                        best = ((nx - ux * imp) / k, (ny - uy * imp) / k,
                                (nz - uz * imp) / k, pw, 0.88, 0.0)
        if best is not None:
            return best
        # conservative fallback: flat, soft, toward mid court
        k = 1.0 - imp
        return (max(2.0, 11.5 - bx) / k, (4.0 - by) / k, 0.3 / k, 0.62, 0.8, 0.0)

    def _search_set(self, state: Dict[str, Any], b: Dict[str, Any],
                    mate: Dict[str, Any], opps: List[Dict[str, Any]],
                    desired_y: float) -> Tuple[float, ...]:
        """Choose a set that (a) lands in-bounds on the far side if untouched,
        (b) offers the mate a net-front spikable ball, (c) is quick & low."""
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        bx, by, bz = b["x"], b["y"], b["z"]
        dys = (desired_y - by)
        best: Optional[Tuple[float, ...]] = None
        best_sc = -1e9
        for ax in (3.0, 5.0, 7.0):
            for k_y in (0.30, 0.75, 1.15):
                ay = dys * k_y
                for az in (0.35, 1.4):
                    m = math.sqrt(ax * ax + ay * ay + az * az)
                    ux, uy, uz = ax / m, ay / m, az / m
                    for pw in (0.35, 0.65, 1.0):
                        spd = _clamp(6.2 + pw * 5.2, 6.5, 11.4)
                        vx, vy = ux * spd, uy * spd
                        vz = max(6.0, uz * spd)
                        r = _rollout(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy,
                                     max_steps=175, sample=True)
                        if r is None or r["hit_net"]:
                            continue
                        lx, ly, lt = r["x"], r["y"], r["t"]
                        if not (8.35 <= lx <= 15.65 and 0.35 <= ly <= 7.65 and lt < 2.1):
                            continue
                        nz = r["net_z"]
                        if nz is not None and nz < NET_H + 0.40:
                            continue
                        sc = 2.0 / lt + 0.5 * (1.0 - abs(ly - 4.0) / 6.0)
                        d_opp = min(math.hypot(lx - o["x"], ly - o["y"]) for o in opps)
                        sc += 0.35 * (d_opp - 4.5 * lt)
                        # mate combo-spike opportunity near the net
                        opp_ok = False
                        for t, x, y, z in r["pts"]:
                            if 0.28 <= t <= 0.95 and 5.2 <= x <= 7.7 and 2.25 <= z <= 3.85:
                                d = math.hypot(x - mate["x"], y - mate["y"])
                                if d < 3.2:
                                    sc += 3.2 + 0.8 * (3.2 - d) - 0.8 * t
                                    opp_ok = True
                                    break
                        if not opp_ok:
                            sc -= 0.8
                        if sc > best_sc:
                            best_sc = sc
                            best = (ax, ay, az, pw)
        if best is not None:
            return best
        return (5.0, (desired_y - by) * 0.5, 0.35, 0.35)

    # ---------------------------------------------------------------- decide
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        slot = state["slot"]
        can = state["can_touch"]
        tmsg = state["teammate_msg"]
        touches = b["touches_on_side"]

        if state["rally"] != self.rally:
            self.rally = state["rally"]
            self.claim = False
            self.prev_can = can
        self.last_tmsg = tmsg

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wx, wy, 215)
        pts: List[Tuple[float, ...]] = traj
        land = traj[-1] if traj else (0.0, b["x"], b["y"], b["z"], 0.0, 0.0, 0.0)
        # descending-shared band (same口径 as mate)
        band = [p for p in pts if p[6] <= 0.6 and p[3] >= 0.45]
        f_me, ear_me = self._feas(me, band, 0.7, 2.1)
        f_mate, ear_mate = self._feas(mate, band, 0.7, 2.1)

        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2
                       + (b["z"] - (me["z"] + CENTER_Z)) ** 2)
        on_my = b["x"] < NET_X
        ball_to_us = (on_my or land[1] < NET_X or
                      any(p[1] < 8.15 for p in pts if p[0] < 1.1))
        serving = (state["is_serving_team"] and state["serving_slot"] == slot
                   and b["last_touch_team"] == -1)
        combo = (b["last_touch_team"] == 0 and b["last_touch_slot"] != slot)

        # ---------------- role assignment (dynamic, with hysteresis) ----------
        claim = False
        avoid = False
        if not can:
            avoid = True
        elif touches >= 3 and b["last_touch_team"] == 0 and on_my:
            avoid = True                      # 4-touch fault guard
        elif serving:
            claim = True
        elif ball_to_us:
            if tmsg == 1:
                claim = False
            elif tmsg in (2, 3) and f_me > -0.25:
                claim = True
            elif f_me > f_mate + 0.12:
                claim = True
            elif f_me < f_mate - 0.12:
                claim = False
            elif self.claim and f_me >= -0.03:
                claim = True
            else:
                claim = (slot == 0)
        self.claim = claim

        # ---------------- base / prep geometry -------------------------------
        if mate["y"] < 4.0:
            far_y, near_y = 6.3, 2.0
        else:
            far_y, near_y = 1.7, 6.0
        home_y = 2.0 if slot == 0 else 6.0
        if abs(mate["y"] - home_y) < 1.6:
            base_y = far_y
        else:
            base_y = home_y - 0.17 * (_clamp(b["y"], 0.0, 8.0) - 4.0)
        base_x = 4.45 if b["x"] > 9.2 else 4.85
        # empty attack lane: opposite side from the incoming ball line
        line_y = ear_me[2] if ear_me is not None else (land[2] if land[1] < 8.2 else b["y"])
        atk_y = 6.5 if line_y < 4.0 else 1.5
        atk_x = 6.08

        msg = 0
        act = "none"
        jmp = False
        aim_x, aim_y, aim_z = 6.0, 0.0, 0.2
        power, spin_top, spin_side = 0.8, 0.0, 0.0
        tx, ty = base_x, base_y

        # ---------------- immediate contact resolution -----------------------
        # highest priority: don't touch when forbidden
        if avoid:
            # After our own touch (or with 3 touches already) RETREAT off the
            # net-rebound lane: net bounces otherwise fall right back on us.
            esc_y = 1.6 if b["y"] >= 4.0 else 6.4
            if abs(mate["y"] - esc_y) < 1.5:
                esc_y = 6.4 if esc_y < 4.0 else 1.6
            tx, ty = self._safe(3.55, esc_y, me, b, pts)
            msg = 2 if not can else 0
            # still park sensibly once ball is safely away
            if b["x"] > 8.6 and land[1] > 8.2:
                tx, ty = base_x, base_y
            mx, my = self._move(me, tx, ty)
            return {"move_x": mx, "move_y": my, "jump": False, "action": "none",
                    "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
                    "power": power, "spin_top": spin_top, "spin_side": spin_side, "msg": msg}

        airborne = me["z"] > 0.38
        # 1) airborne + high ball => spike (combo if mate last touched)
        if can and airborne and d3 <= 1.32 and b["z"] > 1.75 and b["x"] < 8.15:
            ax, ay, az, pw, st, ss = self._search_spike(state, b, me, combo, opps)
            msg = 3
            mx, my = self._move(me, _clamp(b["x"] + 0.1, 0.5, MAX_PX), _clamp(b["y"], 0.4, 7.6), 1.2)
            return {"move_x": mx, "move_y": my, "jump": False, "action": "spike",
                    "aim_x": ax, "aim_y": ay, "aim_z": az,
                    "power": pw, "spin_top": st, "spin_side": ss, "msg": msg}

        # 2) controlled first/second touch via set (verified in-bounds overpass)
        if can and d3 <= 1.32 and (claim or d3 <= 1.05):
            ax, ay, az, pw = (None,) * 4
            if touches < 2 and b["last_touch_team"] != 0 and mate["x"] <= 7.4:
                tp = _target_pass(state, b, mate)
                if tp is not None:
                    ax, ay, az, pw = tp
            if ax is None:
                ax, ay, az, pw = self._search_set(state, b, mate, opps, atk_y)
            msg = 4
            mx, my = self._move(me, me["x"], me["y"], 1.0)
            return {"move_x": mx, "move_y": my, "jump": False, "action": "set",
                    "aim_x": ax, "aim_y": ay, "aim_z": az,
                    "power": pw, "spin_top": 0.0, "spin_side": 0.0, "msg": msg}

        # ---------------- 4-substep contact forecast -------------------------
        # A fast ball can jump from outside 1.38 m to inside the natural-touch
        # radius between two decisions; forecast the exact contact point and
        # turn it into a controlled shot instead of an accidental bump.
        fc = _contact_forecast(pts, me)
        if can and fc is not None:
            p, pose = fc
            b2 = dict(b)
            b2["x"], b2["y"], b2["z"] = p[1], p[2], p[3]
            me2 = dict(me)
            me2["z"], me2["vz"] = pose[2], pose[5]
            me2["vx"], me2["vy"] = pose[3], pose[4]
            if (pose[2] > 0.38 and not me["recovering"] and b2["z"] > 1.75
                    and b2["x"] < 8.15 and (claim or combo)):
                ax, ay, az, pw, st, ss = self._search_spike(state, b2, me2, combo, opps)
                return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "spike",
                        "aim_x": ax, "aim_y": ay, "aim_z": az,
                        "power": pw, "spin_top": st, "spin_side": ss, "msg": 3}
            ax, ay, az, pw = (None,) * 4
            if touches < 2 and b["last_touch_team"] != 0 and mate["x"] <= 7.4:
                tp = _target_pass(state, b2, mate)
                if tp is not None:
                    ax, ay, az, pw = tp
            if ax is None:
                ax, ay, az, pw = self._search_set(state, b2, mate, opps, atk_y)
            return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "set",
                    "aim_x": ax, "aim_y": ay, "aim_z": az,
                    "power": pw, "spin_top": 0.0, "spin_side": 0.0, "msg": 4}

        # ---------------- attack planning (run-up + apex-timed jump) ----------
        spikable = [p for p in pts if p[1] <= 8.05 and p[1] >= 4.2
                    and 2.35 <= p[3] <= 3.9 and p[0] <= 1.35 and p[6] <= 2.0]
        plan = None
        if can and (combo or serving or b["last_touch_team"] != 0 or tmsg in (1, 3, 4)):
            for p in spikable:
                cx = _clamp(p[1] - 0.30, 0.6, MAX_PX)
                cy = _clamp(p[2], 0.5, 7.5)
                d = math.hypot(cx - me["x"], cy - me["y"])
                tp = d / 5.3 + 0.10
                if p[0] < max(tp + 0.10, 0.40):
                    continue
                sc = -0.45 * abs(p[3] - 3.3) - 0.30 * p[0] + 0.20 * (p[0] - tp)
                if plan is None or sc > plan[0]:
                    plan = (sc, p, cx, cy, tp)

        if plan is not None and claim:
            _, p, cx, cy, tp = plan
            tx, ty = cx, cy
            msg = 3 if not serving else 1
            t_rem = p[0]
            if (0.30 <= t_rem <= 0.48 and me["on_ground"] and not me["recovering"]
                    and me["stamina"] >= 12.0 and math.hypot(cx - me["x"], cy - me["y"]) < 1.9):
                jmp = True
            elif airborne:
                # hold the approach momentum
                tx, ty = _clamp(p[1] + 0.15, 0.5, MAX_PX), _clamp(p[2], 0.4, 7.6)
            if airborne and d3 <= 1.32:
                ax, ay, az, pw, st, ss = self._search_spike(state, b, me, combo, opps)
                return {"move_x": 0.55, "move_y": 0.0, "jump": False, "action": "spike",
                        "aim_x": ax, "aim_y": ay, "aim_z": az,
                        "power": pw, "spin_top": st, "spin_side": ss, "msg": 3}
        elif not claim:
            # mate takes the first touch, or ball is on the far side:
            # staggered back-row defence unless we are actively supporting.
            if ball_to_us and tmsg in (1, 4):
                tx, ty = 6.0, atk_y
                msg = 3 if can else 2
                if mate["z"] > 0.5:
                    tx = _clamp(tx - 0.5, 3.0, MAX_PX)
            else:
                tx, ty = base_x, base_y
                msg = 0 if land[1] > 8.2 else (3 if can else 2)
        elif ear_me is not None:
            # designated receiver: steer to the best reachable contact point,
            # using the whole descending trajectory (not only the last band).
            bp = None
            bsc = -1e9
            for p in band:
                z = p[3]
                if not (0.7 <= z <= 2.12 and p[1] <= 8.05):
                    continue
                d = math.hypot(p[1] - me["x"], p[2] - me["y"])
                f = p[0] - d / 5.3 - 0.10
                sc = f - 0.18 * abs(z - 1.4) - 0.05 * p[0]
                if sc > bsc:
                    bsc, bp = sc, p
            if bp is None:
                bp = ear_me
            tx = _clamp(bp[1] - 0.10, 0.4, MAX_PX)
            ty = _clamp(bp[2], 0.35, 7.65)
            msg = 1
        else:
            # No comfortably reachable band point: still chase the best
            # descending point (or the landing spot) instead of parking at base.
            bp = None
            bsc = -1e9
            for p in band:
                z = p[3]
                if not (0.7 <= z <= 2.12 and p[1] <= 8.05):
                    continue
                f = p[0] - math.hypot(p[1] - me["x"], p[2] - me["y"]) / 5.3 - 0.10
                sc = f - 0.18 * abs(z - 1.4) - 0.05 * p[0]
                if sc > bsc:
                    bsc, bp = sc, p
            if bp is not None:
                tx = _clamp(bp[1] - 0.10, 0.4, MAX_PX)
                ty = _clamp(bp[2], 0.35, 7.65)
            elif land[1] < 8.2:
                tx = _clamp(land[1] + 0.30, 0.4, MAX_PX)
                ty = _clamp(land[2], 0.35, 7.65)
            else:
                tx, ty = base_x, base_y
            msg = 0 if land[1] > 8.2 else 1

        # ---------------- emergency dive for unreachable digs ----------------
        if (can and claim and on_my and not me["recovering"] and not me["diving"]
                and me["dive_cd"] <= 0.0 and me["stamina"] >= 30.0
                and land[1] < 7.9 and 0.0 <= land[2] <= 8.0):
            dt_land = land[0]
            dd = math.hypot(land[1] - me["x"], land[2] - me["y"])
            if dt_land < 0.34 and dd > 1.9 and dd < 4.4 and f_me < 0.05:
                dx, dy = land[1] - me["x"], land[2] - me["y"]
                dm = math.hypot(dx, dy)
                act = "dive"
                mx, my = dx / dm, dy / dm
                msg = 1
                return {"move_x": mx, "move_y": my, "jump": False, "action": "dive",
                        "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
                        "power": power, "spin_top": spin_top, "spin_side": spin_side, "msg": msg}

        # ---------------- net-front stuff block -------------------------------
        if (can and b["x"] > 7.7 and b["x"] < 10.4 and b["vx"] < -1.5
                and 1.6 <= b["z"] <= 3.7 and b["last_touch_team"] == 1
                and me["stamina"] >= 12.0 and not me["recovering"]):
            # find when the ball arrives at the net
            cross = next((p for p in pts if p[1] <= 8.2 and p[1] >= 7.6 and p[3] >= 1.55), None)
            if cross is not None:
                cy = _clamp(cross[2], 0.6, 7.4)
                cx = 7.05
                if math.hypot(cx - me["x"], cy - me["y"]) < 2.6:
                    tx, ty = cx, cy
                    msg = 3
                    # centred blocks stuff the ball straight down; off-centre
                    # ones deflect it sideways (often out = our own error).
                    centred = abs(cross[2] - me["y"]) <= 1.7
                    if centred and 0.30 <= cross[0] <= 0.48 and me["on_ground"]:
                        jmp = True
                    if me["z"] > 0.38 and abs(b["y"] - me["y"]) <= 0.56:
                        act = "block"

        mx, my = self._move(me, tx, ty)
        self.prev_can = can
        return {"move_x": mx, "move_y": my, "jump": jmp, "action": act,
                "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
                "power": power, "spin_top": spin_top, "spin_side": spin_side, "msg": msg}
