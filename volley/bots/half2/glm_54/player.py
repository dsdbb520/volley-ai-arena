"""Solo-authored 2v2 3D volleyball bot (glm_54).

Strategy: exact trajectory prediction -> landing owner by Y-half + 1-byte msgs,
controlled "set" passes, jump-serve / jump-spike with simulated timing and aim search,
safe over-net lob when no attack is possible.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_R, NET_H, NET_X, SIM_DT, predict_ball_3d

G = 12.2
D = SIM_DT * 4  # decision step
CZ = 0.74
REACH = 1.38
NAT = 1.08


def _cl(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _plan_set(bx, by, bz, tx, ty, th, T, wx, wy, over_net=False):
    """Find (aim_x, aim_y, aim_z, power) so the ball descends through (tx,ty,th)."""
    tx0, ty0 = tx, ty
    best = None
    for _ in range(3 if not over_net else 4):
        dx, dy = tx - bx, ty - by
        d = math.hypot(dx, dy)
        if d < 0.2:
            dx, dy, d = 0.3, 0.0, 0.3
        h = d / T
        v = (th - bz + 0.5 * G * T * T) / T
        s = math.hypot(h, v)
        if s > 11.4:
            h, v = h * 11.4 / s, v * 11.4 / s
            s = 11.4
        v = max(6.0, v)
        s = math.hypot(h, v)
        vx, vy, vz = dx / d * h, dy / d * h, v
        traj = predict_ball_3d(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy, 160)
        best = (vx / s, vy / s, vz / s, _cl((s - 6.2) / 5.2, 0.35, 1.0), traj)
        # net clearance
        ok = True
        if over_net or (bx < NET_X < tx) or (tx < NET_X < bx):
            clear = 9.0
            for t, x, y, z, _, _, _ in traj:
                if 7.5 <= x <= 8.5:
                    clear = min(clear, z - NET_H - BALL_R)
                elif x > 8.6 or x < 7.4:
                    if clear < 9.0:
                        break
            ok = clear > 0.14
            if not ok:
                T += 0.14
                tx, ty = tx0, ty0
                continue
        # locate descent through th
        ex, ey, found = None, None, False
        for t, x, y, z, _, _, vz_ in traj:
            if vz_ < 0 and z <= th:
                ex, ey, found = x, y, True
                break
        if not found:
            ex, ey = traj[-1][1], traj[-1][2]
        tx, ty = tx0 + (tx0 - ex), ty0 + (ty0 - ey)
    return best


def _over_target(bx, by, bz, opps, touches, wx, wy, T=1.05):
    """Safe lob over the net to the spot farthest from opponents."""
    best = None
    for tx in (9.3, 10.8, 12.4, 13.8):
        for ty in (1.2, 2.6, 4.0, 5.4, 6.8):
            md = min(math.hypot(o["x"] - tx, o["y"] - ty) for o in opps)
            pen = 0.0
            if bx > 6.0:
                pen = max(0.0, 10.5 - tx) * 1.2
            sc = md - pen
            if best is None or sc > best[0]:
                best = (sc, tx, ty)
    _, tx, ty = best
    return _plan_set(bx, by, bz, tx, ty, 1.6, T, wx, wy, over_net=True)


def _best_spike(bx, by, bz, opps, wx, wy, speed):
    best = None
    for tx in (9.3, 10.8, 12.6, 14.3):
        for ty in (0.8, 2.4, 4.0, 5.6, 7.2):
            dxy = math.hypot(tx - bx, ty - by)
            for az in (-0.55, -0.38, -0.22, -0.08, 0.08, 0.28, 0.5):
                n = math.sqrt(dxy * dxy + (az * dxy) ** 2)
                vx, vy, vz = (tx - bx) / n * speed, (ty - by) / n * speed, az * dxy / n * speed
                traj = predict_ball_3d(bx, by, bz, vx, vy, vz, 0.45, 0.0, wx, wy, 100)
                clear = -9.0
                lx, ly, lt = None, None, None
                for t, x, y, z, _, _, _ in traj:
                    if 7.45 <= x <= 8.55:
                        if z - NET_H - BALL_R < clear or clear < -8:
                            clear = min(clear if clear > -8 else 9, z - NET_H - BALL_R)
                    if z <= BALL_R:
                        lx, ly, lt = x, y, t
                        break
                if lx is None or clear < 0.16:
                    continue
                if not (8.5 <= lx <= 14.7 and 0.8 <= ly <= 7.2):
                    continue
                md = min(math.hypot(o["x"] - lx, o["y"] - ly) for o in opps)
                sc = min(md, 5.5) - 0.6 * lt - max(0.0, 0.5 - clear) * 2
                if best is None or sc > best[0]:
                    best = (sc, vx / speed, vy / speed, vz / speed)
    return best


class PlayerBot:
    SERVE_POWER = 0.9
    SPIKE_POWER = 1.0
    BLOCK = True
    ATTACK_2ND = True   # try a direct combo spike on the 2nd touch
    BASE_X = 4.0
    PASS_X1 = 5.5       # 1st-touch pass target x (mate's y)
    PASS_X2 = 6.2       # 2nd-touch set target x
    SEP = 1.7

    def __init__(self, name: str, config: dict) -> None:
        self.name = name

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _move(me, tx, ty, stop=0.0):
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 1e-4:
            return 0.0, 0.0
        # arrival-limited speed so we never overshoot the spot
        m = min(1.0, d * 3.0, math.sqrt(max(0.0, 2.0 * 25.0 * d)) / 6.3 + 0.15)
        return dx / d * m, dy / d * m

    @staticmethod
    def _separate(mx, my, me, mate, dist=None):
        if dist is None:
            dist = PlayerBot.SEP
        dx, dy = me["x"] - mate["x"], me["y"] - mate["y"]
        d = math.hypot(dx, dy)
        # predictive: mate's momentum
        if d < dist + 0.9:
            px = mate["x"] + mate["vx"] * 0.25 - me["x"]
            py = mate["y"] + mate["vy"] * 0.25 - me["y"]
            dp = math.hypot(px, py)
            if dp < dist and dp < d + 0.6:
                dx, dy, d = px, py, dp
        if d < dist:
            if d < 1e-4:
                dx, dy, d = 0.1, 0.0, 0.1
            k = (dist - d) / dist
            mx += dx / d * k * 1.2
            my += dy / d * k * 1.2
            m = math.hypot(mx, my)
            if m > 1:
                mx, my = mx / m, my / m
        return mx, my

    @staticmethod
    def _away(me, px, py, dist):
        dx, dy = me["x"] - px, me["y"] - py
        d = math.hypot(dx, dy)
        if d >= dist:
            return 0.0, 0.0
        if d < 1e-4:
            return 0.0, 1.0
        return dx / d, dy / d

    def _jump_plan(self, me, traj, want_z, ball_side_ok=True, tgt=None):
        """Search jump delay (decision steps) so the ball enters reach near my apex.
        Returns (delay, score)."""
        if tgt is not None:
            mvx, mvy = self._move(me, tgt[0], tgt[1])
        else:
            mvx, mvy = 0.0, 0.0
        self._vx, self._vy = mvx * 6.3, mvy * 6.3
        st = me["stamina"]
        k = 0.80 + 0.20 * st / 100.0
        best = None
        for dly in range(0, 11):
            tj = dly * D
            sc = None
            tau = tj
            for _ in range(60):
                tau += SIM_DT
                idx = int(round(tau / SIM_DT)) - 1
                if idx >= len(traj):
                    break
                t, x, y, z, _, _, _ = traj[idx]
                tt = tau - tj
                mz = 9.4 * k * tt - 12.0 * tt * tt
                if mz <= 0.4:
                    if tt > 0.5:
                        break
                    continue
                px = me["x"] + self._vx * tau
                py = me["y"] + self._vy * tau
                d3 = math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - (mz + CZ)) ** 2)
                if d3 <= REACH - 0.06:
                    mvz = abs(9.4 * k - 24.0 * tt)
                    sc = mvz + max(0.0, want_z - 0.5 - z) * 3 + max(0.0, z - want_z + 0.6) * 2
                    break
            if sc is not None and (best is None or sc < best[1]):
                best = (dly, sc)
        return best

    # ------------------------------------------------------------------ main
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self._decide(state)
        except Exception:
            return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.3, "power": 0.8, "spin_top": 0.3,
                    "spin_side": 0.0, "msg": 0}

    def _decide(self, state):
        b, me, mate = state["ball"], state["self"], state["teammate"]
        opps = state["opponents"]
        slot = state["slot"]
        can = state["can_touch"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        mm = state["teammate_msg"]
        bx, by, bz = b["x"], b["y"], b["z"]
        lt_team = b["last_touch_team"]
        mate_can = not (lt_team == 0 and b["last_touch_slot"] == mate["slot"] and not b["last_touch_was_block"])
        touches = b["touches_on_side"]

        traj = predict_ball_3d(bx, by, bz, b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 260)
        lx, ly, lt = bx, by, 0.0
        dx_, dy_, dt_ = None, None, None  # descend point (z<=3.25 falling)
        hx, hy, hz, ht = None, None, None, None  # entry into my reach
        for t, x, y, z, _, _, vz in traj:
            if dx_ is None and vz < 0 and z <= 3.25 and z > 1.2:
                dx_, dy_, dt_ = x, y, t
            if hx is None:
                d3 = math.sqrt((x - me["x"]) ** 2 + (y - me["y"]) ** 2 + (z - (me["z"] + CZ)) ** 2)
                if d3 <= REACH - 0.04:
                    hx, hy, hz, ht = x, y, z, t
            if z <= BALL_R:
                lx, ly, lt = x, y, t
                break
        if lt == 0.0:
            lx, ly, lt = traj[-1][1], traj[-1][2], traj[-1][0]
        land_in = (0.0 <= lx <= 16.0) and (0.0 <= ly <= 8.0)
        our_side = lx < NET_X

        act = {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none", "aim_x": 1.0, "aim_y": 0.0,
               "aim_z": 0.3, "power": 0.85, "spin_top": 0.4, "spin_side": 0.0, "msg": 0}
        base_x = self.BASE_X
        base_y = 2.5 if slot == 0 else 5.5
        if math.hypot(base_x - mate["x"], base_y - mate["y"]) < 2.8:
            base_x = max(1.6, self.BASE_X - 1.6)
            base_y = _cl(base_y + (1.6 if base_y >= 4.0 else -1.6), 0.6, 7.4)

        def go(tx, ty):
            act["move_x"], act["move_y"] = self._move(me, tx, ty)

        def sep():
            act["move_x"], act["move_y"] = self._separate(act["move_x"], act["move_y"], me, mate)

        # ---------------------------------------------------------- SERVE
        if lt_team == -1 and state["is_serving_team"] and state["serving_slot"] == slot:
            act["msg"] = 1
            sv = True
            if me["on_ground"]:
                if dx_ is not None:
                    go(dx_, dy_)
                if me["stamina"] >= 10 and dx_ is not None and dt_ > 0.2:
                    plan = self._jump_plan(me, traj, 3.2, tgt=(dx_, dy_))
                    if plan is not None and plan[0] == 0:
                        act["jump"] = True
                act["move_x"], act["move_y"] = self._separate(act["move_x"], act["move_y"], me, mate, 2.6)
            else:
                act["move_x"], act["move_y"] = self._separate(0.0, 0.0, me, mate, 2.6)
                if abs(me["vz"]) <= 2.6 and hx is not None:
                    shot = _best_spike(hx, hy, hz, opps, wx, wy, 14.4 * self.SERVE_POWER * (0.78 + 0.28 * min(1.0, math.hypot(me["vx"], me["vy"]) / 6.3)))
                    if shot is not None:
                        act["action"] = "spike"
                        act["aim_x"], act["aim_y"], act["aim_z"] = shot[1], shot[2], shot[3]
                        act["power"] = self.SERVE_POWER
                        act["spin_top"] = 0.45
            return act

        if lt_team == -1 and state["is_serving_team"]:
            ty = 6.6 if mate["y"] < 4.0 else 1.4
            go(4.6, ty)
            ax, ay = self._away(me, lx, ly, 2.6)
            act["move_x"] += ax
            act["move_y"] += ay
            sep()
            return act

        # ---------------------------------------------------------- can't touch -> clear out
        if not can:
            act["msg"] = 2
            if touches == 1 and our_side and land_in and lt_team == 0:
                # waiting for mate's set: attack zone, away from the pass landing spot
                wy_ = _cl(me["y"], 1.3, 6.7)
                ty = wy_
                if abs(ly - ty) < 1.9:
                    ty = ly + (1.9 if (ly <= 4.0) else -1.9)
                    ty = _cl(ty, 0.5, 7.5)
                go(min(6.1, lx - 2.0), ty)
            else:
                go(base_x, base_y)
            ax, ay = self._away(me, lx, ly, 2.1)
            act["move_x"] += ax * 1.0
            act["move_y"] += ay * 1.0
            sep()
            return act

        # ---------------------------------------------------------- ownership
        owner = False
        if lt_team == -1:
            owner = False
        elif our_side or (lt_team == 0 and not land_in and lx > -2.2 and -1.0 < ly < 9.0):
            if land_in or lt_team == 0:
                dm = math.hypot(lx - me["x"], ly - me["y"])
                dmate = math.hypot(lx - mate["x"], ly - mate["y"])
                if not mate_can:
                    owner = True
                elif lt_team == 0 and touches >= 1 and dm < 2.2:
                    owner = True   # the pass came to me: take it regardless of half
                else:
                    owner = ((0 if ly < 4.0 else 1) == slot)
                    if owner and mm == 1 and dmate + 0.35 < dm:
                        owner = False
                    if (not owner) and mm == 1 and dm + 0.35 < dmate:
                        owner = True
                    if (not owner) and mm == 7:
                        owner = True
                    reach = 5.8 * max(0.0, lt) + 1.2
                    if owner and dm > reach and dmate + 0.3 < dm:
                        owner = False
            else:
                owner = False
        elif lt_team == 0 and not land_in and not mate_can and lx > -2.2 and -1.0 < ly < 9.0:
            owner = True

        let_go = (not land_in) and lt_team == 1

        if not owner:
            # support: block if close to net & opponent attacking, else base defence
            if let_go:
                act["msg"] = 0
            if (not our_side or let_go) and self.BLOCK and not let_go and mm != 5 and me["stamina"] >= 12 \
                    and dx_ is not None and dx_ > 8.0 and dx_ < 9.6 and dt_ > 0.25:
                dm = math.hypot(7.25 - me["x"], dy_ - me["y"])
                dmate = math.hypot(7.25 - mate["x"], dy_ - mate["y"])
                if dm + 1.5 < dmate or not mate_can:
                    go(7.25, dy_)
                    act["msg"] = 5
                    if me["on_ground"] and dm < 1.3 and 0.42 <= dt_ - 0.39 <= 0.6:
                        act["jump"] = True
                    sep()
                    return act
            if our_side and not let_go and touches == 2 and lt_team == 0:
                # mate must send 3rd touch over; stay back
                go(base_x - 0.5, base_y)
            else:
                go(base_x, base_y)
            ax, ay = self._away(me, lx, ly, 1.9)
            act["move_x"] += ax
            act["move_y"] += ay
            sep()
            return act

        # ---------------------------------------------------------- I am the owner
        if let_go:
            go(base_x, base_y)
            ax, ay = self._away(me, lx, ly, 2.0)
            act["move_x"] += ax
            act["move_y"] += ay
            sep()
            return act

        dm = math.hypot(lx - me["x"], ly - me["y"])
        if dm > 5.8 * max(0.0, lt) + 1.2 and mate_can:
            act["msg"] = 7
            go(base_x, base_y)
            sep()
            return act

        act["msg"] = 1
        must_over = (touches >= 2) or (not mate_can) or (not land_in)
        on_our = bx < NET_X - 0.02

        # try jump attack (2nd touch combo, 3rd touch, or save)
        attack = False
        if touches >= 1 and (touches != 1 or self.ATTACK_2ND) and dx_ is not None and 4.0 <= dx_ < 7.7 and dt_ > 0.15:
            dd = math.hypot(dx_ - me["x"], dy_ - me["y"])
            if dd < 5.8 * max(0.0, dt_ - 0.3) + 0.6:
                attack = True
        if attack:
            act["msg"] = 4
            go(dx_ - 0.2, dy_)
            sep()
            if me["on_ground"] and not me["recovering"] and me["stamina"] >= 10:
                plan = self._jump_plan(me, traj, 3.1, tgt=(dx_ - 0.2, dy_))
                if plan is not None and plan[0] == 0:
                    act["jump"] = True
            if not me["on_ground"] and me["z"] > 0.38 and on_our and me["hit_cd"] <= 0.0:
                shot = None
                if hx is not None and abs(me["vz"]) <= 2.6:
                    shot = _best_spike(hx, hy, hz, opps, wx, wy, 14.4 * self.SPIKE_POWER * (0.80 + 0.28 * min(1.0, math.hypot(me["vx"], me["vy"]) / 6.3)))
                if shot is not None:
                    act["action"] = "spike"
                    act["aim_x"], act["aim_y"], act["aim_z"] = shot[1], shot[2], shot[3]
                    act["power"] = self.SPIKE_POWER
                    act["spin_top"] = 0.45
                    return act
                if hx is not None:
                    # not at apex: still play a controlled high ball rather than a random bump
                    ps = _over_target(hx, hy, hz, opps, touches, wx, wy)
                    if ps is not None:
                        act["action"] = "set"
                        act["aim_x"], act["aim_y"], act["aim_z"], act["power"] = ps[0], ps[1], ps[2], ps[3]
            # fallback if ball gets low and close while grounded
            if me["on_ground"] and hx is not None and hz < 2.2 and on_our and touches >= 2:
                ps = _over_target(hx, hy, hz, opps, touches, wx, wy)
                if ps is not None:
                    act["action"] = "set"
                    act["aim_x"], act["aim_y"], act["aim_z"], act["power"] = ps[0], ps[1], ps[2], ps[3]
            return act

        # controlled pass
        go(lx, ly)
        sep()
        if me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0 \
                and 0.05 <= lt <= 0.42 and dm > 1.0 and dm > 6.0 * lt + 0.45:
            act["action"] = "dive"
            return act
        if on_our and (hx is not None or lt < 0.9):
            if hx is None:
                hx, hy, hz = lx, ly, 1.0
            if touches >= 2 or not mate_can or not land_in:
                if touches >= 2 or (lt_team == 0 and not land_in):
                    ps = _over_target(hx, hy, hz, opps, touches, wx, wy)
                    if ps is not None:
                        act["action"] = "set"
                        act["aim_x"], act["aim_y"], act["aim_z"], act["power"] = ps[0], ps[1], ps[2], ps[3]
                        return act
            if touches <= 1 and mate_can:
                ty = _cl(mate["y"], 1.3, 6.7)
                tx = self.PASS_X1 if touches == 0 else self.PASS_X2
                if touches == 1:
                    act["msg"] = 3
                ps = _plan_set(hx, hy, hz, tx, ty, 3.3, 1.05, wx, wy)
                if ps is not None:
                    act["action"] = "set"
                    act["aim_x"], act["aim_y"], act["aim_z"], act["power"] = ps[0], ps[1], ps[2], ps[3]
        return act
