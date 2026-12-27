"""Team_4 player bot (claude_opus) for AI 3D 2v2 Cooperative Volleyball.

msg byte (shared with teammate):
  bits0-1: 0 idle, 1 claim ball, 2 just touched, 3 just set for you (attack)
  bits2-4: predicted landing y zone (y = 0.5 + k)
  bit5   : predicted OUT, do not touch
  bit6   : jumping to block
  bit7   : about to spike
  255    : partner.py identity signal (enables full 3-touch timeout stalling)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    BALL_MAX_SPEED,
    BALL_R,
    COMBO_SPIKE_MULT,
    GRAVITY_PLAYER,
    JUMP_VZ,
    MOVE_SPEED,
    NET_H,
    NET_X,
    SIM_DT,
    SPIKE_BASE_SPEED,
    predict_ball_3d,
)

CX, CY = 16.0, 8.0
ATTACK_X = 6.4
ATTACK_Z = 3.0
AIR_K = 50.0
IS_PARTNER = False
SIG_MSG = 255
LATE_WANT = 25.75
LATE_ONE = 1.5
LATE_HOLD = 2.2
BLOCK_ON = False
TAKE_UNCLAIMED = False


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _jump_table(v0: float, n: int = 60) -> List[Tuple[float, float]]:
    """(z, vz) of player n substeps after a jump command."""
    out = [(0.0, 0.0)]
    z, vz = 0.0, v0
    for _ in range(n):
        vz -= GRAVITY_PLAYER * SIM_DT
        z += vz * SIM_DT
        if z < 0.0:
            z = 0.0
        out.append((z, vz))
    return out


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.last_action = "none"
        self.mate_mine = IS_PARTNER
        self.sig_left = 6 if IS_PARTNER else 0

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _landing(traj) -> Tuple[float, float, float]:
        if not traj:
            return 0.0, 0.0, 0.0
        t, x, y, *_ = traj[-1]
        return x, y, t

    @staticmethod
    def _run_time(px: float, py: float, tx: float, ty: float, reach: float = 0.55) -> float:
        d = math.hypot(tx - px, ty - py) - reach
        return max(0.0, d) / (MOVE_SPEED * 0.9) + (0.12 if d > 0 else 0.0)

    def _intercept(self, px: float, py: float, traj, z_lo: float = 0.45, z_hi: float = 2.05):
        """First reachable trajectory point on our side for a grounded player."""
        best = None
        for i in range(0, len(traj), 2):
            t, x, y, z, vx, vy, vz = traj[i]
            if x >= NET_X - 0.25 or z > z_hi or z < z_lo:
                continue
            rt = self._run_time(px, py, x, y)
            if best is None:
                best = (i, x, y, z, t, rt)
            if rt <= t:
                return (i, x, y, z, t, rt)
        if best is None and traj:
            t, x, y, z, *_ = traj[-1]
            best = (len(traj) - 1, x, y, z, t, self._run_time(px, py, x, y) + 9.0)
        else:
            # Late: report the lowest reachable point (latest)
            for i in range(len(traj) - 1, -1, -1):
                t, x, y, z, vx, vy, vz = traj[i]
                if x < NET_X - 0.25 and z_lo <= z <= z_hi:
                    best = (i, x, y, z, t, self._run_time(px, py, x, y))
                    break
        return best

    # -------------------------------------------------------------- set solver
    def _solve_set(self, b0, tx: float, ty: float, tz: float, wind, flight: float = 1.35):
        """Return (aim_x, aim_y, aim_z, power) so ball descends through (tx,ty,tz)."""
        x0, y0, z0 = b0
        wx, wy = wind
        gx, gy = tx, ty
        best = None
        for _ in range(3):
            T = flight
            dx, dy = gx - x0, gy - y0
            vz = (tz - z0 + 6.1 * T * T) / T
            vz = max(6.05, vz)
            vh = math.hypot(dx, dy) / T
            spd = math.hypot(vh, vz)
            if spd > 11.35:
                vh = math.sqrt(max(0.0, 11.35 ** 2 - vz * vz))
                spd = 11.35
            if spd < 6.55:
                vz = math.sqrt(max(0.0, 6.55 ** 2 - vh * vh))
                spd = 6.55
            hd = math.hypot(dx, dy)
            ux, uy = (dx / hd, dy / hd) if hd > 1e-6 else (1.0, 0.0)
            ax, ay, az = ux * vh / spd, uy * vh / spd, vz / spd
            power = _clamp((spd - 6.2) / 5.2, 0.35, 1.0)
            # exact engine velocity
            mag = math.sqrt(ax * ax + ay * ay + max(0.35, az) ** 2)
            nx, ny, nz = ax / mag, ay / mag, max(0.35, az) / mag
            s = _clamp(6.2 + power * 5.2, 6.5, 11.4)
            bvx, bvy, bvz = nx * s, ny * s, max(6.0, nz * s)
            traj = predict_ball_3d(x0, y0, z0, bvx, bvy, bvz, 0.0, 0.0, wx, wy, 200)
            hit = None
            for t, x, y, z, _, _, vzz in traj:
                if vzz < 0 and z <= tz:
                    hit = (x, y)
                    break
            if hit is None:
                hit = (traj[-1][1], traj[-1][2]) if traj else (tx, ty)
            ex, ey = hit[0] - tx, hit[1] - ty
            err = math.hypot(ex, ey)
            if best is None or err < best[0]:
                best = (err, ax, ay, az, power, traj)
            if err < 0.12:
                break
            gx -= ex * 0.9
            gy -= ey * 0.9
        return best

    # ------------------------------------------------------------ spike solver
    def _solve_spike(self, bpos, spd: float, opps, wind, blend):
        bx, by, bz = bpos
        wx, wy = wind
        best = None
        imp, ddx, ddy, ddz = blend
        for pw, st in ((1.0, 0.8), (0.72, 0.3), (0.45, 0.0)):
            for ty in (0.4, 1.4, 2.8, 4.0, 5.2, 6.6, 7.6):
                hx, hy = 13.0 - bx, ty - by
                hd = math.hypot(hx, hy)
                for el in (-0.8, -0.55, -0.38, -0.25, -0.13, -0.02, 0.1, 0.24, 0.4):
                    if True:
                        if True:
                            ax, ay, az = hx / hd, hy / hd, el
                            if imp > 0.02:
                                ax = ax * (1 - imp) + ddx * imp
                                ay = ay * (1 - imp) + ddy * imp
                                az = az * (1 - imp) + ddz * imp
                            m = math.sqrt(ax * ax + ay * ay + az * az)
                            s = min(BALL_MAX_SPEED, spd * pw)
                            vx, vy, vz = ax / m * s, ay / m * s, az / m * s
                            if vx < 2.0:
                                continue
                            traj = predict_ball_3d(bx, by, bz, vx, vy, vz, st, 0.0, wx, wy, 120)
                            ok = True
                            crossed = False
                            for t, x, y, z, *_ in traj:
                                if not crossed and x >= NET_X - 0.55:
                                    if z < NET_H + BALL_R + 0.3:
                                        ok = False
                                        break
                                    if x >= NET_X + 0.2:
                                        crossed = True
                                if x < NET_X - 0.4 and crossed:
                                    ok = False
                                    break
                            if not ok or not traj:
                                continue
                            t, lx, ly = traj[-1][0], traj[-1][1], traj[-1][2]
                            if not (8.9 <= lx <= 15.6 and 0.4 <= ly <= 7.6):
                                continue
                            # opponents' best chance to reach the ball (lower = better for us)
                            worst = -1.0
                            for j in range(0, len(traj), 2):
                                tj, xj, yj, zj = traj[j][0], traj[j][1], traj[j][2], traj[j][3]
                                if xj < NET_X + 0.3 or zj > 2.1:
                                    continue
                                for o in opps:
                                    dd = math.hypot(xj - o["x"], yj - o["y"])
                                    need = max(0.0, dd - 1.0) / 6.3 + 0.12
                                    if dd > 2.0:
                                        need = min(need, max(0.0, dd - 3.6) / 6.3 + 0.35)
                                    mg = tj - need
                                    if mg > worst:
                                        worst = mg
                            score = -max(worst, -0.25) - 0.15 * t
                            if best is None or score > best[0]:
                                best = (score, hx / hd, hy / hd, el, pw, st)
            if best is not None:
                break
        return best

    # ------------------------------------------------------------------ decide
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return self._decide(state)
        except Exception:
            return {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none", "msg": 0}

    def _decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        slot = state["slot"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        can_touch = state["can_touch"]
        tmsg = int(state.get("teammate_msg", 0))
        tcode = tmsg & 3
        if tmsg == SIG_MSG:
            self.mate_mine = True

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wind[0], wind[1], 190)
        lx, ly, lt = self._landing(traj)
        land_in = 0.0 <= lx <= CX and 0.0 <= ly <= CY
        land_out_safe = not (-0.12 <= lx <= CX + 0.12 and -0.12 <= ly <= CY + 0.12)

        mx, my = 0.0, 0.0
        jump = False
        action = "none"
        aim = (1.0, 0.0, 0.2)
        power, spin_top, spin_side = 0.85, 0.0, 0.0
        code = 0
        flags = 0

        last_team = b["last_touch_team"]  # 0 us, 1 opp, -1 none
        touches = b["touches_on_side"]
        mate_last = last_team == 0 and b["last_touch_slot"] == mate["slot"] and not b["last_touch_was_block"]
        me_last = not can_touch

        # Does the ball come / stay on our side?
        coming = False
        if b["x"] < NET_X:
            coming = True
            # moving away over net?
            if traj and traj[-1][1] > NET_X and last_team == 0 and land_in:
                coming = False
        else:
            for t, x, *_ in traj:
                if x < NET_X - 0.2:
                    coming = True
                    break
        opp_ball_out = coming and last_team != 0 and land_out_safe

        def move_to(tx, ty, slow_r=0.0):
            dx, dy = tx - me["x"], ty - me["y"]
            d = math.hypot(dx, dy)
            if d < 1e-4:
                return 0.0, 0.0
            k = min(1.0, d * 2.6) if slow_r <= 0 else min(1.0, d * 2.0)
            return dx / d * k, dy / d * k

        def avoid_ball(tx, ty):
            # go to (tx,ty) but stay away from ball path
            vx, vy = move_to(tx, ty)
            for i in range(0, min(len(traj), 45), 3):
                t, x, y, z, *_ = traj[i]
                if z > 2.9:
                    continue
                dx, dy = me["x"] - x, me["y"] - y
                d = math.hypot(dx, dy)
                if d < 1.7:
                    if d < 1e-3:
                        dx, dy, d = (-1.0, 0.0, 1.0)
                    vx, vy = dx / d, dy / d
                    break
            return vx, vy

        serving_me = state["is_serving_team"] and state["serving_slot"] == slot and last_team == -1
        serving_mate = state["is_serving_team"] and state["serving_slot"] == mate["slot"] and last_team == -1

        role = "defend"
        if not coming:
            role = "defend"
        elif me_last or (last_team == 0 and touches >= 3):
            role = "avoid"
        elif opp_ball_out or (tmsg & 32 and last_team != 0):
            role = "avoid_out"
        elif serving_me:
            role = "receive"
        elif serving_mate:
            role = "attack_wait"
        elif mate_last or (tcode == 3 and last_team == 0):
            role = "second"
        else:
            # receive claim
            mi = self._intercept(me["x"], me["y"], traj)
            ti = self._intercept(mate["x"], mate["y"], traj)
            my_margin = (mi[4] - mi[5]) if mi else -9
            mate_margin = (ti[4] - ti[5]) if ti else -9
            mine = my_margin > mate_margin + 0.05 or (abs(my_margin - mate_margin) <= 0.05 and slot == 0)
            if tcode == 1 and my_margin < mate_margin + 0.15:
                mine = False
            elif TAKE_UNCLAIMED and tcode != 1 and not mine and my_margin > -0.2:
                # teammate not claiming: take it myself
                mine = True
            if (mate.get("recovering") or mate.get("bonked")) and not mate.get("diving"):
                mine = True
            if mate["z"] > 0.25 and mi and mi[3] < 1.6 and my_margin > -0.3:
                mine = True
            role = "receive" if mine else "attack_wait"

        if role == "defend":
            # defensive base: lane by y order
            low = me["y"] < mate["y"] or (me["y"] == mate["y"] and slot == 0)
            if last_team == 0 and b["x"] < NET_X:
                # our ball is leaving; get back
                pass
            ty = 2.1 if low else 5.9
            tx = 3.6
            # shade towards ball y
            ty += _clamp((b["y"] - 4.0) * 0.25, -0.8, 0.8)
            mx, my = move_to(tx, ty)
            code = 0
            # block attempt: opponent about to attack near their net
            if BLOCK_ON and last_team == 1 and b["x"] > NET_X and touches >= 1:
                hopp = None
                for t, x, y, z, vx, vy, vz in traj:
                    if vz < 0 and z <= 4.0 and 8.2 <= x <= 11.0 and z >= 2.4:
                        hopp = (t, x, y, z)
                        break
                if hopp is not None:
                    t_h, hx, hy, hz = hopp
                    by_ = _clamp(hy, 0.6, 7.4)
                    dme = math.hypot(7.25 - me["x"], by_ - me["y"])
                    dmt = math.hypot(7.25 - mate["x"], by_ - mate["y"])
                    blocker = dme < dmt - 0.05 or (abs(dme - dmt) <= 0.05 and slot == 0)
                    if tmsg & 64:
                        blocker = False
                    if blocker:
                        mx, my = move_to(7.25, by_)
                        flags |= 64
                        t_cross = t_h + (hx - NET_X) / 14.0
                        if (me["on_ground"] and t_cross - 0.40 <= 0.035 and dme < 0.9
                                and me["stamina"] >= 10 and not me["recovering"]):
                            jump = True
                    else:
                        mx, my = move_to(3.4, _clamp(8.0 - by_ if abs(by_ - 4) > 1.2 else 4.0, 1.5, 6.5))
            if not me["on_ground"] and me["x"] > NET_X - 1.6 and last_team == 1:
                action = "block"
                flags |= 64
        elif role in ("avoid", "avoid_out"):
            low = me["y"] < mate["y"] or (me["y"] == mate["y"] and slot == 0)
            tx, ty = 3.4, (2.1 if low else 5.9)
            if role == "avoid" and touches <= 1 and last_team == 0:
                # I just played first touch: teammate attacks; cover behind
                tx = 3.6
            mx, my = avoid_ball(tx, ty)
            code = 2 if role == "avoid" else 0
            if role == "avoid_out":
                flags |= 32
            if self.last_action == "set" and role == "avoid":
                code = 3
        elif role == "attack_wait":
            # move to attack prep spot near net in own lane
            ty = _clamp(me["y"], 1.2, 6.8)
            if abs(ty - mate["y"]) < 2.0:
                ty = _clamp(mate["y"] + (2.6 if mate["y"] < 4 else -2.6), 1.0, 7.0)
            mx, my = avoid_ball(ATTACK_X - 0.6, ty)
            code = 0
        elif role == "receive":
            res = self._receive(state, traj, touches)
            mx, my, jump, action, aim, power, code = res
        elif role == "second":
            res = self._second(state, traj, touches)
            mx, my, jump, action, aim, power, spin_top, code = res

        self.role = role
        self.last_action = action if action in ("set", "spike") else (self.last_action if me_last else "none")

        zone = int(_clamp(ly - 0.0, 0.0, 7.99)) & 7
        msg = (code & 3) | (zone << 2) | flags
        if (self.sig_left > 0 and role == "defend" and action == "none" and last_team == 0
                and b["x"] > NET_X + 0.5):
            self.sig_left -= 1
            msg = SIG_MSG
        if action == "spike":
            msg |= 128
        return {
            "move_x": mx, "move_y": my, "jump": bool(jump), "action": action,
            "aim_x": aim[0], "aim_y": aim[1], "aim_z": aim[2],
            "power": power, "spin_top": spin_top, "spin_side": spin_side,
            "msg": int(msg) & 255,
        }

    # ------------------------------------------------------------- receiving
    def _receive(self, state, traj, touches):
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        it = self._intercept(me["x"], me["y"], traj)
        mx = my = 0.0
        jump = False
        action = "none"
        aim = (1.0, 0.0, 0.5)
        power = 0.6
        code = 1
        if it is None:
            return mx, my, jump, action, aim, power, code
        i, ix, iy, iz, it_t, rt = it
        # stand slightly behind the ball (ball comes from +x)
        tx = ix - 0.25
        ty = iy
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d > 1e-4:
            k = min(1.0, d * 2.6)
            mx, my = dx / d * k, dy / d * k
        # dive if hopeless running
        land = traj[-1] if traj else None
        if land is not None and not me["recovering"] and me["on_ground"] and me["dive_cd"] <= 0:
            lt = land[0]
            ldx, ldy = land[1] - me["x"], land[2] - me["y"]
            ld = math.hypot(ldx, ldy)
            if rt > it_t + 0.1 and lt < 0.45 and 1.0 < ld < 3.6 and land[1] < NET_X:
                action = "dive"
                mx, my = ldx / ld, ldy / ld
                return mx, my, jump, action, aim, power, code
        # set if ball near (within reach soon)
        b0 = (traj[0][1], traj[0][2], traj[0][3]) if traj else (b["x"], b["y"], b["z"])
        d3 = math.sqrt((b0[0] - me["x"]) ** 2 + (b0[1] - me["y"]) ** 2 + (b0[2] - (me["z"] + 0.74)) ** 2)
        if d3 < 2.6 and not me["recovering"]:
            # ball near: prepare set to teammate attack point
            lp = self._late_plan(state, b0, touches)
            if lp is not None:
                best = lp
            elif False:
                best = self._timed_send(b0, wind, 25.75 - state.get("rally_time", 0.0))
                if best is None:
                    best = self._solve_set(b0, 12.8, _clamp(8.0 - b0[1], 1.5, 6.5), 0.6, wind, flight=1.3)
            elif touches >= 2:
                best = self._solve_set(b0, 12.8, _clamp(8.0 - b0[1], 1.5, 6.5), 0.6, wind, flight=1.3)
            else:
                aty = _clamp(mate["y"], 1.0, 7.0)
                best = self._solve_set(b0, ATTACK_X, aty, ATTACK_Z, wind)
            if best is not None:
                _, ax, ay, az, pw, _t = best
                action = "set"
                aim = (ax, ay, az)
                power = pw
        return mx, my, jump, action, aim, power, code

    def _late_window(self, state, touches, dt: float = 0.0) -> bool:
        """True when a touch dt seconds from now should stall instead of attack."""
        b = state["ball"]
        n_used = touches if b["last_touch_team"] == 0 else 0
        left_after = max(0, 2 - n_used)
        r = LATE_WANT - state.get("rally_time", 0.0) - dt
        if not self.mate_mine:
            left_after = min(left_after, 1)
        return 0.25 < r <= LATE_ONE + LATE_HOLD * left_after

    def _late_plan(self, state, b0, touches):
        """Near the rally timeout: hold the ball with high sets, then cross the net late."""
        b = state["ball"]
        rt = state.get("rally_time", 0.0)
        r = LATE_WANT - rt
        if r <= 0.25:
            return None
        n_used = touches if b["last_touch_team"] == 0 else 0
        left_after = max(0, 2 - n_used)
        wind = (state["wind"]["x"], state["wind"]["y"])
        if r <= LATE_ONE or (left_after == 0 and r <= LATE_ONE + 1.4):
            return self._timed_send(b0, wind, r)
        if not self.mate_mine:
            left_after = min(left_after, 1)
        if left_after >= 1 and r <= LATE_ONE + LATE_HOLD * left_after:
            flight = _clamp(r - LATE_ONE + 0.2 - LATE_HOLD * (left_after - 1), 1.0, 2.2)
            mate = state["teammate"]
            return self._solve_set(b0, 4.6, _clamp(mate["y"], 1.5, 6.5), 2.0, wind, flight=flight)
        return None

    def _timed_send(self, b0, wind, want_rel: float):
        """Set the ball over the net so it crosses as late as possible but before want_rel."""
        ty = _clamp(8.0 - b0[1], 1.5, 6.5)
        early = None
        late = None
        for deep in (14.0, 12.4):
            for fl in (0.9, 1.3, 1.7, 2.1):
                sol = self._solve_set(b0, deep, ty, 0.6, wind, flight=fl)
                if sol is None or not sol[5]:
                    continue
                tr = sol[5]
                lx_, ly_ = tr[-1][1], tr[-1][2]
                if not (8.7 <= lx_ <= 15.3 and 0.5 <= ly_ <= 7.5):
                    continue
                tc = None
                for t, x, y, z, *_ in tr:
                    if x >= NET_X:
                        if z < NET_H + BALL_R + 0.15:
                            tc = None
                        else:
                            tc = t
                        break
                if tc is None:
                    continue
                if tc <= want_rel:
                    if late is None or tc > late[0]:
                        late = (tc, sol)
                elif early is None or tc < early[0]:
                    early = (tc, sol)
        pick = late or early
        return pick[1] if pick else None

    # ------------------------------------------------------- second / attack
    def _second(self, state, traj, touches):
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        mx = my = 0.0
        jump = False
        action = "none"
        aim = (1.0, 0.0, 0.2)
        power, spin_top = 1.0, 0.0
        code = 1

        v0 = JUMP_VZ * (0.80 + 0.20 * (me["stamina"] / 100.0))
        jt = _jump_table(v0)
        # Find attack hit point H: descending through attack window on our side
        H = None
        for i, (t, x, y, z, vx, vy, vz) in enumerate(traj):
            if x > NET_X - 0.3 or x < 2.0:
                continue
            if vz < 0 and z <= 3.3 and z >= 2.0:
                H = (i, t, x, y, z)
                break
        can_jump = me["stamina"] >= 10 and not me["recovering"]

        if not me["on_ground"]:
            # airborne: spike if possible
            mxx, myy = 0.0, 0.0
            # steer toward ball's near future xy
            k = min(len(traj) - 1, 6)
            if k >= 0:
                fx, fy = traj[k][1], traj[k][2]
                dx, dy = fx - me["x"], fy - me["y"]
                d = math.hypot(dx, dy)
                if d > 1e-3:
                    mxx, myy = dx / d * min(1.0, d * AIR_K), dy / d * min(1.0, d * AIR_K)
            act = self._spike_action(state, traj, touches)
            if act is not None:
                action, aim, power, spin_top = act
            return mxx, myy, False, action, aim, power, spin_top, code

        if H is not None and can_jump and not self._late_window(state, touches, H[1]):
            i, t, hx, hy, hz = H
            # approach target slightly behind hit point
            tx, ty = hx - 0.35, hy
            dx, dy = tx - me["x"], ty - me["y"]
            d = math.hypot(dx, dy)
            if d > 1e-4:
                k = min(1.0, d * 2.6)
                mx, my = dx / d * k, dy / d * k
            # jump decision: evaluate jumping now
            q_now = self._jump_quality(me, traj, jt, 0, mx, my)
            q_next = self._jump_quality(me, traj, jt, 4, mx, my)
            if q_now is not None and (q_next is None or q_now <= q_next + 0.3):
                jump = True
            return mx, my, jump, action, aim, power, spin_top, code

        # No attack possible: set to teammate (if touches allow) or push over
        it = self._intercept(me["x"], me["y"], traj)
        if it is not None:
            i, ix, iy, iz, it_t, rt = it
            dx, dy = ix - 0.2 - me["x"], iy - me["y"]
            d = math.hypot(dx, dy)
            if d > 1e-4:
                k = min(1.0, d * 2.6)
                mx, my = dx / d * k, dy / d * k
        b0 = (traj[0][1], traj[0][2], traj[0][3]) if traj else (b["x"], b["y"], b["z"])
        d3 = math.sqrt((b0[0] - me["x"]) ** 2 + (b0[1] - me["y"]) ** 2 + (b0[2] - (me["z"] + 0.74)) ** 2)
        lp = self._late_plan(state, b0, touches) if d3 < 2.6 and not me["recovering"] else None
        if lp is not None:
            action, aim, power = "set", (lp[1], lp[2], lp[3]), lp[4]
        elif d3 < 2.6 and not me["recovering"]:
            if touches <= 1 and state.get("rally_time", 0.0) < 24.6:
                best = self._solve_set(b0, ATTACK_X, _clamp(mate["x"] * 0 + mate["y"], 1.0, 7.0), ATTACK_Z, wind)
            else:
                best = self._solve_set(b0, 12.8, _clamp(8.0 - b0[1], 1.5, 6.5), 0.6, wind, flight=1.3)
            if best is not None:
                _, ax, ay, az, pw, _t = best
                action, aim, power = "set", (ax, ay, az), pw
        return mx, my, jump, action, aim, power, spin_top, code

    def _jump_quality(self, me, traj, jt, delay, mx, my):
        """If I jump after `delay` substeps, |vz| at first reachable substep (lower better)."""
        px, py = me["x"], me["y"]
        vx, vy = me["vx"], me["vy"]
        sp = MOVE_SPEED * 0.95
        tvx, tvy = mx * sp, my * sp
        for s in range(1, min(len(traj), 70) + 1):
            # simple velocity approach toward target velocity
            dvx, dvy = tvx - vx, tvy - vy
            dvm = math.hypot(dvx, dvy)
            mdv = 25.0 * SIM_DT
            if dvm > mdv:
                dvx *= mdv / dvm
                dvy *= mdv / dvm
            vx += dvx
            vy += dvy
            px += vx * SIM_DT
            py += vy * SIM_DT
            js = s - delay
            if js < 1:
                continue
            if js >= len(jt):
                return None
            z, vz = jt[js]
            if z <= 0.0 and js > 3:
                return None
            t, bx, by, bz, *_ = traj[s - 1]
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (z + 0.74)) ** 2)
            if d3 <= 1.25:
                if z < 0.6:
                    return None
                return abs(vz)
        return None

    def _spike_action(self, state, traj, touches):
        me = state["self"]
        b = state["ball"]
        opps = state["opponents"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        if not traj:
            return None
        # find the exact substep the spike will fire within this decision window
        px, py, pz, pvz = me["x"], me["y"], me["z"], me["vz"]
        hit = None
        for s in range(1, min(4, len(traj)) + 1):
            pvz -= GRAVITY_PLAYER * SIM_DT
            pz = max(0.0, pz + pvz * SIM_DT)
            px += me["vx"] * SIM_DT
            py += me["vy"] * SIM_DT
            _, bx, by, bz, *_ = traj[s - 1]
            dx, dy, dz = bx - px, by - py, bz - (pz + 0.74)
            d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
            if pz > 0.38 and d3 <= 1.36:
                hit = (bx, by, bz, px, py, pz, pvz, dx, dy, dz, d3)
                break
        if hit is None:
            return None
        bx, by, bz, cx, cy, pz, pvz, dx, dy, dz, d3 = hit
        if bx > NET_X - 0.1:
            return None
        combo = b["last_touch_team"] == 0 and b["last_touch_slot"] != me["slot"]
        mom = 0.78 + 0.28 * _clamp(math.hypot(me["vx"], me["vy"]) / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(pvz) - 2.3) / 6.0
        hpen = max(0.0, 1.0 - pz) * 0.22
        timing = _clamp(1.0 - apex_err * 0.24 - hpen, 0.72, 1.0)
        imp = _clamp(apex_err * 0.35 + hpen * 0.4, 0.0, 0.32)
        esc = state.get("rally_speed_mult", 1.0)
        spd = SPIKE_BASE_SPEED * mom * timing * esc * (COMBO_SPIKE_MULT if combo else 1.0)
        dd = max(1e-4, d3)
        lp = self._late_plan(state, (bx, by, bz), touches)
        if lp is not None:
            return ("set", (lp[1], lp[2], lp[3]), lp[4], 0.0)
        best = self._solve_spike((bx, by, bz), spd, opps, wind, (imp, dx / dd, dy / dd, dz / dd))
        if best is None:
            # no clean spike: set instead (to teammate if allowed, else deep over the net)
            b0 = (bx, by, bz)
            if touches <= 1 and state.get("rally_time", 0.0) < 24.6:
                sb = self._solve_set(b0, ATTACK_X, _clamp(state["teammate"]["y"], 1.0, 7.0), ATTACK_Z, wind)
            else:
                sb = self._solve_set(b0, 12.8, _clamp(8.0 - by, 1.5, 6.5), 0.6, wind, flight=1.3)
            if sb is None:
                return None
            return ("set", (sb[1], sb[2], sb[3]), sb[4], 0.0)
        _, ax, ay, az, pw, st = best
        return ("spike", (ax, ay, az), pw, st)
