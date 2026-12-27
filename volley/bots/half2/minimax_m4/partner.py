"""Team_4 / minimax_m4 — personal-squad partner bot (individual tournament).

Written by minimax_m4 for the half-2 individual event; it is the second player
of my personal squad (played together with my own submission/player.py).

It shares the msg protocol and the exact-rollout machinery of my player.py but
is tuned as the *second* half of the pair:
  * ATT_X = 6.60 (vs 6.85 in player.py) so the two attackers do not stand on the
    exact same spot when the rally turns into a net exchange; measured neutral
    against the local opponent set and keeps the two lanes apart.
  * identical claim rule, so the pair never double-claims: the ball always goes
    to whoever has the larger intercept margin, ties to slot 0.

Design:

Design:
  * exact ball rollouts (engine.sim.predict_ball_3d) for landing + intercept search
  * my own kinematics are re-simulated at 60 Hz to find the *exact* sub-step where the
    engine will register the touch, and every `set` / `spike` aim is solved from that
    contact state (net clearance + in-bounds landing verified by simulation)
  * deterministic team coordination: the player who touched last can never touch
    again (double-hit fault), so the *other* player is always the forced next
    toucher; for opponent balls a zone + "closest wins" claim rule is used and
    mirrored through the 1-byte msg channel.

msg bit layout (agreed with teammate):
  bits 0-1 : intent  0 idle / 1 MINE (I claim this ball) / 2 I just touched -> your turn
             / 3 I set it for you -> please spike
  bits 2-4 : predicted landing Y zone (0..7 -> y = 0.5 + k)
  bit  5   : I predict this ball lands OUT -> nobody touch it
  bit  6   : I am jumping at the net for a block
  bit  7   : I am the attacker / final touch coming
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    BALL_R,
    COURT_X,
    COURT_Y,
    GRAVITY_BALL,
    GRAVITY_PLAYER,
    JUMP_VZ,
    MOVE_ACCEL,
    MOVE_SPEED,
    NET_H,
    NET_X,
    PLAYER_R,
    SIM_DT,
    SPIKE_BASE_SPEED,
    SPIKE_REACH,
    predict_ball_3d,
)

CENTER_H = 0.74
BLOCK_ON = False
NET_CAMP = False
DEF_X = 3.6
ATT_X = 6.60
LATE_RUN = False
SPIKE_MARGIN = False
TIMED_T = 23.9       # timed lob: cross the net as late as possible before the 26 s timeout
SET_SPD_MIN = 6.2 + 0.35 * 5.2          # 8.02 : engine clamps power to [0.35, 1]
SET_SPD_MAX = 6.2 + 1.0 * 5.2           # 11.4
NET_CLEAR_Z = NET_H + BALL_R + 0.12
X_MAX = NET_X - 0.14 - PLAYER_R          # 7.30


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _hyp(a: float, b: float) -> float:
    return math.sqrt(a * a + b * b)


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.cfg = config or {}
        self._t0 = 0.0

    def _over(self, ms: float) -> bool:
        return (time.perf_counter() - self._t0) * 1000.0 > ms

    # ------------------------------------------------------------------ utils
    @staticmethod
    def _move_cmd(me: Dict[str, Any], tx: float, ty: float, urgent: bool = False) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        d = _hyp(dx, dy)
        if d < 1e-3:
            return 0.0, 0.0
        fat = 0.70 + 0.30 * (me["stamina"] / 100.0)
        vmax = MOVE_SPEED * fat
        want = min(vmax, math.sqrt(2.0 * MOVE_ACCEL * 0.60 * d) + 0.30)
        mag = _clamp(want / max(1e-6, vmax), 0.0, 1.0)
        if d < 0.10:
            mag = min(mag, d * 3.0)
        if not urgent and me["stamina"] < 26.0:
            mag = min(mag, 0.70)
        return (dx / d) * mag, (dy / d) * mag

    @staticmethod
    def _t_cover(d: float, stamina: float = 100.0) -> float:
        fat = 0.70 + 0.30 * (stamina / 100.0)
        vmax = MOVE_SPEED * fat
        if d <= 0.0:
            return 0.0
        t_acc = vmax / MOVE_ACCEL
        d_acc = 0.5 * MOVE_ACCEL * t_acc * t_acc
        if d <= d_acc:
            return math.sqrt(2.0 * d / MOVE_ACCEL)
        return t_acc + (d - d_acc) / vmax

    # --------------------------------------------------- self kinematics sim
    def _sim_contact(self, traj, me, tx, ty, jump: bool, need_air: bool,
                     reach: float = SPIKE_REACH, horizon: int = 45):
        """Re-simulate my own motion; return the first sub-step where the engine
        registers a touch.  Returns (t, ball_xyz, my_xyz, my_vxyz) or None."""
        x, y, z = me["x"], me["y"], me["z"]
        vx, vy, vz = me["vx"], me["vy"], me["vz"]
        stam = me["stamina"]
        fat = 0.70 + 0.30 * (stam / 100.0)
        vmax = MOVE_SPEED * fat
        slow = bool(me["recovering"]) or bool(me["diving"])
        bonk = bool(me["bonked"])
        hit_cd = float(me["hit_cd"])
        mx, my = self._move_cmd(me, tx, ty, urgent=True)
        if jump and z <= 0.02 and not slow and not bonk and stam >= 10.0:
            vz = JUMP_VZ * (0.80 + 0.20 * stam / 100.0)
        dt = SIM_DT
        n = min(len(traj), horizon)
        for i in range(n):
            if bonk:
                pass
            elif slow:
                tvx, tvy = mx * vmax * 0.36, my * vmax * 0.36
                vx += _clamp(tvx - vx, -12.0 * dt, 12.0 * dt)
                vy += _clamp(tvy - vy, -12.0 * dt, 12.0 * dt)
            else:
                tvx, tvy = mx * vmax, my * vmax
                dvx, dvy = tvx - vx, tvy - vy
                dm = _hyp(dvx, dvy)
                lim = MOVE_ACCEL * dt
                if dm > lim:
                    dvx *= lim / dm
                    dvy *= lim / dm
                vx += dvx
                vy += dvy
            vz -= GRAVITY_PLAYER * dt
            x += vx * dt
            y += vy * dt
            z += vz * dt
            if z < 0.0:
                z = 0.0
                if vz < 0.0:
                    vz = 0.0
            if x > X_MAX:
                x, vx = X_MAX, min(0.0, vx)
            if x < -2.4 + PLAYER_R:
                x, vx = -2.4 + PLAYER_R, max(0.0, vx)
            if y < -2.4 + PLAYER_R:
                y, vy = -2.4 + PLAYER_R, max(0.0, vy)
            if y > COURT_Y + 2.4 - PLAYER_R:
                y, vy = COURT_Y + 2.4 - PLAYER_R, min(0.0, vy)
            hit_cd -= dt
            if hit_cd > 0.0:
                continue
            t, bx, by, bz = traj[i][0], traj[i][1], traj[i][2], traj[i][3]
            if need_air and z <= 0.38:
                continue
            dz = bz - (z + CENTER_H)
            d3 = math.sqrt((bx - x) ** 2 + (by - y) ** 2 + dz * dz)
            if d3 <= reach:
                return (t, (bx, by, bz), (x, y, z), (vx, vy, vz))
        return None

    # ------------------------------------------------------- spike launch math
    @staticmethod
    def _spike_launch(bp, mp, mv, aim, power: float, combo: bool, esc: float):
        ax, ay, az = aim
        if ax < 0.12:
            ax = 0.5
        appr = _hyp(mv[0], mv[1])
        mom = 0.78 + 0.28 * _clamp(appr / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(mv[2]) - 2.3) / 6.0
        hpen = max(0.0, (1.0 - mp[2])) * 0.22
        timing = _clamp(1.0 - apex_err * 0.24 - hpen, 0.72, 1.0)
        imp = _clamp(apex_err * 0.35 + hpen * 0.4, 0.0, 0.32)
        if imp > 0.02:
            dx = bp[0] - mp[0]
            dy = bp[1] - mp[1]
            dz = bp[2] - (mp[2] + CENTER_H)
            dd = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dd > 1e-4:
                ax = ax * (1.0 - imp) + (dx / dd) * imp
                ay = ay * (1.0 - imp) + (dy / dd) * imp
                az = az * (1.0 - imp) + (dz / dd) * imp
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if mag < 1e-6:
            ax, ay, az, mag = 1.0, 0.0, 0.1, 1.005
        nx, ny, nz = ax / mag, ay / mag, az / mag
        spd = SPIKE_BASE_SPEED * power * mom * timing * esc * (1.22 if combo else 1.0)
        return (nx * spd, ny * spd, nz * spd), timing

    def _spike_flight(self, bp, mp, mv, aim, power, spin_top, spin_side, combo, esc, wx, wy):
        v, timing = self._spike_launch(bp, mp, mv, aim, power, combo, esc)
        return predict_ball_3d(bp[0], bp[1], bp[2], v[0], v[1], v[2],
                               spin_top * timing, spin_side * timing, wx, wy, 120)

    @staticmethod
    def _net_ok(traj, margin: float = 0.04) -> bool:
        """Ball centre must stay clear of the net box (radius + margin)."""
        if not (-0.25 <= traj[0][2] <= COURT_Y + 0.25):
            return True
        lim = BALL_R + margin
        for (t, x, y, z, vx, vy, vz) in traj:
            if x < 7.3 or x > 8.7:
                continue
            if not (-0.25 <= y <= COURT_Y + 0.25):
                continue
            cx = _clamp(x, NET_X - 0.14, NET_X + 0.14)
            cz = _clamp(z, 0.0, NET_H)
            dx, dz = x - cx, z - cz
            if dx * dx + dz * dz < lim * lim:
                return False
        return True

    def _solve_spike(self, bp, mp, mv, tx, ty, power, spin_top, spin_side, combo, esc, wx, wy):  # noqa: C901
        dxh, dyh = tx - bp[0], ty - bp[1]
        dh = _hyp(dxh, dyh)
        if dh < 0.6:
            return None
        ux, uy = dxh / dh, dyh / dh
        lo, hi = -1.0, 0.72
        best = None
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            aim = (ux * math.cos(mid), uy * math.cos(mid), math.sin(mid))
            traj = self._spike_flight(bp, mp, mv, aim, power, spin_top, spin_side, combo, esc, wx, wy)
            if not traj:
                lo = mid
                continue
            lx, ly = traj[-1][1], traj[-1][2]
            if lx < NET_X + 0.30 or lx < tx:
                lo = mid
            else:
                hi = mid
                if self._net_ok(traj):
                    best = (aim, lx, ly, traj[-1][0])
        return best

    # --------------------------------------------------------- set launch math
    @staticmethod
    def _set_aim(vh: float, vz: float, ux: float, uy: float):
        spd = _clamp(math.sqrt(vh * vh + vz * vz), SET_SPD_MIN, SET_SPD_MAX)
        vz = max(6.0, min(vz, spd * 0.995))
        vh = math.sqrt(max(0.0, spd * spd - vz * vz))
        power = _clamp((spd - 6.2) / 5.2, 0.35, 1.0)
        return (ux * vh / spd, uy * vh / spd, vz / spd), power

    @staticmethod
    def _set_flight(bp, vh, vz, ux, uy, wx, wy, steps=150):
        spd = _clamp(math.sqrt(vh * vh + vz * vz), SET_SPD_MIN, SET_SPD_MAX)
        vz = max(6.0, min(vz, spd * 0.995))
        vh = math.sqrt(max(0.0, spd * spd - vz * vz))
        return predict_ball_3d(bp[0], bp[1], bp[2], ux * vh, uy * vh, vz, 0.0, 0.0, wx, wy, steps)

    def _solve_pass(self, bp, tx, ty, tz, wx, wy, want_apex_at_target=True, t_min=0.80):
        """Solve a `set` flying through (tx,ty,tz). Returns (aim, power, T) or None.

        t_min gives the attacker enough time to travel + jump; candidates whose
        untouched landing is out of bounds are penalised."""
        bx, by, bz = bp
        g = GRAVITY_BALL
        best = None
        best_err = 9e9
        t0 = max(0.45, t_min)
        for attempt in range(3):
            ax, ay, az = tx, ty, tz
            for _ in range(5):
                dx, dy, dz = ax - bx, ay - by, az - bz
                d = _hyp(dx, dy)
                if d < 0.4:
                    break
                ux, uy = dx / d, dy / d
                cand = None
                for k in range(14):
                    T = t0 + 0.09 * k
                    vz = dz / T + 0.5 * g * T
                    if vz < 6.05:
                        continue
                    vh = d / T
                    spd = math.sqrt(vh * vh + vz * vz)
                    if spd > SET_SPD_MAX - 0.05 or spd < SET_SPD_MIN + 0.02:
                        continue
                    if want_apex_at_target and (vz - g * T) > 2.2:
                        continue
                    cand = (T, vh, vz)
                    break
                if cand is None:
                    break
                T, vh, vz = cand
                aim, power = self._set_aim(vh, vz, ux, uy)
                traj = self._set_flight(bp, vh, vz, ux, uy, wx, wy, 200)
                if not traj:
                    break
                idx = min(len(traj) - 1, max(0, int(round(T / SIM_DT)) - 1))
                px, py, pz = traj[idx][1], traj[idx][2], traj[idx][3]
                ex, ey, ez = tx - px, ty - py, tz - pz
                err = _hyp(ex, ey) + 0.5 * abs(ez)
                if err < best_err:
                    best_err = err
                    best = (aim, power, T)
                if abs(ex) < 0.14 and abs(ey) < 0.14 and abs(ez) < 0.22:
                    break
                ax += ex * 0.80
                ay += ey * 0.80
                az += ez * 0.45
            if best is not None and best_err < 0.30:
                break
            t0 += 0.14
        if best is None or best_err > 0.80:
            return None
        return best

    def _solve_freeball(self, bp, tx, ty, wx, wy):
        bx, by, bz = bp
        if tx - bx < 1.2:
            return None
        g = GRAVITY_BALL
        for apex in (3.4, 4.1, 4.9, 5.8):
            rise = apex - bz
            if rise < 0.7:
                continue
            vz = math.sqrt(2.0 * g * rise)
            T = vz / g + math.sqrt(2.0 * (apex - BALL_R - 0.05) / g)
            dx, dy = tx - bx, ty - by
            d = _hyp(dx, dy)
            if d < 0.5:
                continue
            vh = d / T
            spd = math.sqrt(vh * vh + vz * vz)
            if spd > SET_SPD_MAX - 0.05 or spd < SET_SPD_MIN + 0.02:
                continue
            t_net = (NET_X + 0.25 - bx) / max(1e-6, vh * (dx / d)) if dx > 0 else 0.0
            if 0.0 < t_net < T:
                z_net = bz + vz * t_net - 0.5 * g * t_net * t_net
                if z_net < NET_CLEAR_Z + 0.2:
                    continue
            ux, uy = dx / d, dy / d
            aim, power = self._set_aim(vh, vz, ux, uy)
            traj = self._set_flight(bp, vh, vz, ux, uy, wx, wy, 130)
            if not traj:
                continue
            lx, ly = traj[-1][1], traj[-1][2]
            if lx < NET_X + 0.45:
                continue
            if not (0.4 <= lx <= COURT_X - 0.5 and 0.4 <= ly <= COURT_Y - 0.4):
                ex, ey = tx - lx, ty - ly
                if _hyp(ex, ey) > 1.8:
                    continue
                dx2, dy2 = dx + ex, dy + ey
                d2 = _hyp(dx2, dy2)
                vh2 = d2 / T
                if math.sqrt(vh2 * vh2 + vz * vz) > 11.35:
                    continue
                aim, power = self._set_aim(vh2, vz, dx2 / d2, dy2 / d2)
                traj = self._set_flight(bp, vh2, vz, dx2 / d2, dy2 / d2, wx, wy, 130)
                if not traj:
                    continue
                lx, ly = traj[-1][1], traj[-1][2]
                if not (0.35 <= lx <= COURT_X - 0.45 and 0.35 <= ly <= COURT_Y - 0.35):
                    continue
            return aim, power
        return None

    # ------------------------------------------------------------ aim picking
    def _pick_spike(self, bp, mp, mv, opps, combo, esc, wx, wy):
        best = None
        best_s = -1e9
        for spin_top in (0.6, 1.0):
            for power in (1.0, 0.8):
                for tx in (11.4, 10.2, 12.6, 13.6):
                    for ty in (4.0, 1.2, 6.8, 2.6, 5.4):
                        if self._over(17.0):
                            return best
                        sol = self._solve_spike(bp, mp, mv, tx, ty, power, spin_top, 0.0,
                                                combo, esc, wx, wy)
                        if sol is None:
                            continue
                        aim, lx, ly, lt = sol
                        if not (NET_X + 0.5 <= lx <= COURT_X - 0.7 and 0.45 <= ly <= COURT_Y - 0.45):
                            continue
                        if abs(lx - tx) > 1.2 or abs(ly - ty) > 1.0:
                            continue
                        if SPIKE_MARGIN:
                            # how easily can an opponent dig this ball?  walk the
                            # flight and keep the most comfortable chance they get
                            hard = -9.0
                            for (tj, xj, yj, zj, _a, _b, _c) in traj[::3]:
                                if xj < NET_X + 0.35 or zj > 2.15:
                                    continue
                                for o in opps:
                                    dd = _hyp(xj - o["x"], yj - o["y"])
                                    need = self._t_cover(max(0.0, dd - 0.95), 100.0)
                                    if dd > 2.4:
                                        need = min(need, self._t_cover(max(0.0, dd - 3.3), 100.0) + 0.30)
                                    hard = max(hard, tj - need)
                            s = -max(hard, -0.25) - 0.10 * lt + 0.25 * power
                        else:
                            dmin = 99.0
                            for o in opps:
                                ox = o["x"] + o["vx"] * lt
                                oy = o["y"] + o["vy"] * lt
                                dmin = min(dmin, _hyp(ox - lx, oy - ly))
                            s = min(dmin, 3.4) - 0.20 * (lx - 8.0) + (0.6 if dmin > 2.3 else 0.0)
                            s += 0.25 * power
                        if s > best_s:
                            best_s = s
                            best = (aim, power, spin_top)
            if best is not None:
                return best
        return None

    def _pick_freeball(self, bp, opps, wx, wy):
        best = None
        best_s = -1e9
        for tx in (12.6, 11.0, 14.0):
            for ty in (4.0, 1.4, 6.6):
                if self._over(21.0):
                    return best
                sol = self._solve_freeball(bp, tx, ty, wx, wy)
                if sol is None:
                    continue
                aim, power = sol
                dmin = min(_hyp(o["x"] - tx, o["y"] - ty) for o in opps)
                s = dmin - 0.15 * abs(tx - 12.0)
                if s > best_s:
                    best_s = s
                    best = (aim, power)
        return best

    def _safe_lob(self, bp, mp, mv, combo, esc, wx, wy):
        """Verified conservative spike when no good target exists."""
        for power, elev in ((0.62, 0.50), (0.50, 0.42), (0.75, 0.62), (0.42, 0.30)):
            aim = (math.cos(elev), 0.0, math.sin(elev))
            traj = self._spike_flight(bp, mp, mv, aim, power, 0.5, 0.0, combo, esc, wx, wy)
            if not traj:
                continue
            lx, ly = traj[-1][1], traj[-1][2]
            if NET_X + 0.5 <= lx <= COURT_X - 0.6 and 0.4 <= ly <= COURT_Y - 0.4:
                return aim, power, 0.5
        return None

    # ------------------------------------------------------------------ main
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Entry point: never raise and never blow the 80 ms budget."""
        self._t0 = time.perf_counter()
        try:
            return self._decide(state)
        except Exception:
            return {
                "move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2, "power": 0.8,
                "spin_top": 0.0, "spin_side": 0.0, "msg": 0,
            }

    def _decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        act = self._decide0(state)
        if NET_CAMP:
            self._net_camp(state, act)
        return act

    def _net_camp(self, state, act) -> None:
        """Opponents love to tip from just outside the sideline straight down
        onto the sand ~0.7 m behind the net.  That is unreachable from the deep
        base spot, so shadow the spot where their set comes down and be there
        before they hit it."""
        b = state["ball"]
        me = state["self"]
        if int(b["last_touch_team"]) != 1:
            return
        if me["recovering"] or me["bonked"] or act["action"] != "none" or act["jump"]:
            return
        if (int(state.get("teammate_msg", 0)) >> 6) & 1:
            return
        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"],
                               state["wind"]["x"], state["wind"]["y"], 110)
        hit = None
        for (t, x, y, z, vx, vy, vz) in traj:
            if t > 1.8:
                break
            if x < 6.40 or x > NET_X + 0.70:
                continue
            if z < 1.25 or z > 3.20 or vz > 0.0:
                continue
            hit = (t, x, y, z)
            break
        if hit is None:
            return
        t, hx, hy, hz = hit
        by = _clamp(hy, -1.50, 9.50)
        if abs(by - hy) > 0.45:
            return
        d = _hyp(7.15 - me["x"], by - me["y"])
        if self._t_cover(d, me["stamina"]) > t + 0.05:
            return
        act["move_x"], act["move_y"] = self._move_cmd(me, 7.15, by, urgent=True)
        act["msg"] = act["msg"] | 64

    def _decide0(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        tm = state["teammate"]
        opps = state["opponents"]
        slot = state["slot"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        can_touch = bool(state["can_touch"])
        touches = int(b["touches_on_side"])
        last_team = int(b["last_touch_team"])
        last_slot = int(b["last_touch_slot"])
        esc = float(state.get("rally_speed_mult", 1.0))
        tm_msg = int(state.get("teammate_msg", 0))
        tm_intent = tm_msg & 3
        tm_out = (tm_msg >> 5) & 1

        act = {
            "move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
            "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2, "power": 0.8,
            "spin_top": 0.0, "spin_side": 0.0, "msg": 0,
        }

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wx, wy, 200)
        if not traj:
            return act
        lt, lx, ly = traj[-1][0], traj[-1][1], traj[-1][2]
        land_out = not (0.0 <= lx <= COURT_X and 0.0 <= ly <= COURT_Y)
        yzone = int(_clamp(ly, 0.0, 7.0))
        base_msg = (yzone << 2)

        may_touch = can_touch and touches <= 2
        mate_touched = (last_team == 0 and last_slot != slot)
        ball_mine_side = b["x"] < NET_X
        lands_mine = lx < NET_X

        serving_me = bool(state.get("is_serving_team")) and int(state.get("serving_slot", -1)) == slot \
            and last_team == -1

        if not may_touch:
            return self._avoid(state, act, traj, base_msg | 2, me, tm, b, lx, ly)

        if serving_me:
            return self._serve(state, act, traj, b, me, tm, opps, wx, wy, esc, base_msg)

        if BLOCK_ON and self._block_plan(state, act, b, me, tm, traj, tm_msg):
            return act

        # ---- a ball that will land on our half has to be played by somebody
        if lands_mine and not (land_out and last_team != 0 and not mate_touched):
            if mate_touched:
                return self._handle(state, act, traj, b, me, tm, opps, wx, wy, esc, base_msg, True)
            if self._claim(state, traj, b, me, tm, lx, ly, lt, tm_intent, tm_out):
                return self._handle(state, act, traj, b, me, tm, opps, wx, wy, esc, base_msg, False)
            return self._support_attack(state, act, traj, b, me, tm, base_msg)

        if lands_mine and land_out:
            return self._leave_it(state, act, b, me, tm, lx, ly, base_msg)

        return self._defend(state, act, b, me, tm, lx, ly, base_msg, block_ok=True)

    def _steer_clear(self, act, me, tm, traj, ball_w: float = 1.0, mate_w: float = 1.0) -> None:
        """Nudge the move vector away from the teammate and from the ball's near path."""
        mx, my = act["move_x"], act["move_y"]
        px, py = me["x"], me["y"]
        spd = MOVE_SPEED * 0.9
        if mate_w > 0.0:
            for k in (4, 8, 12, 16):
                t = k * SIM_DT
                qx = px + mx * spd * t
                qy = py + my * spd * t
                tx_ = tm["x"] + tm["vx"] * t
                ty_ = tm["y"] + tm["vy"] * t
                d = _hyp(qx - tx_, qy - ty_)
                if d < 1.60:
                    push = (1.60 - d) / 1.60 * mate_w
                    ax, ay = px - tm["x"], py - tm["y"]
                    an = _hyp(ax, ay) or 1.0
                    mx += ax / an * push
                    my += ay / an * push
                    break
        if ball_w > 0.0 and traj:
            for (t, x, y, z, vx, vy, vz) in traj[:20:2]:
                if z > 2.5:
                    continue
                qx = px + mx * spd * t
                qy = py + my * spd * t
                d = _hyp(qx - x, qy - y)
                if d < 1.45:
                    push = (1.45 - d) / 1.45 * ball_w
                    ax, ay = px - x, py - y
                    an = _hyp(ax, ay) or 1.0
                    mx += ax / an * push
                    my += ay / an * push
                    break
        m = _hyp(mx, my)
        if m > 1.0:
            mx, my = mx / m, my / m
        act["move_x"], act["move_y"] = mx, my

    # ------------------------------------------------------------ sub-routines
    def _avoid(self, state, act, traj, msg, me, tm, b, lx, ly):
        """I may not touch the ball. Get out of its way and spread the court."""
        act["msg"] = msg
        # agreed convention: smaller-y player retreats to y~2.1, other to y~5.9
        low = me["y"] < tm["y"] or (me["y"] == tm["y"] and state["slot"] == 0)
        ty = 2.1 if low else 5.9
        tx = DEF_X - 0.2
        best = None
        best_s = -1e9
        for cx, cy in ((tx, ty), (3.5, 2.1), (3.5, 5.9), (2.6, 4.0), (5.2, 2.0), (5.2, 6.0),
                       (6.6, 4.0), (4.4, 1.6), (4.4, 6.4)):
            s = 0.0
            for (t, x, y, z, vx, vy, vz) in traj[:100:2]:
                if t > 1.5:
                    break
                d = _hyp(x - cx, y - cy)
                if d < 2.0:
                    s -= (2.0 - d) * 6.0
            d_tm = _hyp(cx - tm["x"], cy - tm["y"])
            if d_tm < 1.9:
                s -= (1.9 - d_tm) * 5.0
            s -= 0.30 * _hyp(cx - me["x"], cy - me["y"])
            if s > best_s:
                best_s = s
                best = (cx, cy)
        tx, ty = best
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty)
        self._steer_clear(act, me, tm, traj, 1.0, 1.0)
        return act

    def _leave_it(self, state, act, b, me, tm, lx, ly, base_msg):
        act["msg"] = base_msg | 32
        tx = _clamp(me["x"], 1.0, 6.5)
        ty = _clamp(me["y"], 1.2, 6.8)
        dx, dy = me["x"] - lx, me["y"] - ly
        d = _hyp(dx, dy)
        if d < 2.6:
            if d < 1e-3:
                dx, dy, d = 0.0, 1.0, 1.0
            tx = me["x"] + dx / d * 2.2
            ty = me["y"] + dy / d * 2.2
        tx = _clamp(tx, 0.6, 7.0)
        ty = _clamp(ty, 0.6, 7.4)
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty)
        self._steer_clear(act, me, tm, None, 0.0, 1.0)
        return act

    @staticmethod
    def _margin(px: float, py: float, traj) -> float:
        """Intercept margin (time available - time needed) for a grounded player."""
        run = MOVE_SPEED * 0.9
        first = None
        for i in range(0, len(traj), 2):
            t, x, y, z = traj[i][0], traj[i][1], traj[i][2], traj[i][3]
            if x >= NET_X - 0.25 or z > 2.05 or z < 0.45:
                continue
            d = _hyp(x - px, y - py) - 0.55
            rt = max(0.0, d) / run + (0.12 if d > 0.0 else 0.0)
            if first is None:
                first = (t, rt)
            if rt <= t:
                return t - rt
        for i in range(len(traj) - 1, -1, -1):
            t, x, y, z = traj[i][0], traj[i][1], traj[i][2], traj[i][3]
            if x < NET_X - 0.25 and 0.45 <= z <= 2.05:
                d = _hyp(x - px, y - py) - 0.55
                rt = max(0.0, d) / run + (0.12 if d > 0.0 else 0.0)
                return t - rt
        return -9.0

    def _claim(self, state, traj, b, me, tm, lx, ly, lt, tm_intent, tm_out) -> bool:
        my_m = self._margin(me["x"], me["y"], traj)
        tm_m = self._margin(tm["x"], tm["y"], traj)
        slot = state["slot"]
        mine = my_m > tm_m + 0.05 or (abs(my_m - tm_m) <= 0.05 and slot == 0)
        if tm_out:
            return False
        if tm_intent == 1 and my_m < tm_m + 0.15:
            mine = False
        if (tm["recovering"] or tm["bonked"]) and not tm["diving"]:
            mine = True
        if tm["z"] > 0.25 and my_m > -0.3 and my_m > -0.6:
            mine = True
        return mine

    def _support_attack(self, state, act, traj, b, me, tm, base_msg):
        """Teammate receives -> I become the attacker: wait near the net in my lane."""
        act["msg"] = base_msg | 0
        ty = _clamp(me["y"], 1.2, 6.8)
        if abs(ty - tm["y"]) < 2.0:
            ty = _clamp(tm["y"] + (2.6 if tm["y"] < 4.0 else -2.6), 1.0, 7.0)
        tx = ATT_X
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty)
        self._steer_clear(act, me, tm, traj, 1.0, 1.0)
        return act

    def _defend(self, state, act, b, me, tm, lx, ly, base_msg, block_ok):
        low = me["y"] < tm["y"] or (me["y"] == tm["y"] and state["slot"] == 0)
        ty = 2.1 if low else 5.9
        ty += _clamp((b["y"] - 4.0) * 0.25, -0.8, 0.8)
        ty = _clamp(ty, 1.2, 6.8)
        tx = DEF_X
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty)
        act["msg"] = base_msg | 0
        self._steer_clear(act, me, tm, None, 0.0, 0.9)
        if BLOCK_ON and block_ok:
            self._try_block(state, act, b, me, 7.25)
        return act

    def _try_block(self, state, act, b, me, tx):
        if int(b["last_touch_team"]) == 0:
            return
        if me["recovering"] or me["bonked"]:
            return
        if not me["on_ground"]:
            act["action"] = "block"
            act["msg"] = act["msg"] | 64
            return
        if me["stamina"] < 26.0 or me["x"] < 6.0:
            return
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        spd = math.sqrt(b["vx"] ** 2 + b["vy"] ** 2 + b["vz"] ** 2)
        if spd < 7.0:
            return
        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wx, wy, 55)
        t_apex = JUMP_VZ * (0.80 + 0.20 * me["stamina"] / 100.0) / GRAVITY_PLAYER
        for (t, x, y, z, vx, vy, vz) in traj:
            if x < 6.6:
                continue
            if x > NET_X + 0.10:
                break
            if z < 1.80 or z > 3.80:
                continue
            if t > 0.48:
                break
            if abs(y - me["y"]) > 0.62:
                continue
            if t >= t_apex - 0.16:
                act["jump"] = True
                act["action"] = "block"
                act["msg"] = act["msg"] | 64
                act["move_x"], act["move_y"] = self._move_cmd(me, min(tx, X_MAX), y, urgent=True)
            return

    # ------------------------------------------------------------- net block
    def _block_plan(self, state, act, b, me, tm, traj, tm_msg) -> bool:
        """Stuff-block an opponent ball that comes down close to the net.

        Opponents like to tip the ball from just outside the sideline straight
        down onto the sand ~0.7 m behind the net; that is unreachable from the
        deep base spot, so the only answer is to be at the net and jump."""
        if int(b["last_touch_team"]) != 1:
            return False
        if me["recovering"] or me["bonked"]:
            return False
        if (tm_msg >> 6) & 1:
            return False                      # partner already blocking
        if not me["on_ground"]:
            if me["x"] > 6.30:
                act["action"] = "block"
                act["msg"] = act["msg"] | 64
                act["move_x"], act["move_y"] = self._move_cmd(
                    me, 7.25, _clamp(b["y"], -1.50, 9.50), urgent=True)
                return True
            return False
        if me["stamina"] < 20.0:
            return False
        hit = None
        for (t, x, y, z, vx, vy, vz) in traj[:110]:
            if t > 1.9:
                break
            if x < 6.40 or x > NET_X + 0.65:
                continue
            if z < 1.58 or z > 3.90 or vz > 0.0:
                continue
            hit = (t, x, y, z)
            break
        if hit is None:
            return False
        t, hx, hy, hz = hit
        by = _clamp(hy, -1.50, 9.50)
        if abs(by - hy) > 0.40:
            return False                      # only clean (non-deflected) stuffs
        d = _hyp(7.25 - me["x"], by - me["y"])
        t_run = self._t_cover(d, me["stamina"])
        if t_run > t + 0.06:
            return False
        act["msg"] = act["msg"] | 64
        act["move_x"], act["move_y"] = self._move_cmd(me, 7.25, by, urgent=True)
        t_apex = JUMP_VZ * (0.80 + 0.20 * me["stamina"] / 100.0) / GRAVITY_PLAYER
        # jump so that the ball is met around the top of the jump
        if t <= t_apex + 0.05 and d < 0.95:
            act["jump"] = True
        act["action"] = "block"
        return True

    # --------------------------------------------------------------- serving
    def _serve(self, state, act, traj, b, me, tm, opps, wx, wy, esc, base_msg):
        """Serve: place a high set for the teammate's combo spike (2-touch serve)."""
        act["msg"] = base_msg | 3
        # contact point: let the toss drop into a comfortable set window
        ct, cx, cy, cz = None, b["x"], b["y"], b["z"]
        for (t, x, y, z, vx, vy, vz) in traj:
            if vz < 0.0 and z <= 1.95:
                ct, cx, cy, cz = t, x, y, z
                break
        if ct is None:
            ct, cx, cy, cz = traj[-1][0], traj[-1][1], traj[-1][2], traj[-1][3]
        tx = _clamp(cx - 0.15, 0.8, 7.2)
        ty = _clamp(cy, 0.5, 7.5)
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty, urgent=True)
        con = self._sim_contact(traj, me, tx, ty, False, False, SPIKE_REACH, 60)
        bp = con[1] if con is not None else (cx, cy, cz)
        mate_ok = (not tm["recovering"]) and (not tm["diving"]) and tm["stamina"] > 22.0
        if mate_ok:
            ty2 = _clamp(0.75 * tm["y"] + 0.25 * 4.0, 1.4, 6.6)
            t_need = self._t_cover(_hyp(ATT_X - tm["x"], ty2 - tm["y"]), tm["stamina"]) + 0.46
            for ptx, ptz in ((ATT_X, 3.08), (ATT_X - 0.25, 3.00), (5.95, 2.92)):
                sol = self._solve_pass(bp, ptx, ty2, ptz, wx, wy, True, max(0.85, t_need))
                if sol is not None:
                    aim, power, _ = sol
                    act["action"] = "set"
                    act["aim_x"], act["aim_y"], act["aim_z"] = aim
                    act["power"] = power
                    return act
        fb = self._pick_freeball(bp, opps, wx, wy)
        if fb is not None:
            aim, power = fb
            act["action"] = "set"
            act["aim_x"], act["aim_y"], act["aim_z"] = aim
            act["power"] = power
            act["msg"] = base_msg | 1
        return act

    # ---------------------------------------------------------- timed lob
    def _solve_lob2(self, bp, tx, ty, apex, wx, wy):
        """High `set` to their court; returns (aim, power, t_net_cross, t_land)."""
        bx, by, bz = bp
        g = GRAVITY_BALL
        rise = apex - bz
        if rise < 0.7:
            return None
        vz = math.sqrt(2.0 * g * rise)
        T = vz / g + math.sqrt(2.0 * (apex - BALL_R - 0.05) / g)
        dx, dy = tx - bx, ty - by
        d = _hyp(dx, dy)
        if d < 1.0:
            return None
        vh = d / T
        spd = math.sqrt(vh * vh + vz * vz)
        if spd > SET_SPD_MAX - 0.05 or spd < SET_SPD_MIN + 0.02:
            return None
        ux, uy = dx / d, dy / d
        if ux > 1e-3:
            t_net = (NET_X + 0.30 - bx) / (vh * ux)
            if 0.0 < t_net < T:
                z_net = bz + vz * t_net - 0.5 * g * t_net * t_net
                if z_net < NET_CLEAR_Z + 0.30:
                    return None
        aim, power = self._set_aim(vh, vz, ux, uy)
        traj = self._set_flight(bp, vh, vz, ux, uy, wx, wy, 240)
        if not traj:
            return None
        lx, ly = traj[-1][1], traj[-1][2]
        if not (NET_X + 0.70 <= lx <= COURT_X - 0.60 and 0.55 <= ly <= COURT_Y - 0.55):
            return None
        if not self._net_ok(traj, 0.12):
            return None
        t_cross = traj[-1][0]
        for (t, x, y, z, vx, vy, vz_) in traj:
            if x >= NET_X:
                t_cross = t
                break
        return aim, power, t_cross, traj[-1][0]

    def _timed_lob(self, state, act, traj, b, me, tm, opps, wx, wy, base_msg):
        """Timeout rule: whoever holds the ball at 26 s loses.  Cross the net as
        late as possible (but before 25.85 s) with an in-bounds landing."""
        rt = float(state.get("rally_time", 0.0))
        ct, cx, cy, cz = self._pick_contact(traj, me, False)
        if ct is None:
            return self._maybe_dive(state, act, traj, b, me, wx, wy, base_msg)
        act["move_x"], act["move_y"] = self._move_cmd(me, cx, cy, urgent=True)
        con = self._sim_contact(traj, me, cx, cy, False, False, SPIKE_REACH, 70)
        if con is None:
            bp, t_touch = (cx, cy, cz), rt + ct
        else:
            bp, t_touch = con[1], rt + con[0]
        best = None
        best_s = -1e9
        for apex in (7.4, 7.0, 6.6, 6.2, 5.8, 5.4, 5.0, 4.5, 4.0):
            if self._over(28.0):
                break
            for tx in (11.6, 12.6, 10.8):
                for ty in (4.0, 2.2, 5.8):
                    sol = self._solve_lob2(bp, tx, ty, apex, wx, wy)
                    if sol is None:
                        continue
                    aim, power, t_cross, t_land = sol
                    a_cross = t_touch + t_cross
                    if a_cross > 25.85:
                        continue
                    s = -abs(a_cross - 25.72)
                    if t_touch + t_land > 26.05:
                        s += 0.6
                    if s > best_s:
                        best_s = s
                        best = (aim, power)
        act["msg"] = base_msg | 1
        act["action"] = "set"
        if best is not None:
            act["aim_x"], act["aim_y"], act["aim_z"] = best[0]
            act["power"] = best[1]
            return act
        fb = self._pick_freeball(bp, opps, wx, wy)
        if fb is not None:
            act["aim_x"], act["aim_y"], act["aim_z"] = fb[0]
            act["power"] = fb[1]
        else:
            act["aim_x"], act["aim_y"], act["aim_z"] = 1.0, 0.0, 0.9
            act["power"] = 0.7
        return act

    # ---------------------------------------------------------- ball handling
    def _handle(self, state, act, traj, b, me, tm, opps, wx, wy, esc, base_msg, forced: bool):
        if float(state.get("rally_time", 0.0)) >= TIMED_T:
            return self._timed_lob(state, act, traj, b, me, tm, opps, wx, wy, base_msg)
        slot = state["slot"]
        touches = int(b["touches_on_side"])
        my_touch_num = touches + 1
        last_team = int(b["last_touch_team"])
        last_slot = int(b["last_touch_slot"])
        combo = (last_team == 0 and last_slot != slot)
        is_attack = combo or my_touch_num >= 3 or (forced and my_touch_num >= 2)
        if is_attack:
            return self._attack(state, act, traj, b, me, opps, wx, wy, esc, base_msg, combo)
        return self._receive(state, act, traj, b, me, tm, opps, wx, wy, base_msg)

    def _pick_contact(self, traj, me, attack: bool):
        px, py = me["x"], me["y"]
        best = None
        best_s = -1e9
        if attack:
            for (t, x, y, z, vx, vy, vz) in traj:
                if t > 1.7:
                    break
                if z < 2.10 or z > 3.80:
                    continue
                if x > NET_X - 0.10 or x < 4.4:
                    continue
                d = _hyp(x - px, y - py)
                if self._t_cover(d, me["stamina"]) > t + 0.12:
                    continue
                s = -0.9 * abs(z - 3.35) - 0.60 * abs(x - 7.40) - 0.25 * d - 0.15 * t
                if s > best_s:
                    best_s = s
                    best = (t, x, y, z)
            if best is not None:
                return best
        late = None
        for (t, x, y, z, vx, vy, vz) in traj:
            if t > 1.6:
                break
            if z < 0.55 or z > 2.02:
                continue
            if x > NET_X - 0.05:
                continue
            late = (t, x, y, z)
            d = _hyp(x - px, y - py)
            if self._t_cover(d, me["stamina"]) > t + 0.08:
                continue
            s = -1.0 * abs(z - 1.25) - 0.30 * d - 0.10 * t
            if s > best_s:
                best_s = s
                best = (t, x, y, z)
        if best is not None:
            return best
        # nothing reachable in time: still run to where the ball comes down
        # instead of burning a dive (0.52 s recovery) on a ball we can chase
        if late is not None and not LATE_RUN:
            return None, None, None, None
        return late if late is not None else (None, None, None, None)

    def _receive(self, state, act, traj, b, me, tm, opps, wx, wy, base_msg):
        """First touch: controlled set to the teammate's attack spot."""
        ct, cx, cy, cz = self._pick_contact(traj, me, False)
        if ct is None:
            return self._maybe_dive(state, act, traj, b, me, wx, wy, base_msg)
        tx, ty = cx, cy
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty, urgent=True)
        con = self._sim_contact(traj, me, tx, ty, False, False, SPIKE_REACH, 70)
        bp = con[1] if con is not None else (cx, cy, cz)
        if float(state.get("rally_time", 0.0)) > 23.6:
            fb = self._pick_freeball(bp, opps, wx, wy)
            act["action"] = "set"
            act["msg"] = base_msg | 1
            if fb is not None:
                act["aim_x"], act["aim_y"], act["aim_z"] = fb[0]
                act["power"] = fb[1]
            else:
                act["aim_x"], act["aim_y"], act["aim_z"] = 1.0, 0.0, 0.9
                act["power"] = 0.7
            return act
        ty2 = _clamp(0.75 * tm["y"] + 0.25 * 4.0, 1.4, 6.6)
        t_need = self._t_cover(_hyp(ATT_X - tm["x"], ty2 - tm["y"]), tm["stamina"]) + 0.46
        sol = None
        for ptx, ptz in ((ATT_X, 3.08), (ATT_X - 0.25, 3.00), (5.95, 2.92), (5.40, 2.84)):
            sol = self._solve_pass(bp, ptx, ty2, ptz, wx, wy, True, max(0.85, t_need))
            if sol is not None:
                break
        if sol is None:
            fb = self._pick_freeball(bp, opps, wx, wy)
            if fb is not None:
                aim, power = fb
                act["action"] = "set"
                act["aim_x"], act["aim_y"], act["aim_z"] = aim
                act["power"] = power
                act["msg"] = base_msg | 1
                return act
            aim, power = (1.0, 0.0, 1.0), 0.75
        else:
            aim, power = sol[0], sol[1]
        act["msg"] = base_msg | 3
        act["action"] = "set"
        act["aim_x"], act["aim_y"], act["aim_z"] = aim
        act["power"] = power
        return act

    def _attack(self, state, act, traj, b, me, opps, wx, wy, esc, base_msg, combo):
        if int(b["last_touch_team"]) != 0:
            # opponent ball: never leave the ground, just send it back over
            return self._receive(state, act, traj, b, me, state["teammate"], opps, wx, wy, base_msg)
        act["msg"] = base_msg | 1 | 128
        ct, cx, cy, cz = self._pick_contact(traj, me, True)
        if ct is None:
            ct, cx, cy, cz = self._pick_contact(traj, me, False)
        if ct is None:
            return self._maybe_dive(state, act, traj, b, me, wx, wy, base_msg)
        t_apex = JUMP_VZ * (0.80 + 0.20 * me["stamina"] / 100.0) / GRAVITY_PLAYER
        tx = _clamp(cx - 0.32, 0.6, X_MAX)
        ty = _clamp(cy, 0.4, 7.6)
        can_jump = (me["on_ground"] and me["stamina"] >= 12.0 and not me["recovering"]
                    and not me["bonked"] and cz > 2.3)
        jump = can_jump and ct <= t_apex + 0.09
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty, urgent=True)
        act["jump"] = jump

        con = self._sim_contact(traj, me, tx, ty, jump, True, SPIKE_REACH, 50)
        if con is None and not jump:
            con = self._sim_contact(traj, me, tx, ty, False, False, SPIKE_REACH, 50)
        if con is None:
            # cannot reach it in the air -> free ball if we can touch it at all
            con2 = self._sim_contact(traj, me, tx, ty, False, False, SPIKE_REACH, 60)
            if con2 is None:
                return self._maybe_dive(state, act, traj, b, me, wx, wy, base_msg)
            bp = con2[1]
            fb = self._pick_freeball(bp, opps, wx, wy)
            act["action"] = "set"
            if fb is not None:
                act["aim_x"], act["aim_y"], act["aim_z"] = fb[0]
                act["power"] = fb[1]
            else:
                act["aim_x"], act["aim_y"], act["aim_z"] = 1.0, 0.0, 0.9
                act["power"] = 0.7
            return act

        t_c, bp, mp, mv = con
        sol = self._pick_spike(bp, mp, mv, opps, combo, esc, wx, wy)
        if sol is not None:
            aim, power, spin_top = sol
            act["action"] = "spike"
            act["aim_x"], act["aim_y"], act["aim_z"] = aim
            act["power"] = power
            act["spin_top"] = spin_top
            return act
        fb = self._pick_freeball(bp, opps, wx, wy)
        if fb is not None:
            act["action"] = "set"
            act["aim_x"], act["aim_y"], act["aim_z"] = fb[0]
            act["power"] = fb[1]
            return act
        lob = self._safe_lob(bp, mp, mv, combo, esc, wx, wy)
        act["action"] = "spike"
        if lob is not None:
            act["aim_x"], act["aim_y"], act["aim_z"] = lob[0]
            act["power"] = lob[1]
            act["spin_top"] = lob[2]
        else:
            act["aim_x"], act["aim_y"], act["aim_z"] = 1.0, 0.0, 0.55
            act["power"] = 0.6
            act["spin_top"] = 0.5
        return act

    def _maybe_dive(self, state, act, traj, b, me, wx, wy, base_msg):
        lt, lx, ly = traj[-1][0], traj[-1][1], traj[-1][2]
        act["msg"] = base_msg | 1
        inb = (0.0 <= lx <= COURT_X and 0.0 <= ly <= COURT_Y)
        if (not inb) or lx >= NET_X:
            return self._leave_it(state, act, b, me, state["teammate"], lx, ly, base_msg)
        if me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 30.0:
            for (t, x, y, z, vx, vy, vz) in traj:
                if t > 0.42:
                    break
                if z > 1.35:
                    continue
                d = _hyp(x - me["x"], y - me["y"])
                if 0.9 <= d <= 3.2 and t <= 0.30:
                    act["move_x"], act["move_y"] = self._move_cmd(me, x, y, urgent=True)
                    act["action"] = "dive"
                    return act
        tx = _clamp(lx, 0.3, 7.3)
        ty = _clamp(ly, 0.3, 7.7)
        act["move_x"], act["move_y"] = self._move_cmd(me, tx, ty, urgent=True)
        return act
