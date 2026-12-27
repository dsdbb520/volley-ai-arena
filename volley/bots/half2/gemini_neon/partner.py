"""Team_3 (gemini_neon) Individual Duo Partner — Ultra-Sync Apex-Net Volleyball Bot.

Dedicated paired partner for `submission/player.py` in the Individual Championship:
- Emits `msg = 255` handshake on step 0 of every rally so `player.py` latches Duo Ultra-Sync
  mode at t=0.067s (zero interference with Team_3 grok_47 protocol).
- Uses full 8-bit Duo Ultra-Sync protocol: msg = DSTATE | (Y_SLOT << 3) | (X_ZONE << 6),
  coordinating exact (7.46m, ty, 3.74m) apex-net sets, stamina=100 launch-pad staging,
  60Hz full-momentum airborne-approach spikes, and 100%-coverage 3-tier split defense
  (Ground Run-Set -> Mid-Air Jump-Set [x<=6.24 safe from block_tool] -> Dive-Into-Precision-Set).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    ARENA_MARGIN,
    BALL_AIR_DRAG,
    BALL_MAX_SPEED,
    BALL_R,
    BLOCK_REACH,
    COMBO_SPIKE_MULT,
    COURT_X,
    COURT_Y,
    COURT_Z,
    DECISION_SUBSTEPS,
    GRAVITY_BALL,
    GRAVITY_PLAYER,
    JUMP_VZ,
    MOVE_ACCEL,
    MOVE_SPEED,
    NET_H,
    NET_HALF_THICK,
    NET_X,
    PLAYER_R,
    SPIKE_BASE_SPEED,
    SPIKE_REACH,
    STAMINA_MAX,
    clamp,
    in_bounds,
    predict_ball_3d,
    step_ball_3d,
)

# Duo Ultra-Sync 8-bit Protocol (matched with player.py)
DUO_HANDSHAKE_MSG = 255
DSTATE_DEF_L = 0
DSTATE_DEF_R = 1
DSTATE_TAKING = 2
DSTATE_JUST_SET = 3
DSTATE_SPIKING = 4
DSTATE_BACKOFF = 5
DSTATE_DIVE = 6

_DUO_YS = (1.35, 2.15, 2.95, 3.85, 4.15, 5.05, 5.85, 6.65)
_DUO_XS = (7.46, 7.10, 6.58, 5.85)
_DUO_ZS = (3.74, 3.58, 3.30, 3.00)

NAT_HIT_REACH = PLAYER_R + BALL_R + 0.16      # 1.08m
MY_MIN_X = -ARENA_MARGIN + PLAYER_R           # -1.84m
MY_MAX_X = NET_X - NET_HALF_THICK - PLAYER_R  # 7.30m
MY_MIN_Y = -ARENA_MARGIN + PLAYER_R           # -1.84m
MY_MAX_Y = COURT_Y + ARENA_MARGIN - PLAYER_R  # 9.84m
JUMP_SET_MAX_X = 6.24                         # Strictly < NET_X - 1.65 -> zero block_tool!
DT = 1.0 / 60.0

_VORONOI_XS = (8.95, 10.25, 11.75, 13.20, 14.60, 15.80)
_VORONOI_YS = (0.35, 2.10, 4.00, 5.90, 7.65)


def _pack_duo(dstate: int, yslot: int, xzone: int) -> int:
    m = (dstate & 7) | ((yslot & 7) << 3) | ((xzone & 3) << 6)
    return 254 if m == DUO_HANDSHAKE_MSG else m


def _unpack_duo(msg: int) -> Tuple[int, int, int]:
    m = int(msg) & 255
    return m & 7, (m >> 3) & 7, (m >> 6) & 3


def _nearest_yslot(y: float) -> int:
    best_i = 1
    best_d = 99.0
    for i, dy in enumerate(_DUO_YS):
        d = abs(y - dy)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.config = config
        self._jump_set_target: Optional[Tuple[float, float]] = None

        n_max = 195
        self._c1 = [0.0] * (n_max + 1)
        self._c2 = [0.0] * (n_max + 1)
        self._vr = [1.0] * (n_max + 1)
        self._va = [0.0] * (n_max + 1)
        self._dive_dist = [0.0] * 26
        rk = 1.0
        sum_r = 0.0
        for n in range(1, n_max + 1):
            rk *= BALL_AIR_DRAG
            sum_r += rk
            self._vr[n] = rk
            self._va[n] = DT * sum_r
            self._c1[n] = self._c1[n - 1] + DT * rk
            self._c2[n] = self._c2[n - 1] + DT * DT * sum_r
        dk = 1.0
        dsum = 0.0
        for n in range(1, 26):
            if n <= 19:
                dsum += dk
                dk *= 0.95
            self._dive_dist[n] = 9.8 * DT * dsum

    @staticmethod
    def _max_spd(p: Dict[str, Any]) -> float:
        return MOVE_SPEED * (0.70 + 0.30 * (p["stamina"] / STAMINA_MAX))

    @staticmethod
    def _jump_vz0(p: Dict[str, Any]) -> float:
        return JUMP_VZ * (0.80 + 0.20 * (p["stamina"] / STAMINA_MAX))

    def _eta(self, p: Dict[str, Any], tx: float, ty: float, reach: float = 0.55) -> float:
        dx = tx - p["x"]
        dy = ty - p["y"]
        d = math.hypot(dx, dy)
        if d <= reach:
            return 0.0
        eff = max(2.2, self._max_spd(p) * 0.93)
        v_al = (p["vx"] * dx + p["vy"] * dy) / d
        t = max(0.0, d - reach) / eff
        if v_al < 0.0:
            t += (-v_al) / MOVE_ACCEL * 0.85
        elif v_al > 0.5:
            t = max(0.0, t - min(0.18, v_al * 0.025))
        if p["bonked"]:
            t += 0.30
        if p["diving"]:
            t += 0.45
        elif p["recovering"]:
            t += 0.35
        return t

    @staticmethod
    def _run_reach_xy(p: Dict[str, Any], bx: float, by: float, t: float, air_after_jump: bool = False) -> float:
        if t <= 0.0:
            return 0.0
        st = max(0.0, p["stamina"] - (16.0 if air_after_jump else 0.0))
        max_spd = MOVE_SPEED * (0.70 + 0.30 * (st / STAMINA_MAX))
        if p["recovering"]:
            max_spd = MOVE_SPEED * 0.36
        if p["bonked"]:
            t = max(0.0, t - 0.22)
        dx = bx - p["x"]
        dy = by - p["y"]
        d = math.hypot(dx, dy)
        v0 = clamp(((p["vx"] * dx + p["vy"] * dy) / d) if d > 1e-4 else 0.0, -max_spd, max_spd)
        acc = 12.0 if p["recovering"] else MOVE_ACCEL
        t_acc = max(0.0, (max_spd - v0) / acc)
        if t <= t_acc:
            return max(0.0, v0 * t + 0.5 * acc * t * t)
        return max(0.0, v0 * t_acc + 0.5 * acc * t_acc * t_acc + max_spd * (t - t_acc))

    @staticmethod
    def _sim_self(
        me: Dict[str, Any],
        mx: float,
        my: float,
        jump: bool,
        steps: int,
    ) -> List[Tuple[float, float, float, float, float, float, float]]:
        x, y, z = me["x"], me["y"], me["z"]
        vx, vy, vz = me["vx"], me["vy"], me["vz"]
        st = me["stamina"]
        hcd = me["hit_cd"]
        diving, recovering, bonked = me["diving"], me["recovering"], me["bonked"]
        mm = math.hypot(mx, my)
        if mm > 1.0:
            mx /= mm
            my /= mm
        out: List[Tuple[float, float, float, float, float, float, float]] = []
        for _ in range(steps):
            hcd = max(0.0, hcd - DT)
            on_g = z <= 0.02
            fat = 0.70 + 0.30 * (st / STAMINA_MAX)
            if diving:
                vx *= 0.95
                vy *= 0.95
            elif recovering:
                vx += clamp(mx * MOVE_SPEED * 0.36 - vx, -12.0 * DT, 12.0 * DT)
                vy += clamp(my * MOVE_SPEED * 0.36 - vy, -12.0 * DT, 12.0 * DT)
            elif not bonked:
                mspd = MOVE_SPEED * fat
                dvx, dvy = mx * mspd - vx, my * mspd - vy
                dvm = math.hypot(dvx, dvy)
                max_dv = MOVE_ACCEL * DT
                if dvm > max_dv:
                    sc = max_dv / dvm
                    dvx *= sc
                    dvy *= sc
                vx += dvx
                vy += dvy
                if on_g:
                    st = max(0.0, st - 11.0 * DT) if mm > 0.72 else min(STAMINA_MAX, st + 28.0 * DT)
                    if jump and st >= 10.0:
                        vz = JUMP_VZ * (0.80 + 0.20 * (st / STAMINA_MAX))
                        st = max(0.0, st - 16.0)
            vz -= GRAVITY_PLAYER * DT
            x += vx * DT
            y += vy * DT
            z += vz * DT
            if z < 0.0:
                z, vz = 0.0, 0.0
            if x < MY_MIN_X:
                x, vx = MY_MIN_X, max(0.0, vx)
            elif x > MY_MAX_X:
                x, vx = MY_MAX_X, min(0.0, vx)
            if y < MY_MIN_Y:
                y, vy = MY_MIN_Y, max(0.0, vy)
            elif y > MY_MAX_Y:
                y, vy = MY_MAX_Y, min(0.0, vy)
            out.append((x, y, z, vx, vy, vz, hcd))
        return out

    def _bonk_shield(self, me: Dict[str, Any], tm: Dict[str, Any], mx: float, my: float) -> Tuple[float, float]:
        if math.hypot(me["x"] - tm["x"], me["y"] - tm["y"]) > 3.9:
            return mx, my
        sim = self._sim_self(me, mx, my, False, 16)
        tx0, ty0, tz0, tvx, tvy = tm["x"], tm["y"], tm["z"], tm["vx"], tm["vy"]
        risk = False
        for k in range(16):
            t = (k + 1) * DT
            sx, sy, sz, svx, svy, _, _ = sim[k]
            txk = clamp(tx0 + tvx * t, MY_MIN_X, MY_MAX_X)
            tyk = clamp(ty0 + tvy * t, MY_MIN_Y, MY_MAX_Y)
            dx, dy = sx - txk, sy - tyk
            dxy = math.hypot(dx, dy)
            if dxy < 1.38 and abs(sz - tz0) < 1.30:
                nx, ny = (1.0, 0.0) if dxy < 1e-4 else (dx / dxy, dy / dxy)
                if (svx - tvx) * nx + (svy - tvy) * ny < -1.0 or dxy < 1.16:
                    risk = True
                    break
        if not risk:
            return mx, my
        best_m, best_sc = (mx, my), -1e9
        for i in range(8):
            ang = i * (math.pi * 0.25)
            cmx, cmy = math.cos(ang), math.sin(ang)
            csim = self._sim_self(me, cmx, cmy, False, 16)
            min_d, w_rvn = 9.9, 0.0
            for k in range(16):
                t = (k + 1) * DT
                sx, sy, sz, svx, svy, _, _ = csim[k]
                txk = clamp(tx0 + tvx * t, MY_MIN_X, MY_MAX_X)
                tyk = clamp(ty0 + tvy * t, MY_MIN_Y, MY_MAX_Y)
                dx, dy = sx - txk, sy - tyk
                dxy = math.hypot(dx, dy)
                if dxy < min_d:
                    min_d = dxy
                if dxy < 1.35:
                    nx, ny = (1.0, 0.0) if dxy < 1e-4 else (dx / dxy, dy / dxy)
                    rvn = (svx - tvx) * nx + (svy - tvy) * ny
                    if rvn < w_rvn:
                        w_rvn = rvn
            sc = (cmx * mx + cmy * my) * 1.5 + min(min_d, 2.0) * 8.0 + w_rvn * 1.2 - (40.0 if min_d < 1.16 else 0.0)
            if sc > best_sc:
                best_sc, best_m = sc, (cmx, cmy)
        return best_m

    @staticmethod
    def _steer(
        me: Dict[str, Any],
        tx: float,
        ty: float,
        urgent: bool = True,
        avoid: Optional[Tuple[float, float]] = None,
        avoid_d: float = 1.35,
        conserve: bool = False,
    ) -> Tuple[float, float]:
        tx = clamp(tx, MY_MIN_X + 0.05, MY_MAX_X - 0.03)
        ty = clamp(ty, MY_MIN_Y + 0.05, MY_MAX_Y - 0.05)
        dx, dy = tx - me["x"], ty - me["y"]
        if avoid is not None:
            rx, ry = me["x"] - avoid[0], me["y"] - avoid[1]
            rd = math.hypot(rx, ry)
            if 1e-4 < rd < avoid_d:
                push = (avoid_d - rd) / avoid_d * 2.2
                dx += (rx / rd) * push
                dy += (ry / rd) * push
        d = math.hypot(dx, dy)
        if d < 0.05:
            return 0.0, 0.0
        if conserve and me["on_ground"]:
            mag = min(0.70, d * 2.1)
        elif urgent:
            mag = min(1.0, d * 2.5)
            if me["on_ground"] and me["stamina"] < 24.0 and d < 0.9:
                mag = min(mag, 0.68)
        else:
            mag = min(0.68, d * 1.9)
            if d > 2.2 and me["stamina"] > 60.0:
                mag = min(1.0, d * 1.5)
        return (dx / d) * mag, (dy / d) * mag

    # ------------------------------------------------------------------
    # 3-Tier Exact Save Planner (Run-Set / Mid-Air Jump-Set / Dive-Set)
    # ------------------------------------------------------------------
    def _plan_save(
        self,
        p: Dict[str, Any],
        traj: List[Tuple[float, float, float, float, float, float, float]],
        allow_jump: bool,
        allow_dive: bool,
        last_team: int,
    ) -> Tuple[int, float, float, float, float, float]:
        if not traj:
            return 4, -9.9, p["x"], p["y"], 1.0, 0.05
        land_t, land_x, land_y = traj[-1][0], traj[-1][1], traj[-1][2]
        playable = in_bounds(land_x, land_y) or last_team == 0

        best_run = None
        for idx in range(0, len(traj), 2):
            t, bx, by, bz, _, _, _ = traj[idx]
            if bx > 7.85 or bz > 2.10 or bz < 0.36:
                continue
            if not p["on_ground"] and t < 0.12:
                continue
            dz = bz - 0.74
            r2 = (SPIKE_REACH - 0.06) ** 2 - dz * dz
            if r2 <= 0.0:
                continue
            r_xy = math.sqrt(r2)
            d_xy = math.hypot(bx - p["x"], by - p["y"])
            slack = self._run_reach_xy(p, bx, by, max(0.0, t - 0.03), False) + r_xy - d_xy
            if slack >= 0.0:
                sc = min(slack, 1.5) * 2.0 + (0.6 if 0.95 <= bz <= 1.95 else 0.0) - t * 0.25
                if best_run is None or sc > best_run[0]:
                    best_run = (sc, slack / 6.0, bx, by, bz, t)
        if best_run is not None:
            return 1, best_run[1], best_run[2], best_run[3], best_run[4], best_run[5]

        if allow_jump and playable and p["on_ground"] and not p["recovering"] and not p["bonked"] and p["stamina"] >= 14.0:
            vz0 = self._jump_vz0(p)
            best_js = None
            for idx in range(3, min(len(traj), 36), 2):
                t, bx, by, bz, _, _, _ = traj[idx]
                if bx > JUMP_SET_MAX_X or bx < MY_MIN_X + 0.1 or bz < 1.55 or bz > 3.76:
                    continue
                z_j = max(0.0, vz0 * t - 0.5 * GRAVITY_PLAYER * t * t)
                if z_j < 0.35:
                    continue
                dz = bz - (z_j + 0.74)
                r2 = (SPIKE_REACH - 0.08) ** 2 - dz * dz
                if r2 <= 0.0:
                    continue
                r_xy = math.sqrt(r2)
                d_xy = math.hypot(bx - p["x"], by - p["y"])
                slack = self._run_reach_xy(p, bx, by, max(0.0, t - 0.02), True) + r_xy - d_xy
                if slack >= 0.0:
                    sc = min(slack, 1.2) * 3.0 - t * 0.5
                    if best_js is None or sc > best_js[0]:
                        best_js = (sc, slack / 6.0, bx, by, bz, t)
            if best_js is not None:
                return 2, best_js[1], best_js[2], best_js[3], best_js[4], best_js[5]

        if allow_dive and playable and p["on_ground"] and not p["recovering"] and not p["bonked"] and p["dive_cd"] <= 0.0 and p["stamina"] >= 16.0:
            best_dv = None
            for idx in range(3, min(len(traj), 25)):
                t, bx, by, bz, _, _, _ = traj[idx]
                if bx > 7.80 or bz > 2.28 or bz < 0.36:
                    continue
                d_dive = self._dive_dist[min(25, idx + 1)]
                z_d = max(0.0, 3.6 * t - 0.5 * GRAVITY_PLAYER * t * t)
                dz = bz - (z_d + 0.74)
                r2 = (SPIKE_REACH - 0.06) ** 2 - dz * dz
                if r2 <= 0.0:
                    continue
                r_xy = math.sqrt(r2)
                d_xy = math.hypot(bx - p["x"], by - p["y"])
                if d_xy <= d_dive + r_xy and d_xy > 0.45:
                    slack = d_dive + r_xy - d_xy
                    sc = slack * 2.5 - t * 0.4
                    if best_dv is None or sc > best_dv[0]:
                        best_dv = (sc, slack / 8.0, bx, by, bz, t)
            if best_dv is not None:
                return 3, best_dv[1], best_dv[2], best_dv[3], best_dv[4], best_dv[5]

        return 4, land_t - self._eta(p, land_x, land_y, reach=1.15), land_x, land_y, BALL_R, land_t

    # ------------------------------------------------------------------
    # Exact Wind-Compensated Apex-Net SET Solver
    # ------------------------------------------------------------------
    def _solve_set(
        self,
        bx: float,
        by: float,
        bz: float,
        tx: float,
        ty: float,
        tz: float,
        wx: float,
        wy: float,
        min_steps: int = 46,
        max_steps: int = 108,
        prefer_steps: int = 60,
        must_stay_our_side: bool = True,
        must_cross_net: bool = False,
    ) -> Optional[Tuple[float, float, float, float, float]]:
        best = None
        for n in range(min_steps, max_steps + 1, 2):
            c1, c2 = self._c1[n], self._c2[n]
            vx = (tx - bx - c2 * wx) / c1
            vy = (ty - by - c2 * wy) / c1
            vz = (tz - bz - c2 * (-GRAVITY_BALL)) / c1
            if vz < 6.02:
                continue
            spd = math.sqrt(vx * vx + vy * vy + vz * vz)
            if spd < 8.04 or spd > 11.38:
                continue
            pwr = (spd - 6.2) / 5.2
            if pwr < 0.35 or pwr > 1.0:
                continue
            nz = vz / spd
            if nz < 0.36:
                continue
            vz_end = self._vr[n] * vz + self._va[n] * (-GRAVITY_BALL)
            t_pk = max(0.0, vz / GRAVITY_BALL)
            if bz + vz * t_pk - 0.5 * GRAVITY_BALL * t_pk * t_pk > COURT_Z - BALL_R - 0.25:
                continue
            if must_stay_our_side:
                m1, m2 = n // 2, (3 * n) // 4
                if (bx + self._c1[m1] * vx + self._c2[m1] * wx) > NET_X - 0.35 or (bx + self._c1[m2] * vx + self._c2[m2] * wx) > NET_X - 0.25 or tx > NET_X - 0.32:
                    continue
                if vz_end > 2.0 or vz_end < -6.2:
                    continue
                pen = abs(n - prefer_steps) * 0.045
                if vz_end > 0.5:
                    pen += (vz_end - 0.5) * 0.7
                elif vz_end < -4.4:
                    pen += (-4.4 - vz_end) * 0.45
                if best is None or pen < best[0]:
                    best = (pen, vx / spd, vy / spd, nz, pwr, n * DT, n)
            elif must_cross_net:
                cx, cy, cz = bx, by, bz
                cvx, cvy, cvz = vx, vy, vz
                st_b, ss_b = 0.0, 0.0
                hit_net = False
                for _ in range(n + 26):
                    cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, hn = step_ball_3d(cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, wx, wy, DT)
                    if hn:
                        hit_net = True
                        break
                    if cz <= BALL_R:
                        break
                if hit_net or cz > BALL_R + 0.05 or not (8.40 <= cx <= 15.65 and 0.40 <= cy <= 7.60):
                    continue
                pen = abs(n - prefer_steps) * 0.03
                if best is None or pen < best[0]:
                    best = (pen, vx / spd, vy / spd, nz, pwr, n * DT, n)
        if best is None:
            return None
        if must_stay_our_side:
            _, ax, ay, az, pwr, ft, n_st = best
            spd0 = clamp(6.2 + pwr * 5.2, 6.5, 11.4)
            cvx, cvy, cvz = ax * spd0, ay * spd0, max(6.0, az * spd0)
            cx, cy, cz = bx, by, bz
            st_b, ss_b = 0.0, 0.0
            for k in range(1, n_st + 1):
                cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, hn = step_ball_3d(cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, wx, wy, DT)
                if hn or (k < n_st - 1 and cx > 7.82):
                    return None
            return ax, ay, az, pwr, ft
        return best[1], best[2], best[3], best[4], best[5]

    def _solve_duo_set(self, bx: float, by: float, bz: float, ty_set: float, tm: Dict[str, Any], wx: float, wy: float) -> Tuple[float, float, float, float, int]:
        for xz_i in range(len(_DUO_XS)):
            tx_s, tz_s = _DUO_XS[xz_i], _DUO_ZS[xz_i]
            launch_x = clamp(tx_s - 1.92, 1.2, 5.70)
            tm_eta = self._eta(tm, launch_x, ty_set, reach=0.45)
            pref_n = int(round(clamp(max(0.96, tm_eta + 0.50), 0.92, 1.32) * 60))
            sol = self._solve_set(bx, by, bz, tx_s, ty_set, tz_s, wx, wy, 46, 106, pref_n, True, False)
            if sol is not None:
                return sol[0], sol[1], sol[2], sol[3], xz_i
        sol_c = self._solve_set(bx, by, bz, 5.20, 4.00, 3.05, wx, wy, 46, 116, 72, True, False)
        if sol_c is not None:
            return sol_c[0], sol_c[1], sol_c[2], sol_c[3], 3
        return 4.8 - bx, 4.0 - by, 9.0, 0.48, 3

    def _pick_yslot(self, bx: float, by: float, tm: Dict[str, Any], opps: List[Dict[str, Any]]) -> int:
        front_opp = opps[0] if opps[0]["x"] <= opps[1]["x"] else opps[1]
        best_s, best_sc = 1, -1e9
        for s_i in (1, 2, 5, 6):
            ty = _DUO_YS[s_i]
            tm_d = math.hypot(tm["x"] - 5.5, tm["y"] - ty)
            blk_d = abs(front_opp["y"] - ty) if front_opp["x"] < 10.6 else 2.5
            pass_d = math.hypot(7.46 - bx, ty - by)
            sc = -tm_d * 1.15 + min(3.8, blk_d) * 1.35 - max(0.0, pass_d - 7.0) * 1.4
            if s_i in (1, 6):
                sc += 0.75
            if abs(by - ty) < 1.2 and bx > 4.8:
                sc -= 1.2
            if sc > best_sc:
                best_sc, best_s = sc, s_i
        return best_s

    # ------------------------------------------------------------------
    # Full-Trajectory Minimax Razor Spike Optimizer
    # ------------------------------------------------------------------
    def _voronoi_spots(self, opps: List[Dict[str, Any]], k: int = 4) -> List[Tuple[float, float]]:
        o0, o1 = opps[0], opps[1]
        scored = []
        for gx in _VORONOI_XS:
            for gy in _VORONOI_YS:
                e0 = self._eta(o0, gx, gy, reach=1.55)
                e1 = self._eta(o1, gx, gy, reach=1.55)
                scored.append((e0 if e0 < e1 else e1, gx, gy))
        scored.sort(key=lambda r: r[0], reverse=True)
        out: List[Tuple[float, float]] = []
        for _, gx, gy in scored:
            if all(math.hypot(gx - cx, gy - cy) >= 2.0 for cx, cy in out):
                out.append((gx, gy))
                if len(out) >= k:
                    break
        return out

    def _eval_spike(
        self,
        bx: float, by: float, bz: float,
        ax_p: float, ay_p: float, az_p: float,
        avx_p: float, avy_p: float, avz_p: float,
        aim_x: float, aim_y: float, aim_z: float,
        power: float, spin_top: float, spin_side: float,
        wx: float, wy: float, esc_mult: float, is_combo: bool,
        opponents: List[Dict[str, Any]],
        opp_info: List[Tuple[float, float, float, float, float, float, bool, bool]],
    ) -> Tuple[float, float, float, float]:
        dx, dy, dz = bx - ax_p, by - ay_p, bz - (az_p + 0.74)
        dist3 = math.sqrt(dx * dx + dy * dy + dz * dz)
        am = math.sqrt(aim_x * aim_x + aim_y * aim_y + aim_z * aim_z)
        if am < 1e-6:
            return -1e9, 0.0, 0.0, 9.9
        ux, uy, uz = aim_x / am, aim_y / am, aim_z / am
        if ux < 0.12:
            ux = 0.5
        mom = 0.78 + 0.28 * clamp(math.hypot(avx_p, avy_p) / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(avz_p) - 2.3) / 6.0
        h_pen = max(0.0, 1.0 - az_p) * 0.22
        timing = clamp(1.0 - apex_err * 0.24 - h_pen, 0.72, 1.0)
        imp = clamp(apex_err * 0.35 + h_pen * 0.4, 0.0, 0.32)
        if imp > 0.02 and dist3 > 1e-4:
            ux = ux * (1.0 - imp) + (dx / dist3) * imp
            uy = uy * (1.0 - imp) + (dy / dist3) * imp
            uz = uz * (1.0 - imp) + (dz / dist3) * imp
        mag = math.sqrt(ux * ux + uy * uy + uz * uz)
        spd = min(BALL_MAX_SPEED, SPIKE_BASE_SPEED * power * mom * timing * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0))
        vx, vy, vz = ux / max(1e-5, mag) * spd, uy / max(1e-5, mag) * spd, uz / max(1e-5, mag) * spd
        st, ss = spin_top * timing, spin_side * timing
        front_blks = [o for o in opponents if o["x"] < 10.1]

        x, y, z = bx, by, bz
        min_net_clear, crossed, land_t, worst_blk, tool_bonus, min_def = 9.9, False, 0.0, 0.0, 0.0, 9.9
        _drag, _g_dt, _wx_dt, _wy_dt = BALL_AIR_DRAG, -GRAVITY_BALL * DT, wx * DT, wy * DT
        _nlo, _nhi, _r2, _ceil = NET_X - NET_HALF_THICK, NET_X + NET_HALF_THICK, BALL_R * BALL_R, COURT_Z - BALL_R

        for step in range(1, 125):
            hspd = math.hypot(vx, vy)
            sf = 1.35 if hspd >= 13.5 else (hspd * 0.1)
            vx = (vx + _wx_dt) * _drag
            vy = (vy + (ss * 3.2 * sf) * DT + _wy_dt) * _drag
            vz = (vz + _g_dt - (st * 4.6 * sf) * DT) * _drag
            st *= 0.996
            ss *= 0.996
            x += vx * DT
            y += vy * DT
            z += vz * DT
            if z > _ceil:
                z, vz = _ceil, -abs(vz) * 0.72
            if -0.25 <= y <= COURT_Y + 0.25 and 7.4 <= x <= 8.6 and z <= NET_H + BALL_R + 0.03:
                cx = _nlo if x < _nlo else (_nhi if x > _nhi else x)
                cz = 0.0 if z < 0.0 else (NET_H if z > NET_H else z)
                if (x - cx) ** 2 + (z - cz) ** 2 < _r2:
                    return -1e7, x, y, step * DT
            t = step * DT
            if not crossed and x >= NET_X:
                crossed = True
                min_net_clear = z - (NET_H + BALL_R)
            if front_blks and 7.3 <= x <= 9.8 and z >= 1.52:
                for o in front_blks:
                    t_c = t if t < 0.22 else 0.22
                    ox_t = clamp(o["x"] + o["vx"] * t_c, NET_X + 0.70, COURT_X + 1.8)
                    oy_t = clamp(o["y"] + o["vy"] * t_c, -1.5, COURT_Y + 1.5)
                    if not o["on_ground"]:
                        oz_t = o["z"] + o["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t
                        if oz_t > 0.34 and ox_t < 9.70:
                            d_blk = math.sqrt((x - ox_t) ** 2 + (y - oy_t) ** 2 + (z - (oz_t + 0.74)) ** 2)
                            ldy = abs(y - oy_t)
                            if d_blk < BLOCK_REACH + 0.14:
                                if ldy <= 0.64:
                                    worst_blk = max(worst_blk, 26.0 + (BLOCK_REACH + 0.18 - d_blk) * 10.0)
                                elif 0.76 <= ldy <= 1.18 and d_blk <= BLOCK_REACH - 0.06:
                                    if (y > oy_t and oy_t >= 3.2) or (y < oy_t and oy_t <= 4.8):
                                        tool_bonus = max(tool_bonus, 5.2)
                    elif o["x"] < 9.65 and t >= 0.20 and o["stamina"] >= 14.0 and not o["recovering"]:
                        dt_r = t - 0.07
                        o_cz = min(1.75, 9.0 * dt_r - 12.0 * dt_r * dt_r) + 0.74
                        if math.sqrt((x - ox_t) ** 2 + (y - oy_t) ** 2 + (z - o_cz) ** 2) < BLOCK_REACH + 0.10 and abs(y - oy_t) <= 0.65:
                            worst_blk = max(worst_blk, 6.5)

            if crossed and x >= 8.20 and z <= 3.20 and (step % 2 == 0 or z <= BALL_R):
                dz_g = z - 0.74
                r2_g = 1.88 - dz_g * dz_g
                r_xy = math.sqrt(r2_g) if r2_g > 0.0 else 0.0
                for ox, oy, ovx, ovy, eff_spd, pen_t, can_dive, air_o in opp_info:
                    ddx, ddy = x - ox, y - oy
                    d_xy = math.hypot(ddx, ddy)
                    if r_xy > 0.0:
                        ro = (r_xy + 0.72) if (can_dive and t <= 0.38) else r_xy
                        if d_xy <= ro:
                            eta_o = pen_t
                        else:
                            v_al = (ovx * ddx + ovy * ddy) / d_xy
                            eta_o = pen_t + (d_xy - ro) / eff_spd
                            if v_al < 0.0:
                                eta_o += (-v_al) * 0.032
                            elif v_al > 0.5:
                                eta_o = max(pen_t, eta_o - min(0.14, v_al * 0.022))
                        if air_o:
                            eta_o += 0.18
                        df = eta_o - t
                        if df < min_def:
                            min_def = df
                    elif z <= 3.15 and t >= 0.18 and not air_o and d_xy < 2.2:
                        eta_j = pen_t + max(0.0, d_xy - 1.15) / eff_spd + 0.14
                        df = eta_j - t
                        if df < min_def:
                            min_def = df
            if z <= BALL_R:
                land_t = t
                break
        else:
            return -1e7, x, y, 2.5

        if not crossed:
            return -1e7, x, y, land_t

        req_m = 0.09 if imp <= 0.02 else 0.42
        req_n = 0.05 if imp <= 0.02 else 0.22
        mx_e, my_e = min(x - NET_X, COURT_X - x), min(y, COURT_Y - y)
        if x < NET_X + 0.28 or x > COURT_X - req_m or y < req_m or y > COURT_Y - req_m or min_net_clear < req_n - 0.015:
            return -1e6 + min(mx_e, my_e, min_net_clear) * 100.0, x, y, land_t

        sc = min_def * 14.5 + tool_bonus + (4.6 if min_def > 0.07 else (1.6 if min_def > 0.02 else 0.0))
        sc -= land_t * 3.3
        sc += min(20.0, math.hypot(vx, vy)) * 0.14 - worst_blk
        if min_net_clear < req_n + 0.03:
            sc -= (req_n + 0.03 - min_net_clear) * 28.0
        soft_e = 0.13 if imp <= 0.02 else 0.52
        me_e = min(mx_e, my_e)
        if me_e < soft_e:
            sc -= (soft_e - me_e) * 3.2
        sc += abs(spin_side) * 0.12
        return sc, x, y, land_t

    def _verify_spike(
        self,
        bx: float, by: float, bz: float,
        ax_p: float, ay_p: float, az_p: float,
        avx_p: float, avy_p: float, avz_p: float,
        ax: float, ay: float, az: float,
        pwr: float, st: float, ss: float,
        wx: float, wy: float, esc_mult: float, is_combo: bool,
    ) -> bool:
        for dbz in (-0.016, 0.012):
            dx, dy, dz = bx - ax_p, by - ay_p, (bz + dbz) - (az_p + 0.74)
            dist3 = math.sqrt(dx * dx + dy * dy + dz * dz)
            am = math.sqrt(ax * ax + ay * ay + az * az)
            if am < 1e-6:
                return False
            ux, uy, uz = ax / am, ay / am, az / am
            if ux < 0.12:
                ux = 0.5
            mom = 0.78 + 0.28 * clamp(math.hypot(avx_p, avy_p) / MOVE_SPEED, 0.0, 1.0)
            apex_err = max(0.0, abs(avz_p) - 2.3) / 6.0
            h_pen = max(0.0, 1.0 - az_p) * 0.22
            timing = clamp(1.0 - apex_err * 0.24 - h_pen, 0.72, 1.0)
            imp = clamp(apex_err * 0.35 + h_pen * 0.4, 0.0, 0.32)
            if imp > 0.02 and dist3 > 1e-4:
                ux = ux * (1.0 - imp) + (dx / dist3) * imp
                uy = uy * (1.0 - imp) + (dy / dist3) * imp
                uz = uz * (1.0 - imp) + (dz / dist3) * imp
            m = math.sqrt(ux * ux + uy * uy + uz * uz)
            spd = min(BALL_MAX_SPEED, SPIKE_BASE_SPEED * pwr * mom * timing * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0))
            x, y, z = bx, by, bz + dbz
            vx, vy, vz = ux / m * spd, uy / m * spd, uz / m * spd
            stb, ssb = st * timing, ss * timing
            crossed = False
            for _ in range(130):
                x, y, z, vx, vy, vz, stb, ssb, hn = step_ball_3d(x, y, z, vx, vy, vz, stb, ssb, wx, wy, DT)
                if hn:
                    return False
                if x >= NET_X:
                    crossed = True
                if z <= BALL_R:
                    if not crossed or not (8.10 <= x <= 15.96 and 0.04 <= y <= 7.96):
                        return False
                    break
            else:
                return False
        return True

    def _optimize_spike(
        self,
        bx: float, by: float, bz: float,
        ax_p: float, ay_p: float, az_p: float,
        avx_p: float, avy_p: float, avz_p: float,
        wx: float, wy: float, esc_mult: float, is_combo: bool,
        opponents: List[Dict[str, Any]],
    ) -> Tuple[float, float, float, float, float, float]:
        front_opp = opponents[0] if opponents[0]["x"] <= opponents[1]["x"] else opponents[1]
        opp_info = []
        for o in opponents:
            eff_spd = max(2.2, self._max_spd(o) * 0.93)
            pen_t = (0.30 if o["bonked"] else 0.0) + (0.42 if o["diving"] else (0.32 if o["recovering"] else 0.0))
            can_dive = o["on_ground"] and not o["recovering"] and o["dive_cd"] <= 0.15 and o["stamina"] >= 16.0
            opp_info.append((o["x"], o["y"], o["vx"], o["vy"], eff_spd, pen_t, can_dive, not o["on_ground"]))

        targets = self._voronoi_spots(opponents, k=4)
        for pt in (
            (9.65, 0.12), (9.65, 7.88), (10.25, 4.00),
            (10.85, 0.12), (10.85, 7.88),
            (12.50, 0.10), (12.50, 7.90),
            (15.88, 0.10), (15.88, 7.90), (15.85, 4.00),
        ):
            if len(targets) >= 13:
                break
            if all(math.hypot(pt[0] - tx, pt[1] - ty) > 1.15 for tx, ty in targets):
                targets.append(pt)

        mom = 0.78 + 0.28 * clamp(math.hypot(avx_p, avy_p) / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(avz_p) - 2.3) / 6.0
        h_pen = max(0.0, 1.0 - az_p) * 0.22
        timing = clamp(1.0 - apex_err * 0.24 - h_pen, 0.72, 1.0)
        base_spd = min(BALL_MAX_SPEED, SPIKE_BASE_SPEED * mom * timing * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0))

        top_cands: List[Tuple[float, float, float, float, float, float, float]] = []

        def push(sc, ax_n, ay_n, az_n, pwr, st, ss):
            if len(top_cands) < 3:
                top_cands.append((sc, ax_n, ay_n, az_n, pwr, st, ss))
                top_cands.sort(key=lambda r: r[0], reverse=True)
            elif sc > top_cands[-1][0]:
                top_cands[-1] = (sc, ax_n, ay_n, az_n, pwr, st, ss)
                top_cands.sort(key=lambda r: r[0], reverse=True)

        air_blk = (not front_opp["on_ground"]) and front_opp["x"] < 9.9 and abs(front_opp["y"] - by) < 1.5
        for tx, ty in targets:
            dx, dy = tx - bx, ty - by
            d_xy = math.hypot(dx, dy)
            if d_xy < 0.9:
                continue
            for pwr, st, ss_m in ((1.0, 1.0, 0), (1.0, 1.0, 1), (0.80, 1.0, 0), (0.56, 0.65, 0)):
                if pwr <= 0.60 and tx > 13.8 and not air_blk:
                    continue
                if pwr >= 0.95 and tx < 9.7 and bz < 3.15:
                    continue
                ss = (0.95 if ty > 4.0 else -0.95) if ss_m else 0.0
                spd = min(BALL_MAX_SPEED, base_spd * pwr)
                sf = clamp(spd * 0.88 / 10.0, 0.0, 1.35)
                eff_g = GRAVITY_BALL + st * timing * 4.6 * sf
                eff_ay = wy + ss * timing * 3.2 * sf
                t_e = d_xy / max(4.0, spd * 0.88)
                vxe = (dx - 0.5 * wx * t_e * t_e) / max(0.12, t_e)
                vye = (dy - 0.5 * eff_ay * t_e * t_e) / max(0.12, t_e)
                vze = (BALL_R - bz + 0.5 * eff_g * t_e * t_e) / max(0.12, t_e)
                t_n = max(0.03, (NET_X - bx) / max(2.8, vxe))
                vz_min = ((NET_H + BALL_R + 0.08) - bz + 0.5 * eff_g * t_n * t_n) / t_n
                vzs = [max(vze, vz_min)]
                if air_blk and pwr <= 0.65:
                    vzs.append(max(vze, (4.10 - bz + 0.5 * eff_g * t_n * t_n) / t_n))
                for vz_t in vzs:
                    m = math.sqrt(vxe * vxe + vye * vye + vz_t * vz_t)
                    if m < 1e-5:
                        continue
                    ax_n, ay_n, az_n = vxe / m, vye / m, vz_t / m
                    sc, _, _, _ = self._eval_spike(bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p, ax_n, ay_n, az_n, pwr, st, ss, wx, wy, esc_mult, is_combo, opponents, opp_info)
                    push(sc, ax_n, ay_n, az_n, pwr, st, ss)

        if top_cands and top_cands[0][0] > -1e5:
            for _, sax, say, saz, spwr, sst, sss in list(top_cands[:2]):
                for daz, day, dpwr, nss in (
                    (-0.055, 0.0, 0.0, sss), (-0.025, 0.0, 0.0, sss), (0.025, 0.0, 0.0, sss),
                    (0.0, -0.055, 0.0, sss), (0.0, 0.055, 0.0, sss),
                    (0.0, -0.022, 0.0, sss), (0.0, 0.022, 0.0, sss),
                    (-0.025, 0.0, 0.08, sss), (0.020, 0.0, -0.10, sss),
                    (0.0, 0.0, 0.0, -0.95), (0.0, 0.0, 0.0, 0.95), (0.0, 0.0, 0.0, 0.0),
                ):
                    npwr = clamp(spwr + dpwr, 0.35, 1.0)
                    nax, nay, naz = max(0.14, sax), say + day, saz + daz
                    m = math.sqrt(nax * nax + nay * nay + naz * naz)
                    if m < 1e-5:
                        continue
                    nax, nay, naz = nax / m, nay / m, naz / m
                    sc, _, _, _ = self._eval_spike(bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p, nax, nay, naz, npwr, sst, nss, wx, wy, esc_mult, is_combo, opponents, opp_info)
                    push(sc, nax, nay, naz, npwr, sst, nss)

        for sc, ax, ay, az, pwr, st, ss in top_cands:
            if sc > -1e5 and self._verify_spike(bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p, ax, ay, az, pwr, st, ss, wx, wy, esc_mult, is_combo):
                return ax, ay, az, pwr, st, ss

        best_fb = None
        for az_t in (0.42, 0.62, 0.85, 1.15):
            for pwr in (0.72, 0.56, 0.86, 0.44):
                for ty in (4.0, 2.0, 6.0):
                    vxf, vyf = max(2.2, 12.6 - bx), ty - by
                    vzf = az_t * math.hypot(vxf, vyf)
                    m = math.sqrt(vxf * vxf + vyf * vyf + vzf * vzf)
                    ax_n, ay_n, az_n = vxf / m, vyf / m, vzf / m
                    sc, _, _, _ = self._eval_spike(bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p, ax_n, ay_n, az_n, pwr, 0.25, 0.0, wx, wy, esc_mult, is_combo, opponents, opp_info)
                    if best_fb is None or sc > best_fb[0]:
                        best_fb = (sc, ax_n, ay_n, az_n, pwr, 0.25, 0.0)
        return best_fb[1:] if best_fb is not None else (0.82, 0.0, 0.56, 0.70, 0.20, 0.0)

    # ------------------------------------------------------------------
    # 60Hz Airborne-Approach Jump Planner
    # ------------------------------------------------------------------
    def _find_spike_window(self, traj, me: Dict[str, Any], x_min: float) -> Optional[Tuple[int, float, float, float, float]]:
        mspd = self._max_spd(me)
        t_apex = self._jump_vz0(me) / GRAVITY_PLAYER
        best = None
        for k, (t, x, y, z, _, _, vz) in enumerate(traj):
            if x < x_min or x > 7.72 or y < -0.55 or y > COURT_Y + 0.55 or z < 1.85 or z > 3.87:
                continue
            if me["on_ground"] and t < 0.14:
                continue
            pxg = clamp(x - 0.22, MY_MIN_X + 0.1, 7.24)
            pyg = clamp(y, MY_MIN_Y + 0.1, MY_MAX_Y - 0.1)
            if math.hypot(pxg - me["x"], pyg - me["y"]) > mspd * t + (0.68 if not me["on_ground"] else 0.55):
                continue
            sc = (x - 4.0) * 3.10 + (z - 2.0) * 2.65
            if x > 7.56:
                sc -= (x - 7.56) * 7.0
            if z > 3.80:
                sc -= (z - 3.80) * 8.0
            if me["on_ground"]:
                if t < t_apex - 0.14:
                    sc -= (t_apex - 0.14 - t) * 10.0
                if vz > 2.2:
                    sc -= (vz - 2.2) * 0.45
            else:
                zm = max(0.0, me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t)
                vzm = me["vz"] - GRAVITY_PLAYER * t
                if zm < 0.40 or abs(z - (zm + 0.74)) > SPIKE_REACH - 0.04:
                    continue
                sc -= abs(vzm) * 0.35 + max(0.0, 1.0 - zm) * 2.5
            if best is None or sc > best[0]:
                best = (sc, k, x, y, z, t)
        return best[1:] if best is not None else None

    @staticmethod
    def _air_steer(x: float, y: float, tx: float, ty: float) -> Tuple[float, float]:
        tx = clamp(tx, MY_MIN_X + 0.1, 7.22)
        ty = clamp(ty, MY_MIN_Y + 0.1, MY_MAX_Y - 0.1)
        dx, dy = tx - x, ty - y
        d = math.hypot(dx, dy)
        if d > 0.20:
            mx, my = dx / d, dy / d
            if x > 7.12 and mx > 0.0:
                mx = 0.0
                my = 1.0 if (dy > 0.0 or (abs(dy) <= 0.05 and y < 4.0)) else -1.0
            return mx, my
        if x < 7.05:
            return 1.0, 0.0
        return 0.0, (1.0 if y < 4.0 else -1.0)

    def _eval_jump(self, me: Dict[str, Any], traj, delay: int, hx: float, hy: float, lx: float, ly: float) -> float:
        x, y, z = me["x"], me["y"], me["z"]
        vx, vy, vz = me["vx"], me["vy"], me["vz"]
        st, hcd = me["stamina"], me["hit_cd"]
        best_sc, hit_nat = -1e9, False
        for k in range(min(len(traj), delay + 34)):
            hcd = max(0.0, hcd - DT)
            on_g = z <= 0.02
            if k < delay:
                dl = math.hypot(lx - x, ly - y)
                mx, my = (0.0, 0.0) if dl < 0.06 else ((lx - x) / dl * min(0.70 if dl < 1.2 else 1.0, dl * 2.2), (ly - y) / dl * min(0.70 if dl < 1.2 else 1.0, dl * 2.2))
                jmp = False
            else:
                jmp = (k == delay)
                mx, my = self._air_steer(x, y, hx - 0.22, hy)
            mm = math.hypot(mx, my)
            if mm > 1.0:
                mx, my = mx / mm, my / mm
            mspd = MOVE_SPEED * (0.70 + 0.30 * (st / STAMINA_MAX))
            dvx, dvy = mx * mspd - vx, my * mspd - vy
            dvm = math.hypot(dvx, dvy)
            if dvm > MOVE_ACCEL * DT:
                sc_a = (MOVE_ACCEL * DT) / dvm
                dvx *= sc_a
                dvy *= sc_a
            vx += dvx
            vy += dvy
            if on_g:
                st = max(0.0, st - 11.0 * DT) if mm > 0.72 else min(STAMINA_MAX, st + 28.0 * DT)
                if jmp and st >= 10.0:
                    vz = JUMP_VZ * (0.80 + 0.20 * (st / STAMINA_MAX))
                    st = max(0.0, st - 16.0)
            vz -= GRAVITY_PLAYER * DT
            x, y, z = x + vx * DT, y + vy * DT, z + vz * DT
            if z < 0.0:
                z, vz = 0.0, 0.0
            if x < MY_MIN_X:
                x, vx = MY_MIN_X, max(0.0, vx)
            elif x > MY_MAX_X:
                x, vx = MY_MAX_X, min(0.0, vx)
            if y < MY_MIN_Y:
                y, vy = MY_MIN_Y, max(0.0, vy)
            elif y > MY_MAX_Y:
                y, vy = MY_MAX_Y, min(0.0, vy)
            _, bxk, byk, bzk, _, _, _ = traj[k]
            d3 = math.sqrt((bxk - x) ** 2 + (byk - y) ** 2 + (bzk - (z + 0.74)) ** 2)
            if hcd <= 0.0:
                if z <= 0.38 and d3 <= NAT_HIT_REACH:
                    hit_nat = True
                    break
                if z > 0.38 and d3 <= SPIKE_REACH - 0.03 and bxk <= 7.75:
                    mom = 0.78 + 0.28 * clamp(math.hypot(vx, vy) / MOVE_SPEED, 0.0, 1.0)
                    aerr = max(0.0, abs(vz) - 2.3) / 6.0
                    hpen = max(0.0, 1.0 - z) * 0.22
                    tim = clamp(1.0 - aerr * 0.24 - hpen, 0.72, 1.0)
                    sc = mom * tim * 14.0 + bxk * 2.0 + bzk * 2.5 - (3.5 if (aerr > 0.02 or hpen > 0.02) else 0.0) - (2.0 if d3 > SPIKE_REACH - 0.09 else 0.0)
                    if sc > best_sc:
                        best_sc = sc
        return -1e8 if (hit_nat and best_sc < -1e5) else best_sc

    def _safe_backoff(self, me: Dict[str, Any], traj, gx: float, gy: float, tm: Dict[str, Any]) -> Tuple[float, float]:
        min_d = 9.9
        for i in range(min(len(traj), 27)):
            _, bx, by, bz, _, _, _ = traj[i]
            d3 = math.sqrt((bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + 0.74)) ** 2)
            if d3 < min_d:
                min_d = d3
        if min_d < 1.85:
            best_m, best_sc = (0.0, 0.0), -1e9
            for k in range(8):
                ang = k * (math.pi * 0.25)
                mx, my = math.cos(ang), math.sin(ang)
                sim = self._sim_self(me, mx, my, False, 12)
                wd = 9.9
                for idx in range(min(len(sim), len(traj))):
                    sx, sy, sz, _, _, _, hcd = sim[idx]
                    _, bx, by, bz, _, _, _ = traj[idx]
                    d3 = math.sqrt((bx - sx) ** 2 + (by - sy) ** 2 + (bz - (sz + 0.74)) ** 2)
                    if hcd <= 0.0 and d3 < wd:
                        wd = d3
                fx, fy = sim[-1][0], sim[-1][1]
                sc = min(wd, 2.2) * 10.0 - math.hypot(fx - gx, fy - gy) * 0.35 - (55.0 if wd < NAT_HIT_REACH + 0.16 else 0.0) - (5.0 if math.hypot(fx - tm["x"], fy - tm["y"]) < 1.35 else 0.0)
                if sc > best_sc:
                    best_sc, best_m = sc, (mx, my)
            return best_m
        mx, my = self._steer(me, gx, gy, urgent=False, avoid=(tm["x"], tm["y"]), avoid_d=1.55)
        return self._bonk_shield(me, tm, mx, my)

    # ------------------------------------------------------------------
    # Main Decision Loop (Pure Ultra-Sync Duo Mode + Step-0 Handshake)
    # ------------------------------------------------------------------
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b, me, tm, opps = state["ball"], state["self"], state["teammate"], state["opponents"]
        slot, step_num, can_touch = state["slot"], state["step"], state["can_touch"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        esc_mult = state.get("rally_speed_mult", 1.0)
        touches, last_team = b["touches_on_side"], b["last_touch_team"]
        raw_tmsg = int(state.get("teammate_msg", 0)) & 255
        tm_dstate, tm_yslot, tm_xzone = _unpack_duo(raw_tmsg)

        if me["on_ground"]:
            self._jump_set_target = None

        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"], wx, wy, 195)
        land_t, land_x, land_y = (traj[-1][0], traj[-1][1], traj[-1][2]) if traj else (0.05, b["x"], b["y"])

        def emit(mx, my, jmp=False, act="none", ax=1.0, ay=0.0, az=0.35, pwr=0.85, st=0.0, ss=0.0, msg=0):
            # Step 0 of every rally broadcasts handshake 255 so player.py latches Duo Ultra-Sync!
            out_msg = DUO_HANDSHAKE_MSG if step_num == 0 else (int(msg) & 255)
            return {
                "move_x": round(mx, 5), "move_y": round(my, 5), "jump": bool(jmp), "action": act,
                "aim_x": round(ax, 6), "aim_y": round(ay, 6), "aim_z": round(az, 6),
                "power": round(clamp(pwr, 0.35, 1.0), 6),
                "spin_top": round(clamp(st, -1.0, 1.0), 5),
                "spin_side": round(clamp(ss, -1.0, 1.0), 5),
                "msg": out_msg,
            }

        # CASE 1: Opponent OUT ball -> dodge ONLY AFTER ball commits past opponent's reach!
        opp_ball_committed = (b["x"] < NET_X + 0.15) or (b["vx"] < -7.5 and b["x"] < 9.5) or (touches >= 3 and b["vx"] < -0.5)
        if last_team == 1 and opp_ball_committed and land_x < NET_X and (land_x < -0.22 or land_y < -0.22 or land_y > COURT_Y + 0.22):
            gx, gy = clamp(me["x"], 2.0, 4.8), (6.0 if land_y < 4.0 else 2.0)
            mx, my = self._safe_backoff(me, traj, gx, gy, tm)
            return emit(mx, my, msg=_pack_duo(DSTATE_BACKOFF, _nearest_yslot(gy), 0))

        # CASE 2: can_touch == False (or 3 touches already used on our side) -> avoid fault & rotate
        if not can_touch or (touches >= 3 and b["x"] < NET_X):
            if land_x > NET_X + 0.2 and b["vx"] > 0.5:
                i_low = (me["y"] < tm["y"] - 0.15) or (abs(me["y"] - tm["y"]) <= 0.15 and slot == 0)
                gx, gy = 4.45, (2.15 if i_low else 5.85)
            elif touches == 1:
                gx, gy = 3.80, (5.85 if tm["y"] < 4.0 else 2.15)
            else:
                gx, gy = 4.10, (5.85 if b["y"] < 4.0 else 2.15)
            mx, my = self._safe_backoff(me, traj, gx, gy, tm)
            return emit(mx, my, msg=_pack_duo(DSTATE_BACKOFF, _nearest_yslot(gy), 0))

        # CASE 3: Serve Phase -> Precision 1st-touch set directly to (7.46, ty, 3.74) for 2nd-touch slam!
        if state["is_serving_team"] and last_team == -1 and touches == 0:
            if slot == state["serving_slot"]:
                ix, iy, it = land_x, land_y, land_t
                for t_i, x_i, y_i, z_i, _, _, vz_i in traj:
                    if vz_i <= 0.0 and z_i <= 1.85:
                        ix, iy, it = x_i, y_i, t_i
                        break
                mx, my = self._steer(me, ix - 0.10, iy, urgent=(it < 0.65), avoid=(tm["x"], tm["y"]), avoid_d=1.45, conserve=(it > 0.55))
                if it > 0.35:
                    mx, my = self._bonk_shield(me, tm, mx, my)
                yslot = self._pick_yslot(ix, iy, tm, opps)
                ty_set = _DUO_YS[yslot]
                sim = self._sim_self(me, mx, my, False, DECISION_SUBSTEPS)
                for k in range(min(DECISION_SUBSTEPS, len(traj))):
                    sx, sy, sz, _, _, _, hcd = sim[k]
                    _, bxk, byk, bzk, _, _, _ = traj[k]
                    if hcd <= 0.0 and not me["recovering"] and math.sqrt((bxk - sx) ** 2 + (byk - sy) ** 2 + (bzk - (sz + 0.74)) ** 2) <= SPIKE_REACH:
                        ax, ay, az, pwr, xz_i = self._solve_duo_set(bxk, byk, bzk, ty_set, tm, wx, wy)
                        return emit(mx, my, False, "set", ax, ay, az, pwr, 0.0, 0.0, _pack_duo(DSTATE_JUST_SET, yslot, xz_i))
                return emit(mx, my, msg=_pack_duo(DSTATE_TAKING, yslot, 0))
            else:
                yslot = tm_yslot if tm_dstate in (DSTATE_TAKING, DSTATE_JUST_SET) else _nearest_yslot(clamp(me["y"], 2.0, 6.0))
                xz_i = tm_xzone if tm_dstate in (DSTATE_TAKING, DSTATE_JUST_SET) else 0
                launch_x = clamp(_DUO_XS[xz_i] - 1.92, 1.5, 5.65)
                ty_atk = _DUO_YS[yslot]
                mx, my = self._steer(me, launch_x, ty_atk, urgent=False, avoid=(tm["x"], tm["y"]), avoid_d=1.5, conserve=True)
                mx, my = self._bonk_shield(me, tm, mx, my)
                return emit(mx, my, msg=_pack_duo(DSTATE_SPIKING, yslot, xz_i))

        # CASE 4: Ball on Opponent Side -> 100%-Coverage Dynamic Split Wall!
        # React on tick 0 the instant opponent spikes toward our half (+0.067s earlier reaction!).
        our_active_set = (
            last_team == 0
            and touches < 3
            and b["x"] < 7.80
            and any(4.0 <= tx_ <= 7.75 and -0.6 <= ty_ <= COURT_Y + 0.6 and 1.75 <= tz_ <= 3.92 for _, tx_, ty_, tz_, _, _, _ in traj)
        )
        opp_spike_incoming = (
            last_team == 1
            and b["vx"] <= -5.5
            and land_x < NET_X + 0.05
            and b["x"] < 11.8
        )
        ball_on_opp = (not our_active_set) and (not opp_spike_incoming) and (
            b["x"] >= NET_X - 0.12
            or (land_x >= NET_X + 0.12 and b["vx"] > 0.6 and (last_team != 0 or touches >= 3 or b["x"] >= 7.65))
        )
        if ball_on_opp:
            o0, o1 = opps[0], opps[1]
            atk_opp = o0 if math.hypot(o0["x"] - b["x"], o0["y"] - b["y"]) <= math.hypot(o1["x"] - b["x"], o1["y"] - b["y"]) else o1
            opp_tight = (b["x"] < 10.8 and (b["z"] > 2.1 or b["vz"] > 0.8)) or (atk_opp["x"] < 10.4)
            def_x = 4.74 if opp_tight else 3.98
            if tm_dstate == DSTATE_DEF_L and abs(me["y"] - tm["y"]) < 1.2:
                i_low = False
            elif tm_dstate == DSTATE_DEF_R and abs(me["y"] - tm["y"]) < 1.2:
                i_low = True
            elif me["y"] < tm["y"] - 0.15:
                i_low = True
            elif tm["y"] < me["y"] - 0.15:
                i_low = False
            else:
                i_low = (slot == 0)
            bias = clamp((atk_opp["y"] - 4.0) * 0.08, -0.22, 0.22)
            def_y = (2.38 + bias) if i_low else (5.62 + bias)
            dist_d = math.hypot(me["x"] - def_x, me["y"] - def_y)
            mx, my = self._steer(me, def_x, def_y, urgent=(dist_d > 1.8), avoid=(tm["x"], tm["y"]), avoid_d=1.55, conserve=(dist_d <= 1.2))
            mx, my = self._bonk_shield(me, tm, mx, my)
            return emit(mx, my, msg=_pack_duo(DSTATE_DEF_L if i_low else DSTATE_DEF_R, _nearest_yslot(def_y), 0))

        # CASE 5: Ball coming to OUR side -> Symmetric 3-Tier Arbitration
        tm_can = not (last_team == 0 and b["last_touch_slot"] == tm["slot"] and not b["last_touch_was_block"])
        is_combo = (last_team == 0 and b["last_touch_slot"] != slot)
        is_third = (touches >= 2)

        my_save = self._plan_save(me, traj, allow_jump=(not is_combo and not is_third), allow_dive=True, last_team=last_team)
        tm_save = self._plan_save(tm, traj, allow_jump=(not is_combo and not is_third), allow_dive=True, last_team=last_team)

        if not tm_can or tm_dstate == DSTATE_BACKOFF or (not me["on_ground"] and self._jump_set_target is not None):
            i_take = True
        else:
            tm_claimed = tm_dstate in (DSTATE_TAKING, DSTATE_DIVE) or (tm_dstate == DSTATE_SPIKING and touches >= 1)
            mt, mm_v = my_save[0], my_save[1]
            tt, tm_v = tm_save[0], tm_save[1]
            tm_active_dive = (tm["diving"] or tm_dstate == DSTATE_DIVE) and math.hypot(tm["x"] - land_x, tm["y"] - land_y) < 3.1
            if tm_active_dive and mt >= 3:
                i_take = False
            elif mt < tt:
                i_take = True
            elif tt < mt:
                i_take = False
            elif tm_claimed and tm_v > -0.05 and tm_v + 0.14 >= mm_v:
                i_take = False
            elif mm_v > tm_v + 0.08:
                i_take = True
            elif tm_v > mm_v + 0.08:
                i_take = False
            else:
                i_take = (slot == 0)

        # OFF-BALL -> Stage cleanly on exact launch pad at stamina=100!
        if not i_take:
            ix_t, iy_t = tm_save[2], tm_save[3]
            if touches >= 2:
                gx, gy = 3.8, (5.8 if iy_t < 4.0 else 2.2)
                mx, my = self._steer(me, gx, gy, urgent=False, avoid=(tm["x"], tm["y"]), avoid_d=1.8, conserve=True)
                mx, my = self._bonk_shield(me, tm, mx, my)
                return emit(mx, my, msg=_pack_duo(DSTATE_DEF_L if gy < 4.0 else DSTATE_DEF_R, _nearest_yslot(gy), 0))
            if tm_dstate in (DSTATE_TAKING, DSTATE_JUST_SET):
                yslot, xz_i = tm_yslot, tm_xzone
            else:
                yslot, xz_i = self._pick_yslot(ix_t, iy_t, me, opps), 0
            ty_atk = _DUO_YS[yslot]
            sx_st = clamp(_DUO_XS[xz_i] - 1.92, 1.5, 5.65)
            if math.hypot(sx_st - ix_t, ty_atk - iy_t) < 1.75:
                yslot = 6 if iy_t < 4.0 else 1
                ty_atk = _DUO_YS[yslot]
            d_st = math.hypot(me["x"] - sx_st, me["y"] - ty_atk)
            mx, my = self._steer(me, sx_st, ty_atk, urgent=(d_st > 2.0), avoid=(tm["x"], tm["y"]), avoid_d=1.75, conserve=(d_st <= 1.4))
            mx, my = self._bonk_shield(me, tm, mx, my)
            return emit(mx, my, msg=_pack_duo(DSTATE_SPIKING, yslot, xz_i))

        # ON-BALL -> SPIKE (60Hz Airborne-Approach Jump Planner!)
        tm_down = tm["recovering"] or tm["bonked"] or tm["diving"]
        want_spike = is_combo or is_third or (touches == 0 and b["x"] > 5.8 and land_x > 5.6 and b["z"] > 2.6 and land_t > 0.34 and b["vx"] > -3.5)
        x_min = 2.6 if is_third else (3.4 if (is_combo and tm_down) else 4.3)
        sp_win = self._find_spike_window(traj, me, x_min) if (want_spike and not me["recovering"] and not me["bonked"]) else None

        if sp_win is not None:
            _, sbx, sby, sbz, st_h = sp_win
            t_apex = self._jump_vz0(me) / GRAVITY_PLAYER
            d_air = 1.62 * (0.70 + 0.30 * (max(0.0, me["stamina"] - 16.0) / STAMINA_MAX))
            lx_p = clamp(sbx - 0.22 - d_air, 1.1, 5.75)
            ly_p = clamp(sby, 0.35, COURT_Y - 0.35)
            m_spk = _pack_duo(DSTATE_SPIKING, _nearest_yslot(sby), 0)

            if me["on_ground"]:
                if st_h > t_apex + 0.18:
                    d_lp = math.hypot(me["x"] - lx_p, me["y"] - ly_p)
                    mx, my = self._steer(me, lx_p, ly_p, urgent=(d_lp > 1.7), avoid=(tm["x"], tm["y"]), avoid_d=1.5, conserve=(d_lp <= 1.25))
                    mx, my = self._bonk_shield(me, tm, mx, my)
                    return emit(mx, my, False, "none", msg=m_spk)
                sc_now = self._eval_jump(me, traj, 0, sbx, sby, lx_p, ly_p)
                sc_wait = self._eval_jump(me, traj, DECISION_SUBSTEPS, sbx, sby, lx_p, ly_p)
                if me["stamina"] >= 10.0 and sc_now > -1e5 and (sc_now >= sc_wait - 0.08 or sc_wait < -1e5):
                    mx, my = self._air_steer(me["x"], me["y"], sbx - 0.22, sby)
                    return emit(mx, my, True, "none", msg=m_spk)
                d_lp = math.hypot(me["x"] - lx_p, me["y"] - ly_p)
                mx, my = self._steer(me, lx_p, ly_p, urgent=(d_lp > 1.0), avoid=(tm["x"], tm["y"]), avoid_d=1.25, conserve=(d_lp <= 0.85))
                sim_g = self._sim_self(me, mx, my, False, DECISION_SUBSTEPS)
                for k in range(min(DECISION_SUBSTEPS, len(traj))):
                    sx, sy, sz, _, _, _, hcd = sim_g[k]
                    _, bxk, byk, bzk, _, _, _ = traj[k]
                    if hcd <= 0.0 and math.sqrt((bxk - sx) ** 2 + (byk - sy) ** 2 + (bzk - (sz + 0.74)) ** 2) <= NAT_HIT_REACH + 0.04:
                        if bzk > 1.70 and me["stamina"] >= 10.0:
                            mxa, mya = self._air_steer(me["x"], me["y"], sbx - 0.22, sby)
                            return emit(mxa, mya, True, "none", msg=m_spk)
                        break
                return emit(mx, my, False, "none", msg=m_spk)
            else:
                mx, my = self._air_steer(me["x"], me["y"], sbx - 0.22, sby)
                sim_a = self._sim_self(me, mx, my, False, DECISION_SUBSTEPS * 2)
                now_hit, now_nat = None, False
                for k in range(min(DECISION_SUBSTEPS, len(traj))):
                    sx, sy, sz, svx, svy, svz, hcd = sim_a[k]
                    _, bxk, byk, bzk, _, _, _ = traj[k]
                    d3 = math.sqrt((bxk - sx) ** 2 + (byk - sy) ** 2 + (bzk - (sz + 0.74)) ** 2)
                    if hcd <= 0.0:
                        if sz > 0.38 and d3 <= SPIKE_REACH and now_hit is None:
                            now_hit = (sx, sy, sz, svx, svy, svz, bxk, byk, bzk)
                        if d3 <= NAT_HIT_REACH:
                            now_nat = True
                if now_hit is not None:
                    sx, sy, sz, svx, svy, svz, bxk, byk, bzk = now_hit
                    wait_b = False
                    if not now_nat:
                        cm = 0.78 + 0.28 * clamp(math.hypot(svx, svy) / MOVE_SPEED, 0.0, 1.0)
                        ce = max(0.0, abs(svz) - 2.3) + max(0.0, 1.0 - sz) * 2.5
                        cv = cm * 12.0 + bxk * 1.8 + bzk * 2.2 - ce * 3.0
                        for k2 in range(DECISION_SUBSTEPS, min(DECISION_SUBSTEPS * 2, len(traj))):
                            sx2, sy2, sz2, svx2, svy2, svz2, hcd2 = sim_a[k2]
                            _, bx2, by2, bz2, _, _, _ = traj[k2]
                            d32 = math.sqrt((bx2 - sx2) ** 2 + (by2 - sy2) ** 2 + (bz2 - (sz2 + 0.74)) ** 2)
                            if hcd2 <= 0.0 and sz2 > 0.38 and d32 <= SPIKE_REACH - 0.07 and bx2 <= 7.72:
                                nm = 0.78 + 0.28 * clamp(math.hypot(svx2, svy2) / MOVE_SPEED, 0.0, 1.0)
                                ne = max(0.0, abs(svz2) - 2.3) + max(0.0, 1.0 - sz2) * 2.5
                                if nm * 12.0 + bx2 * 1.8 + bz2 * 2.2 - ne * 3.0 > cv + 0.45:
                                    wait_b = True
                                break
                    if not wait_b:
                        axs, ays, azs, pwrs, sts, sss = self._optimize_spike(bxk, byk, bzk, sx, sy, sz, svx, svy, svz, wx, wy, esc_mult, is_combo, opps)
                        return emit(mx, my, False, "spike", axs, ays, azs, pwrs, sts, sss, msg=m_spk)
                return emit(mx, my, False, "none", msg=m_spk)

        # ON-BALL -> 3-TIER DEFENSE RECEIVE / SET / JUMP-SET / DIVE-SET
        my_tier, _, ix, iy, iz, it = my_save
        yslot = self._pick_yslot(ix, iy, tm, opps) if not is_third else 3
        ty_set = _DUO_YS[yslot] if not is_third else 4.0

        if not me["on_ground"] and not me["diving"]:
            tx_j = clamp(self._jump_set_target[0] if self._jump_set_target else ix, MY_MIN_X + 0.1, JUMP_SET_MAX_X)
            ty_j = clamp(self._jump_set_target[1] if self._jump_set_target else iy, MY_MIN_Y + 0.1, MY_MAX_Y - 0.1)
            mx, my = self._steer(me, tx_j, ty_j, urgent=True)
            if me["x"] > JUMP_SET_MAX_X - 0.08 and mx > 0.0:
                mx = -0.35
        else:
            mx, my = self._steer(me, ix, iy, urgent=(it < 0.90 or my_tier > 1), avoid=(tm["x"], tm["y"]), avoid_d=1.35)
            if it > 0.36 and my_tier == 1:
                mx, my = self._bonk_shield(me, tm, mx, my)

        sim = self._sim_self(me, mx, my, False, DECISION_SUBSTEPS)
        for k in range(min(DECISION_SUBSTEPS, len(traj))):
            sx, sy, sz, svx, svy, svz, hcd = sim[k]
            _, bxk, byk, bzk, _, _, _ = traj[k]
            if hcd <= 0.0 and not me["recovering"] and math.sqrt((bxk - sx) ** 2 + (byk - sy) ** 2 + (bzk - (sz + 0.74)) ** 2) <= SPIKE_REACH:
                if not is_third:
                    ax, ay, az, pwr, xz_i = self._solve_duo_set(bxk, byk, bzk, ty_set, tm, wx, wy)
                    return emit(mx, my, False, "set", ax, ay, az, pwr, 0.0, 0.0, _pack_duo(DSTATE_JUST_SET, yslot, xz_i))
                elif sz > 0.38 and bzk > 1.25:
                    axs, ays, azs, pwrs, sts, sss = self._optimize_spike(bxk, byk, bzk, sx, sy, sz, svx, svy, svz, wx, wy, esc_mult, is_combo, opps)
                    return emit(mx, my, False, "spike", axs, ays, azs, pwrs, sts, sss, msg=_pack_duo(DSTATE_SPIKING, yslot, 0))
                else:
                    best_clr, best_sc = None, -1e9
                    for txo, tyo in self._voronoi_spots(opps, k=4) + [(13.8, 4.0), (11.2, 4.0)]:
                        txc, tyc = clamp(txo, 9.4, 15.0), clamp(tyo, 0.8, 7.2)
                        sol = self._solve_set(bxk, byk, bzk, txc, tyc, BALL_R, wx, wy, 48, 135, 78, False, True)
                        if sol is not None:
                            d_o = min(self._eta(opps[0], txc, tyc), self._eta(opps[1], txc, tyc))
                            if d_o > best_sc:
                                best_sc, best_clr = d_o, sol
                    m_s = _pack_duo(DSTATE_SPIKING, yslot, 0)
                    if best_clr is not None:
                        return emit(mx, my, False, "set", best_clr[0], best_clr[1], best_clr[2], best_clr[3], 0.0, 0.0, msg=m_s)
                    return emit(mx, my, False, "set", max(3.5, 11.8 - bxk), 4.0 - byk, 7.5, 0.95, 0.0, 0.0, msg=m_s)

        if my_tier == 2 and me["on_ground"] and not me["recovering"] and it <= 0.44 and ix <= JUMP_SET_MAX_X:
            self._jump_set_target = (ix, iy)
            dxj, dyj = clamp(ix, MY_MIN_X + 0.1, JUMP_SET_MAX_X) - me["x"], iy - me["y"]
            dj = math.hypot(dxj, dyj)
            jmx, jmy = (dxj / dj, dyj / dj) if dj > 0.08 else (0.0, 0.0)
            return emit(jmx, jmy, True, "none", msg=_pack_duo(DSTATE_TAKING, yslot, 0))

        if my_tier == 3 and me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0 and it <= 0.35:
            dxd, dyd = ix - me["x"], iy - me["y"]
            dd = max(1e-5, math.hypot(dxd, dyd))
            return emit(dxd / dd, dyd / dd, False, "dive", msg=_pack_duo(DSTATE_DIVE, yslot, 0))

        if my_tier == 4 and me["on_ground"] and not me["recovering"] and not me["bonked"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0 and land_t <= 0.40 and (in_bounds(land_x, land_y) or last_team == 0):
            dxd, dyd = land_x - me["x"], land_y - me["y"]
            dl = math.hypot(dxd, dyd)
            if 1.15 < dl <= 3.75:
                return emit(dxd / dl, dyd / dl, False, "dive", msg=_pack_duo(DSTATE_DIVE, yslot, 0))

        return emit(mx, my, False, "none", msg=_pack_duo(DSTATE_TAKING, yslot, 0))
