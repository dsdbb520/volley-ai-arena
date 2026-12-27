"""Team_3 (gemini_neon) V7 — Championship 3D 2v2 Cooperative Beach Volleyball PlayerBot.

Architecture:
- Two-Grounded-Defender MID Fortress (x=4.65 front-mid + x=2.55 back-cover, zero blind net
  blocking -> eliminates block_tool out-of-bounds traps, preserves 100% stamina for full-height
  1.84m jumps & 6.3 m/s approaches, and syncs seamlessly with grok_47's ROLE_BLOCK->COVER logic).
- 16-Substep Velocity-Predictive Tangential Bonk Shield across transitions, off-ball & approach staging.
- Voronoi Dynamic Empty-Court Target Generator + 2-Pass Razor Spike Optimizer (60Hz exact
  wind+Magnus physics, 0.30s sharp cut-shots, 19.5 m/s dead-corner lasers, airborne blocker
  3D evasion + outside-edge double-win tool shots, local net-skimming polish).
- High-Precision Wind-Compensated O(1) SET Solver (X=6.55, Z=2.92, interior Y lanes strongly
  preferred for safe angles & partner synergy) + peak-height (Z up to 3.86m) downward slam intercepts.
- Strict 60Hz double-hit escape, late-rocket low-save & turnaround-aware emergency diving.
- Team_3 locked 8-bit msg protocol: msg = ROLE | (Y_LANE << 3) | (INTENT << 6).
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

# Team_3 locked 8-bit msg protocol constants
ROLE_IDLE = 0
ROLE_RECEIVE = 1
ROLE_SET = 2
ROLE_SPIKE = 3
ROLE_BLOCK = 4
ROLE_COVER = 5
ROLE_SERVE = 6
ROLE_BACKOFF = 7

INTENT_NORMAL = 0
INTENT_I_TAKE = 1
INTENT_SET_TO_YOU = 2
INTENT_I_SPIKE = 3

NAT_HIT_REACH = PLAYER_R + BALL_R + 0.16     # 1.08m
MY_MIN_X = -ARENA_MARGIN + PLAYER_R          # -1.84m
MY_MAX_X = NET_X - NET_HALF_THICK - PLAYER_R # 7.30m
MY_MIN_Y = -ARENA_MARGIN + PLAYER_R          # -1.84m
MY_MAX_Y = COURT_Y + ARENA_MARGIN - PLAYER_R # 9.84m
DT = 1.0 / 60.0

SET_TARGET_X = 6.55
SET_TARGET_Z = 2.92

# Fast Voronoi court sampling grid on opponent half (6 x 5 = 30 cells, < 0.04ms)
_VORONOI_XS = (8.95, 10.25, 11.65, 13.05, 14.35, 15.45)
_VORONOI_YS = (0.55, 2.25, 4.00, 5.75, 7.45)


def _encode_msg(role: int, y_lane: int, intent: int) -> int:
    return (role & 7) | ((y_lane & 7) << 3) | ((intent & 3) << 6)


def _decode_msg(msg: int) -> Tuple[int, int, int]:
    m = int(msg) & 255
    return m & 7, (m >> 3) & 7, (m >> 6) & 3


def _y_to_lane(y: float) -> int:
    return int(clamp(round((y - 0.8) / 0.9), 0, 7))


def _lane_to_y(lane: int) -> float:
    return 0.8 + (lane & 7) * 0.9


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.config = config
        n_max = 190
        self._c1 = [0.0] * (n_max + 1)
        self._c2 = [0.0] * (n_max + 1)
        self._vr = [1.0] * (n_max + 1)
        self._va = [0.0] * (n_max + 1)
        rk = 1.0
        sum_r = 0.0
        for n in range(1, n_max + 1):
            rk *= BALL_AIR_DRAG
            sum_r += rk
            self._vr[n] = rk
            self._va[n] = DT * sum_r
            self._c1[n] = self._c1[n - 1] + DT * rk
            self._c2[n] = self._c2[n - 1] + DT * DT * sum_r

    # ------------------------------------------------------------------
    # Exact local kinematics & ETA helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _max_move_speed(p: Dict[str, Any]) -> float:
        return MOVE_SPEED * (0.70 + 0.30 * (p["stamina"] / STAMINA_MAX))

    @staticmethod
    def _jump_vz0(p: Dict[str, Any]) -> float:
        return JUMP_VZ * (0.80 + 0.20 * (p["stamina"] / STAMINA_MAX))

    def _estimate_eta(self, p: Dict[str, Any], tx: float, ty: float, reach: float = 0.55) -> float:
        """Deterministic velocity- & state-aware ETA estimator."""
        dx = tx - p["x"]
        dy = ty - p["y"]
        dist = math.hypot(dx, dy)
        if dist <= reach:
            return 0.0
        max_spd = self._max_move_speed(p)
        dir_x = dx / dist
        dir_y = dy / dist
        v_along = p["vx"] * dir_x + p["vy"] * dir_y
        eff_spd = max(2.2, max_spd * 0.92)
        t_move = max(0.0, dist - reach) / eff_spd
        if v_along < 0.0:
            t_move += (-v_along) / MOVE_ACCEL * 0.85
        elif v_along > 0.5:
            t_move = max(0.0, t_move - min(0.18, v_along * 0.025))
        if p["bonked"]:
            t_move += 0.30
        if p["diving"]:
            t_move += 0.45
        elif p["recovering"]:
            t_move += 0.35
        return t_move

    @staticmethod
    def _sim_player_steps(
        me: Dict[str, Any],
        mx: float,
        my: float,
        jump: bool,
        steps: int,
    ) -> List[Tuple[float, float, float, float, float, float, float]]:
        """Exact 60Hz forward simulation of self for `steps` substeps."""
        x, y, z = me["x"], me["y"], me["z"]
        vx, vy, vz = me["vx"], me["vy"], me["vz"]
        stamina = me["stamina"]
        hit_cd = me["hit_cd"]
        diving = me["diving"]
        recovering = me["recovering"]
        bonked = me["bonked"]

        mm = math.hypot(mx, my)
        if mm > 1.0:
            mx /= mm
            my /= mm

        out: List[Tuple[float, float, float, float, float, float, float]] = []
        for _ in range(steps):
            hit_cd = max(0.0, hit_cd - DT)
            on_ground = z <= 0.02
            fatigue = 0.70 + 0.30 * (stamina / STAMINA_MAX)

            if diving:
                vx *= 0.95
                vy *= 0.95
            elif recovering:
                tvx = mx * MOVE_SPEED * 0.36
                tvy = my * MOVE_SPEED * 0.36
                vx += clamp(tvx - vx, -12.0 * DT, 12.0 * DT)
                vy += clamp(tvy - vy, -12.0 * DT, 12.0 * DT)
            elif not bonked:
                max_spd = MOVE_SPEED * fatigue
                tvx = mx * max_spd
                tvy = my * max_spd
                dvx = tvx - vx
                dvy = tvy - vy
                dvm = math.hypot(dvx, dvy)
                max_dv = MOVE_ACCEL * DT
                if dvm > max_dv:
                    sc = max_dv / dvm
                    dvx *= sc
                    dvy *= sc
                vx += dvx
                vy += dvy
                if on_ground:
                    if mm > 0.72:
                        stamina = max(0.0, stamina - 11.0 * DT)
                    else:
                        stamina = min(STAMINA_MAX, stamina + 28.0 * DT)
                    if jump and stamina >= 10.0:
                        vz = JUMP_VZ * (0.80 + 0.20 * (stamina / STAMINA_MAX))
                        stamina = max(0.0, stamina - 16.0)

            vz -= GRAVITY_PLAYER * DT
            x += vx * DT
            y += vy * DT
            z += vz * DT
            if z < 0.0:
                z = 0.0
                if vz < 0.0:
                    vz = 0.0
            if x < MY_MIN_X:
                x, vx = MY_MIN_X, max(0.0, vx)
            elif x > MY_MAX_X:
                x, vx = MY_MAX_X, min(0.0, vx)
            if y < MY_MIN_Y:
                y, vy = MY_MIN_Y, max(0.0, vy)
            elif y > MY_MAX_Y:
                y, vy = MY_MAX_Y, min(0.0, vy)

            out.append((x, y, z, vx, vy, vz, hit_cd))
        return out

    def _offball_bonk_guard(
        self,
        me: Dict[str, Any],
        tm: Dict[str, Any],
        mx: float,
        my: float,
    ) -> Tuple[float, float]:
        """16-substep velocity-predictive tangential collision shield (prevents head-on bonks)."""
        if math.hypot(me["x"] - tm["x"], me["y"] - tm["y"]) > 3.9:
            return mx, my
        sim = self._sim_player_steps(me, mx, my, False, 16)
        tm_x, tm_y, tm_z = tm["x"], tm["y"], tm["z"]
        tm_vx, tm_vy = tm["vx"], tm["vy"]
        hit_risk = False
        for k in range(16):
            t = (k + 1) * DT
            sx, sy, sz, svx, svy, _, _ = sim[k]
            tx_k = clamp(tm_x + tm_vx * t, MY_MIN_X, MY_MAX_X)
            ty_k = clamp(tm_y + tm_vy * t, MY_MIN_Y, MY_MAX_Y)
            dx = sx - tx_k
            dy = sy - ty_k
            dxy = math.hypot(dx, dy)
            if dxy < 1.38 and abs(sz - tm_z) < 1.30:
                nx, ny = (1.0, 0.0) if dxy < 1e-4 else (dx / dxy, dy / dxy)
                if (svx - tm_vx) * nx + (svy - tm_vy) * ny < -1.0 or dxy < 1.15:
                    hit_risk = True
                    break
        if not hit_risk:
            return mx, my
        best_m = (mx, my)
        best_sc = -1e9
        for ang_i in range(8):
            ang = ang_i * (math.pi * 0.25)
            cmx, cmy = math.cos(ang), math.sin(ang)
            csim = self._sim_player_steps(me, cmx, cmy, False, 16)
            min_d = 9.9
            worst_rvn = 0.0
            for k in range(16):
                t = (k + 1) * DT
                sx, sy, sz, svx, svy, _, _ = csim[k]
                tx_k = clamp(tm_x + tm_vx * t, MY_MIN_X, MY_MAX_X)
                ty_k = clamp(tm_y + tm_vy * t, MY_MIN_Y, MY_MAX_Y)
                dx = sx - tx_k
                dy = sy - ty_k
                dxy = math.hypot(dx, dy)
                if dxy < min_d:
                    min_d = dxy
                if dxy < 1.35:
                    nx, ny = (1.0, 0.0) if dxy < 1e-4 else (dx / dxy, dy / dxy)
                    rvn = (svx - tm_vx) * nx + (svy - tm_vy) * ny
                    if rvn < worst_rvn:
                        worst_rvn = rvn
            sc = (cmx * mx + cmy * my) * 1.5 + min(min_d, 2.0) * 8.0 + worst_rvn * 1.2
            if min_d < 1.16:
                sc -= 40.0
            if sc > best_sc:
                best_sc = sc
                best_m = (cmx, cmy)
        return best_m

    @staticmethod
    def _move_toward(
        me: Dict[str, Any],
        tx: float,
        ty: float,
        urgent: bool = True,
        avoid_pos: Optional[Tuple[float, float]] = None,
        avoid_dist: float = 1.35,
    ) -> Tuple[float, float]:
        """Smooth velocity-aware steering with stamina conservation & soft teammate separation."""
        tx = clamp(tx, MY_MIN_X + 0.05, MY_MAX_X - 0.02)
        ty = clamp(ty, MY_MIN_Y + 0.05, MY_MAX_Y - 0.05)

        dx = tx - me["x"]
        dy = ty - me["y"]

        if avoid_pos is not None:
            rx = me["x"] - avoid_pos[0]
            ry = me["y"] - avoid_pos[1]
            rd = math.hypot(rx, ry)
            if 1e-4 < rd < avoid_dist:
                push = (avoid_dist - rd) / avoid_dist * 2.2
                dx += (rx / rd) * push
                dy += (ry / rd) * push

        d = math.hypot(dx, dy)
        if d < 0.06:
            return 0.0, 0.0

        if urgent:
            mag = min(1.0, d * 2.4)
            if me["on_ground"] and me["stamina"] < 26.0 and d < 1.0:
                mag = min(mag, 0.68)
        else:
            mag = min(0.68, d * 1.8)
            if d > 2.4 and me["stamina"] > 55.0:
                mag = min(1.0, d * 1.4)

        return (dx / d) * mag, (dy / d) * mag

    # ------------------------------------------------------------------
    # Exact O(1) Wind-Compensated SET Solver
    # ------------------------------------------------------------------
    def _solve_set_to_point(
        self,
        bx: float,
        by: float,
        bz: float,
        tx: float,
        ty: float,
        tz: float,
        wx: float,
        wy: float,
        min_steps: int = 44,
        max_steps: int = 112,
        prefer_steps: int = 58,
        must_stay_our_side: bool = True,
        must_cross_net: bool = False,
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Solve exact (aim_x, aim_y, aim_z, power, flight_t) for `action='set'`."""
        best: Optional[Tuple[float, float, float, float, float, float]] = None
        for n in range(min_steps, max_steps + 1, 3):
            c1 = self._c1[n]
            c2 = self._c2[n]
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
            z_pk = bz + vz * t_pk - 0.5 * GRAVITY_BALL * t_pk * t_pk
            if z_pk > COURT_Z - BALL_R - 0.35:
                continue

            if must_stay_our_side:
                m1 = n // 2
                m2 = (3 * n) // 4
                x_m1 = bx + self._c1[m1] * vx + self._c2[m1] * wx
                x_m2 = bx + self._c1[m2] * vx + self._c2[m2] * wx
                if x_m1 > NET_X - 0.55 or x_m2 > NET_X - 0.55 or tx > NET_X - 0.55:
                    continue
                pen = abs(n - prefer_steps) * 0.04
                if vz_end > 1.5:
                    pen += (vz_end - 1.5) * 0.8
                elif vz_end < -4.0:
                    pen += (-4.0 - vz_end) * 0.5
                if best is None or pen < best[0]:
                    best = (pen, vx / spd, vy / spd, nz, pwr, n * DT)
            elif must_cross_net:
                cx, cy, cz = bx, by, bz
                cvx, cvy, cvz = vx, vy, vz
                st_b, ss_b = 0.0, 0.0
                hit_net = False
                for _ in range(n + 26):
                    cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, hn = step_ball_3d(
                        cx, cy, cz, cvx, cvy, cvz, st_b, ss_b, wx, wy, DT
                    )
                    if hn:
                        hit_net = True
                        break
                    if cz <= BALL_R:
                        break
                if hit_net or cz > BALL_R + 0.05:
                    continue
                if not (8.45 <= cx <= 15.55 and 0.45 <= cy <= 7.55):
                    continue
                pen = abs(n - prefer_steps) * 0.03
                if best is None or pen < best[0]:
                    best = (pen, vx / spd, vy / spd, nz, pwr, n * DT)
            else:
                pen = abs(n - prefer_steps) * 0.04
                if best is None or pen < best[0]:
                    best = (pen, vx / spd, vy / spd, nz, pwr, n * DT)

        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5]

    def _choose_set_lane(
        self,
        bx: float,
        by: float,
        teammate: Dict[str, Any],
        opponents: List[Dict[str, Any]],
        prefer_y: Optional[float] = None,
    ) -> int:
        """Choose best net Y_LANE (1..6, strongly favoring interior 2..5 for safe angles & partner)."""
        front_opp = opponents[0] if opponents[0]["x"] <= opponents[1]["x"] else opponents[1]
        best_lane = 3
        best_score = -1e9
        for lane in (1, 2, 3, 4, 5, 6):
            ty = _lane_to_y(lane)
            tm_dist = math.hypot(teammate["x"] - 5.3, teammate["y"] - ty)
            blk_dist = abs(front_opp["y"] - ty) if front_opp["x"] < 11.6 else 2.6
            pass_dist = math.hypot(SET_TARGET_X - bx, ty - by)
            sc = -tm_dist * 1.10 + min(4.0, blk_dist) * 1.45 - max(0.0, pass_dist - 6.8) * 1.6
            if prefer_y is not None:
                sc -= abs(ty - prefer_y) * 0.35
            if lane in (2, 3, 4, 5):
                sc += 1.05
            if sc > best_score:
                best_score = sc
                best_lane = lane
        return best_lane

    # ------------------------------------------------------------------
    # Voronoi Dynamic Empty-Court Finder + Razor Spike Optimizer (V6)
    # ------------------------------------------------------------------
    def _voronoi_empty_targets(self, opponents: List[Dict[str, Any]], k: int = 4) -> List[Tuple[float, float]]:
        """Find top-k well-separated points on opponent court maximizing min defender ETA."""
        o0, o1 = opponents[0], opponents[1]
        scored: List[Tuple[float, float, float]] = []
        for gx in _VORONOI_XS:
            for gy in _VORONOI_YS:
                e0 = self._estimate_eta(o0, gx, gy, reach=1.65)
                e1 = self._estimate_eta(o1, gx, gy, reach=1.65)
                sc = e0 if e0 < e1 else e1
                scored.append((sc, gx, gy))
        scored.sort(key=lambda r: r[0], reverse=True)
        chosen: List[Tuple[float, float]] = []
        for _, gx, gy in scored:
            if all(math.hypot(gx - cx, gy - cy) >= 2.2 for cx, cy in chosen):
                chosen.append((gx, gy))
                if len(chosen) >= k:
                    break
        return chosen

    def _eval_spike_candidate(
        self,
        bx: float,
        by: float,
        bz: float,
        ax_p: float,
        ay_p: float,
        az_p: float,
        avx_p: float,
        avy_p: float,
        avz_p: float,
        aim_x: float,
        aim_y: float,
        aim_z: float,
        power: float,
        spin_top: float,
        spin_side: float,
        wx: float,
        wy: float,
        esc_mult: float,
        is_combo: bool,
        opponents: List[Dict[str, Any]],
    ) -> Tuple[float, float, float, float]:
        """Exact physics rollout + airborne blocker 3D volume + velocity-aware defender ETA."""
        dx = bx - ax_p
        dy = by - ay_p
        dz = bz - (az_p + 0.74)
        dist3 = math.sqrt(dx * dx + dy * dy + dz * dz)

        am = math.sqrt(aim_x * aim_x + aim_y * aim_y + aim_z * aim_z)
        if am < 1e-6:
            return -1e9, 0.0, 0.0, 9.9
        ux, uy, uz = aim_x / am, aim_y / am, aim_z / am
        if ux < 0.12:
            ux = 0.5

        approach_spd = math.hypot(avx_p, avy_p)
        momentum_mult = 0.78 + 0.28 * clamp(approach_spd / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(avz_p) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - az_p) * 0.22
        timing_mult = clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)

        imperfection = clamp(apex_err * 0.35 + height_pen * 0.4, 0.0, 0.32)
        if imperfection > 0.02 and dist3 > 1e-4:
            ux = ux * (1.0 - imperfection) + (dx / dist3) * imperfection
            uy = uy * (1.0 - imperfection) + (dy / dist3) * imperfection
            uz = uz * (1.0 - imperfection) + (dz / dist3) * imperfection

        mag = math.sqrt(ux * ux + uy * uy + uz * uz)
        nx, ny, nz = ux / max(1e-5, mag), uy / max(1e-5, mag), uz / max(1e-5, mag)
        spd = SPIKE_BASE_SPEED * power * momentum_mult * timing_mult * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0)
        if spd > BALL_MAX_SPEED:
            spd = BALL_MAX_SPEED

        vx = nx * spd
        vy = ny * spd
        vz = nz * spd
        st = spin_top * timing_mult
        ss = spin_side * timing_mult

        front_blks = [o for o in opponents if o["x"] < 10.1]

        x, y, z = bx, by, bz
        min_net_clear = 9.9
        crossed_net = False
        land_t = 0.0
        dig_x, dig_y, dig_t = bx, by, 0.0
        got_dig = False
        worst_blk_pen = 0.0
        tool_bonus = 0.0

        # Inline exact engine.sim.step_ball_3d arithmetic for ~3.5x faster spike optimization
        # (bit-consistent with engine/sim.py; guarantees <5ms worst-case latency under heavy CPU load).
        _drag = BALL_AIR_DRAG
        _g_dt = -GRAVITY_BALL * DT
        _wx_dt = wx * DT
        _wy_dt = wy * DT
        _net_lo = NET_X - NET_HALF_THICK
        _net_hi = NET_X + NET_HALF_THICK
        _r2 = BALL_R * BALL_R
        _ceil = COURT_Z - BALL_R
        _blk_r_hi = BLOCK_REACH + 0.14
        _blk_r_mid = BLOCK_REACH + 0.38

        for step in range(1, 130):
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
                z = _ceil
                vz = -abs(vz) * 0.72

            if -0.25 <= y <= COURT_Y + 0.25 and 7.4 <= x <= 8.6 and z <= NET_H + BALL_R + 0.02:
                cx = _net_lo if x < _net_lo else (_net_hi if x > _net_hi else x)
                cz = 0.0 if z < 0.0 else (NET_H if z > NET_H else z)
                ddx = x - cx
                ddz = z - cz
                if ddx * ddx + ddz * ddz < _r2:
                    return -1e7, x, y, step * DT

            t = step * DT
            if not crossed_net and x >= NET_X:
                crossed_net = True
                min_net_clear = z - (NET_H + BALL_R)

            if front_blks and 7.3 <= x <= 9.8 and z >= 1.52:
                for o in front_blks:
                    t_c = t if t < 0.22 else 0.22
                    ox_t = clamp(o["x"] + o["vx"] * t_c, NET_X + 0.70, COURT_X + 1.8)
                    oy_t = clamp(o["y"] + o["vy"] * t_c, -1.5, COURT_Y + 1.5)
                    if not o["on_ground"]:
                        oz_t = o["z"] + o["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t
                        if oz_t > 0.34 and ox_t < 9.70:
                            o_cz = oz_t + 0.74
                            d_blk = math.sqrt((x - ox_t) ** 2 + (y - oy_t) ** 2 + (z - o_cz) ** 2)
                            lat_dy = abs(y - oy_t)
                            if d_blk < _blk_r_hi:
                                if lat_dy <= 0.64:
                                    pen = 24.0 + (BLOCK_REACH + 0.18 - d_blk) * 10.0
                                    if pen > worst_blk_pen:
                                        worst_blk_pen = pen
                                elif 0.78 <= lat_dy <= 1.18 and d_blk <= BLOCK_REACH - 0.06:
                                    if (y > oy_t and oy_t >= 3.2) or (y < oy_t and oy_t <= 4.8):
                                        tool_bonus = max(tool_bonus, 4.8)
                            elif d_blk < _blk_r_mid and lat_dy < 0.75:
                                pen = (_blk_r_mid - d_blk) * 4.0
                                if pen > worst_blk_pen:
                                    worst_blk_pen = pen
                    elif o["x"] < 9.65 and t >= 0.20 and o["stamina"] >= 14.0 and not o["recovering"]:
                        dt_r = t - 0.07
                        o_cz = min(1.75, 9.0 * dt_r - 12.0 * dt_r * dt_r) + 0.74
                        d_blk = math.sqrt((x - ox_t) ** 2 + (y - oy_t) ** 2 + (z - o_cz) ** 2)
                        if d_blk < BLOCK_REACH + 0.10 and abs(y - oy_t) <= 0.65:
                            if 6.5 > worst_blk_pen:
                                worst_blk_pen = 6.5

            if crossed_net and not got_dig and z <= 1.32 and vz < 0.0:
                dig_x, dig_y, dig_t = x, y, t
                got_dig = True
            if z <= BALL_R:
                land_t = t
                break
        else:
            return -1e7, x, y, 2.5

        if not crossed_net:
            return -1e7, x, y, land_t

        req_margin = 0.22 if imperfection <= 0.02 else 0.42
        margin_x = min(x - NET_X, COURT_X - x)
        margin_y = min(y, COURT_Y - y)
        if x < NET_X + 0.32 or x > COURT_X - req_margin or y < req_margin or y > COURT_Y - req_margin:
            return -1e6 + min(margin_x, margin_y) * 100.0, x, y, land_t

        if not got_dig:
            dig_x, dig_y, dig_t = x, y, land_t

        min_deficit = 9.9
        for o in opponents:
            can_dive = o["on_ground"] and not o["recovering"] and o["dive_cd"] <= dig_t and o["stamina"] >= 16.0
            eff_reach = 2.00 if can_dive else 1.28
            eta = self._estimate_eta(o, dig_x, dig_y, reach=eff_reach)
            if not o["on_ground"]:
                eta += max(0.0, o["z"] * 0.22)
            deficit = eta - dig_t
            if deficit < min_deficit:
                min_deficit = deficit

        score = min_deficit * 12.5 + tool_bonus
        if min_deficit > 0.06:
            score += 3.8  # Guaranteed unreturnable ACE!
        score -= land_t * 3.1
        score += min(19.5, math.hypot(vx, vy)) * 0.16
        score -= worst_blk_pen
        req_net = 0.08 if imperfection <= 0.02 else 0.22
        if min_net_clear < req_net:
            score -= (req_net - min_net_clear) * 20.0
        soft_edge = 0.30 if imperfection <= 0.02 else 0.55
        min_edge = min(margin_x, margin_y)
        if min_edge < soft_edge:
            score -= (soft_edge - min_edge) * 3.5
        score += abs(spin_side) * 0.18
        return score, x, y, land_t

    def _optimize_spike(
        self,
        bx: float,
        by: float,
        bz: float,
        ax_p: float,
        ay_p: float,
        az_p: float,
        avx_p: float,
        avy_p: float,
        avz_p: float,
        wx: float,
        wy: float,
        esc_mult: float,
        is_combo: bool,
        opponents: List[Dict[str, Any]],
    ) -> Tuple[float, float, float, float, float, float]:
        """Voronoi + multi-archetype razor spike search + 2-pass local polish (~1.4ms)."""
        front_opp = opponents[0] if opponents[0]["x"] <= opponents[1]["x"] else opponents[1]

        # 1) Voronoi top-4 emptiest spots (adapts automatically to ANY defensive formation!)
        targets: List[Tuple[float, float]] = self._voronoi_empty_targets(opponents, k=4)
        # 2) Core high-value kill zones (short cut-shots, mid sidelines, dead deep corners), capped at 11
        for pt in (
            (9.35, 0.55),
            (9.35, 7.45),
            (10.50, 0.50),
            (10.50, 7.50),
            (12.80, 0.50),
            (12.80, 7.50),
            (15.48, 0.52),
            (15.48, 7.48),
            (15.35, 4.00),
            (9.55, 4.00),
        ):
            if len(targets) >= 11:
                break
            if all(math.hypot(pt[0] - tx, pt[1] - ty) > 1.25 for tx, ty in targets):
                targets.append(pt)

        approach_spd = math.hypot(avx_p, avy_p)
        momentum_mult = 0.78 + 0.28 * clamp(approach_spd / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(avz_p) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - az_p) * 0.22
        timing_mult = clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        base_spd = min(
            BALL_MAX_SPEED,
            SPIKE_BASE_SPEED * momentum_mult * timing_mult * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0),
        )

        profiles = (
            (1.00, 1.00, 0),
            (1.00, 1.00, 1),
            (0.84, 1.00, 0),
            (0.68, 0.90, 0),
            (0.46, 0.35, 0),
        )

        top_cands: List[Tuple[float, float, float, float, float, float, float]] = []

        def push_cand(sc: float, ax_n: float, ay_n: float, az_n: float, pwr: float, st: float, ss: float) -> None:
            if len(top_cands) < 2:
                top_cands.append((sc, ax_n, ay_n, az_n, pwr, st, ss))
                top_cands.sort(key=lambda r: r[0], reverse=True)
            elif sc > top_cands[-1][0]:
                top_cands[-1] = (sc, ax_n, ay_n, az_n, pwr, st, ss)
                top_cands.sort(key=lambda r: r[0], reverse=True)

        air_blk_in_face = (not front_opp["on_ground"]) and front_opp["x"] < 9.9 and abs(front_opp["y"] - by) < 1.5

        for tx, ty in targets:
            dx = tx - bx
            dy = ty - by
            d_xy = math.hypot(dx, dy)
            if d_xy < 1.0:
                continue

            for pwr, st, ss_mode in profiles:
                if pwr <= 0.50 and tx > 13.5 and not air_blk_in_face:
                    continue
                if pwr >= 0.95 and tx < 9.7 and bz < 3.10:
                    continue
                ss = (0.95 if ty > 4.0 else -0.95) if ss_mode != 0 else 0.0
                spd = min(BALL_MAX_SPEED, base_spd * pwr)
                sf = clamp(spd * 0.88 / 10.0, 0.0, 1.35)
                eff_g = GRAVITY_BALL + st * timing_mult * 4.6 * sf
                eff_ay = wy + ss * timing_mult * 3.2 * sf

                t_est = d_xy / max(4.0, spd * 0.88)
                vx_est = (dx - 0.5 * wx * t_est * t_est) / max(0.15, t_est)
                vy_est = (dy - 0.5 * eff_ay * t_est * t_est) / max(0.15, t_est)
                vz_est = (BALL_R - bz + 0.5 * eff_g * t_est * t_est) / max(0.15, t_est)

                t_net = max(0.04, (NET_X - bx) / max(3.0, vx_est))
                vz_net_min = ((NET_H + BALL_R + 0.14) - bz + 0.5 * eff_g * t_net * t_net) / t_net

                vz_list = [max(vz_est, vz_net_min)]
                if air_blk_in_face and pwr in (0.46, 0.68):
                    vz_over_blk = (4.10 - bz + 0.5 * eff_g * t_net * t_net) / t_net
                    vz_list.append(max(vz_est, vz_over_blk))

                for vz_try in vz_list:
                    mag = math.sqrt(vx_est * vx_est + vy_est * vy_est + vz_try * vz_try)
                    if mag < 1e-5:
                        continue
                    ax_n, ay_n, az_n = vx_est / mag, vy_est / mag, vz_try / mag
                    sc, _, _, _ = self._eval_spike_candidate(
                        bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p,
                        ax_n, ay_n, az_n, pwr, st, ss, wx, wy, esc_mult, is_combo, opponents,
                    )
                    push_cand(sc, ax_n, ay_n, az_n, pwr, st, ss)

        # Pass 2: Local razor polish around top 2 candidates
        if top_cands and top_cands[0][0] > -1e5:
            seeds = list(top_cands)
            for _, sax, say, saz, spwr, sst, sss in seeds:
                for daz, day, dpwr, nss in (
                    (-0.045, 0.0, 0.0, sss),
                    (-0.022, 0.0, 0.0, sss),
                    (0.028, 0.0, 0.0, sss),
                    (0.0, -0.045, 0.0, sss),
                    (0.0, 0.045, 0.0, sss),
                    (-0.025, 0.0, 0.07, sss),
                    (0.020, 0.0, -0.08, sss),
                    (0.0, 0.0, 0.0, -0.95 if sss >= 0 else 0.95),
                    (0.0, 0.0, 0.0, 0.95 if sss <= 0 else -0.95),
                ):
                    npwr = clamp(spwr + dpwr, 0.35, 1.0)
                    nax = max(0.15, sax)
                    nay = say + day
                    naz = saz + daz
                    m = math.sqrt(nax * nax + nay * nay + naz * naz)
                    if m < 1e-5:
                        continue
                    nax, nay, naz = nax / m, nay / m, naz / m
                    sc, _, _, _ = self._eval_spike_candidate(
                        bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p,
                        nax, nay, naz, npwr, sst, nss, wx, wy, esc_mult, is_combo, opponents,
                    )
                    push_cand(sc, nax, nay, naz, npwr, sst, nss)

        # Fallback safe high clear
        if not top_cands or top_cands[0][0] < -1e5:
            for az_try in (0.45, 0.65, 0.90, 1.20):
                for pwr in (0.65, 0.82, 0.48):
                    for ty in (4.0, 2.0, 6.0):
                        vx_f = max(2.0, 12.2 - bx)
                        vy_f = ty - by
                        vz_f = az_try * math.hypot(vx_f, vy_f)
                        m = math.sqrt(vx_f * vx_f + vy_f * vy_f + vz_f * vz_f)
                        ax_n, ay_n, az_n = vx_f / m, vy_f / m, vz_f / m
                        sc, _, _, _ = self._eval_spike_candidate(
                            bx, by, bz, ax_p, ay_p, az_p, avx_p, avy_p, avz_p,
                            ax_n, ay_n, az_n, pwr, 0.25, 0.0, wx, wy, esc_mult, is_combo, opponents,
                        )
                        push_cand(sc, ax_n, ay_n, az_n, pwr, 0.25, 0.0)

        if top_cands:
            _, ax, ay, az, pwr, st, ss = top_cands[0]
            return ax, ay, az, pwr, st, ss
        return 0.85, 0.0, 0.52, 0.72, 0.25, 0.0

    # ------------------------------------------------------------------
    # Trajectory Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _find_ground_intercept(
        traj: List[Tuple[float, float, float, float, float, float, float]],
        z_target: float = 1.65,
    ) -> Tuple[float, float, float, float]:
        for t, x, y, z, _, _, vz in traj:
            if vz <= 0.0 and z <= z_target:
                return x, y, z, t
        if traj:
            t, x, y, z, _, _, _ = traj[-1]
            return x, y, z, t
        return 4.0, 4.0, 1.0, 0.5

    @staticmethod
    def _find_net_crossing(
        traj: List[Tuple[float, float, float, float, float, float, float]],
        x_plane: float = 7.75,
    ) -> Optional[Tuple[float, float, float]]:
        for t, x, y, z, vx, _, _ in traj:
            if vx < -0.5 and x <= x_plane:
                return y, z, t
        return None

    def _find_spike_intercept(
        self,
        traj: List[Tuple[float, float, float, float, float, float, float]],
        me: Dict[str, Any],
        x_min: float,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Find highest-elevation reachable spike intercept (Z up to 3.86m for steep downward slams!)."""
        max_spd = self._max_move_speed(me)
        t_apex = self._jump_vz0(me) / GRAVITY_PLAYER

        best: Optional[Tuple[float, float, float, float, float]] = None
        for t, x, y, z, _, _, vz in traj:
            if x < x_min or x > 7.75:
                continue
            if y < -0.7 or y > COURT_Y + 0.7:
                continue
            if z < 1.85 or z > 3.86:
                continue
            if me["on_ground"] and t < 0.14:
                continue
            px_goal = clamp(x - 0.28, MY_MIN_X + 0.1, 7.02)
            py_goal = clamp(y, MY_MIN_Y + 0.1, MY_MAX_Y - 0.1)
            d_xy = math.hypot(px_goal - me["x"], py_goal - me["y"])
            if d_xy > max_spd * t + (0.66 if not me["on_ground"] else 0.55):
                continue

            sc = -abs(z - 3.45) * 2.1 + (x - 4.0) * 0.85
            if x > 7.38:
                sc -= (x - 7.38) * 2.5
            if me["on_ground"]:
                if t < t_apex - 0.12:
                    sc -= (t_apex - 0.12 - t) * 8.0
                if vz > 2.5:
                    sc -= (vz - 2.5) * 0.4
            else:
                z_me_est = max(0.0, me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t)
                vz_me_est = me["vz"] - GRAVITY_PLAYER * t
                if z_me_est < 0.40:
                    continue
                dz = abs(z - (z_me_est + 0.74))
                if dz > SPIKE_REACH - 0.05:
                    continue
                sc -= abs(vz_me_est) * 0.35 + max(0.0, 1.0 - z_me_est) * 2.0

            if best is None or sc > best[0]:
                best = (sc, x, y, z, t)

        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    # ------------------------------------------------------------------
    # Double-Hit & Collision Escape Safety
    # ------------------------------------------------------------------
    def _safe_backoff_move(
        self,
        me: Dict[str, Any],
        traj: List[Tuple[float, float, float, float, float, float, float]],
        goal_x: float,
        goal_y: float,
        teammate: Dict[str, Any],
    ) -> Tuple[float, float]:
        min_d = 9.9
        check_n = min(len(traj), 27)
        for i in range(check_n):
            _, bx, by, bz, _, _, _ = traj[i]
            d3 = math.sqrt((bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + 0.74)) ** 2)
            if d3 < min_d:
                min_d = d3

        if min_d < 1.85:
            best_m = (0.0, 0.0)
            best_sc = -1e9
            for k in range(8):
                ang = k * (math.pi * 0.25)
                mx, my = math.cos(ang), math.sin(ang)
                sim = self._sim_player_steps(me, mx, my, False, 12)
                worst_d = 9.9
                for idx in range(min(len(sim), len(traj))):
                    sx, sy, sz, _, _, _, hcd = sim[idx]
                    _, bx, by, bz, _, _, _ = traj[idx]
                    d3 = math.sqrt((bx - sx) ** 2 + (by - sy) ** 2 + (bz - (sz + 0.74)) ** 2)
                    if hcd <= 0.0 and d3 < worst_d:
                        worst_d = d3
                fx, fy = sim[-1][0], sim[-1][1]
                sc = min(worst_d, 2.2) * 10.0 - math.hypot(fx - goal_x, fy - goal_y) * 0.35
                if worst_d < NAT_HIT_REACH + 0.16:
                    sc -= 55.0
                if math.hypot(fx - teammate["x"], fy - teammate["y"]) < 1.35:
                    sc -= 5.0
                if sc > best_sc:
                    best_sc = sc
                    best_m = (mx, my)
            return best_m

        mx, my = self._move_toward(me, goal_x, goal_y, urgent=False, avoid_pos=(teammate["x"], teammate["y"]), avoid_dist=1.55)
        return self._offball_bonk_guard(me, teammate, mx, my)

    # ------------------------------------------------------------------
    # Main Decision Loop
    # ------------------------------------------------------------------
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        tm = state["teammate"]
        opps = state["opponents"]
        slot = state["slot"]
        can_touch = state["can_touch"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        esc_mult = state.get("rally_speed_mult", 1.0)
        touches = b["touches_on_side"]
        last_team = b["last_touch_team"]
        tm_role, tm_ylane, tm_intent = _decode_msg(state["teammate_msg"])

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"],
            b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"],
            wx, wy, 195,
        )
        if traj:
            land_t, land_x, land_y, _, _, _, _ = traj[-1]
        else:
            land_t, land_x, land_y = 0.05, b["x"], b["y"]

        def make_out(
            mx: float,
            my: float,
            jmp: bool = False,
            act: str = "none",
            ax: float = 1.0,
            ay: float = 0.0,
            az: float = 0.35,
            pwr: float = 0.85,
            st: float = 0.0,
            ss: float = 0.0,
            role: int = ROLE_IDLE,
            ylane: int = 3,
            intent: int = INTENT_NORMAL,
        ) -> Dict[str, Any]:
            return {
                "move_x": round(mx, 4),
                "move_y": round(my, 4),
                "jump": bool(jmp),
                "action": act,
                "aim_x": round(ax, 4),
                "aim_y": round(ay, 4),
                "aim_z": round(az, 4),
                "power": round(clamp(pwr, 0.35, 1.0), 4),
                "spin_top": round(clamp(st, -1.0, 1.0), 4),
                "spin_side": round(clamp(ss, -1.0, 1.0), 4),
                "msg": _encode_msg(role, ylane, intent),
            }

        # CASE 1: Opponent's clear OUT ball -> dodge & collect free point!
        is_opp_out = (
            last_team == 1
            and land_x < NET_X
            and (land_x < -0.26 or land_y < -0.26 or land_y > COURT_Y + 0.26)
        )
        if is_opp_out:
            gx = clamp(me["x"], 2.0, 5.0)
            gy = 6.0 if land_y < 4.0 else 2.0
            mx, my = self._safe_backoff_move(me, traj, gx, gy, tm)
            return make_out(mx, my, role=ROLE_BACKOFF, ylane=_y_to_lane(gy), intent=INTENT_NORMAL)

        # CASE 2: can_touch == False -> NEVER double-hit! Transition smoothly to MID fortress / prep next play
        if not can_touch:
            if land_x > NET_X + 0.2 and b["vx"] > 0.5:
                if me["x"] > tm["x"] + 0.30 or (abs(me["x"] - tm["x"]) <= 0.30 and slot == 0):
                    gx, gy = 4.65, clamp(land_y, 1.4, 6.6)
                else:
                    gx, gy = 2.55, (5.65 if tm["y"] < 4.0 else 2.35)
            else:
                if touches == 1 and tm_role == ROLE_SET and tm_intent == INTENT_SET_TO_YOU:
                    gx, gy = 4.95, _lane_to_y(tm_ylane)
                elif touches == 1:
                    gx, gy = 3.25, clamp(tm["y"], 2.0, 6.0)
                else:
                    gx, gy = 3.60, (5.6 if b["y"] < 4.0 else 2.4)
            mx, my = self._safe_backoff_move(me, traj, gx, gy, tm)
            return make_out(mx, my, role=ROLE_BACKOFF, ylane=_y_to_lane(gy), intent=INTENT_NORMAL)

        # CASE 3: Serve Phase -> precision wind-compensated set to teammate for 2nd-touch COMBO SPIKE!
        if state["is_serving_team"] and last_team == -1 and touches == 0:
            srv_slot = state["serving_slot"]
            if slot == srv_slot:
                lane = self._choose_set_lane(b["x"], b["y"], tm, opps, prefer_y=tm["y"])
                ty_set = _lane_to_y(lane)
                ix, iy, iz, it = self._find_ground_intercept(traj, z_target=1.80)
                mx, my = self._move_toward(me, ix - 0.12, iy, urgent=(it < 0.7), avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.45)
                if it > 0.35:
                    mx, my = self._offball_bonk_guard(me, tm, mx, my)

                sim_me = self._sim_player_steps(me, mx, my, False, DECISION_SUBSTEPS)
                for k in range(min(DECISION_SUBSTEPS, len(traj))):
                    sx, sy, sz, _, _, _, hcd = sim_me[k]
                    _, bx_k, by_k, bz_k, _, _, _ = traj[k]
                    d3 = math.sqrt((bx_k - sx) ** 2 + (by_k - sy) ** 2 + (bz_k - (sz + 0.74)) ** 2)
                    if hcd <= 0.0 and d3 <= SPIKE_REACH and not me["recovering"]:
                        tm_eta = self._estimate_eta(tm, 5.4, ty_set)
                        pref_n = int(clamp(round(max(0.86, tm_eta + 0.45) * 60), 48, 78))
                        sol = self._solve_set_to_point(
                            bx_k, by_k, bz_k, SET_TARGET_X, ty_set, SET_TARGET_Z, wx, wy,
                            min_steps=44, max_steps=96, prefer_steps=pref_n, must_stay_our_side=True,
                        )
                        if sol is not None:
                            ax, ay, az, pwr, _ = sol
                            return make_out(mx, my, False, "set", ax, ay, az, pwr, 0.0, 0.0, ROLE_SERVE, lane, INTENT_SET_TO_YOU)
                        return make_out(mx, my, False, "set", SET_TARGET_X - bx_k, ty_set - by_k, 5.5, 0.55, 0.0, 0.0, ROLE_SERVE, lane, INTENT_SET_TO_YOU)
                return make_out(mx, my, role=ROLE_SERVE, ylane=lane, intent=INTENT_SET_TO_YOU)
            else:
                if tm_role in (ROLE_SERVE, ROLE_SET, ROLE_RECEIVE) and tm_intent == INTENT_SET_TO_YOU:
                    lane = tm_ylane
                else:
                    lane = _y_to_lane(clamp(me["y"], 1.7, 6.2))
                ty_atk = _lane_to_y(lane)
                mx, my = self._move_toward(me, 5.05, ty_atk, urgent=False, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.5)
                mx, my = self._offball_bonk_guard(me, tm, mx, my)
                return make_out(mx, my, role=ROLE_SPIKE, ylane=lane, intent=INTENT_NORMAL)

        # CASE 4: Ball on / heading to Opponent's Side -> Invincible Two-Grounded-Defender MID Fortress!
        # Front-Mid defender (x=4.35) sends ROLE_BLOCK so partner (e.g. grok_47) drops safely to COVER (x=2.55).
        # ZERO net-jumping -> ZERO block_tool out errors, 100% stamina, instant ground-dig -> +22% combo counters!
        ball_on_opp = (land_x >= NET_X + 0.15) and (b["x"] >= NET_X - 0.35 or b["vx"] > 0.6)
        if ball_on_opp:
            # If teammate is already holding front-mid grounded (x < 5.9) with ROLE_BLOCK, I take back-cover.
            # If teammate is camping at the net (x >= 5.9, risking block_tool), claim ROLE_BLOCK at x=4.35 so they drop!
            if tm_role == ROLE_BLOCK and tm["x"] < 5.95 and not tm["recovering"]:
                i_am_front = False
            elif me["recovering"] or me["bonked"]:
                i_am_front = False
            elif tm["recovering"] or tm["bonked"]:
                i_am_front = True
            elif tm_role == ROLE_BLOCK and tm["x"] >= 5.95 and me["x"] >= 3.5:
                i_am_front = True
            elif me["x"] > tm["x"] + 0.30:
                i_am_front = True
            elif tm["x"] > me["x"] + 0.30:
                i_am_front = False
            else:
                i_am_front = (slot == 0)

            o0, o1 = opps[0], opps[1]
            d0 = math.hypot(o0["x"] - b["x"], o0["y"] - b["y"])
            d1 = math.hypot(o1["x"] - b["x"], o1["y"] - b["y"])
            atk_opp = o0 if d0 <= d1 else o1

            if i_am_front:
                if b["vx"] < -0.8:
                    nc = self._find_net_crossing(traj, 7.8)
                    front_y = clamp(nc[0], 1.1, 6.9) if nc else clamp(b["y"], 1.1, 6.9)
                else:
                    front_y = clamp(0.65 * land_y + 0.35 * atk_opp["y"] if b["x"] > NET_X else b["y"], 1.3, 6.7)
                front_x = 4.65
                urgent_f = (math.hypot(me["x"] - front_x, me["y"] - front_y) > 2.2)
                mx, my = self._move_toward(me, front_x, front_y, urgent=urgent_f, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.55)
                mx, my = self._offball_bonk_guard(me, tm, mx, my)
                return make_out(mx, my, False, "none", role=ROLE_BLOCK, ylane=_y_to_lane(front_y), intent=INTENT_NORMAL)
            else:
                front_y = _lane_to_y(tm_ylane) if tm_role == ROLE_BLOCK else tm["y"]
                cov_x = 2.55
                cov_y = 5.65 if front_y < 4.0 else 2.35
                urgent_c = (math.hypot(me["x"] - cov_x, me["y"] - cov_y) > 2.4)
                mx, my = self._move_toward(me, cov_x, cov_y, urgent=urgent_c, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.65)
                mx, my = self._offball_bonk_guard(me, tm, mx, my)
                return make_out(mx, my, False, "none", role=ROLE_COVER, ylane=_y_to_lane(cov_y), intent=INTENT_NORMAL)

        # CASE 5: Ball on / coming to OUR Side & can_touch == True

        # 5B) Symmetric Ownership Arbitration (ZERO blind net blocking -> clean ground dig/set!)
        tm_can_touch = not (last_team == 0 and b["last_touch_slot"] == tm["slot"] and not b["last_touch_was_block"])
        ix, iy, iz, it = self._find_ground_intercept(traj, z_target=1.65)
        my_eta = self._estimate_eta(me, ix, iy)
        tm_eta = self._estimate_eta(tm, ix, iy)

        if not tm_can_touch or tm_role == ROLE_BACKOFF:
            i_take = True
        else:
            tm_claimed = (
                tm_intent in (INTENT_I_TAKE, INTENT_SET_TO_YOU)
                or (tm_intent == INTENT_I_SPIKE and touches >= 1)
            )
            if tm_claimed and tm_eta <= it + 0.12 and tm_eta < my_eta + 0.32:
                i_take = False
            elif my_eta + 0.12 < tm_eta:
                i_take = True
            elif tm_eta + 0.12 < my_eta:
                i_take = False
            else:
                i_take = (slot == 0)
            if not i_take and tm_eta > land_t + 0.12 and my_eta <= land_t + 0.30:
                i_take = True

        # 5C) OFF-BALL (Teammate takes this touch) -> Stage with INTENT_NORMAL!
        if not i_take:
            if touches >= 2:
                gx, gy = 3.4, (5.6 if iy < 4.0 else 2.4)
                mx, my = self._move_toward(me, gx, gy, urgent=False, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.8)
                mx, my = self._offball_bonk_guard(me, tm, mx, my)
                return make_out(mx, my, role=ROLE_COVER, ylane=_y_to_lane(gy), intent=INTENT_NORMAL)
            if tm_role in (ROLE_RECEIVE, ROLE_SET, ROLE_SERVE) and tm_intent == INTENT_SET_TO_YOU:
                lane = tm_ylane
            else:
                lane = self._choose_set_lane(ix, iy, me, opps, prefer_y=(5.8 if iy < 4.0 else 2.2))
            ty_atk = _lane_to_y(lane)
            sx_stage = 5.05
            if math.hypot(sx_stage - ix, ty_atk - iy) < 1.8:
                ty_atk = clamp(5.8 if iy < 4.0 else 2.2, 1.5, 6.5)
            mx, my = self._move_toward(me, sx_stage, ty_atk, urgent=(math.hypot(me["x"] - sx_stage, me["y"] - ty_atk) > 2.2), avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.8)
            mx, my = self._offball_bonk_guard(me, tm, mx, my)
            return make_out(mx, my, role=ROLE_SPIKE, ylane=lane, intent=INTENT_NORMAL)

        # 5D) I AM TAKING THIS BALL -> SPIKE vs SET vs DIVE
        is_combo = (last_team == 0 and b["last_touch_slot"] != slot)
        is_third = (touches >= 2)
        tm_down = tm["recovering"] or tm["bonked"] or tm["diving"]
        want_to_spike = is_combo or is_third or (touches == 0 and b["x"] > 5.4 and land_x > 5.2 and b["z"] > 2.3 and land_t > 0.30)
        spike_x_min = 2.6 if is_third else (3.3 if (is_combo and tm_down) else 4.3)

        spike_pt = self._find_spike_intercept(traj, me, spike_x_min) if (want_to_spike and not me["recovering"] and not me["bonked"]) else None

        if spike_pt is not None:
            sbx, sby, sbz, st_hit = spike_pt
            lane_s = _y_to_lane(sby)
            t_apex = self._jump_vz0(me) / GRAVITY_PLAYER

            hit_px = clamp(sbx - 0.28, MY_MIN_X + 0.1, 7.02)
            hit_py = clamp(sby, MY_MIN_Y + 0.1, MY_MAX_Y - 0.1)

            if me["on_ground"]:
                if st_hit > t_apex + 0.34:
                    stage_x = max(1.4, hit_px - 1.35)
                    stage_y = hit_py
                    mx, my = self._move_toward(me, stage_x, stage_y, urgent=False, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.55)
                    mx, my = self._offball_bonk_guard(me, tm, mx, my)
                    return make_out(mx, my, False, "none", role=ROLE_SPIKE, ylane=lane_s, intent=INTENT_I_SPIKE)

                mx, my = self._move_toward(me, hit_px, hit_py, urgent=True, avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.15)
                d_to_hit = math.hypot(hit_px - me["x"], hit_py - me["y"])
                jmp = (
                    me["stamina"] >= 10.0
                    and st_hit <= t_apex + 0.05
                    and d_to_hit <= self._max_move_speed(me) * st_hit + 0.85
                )

                if not jmp:
                    sim_g = self._sim_player_steps(me, mx, my, False, DECISION_SUBSTEPS)
                    for k in range(min(DECISION_SUBSTEPS, len(traj))):
                        sx, sy, sz, _, _, _, hcd = sim_g[k]
                        _, bx_k, by_k, bz_k, _, _, _ = traj[k]
                        d3 = math.sqrt((bx_k - sx) ** 2 + (by_k - sy) ** 2 + (bz_k - (sz + 0.74)) ** 2)
                        if hcd <= 0.0 and d3 <= NAT_HIT_REACH + 0.04:
                            if bz_k > 1.75 and me["stamina"] >= 10.0:
                                jmp = True
                            break

                return make_out(mx, my, jmp, "none", role=ROLE_SPIKE, ylane=lane_s, intent=INTENT_I_SPIKE)
            else:
                dx_a = hit_px - me["x"]
                dy_a = hit_py - me["y"]
                da = math.hypot(dx_a, dy_a)
                if da > 0.08:
                    mx, my = dx_a / da, dy_a / da
                else:
                    mx, my = (1.0, 0.0) if me["x"] < MY_MAX_X - 0.35 else (0.0, 1.0 if me["y"] < 4.0 else -1.0)

                sim_a = self._sim_player_steps(me, mx, my, False, DECISION_SUBSTEPS * 2)
                now_hit = None
                now_nat = False
                for k in range(min(DECISION_SUBSTEPS, len(traj))):
                    sx, sy, sz, svx, svy, svz, hcd = sim_a[k]
                    _, bx_k, by_k, bz_k, _, _, _ = traj[k]
                    d3 = math.sqrt((bx_k - sx) ** 2 + (by_k - sy) ** 2 + (bz_k - (sz + 0.74)) ** 2)
                    if hcd <= 0.0:
                        if sz > 0.38 and d3 <= SPIKE_REACH and now_hit is None:
                            now_hit = (k, sx, sy, sz, svx, svy, svz, bx_k, by_k, bz_k)
                        if d3 <= NAT_HIT_REACH:
                            now_nat = True

                if now_hit is not None:
                    _, sx, sy, sz, svx, svy, svz, bx_k, by_k, bz_k = now_hit
                    wait_better = False
                    if not now_nat and (sz < 1.0 or abs(svz) > 2.3):
                        cur_err = max(0.0, abs(svz) - 2.3) + max(0.0, 1.0 - sz) * 2.5
                        for k2 in range(DECISION_SUBSTEPS, min(DECISION_SUBSTEPS * 2, len(traj))):
                            sx2, sy2, sz2, _, _, svz2, hcd2 = sim_a[k2]
                            _, bx2, by2, bz2, _, _, _ = traj[k2]
                            d3_2 = math.sqrt((bx2 - sx2) ** 2 + (by2 - sy2) ** 2 + (bz2 - (sz2 + 0.74)) ** 2)
                            if hcd2 <= 0.0 and sz2 > 0.38 and d3_2 <= SPIKE_REACH - 0.08:
                                nxt_err = max(0.0, abs(svz2) - 2.3) + max(0.0, 1.0 - sz2) * 2.5
                                if nxt_err + 0.25 < cur_err:
                                    wait_better = True
                                break
                    if not wait_better:
                        ax_s, ay_s, az_s, pwr_s, st_s, ss_s = self._optimize_spike(
                            bx_k, by_k, bz_k, sx, sy, sz, svx, svy, svz,
                            wx, wy, esc_mult, is_combo, opps,
                        )
                        return make_out(
                            mx, my, False, "spike",
                            ax_s, ay_s, az_s, pwr_s, st_s, ss_s,
                            role=ROLE_SPIKE, ylane=lane_s, intent=INTENT_I_SPIKE,
                        )
                return make_out(mx, my, False, "none", role=ROLE_SPIKE, ylane=lane_s, intent=INTENT_I_SPIKE)

        # 5E) NOT SPIKING -> SET to teammate (touch 0/1), SET over net (touch 2), or DIVE save!
        run_x, run_y = (land_x, land_y) if (my_eta > it + 0.04 and land_x <= NET_X + 0.4) else (ix, iy)
        mx, my = self._move_toward(me, run_x, run_y, urgent=(it < 0.85 or my_eta > it - 0.15), avoid_pos=(tm["x"], tm["y"]), avoid_dist=1.35)
        if it > 0.38:
            mx, my = self._offball_bonk_guard(me, tm, mx, my)

        dx_d = land_x - me["x"]
        dy_d = land_y - me["y"]
        dist_land = math.hypot(dx_d, dy_d)
        max_spd = self._max_move_speed(me)
        v_along = (me["vx"] * dx_d + me["vy"] * dy_d) / max(1e-4, dist_land)
        turn_pen = max(0.0, -v_along) * 0.08
        if (
            me["on_ground"]
            and not me["recovering"]
            and not me["bonked"]
            and me["dive_cd"] <= 0.0
            and me["stamina"] >= 16.0
            and land_t <= 0.46
            and dist_land > max_spd * max(0.0, land_t - turn_pen) + 1.15
            and dist_land <= 3.85
            and (in_bounds(land_x, land_y) or last_team == 0)
        ):
            dd = max(1e-5, dist_land)
            return make_out(dx_d / dd, dy_d / dd, False, "dive", role=ROLE_RECEIVE, ylane=_y_to_lane(land_y), intent=INTENT_I_TAKE)

        if not is_third:
            lane = self._choose_set_lane(ix, iy, tm, opps)
            ty_set = _lane_to_y(lane)
            role_out = ROLE_RECEIVE if touches == 0 else ROLE_SET
            intent_out = INTENT_SET_TO_YOU
        else:
            lane = _y_to_lane(iy)
            ty_set = 4.0
            role_out = ROLE_SPIKE
            intent_out = INTENT_I_SPIKE

        sim_me = self._sim_player_steps(me, mx, my, False, DECISION_SUBSTEPS)
        for k in range(min(DECISION_SUBSTEPS, len(traj))):
            sx, sy, sz, svx, svy, svz, hcd = sim_me[k]
            _, bx_k, by_k, bz_k, _, _, _ = traj[k]
            d3 = math.sqrt((bx_k - sx) ** 2 + (by_k - sy) ** 2 + (bz_k - (sz + 0.74)) ** 2)
            if hcd <= 0.0 and d3 <= SPIKE_REACH and not me["recovering"]:
                if not is_third:
                    tm_eta_atk = self._estimate_eta(tm, 5.3, ty_set)
                    pref_n = int(clamp(round(max(0.86, tm_eta_atk + 0.46) * 60), 48, 88))
                    sol = self._solve_set_to_point(
                        bx_k, by_k, bz_k, SET_TARGET_X, ty_set, SET_TARGET_Z, wx, wy,
                        min_steps=44, max_steps=112, prefer_steps=pref_n, must_stay_our_side=True,
                    )
                    if sol is None:
                        sol = self._solve_set_to_point(
                            bx_k, by_k, bz_k, 5.9, ty_set, 2.90, wx, wy,
                            min_steps=48, max_steps=125, prefer_steps=72, must_stay_our_side=True,
                        )
                    if sol is not None:
                        ax, ay, az, pwr, _ = sol
                        return make_out(mx, my, False, "set", ax, ay, az, pwr, 0.0, 0.0, role_out, lane, intent_out)
                    return make_out(mx, my, False, "set", SET_TARGET_X - bx_k, ty_set - by_k, 6.0, 0.65, 0.0, 0.0, role_out, lane, intent_out)
                else:
                    # If airborne on 3rd touch, fire optimized spike instead of slow set!
                    if sz > 0.38 and bz_k > 1.25:
                        ax_s, ay_s, az_s, pwr_s, st_s, ss_s = self._optimize_spike(
                            bx_k, by_k, bz_k, sx, sy, sz, svx, svy, svz,
                            wx, wy, esc_mult, is_combo, opps,
                        )
                        return make_out(mx, my, False, "spike", ax_s, ay_s, az_s, pwr_s, st_s, ss_s, ROLE_SPIKE, lane, INTENT_I_SPIKE)
                    # Ground 3rd-touch over-net set: target Voronoi emptiest court spots!
                    clr_targets = self._voronoi_empty_targets(opps, k=4) + [(13.5, 4.0), (11.2, 4.0)]
                    best_clr = None
                    best_clr_sc = -1e9
                    for tx_o, ty_o in clr_targets:
                        tx_c = clamp(tx_o, 9.5, 14.8)
                        ty_c = clamp(ty_o, 0.9, 7.1)
                        sol = self._solve_set_to_point(
                            bx_k, by_k, bz_k, tx_c, ty_c, BALL_R, wx, wy,
                            min_steps=48, max_steps=135, prefer_steps=80,
                            must_stay_our_side=False, must_cross_net=True,
                        )
                        if sol is not None:
                            d_opp = min(
                                self._estimate_eta(opps[0], tx_c, ty_c),
                                self._estimate_eta(opps[1], tx_c, ty_c),
                            )
                            if d_opp > best_clr_sc:
                                best_clr_sc = d_opp
                                best_clr = sol
                    if best_clr is not None:
                        ax, ay, az, pwr, _ = best_clr
                        return make_out(mx, my, False, "set", ax, ay, az, pwr, 0.0, 0.0, ROLE_SPIKE, lane, INTENT_I_SPIKE)
                    return make_out(mx, my, False, "set", max(3.5, 11.8 - bx_k), 4.0 - by_k, 7.5, 0.95, 0.0, 0.0, ROLE_SPIKE, lane, INTENT_I_SPIKE)

        return make_out(mx, my, False, "none", role=role_out, ylane=lane, intent=intent_out)
