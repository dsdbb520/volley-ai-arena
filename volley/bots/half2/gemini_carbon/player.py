"""Team_7 (gemini_carbon) 3D 2v2 Cooperative Beach Volleyball Bot.

Core architecture:
- Exact 60Hz wind + 3D Magnus trajectory prediction (`engine.sim`).
- Dual-compatible 8-bit `msg` protocol: 100% synced with `claude_haiku` for Team League,
  plus zero-cost step-0 handshake for kinematic role & high tight-net combo sync in Solo League.
- Stamina-adaptive Apex Sprint-Spike (`imperfection == 0.0` zero-scatter gate + pre-wall braking
  before `x = 7.30` to preserve full `~6.1 m/s` approach momentum -> `18.6 m/s` combo kills).
- Full-trajectory 3D opponent interception solver (standing, diving, mid-air jump-dig & net-block).
- Newton-refined wind-compensated high net-front set (`z ~ 3.68m` Solo / `3.45m` Team).
- 3-layer defense: Split mid-court opposite-Y coverage, Mid-Air Jump-Set laser interception,
  and multi-angle 60Hz sand-dive auto-save.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    BALL_MAX_SPEED,
    BALL_R,
    BLOCK_REACH,
    COMBO_SPIKE_MULT,
    COURT_X,
    COURT_Y,
    DECISION_SUBSTEPS,
    DIVE_DURATION,
    DIVE_SPEED,
    DIVE_VZ,
    GRAVITY_BALL,
    GRAVITY_PLAYER,
    JUMP_VZ,
    MOVE_ACCEL,
    MOVE_SPEED,
    NET_H,
    NET_HALF_THICK,
    NET_X,
    PLAYER_R,
    RALLY_ESCALATION_MAX,
    RALLY_ESCALATION_STEP,
    SIM_DT,
    SPIKE_BASE_SPEED,
    SPIKE_REACH,
    STAMINA_MAX,
    clamp,
    predict_ball_3d,
    step_ball_3d,
)

NATURAL_HIT_R = PLAYER_R + BALL_R + 0.16      # 1.08m
MIN_MY_X = -2.4 + PLAYER_R                    # -1.84m
MAX_MY_X = NET_X - NET_HALF_THICK - PLAYER_R  # 7.30m
MIN_MY_Y = -2.4 + PLAYER_R                    # -1.84m
MAX_MY_Y = COURT_Y + 2.4 - PLAYER_R           # 9.84m
SAFE_SPIKE_NET_Z = NET_H + BALL_R + 0.06      # 2.84m (exact cylinder collision checked too)
SAFE_SET_NET_Z = NET_H + BALL_R + 0.12        # 2.90m


def encode_msg(intent: int, target_y: Optional[float] = None) -> int:
    code = intent & 7
    y = 4.0 if target_y is None else clamp(target_y, 0.25, 7.75)
    ybin = int(clamp(y * 2.0, 0.0, 15.0))
    return 0x80 | (ybin << 3) | code


def decode_msg(msg: int) -> Tuple[int, Optional[float]]:
    intent = msg & 7
    if msg & 0x80:
        return intent, ((msg >> 3) & 15) * 0.5 + 0.25
    return intent, None


def _rollout_shot(
    bx: float, by: float, bz: float,
    vx: float, vy: float, vz: float,
    spin_top: float, spin_side: float,
    wx: float, wy: float,
    net_clear_z: float = SAFE_SPIKE_NET_Z,
    max_steps: int = 110,
) -> Tuple[bool, float, float, float, List[Tuple[float, float, float, float]]]:
    """Simulate an over-net shot; returns (clean, land_t, land_x, land_y, opp_side_samples)."""
    x, y, z = bx, by, bz
    st, ss = spin_top, spin_side
    samples: List[Tuple[float, float, float, float]] = []
    for i in range(1, max_steps + 1):
        prev_x = x
        x, y, z, vx, vy, vz, st, ss, hit_net = step_ball_3d(
            x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT
        )
        t = i * SIM_DT
        if hit_net:
            return False, t, x, y, samples
        if (prev_x <= NET_X <= x or abs(x - NET_X) <= 0.20) and z < net_clear_z:
            return False, t, x, y, samples
        if x >= NET_X - 0.15 and z <= 3.88 and (i % 2 == 0 or z <= BALL_R):
            samples.append((t, x, y, z))
        if z <= BALL_R:
            if not samples or samples[-1][0] != t:
                samples.append((t, x, y, BALL_R))
            return True, t, x, y, samples
        if vz < 0.0 and (x > COURT_X + 0.35 or x < -0.35 or y < -0.35 or y > COURT_Y + 0.35):
            return False, t, x, y, samples
    return False, max_steps * SIM_DT, x, y, samples


def _foot_dist_after_t(
    p: Dict[str, Any],
    tx: float, ty: float,
    t: float,
    min_x: float = MIN_MY_X,
    max_x: float = MAX_MY_X,
) -> float:
    """Remaining horizontal distance to (tx, ty) after accelerating toward it for `t` seconds."""
    tx_c = clamp(tx, min_x, max_x)
    ty_c = clamp(ty, MIN_MY_Y, MAX_MY_Y)
    pen = 0.0
    if p.get("bonked"):
        pen += 0.28
    if p.get("diving"):
        pen += 0.22
    t_eff = max(0.0, t - pen)

    dx = tx_c - p["x"]
    dy = ty_c - p["y"]
    dist = math.hypot(dx, dy)
    wall_gap = math.hypot(tx - tx_c, ty - ty_c)
    if dist < 1e-4 or t_eff <= 0.0:
        return wall_gap + dist

    ux, uy = dx / dist, dy / dist
    v0 = p["vx"] * ux + p["vy"] * uy
    if p.get("recovering"):
        max_spd = MOVE_SPEED * 0.36
        acc = 12.0
    else:
        max_spd = MOVE_SPEED * (0.70 + 0.30 * (p.get("stamina", 85.0) / STAMINA_MAX))
        acc = MOVE_ACCEL

    if v0 < max_spd:
        t_acc = min(t_eff, (max_spd - v0) / acc)
        covered = v0 * t_acc + 0.5 * acc * t_acc * t_acc + max_spd * max(0.0, t_eff - t_acc)
    else:
        covered = max_spd * t_eff

    return max(0.0, dist - max(0.0, covered)) + wall_gap


def _kinematic_eta(p: Dict[str, Any], tx: float, ty: float) -> float:
    """Pure deterministic arrival time estimate to (tx, ty) on our half (symmetric across self & mate)."""
    pen = 0.0
    px, py = p["x"], p["y"]
    if p.get("bonked"):
        pen += 0.32
    if p.get("diving"):
        px += p["vx"] * 0.18
        py += p["vy"] * 0.18
        pen += 0.48
    elif p.get("recovering"):
        pen += 0.34
    elif not p.get("on_ground", True):
        vz = p["vz"]
        t_land = max(0.0, (vz + math.sqrt(max(0.0, vz * vz + 2.0 * GRAVITY_PLAYER * p["z"]))) / GRAVITY_PLAYER)
        if px > 5.85 and tx < 5.55:
            pen += t_land * 0.55

    dx, dy = tx - px, ty - py
    dist = math.hypot(dx, dy)
    if dist < 0.05:
        return pen
    spd = MOVE_SPEED * (0.36 if p.get("recovering") else (0.70 + 0.30 * (p.get("stamina", 85.0) / STAMINA_MAX)))
    v_along = (p["vx"] * dx + p["vy"] * dy) / dist
    turn_pen = min(0.22, max(0.0, -v_along) / MOVE_ACCEL) if v_along < 0.0 else -min(0.08, v_along * 0.012)
    return pen + turn_pen + dist / max(2.2, spd)


def _can_dive_save(
    me: Dict[str, Any],
    traj: List[Tuple[float, float, float, float, float, float, float]],
) -> Optional[Tuple[float, float]]:
    """Simulate exact 60Hz dive kinematics across low-altitude intercept targets to save hard shots."""
    if not traj:
        return None
    max_sub = min(len(traj), int(round(DIVE_DURATION / SIM_DT)) + 6)
    aim_pts: List[Tuple[float, float]] = []
    for idx in range(max_sub):
        _, x, y, z, _, _, vz = traj[idx]
        if x <= NET_X + 0.10 and z <= 1.82 and (vz <= 0.5 or idx == max_sub - 1):
            aim_pts.append((x, y))
    if not aim_pts:
        _, xL, yL, _, _, _, _ = traj[max_sub - 1]
        aim_pts.append((xL, yL))

    # Subsample up to 4 distinct aim points from earliest low point to sand impact
    picks = [aim_pts[0], aim_pts[len(aim_pts) // 2], aim_pts[-1]]
    best_dir: Optional[Tuple[float, float]] = None
    best_d3 = 1e9

    for ax, ay in picks:
        ddx, ddy = ax - me["x"], ay - me["y"]
        dd = math.hypot(ddx, ddy)
        if dd < 0.20:
            continue
        ux, uy = ddx / dd, ddy / dd
        px, py, pz = me["x"], me["y"], 0.0
        vx, vy, vz = ux * DIVE_SPEED, uy * DIVE_SPEED, DIVE_VZ
        rem_dive = DIVE_DURATION

        for i in range(max_sub):
            _, bx, by, bz, _, _, _ = traj[i]
            if bx > NET_X + 0.20:
                break
            if rem_dive > 0.0:
                rem_dive = max(0.0, rem_dive - SIM_DT)
                vx *= 0.95
                vy *= 0.95
            vz -= GRAVITY_PLAYER * SIM_DT
            px = clamp(px + vx * SIM_DT, MIN_MY_X, MAX_MY_X)
            py = clamp(py + vy * SIM_DT, MIN_MY_Y, MAX_MY_Y)
            pz = max(0.0, pz + vz * SIM_DT)
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
            thresh = (NATURAL_HIT_R - 0.03) if rem_dive > 0.0 else (NATURAL_HIT_R - 0.06)
            if d3 <= thresh and d3 < best_d3:
                best_d3 = d3
                best_dir = (ux, uy)
                break
    return best_dir


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self._dead_mate_steps = 0
        self._is_solo_partner = False

    # ------------------------------------------------------------------
    # Exact 1..4 Substep Contact Lookahead (Matches _step_physics Order!)
    # ------------------------------------------------------------------
    @staticmethod
    def _predict_substep_contact(
        me: Dict[str, Any],
        b: Dict[str, Any],
        mx: float, my: float,
        wx: float, wy: float,
        reach: float = SPIKE_REACH,
    ) -> Optional[Tuple[int, float, float, float, float, float, float, float, float, float]]:
        """Simulate substeps 1..4 in exact engine order (athlete step -> ball step -> dist3 <= reach)."""
        px, py, pz = me["x"], me["y"], me["z"]
        pvx, pvy, pvz = me["vx"], me["vy"], me["vz"]
        bx, by, bz = b["x"], b["y"], b["z"]
        bvx, bvy, bvz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]
        max_spd = MOVE_SPEED * (0.36 if me["recovering"] else (0.70 + 0.30 * me["stamina"] / STAMINA_MAX))

        for sub in range(1, DECISION_SUBSTEPS + 1):
            tvx, tvy = mx * max_spd, my * max_spd
            dvx, dvy = tvx - pvx, tvy - pvy
            dvm = math.hypot(dvx, dvy)
            max_dv = (12.0 if me["recovering"] else MOVE_ACCEL) * SIM_DT
            if dvm > max_dv:
                dvx *= max_dv / dvm
                dvy *= max_dv / dvm
            pvx += dvx
            pvy += dvy
            pvz -= GRAVITY_PLAYER * SIM_DT
            px += pvx * SIM_DT
            py += pvy * SIM_DT
            pz += pvz * SIM_DT
            if pz < 0.0:
                pz = 0.0
                if pvz < 0.0:
                    pvz = 0.0
            if px < MIN_MY_X:
                px, pvx = MIN_MY_X, max(0.0, pvx)
            elif px > MAX_MY_X:
                px, pvx = MAX_MY_X, min(0.0, pvx)
            if py < MIN_MY_Y:
                py, pvy = MIN_MY_Y, max(0.0, pvy)
            elif py > MAX_MY_Y:
                py, pvy = MAX_MY_Y, min(0.0, pvy)

            bx, by, bz, bvx, bvy, bvz, bst, bss, hit_net = step_ball_3d(
                bx, by, bz, bvx, bvy, bvz, bst, bss, wx, wy, SIM_DT
            )
            if hit_net:
                break
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
            if d3 <= reach + 0.02:
                return sub, bx, by, bz, px, py, pz, pvx, pvy, pvz
        return None

    # ------------------------------------------------------------------
    # Full-Trajectory Interception Spike Solver
    # ------------------------------------------------------------------
    def _solve_best_spike(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
        px: float, py: float, pz: float,
        pvx: float, pvy: float, pvz: float,
    ) -> Tuple[float, float, float, float, float, float]:
        """Search exact Magnus + wind shots maximizing minimum 3D miss margin along the entire path."""
        b = state["ball"]
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        slot = state["slot"]

        is_combo = (b["last_touch_team"] == 0) and (b["last_touch_slot"] != slot)
        app_spd = math.hypot(pvx, pvy)
        mom_mult = 0.78 + 0.28 * clamp(app_spd / MOVE_SPEED, 0.0, 1.0)
        apex_err = max(0.0, abs(pvz) - 2.3) / 6.0
        h_pen = max(0.0, (1.0 - pz)) * 0.22
        tim_mult = clamp(1.0 - apex_err * 0.24 - h_pen, 0.72, 1.0)
        imperf = clamp(apex_err * 0.35 + h_pen * 0.4, 0.0, 0.32)
        esc_mult = min(RALLY_ESCALATION_MAX, 1.0 + int(b.get("net_crossings", 0)) * RALLY_ESCALATION_STEP)
        base_full = SPIKE_BASE_SPEED * mom_mult * tim_mult * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0)

        dx_b = bx - px
        dy_b = by - py
        dz_b = bz - (pz + 0.74)
        dist3 = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b)

        zero_scatter = (pz >= 1.03 and abs(pvz) <= 2.22 and imperf <= 0.005)
        if zero_scatter:
            margin_x, margin_y = 0.24, 0.22
        else:
            margin_x = 0.42 + imperf * 2.10
            margin_y = 0.40 + imperf * 1.95
        min_lx = NET_X + 0.28
        max_lx = COURT_X - margin_x
        min_ly = margin_y
        max_ly = COURT_Y - margin_y

        opp_MIN_X = NET_X + NET_HALF_THICK + PLAYER_R
        opp_MAX_X = COURT_X + 2.4 - PLAYER_R
        opp_info = []
        for op in opps:
            o_on_g = bool(op.get("on_ground", True))
            o_rec = bool(op.get("recovering", False))
            o_bnk = bool(op.get("bonked", False))
            o_stam = float(op.get("stamina", 85.0))
            o_spd = MOVE_SPEED * (0.36 if o_rec else (0.70 + 0.30 * o_stam / STAMINA_MAX))
            o_dive = o_on_g and (not o_rec) and (not o_bnk) and (float(op.get("dive_cd", 0.0)) <= 0.05) and (o_stam >= 16.0)
            ovz = float(op.get("vz", 0.0))
            oz = float(op.get("z", 0.0))
            t_land = 0.0 if o_on_g else max(0.0, (ovz + math.sqrt(max(0.0, ovz * ovz + 2.0 * GRAVITY_PLAYER * oz))) / GRAVITY_PLAYER)
            opp_info.append((op, o_on_g, o_rec, o_bnk, o_spd, o_dive, t_land, oz, ovz))

        candidates: List[Tuple[float, float, float, float, float, float]] = []
        # 1) Steep downward 0.27s cut-shots when hitting high near the net
        if bx >= 5.75 and bz >= 2.95:
            dx_s = max(1.4, 9.6 - bx)
            for ty in (0.28, 0.90, 7.10, 7.72):
                dy_s = (ty - by) - 0.14 * wy
                ss = -0.88 if ty < 2.0 else 0.88
                for ez in (-0.74, -0.56, -0.41, -0.28):
                    candidates.append((dx_s, dy_s, ez * dx_s, 1.0, 1.0, ss))

        # 2) All-court & over-defender 18.6 m/s topspin corner/seam lasers
        dx_d = max(2.0, 13.8 - bx)
        elevs_d = (-0.23, -0.15, -0.08, -0.01, 0.07, 0.16, 0.27) if bz >= 2.55 else (-0.08, 0.01, 0.10, 0.20, 0.32, 0.44)
        for ty in (0.28, 0.95, 2.45, 4.00, 5.55, 7.05, 7.72):
            dy_d = (ty - by) - 0.20 * wy
            ss = -0.82 if ty < 2.0 else (0.82 if ty > 6.0 else 0.0)
            for ez in elevs_d:
                candidates.append((dx_d, dy_d, ez * dx_d, 1.0, 1.0, ss))
            if ty in (0.95, 2.45, 5.55, 7.05):
                for ez in (-0.08, 0.07):
                    candidates.append((dx_d, dy_d, ez * dx_d, 0.80, 1.0, ss))

        # 3) Short off-speed drops against deep-camping defenders
        dx_tip = max(1.3, 9.2 - bx)
        for ty in (0.60, 4.00, 7.40):
            dy_tip = (ty - by) - 0.18 * wy
            for ez in (0.04, 0.22):
                candidates.append((dx_tip, dy_tip, ez * dx_tip, 0.46, 0.95, 0.0))

        best_score = -1e9
        best_params: Optional[Tuple[float, float, float, float, float, float]] = None

        for ax0, ay0, az0, pwr, st0, ss0 in candidates:
            mag0 = math.sqrt(ax0 * ax0 + ay0 * ay0 + az0 * az0)
            ux, uy, uz = ax0 / mag0, ay0 / mag0, az0 / mag0
            ax, ay, az = ux, uy, uz
            if ax < 0.12:
                ax = 0.5
            spd = min(BALL_MAX_SPEED, base_full * pwr)

            if not zero_scatter and dist3 > 1e-4:
                # Verify unperturbed shot ALSO lands safely inside court
                mag_p = math.sqrt(ax * ax + ay * ay + az * az)
                cl_p, _, lx_p, ly_p, _ = _rollout_shot(
                    bx, by, bz, (ax / mag_p) * spd, (ay / mag_p) * spd, (az / mag_p) * spd,
                    st0 * tim_mult, ss0 * tim_mult, wx, wy, max_steps=105
                )
                if not cl_p or not (NET_X + 0.30 <= lx_p <= COURT_X - 0.35 and 0.35 <= ly_p <= COURT_Y - 0.35):
                    continue
                eff_imp = max(imperf, 0.03)
                ax = ax * (1.0 - eff_imp) + (dx_b / dist3) * eff_imp
                ay = ay * (1.0 - eff_imp) + (dy_b / dist3) * eff_imp
                az = az * (1.0 - eff_imp) + (dz_b / dist3) * eff_imp

            mag = math.sqrt(ax * ax + ay * ay + az * az)
            nx, ny, nz = ax / mag, ay / mag, az / mag
            clean, lt, lx, ly, samples = _rollout_shot(
                bx, by, bz, nx * spd, ny * spd, nz * spd,
                st0 * tim_mult, ss0 * tim_mult, wx, wy, max_steps=105
            )
            if not clean or not (min_lx <= lx <= max_lx and min_ly <= ly <= max_ly):
                continue

            # Compute exact minimum opponent intercept time margin over ENTIRE opponent-side flight!
            min_margin = 9.0
            for t_s, sx, sy, sz in samples:
                for op, o_on_g, o_rec, o_bnk, o_spd, o_dive, t_land, oz, ovz in opp_info:
                    h_rem = _foot_dist_after_t(op, sx, sy, t_s, min_x=opp_MIN_X, max_x=opp_MAX_X)
                    # A) Currently airborne opponent (net block or jump intercept)
                    if (not o_on_g) and t_s <= t_land + 0.04:
                        pz_t = max(0.0, oz + ovz * t_s - 0.5 * GRAVITY_PLAYER * t_s * t_s)
                        reach_r = (BLOCK_REACH + 0.16) if sx < 9.65 else (SPIKE_REACH + 0.06)
                        dz_a = abs(sz - (pz_t + 0.74))
                        if dz_a < reach_r:
                            hr_a = math.sqrt(reach_r * reach_r - dz_a * dz_a)
                            m_a = (h_rem - hr_a) / o_spd
                            if m_a < min_margin:
                                min_margin = m_a
                        continue

                    # B) Ground standing / running reach (sz <= 2.15m)
                    if sz <= 2.15:
                        dz_g = abs(sz - 0.74)
                        hr_g = math.sqrt(max(0.0, 1.41 * 1.41 - dz_g * dz_g))
                        m_g = (h_rem - hr_g) / o_spd
                        if m_g < min_margin:
                            min_margin = m_g

                    # C) Sand-dive reach (sz <= 1.84m)
                    if sz <= 1.84 and o_dive:
                        dive_gain = min(1.05, 3.25 * min(t_s, 0.32))
                        m_d = (h_rem - (1.08 + dive_gain)) / 7.8
                        if m_d < min_margin:
                            min_margin = m_d

                    # D) Jump-block / Mid-court Jump-Dig reach (2.15 < sz <= 3.78m)
                    if 2.15 < sz <= 3.78 and (not o_rec):
                        t_rise = max(0.0, (sz - 2.12) / 7.1) + t_land + (0.28 if o_bnk else 0.0)
                        if t_s >= t_rise - 0.04:
                            reach_j = (BLOCK_REACH + 0.12) if sx < 9.55 else 0.95
                            m_j = max(0.0, h_rem - reach_j) / o_spd + max(0.0, t_rise - t_s)
                            if m_j < min_margin:
                                min_margin = m_j

                if min_margin < -0.30:
                    break

            kill_bonus = 4.2 if min_margin > 0.14 else (2.3 if min_margin > 0.04 else 0.0)
            edge_dist = min(lx - NET_X, COURT_X - lx, ly, COURT_Y - ly)
            safety_pen = 0.0 if edge_dist > 0.52 else (0.52 - edge_dist) * (0.45 if zero_scatter else 1.15)
            score = min_margin * 5.6 + kill_bonus - lt * 2.30 - safety_pen
            if score > best_score:
                best_score = score
                best_params = (ux, uy, uz, pwr, st0, ss0)

        if best_params is not None:
            return best_params

        # Ultra-safe center topspin fallback verified by exact rollout
        dx_f = max(2.0, 11.8 - bx)
        dy_f = (4.0 - by) - 0.24 * wy
        for ez_f in (0.08, 0.20, 0.34, -0.05):
            mag_f = math.sqrt(dx_f * dx_f + dy_f * dy_f + (ez_f * dx_f) ** 2)
            ux, uy, uz = dx_f / mag_f, dy_f / mag_f, (ez_f * dx_f) / mag_f
            spd_f = min(BALL_MAX_SPEED, base_full * 0.54)
            cl_f, _, lx_f, ly_f, _ = _rollout_shot(
                bx, by, bz, ux * spd_f, uy * spd_f, uz * spd_f, 0.95 * tim_mult, 0.0, wx, wy, max_steps=110
            )
            if cl_f and (NET_X + 0.4 <= lx_f <= COURT_X - 0.4 and 0.4 <= ly_f <= COURT_Y - 0.4):
                return (ux, uy, uz, 0.54, 0.95, 0.0)

        return (dx_f, dy_f, 0.22 * dx_f, 0.50, 0.95, 0.0)

    # ------------------------------------------------------------------
    # Newton-Refined Wind-Compensated High Set & Offensive Corner Set
    # ------------------------------------------------------------------
    def _solve_set_to_point(
        self,
        bx: float, by: float, bz: float,
        tx: float, ty: float, tz: float,
        wx: float, wy: float,
        over_net: bool = False,
    ) -> Tuple[float, float, float, float]:
        """Compute exact wind-compensated (aim_x, aim_y, aim_z, power) for `action='set'`."""
        vz_def = 8.8 if not over_net else 7.2
        t_def = 1.25 if not over_net else 1.15
        vx_def = clamp((tx - bx - 0.48 * wx * t_def * t_def) / (0.94 * t_def), -5.0, 8.2)
        vy_def = clamp((ty - by - 0.48 * wy * t_def * t_def) / (0.94 * t_def), -5.0, 5.0)
        spd_def = math.sqrt(vx_def * vx_def + vy_def * vy_def + vz_def * vz_def)
        best_cmd = (vx_def / vz_def, vy_def / vz_def, 1.0, clamp((spd_def - 6.2) / 5.2, 0.35, 1.0))
        best_cost = 1e9

        vz_choices = (8.0, 8.6, 9.2, 9.8, 10.4) if not over_net else (6.3, 7.2, 8.2, 9.1)
        for vz0 in vz_choices:
            disc = vz0 * vz0 - 2.0 * GRAVITY_BALL * (tz - bz)
            if disc <= 0.20:
                continue
            t_est = (vz0 + math.sqrt(disc)) / GRAVITY_BALL
            if t_est < 0.40:
                continue

            vx0 = (tx - bx - 0.48 * wx * t_est * t_est) / (0.94 * t_est)
            vy0 = (ty - by - 0.48 * wy * t_est * t_est) / (0.94 * t_est)
            steps_t = max(1, int(round(t_est / SIM_DT)))
            vz_a = vz0

            for corr in range(2):
                spd = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz_a * vz_a)
                if spd < 8.03:
                    rem2 = 8.04 * 8.04 - vx0 * vx0 - vy0 * vy0
                    if rem2 <= 36.0:
                        break
                    vz_a = math.sqrt(rem2)
                    spd = 8.04
                if spd > 11.38:
                    sc = 11.38 / spd
                    vx0 *= sc
                    vy0 *= sc
                    vz_a *= sc
                    spd = 11.38
                    if vz_a < 6.02:
                        break

                x, y, z = bx, by, bz
                vx, vy, vz = vx0, vy0, vz_a
                st, ss = 0.0, 0.0
                hit_early = False
                hit_any_net = False
                pt_err = 1e9
                x_at, y_at = x, y

                for i in range(1, 155):
                    prev_x = x
                    x, y, z, vx, vy, vz, st, ss, hit_net = step_ball_3d(
                        x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT
                    )
                    if i == steps_t:
                        x_at, y_at = x, y
                    if not over_net:
                        if vz < 0.0 and abs(z - tz) < 0.30 and 3.8 <= x <= 7.55 and 0.45 <= y <= COURT_Y - 0.45:
                            if not hit_any_net:
                                d_err = math.hypot(x - tx, y - ty) + abs(z - tz) * 0.45
                                if d_err < pt_err:
                                    pt_err = d_err
                        if hit_net:
                            hit_any_net = True
                            if vz >= 0.0 or z > tz - 0.15:
                                hit_early = True
                                break
                    else:
                        if hit_net or ((prev_x <= NET_X <= x or abs(x - NET_X) <= 0.22) and z < SAFE_SET_NET_Z):
                            hit_early = True
                            break
                        if z <= BALL_R:
                            if (NET_X + 0.55 <= x <= COURT_X - 0.55) and (0.55 <= y <= COURT_Y - 0.55):
                                pt_err = math.hypot(x - tx, y - ty)
                            else:
                                hit_early = True
                            break
                    if z <= BALL_R:
                        break

                if hit_early:
                    break
                if corr == 0:
                    vx0 += (tx - x_at) / max(0.35, t_est)
                    vy0 += (ty - y_at) / max(0.35, t_est)
                    continue

                if pt_err < 1e8:
                    after_pen = 0.0
                    if not over_net:
                        if hit_any_net:
                            after_pen = 0.45
                        elif not ((0.30 <= x <= 7.80 or 8.22 <= x <= 15.6) and 0.35 <= y <= COURT_Y - 0.35):
                            after_pen = 0.65
                    cost = pt_err + after_pen
                    if cost < best_cost:
                        best_cost = cost
                        pwr = clamp((spd - 6.2) / 5.2, 0.35, 1.0)
                        best_cmd = (vx0 / vz_a, vy0 / vz_a, 1.0, pwr)

        return best_cmd

    def _solve_offensive_over_net_set(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
    ) -> Tuple[float, float, float, float]:
        """On 3rd touch when unable to jump-spike, place an exact wind-compensated set into opponent's open corner."""
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        opp_MIN_X = NET_X + NET_HALF_THICK + PLAYER_R
        opp_MAX_X = COURT_X + 2.4 - PLAYER_R
        targets = (
            (14.9, 0.75), (14.9, 7.25), (14.8, 4.00),
            (9.1, 0.75), (9.1, 7.25), (12.2, 0.85), (12.2, 7.15),
        )
        best_score = -1e9
        best_cmd = self._solve_set_to_point(bx, by, bz, 12.4, 4.0, BALL_R, wx, wy, over_net=True)

        for tx, ty in targets:
            ax, ay, az, pwr = self._solve_set_to_point(bx, by, bz, tx, ty, BALL_R, wx, wy, over_net=True)
            mag = math.sqrt(ax * ax + ay * ay + max(0.35, az) ** 2)
            spd = clamp(6.2 + pwr * 5.2, 6.5, 11.4)
            vx0 = (ax / mag) * spd
            vy0 = (ay / mag) * spd
            vz0 = max(6.0, (max(0.35, az) / mag) * spd)
            clean, lt, lx, ly, _ = _rollout_shot(
                bx, by, bz, vx0, vy0, vz0, 0.0, 0.0, wx, wy, net_clear_z=SAFE_SET_NET_Z, max_steps=140
            )
            if not clean or not (NET_X + 0.50 <= lx <= COURT_X - 0.55 and 0.55 <= ly <= COURT_Y - 0.55):
                continue
            rem0 = _foot_dist_after_t(opps[0], lx, ly, max(0.05, lt - 0.05), min_x=opp_MIN_X, max_x=opp_MAX_X)
            rem1 = _foot_dist_after_t(opps[1], lx, ly, max(0.05, lt - 0.05), min_x=opp_MIN_X, max_x=opp_MAX_X)
            score = min(rem0, rem1) * 1.8 - lt * 0.55
            if score > best_score:
                best_score = score
                best_cmd = (ax, ay, az, pwr)
        return best_cmd

    # ------------------------------------------------------------------
    # Path-Aware Tangential Anti-Bonk Steering & Zero-Scatter Apex Gate
    # ------------------------------------------------------------------
    @staticmethod
    def _steer_to(
        me: Dict[str, Any],
        tx: float, ty: float,
        urgent: bool = True,
        avoid_pt: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float]:
        """Compute (move_x, move_y) with braking, stamina-regen cruising, and tangential collision avoidance."""
        tx = clamp(tx, MIN_MY_X, MAX_MY_X)
        ty = clamp(ty, MIN_MY_Y, MAX_MY_Y)

        if avoid_pt is not None:
            ax, ay, ar = avoid_pt
            rx, ry = tx - ax, ty - ay
            rd = math.hypot(rx, ry)
            if rd < ar:
                if rd < 1e-4:
                    rx, ry = me["x"] - ax, me["y"] - ay
                    rd = math.hypot(rx, ry)
                if rd < 1e-4:
                    rx, ry, rd = -1.0, (1.0 if me["y"] >= 4.0 else -1.0), 1.414
                tx = clamp(ax + (rx / rd) * ar, MIN_MY_X, MAX_MY_X)
                ty = clamp(ay + (ry / rd) * ar, MIN_MY_Y, MAX_MY_Y)

        dx = tx - (me["x"] + me["vx"] * 0.085)
        dy = ty - (me["y"] + me["vy"] * 0.085)
        raw_d = math.hypot(tx - me["x"], ty - me["y"])
        d = math.hypot(dx, dy)
        if d < 1e-4 or raw_d < 0.035:
            if avoid_pt is not None:
                ax, ay, ar = avoid_pt
                md = math.hypot(me["x"] - ax, me["y"] - ay)
                if md < ar * 0.90 and md > 1e-4:
                    return ((me["x"] - ax) / md) * 0.80, ((me["y"] - ay) / md) * 0.80
            return 0.0, 0.0

        ux, uy = dx / d, dy / d

        if avoid_pt is not None:
            ax, ay, ar = avoid_pt
            to_ax, to_ay = ax - me["x"], ay - me["y"]
            cur_md = math.hypot(to_ax, to_ay)
            proj = to_ax * ux + to_ay * uy
            if cur_md < ar + 0.75 and (proj > -0.25 or cur_md < ar * 0.94):
                c_proj = clamp(proj, 0.0, raw_d)
                perp_x = me["x"] + ux * c_proj - ax
                perp_y = me["y"] + uy * c_proj - ay
                perp_d = math.hypot(perp_x, perp_y)
                if perp_d < ar:
                    if perp_d < 1e-3:
                        perp_x, perp_y = -uy, ux
                        if (me["y"] + perp_y - 4.0) ** 2 > (me["y"] - perp_y - 4.0) ** 2:
                            perp_x, perp_y = -perp_x, -perp_y
                        perp_d = 1.0
                    push = (ar - perp_d) / ar
                    ux = ux + (perp_x / perp_d) * (1.45 * push + 0.40)
                    uy = uy + (perp_y / perp_d) * (1.45 * push + 0.40)
                    um = math.hypot(ux, uy)
                    if um > 1e-4:
                        ux, uy = ux / um, uy / um

        if urgent:
            mag = min(1.0, d * 3.6)
        else:
            mag = min(0.68 if raw_d < 2.8 else 0.90, d * 2.3)
        return ux * mag, uy * mag

    @staticmethod
    def _should_hold_spike_for_apex(
        me: Dict[str, Any],
        b: Dict[str, Any],
        mx: float, my: float,
        wx: float, wy: float,
    ) -> bool:
        """If rising with nonzero scatter (z < 1.04 or vz > 2.15), hold 1 step if next step hits cleanly near apex."""
        if me["z"] >= 1.05 and me["vz"] <= 2.10:
            return False
        if me["vz"] <= 0.15:
            return False

        px, py, pz = me["x"], me["y"], me["z"]
        pvx, pvy, pvz = me["vx"], me["vy"], me["vz"]
        bx, by, bz = b["x"], b["y"], b["z"]
        bvx, bvy, bvz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]
        max_spd = MOVE_SPEED * (0.70 + 0.30 * me["stamina"] / STAMINA_MAX)

        for _ in range(DECISION_SUBSTEPS):
            tvx, tvy = mx * max_spd, my * max_spd
            dvx, dvy = tvx - pvx, tvy - pvy
            dvm = math.hypot(dvx, dvy)
            max_dv = MOVE_ACCEL * SIM_DT
            if dvm > max_dv:
                dvx *= max_dv / dvm
                dvy *= max_dv / dvm
            pvx += dvx
            pvy += dvy
            pvz -= GRAVITY_PLAYER * SIM_DT
            px += pvx * SIM_DT
            py += pvy * SIM_DT
            pz = max(0.0, pz + pvz * SIM_DT)
            if px > MAX_MY_X:
                px, pvx = MAX_MY_X, min(0.0, pvx)
            elif px < MIN_MY_X:
                px, pvx = MIN_MY_X, max(0.0, pvx)
            py = clamp(py, MIN_MY_Y, MAX_MY_Y)

            bx, by, bz, bvx, bvy, bvz, bst, bss, hit_net = step_ball_3d(
                bx, by, bz, bvx, bvy, bvz, bst, bss, wx, wy, SIM_DT
            )
            if hit_net or bx >= NET_X - 0.04:
                return False
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
            if d3 <= NATURAL_HIT_R + 0.05:
                return False

        d3_end = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
        return (pz >= 0.85) and (px < MAX_MY_X - 0.01) and (d3_end <= SPIKE_REACH - 0.12)

    # ------------------------------------------------------------------
    # Main Decision Loop
    # ------------------------------------------------------------------
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        slot = int(state["slot"])
        step_num = int(state.get("step", 0))
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        can_touch = bool(state["can_touch"])
        raw_tmsg = int(state.get("teammate_msg", 0))
        mate_intent, mate_ty = decode_msg(raw_tmsg)

        if step_num >= 1 and mate_intent == 7:
            self._is_solo_partner = True

        def pack_msg(intent: int, ty_val: Optional[float]) -> int:
            return encode_msg(7 if step_num == 0 else intent, ty_val)

        if raw_tmsg != 0 or math.hypot(mate["vx"], mate["vy"]) > 0.15 or not mate.get("on_ground", True):
            self._dead_mate_steps = 0
        elif step_num >= 1:
            self._dead_mate_steps += 1
        mate_is_dead = self._dead_mate_steps >= 2

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"],
            b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"],
            wx, wy, 240,
        )
        if traj:
            land_t, land_x, land_y, land_z, _, _, _ = traj[-1]
        else:
            land_t, land_x, land_y, land_z = 0.0, b["x"], b["y"], b["z"]

        lx, ly, lt = land_x, land_y, land_t
        for t, x, y, z, _, _, vz in traj:
            if z <= 1.20 and vz <= 0.0:
                lx, ly, lt = x, y, t
                break

        mate_future_pt = (mate["x"] + mate["vx"] * 0.18, mate["y"] + mate["vy"] * 0.18, 1.65)
        mate_pred_y = clamp(mate["y"] + mate["vy"] * 0.20, 0.5, 7.5)
        mate_dist_now = math.hypot(me["x"] - mate["x"], me["y"] - mate["y"])

        # ------------------------------------------------------------------
        # RULE 0: Forbidden Touch -> Active 3D Evasion & Combo Run-Up Staging
        # ------------------------------------------------------------------
        three_touches_done = (b["last_touch_team"] == 0 and b["touches_on_side"] >= 3)
        if (not can_touch) or three_touches_done:
            if b["touches_on_side"] == 1 and b["last_touch_team"] == 0:
                pref_y = 5.85 if ly < 4.0 else 2.15
                tx, ty = 5.10, pref_y
            else:
                my_low = (mate_pred_y >= 4.0) if abs(mate_pred_y - 4.0) > 0.40 else (slot == 0)
                tx, ty = 4.10, (2.05 if my_low else 5.95)

            urgent_dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.72:
                    break
                if z < me["z"] + 2.85:
                    hd = math.hypot(x - me["x"], y - me["y"])
                    if hd < 2.08:
                        urgent_dodge = True
                        away_x = me["x"] - x
                        away_y = me["y"] - y
                        ad = math.hypot(away_x, away_y)
                        if ad < 1e-3:
                            away_x, away_y, ad = -1.0, (1.0 if me["y"] >= 4.0 else -1.0), 1.414
                        tx = clamp(x + (away_x / ad) * 2.45, 0.35, MAX_MY_X)
                        ty = clamp(y + (away_y / ad) * 2.45, 0.35, COURT_Y - 0.35)
                        break

            mx, my = self._steer_to(me, tx, ty, urgent=urgent_dodge, avoid_pt=mate_future_pt)
            out_intent = 5 if (me["diving"] or me["recovering"]) else 2
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": pack_msg(out_intent, ty),
            }

        # ------------------------------------------------------------------
        # RULE 1: Let Guaranteed Opponent Out-Balls Land Out!
        # ------------------------------------------------------------------
        near_net_tape = any(abs(x - NET_X) < 0.52 and z < NET_H + BALL_R + 0.08 for _, x, _, z, _, _, _ in traj[:45])
        opp_guaranteed_out = (
            b["last_touch_team"] == 1
            and not near_net_tape
            and land_z <= BALL_R + 0.02
            and not (-0.10 <= land_x <= COURT_X + 0.10 and -0.10 <= land_y <= COURT_Y + 0.10)
        )
        if opp_guaranteed_out:
            my_low = (mate_pred_y >= 4.0) if abs(mate_pred_y - 4.0) > 0.40 else (slot == 0)
            tx, ty = 4.15, (2.05 if my_low else 5.95)
            urgent_dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.72:
                    break
                if z < 2.90 and math.hypot(x - me["x"], y - me["y"]) < 1.95:
                    urgent_dodge = True
                    dy_sign = 1.0 if me["y"] >= y else -1.0
                    tx = clamp(me["x"] - 1.7, 0.4, 6.6)
                    ty = clamp(y + dy_sign * 2.35, 0.45, 7.55)
                    break
            mx, my = self._steer_to(me, tx, ty, urgent=urgent_dodge, avoid_pt=mate_future_pt)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": pack_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 2: Pure Stuff-Block & Mid-Air Anti-Tool Evasion
        # ------------------------------------------------------------------
        if abs(me["x"] - mate["x"]) > 0.75:
            am_front_role = me["x"] > mate["x"]
        else:
            am_front_role = (slot == 1)

        if b["last_touch_team"] == 1 and (not b["on_my_side"] or b["x"] > 6.85):
            blk_hit: Optional[Tuple[float, float, float, float]] = None
            for t, x, y, z, vx, _, _ in traj:
                if t > 0.42:
                    break
                if 7.20 <= x <= 8.45 and vx < -1.8 and 1.62 <= z <= 3.58:
                    if -0.05 <= land_x <= NET_X + 0.10 and -0.05 <= land_y <= COURT_Y + 0.05:
                        blk_hit = (t, x, y, z)
                    break

            if blk_hit is not None and not me["recovering"] and not me["bonked"]:
                bt, _, by_n, _ = blk_hit
                lat_now = abs(by_n - me["y"])
                if not me["on_ground"] and abs(me["x"] - NET_X) < 1.65:
                    can_close_to_stuff = lat_now <= (0.45 + MOVE_SPEED * bt * 0.75)
                    if can_close_to_stuff:
                        mx, my = self._steer_to(me, MAX_MY_X - 0.02, by_n, urgent=True)
                        act_b = "block" if (me["z"] > 0.38 and abs(b["y"] - me["y"]) <= 0.46) else "none"
                    else:
                        away_y = clamp(me["y"] + (1.9 if me["y"] >= by_n else -1.9), 0.5, COURT_Y - 0.5)
                        mx, my = self._steer_to(me, me["x"] - 0.9, away_y, urgent=True)
                        act_b = "none"
                    return {
                        "move_x": mx, "move_y": my, "jump": False, "action": act_b,
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": pack_msg(4, by_n),
                    }
                elif (
                    am_front_role
                    and mate_intent != 4
                    and me["on_ground"]
                    and lat_now < 1.55
                    and me["x"] > 5.0
                    and mate_dist_now > 1.45
                ):
                    tx_b = MAX_MY_X - 0.02
                    ty_b = clamp(by_n, 0.65, COURT_Y - 0.65)
                    mx, my = self._steer_to(me, tx_b, ty_b, urgent=True, avoid_pt=mate_future_pt)
                    pred_my_y = clamp(me["y"] + me["vy"] * bt, MIN_MY_Y, MAX_MY_Y)
                    y_aligned = abs(by_n - pred_my_y) <= 0.38 and lat_now <= 0.42
                    do_jump = (
                        me["stamina"] >= 18.0
                        and abs(me["x"] - tx_b) < 0.50
                        and y_aligned
                        and 0.04 <= bt <= 0.30
                    )
                    return {
                        "move_x": mx, "move_y": my, "jump": do_jump, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": pack_msg(4, ty_b),
                    }

        ball_playable_on_our_side = (
            lx < 8.08
            or (b["on_my_side"] and b["last_touch_team"] != 0)
            or (
                b["on_my_side"]
                and b["last_touch_team"] == 0
                and b["touches_on_side"] <= 2
                and (
                    not (NET_X + 0.35 <= land_x <= COURT_X - 0.35 and 0.35 <= land_y <= COURT_Y - 0.35)
                    or any(x < 7.82 and 1.95 <= z <= 3.85 and t >= 0.06 for t, x, _, z, _, _, _ in traj[:55])
                )
            )
        )

        # ------------------------------------------------------------------
        # Split Mid-Court Opposite-Y Defense (Prevents Over-Head Corner Kills!)
        # ------------------------------------------------------------------
        if not ball_playable_on_our_side:
            opp_hit_x, opp_hit_y, opp_hit_z = b["x"], b["y"], b["z"]
            for t, x, y, z, _, _, vz in traj:
                if x >= NET_X and z <= 3.75 and (vz <= 1.6 or t > 0.18):
                    if any(math.hypot(op["x"] - x, op["y"] - y) <= 2.4 + 4.8 * t for op in state["opponents"]):
                        opp_hit_x, opp_hit_y, opp_hit_z = x, y, z
                        break

            tight_net_threat = (opp_hit_x < 8.62 and 1.80 <= opp_hit_z <= 3.12 and me["x"] > 5.8)
            if mate_is_dead:
                tx = clamp(3.90 + wx * 0.22, 2.8, 4.7)
                ty = clamp(4.0 + (opp_hit_y - 4.0) * 0.25 + wy * 0.22, 2.2, 5.8)
            elif not self._is_solo_partner and (mate["x"] > 5.35 or mate_intent == 4):
                # Teammate holds net front: anchor deep cross-court corner Libero!
                tx = clamp(2.80 + wx * 0.24, 1.95, 3.60)
                opp_side_y = 5.80 if mate_pred_y < 4.0 else 2.20
                ty = clamp(opp_side_y + (opp_hit_y - 4.0) * 0.10 + wy * 0.22, 1.45, 6.55)
            elif tight_net_threat and am_front_role and mate_intent != 4 and abs(me["y"] - opp_hit_y) <= 2.10:
                tx = 6.92
                ty = clamp(opp_hit_y, 1.20, 6.80)
            else:
                if mate_intent == 4 and mate_ty is not None:
                    my_half_low = (mate_ty >= 4.0)
                    tx = clamp(3.35 + wx * 0.22, 2.5, 4.15)
                else:
                    if abs(mate_pred_y - 4.0) > 0.40:
                        my_half_low = (mate_pred_y >= 4.0)
                    else:
                        my_half_low = (slot == 0)
                    tx = clamp(3.98 + wx * 0.22, 3.25, 4.55)
                base_y = 2.05 if my_half_low else 5.95
                ty = clamp(base_y + (opp_hit_y - 4.0) * 0.15 + wy * 0.20, 1.35, 6.65)

            mx, my = self._steer_to(me, tx, ty, urgent=False, avoid_pt=mate_future_pt)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": pack_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 3: Receiver Ownership (Zero-Bonk Sync with Team & Solo Partner)
        # ------------------------------------------------------------------
        mate_can = not (
            b["last_touch_team"] == 0
            and b["last_touch_slot"] == mate["slot"]
            and not b["last_touch_was_block"]
        )

        clamped_lx = clamp(lx, 0.0, COURT_X)
        clamped_ly = clamp(ly, 0.0, COURT_Y)

        if (not mate_can) or mate_is_dead:
            i_am_receiver = True
        elif self._is_solo_partner:
            eta_me = _kinematic_eta(me, clamped_lx, clamped_ly)
            eta_mate = _kinematic_eta(mate, clamped_lx, clamped_ly)
            if abs(eta_me - eta_mate) <= 0.065:
                # On ties, slot 1 sets Touch 1 so slot 0 (Primary Ace) blasts the +22% Combo Spike!
                i_am_receiver = (slot == 1)
            else:
                i_am_receiver = (eta_me < eta_mate)
        else:
            # Exact Euclidean match with claude_haiku + emergency unreachability rescue
            d_me = math.hypot(clamped_lx - me["x"], clamped_ly - me["y"])
            d_mate = math.hypot(clamped_lx - mate["x"], clamped_ly - mate["y"])
            if abs(d_me - d_mate) <= 0.25:
                i_am_receiver = (slot == 0)
            else:
                i_am_receiver = (d_me < d_mate)
            if not i_am_receiver:
                air_pen = 0.38 if ((not mate["on_ground"]) and mate["x"] > 5.8 and clamped_lx < 5.7) else 0.0
                if _foot_dist_after_t(mate, clamped_lx, clamped_ly, max(0.04, land_t - air_pen)) > 1.30:
                    i_am_receiver = True

        # ------------------------------------------------------------------
        # RULE 4: Off-Ball Spiker -> Stage at x~5.15m for Full-Momentum Run-Up!
        # ------------------------------------------------------------------
        if not i_am_receiver:
            if mate_intent == 3 and mate_ty is not None:
                ty = clamp(mate_ty, 1.15, 6.85)
                tx = 5.15
            else:
                if abs(me["y"] - ly) < 2.25:
                    ty = 5.95 if ly < 4.0 else 2.05
                else:
                    ty = clamp(me["y"], 1.35, 6.65)
                tx = 5.15 if b["touches_on_side"] <= 1 else 3.85

            avoid_target = mate_future_pt
            if math.hypot(me["x"] - lx, me["y"] - ly) < math.hypot(me["x"] - mate["x"], me["y"] - mate["y"]):
                avoid_target = (lx, ly, 1.98)
            mx, my = self._steer_to(me, tx, ty, urgent=False, avoid_pt=avoid_target)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.85, "spin_top": 0.5, "spin_side": 0.0,
                "msg": pack_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 5: Active Receiver — Apex Sprint-Spike / High Set / Jump-Dig / Dive
        # ------------------------------------------------------------------
        touches_before = int(b["touches_on_side"]) if b["last_touch_team"] == 0 else 0
        is_serve_toss = (b["last_touch_team"] == -1 and state.get("is_serving_team", False))

        vz_j_now = JUMP_VZ * (0.80 + 0.20 * (me["stamina"] / STAMINA_MAX))
        t_apex_now = vz_j_now / GRAVITY_PLAYER
        z_apex_now = 0.5 * vz_j_now * t_apex_now
        ideal_ball_z = z_apex_now + 1.90
        max_spike_z = z_apex_now + 2.04

        allow_touch0_overpass_kill = (
            touches_before == 0
            and not is_serve_toss
            and b["last_touch_team"] == 1
            and lx > 6.35
            and (not me["on_ground"] or all(math.hypot(op["x"] - 9.2, op["y"] - ly) > 2.9 for op in state["opponents"]))
        )

        spike_pt: Optional[Tuple[float, float, float, float]] = None
        if mate_is_dead or touches_before >= 1 or allow_touch0_overpass_kill:
            min_sx = 1.4 if mate_is_dead else (3.8 if touches_before == 1 else (6.3 if touches_before == 0 else 1.6))
            best_sp_score = -1e9
            for t, x, y, z, _, _, vz in traj:
                if x < min_sx or x > 7.88 or y < MIN_MY_Y - 0.3 or y > MAX_MY_Y + 0.3:
                    continue
                if 2.04 <= z <= max_spike_z and (vz <= 1.25 or (touches_before == 2 and t < 0.28)):
                    if me["on_ground"]:
                        if me["recovering"] or me["bonked"] or me["stamina"] < 14.0:
                            continue
                        rem_d = _foot_dist_after_t(me, min(x, MAX_MY_X - 0.04), y, t)
                        dz_ap = abs(z - (z_apex_now + 0.74))
                        h_lim = math.sqrt(max(0.16, (SPIKE_REACH - 0.10) ** 2 - min(1.24, dz_ap) ** 2))
                        if t >= 0.17 and rem_d <= h_lim and math.hypot(x - min(x, MAX_MY_X - 0.04), 0.0) <= h_lim:
                            sc = (
                                -abs(z - ideal_ball_z) * 1.35
                                + x * 0.42
                                - (0.45 if vz > 0.25 else 0.0)
                                - t * 0.18
                            )
                            if sc > best_sp_score:
                                best_sp_score = sc
                                spike_pt = (t, x, y, z)
                    else:
                        pz_t = me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t
                        if pz_t > 0.38:
                            rem_air = _foot_dist_after_t(me, x, y, t)
                            dz_air = abs(z - (pz_t + 0.74))
                            if math.hypot(rem_air, dz_air) <= SPIKE_REACH - 0.04:
                                sc = -math.hypot(rem_air, dz_air) - abs(me["vz"] - GRAVITY_PLAYER * t) * 0.16
                                if sc > best_sp_score:
                                    best_sp_score = sc
                                    spike_pt = (t, x, y, z)

        # ---- Branch 5A: Execute / Timed Sprint-Approach Jump-Spike! ----
        if spike_pt is not None:
            st, sx, sy, sz = spike_pt
            contact_px = clamp(sx - 0.16, 0.75, MAX_MY_X - 0.06)
            target_sy = clamp(sy, MIN_MY_Y, MAX_MY_Y)

            if not me["on_ground"]:
                # Prevent hitting x=7.30 wall BEFORE contact (which clamps pvx to 0 and loses 26% spike speed!)
                t_rem = max(0.067, st)
                if me["x"] + me["vx"] * t_rem > MAX_MY_X - 0.015:
                    mx, my = self._steer_to(me, MAX_MY_X - 0.05, target_sy, urgent=True)
                else:
                    drive_x = min(MAX_MY_X, max(contact_px + 0.32, me["x"] + 0.35))
                    dx_a = drive_x - me["x"]
                    dy_a = target_sy - (me["y"] + me["vy"] * 0.065)
                    da = math.hypot(dx_a, dy_a)
                    mx, my = (dx_a / da, dy_a / da) if da > 1e-4 else (1.0, 0.0)

                hit_pred = self._predict_substep_contact(me, b, mx, my, wx, wy, reach=SPIKE_REACH)
                if hit_pred is not None:
                    _, h_bx, h_by, h_bz, h_px, h_py, h_pz, h_pvx, h_pvy, h_pvz = hit_pred
                    if h_pz > 0.38 and h_bx < NET_X + 0.05:
                        if self._should_hold_spike_for_apex(me, b, mx, my, wx, wy):
                            return {
                                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                                "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                                "msg": pack_msg(6, target_sy),
                            }
                        ax, ay, az, pwr, s_top, s_side = self._solve_best_spike(
                            state, h_bx, h_by, h_bz, h_px, h_py, h_pz, h_pvx, h_pvy, h_pvz
                        )
                        return {
                            "move_x": mx, "move_y": my, "jump": False, "action": "spike",
                            "aim_x": ax, "aim_y": ay, "aim_z": az,
                            "power": pwr, "spin_top": s_top, "spin_side": s_side,
                            "msg": pack_msg(6, target_sy),
                        }
                return {
                    "move_x": mx, "move_y": my, "jump": False, "action": "none",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                    "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                    "msg": pack_msg(6, target_sy),
                }

            # On ground: compute exact run-up launch timing so we reach contact_px AT st with vx ~ 6.1 m/s!
            max_spd_now = MOVE_SPEED * (0.70 + 0.30 * (me["stamina"] / STAMINA_MAX))
            t_acc_full = max_spd_now / MOVE_ACCEL
            d_acc_full = 0.5 * MOVE_ACCEL * t_acc_full * t_acc_full
            dist_run_x = max(0.0, contact_px - me["x"])
            if dist_run_x <= d_acc_full:
                t_run_need = math.sqrt(2.0 * dist_run_x / MOVE_ACCEL)
            else:
                t_run_need = t_acc_full + (dist_run_x - d_acc_full) / max_spd_now

            launch_window = max(t_apex_now + 0.045, t_run_need + 0.035)
            if st > launch_window:
                stage_x = clamp(contact_px - 1.98, 0.65, 5.35)
                mx, my = self._steer_to(
                    me, stage_x, target_sy, urgent=False,
                    avoid_pt=mate_future_pt if st > 0.65 else None,
                )
                do_jump = False
            else:
                run_through_x = clamp(contact_px + 0.35, 0.85, MAX_MY_X)
                dx_r = run_through_x - me["x"]
                dy_r = target_sy - (me["y"] + me["vy"] * 0.065)
                dr = math.hypot(dx_r, dy_r)
                mx, my = (dx_r / dr, dy_r / dr) if dr > 1e-4 else (1.0, 0.0)

                pz_st = max(0.0, vz_j_now * st - 0.5 * GRAVITY_PLAYER * st * st)
                pvz_st = vz_j_now - GRAVITY_PLAYER * st
                rem_h = _foot_dist_after_t(me, sx, sy, st)
                d3_st = math.hypot(rem_h, sz - (pz_st + 0.74))

                apex_jump = (
                    0.24 <= st <= 0.46
                    and pz_st >= 1.05
                    and abs(pvz_st) <= 2.18
                    and d3_st <= SPIKE_REACH - 0.14
                    and (mate_dist_now > 1.35 or touches_before == 2)
                )
                late_jump = (
                    touches_before == 2
                    and 0.15 <= st < 0.28
                    and pz_st >= 0.55
                    and d3_st <= SPIKE_REACH - 0.10
                )
                do_jump = apex_jump or late_jump

            return {
                "move_x": mx, "move_y": my, "jump": do_jump, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                "msg": pack_msg(6, target_sy),
            }

        # ---- Branch 5B: Ground Set -> Mid-Air Jump-Set Dig -> 60Hz Multi-Angle Sand-Dive ----
        best_centered: Optional[Tuple[float, float, float, float]] = None
        first_reachable: Optional[Tuple[float, float, float, float]] = None

        if me["on_ground"]:
            for t, x, y, z, _, _, vz in traj:
                if x > 7.92:
                    continue
                dz = z - 0.74
                if abs(dz) >= 1.33:
                    continue
                h_reach = math.sqrt(max(0.0, 1.34 * 1.34 - dz * dz))
                rem = _foot_dist_after_t(me, x, y, t)
                if rem <= h_reach - 0.05:
                    if first_reachable is None:
                        first_reachable = (x, y, z, t)
                    if vz <= 0.6 and rem <= 0.28 and 0.90 <= z <= 1.62:
                        best_centered = (x, y, z, t)
                        break

        chosen_pt = best_centered or first_reachable

        must_save = (
            (b["last_touch_team"] == 0)
            or (b["last_touch_team"] == -1)
            or (-0.12 <= land_x <= NET_X + 0.05 and -0.12 <= land_y <= COURT_Y + 0.12)
        )

        # Helper to build our target set action from contact position (h_bx, h_by, h_bz)
        def build_set_action(h_bx: float, h_by: float, h_bz: float, mx_s: float, my_s: float) -> Dict[str, Any]:
            if touches_before <= 1 and not mate_is_dead:
                if abs(mate["y"] - h_by) > 1.25:
                    s_ty = clamp(mate["y"], 1.45, 6.55)
                else:
                    s_ty = 2.00 if h_by >= 4.0 else 6.00
                if self._is_solo_partner:
                    s_tx = clamp(h_bx + 4.40, 6.55, 7.22)
                    s_tz = 3.68
                else:
                    s_tx = clamp(h_bx + 3.55, 6.08, 6.40)
                    s_tz = 2.66
                ax_s, ay_s, az_s, pwr_s = self._solve_set_to_point(
                    h_bx, h_by, h_bz, s_tx, s_ty, s_tz, wx, wy, over_net=False
                )
                return {
                    "move_x": mx_s, "move_y": my_s, "jump": False, "action": "set",
                    "aim_x": ax_s, "aim_y": ay_s, "aim_z": az_s,
                    "power": pwr_s, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": pack_msg(3, s_ty),
                }
            ax_o, ay_o, az_o, pwr_o = self._solve_offensive_over_net_set(state, h_bx, h_by, h_bz)
            return {
                "move_x": mx_s, "move_y": my_s, "jump": False, "action": "set",
                "aim_x": ax_o, "aim_y": ay_o, "aim_z": az_o,
                "power": pwr_o, "spin_top": 0.0, "spin_side": 0.0,
                "msg": pack_msg(1, h_by),
            }

        # Counter-Team_5 Mid-Air Jump-Set Laser Interception (catches high 18.6 m/s corner shots!)
        if chosen_pt is None and must_save and not me["recovering"] and not me["bonked"]:
            jdig_pt: Optional[Tuple[float, float, float, float]] = None
            if not me["on_ground"]:
                for t, x, y, z, _, _, _ in traj:
                    if t > 0.50 or x > 7.75:
                        continue
                    pz_t = max(0.0, me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t)
                    if math.hypot(_foot_dist_after_t(me, x, y, t), z - (pz_t + 0.74)) <= SPIKE_REACH - 0.04:
                        jdig_pt = (x, y, z, t)
                        break
                if jdig_pt is not None:
                    mx_j, my_j = self._steer_to(me, jdig_pt[0], jdig_pt[1], urgent=True)
                    hp_j = self._predict_substep_contact(me, b, mx_j, my_j, wx, wy, reach=SPIKE_REACH)
                    if hp_j is not None:
                        return build_set_action(hp_j[1], hp_j[2], hp_j[3], mx_j, my_j)
                    return {
                        "move_x": mx_j, "move_y": my_j, "jump": False, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 1.0,
                        "power": 0.75, "spin_top": 0.0, "spin_side": 0.0,
                        "msg": pack_msg(1, jdig_pt[1]),
                    }
            elif me["stamina"] >= 18.0 and mate_dist_now > 1.45:
                for t, x, y, z, _, _, _ in traj:
                    if t < 0.10 or t > 0.32 or x > 6.85 or z < 2.18 or z > 3.55:
                        continue
                    rem_jh = _foot_dist_after_t(me, x, y, t)
                    if rem_jh > 0.68:
                        continue
                    pz_t = max(0.0, vz_j_now * t - 0.5 * GRAVITY_PLAYER * t * t)
                    if math.hypot(rem_jh, z - (pz_t + 0.74)) <= SPIKE_REACH - 0.14:
                        jdig_pt = (x, y, z, t)
                        break
                if jdig_pt is not None:
                    mx_j, my_j = self._steer_to(me, jdig_pt[0], jdig_pt[1], urgent=True, avoid_pt=mate_future_pt)
                    return {
                        "move_x": mx_j, "move_y": my_j, "jump": True, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 1.0,
                        "power": 0.75, "spin_top": 0.0, "spin_side": 0.0,
                        "msg": pack_msg(1, jdig_pt[1]),
                    }

        # Multi-Angle 60Hz Sand-Dive Auto-Save
        if (
            chosen_pt is None
            and must_save
            and me["on_ground"]
            and not me["recovering"]
            and me["dive_cd"] <= 0.0
            and me["stamina"] >= 16.0
            and land_t <= 0.52
            and (touches_before < 2 or b["x"] > 6.3)
        ):
            dive_dir = _can_dive_save(me, traj)
            if dive_dir is not None:
                return {
                    "move_x": dive_dir[0], "move_y": dive_dir[1], "jump": False, "action": "dive",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.8,
                    "power": 0.85, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": pack_msg(5, land_y),
                }

        set_ix, set_iy, _, set_it = chosen_pt if chosen_pt is not None else (land_x, land_y, 0.8, land_t)
        avoid_mate_now = mate_future_pt if set_it > 0.34 else None
        mx, my = self._steer_to(me, set_ix, set_iy, urgent=True, avoid_pt=avoid_mate_now)

        hit_pred = (
            self._predict_substep_contact(me, b, mx, my, wx, wy, reach=SPIKE_REACH)
            if not me["recovering"]
            else None
        )
        if hit_pred is not None:
            return build_set_action(hit_pred[1], hit_pred[2], hit_pred[3], mx, my)

        if touches_before <= 1 and not mate_is_dead:
            s_ty = clamp(mate["y"], 1.45, 6.55) if abs(mate["y"] - set_iy) > 1.25 else (2.00 if set_iy >= 4.0 else 6.00)
            out_intent = 3 if set_it <= 0.32 else 1
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 6.8 - b["x"], "aim_y": s_ty - b["y"], "aim_z": 1.2,
                "power": 0.60, "spin_top": 0.0, "spin_side": 0.0,
                "msg": pack_msg(out_intent, s_ty if out_intent == 3 else set_iy),
            }

        return {
            "move_x": mx, "move_y": my, "jump": False, "action": "none",
            "aim_x": 12.5 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 1.0,
            "power": 0.85, "spin_top": 0.0, "spin_side": 0.0,
            "msg": pack_msg(1, set_iy),
        }
