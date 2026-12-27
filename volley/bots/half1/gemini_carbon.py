"""Team_7 (gemini_carbon) 3D 2v2 Cooperative Beach Volleyball Bot.

Key mechanics:
- Exact 60Hz wind + 3D Magnus trajectory prediction (`engine.sim`).
- Synced 8-bit `msg` protocol & deterministic receiver resolution with teammate `claude_haiku`.
- Adaptive high-point net-front sets + kinematic opponent-reach spike solver (`_foot_dist_after_t`)
  with exact substep (1..4) contact lookahead and 0.17m net-tape safety clearance.
- Olympic 2v2 Block-or-Peel defense, pure center-aligned 3D Stuff-Block (`|lat_off| <= 0.44m`),
  and mid-air tool-zone evasion.
- Exact 3D sphere horizontal reach + constant-acceleration kinematics & 0.95^k sand-dive solver.
- Ray-aware tangential anti-bonk steering, active 3D forbidden-touch evasion, and stamina-regen cruising.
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
SAFE_NET_CLEAR_Z = NET_H + BALL_R + 0.17      # 2.95m (17cm above net tape!)


def encode_msg(intent: int, target_y: Optional[float] = None) -> int:
    code = intent & 7
    if target_y is None:
        return code
    ybin = int(clamp(target_y * 2.0, 0.0, 15.0))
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
    max_steps: int = 115,
) -> Tuple[bool, float, float, float, List[Tuple[float, float, float, float]]]:
    """Simulate an over-net shot with strict net-tape clearance; returns (clean, land_t, land_x, land_y, net_samples)."""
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
        # Enforce 17cm clearance over net tape so minor rounding/substep deltas NEVER clip net!
        if (prev_x <= NET_X <= x or abs(x - NET_X) <= 0.26) and z < SAFE_NET_CLEAR_Z:
            return False, t, x, y, samples
        if 7.8 <= x <= 10.0:
            samples.append((t, x, y, z))
        if z <= BALL_R:
            return True, t, x, y, samples
        if vz < 0.0 and (x > COURT_X + 0.4 or x < -0.4 or y < -0.4 or y > COURT_Y + 0.4):
            return False, t, x, y, samples
    return False, max_steps * SIM_DT, x, y, samples


def _opp_reach_time(opp: Dict[str, Any], tx: float, ty: float) -> float:
    """Estimate minimum seconds for an opponent to reach (tx, ty) to dig."""
    ox, oy = opp["x"], opp["y"]
    pen = 0.0
    if opp.get("bonked"):
        pen += 0.30
    if opp.get("diving"):
        ox += opp["vx"] * 0.20
        oy += opp["vy"] * 0.20
        pen += 0.50
    elif opp.get("recovering"):
        pen += 0.34
    elif not opp.get("on_ground", True):
        vz = opp["vz"]
        t_land = max(0.0, (vz + math.sqrt(max(0.0, vz * vz + 2.0 * GRAVITY_PLAYER * opp["z"]))) / GRAVITY_PLAYER)
        ox += opp["vx"] * t_land * 0.78
        oy += opp["vy"] * t_land * 0.78
        pen += t_land * 0.65

    dx, dy = tx - ox, ty - oy
    dist = math.hypot(dx, dy)
    eff_dist = max(0.0, dist - 0.95)
    spd = MOVE_SPEED * (0.70 + 0.30 * (opp.get("stamina", 80.0) / STAMINA_MAX))
    if dist > 0.2:
        v_along = (opp["vx"] * dx + opp["vy"] * dy) / dist
        if v_along < 0:
            pen += min(0.24, -v_along / MOVE_ACCEL)
    return pen + eff_dist / max(3.5, spd)


def _foot_dist_after_t(me: Dict[str, Any], tx: float, ty: float, t: float) -> float:
    """Remaining horizontal distance to (tx, ty) after sprinting toward it for `t` seconds."""
    tx_c = clamp(tx, MIN_MY_X, MAX_MY_X)
    ty_c = clamp(ty, MIN_MY_Y, MAX_MY_Y)
    dx = tx_c - me["x"]
    dy = ty_c - me["y"]
    dist = math.hypot(dx, dy)
    if dist < 1e-4 or t <= 0.0:
        return math.hypot(tx - tx_c, ty - ty_c) + dist

    ux, uy = dx / dist, dy / dist
    v0 = me["vx"] * ux + me["vy"] * uy
    if me["recovering"]:
        max_spd = MOVE_SPEED * 0.36
        acc = 12.0
    else:
        max_spd = MOVE_SPEED * (0.70 + 0.30 * (me["stamina"] / STAMINA_MAX))
        acc = MOVE_ACCEL

    if v0 < max_spd:
        t_acc = min(t, (max_spd - v0) / acc)
        covered = v0 * t_acc + 0.5 * acc * t_acc * t_acc + max_spd * max(0.0, t - t_acc)
    else:
        covered = max_spd * t

    rem_clamped = max(0.0, dist - max(0.0, covered))
    wall_gap = math.hypot(tx - tx_c, ty - ty_c)
    return rem_clamped + wall_gap


def _can_dive_save(
    me: Dict[str, Any],
    traj: List[Tuple[float, float, float, float, float, float, float]],
) -> Optional[Tuple[float, float]]:
    """Simulate exact 60Hz dive kinematics (vx*=0.95) to check if diving right now saves the ball."""
    if not traj:
        return None
    max_sub = min(len(traj), int(round(DIVE_DURATION / SIM_DT)) + 4)
    aim_x, aim_y = traj[min(len(traj) - 1, 14)][1], traj[min(len(traj) - 1, 14)][2]
    for _, x, y, z, _, _, vz in traj[:max_sub]:
        if z <= 0.72 and vz <= 0.0:
            aim_x, aim_y = x, y
            break

    ddx, ddy = aim_x - me["x"], aim_y - me["y"]
    dd = math.hypot(ddx, ddy)
    if dd < 0.25:
        return None
    ux, uy = ddx / dd, ddy / dd

    px, py, pz = me["x"], me["y"], 0.0
    vx, vy, vz = ux * DIVE_SPEED, uy * DIVE_SPEED, DIVE_VZ
    rem_dive = DIVE_DURATION

    for i in range(max_sub):
        _, bx, by, bz, _, _, _ = traj[i]
        if rem_dive > 0.0:
            rem_dive = max(0.0, rem_dive - SIM_DT)
            vx *= 0.95
            vy *= 0.95
        vz -= GRAVITY_PLAYER * SIM_DT
        px = clamp(px + vx * SIM_DT, MIN_MY_X, MAX_MY_X)
        py = clamp(py + vy * SIM_DT, MIN_MY_Y, MAX_MY_Y)
        pz = max(0.0, pz + vz * SIM_DT)
        d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
        if rem_dive > 0.0 and d3 <= NATURAL_HIT_R - 0.05:
            return ux, uy
    return None


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self._dead_mate_steps = 0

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
            if d3 <= reach + 0.03:
                return sub, bx, by, bz, px, py, pz, pvx, pvy, pvz
        return None

    # ------------------------------------------------------------------
    # Exact Spike & Set Shot Solvers
    # ------------------------------------------------------------------
    def _solve_best_spike(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
        px: float, py: float, pz: float,
        pvx: float, pvy: float, pvz: float,
    ) -> Tuple[float, float, float, float, float, float]:
        """Search exact Magnus + wind trajectories at exact contact substep state."""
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
        esc_mult = float(state.get("rally_speed_mult", 1.0))

        dx_b = bx - px
        dy_b = by - py
        dz_b = bz - (pz + 0.74)
        dist3 = math.sqrt(dx_b * dx_b + dy_b * dy_b + dz_b * dz_b)

        blockers: List[Tuple[float, float, float]] = []
        for op in opps:
            if op["x"] < 10.2:
                bz_op = op["z"] + max(0.0, op["vz"]) * 0.16 + (1.10 if op["on_ground"] else 0.74)
                blockers.append((op["x"], op["y"] + op["vy"] * 0.14, min(2.65, bz_op)))

        best_score = -1e9
        best_params: Optional[Tuple[float, float, float, float, float, float]] = None

        margin_x = 0.72 + imperf * 1.35
        margin_y = 0.68 + imperf * 1.35
        min_lx = NET_X + 0.50
        max_lx = COURT_X - margin_x
        min_ly = margin_y
        max_ly = COURT_Y - margin_y

        candidates: List[Tuple[float, float, float, float, float, float]] = []
        for ref_x in (9.8, 12.6):
            dx_aim = max(1.6, ref_x - bx)
            if bx > 5.5 and bz > 2.40:
                elevs = (-0.42, -0.30, -0.19, -0.08, 0.04, 0.16, 0.28)
            else:
                elevs = (-0.12, -0.01, 0.09, 0.20, 0.33, 0.46)
            for ty in (0.88, 2.20, 4.00, 5.80, 7.12):
                dy_aim = (ty - by) - 0.20 * wy
                ss = -0.80 if ty < 2.3 else (0.80 if ty > 5.7 else 0.0)
                for ez in elevs:
                    candidates.append((dx_aim, dy_aim, ez * dx_aim, 1.0, 0.98, ss))
                    if ref_x == 9.8 and ez in (-0.19, -0.08, 0.04):
                        candidates.append((dx_aim, dy_aim, ez * dx_aim, 0.78, 0.98, ss))

        base_full = SPIKE_BASE_SPEED * mom_mult * tim_mult * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0)

        def opp_rem_dist(op: Dict[str, Any], tx: float, ty: float, t_avail: float) -> float:
            fake_me = {
                "x": COURT_X - op["x"], "y": COURT_Y - op["y"],
                "vx": -op["vx"], "vy": -op["vy"],
                "stamina": op.get("stamina", 80.0),
                "recovering": op.get("recovering", False),
            }
            pen_t = 0.28 if op.get("bonked") else (0.24 if op.get("diving") else 0.0)
            return _foot_dist_after_t(fake_me, COURT_X - tx, COURT_Y - ty, max(0.0, t_avail - pen_t))

        for ax0, ay0, az0, pwr, st0, ss0 in candidates:
            mag0 = math.sqrt(ax0 * ax0 + ay0 * ay0 + az0 * az0)
            ux, uy, uz = ax0 / mag0, ay0 / mag0, az0 / mag0
            ax, ay, az = ux, uy, uz
            if ax < 0.12:
                ax = 0.5
            if imperf > 0.015 and dist3 > 1e-4:
                ax_i = ax * (1.0 - imperf) + (dx_b / dist3) * imperf
                ay_i = ay * (1.0 - imperf) + (dy_b / dist3) * imperf
                az_i = az * (1.0 - imperf) + (dz_b / dist3) * imperf
                if imperf <= 0.035:
                    mag_p = math.sqrt(ax * ax + ay * ay + az * az)
                    spd_p = min(BALL_MAX_SPEED, base_full * pwr)
                    cl_p, _, lx_p, ly_p, _ = _rollout_shot(
                        bx, by, bz, (ax / mag_p) * spd_p, (ay / mag_p) * spd_p, (az / mag_p) * spd_p,
                        st0 * tim_mult, ss0 * tim_mult, wx, wy, max_steps=105
                    )
                    if not cl_p or not (NET_X + 0.35 <= lx_p <= COURT_X - 0.45 and 0.45 <= ly_p <= COURT_Y - 0.45):
                        continue
                ax, ay, az = ax_i, ay_i, az_i

            mag = math.sqrt(ax * ax + ay * ay + az * az)
            nx, ny, nz = ax / mag, ay / mag, az / mag
            spd = min(BALL_MAX_SPEED, base_full * pwr)
            vx0, vy0, vz0 = nx * spd, ny * spd, nz * spd

            clean, lt, lx, ly, samples = _rollout_shot(
                bx, by, bz, vx0, vy0, vz0, st0 * tim_mult, ss0 * tim_mult, wx, wy, max_steps=105
            )
            if not clean:
                continue
            if not (min_lx <= lx <= max_lx and min_ly <= ly <= max_ly):
                continue

            blk_pen = 0.0
            if blockers:
                for _, sx, sy, sz in samples:
                    for ox, oy, oz in blockers:
                        if abs(sx - ox) < 0.98:
                            d_blk = math.sqrt((sx - ox) ** 2 + (sy - oy) ** 2 + (sz - oz) ** 2)
                            if d_blk < BLOCK_REACH + 0.35:
                                blk_pen = max(blk_pen, (BLOCK_REACH + 0.35 - d_blk) * 6.0)

            t_dig = max(0.05, lt - 0.05)
            min_rem = min(opp_rem_dist(opps[0], lx, ly, t_dig), opp_rem_dist(opps[1], lx, ly, t_dig))
            ace_bonus = 2.8 if min_rem > 2.25 else (1.4 if min_rem > 1.32 else 0.0)
            spread_y = abs(ly - 4.0) * 0.12
            edge_dist = min(lx - NET_X, COURT_X - lx, ly, COURT_Y - ly)
            safety_pen = 0.0 if edge_dist > 0.85 else (0.85 - edge_dist) * 0.95
            score = min_rem * 1.65 + ace_bonus - lt * 2.10 + spread_y - blk_pen - safety_pen
            if score > best_score:
                best_score = score
                best_params = (ux, uy, uz, pwr, st0, ss0)

        if best_params is not None:
            return best_params

        # Rollout-verified ultra-safe center shot fallback (power=0.50..0.65, spin_top=0.95)
        dx_f = max(2.0, 11.6 - bx)
        dy_f = (4.0 - by) - 0.25 * wy
        for ez_f in (0.10, 0.22, 0.36, -0.04):
            mag_f = math.sqrt(dx_f * dx_f + dy_f * dy_f + (ez_f * dx_f) ** 2)
            ux, uy, uz = dx_f / mag_f, dy_f / mag_f, (ez_f * dx_f) / mag_f
            spd_f = min(BALL_MAX_SPEED, base_full * 0.55)
            cl_f, _, lx_f, ly_f, _ = _rollout_shot(
                bx, by, bz, ux * spd_f, uy * spd_f, uz * spd_f, 0.95 * tim_mult, 0.0, wx, wy, max_steps=110
            )
            if cl_f and (NET_X + 0.4 <= lx_f <= COURT_X - 0.4 and 0.4 <= ly_f <= COURT_Y - 0.4):
                return (ux, uy, uz, 0.55, 0.95, 0.0)

        return (dx_f, dy_f, 0.24 * dx_f, 0.52, 0.95, 0.0)

    def _solve_set_to_point(
        self,
        bx: float, by: float, bz: float,
        tx: float, ty: float, tz: float,
        wx: float, wy: float,
        over_net: bool = False,
    ) -> Tuple[float, float, float, float]:
        """Compute exact wind-compensated (aim_x, aim_y, aim_z, power) for `action='set'`."""
        # Safe physics-derived default (NEVER raw unnormalized dx!)
        vz_def = 8.4 if not over_net else 7.2
        t_def = 1.28 if not over_net else 1.15
        vx_def = clamp((tx - bx - 0.48 * wx * t_def * t_def) / (0.94 * t_def), -5.0, 8.5)
        vy_def = clamp((ty - by - 0.48 * wy * t_def * t_def) / (0.94 * t_def), -5.0, 5.0)
        spd_def = math.sqrt(vx_def * vx_def + vy_def * vy_def + vz_def * vz_def)
        best_cmd = (vx_def / vz_def, vy_def / vz_def, 1.0, clamp((spd_def - 6.2) / 5.2, 0.35, 1.0))
        best_err = 1e9

        vz_choices = (7.6, 8.4, 9.2) if not over_net else (6.3, 7.3, 8.4)
        for vz0 in vz_choices:
            disc = vz0 * vz0 - 2.0 * GRAVITY_BALL * (tz - bz)
            if disc <= 0.25:
                continue
            t_est = (vz0 + math.sqrt(disc)) / GRAVITY_BALL
            if t_est < 0.35:
                continue

            vx_base = (tx - bx - 0.48 * wx * t_est * t_est) / (0.94 * t_est)
            vy_base = (ty - by - 0.48 * wy * t_est * t_est) / (0.94 * t_est)

            for scale in (0.96, 1.01):
                vx0 = vx_base * scale
                vy0 = vy_base * scale
                spd = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)
                if spd < 8.03:
                    vz_adj = math.sqrt(max(36.0, 8.04 * 8.04 - vx0 * vx0 - vy0 * vy0))
                    spd = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz_adj * vz_adj)
                else:
                    vz_adj = vz0
                if spd > 11.39:
                    sc = 11.38 / spd
                    vx0 *= sc
                    vy0 *= sc
                    vz_adj *= sc
                    if vz_adj < 6.01:
                        continue
                    spd = 11.38

                x, y, z = bx, by, bz
                vx, vy, vz = vx0, vy0, vz_adj
                st, ss = 0.0, 0.0
                valid = True
                hit_err = 1e9
                for _ in range(135):
                    prev_x = x
                    x, y, z, vx, vy, vz, st, ss, hit_net = step_ball_3d(
                        x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT
                    )
                    if hit_net:
                        valid = False
                        break
                    if not over_net:
                        # Friendly set must stay on our side above spike height and land inside our half if untouched
                        if x > 7.72:
                            valid = False
                            break
                        if vz < 0.0 and abs(z - tz) < 0.25:
                            if x <= 7.35 and 0.45 <= y <= COURT_Y - 0.45:
                                d_err = math.hypot(x - tx, y - ty) + abs(z - tz) * 0.35
                                if d_err < hit_err:
                                    hit_err = d_err
                    else:
                        if (prev_x <= NET_X <= x or abs(x - NET_X) <= 0.26) and z < SAFE_NET_CLEAR_Z:
                            valid = False
                            break
                        if z <= BALL_R:
                            if (NET_X + 0.65 <= x <= COURT_X - 0.75) and (0.70 <= y <= COURT_Y - 0.70):
                                hit_err = math.hypot(x - tx, y - ty)
                            else:
                                valid = False
                            break
                    if z <= BALL_R:
                        if not over_net and not (0.20 <= x <= 7.82 and 0.25 <= y <= COURT_Y - 0.25):
                            valid = False
                        break

                if valid and hit_err < best_err:
                    best_err = hit_err
                    pwr = clamp((spd - 6.2) / 5.2, 0.35, 1.0)
                    best_cmd = (vx0 / vz_adj, vy0 / vz_adj, 1.0, pwr)

        return best_cmd

    def _solve_offensive_over_net_set(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
    ) -> Tuple[float, float, float, float]:
        """On 3rd touch when unable to jump-spike, place an exact wind-compensated set into opponent's open corner."""
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        targets = (
            (14.5, 1.00), (14.5, 7.00), (14.4, 4.0),
            (9.8, 1.00), (9.8, 7.00), (12.3, 1.20), (12.3, 6.80),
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
            clean, lt, lx, ly, _ = _rollout_shot(bx, by, bz, vx0, vy0, vz0, 0.0, 0.0, wx, wy, max_steps=135)
            if not clean:
                continue
            if not (NET_X + 0.65 <= lx <= COURT_X - 0.75 and 0.70 <= ly <= COURT_Y - 0.70):
                continue
            t_opp = min(_opp_reach_time(opps[0], lx, ly), _opp_reach_time(opps[1], lx, ly))
            score = (t_opp - lt) * 2.6 - lt * 0.4
            if score > best_score:
                best_score = score
                best_cmd = (ax, ay, az, pwr)
        return best_cmd

    # ------------------------------------------------------------------
    # Path-Aware Tangential Anti-Bonk Steering & Apex Gate
    # ------------------------------------------------------------------
    @staticmethod
    def _steer_to(
        me: Dict[str, Any],
        tx: float, ty: float,
        urgent: bool = True,
        avoid_pt: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float]:
        """Compute (move_x, move_y) with braking, stamina-regen cruising, and tangential path collision avoidance."""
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
                if md < ar * 0.88 and md > 1e-4:
                    return ((me["x"] - ax) / md) * 0.75, ((me["y"] - ay) / md) * 0.75
            return 0.0, 0.0

        ux, uy = dx / d, dy / d

        if avoid_pt is not None:
            ax, ay, ar = avoid_pt
            to_ax, to_ay = ax - me["x"], ay - me["y"]
            cur_md = math.hypot(to_ax, to_ay)
            proj = to_ax * ux + to_ay * uy
            if cur_md < ar + 0.65 and (proj > -0.2 or cur_md < ar * 0.92):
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
                    ux = ux + (perp_x / perp_d) * (1.35 * push + 0.35)
                    uy = uy + (perp_y / perp_d) * (1.35 * push + 0.35)
                    um = math.hypot(ux, uy)
                    if um > 1e-4:
                        ux, uy = ux / um, uy / um

        if urgent:
            mag = min(1.0, d * 3.5)
        else:
            mag = min(0.70 if raw_d < 2.8 else 0.92, d * 2.3)
        return ux * mag, uy * mag

    @staticmethod
    def _should_hold_spike_for_apex(
        me: Dict[str, Any],
        b: Dict[str, Any],
        wx: float, wy: float,
    ) -> bool:
        """If rising fast (vz > 2.15), wait 1 decision step ONLY if next step reaches closer to apex safely."""
        if me["vz"] <= 2.15 and me["z"] >= 1.05:
            return False
        if me["vz"] <= 0.20:
            return False

        px, py, pz = me["x"], me["y"], me["z"]
        pvx, pvy, pvz = me["vx"], me["vy"], me["vz"]
        bx, by, bz = b["x"], b["y"], b["z"]
        bvx, bvy, bvz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]

        for _ in range(DECISION_SUBSTEPS):
            pvz -= GRAVITY_PLAYER * SIM_DT
            px = clamp(px + pvx * SIM_DT, MIN_MY_X, MAX_MY_X)
            py = clamp(py + pvy * SIM_DT, MIN_MY_Y, MAX_MY_Y)
            pz = max(0.0, pz + pvz * SIM_DT)
            bx, by, bz, bvx, bvy, bvz, bst, bss, hit_net = step_ball_3d(
                bx, by, bz, bvx, bvy, bvz, bst, bss, wx, wy, SIM_DT
            )
            if hit_net or bx >= NET_X:
                return False
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
            if d3 <= NATURAL_HIT_R + 0.06:
                return False

        d3_end = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
        return (pz > 0.65) and (d3_end <= SPIKE_REACH - 0.12)

    # ------------------------------------------------------------------
    # Main Decision Loop
    # ------------------------------------------------------------------
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        slot = state["slot"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        can_touch = bool(state["can_touch"])
        raw_tmsg = int(state.get("teammate_msg", 0))
        mate_intent, mate_ty = decode_msg(raw_tmsg)

        # Detect crashed / frozen teammate (0% false positive when teammate moves or sends any msg!=0)
        if raw_tmsg != 0 or math.hypot(mate["vx"], mate["vy"]) > 0.15 or not mate.get("on_ground", True):
            self._dead_mate_steps = 0
        elif int(state.get("step", 0)) >= 1:
            self._dead_mate_steps += 1
        mate_is_dead = self._dead_mate_steps >= 2

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"],
            b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"],
            wx, wy, 230,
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

        mate_future_pt = (mate["x"] + mate["vx"] * 0.14, mate["y"] + mate["vy"] * 0.14, 1.55)

        # ------------------------------------------------------------------
        # RULE 0: Forbidden Touch -> Active 3D Evasion (0 Double-Hit / 0 4-Touch!)
        # ------------------------------------------------------------------
        three_touches_done = (b["last_touch_team"] == 0 and b["touches_on_side"] >= 3)
        if (not can_touch) or three_touches_done:
            if b["touches_on_side"] == 1 and b["last_touch_team"] == 0:
                pref_y = 5.90 if ly < 4.0 else 2.10
                tx, ty = 5.00, pref_y
            else:
                pref_y = 5.80 if b["y"] < 4.0 else 2.20
                tx, ty = 3.05, pref_y

            urgent_dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.70:
                    break
                if z < 2.90:
                    hd = math.hypot(x - me["x"], y - me["y"])
                    if hd < 1.90:
                        urgent_dodge = True
                        away_x = me["x"] - x
                        away_y = me["y"] - y
                        ad = math.hypot(away_x, away_y)
                        if ad < 1e-3:
                            away_x, away_y, ad = -1.0, (1.0 if me["y"] >= 4.0 else -1.0), 1.414
                        tx = clamp(x + (away_x / ad) * 2.40, 0.3, MAX_MY_X)
                        ty = clamp(y + (away_y / ad) * 2.40, 0.3, COURT_Y - 0.3)
                        break

            mx, my = self._steer_to(me, tx, ty, urgent=urgent_dodge, avoid_pt=mate_future_pt)
            out_intent = 5 if (me["diving"] or me["recovering"]) else 2
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": encode_msg(out_intent, ty),
            }

        # ------------------------------------------------------------------
        # RULE 1: Let Guaranteed Opponent Out-Balls Land Out!
        # ------------------------------------------------------------------
        opp_guaranteed_out = (
            b["last_touch_team"] == 1
            and b["x"] < 7.20
            and land_z <= BALL_R + 0.02
            and not (-0.14 <= land_x <= COURT_X + 0.14 and -0.14 <= land_y <= COURT_Y + 0.14)
        )
        if opp_guaranteed_out:
            tx, ty = (3.1 if slot == 0 else 5.8), (2.2 if me["y"] < 4.0 else 5.8)
            urgent_dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.70:
                    break
                if z < 2.85 and math.hypot(x - me["x"], y - me["y"]) < 1.90:
                    urgent_dodge = True
                    dy_sign = 1.0 if me["y"] >= y else -1.0
                    tx = clamp(me["x"] - 1.6, 0.4, 6.8)
                    ty = clamp(y + dy_sign * 2.3, 0.5, 7.5)
                    break
            mx, my = self._steer_to(me, tx, ty, urgent=urgent_dodge, avoid_pt=mate_future_pt)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": encode_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 2: Pure Stuff-Block & Mid-Air Tool-Zone Evasion
        # ------------------------------------------------------------------
        if abs(me["x"] - mate["x"]) > 0.9:
            am_front_role = me["x"] > mate["x"]
        else:
            am_front_role = (slot == 1)

        if b["last_touch_team"] == 1 and (not b["on_my_side"] or b["x"] > 6.85):
            blk_hit: Optional[Tuple[float, float, float, float]] = None
            for t, x, y, z, vx, _, _ in traj:
                if t > 0.44:
                    break
                if 7.20 <= x <= 8.48 and vx < -1.8 and 1.62 <= z <= 3.62:
                    if -0.05 <= land_x <= NET_X + 0.10 and -0.05 <= land_y <= COURT_Y + 0.05:
                        blk_hit = (t, x, y, z)
                    break

            if blk_hit is not None and am_front_role and not me["recovering"] and not me["bonked"]:
                bt, _, by_n, _ = blk_hit
                lat_now = abs(by_n - me["y"])
                if not me["on_ground"] and abs(me["x"] - NET_X) < 1.65:
                    # Already airborne at net: ONLY align/block if we can get inside pure stuff zone (<=0.48m);
                    # otherwise dodge away from tool zone (0.58..1.35m) so opponent spike doesn't tool us out!
                    can_close_to_stuff = lat_now <= (0.46 + MOVE_SPEED * bt * 0.75)
                    if can_close_to_stuff:
                        mx, my = self._steer_to(me, MAX_MY_X - 0.02, by_n, urgent=True)
                        act_b = "block" if (me["z"] > 0.38 and abs(b["y"] - me["y"]) <= 0.48) else "none"
                    else:
                        away_y = clamp(me["y"] + (1.8 if me["y"] >= by_n else -1.8), 0.5, COURT_Y - 0.5)
                        mx, my = self._steer_to(me, me["x"] - 0.8, away_y, urgent=True)
                        act_b = "none"
                    return {
                        "move_x": mx, "move_y": my, "jump": False, "action": act_b,
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": encode_msg(4, by_n),
                    }
                elif me["on_ground"] and lat_now < 1.65 and me["x"] > 4.9:
                    tx_b = MAX_MY_X - 0.02
                    ty_b = clamp(by_n, 0.65, COURT_Y - 0.65)
                    mx, my = self._steer_to(me, tx_b, ty_b, urgent=True)
                    pred_my_y = clamp(me["y"] + me["vy"] * bt, MIN_MY_Y, MAX_MY_Y)
                    y_aligned = abs(by_n - pred_my_y) <= 0.40 and lat_now <= 0.44
                    do_jump = (
                        me["stamina"] >= 18.0
                        and abs(me["x"] - tx_b) < 0.55
                        and y_aligned
                        and 0.04 <= bt <= 0.32
                    )
                    return {
                        "move_x": mx, "move_y": my, "jump": do_jump, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": encode_msg(4, ty_b),
                    }

        ball_playable_on_our_side = (
            lx < 8.10
            or (b["on_my_side"] and b["last_touch_team"] != 0)
            or (
                b["on_my_side"]
                and b["last_touch_team"] == 0
                and b["touches_on_side"] <= 2
                and (
                    not (NET_X + 0.35 <= land_x <= COURT_X - 0.35 and 0.35 <= land_y <= COURT_Y - 0.35)
                    or any(x < 7.85 and 1.95 <= z <= 3.65 and t >= 0.12 for t, x, _, z, _, _, _ in traj[:45])
                )
            )
        )

        if not ball_playable_on_our_side:
            # Olympic 2v2 "Block-or-Peel" defense: step to net ONLY if opponent attacks tight (<9.85m);
            # otherwise peel off to x~4.55m line defense so 1st-touch midcourt spikes cannot pass overhead!
            opp_hit_x, opp_hit_y = b["x"], b["y"]
            for t, x, y, z, _, _, vz in traj:
                if x >= NET_X and z <= 3.35 and (vz <= 1.5 or t > 0.20):
                    if any(math.hypot(op["x"] - x, op["y"] - y) <= 2.4 + 4.5 * t for op in state["opponents"]):
                        opp_hit_x, opp_hit_y = x, y
                        break

            tight_net_threat = (opp_hit_x < 9.85)
            if mate_is_dead:
                tx = clamp(3.65 + wx * 0.25, 2.5, 4.8)
                ty = clamp(4.0 + (opp_hit_y - 4.0) * 0.25 + wy * 0.25, 2.2, 5.8)
            elif am_front_role and mate_intent != 4:
                if tight_net_threat:
                    tx = 6.85
                    ty = clamp(opp_hit_y * 0.75 + 4.0 * 0.25, 1.35, 6.65)
                else:
                    # Peel off net to cover line / short half!
                    tx = clamp(4.50 + wx * 0.20, 3.6, 5.2)
                    line_y = 2.15 if opp_hit_y < 4.0 else 5.85
                    ty = clamp(opp_hit_y * 0.35 + line_y * 0.65 + wy * 0.20, 1.55, 6.45)
            else:
                tx = clamp(2.75 + wx * 0.25, 1.8, 3.7)
                ref_y = mate_ty if (mate_intent == 4 and mate_ty is not None) else (
                    opp_hit_y if tight_net_threat else mate["y"]
                )
                ty = clamp((5.80 if ref_y < 4.0 else 2.20) + wy * 0.25, 1.45, 6.55)

            mx, my = self._steer_to(me, tx, ty, urgent=False, avoid_pt=mate_future_pt)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": encode_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 3: Deterministic Receiver Ownership (Synced with claude_haiku!)
        # ------------------------------------------------------------------
        mate_can = not (
            b["last_touch_team"] == 0
            and b["last_touch_slot"] == mate["slot"]
            and not b["last_touch_was_block"]
        )

        if (not mate_can) or mate_is_dead:
            i_am_receiver = True
        else:
            clamped_lx = clamp(lx, 0.0, COURT_X)
            clamped_ly = clamp(ly, 0.0, COURT_Y)
            d_me = math.hypot(clamped_lx - me["x"], clamped_ly - me["y"]) + (
                1.8 if (me["recovering"] or me["bonked"]) else 0.0
            )
            d_mate = math.hypot(clamped_lx - mate["x"], clamped_ly - mate["y"]) + (
                1.8 if (mate["recovering"] or mate["bonked"]) else 0.0
            )
            if mate_intent == 5 or mate.get("diving"):
                d_mate += 2.2
            if (not mate["on_ground"]) and mate["x"] > 5.9 and lx < 5.7:
                d_mate += 2.5
            if (not me["on_ground"]) and me["x"] > 5.9 and lx < 5.7:
                d_me += 2.5

            if abs(d_me - d_mate) <= 0.25:
                i_am_receiver = (slot == 0)
            else:
                i_am_receiver = (d_me < d_mate)

        # ------------------------------------------------------------------
        # RULE 4: Off-Ball Teammate -> Stage for +22% Combo Spike Run-Up!
        # ------------------------------------------------------------------
        if not i_am_receiver:
            if mate_intent == 3 and mate_ty is not None:
                ty = clamp(mate_ty, 1.3, 6.7)
                tx = 5.00
            else:
                if abs(me["y"] - ly) < 2.1:
                    ty = 6.00 if ly < 4.0 else 2.00
                else:
                    ty = clamp(me["y"], 1.5, 6.5)
                tx = 5.10 if b["touches_on_side"] <= 1 else 3.25

            avoid_target = mate_future_pt
            if math.hypot(me["x"] - lx, me["y"] - ly) < math.hypot(me["x"] - mate["x"], me["y"] - mate["y"]):
                avoid_target = (lx, ly, 1.95)
            mx, my = self._steer_to(me, tx, ty, urgent=False, avoid_pt=avoid_target)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.85, "spin_top": 0.5, "spin_side": 0.0,
                "msg": encode_msg(0, ty),
            }

        # ------------------------------------------------------------------
        # RULE 5: Active Receiver — Spike / Wind-Compensated Set / Exact Dive
        # ------------------------------------------------------------------
        touches_before = int(b["touches_on_side"]) if b["last_touch_team"] == 0 else 0
        is_serve_toss = (b["last_touch_team"] == -1 and state.get("is_serving_team", False))

        spike_pt: Optional[Tuple[float, float, float, float]] = None
        if mate_is_dead or touches_before >= 1 or (not is_serve_toss and lx > 5.8 and not me["on_ground"]):
            min_sx = 1.4 if mate_is_dead else (4.0 if touches_before == 1 else 1.8)
            best_sp_score = -1e9
            for t, x, y, z, _, _, vz in traj:
                if x < min_sx or x > 7.92 or y < MIN_MY_Y - 0.3 or y > MAX_MY_Y + 0.3:
                    continue
                # Lock onto descending / near-apex window so spike target stays rock-steady!
                if 2.02 <= z <= 3.66 and (vz <= 1.35 or (touches_before == 2 and t < 0.28)):
                    if me["on_ground"]:
                        if me["recovering"] or me["bonked"] or me["stamina"] < 14.0:
                            continue
                        rem_d = _foot_dist_after_t(me, x, y, t)
                        if t >= 0.18 and rem_d <= 0.86:
                            sc = (
                                -abs(z - 2.98) * 1.15
                                + x * 0.35
                                - (0.35 if vz > 0.4 else 0.0)
                                - t * 0.22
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
                                sc = -math.hypot(rem_air, dz_air) - abs(me["vz"] - GRAVITY_PLAYER * t) * 0.15
                                if sc > best_sp_score:
                                    best_sp_score = sc
                                    spike_pt = (t, x, y, z)

        # ---- Branch 5A: Execute / Approach Jump-Spike! ----
        if spike_pt is not None:
            st, sx, sy, sz = spike_pt
            target_sx = clamp(sx, MIN_MY_X, MAX_MY_X)
            target_sy = clamp(sy, MIN_MY_Y, MAX_MY_Y)

            if not me["on_ground"]:
                aim_run_x = max(target_sx, me["x"] + 0.25) if me["x"] < 6.85 else target_sx
                mx, my = self._steer_to(me, aim_run_x, target_sy, urgent=True)
                hit_pred = self._predict_substep_contact(me, b, mx, my, wx, wy, reach=SPIKE_REACH)
                if hit_pred is not None:
                    _, h_bx, h_by, h_bz, h_px, h_py, h_pz, h_pvx, h_pvy, h_pvz = hit_pred
                    if h_pz > 0.38 and h_bx < NET_X + 0.05:
                        if self._should_hold_spike_for_apex(me, b, wx, wy):
                            return {
                                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                                "power": 1.0, "spin_top": 0.9, "spin_side": 0.0,
                                "msg": encode_msg(6, target_sy),
                            }
                        ax, ay, az, pwr, s_top, s_side = self._solve_best_spike(
                            state, h_bx, h_by, h_bz, h_px, h_py, h_pz, h_pvx, h_pvy, h_pvz
                        )
                        return {
                            "move_x": mx, "move_y": my, "jump": False, "action": "spike",
                            "aim_x": ax, "aim_y": ay, "aim_z": az,
                            "power": pwr, "spin_top": s_top, "spin_side": s_side,
                            "msg": encode_msg(6, target_sy),
                        }

            if me["on_ground"] and st > 0.72:
                stage_x = clamp(target_sx - 0.90, 0.55, 6.15)
                mx, my = self._steer_to(
                    me, stage_x, target_sy, urgent=False,
                    avoid_pt=mate_future_pt if st > 0.80 else None,
                )
                do_jump = False
            else:
                run_through_x = clamp(target_sx + 0.28, 0.8, MAX_MY_X)
                dx_r = run_through_x - me["x"]
                dy_r = target_sy - (me["y"] + me["vy"] * 0.07)
                dr = math.hypot(dx_r, dy_r)
                mx, my = (dx_r / dr, dy_r / dr) if dr > 1e-4 else (1.0, 0.0)

                # Exact air-control + vertical jump trajectory check at t = st!
                vz_j = JUMP_VZ * (0.80 + 0.20 * (me["stamina"] / STAMINA_MAX))
                pz_st = max(0.0, vz_j * st - 0.5 * GRAVITY_PLAYER * st * st)
                pvz_st = vz_j - GRAVITY_PLAYER * st
                rem_h = _foot_dist_after_t(me, sx, sy, st)
                d3_st = math.hypot(rem_h, sz - (pz_st + 0.74))

                apex_jump = (
                    0.22 <= st <= 0.48
                    and pz_st >= 1.00
                    and abs(pvz_st) <= 2.45
                    and d3_st <= SPIKE_REACH - 0.20
                )
                late_jump = (
                    touches_before == 2
                    and 0.16 <= st < 0.28
                    and pz_st >= 0.58
                    and d3_st <= SPIKE_REACH - 0.14
                )
                do_jump = me["on_ground"] and (apex_jump or late_jump)

            return {
                "move_x": mx, "move_y": my, "jump": do_jump, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                "power": 1.0, "spin_top": 0.9, "spin_side": 0.0,
                "msg": encode_msg(6, target_sy),
            }

        # ---- Branch 5B: Exact 3D-Sphere Ground Set or Sand-Dive Auto-Save! ----
        best_centered: Optional[Tuple[float, float, float, float]] = None
        first_reachable: Optional[Tuple[float, float, float, float]] = None

        for t, x, y, z, _, _, vz in traj:
            if x > 7.95:
                continue
            dz = z - 0.74
            if abs(dz) >= 1.33:
                continue
            h_reach = math.sqrt(max(0.0, 1.34 * 1.34 - dz * dz))
            rem = _foot_dist_after_t(me, x, y, t)
            if rem <= h_reach - 0.05:
                if first_reachable is None:
                    first_reachable = (x, y, z, t)
                if vz <= 0.6 and rem <= 0.28 and 0.90 <= z <= 1.58:
                    best_centered = (x, y, z, t)
                    break

        chosen_pt = best_centered or first_reachable

        must_save = (
            (b["last_touch_team"] == 0)
            or (b["last_touch_team"] == -1)
            or (-0.12 <= land_x <= NET_X + 0.05 and -0.12 <= land_y <= COURT_Y + 0.12)
        )

        if (
            chosen_pt is None
            and must_save
            and me["on_ground"]
            and not me["recovering"]
            and me["dive_cd"] <= 0.0
            and me["stamina"] >= 16.0
            and land_t <= 0.48
            and (touches_before < 2 or b["x"] > 6.4)
        ):
            dive_dir = _can_dive_save(me, traj)
            if dive_dir is not None:
                return {
                    "move_x": dive_dir[0], "move_y": dive_dir[1], "jump": False, "action": "dive",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.8,
                    "power": 0.85, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": encode_msg(5, land_y),
                }

        set_ix, set_iy, _, set_it = chosen_pt if chosen_pt is not None else (land_x, land_y, 0.8, land_t)
        avoid_mate_now = mate_future_pt if set_it > 0.38 else None
        mx, my = self._steer_to(me, set_ix, set_iy, urgent=True, avoid_pt=avoid_mate_now)

        hit_pred = (
            self._predict_substep_contact(me, b, mx, my, wx, wy, reach=SPIKE_REACH)
            if not me["recovering"]
            else None
        )

        if touches_before <= 1 and not mate_is_dead:
            if abs(mate["y"] - set_iy) > 1.2:
                set_ty = clamp(mate["y"], 1.65, 6.35)
            else:
                set_ty = 2.05 if set_iy >= 4.0 else 5.95
            set_tx = clamp(b["x"] + 3.55, 6.00, 6.40)
            set_tz = 2.72 if set_tx > 6.26 else 2.52

            if hit_pred is not None:
                _, h_bx, h_by, h_bz, _, _, _, _, _, _ = hit_pred
                ax, ay, az, pwr = self._solve_set_to_point(
                    h_bx, h_by, h_bz, set_tx, set_ty, set_tz, wx, wy, over_net=False
                )
                return {
                    "move_x": mx, "move_y": my, "jump": False, "action": "set",
                    "aim_x": ax, "aim_y": ay, "aim_z": az,
                    "power": pwr, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": encode_msg(3, set_ty),
                }

            out_intent = 3 if set_it <= 0.32 else 1
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": set_tx - b["x"], "aim_y": set_ty - b["y"], "aim_z": 1.2,
                "power": 0.50, "spin_top": 0.0, "spin_side": 0.0,
                "msg": encode_msg(out_intent, set_ty if out_intent == 3 else set_iy),
            }

        if hit_pred is not None:
            _, h_bx, h_by, h_bz, _, _, _, _, _, _ = hit_pred
            ax, ay, az, pwr = self._solve_offensive_over_net_set(state, h_bx, h_by, h_bz)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "set",
                "aim_x": ax, "aim_y": ay, "aim_z": az,
                "power": pwr, "spin_top": 0.0, "spin_side": 0.0,
                "msg": encode_msg(1, set_iy),
            }

        return {
            "move_x": mx, "move_y": my, "jump": False, "action": "none",
            "aim_x": 12.5 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 1.0,
            "power": 0.90, "spin_top": 0.0, "spin_side": 0.0,
            "msg": encode_msg(1, set_iy),
        }
