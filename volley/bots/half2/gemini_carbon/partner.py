"""Solo-League Specialized Playmaker & Co-Terminator Partner Bot (`gemini_carbon`).

Designed specifically to pair with `submission/player.py` in the Solo League:
- Symmetric zero-lag kinematic receiver agreement (`_kinematic_eta`, tie -> Playmaker takes Touch 1
  so Primary Ace `player.py` blasts the +22% 2nd-touch Combo Spike).
- Anti-Blocker Weak-Side High Net Set (`z ~ 3.68m, x ~ 7.22m`): reads opponent front-row blocker
  positions to route sets to the uncontested side of the net.
- Backcourt-to-Net 3-Touch Relay: when Touch 2 is trapped deep (`x < 3.8m`) and `player.py` is
  healthy, converts weak back-row attacks into a net-front `z = 3.68m` Touch-3 Combo Spike for `player.py`.
- Full `18.6 m/s` Zero-Scatter Apex Sprint-Spike (`imperfection == 0.0`) with full-path 3D opponent
  interception solver whenever `player.py` sets Touch 1/2.
- Wide-wing `(x ~ 4.38m, y ~ 1.78 / 6.22)` anti-corner-laser & anti-short-cut defense with
  Mid-Air Jump-Set interception and multi-angle 60Hz sand-dive auto-save.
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

NATURAL_HIT_R = PLAYER_R + BALL_R + 0.16
MIN_X = -2.4 + PLAYER_R
MAX_X = NET_X - NET_HALF_THICK - PLAYER_R
MIN_Y = -2.4 + PLAYER_R
MAX_Y = COURT_Y + 2.4 - PLAYER_R
SPIKE_NET_CLEAR_Z = NET_H + BALL_R + 0.06
SET_NET_CLEAR_Z = NET_H + BALL_R + 0.12


def _pack_partner_msg(step_num: int, intent: int, target_y: Optional[float]) -> int:
    code = 7 if step_num == 0 else (intent & 7)
    y = 4.0 if target_y is None else clamp(target_y, 0.25, 7.75)
    ybin = int(clamp(y * 2.0, 0.0, 15.0))
    return 0x80 | (ybin << 3) | code


def _unpack_msg(msg: int) -> Tuple[int, Optional[float]]:
    intent = msg & 7
    if msg & 0x80:
        return intent, ((msg >> 3) & 15) * 0.5 + 0.25
    return intent, None


def _kinematic_eta(p: Dict[str, Any], tx: float, ty: float) -> float:
    """Bit-identical arrival time heuristic shared with `submission/player.py` for zero-bonk sync."""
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


def _rem_horiz_dist(
    p: Dict[str, Any],
    tx: float, ty: float,
    t: float,
    lo_x: float = MIN_X,
    hi_x: float = MAX_X,
) -> float:
    """Remaining horizontal distance to (tx, ty) after sprinting for `t` seconds."""
    tx_c = clamp(tx, lo_x, hi_x)
    ty_c = clamp(ty, MIN_Y, MAX_Y)
    pen = (0.28 if p.get("bonked") else 0.0) + (0.22 if p.get("diving") else 0.0)
    t_eff = max(0.0, t - pen)

    dx, dy = tx_c - p["x"], ty_c - p["y"]
    dist = math.hypot(dx, dy)
    gap = math.hypot(tx - tx_c, ty - ty_c)
    if dist < 1e-4 or t_eff <= 0.0:
        return gap + dist

    ux, uy = dx / dist, dy / dist
    v0 = p["vx"] * ux + p["vy"] * uy
    if p.get("recovering"):
        vmax, acc = MOVE_SPEED * 0.36, 12.0
    else:
        vmax = MOVE_SPEED * (0.70 + 0.30 * (p.get("stamina", 85.0) / STAMINA_MAX))
        acc = MOVE_ACCEL

    if v0 < vmax:
        t_a = min(t_eff, (vmax - v0) / acc)
        cov = v0 * t_a + 0.5 * acc * t_a * t_a + vmax * max(0.0, t_eff - t_a)
    else:
        cov = vmax * t_eff
    return max(0.0, dist - max(0.0, cov)) + gap


def _trace_over_net(
    bx: float, by: float, bz: float,
    vx: float, vy: float, vz: float,
    st: float, ss: float,
    wx: float, wy: float,
    clear_z: float = SPIKE_NET_CLEAR_Z,
    limit: int = 110,
) -> Tuple[bool, float, float, float, List[Tuple[float, float, float, float]]]:
    x, y, z = bx, by, bz
    pts: List[Tuple[float, float, float, float]] = []
    for i in range(1, limit + 1):
        px = x
        x, y, z, vx, vy, vz, st, ss, hit_net = step_ball_3d(x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT)
        t = i * SIM_DT
        if hit_net:
            return False, t, x, y, pts
        if (px <= NET_X <= x or abs(x - NET_X) <= 0.20) and z < clear_z:
            return False, t, x, y, pts
        if x >= NET_X - 0.15 and z <= 3.88 and (i % 2 == 0 or z <= BALL_R):
            pts.append((t, x, y, z))
        if z <= BALL_R:
            if not pts or pts[-1][0] != t:
                pts.append((t, x, y, BALL_R))
            return True, t, x, y, pts
        if vz < 0.0 and (x > COURT_X + 0.35 or x < -0.35 or y < -0.35 or y > COURT_Y + 0.35):
            return False, t, x, y, pts
    return False, limit * SIM_DT, x, y, pts


def _search_dive_vector(
    me: Dict[str, Any],
    traj: List[Tuple[float, float, float, float, float, float, float]],
) -> Optional[Tuple[float, float]]:
    if not traj:
        return None
    n_sub = min(len(traj), int(round(DIVE_DURATION / SIM_DT)) + 6)
    lows: List[Tuple[float, float]] = []
    for i in range(n_sub):
        _, x, y, z, _, _, vz = traj[i]
        if x <= NET_X + 0.10 and z <= 1.84 and (vz <= 0.5 or i == n_sub - 1):
            lows.append((x, y))
    if not lows:
        lows.append((traj[n_sub - 1][1], traj[n_sub - 1][2]))

    best_u: Optional[Tuple[float, float]] = None
    best_d = 1e9
    for ax, ay in (lows[0], lows[len(lows) // 2], lows[-1]):
        dx, dy = ax - me["x"], ay - me["y"]
        dm = math.hypot(dx, dy)
        if dm < 0.20:
            continue
        ux, uy = dx / dm, dy / dm
        px, py, pz = me["x"], me["y"], 0.0
        vx, vy, vz = ux * DIVE_SPEED, uy * DIVE_SPEED, DIVE_VZ
        rem = DIVE_DURATION
        for i in range(n_sub):
            _, bx, by, bz, _, _, _ = traj[i]
            if bx > NET_X + 0.20:
                break
            if rem > 0.0:
                rem = max(0.0, rem - SIM_DT)
                vx *= 0.95
                vy *= 0.95
            vz -= GRAVITY_PLAYER * SIM_DT
            px = clamp(px + vx * SIM_DT, MIN_X, MAX_X)
            py = clamp(py + vy * SIM_DT, MIN_Y, MAX_Y)
            pz = max(0.0, pz + vz * SIM_DT)
            d3 = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
            lim = (NATURAL_HIT_R - 0.03) if rem > 0.0 else (NATURAL_HIT_R - 0.06)
            if d3 <= lim and d3 < best_d:
                best_d = d3
                best_u = (ux, uy)
                break
    return best_u


class PlayerBot:
    """Specialized Solo-League Partner (`Playmaker / Sentinel / Co-Terminator`)."""

    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self._inactive_mate_frames = 0

    @staticmethod
    def _substep_hit(
        me: Dict[str, Any],
        b: Dict[str, Any],
        mx: float, my: float,
        wx: float, wy: float,
        reach: float = SPIKE_REACH,
    ) -> Optional[Tuple[int, float, float, float, float, float, float, float, float, float]]:
        px, py, pz = me["x"], me["y"], me["z"]
        pvx, pvy, pvz = me["vx"], me["vy"], me["vz"]
        bx, by, bz = b["x"], b["y"], b["z"]
        bvx, bvy, bvz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]
        vmax = MOVE_SPEED * (0.36 if me["recovering"] else (0.70 + 0.30 * me["stamina"] / STAMINA_MAX))

        for sub in range(1, DECISION_SUBSTEPS + 1):
            dvx = mx * vmax - pvx
            dvy = my * vmax - pvy
            dvm = math.hypot(dvx, dvy)
            lim = (12.0 if me["recovering"] else MOVE_ACCEL) * SIM_DT
            if dvm > lim:
                dvx *= lim / dvm
                dvy *= lim / dvm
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
            if px < MIN_X:
                px, pvx = MIN_X, max(0.0, pvx)
            elif px > MAX_X:
                px, pvx = MAX_X, min(0.0, pvx)
            if py < MIN_Y:
                py, pvy = MIN_Y, max(0.0, pvy)
            elif py > MAX_Y:
                py, pvy = MAX_Y, min(0.0, pvy)

            bx, by, bz, bvx, bvy, bvz, bst, bss, hit_net = step_ball_3d(
                bx, by, bz, bvx, bvy, bvz, bst, bss, wx, wy, SIM_DT
            )
            if hit_net:
                break
            if math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2) <= reach + 0.02:
                return sub, bx, by, bz, px, py, pz, pvx, pvy, pvz
        return None

    @staticmethod
    def _navigate(
        me: Dict[str, Any],
        tx: float, ty: float,
        sprint: bool = True,
        avoid: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[float, float]:
        tx = clamp(tx, MIN_X, MAX_X)
        ty = clamp(ty, MIN_Y, MAX_Y)
        if avoid is not None:
            ax, ay, ar = avoid
            rx, ry = tx - ax, ty - ay
            rd = math.hypot(rx, ry)
            if rd < ar:
                if rd < 1e-4:
                    rx, ry = me["x"] - ax, me["y"] - ay
                    rd = math.hypot(rx, ry)
                if rd < 1e-4:
                    rx, ry, rd = -1.0, (1.0 if me["y"] >= 4.0 else -1.0), 1.414
                tx = clamp(ax + (rx / rd) * ar, MIN_X, MAX_X)
                ty = clamp(ay + (ry / rd) * ar, MIN_Y, MAX_Y)

        dx = tx - (me["x"] + me["vx"] * 0.085)
        dy = ty - (me["y"] + me["vy"] * 0.085)
        raw_d = math.hypot(tx - me["x"], ty - me["y"])
        d = math.hypot(dx, dy)
        if d < 1e-4 or raw_d < 0.035:
            if avoid is not None:
                ax, ay, ar = avoid
                md = math.hypot(me["x"] - ax, me["y"] - ay)
                if md < ar * 0.90 and md > 1e-4:
                    return ((me["x"] - ax) / md) * 0.80, ((me["y"] - ay) / md) * 0.80
            return 0.0, 0.0

        ux, uy = dx / d, dy / d
        if avoid is not None:
            ax, ay, ar = avoid
            tox, toy = ax - me["x"], ay - me["y"]
            md = math.hypot(tox, toy)
            proj = tox * ux + toy * uy
            if md < ar + 0.75 and (proj > -0.25 or md < ar * 0.94):
                cp = clamp(proj, 0.0, raw_d)
                px_off = me["x"] + ux * cp - ax
                py_off = me["y"] + uy * cp - ay
                pd = math.hypot(px_off, py_off)
                if pd < ar:
                    if pd < 1e-3:
                        px_off, py_off = -uy, ux
                        if (me["y"] + py_off - 4.0) ** 2 > (me["y"] - py_off - 4.0) ** 2:
                            px_off, py_off = -px_off, -py_off
                        pd = 1.0
                    w = (ar - pd) / ar
                    ux += (px_off / pd) * (1.45 * w + 0.40)
                    uy += (py_off / pd) * (1.45 * w + 0.40)
                    um = math.hypot(ux, uy)
                    if um > 1e-4:
                        ux, uy = ux / um, uy / um

        mag = min(1.0, d * 3.6) if sprint else min(0.68 if raw_d < 2.8 else 0.90, d * 2.3)
        return ux * mag, uy * mag

    def _choose_weak_side_set_y(
        self,
        state: Dict[str, Any],
        bx: float, by: float,
    ) -> float:
        """Feed mate directly when already on an open wing; otherwise route away from front opponent."""
        mate = state["teammate"]
        if abs(mate["y"] - by) > 1.25 and (mate["y"] < 2.8 or mate["y"] > 5.2):
            return clamp(mate["y"], 1.45, 6.55)
        opps = state["opponents"]
        front_op = min(opps, key=lambda o: o["x"])
        if front_op["x"] < 11.5:
            pref = 1.95 if front_op["y"] >= 4.0 else 6.05
            if math.hypot(6.9 - mate["x"], pref - mate["y"]) <= 4.4 and abs(pref - by) > 1.1:
                return pref
        return clamp(mate["y"], 1.45, 6.55) if abs(mate["y"] - by) > 1.25 else (2.00 if by >= 4.0 else 6.00)

    def _compute_set_command(
        self,
        bx: float, by: float, bz: float,
        tx: float, ty: float, tz: float,
        wx: float, wy: float,
        over_net: bool = False,
    ) -> Tuple[float, float, float, float]:
        vz_d = 8.8 if not over_net else 7.2
        t_d = 1.25 if not over_net else 1.15
        vx_d = clamp((tx - bx - 0.48 * wx * t_d * t_d) / (0.94 * t_d), -5.0, 8.2)
        vy_d = clamp((ty - by - 0.48 * wy * t_d * t_d) / (0.94 * t_d), -5.0, 5.0)
        spd_d = math.sqrt(vx_d * vx_d + vy_d * vy_d + vz_d * vz_d)
        best = (vx_d / vz_d, vy_d / vz_d, 1.0, clamp((spd_d - 6.2) / 5.2, 0.35, 1.0))
        best_cost = 1e9

        vzs = (8.0, 8.6, 9.2, 9.8, 10.4) if not over_net else (6.3, 7.2, 8.2, 9.1)
        for vz0 in vzs:
            disc = vz0 * vz0 - 2.0 * GRAVITY_BALL * (tz - bz)
            if disc <= 0.20:
                continue
            t_est = (vz0 + math.sqrt(disc)) / GRAVITY_BALL
            if t_est < 0.40:
                continue
            vx0 = (tx - bx - 0.48 * wx * t_est * t_est) / (0.94 * t_est)
            vy0 = (ty - by - 0.48 * wy * t_est * t_est) / (0.94 * t_est)
            step_ref = max(1, int(round(t_est / SIM_DT)))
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
                bad = False
                net_touched = False
                err_min = 1e9
                xr, yr = x, y

                for i in range(1, 155):
                    px = x
                    x, y, z, vx, vy, vz, st, ss, hit_net = step_ball_3d(x, y, z, vx, vy, vz, st, ss, wx, wy, SIM_DT)
                    if i == step_ref:
                        xr, yr = x, y
                    if not over_net:
                        if vz < 0.0 and abs(z - tz) < 0.30 and 5.0 <= x <= 7.55 and 0.45 <= y <= COURT_Y - 0.45:
                            if not net_touched:
                                e = math.hypot(x - tx, y - ty) + abs(z - tz) * 0.45
                                if e < err_min:
                                    err_min = e
                        if hit_net:
                            net_touched = True
                            if vz >= 0.0 or z > tz - 0.15:
                                bad = True
                                break
                    else:
                        if hit_net or ((px <= NET_X <= x or abs(x - NET_X) <= 0.22) and z < SET_NET_CLEAR_Z):
                            bad = True
                            break
                        if z <= BALL_R:
                            if NET_X + 0.55 <= x <= COURT_X - 0.55 and 0.55 <= y <= COURT_Y - 0.55:
                                err_min = math.hypot(x - tx, y - ty)
                            else:
                                bad = True
                            break
                    if z <= BALL_R:
                        break

                if bad:
                    break
                if corr == 0:
                    vx0 += (tx - xr) / max(0.35, t_est)
                    vy0 += (ty - yr) / max(0.35, t_est)
                    continue
                if err_min < 1e8:
                    pen = 0.0
                    if not over_net:
                        if net_touched:
                            pen = 0.45
                        elif not ((0.30 <= x <= 7.80 or 8.22 <= x <= 15.6) and 0.35 <= y <= COURT_Y - 0.35):
                            pen = 0.65
                    if err_min + pen < best_cost:
                        best_cost = err_min + pen
                        best = (vx0 / vz_a, vy0 / vz_a, 1.0, clamp((spd - 6.2) / 5.2, 0.35, 1.0))
        return best

    def _compute_corner_lob(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
    ) -> Tuple[float, float, float, float]:
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        lo_ox, hi_ox = NET_X + NET_HALF_THICK + PLAYER_R, COURT_X + 2.4 - PLAYER_R
        best_sc = -1e9
        best_cmd = self._compute_set_command(bx, by, bz, 12.4, 4.0, BALL_R, wx, wy, over_net=True)
        for tx, ty in ((14.9, 0.75), (14.9, 7.25), (14.8, 4.0), (9.1, 0.75), (9.1, 7.25), (12.2, 0.85), (12.2, 7.15)):
            ax, ay, az, pwr = self._compute_set_command(bx, by, bz, tx, ty, BALL_R, wx, wy, over_net=True)
            mag = math.sqrt(ax * ax + ay * ay + max(0.35, az) ** 2)
            spd = clamp(6.2 + pwr * 5.2, 6.5, 11.4)
            ok, lt, lx, ly, _ = _trace_over_net(
                bx, by, bz, (ax / mag) * spd, (ay / mag) * spd, max(6.0, (max(0.35, az) / mag) * spd),
                0.0, 0.0, wx, wy, clear_z=SET_NET_CLEAR_Z, limit=140
            )
            if not ok or not (NET_X + 0.50 <= lx <= COURT_X - 0.55 and 0.55 <= ly <= COURT_Y - 0.55):
                continue
            r0 = _rem_horiz_dist(opps[0], lx, ly, max(0.05, lt - 0.05), lo_x=lo_ox, hi_x=hi_ox)
            r1 = _rem_horiz_dist(opps[1], lx, ly, max(0.05, lt - 0.05), lo_x=lo_ox, hi_x=hi_ox)
            sc = min(r0, r1) * 1.8 - lt * 0.55
            if sc > best_sc:
                best_sc = sc
                best_cmd = (ax, ay, az, pwr)
        return best_cmd

    def _compute_kill_spike(
        self,
        state: Dict[str, Any],
        bx: float, by: float, bz: float,
        px: float, py: float, pz: float,
        pvx: float, pvy: float, pvz: float,
    ) -> Tuple[float, float, float, float, float, float]:
        b = state["ball"]
        opps = state["opponents"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        slot = int(state["slot"])

        is_combo = (b["last_touch_team"] == 0) and (b["last_touch_slot"] != slot)
        mom = 0.78 + 0.28 * clamp(math.hypot(pvx, pvy) / MOVE_SPEED, 0.0, 1.0)
        a_err = max(0.0, abs(pvz) - 2.3) / 6.0
        h_pen = max(0.0, (1.0 - pz)) * 0.22
        tim = clamp(1.0 - a_err * 0.24 - h_pen, 0.72, 1.0)
        imp = clamp(a_err * 0.35 + h_pen * 0.4, 0.0, 0.32)
        esc = min(RALLY_ESCALATION_MAX, 1.0 + int(b.get("net_crossings", 0)) * RALLY_ESCALATION_STEP)
        v_full = SPIKE_BASE_SPEED * mom * tim * esc * (COMBO_SPIKE_MULT if is_combo else 1.0)

        dxb, dyb, dzb = bx - px, by - py, bz - (pz + 0.74)
        d3 = math.sqrt(dxb * dxb + dyb * dyb + dzb * dzb)
        exact_apex = (pz >= 1.03 and abs(pvz) <= 2.22 and imp <= 0.005)
        mx_pad = 0.24 if exact_apex else (0.42 + imp * 2.10)
        my_pad = 0.22 if exact_apex else (0.40 + imp * 1.95)

        lo_ox, hi_ox = NET_X + NET_HALF_THICK + PLAYER_R, COURT_X + 2.4 - PLAYER_R
        op_meta = []
        for op in opps:
            og = bool(op.get("on_ground", True))
            orec = bool(op.get("recovering", False))
            obnk = bool(op.get("bonked", False))
            ost = float(op.get("stamina", 85.0))
            ospd = MOVE_SPEED * (0.36 if orec else (0.70 + 0.30 * ost / STAMINA_MAX))
            odiv = og and (not orec) and (not obnk) and (float(op.get("dive_cd", 0.0)) <= 0.05) and (ost >= 16.0)
            ovz, oz = float(op.get("vz", 0.0)), float(op.get("z", 0.0))
            tl = 0.0 if og else max(0.0, (ovz + math.sqrt(max(0.0, ovz * ovz + 2.0 * GRAVITY_PLAYER * oz))) / GRAVITY_PLAYER)
            op_meta.append((op, og, orec, obnk, ospd, odiv, tl, oz, ovz))

        grid: List[Tuple[float, float, float, float, float, float]] = []
        if bx >= 5.75 and bz >= 2.95:
            dxs = max(1.4, 9.6 - bx)
            for ty in (0.28, 0.90, 7.10, 7.72):
                dys = (ty - by) - 0.14 * wy
                ss = -0.88 if ty < 2.0 else 0.88
                for ez in (-0.74, -0.56, -0.41, -0.28):
                    grid.append((dxs, dys, ez * dxs, 1.0, 1.0, ss))

        dxd = max(2.0, 13.8 - bx)
        ez_list = (-0.23, -0.15, -0.08, -0.01, 0.07, 0.16, 0.27) if bz >= 2.55 else (-0.08, 0.01, 0.10, 0.20, 0.32, 0.44)
        for ty in (0.28, 0.95, 2.45, 4.00, 5.55, 7.05, 7.72):
            dyd = (ty - by) - 0.20 * wy
            ss = -0.82 if ty < 2.0 else (0.82 if ty > 6.0 else 0.0)
            for ez in ez_list:
                grid.append((dxd, dyd, ez * dxd, 1.0, 1.0, ss))
            if ty in (0.95, 2.45, 5.55, 7.05):
                for ez in (-0.08, 0.07):
                    grid.append((dxd, dyd, ez * dxd, 0.80, 1.0, ss))

        dxt = max(1.3, 9.2 - bx)
        for ty in (0.60, 4.00, 7.40):
            for ez in (0.04, 0.22):
                grid.append((dxt, (ty - by) - 0.18 * wy, ez * dxt, 0.46, 0.95, 0.0))

        best_sc = -1e9
        best_out: Optional[Tuple[float, float, float, float, float, float]] = None

        for ax0, ay0, az0, pwr, st0, ss0 in grid:
            m0 = math.sqrt(ax0 * ax0 + ay0 * ay0 + az0 * az0)
            ux, uy, uz = ax0 / m0, ay0 / m0, az0 / m0
            ax, ay, az = ux, uy, uz
            if ax < 0.12:
                ax = 0.5
            spd = min(BALL_MAX_SPEED, v_full * pwr)

            if not exact_apex and d3 > 1e-4:
                mp = math.sqrt(ax * ax + ay * ay + az * az)
                ok_p, _, lxp, lyp, _ = _trace_over_net(
                    bx, by, bz, (ax / mp) * spd, (ay / mp) * spd, (az / mp) * spd,
                    st0 * tim, ss0 * tim, wx, wy, limit=105
                )
                if not ok_p or not (NET_X + 0.30 <= lxp <= COURT_X - 0.35 and 0.35 <= lyp <= COURT_Y - 0.35):
                    continue
                ei = max(imp, 0.03)
                ax = ax * (1.0 - ei) + (dxb / d3) * ei
                ay = ay * (1.0 - ei) + (dyb / d3) * ei
                az = az * (1.0 - ei) + (dzb / d3) * ei

            m1 = math.sqrt(ax * ax + ay * ay + az * az)
            ok, lt, lx, ly, pts = _trace_over_net(
                bx, by, bz, (ax / m1) * spd, (ay / m1) * spd, (az / m1) * spd,
                st0 * tim, ss0 * tim, wx, wy, limit=105
            )
            if not ok or not (NET_X + 0.28 <= lx <= COURT_X - mx_pad and my_pad <= ly <= COURT_Y - my_pad):
                continue

            min_gap = 9.0
            for ts, sx, sy, sz in pts:
                for op, og, orec, obnk, ospd, odiv, tl, oz, ovz in op_meta:
                    hr = _rem_horiz_dist(op, sx, sy, ts, lo_x=lo_ox, hi_x=hi_ox)
                    if (not og) and ts <= tl + 0.04:
                        pzt = max(0.0, oz + ovz * ts - 0.5 * GRAVITY_PLAYER * ts * ts)
                        rr = (BLOCK_REACH + 0.16) if sx < 9.65 else (SPIKE_REACH + 0.06)
                        dza = abs(sz - (pzt + 0.74))
                        if dza < rr:
                            gap = (hr - math.sqrt(rr * rr - dza * dza)) / ospd
                            if gap < min_gap:
                                min_gap = gap
                        continue
                    if sz <= 2.15:
                        dzg = abs(sz - 0.74)
                        gap = (hr - math.sqrt(max(0.0, 1.41 * 1.41 - dzg * dzg))) / ospd
                        if gap < min_gap:
                            min_gap = gap
                    if sz <= 1.84 and odiv:
                        dg = min(1.05, 3.25 * min(ts, 0.32))
                        gap = (hr - (1.08 + dg)) / 7.8
                        if gap < min_gap:
                            min_gap = gap
                    if 2.15 < sz <= 3.78 and (not orec):
                        tr = max(0.0, (sz - 2.12) / 7.1) + tl + (0.28 if obnk else 0.0)
                        if ts >= tr - 0.04:
                            rj = (BLOCK_REACH + 0.12) if sx < 9.55 else 0.95
                            gap = max(0.0, hr - rj) / ospd + max(0.0, tr - ts)
                            if gap < min_gap:
                                min_gap = gap
                if min_gap < -0.30:
                    break

            bonus = 4.2 if min_gap > 0.14 else (2.3 if min_gap > 0.04 else 0.0)
            ed = min(lx - NET_X, COURT_X - lx, ly, COURT_Y - ly)
            spen = 0.0 if ed > 0.52 else (0.52 - ed) * (0.45 if exact_apex else 1.15)
            sc = min_gap * 5.6 + bonus - lt * 2.30 - spen
            if sc > best_sc:
                best_sc = sc
                best_out = (ux, uy, uz, pwr, st0, ss0)

        if best_out is not None:
            return best_out

        dxf = max(2.0, 11.8 - bx)
        dyf = (4.0 - by) - 0.24 * wy
        for ezf in (0.08, 0.20, 0.34, -0.05):
            mf = math.sqrt(dxf * dxf + dyf * dyf + (ezf * dxf) ** 2)
            ux, uy, uz = dxf / mf, dyf / mf, (ezf * dxf) / mf
            spdf = min(BALL_MAX_SPEED, v_full * 0.54)
            okf, _, lxf, lyf, _ = _trace_over_net(bx, by, bz, ux * spdf, uy * spdf, uz * spdf, 0.95 * tim, 0.0, wx, wy)
            if okf and NET_X + 0.4 <= lxf <= COURT_X - 0.4 and 0.4 <= lyf <= COURT_Y - 0.4:
                return (ux, uy, uz, 0.54, 0.95, 0.0)
        return (dxf, dyf, 0.22 * dxf, 0.50, 0.95, 0.0)

    @staticmethod
    def _wait_one_step_for_apex(
        me: Dict[str, Any],
        b: Dict[str, Any],
        mx: float, my: float,
        wx: float, wy: float,
    ) -> bool:
        if me["z"] >= 1.05 and me["vz"] <= 2.10:
            return False
        if me["vz"] <= 0.15:
            return False
        px, py, pz = me["x"], me["y"], me["z"]
        pvx, pvy, pvz = me["vx"], me["vy"], me["vz"]
        bx, by, bz = b["x"], b["y"], b["z"]
        bvx, bvy, bvz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]
        vmax = MOVE_SPEED * (0.70 + 0.30 * me["stamina"] / STAMINA_MAX)
        for _ in range(DECISION_SUBSTEPS):
            dvx, dvy = mx * vmax - pvx, my * vmax - pvy
            dvm = math.hypot(dvx, dvy)
            lim = MOVE_ACCEL * SIM_DT
            if dvm > lim:
                dvx *= lim / dvm
                dvy *= lim / dvm
            pvx += dvx
            pvy += dvy
            pvz -= GRAVITY_PLAYER * SIM_DT
            px += pvx * SIM_DT
            py = clamp(py + pvy * SIM_DT, MIN_Y, MAX_Y)
            pz = max(0.0, pz + pvz * SIM_DT)
            if px > MAX_X:
                px, pvx = MAX_X, min(0.0, pvx)
            elif px < MIN_X:
                px, pvx = MIN_X, max(0.0, pvx)
            bx, by, bz, bvx, bvy, bvz, bst, bss, hit_net = step_ball_3d(
                bx, by, bz, bvx, bvy, bvz, bst, bss, wx, wy, SIM_DT
            )
            if hit_net or bx >= NET_X - 0.04:
                return False
            if math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2) <= NATURAL_HIT_R + 0.05:
                return False
        d3_next = math.sqrt((bx - px) ** 2 + (by - py) ** 2 + (bz - (pz + 0.74)) ** 2)
        return (pz >= 0.85) and (px < MAX_X - 0.01) and (d3_next <= SPIKE_REACH - 0.12)

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        slot = int(state["slot"])
        step_num = int(state.get("step", 0))
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        can_touch = bool(state["can_touch"])
        raw_msg = int(state.get("teammate_msg", 0))
        mate_intent, mate_ty = _unpack_msg(raw_msg)

        if raw_msg != 0 or math.hypot(mate["vx"], mate["vy"]) > 0.15 or not mate.get("on_ground", True):
            self._inactive_mate_frames = 0
        elif step_num >= 1:
            self._inactive_mate_frames += 1
        mate_dead = self._inactive_mate_frames >= 2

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

        mate_avoid = (mate["x"] + mate["vx"] * 0.18, mate["y"] + mate["vy"] * 0.18, 1.65)
        mate_pred_y = clamp(mate["y"] + mate["vy"] * 0.20, 0.5, 7.5)
        mate_sep = math.hypot(me["x"] - mate["x"], me["y"] - mate["y"])

        # 1. Forbidden touch -> evade ball & stage for Touch-3 relay or wide-wing defense
        if (not can_touch) or (b["last_touch_team"] == 0 and b["touches_on_side"] >= 3):
            if b["last_touch_team"] == 0 and b["touches_on_side"] == 1:
                tx, ty = 5.10, (5.90 if ly < 4.0 else 2.10)
            else:
                my_low = (mate_pred_y >= 4.0) if abs(mate_pred_y - 4.0) > 0.40 else (slot == 0)
                tx, ty = 4.25, (1.85 if my_low else 6.15)

            dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.72:
                    break
                if z < me["z"] + 2.85 and math.hypot(x - me["x"], y - me["y"]) < 2.08:
                    dodge = True
                    ax, ay = me["x"] - x, me["y"] - y
                    am = math.hypot(ax, ay)
                    if am < 1e-3:
                        ax, ay, am = -1.0, (1.0 if me["y"] >= 4.0 else -1.0), 1.414
                    tx = clamp(x + (ax / am) * 2.45, 0.35, MAX_X)
                    ty = clamp(y + (ay / am) * 2.45, 0.35, COURT_Y - 0.35)
                    break

            mx, my = self._navigate(me, tx, ty, sprint=dodge, avoid=mate_avoid)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 5 if (me["diving"] or me["recovering"]) else 2, ty),
            }

        # 2. Let opponent out-of-bounds balls fly out untouched
        near_tape = any(abs(x - NET_X) < 0.52 and z < NET_H + BALL_R + 0.08 for _, x, _, z, _, _, _ in traj[:45])
        if (
            b["last_touch_team"] == 1
            and not near_tape
            and land_z <= BALL_R + 0.02
            and not (-0.10 <= land_x <= COURT_X + 0.10 and -0.10 <= land_y <= COURT_Y + 0.10)
        ):
            my_low = (mate_pred_y >= 4.0) if abs(mate_pred_y - 4.0) > 0.40 else (slot == 0)
            tx, ty = 4.25, (1.85 if my_low else 6.15)
            dodge = False
            for t, x, y, z, _, _, _ in traj:
                if t > 0.72:
                    break
                if z < 2.90 and math.hypot(x - me["x"], y - me["y"]) < 1.95:
                    dodge = True
                    tx = clamp(me["x"] - 1.7, 0.4, 6.6)
                    ty = clamp(y + (2.35 if me["y"] >= y else -2.35), 0.45, 7.55)
                    break
            mx, my = self._navigate(me, tx, ty, sprint=dodge, avoid=mate_avoid)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 0, ty),
            }

        # 3. Sentinel Stuff-Block & Anti-Tool Evasion
        am_front = (me["x"] > mate["x"]) if abs(me["x"] - mate["x"]) > 0.65 else (slot == 1)
        if b["last_touch_team"] == 1 and (not b["on_my_side"] or b["x"] > 6.85):
            blk_pt: Optional[Tuple[float, float, float, float]] = None
            for t, x, y, z, vx, _, _ in traj:
                if t > 0.42:
                    break
                if 7.20 <= x <= 8.45 and vx < -1.8 and 1.62 <= z <= 3.58:
                    if -0.05 <= land_x <= NET_X + 0.10 and -0.05 <= land_y <= COURT_Y + 0.05:
                        blk_pt = (t, x, y, z)
                    break

            if blk_pt is not None and not me["recovering"] and not me["bonked"]:
                bt, _, by_n, _ = blk_pt
                lat = abs(by_n - me["y"])
                if not me["on_ground"] and abs(me["x"] - NET_X) < 1.65:
                    if lat <= (0.45 + MOVE_SPEED * bt * 0.75):
                        mx, my = self._navigate(me, MAX_X - 0.02, by_n, sprint=True)
                        act_b = "block" if (me["z"] > 0.38 and abs(b["y"] - me["y"]) <= 0.46) else "none"
                    else:
                        ey = clamp(me["y"] + (1.9 if me["y"] >= by_n else -1.9), 0.5, COURT_Y - 0.5)
                        mx, my = self._navigate(me, me["x"] - 0.9, ey, sprint=True)
                        act_b = "none"
                    return {
                        "move_x": mx, "move_y": my, "jump": False, "action": act_b,
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": _pack_partner_msg(step_num, 4, by_n),
                    }
                elif am_front and mate_intent != 4 and me["on_ground"] and lat < 1.60 and me["x"] > 4.9 and mate_sep > 1.45:
                    tx_b, ty_b = MAX_X - 0.02, clamp(by_n, 0.65, COURT_Y - 0.65)
                    mx, my = self._navigate(me, tx_b, ty_b, sprint=True, avoid=mate_avoid)
                    pred_y = clamp(me["y"] + me["vy"] * bt, MIN_Y, MAX_Y)
                    do_j = me["stamina"] >= 18.0 and abs(me["x"] - tx_b) < 0.50 and abs(by_n - pred_y) <= 0.38 and lat <= 0.42 and (0.04 <= bt <= 0.30)
                    return {
                        "move_x": mx, "move_y": my, "jump": do_j, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": -0.3,
                        "power": 1.0, "spin_top": 0.35, "spin_side": 0.0,
                        "msg": _pack_partner_msg(step_num, 4, ty_b),
                    }

        our_ball = (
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

        # 4. Wide-Wing Split Mid-Court Defense (counters both 0.27s sideline cuts & high corner lasers!)
        if not our_ball:
            ohx, ohy, ohz = b["x"], b["y"], b["z"]
            for t, x, y, z, _, _, vz in traj:
                if x >= NET_X and z <= 3.75 and (vz <= 1.6 or t > 0.18):
                    if any(math.hypot(op["x"] - x, op["y"] - y) <= 2.4 + 4.8 * t for op in state["opponents"]):
                        ohx, ohy, ohz = x, y, z
                        break
            tight = (ohx < 8.62 and 1.80 <= ohz <= 3.12 and me["x"] > 5.8)
            if mate_dead:
                tx = clamp(3.90 + wx * 0.22, 2.8, 4.7)
                ty = clamp(4.0 + (ohy - 4.0) * 0.25 + wy * 0.22, 2.2, 5.8)
            elif tight and am_front and mate_intent != 4 and abs(me["y"] - ohy) <= 2.10:
                tx, ty = 6.92, clamp(ohy, 1.20, 6.80)
            else:
                if mate_intent == 4 and mate_ty is not None:
                    my_low = (mate_ty >= 4.0)
                    tx = clamp(3.35 + wx * 0.22, 2.5, 4.15)
                else:
                    my_low = (mate_pred_y >= 4.0) if abs(mate_pred_y - 4.0) > 0.40 else (slot == 0)
                    tx = clamp(3.98 + wx * 0.22, 3.25, 4.55)
                wing_y = 2.02 if my_low else 5.98
                ty = clamp(wing_y + (ohy - 4.0) * 0.15 + wy * 0.20, 1.35, 6.65)

            mx, my = self._navigate(me, tx, ty, sprint=False, avoid=mate_avoid)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 0, ty),
            }

        # 5. Symmetric Kinematic Receiver Agreement (100% synced with `player.py`!)
        mate_can = not (
            b["last_touch_team"] == 0
            and b["last_touch_slot"] == mate["slot"]
            and not b["last_touch_was_block"]
        )
        clx, cly = clamp(lx, 0.0, COURT_X), clamp(ly, 0.0, COURT_Y)
        if (not mate_can) or mate_dead:
            i_receive = True
        else:
            eta_me = _kinematic_eta(me, clx, cly)
            eta_mate = _kinematic_eta(mate, clx, cly)
            if abs(eta_me - eta_mate) <= 0.065:
                i_receive = (slot == 1)
            else:
                i_receive = (eta_me < eta_mate)

        # 6. Off-Ball Staging at x=5.15m for Full-Momentum Combo Run-Up
        if not i_receive:
            if mate_intent == 3 and mate_ty is not None:
                tx, ty = 5.15, clamp(mate_ty, 1.15, 6.85)
            else:
                ty = (5.95 if ly < 4.0 else 2.05) if abs(me["y"] - ly) < 2.25 else clamp(me["y"], 1.35, 6.65)
                tx = 5.15 if b["touches_on_side"] <= 1 else 3.90
            av = (lx, ly, 1.98) if math.hypot(me["x"] - lx, me["y"] - ly) < math.hypot(me["x"] - mate["x"], me["y"] - mate["y"]) else mate_avoid
            mx, my = self._navigate(me, tx, ty, sprint=False, avoid=av)
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.85, "spin_top": 0.5, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 0, ty),
            }

        # 7. Active Playmaker / Co-Terminator Execution
        touches_before = int(b["touches_on_side"]) if b["last_touch_team"] == 0 else 0
        is_serve_toss = (b["last_touch_team"] == -1 and state.get("is_serving_team", False))

        vz_j = JUMP_VZ * (0.80 + 0.20 * (me["stamina"] / STAMINA_MAX))
        t_ap = vz_j / GRAVITY_PLAYER
        z_ap = 0.5 * vz_j * t_ap
        ideal_bz = z_ap + 1.90
        max_bz = z_ap + 2.04

        # Backcourt-to-Net 3-Touch Relay: if Touch 2 is trapped deep (x < 3.85m) and Ace is healthy,
        # set Touch 2 to the net instead of hitting a low-percentage back-row spike!
        mate_healthy_for_relay = (not mate_dead) and (not mate["recovering"]) and (not mate["bonked"]) and (mate["stamina"] >= 24.0)
        min_spike_x = 1.4 if mate_dead else ((3.65 if mate_healthy_for_relay else 2.4) if touches_before == 1 else 1.6)

        allow_overpass_slam = (
            touches_before == 0
            and not is_serve_toss
            and b["last_touch_team"] == 1
            and lx > 6.45
            and (not me["on_ground"] or all(math.hypot(op["x"] - 9.2, op["y"] - ly) > 3.0 for op in state["opponents"]))
        )

        spike_win: Optional[Tuple[float, float, float, float]] = None
        if mate_dead or touches_before >= 1 or allow_overpass_slam:
            req_x = 6.35 if (touches_before == 0 and not mate_dead) else min_spike_x
            best_sc = -1e9
            for t, x, y, z, _, _, vz in traj:
                if x < req_x or x > 7.88 or y < MIN_Y - 0.3 or y > MAX_Y + 0.3:
                    continue
                if 2.04 <= z <= max_bz and (vz <= 1.25 or (touches_before == 2 and t < 0.28)):
                    if me["on_ground"]:
                        if me["recovering"] or me["bonked"] or me["stamina"] < 14.0:
                            continue
                        cx = min(x, MAX_X - 0.04)
                        rem = _rem_horiz_dist(me, cx, y, t)
                        dz_a = abs(z - (z_ap + 0.74))
                        h_lim = math.sqrt(max(0.16, (SPIKE_REACH - 0.10) ** 2 - min(1.24, dz_a) ** 2))
                        if t >= 0.17 and rem <= h_lim and abs(x - cx) <= h_lim:
                            sc = -abs(z - ideal_bz) * 1.35 + x * 0.42 - (0.45 if vz > 0.25 else 0.0) - t * 0.18
                            if sc > best_sc:
                                best_sc = sc
                                spike_win = (t, x, y, z)
                    else:
                        pzt = me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t
                        if pzt > 0.38:
                            rem_a = _rem_horiz_dist(me, x, y, t)
                            dza = abs(z - (pzt + 0.74))
                            if math.hypot(rem_a, dza) <= SPIKE_REACH - 0.04:
                                sc = -math.hypot(rem_a, dza) - abs(me["vz"] - GRAVITY_PLAYER * t) * 0.16
                                if sc > best_sc:
                                    best_sc = sc
                                    spike_win = (t, x, y, z)

        if spike_win is not None:
            st, sx, sy, sz = spike_win
            cpx = clamp(sx - 0.16, 0.75, MAX_X - 0.06)
            tsy = clamp(sy, MIN_Y, MAX_Y)

            if not me["on_ground"]:
                if me["x"] + me["vx"] * max(0.067, st) > MAX_X - 0.015:
                    mx, my = self._navigate(me, MAX_X - 0.05, tsy, sprint=True)
                else:
                    drx = min(MAX_X, max(cpx + 0.32, me["x"] + 0.35)) - me["x"]
                    dry = tsy - (me["y"] + me["vy"] * 0.065)
                    drm = math.hypot(drx, dry)
                    mx, my = (drx / drm, dry / drm) if drm > 1e-4 else (1.0, 0.0)

                hp = self._substep_hit(me, b, mx, my, wx, wy, reach=SPIKE_REACH)
                if hp is not None:
                    _, hbx, hby, hbz, hpx, hpy, hpz, hpvx, hpvy, hpvz = hp
                    if hpz > 0.38 and hbx < NET_X + 0.05:
                        if self._wait_one_step_for_apex(me, b, mx, my, wx, wy):
                            return {
                                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                                "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                                "msg": _pack_partner_msg(step_num, 6, tsy),
                            }
                        ax, ay, az, pwr, s_top, s_side = self._compute_kill_spike(
                            state, hbx, hby, hbz, hpx, hpy, hpz, hpvx, hpvy, hpvz
                        )
                        return {
                            "move_x": mx, "move_y": my, "jump": False, "action": "spike",
                            "aim_x": ax, "aim_y": ay, "aim_z": az,
                            "power": pwr, "spin_top": s_top, "spin_side": s_side,
                            "msg": _pack_partner_msg(step_num, 6, tsy),
                        }
                return {
                    "move_x": mx, "move_y": my, "jump": False, "action": "none",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                    "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                    "msg": _pack_partner_msg(step_num, 6, tsy),
                }

            vmax_now = MOVE_SPEED * (0.70 + 0.30 * (me["stamina"] / STAMINA_MAX))
            t_af = vmax_now / MOVE_ACCEL
            d_af = 0.5 * MOVE_ACCEL * t_af * t_af
            d_run = max(0.0, cpx - me["x"])
            t_need = math.sqrt(2.0 * d_run / MOVE_ACCEL) if d_run <= d_af else (t_af + (d_run - d_af) / vmax_now)

            if st > max(t_ap + 0.045, t_need + 0.035):
                mx, my = self._navigate(me, clamp(cpx - 1.98, 0.65, 5.35), tsy, sprint=False, avoid=mate_avoid if st > 0.65 else None)
                do_jump = False
            else:
                rx = clamp(cpx + 0.35, 0.85, MAX_X) - me["x"]
                ry = tsy - (me["y"] + me["vy"] * 0.065)
                rm = math.hypot(rx, ry)
                mx, my = (rx / rm, ry / rm) if rm > 1e-4 else (1.0, 0.0)
                pz_s = max(0.0, vz_j * st - 0.5 * GRAVITY_PLAYER * st * st)
                pvz_s = vz_j - GRAVITY_PLAYER * st
                d3_s = math.hypot(_rem_horiz_dist(me, sx, sy, st), sz - (pz_s + 0.74))
                do_jump = (
                    (0.24 <= st <= 0.46 and pz_s >= 1.05 and abs(pvz_s) <= 2.18 and d3_s <= SPIKE_REACH - 0.14 and (mate_sep > 1.35 or touches_before == 2))
                    or (touches_before == 2 and 0.15 <= st < 0.28 and pz_s >= 0.55 and d3_s <= SPIKE_REACH - 0.10)
                )
            return {
                "move_x": mx, "move_y": my, "jump": do_jump, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.0,
                "power": 1.0, "spin_top": 0.95, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 6, tsy),
            }

        # 8. Ground Set -> Mid-Air Jump-Set Laser Dig -> Multi-Angle 60Hz Sand-Dive
        centered: Optional[Tuple[float, float, float, float]] = None
        reachable: Optional[Tuple[float, float, float, float]] = None
        if me["on_ground"]:
            for t, x, y, z, _, _, vz in traj:
                if x > 7.92:
                    continue
                dz = z - 0.74
                if abs(dz) >= 1.33:
                    continue
                hr = math.sqrt(max(0.0, 1.34 * 1.34 - dz * dz))
                rem = _rem_horiz_dist(me, x, y, t)
                if rem <= hr - 0.05:
                    if reachable is None:
                        reachable = (x, y, z, t)
                    if vz <= 0.6 and rem <= 0.28 and 0.90 <= z <= 1.62:
                        centered = (x, y, z, t)
                        break

        pick = centered or reachable
        must_save = (
            (b["last_touch_team"] == 0)
            or (b["last_touch_team"] == -1)
            or (-0.12 <= land_x <= NET_X + 0.05 and -0.12 <= land_y <= COURT_Y + 0.12)
        )

        def emit_set(hbx: float, hby: float, hbz: float, mxs: float, mys: float) -> Dict[str, Any]:
            if touches_before <= 1 and not mate_dead:
                sty = self._choose_weak_side_set_y(state, hbx, hby)
                stx = clamp(hbx + 4.40, 6.55, 7.22)
                axs, ays, azs, pwrs = self._compute_set_command(hbx, hby, hbz, stx, sty, 3.68, wx, wy, over_net=False)
                return {
                    "move_x": mxs, "move_y": mys, "jump": False, "action": "set",
                    "aim_x": axs, "aim_y": ays, "aim_z": azs,
                    "power": pwrs, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": _pack_partner_msg(step_num, 3, sty),
                }
            axo, ayo, azo, pwro = self._compute_corner_lob(state, hbx, hby, hbz)
            return {
                "move_x": mxs, "move_y": mys, "jump": False, "action": "set",
                "aim_x": axo, "aim_y": ayo, "aim_z": azo,
                "power": pwro, "spin_top": 0.0, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, 1, hby),
            }

        if pick is None and must_save and not me["recovering"] and not me["bonked"]:
            jpt: Optional[Tuple[float, float, float, float]] = None
            if not me["on_ground"]:
                for t, x, y, z, _, _, _ in traj:
                    if t > 0.50 or x > 7.75:
                        continue
                    pzt = max(0.0, me["z"] + me["vz"] * t - 0.5 * GRAVITY_PLAYER * t * t)
                    if math.hypot(_rem_horiz_dist(me, x, y, t), z - (pzt + 0.74)) <= SPIKE_REACH - 0.04:
                        jpt = (x, y, z, t)
                        break
                if jpt is not None:
                    mxj, myj = self._navigate(me, jpt[0], jpt[1], sprint=True)
                    hpj = self._substep_hit(me, b, mxj, myj, wx, wy, reach=SPIKE_REACH)
                    if hpj is not None:
                        return emit_set(hpj[1], hpj[2], hpj[3], mxj, myj)
                    return {
                        "move_x": mxj, "move_y": myj, "jump": False, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 1.0,
                        "power": 0.75, "spin_top": 0.0, "spin_side": 0.0,
                        "msg": _pack_partner_msg(step_num, 1, jpt[1]),
                    }
            elif me["stamina"] >= 18.0 and mate_sep > 1.45:
                for t, x, y, z, _, _, _ in traj:
                    if t < 0.10 or t > 0.32 or x > 6.85 or z < 2.18 or z > 3.55:
                        continue
                    rem_jh = _rem_horiz_dist(me, x, y, t)
                    if rem_jh > 0.68:
                        continue
                    pzt = max(0.0, vz_j * t - 0.5 * GRAVITY_PLAYER * t * t)
                    if math.hypot(rem_jh, z - (pzt + 0.74)) <= SPIKE_REACH - 0.14:
                        jpt = (x, y, z, t)
                        break
                if jpt is not None:
                    mxj, myj = self._navigate(me, jpt[0], jpt[1], sprint=True, avoid=mate_avoid)
                    return {
                        "move_x": mxj, "move_y": myj, "jump": True, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 1.0,
                        "power": 0.75, "spin_top": 0.0, "spin_side": 0.0,
                        "msg": _pack_partner_msg(step_num, 1, jpt[1]),
                    }

        if (
            pick is None
            and must_save
            and me["on_ground"]
            and not me["recovering"]
            and me["dive_cd"] <= 0.0
            and me["stamina"] >= 16.0
            and land_t <= 0.52
            and (touches_before < 2 or b["x"] > 6.3)
        ):
            dvec = _search_dive_vector(me, traj)
            if dvec is not None:
                return {
                    "move_x": dvec[0], "move_y": dvec[1], "jump": False, "action": "dive",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.8,
                    "power": 0.85, "spin_top": 0.0, "spin_side": 0.0,
                    "msg": _pack_partner_msg(step_num, 5, land_y),
                }

        ix, iy, _, it = pick if pick is not None else (land_x, land_y, 0.8, land_t)
        mx, my = self._navigate(me, ix, iy, sprint=True, avoid=mate_avoid if it > 0.34 else None)
        hp = self._substep_hit(me, b, mx, my, wx, wy, reach=SPIKE_REACH) if not me["recovering"] else None
        if hp is not None:
            return emit_set(hp[1], hp[2], hp[3], mx, my)

        if touches_before <= 1 and not mate_dead:
            sty = self._choose_weak_side_set_y(state, b["x"], iy)
            code = 3 if it <= 0.32 else 1
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 6.9 - b["x"], "aim_y": sty - b["y"], "aim_z": 1.2,
                "power": 0.60, "spin_top": 0.0, "spin_side": 0.0,
                "msg": _pack_partner_msg(step_num, code, sty if code == 3 else iy),
            }

        return {
            "move_x": mx, "move_y": my, "jump": False, "action": "none",
            "aim_x": 12.5 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 1.0,
            "power": 0.85, "spin_top": 0.0, "spin_side": 0.0,
            "msg": _pack_partner_msg(step_num, 1, iy),
        }
