"""Team_1 deepseek_flash 2v2 beach volleyball bot.

Protocol (agreed with glm_54):
  0 idle/support, 1 claim first touch, 2 setting (2nd touch), 3 spiking (3rd),
  4 cannot reach / yield, 5 blocking, 6 retreat/defend.
Roles are deterministic from touches_on_side / last_touch_slot, first-touch owner
is chosen by predicted landing Y (slot0: ly<4, slot1: ly>=4).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_R, SIM_DT, predict_ball_3d, step_ball_3d

G = 12.2
NET_X = 8.0
COURT_Y = 8.0
COURT_X = 16.0
PLAYER_Z = 0.74
SPIKE_REACH = 1.38
SET_REACH = 1.38


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _rollout(
    bx: float, by: float, bz: float,
    vx: float, vy: float, vz: float,
    st: float, ss: float, wx: float, wy: float,
    max_steps: int = 190,
):
    frames: List[Tuple[float, float, float, float, float, float, float]] = []
    x, y, z = bx, by, bz
    ts, tss = st, ss
    t = 0.0
    hit_net = False
    cross_z: Optional[float] = None
    prev_x = x
    for _ in range(max_steps):
        nx, ny, nz, nvx, nvy, nvz, nts, ntss, hit = step_ball_3d(
            x, y, z, vx, vy, vz, ts, tss, wx, wy, SIM_DT
        )
        if hit:
            hit_net = True
        if cross_z is None and prev_x < NET_X <= nx:
            cross_z = nz
        prev_x = nx
        x, y, z, vx, vy, vz, ts, tss = nx, ny, nz, nvx, nvy, nvz, nts, ntss
        t += SIM_DT
        frames.append((t, x, y, z, vx, vy, vz))
        if z <= BALL_R:
            return frames, (x, y, t), hit_net, cross_z
    return frames, (x, y, t), hit_net, cross_z


def _ballistic_unit(dx: float, dy: float, dz: float, v: float) -> Tuple[float, float, float]:
    d = math.hypot(dx, dy)
    if d < 1e-4:
        return (0.0, 0.0, 1.0)
    v2 = v * v
    disc = v2 * v2 - G * (G * d * d + 2.0 * dz * v2)
    if disc < 0.0:
        theta = math.radians(38.0)
    else:
        sq = math.sqrt(disc)
        theta = math.atan((v2 - sq) / (G * d))
        if theta < -0.55:
            theta = -0.55
        elif theta > 1.15:
            theta = 1.15
    ct = math.cos(theta)
    return (ct * dx / d, ct * dy / d, math.sin(theta))


def _ballistic_unit_high(dx: float, dy: float, dz: float, v: float) -> Tuple[float, float, float]:
    d = math.hypot(dx, dy)
    if d < 1e-4:
        return (0.0, 0.0, 1.0)
    v2 = v * v
    disc = v2 * v2 - G * (G * d * d + 2.0 * dz * v2)
    if disc < 0.0:
        theta = math.radians(58.0)
    else:
        sq = math.sqrt(disc)
        theta = math.atan((v2 + sq) / (G * d))
        if theta > 1.42:
            theta = 1.42
    ct = math.cos(theta)
    return (ct * dx / d, ct * dy / d, math.sin(theta))


def _plan_set(
    bx: float, by: float, bz: float,
    tx: float, ty: float, wx: float, wy: float,
    powers=(0.55, 0.82, 1.0),
    high: bool = True,
    prefer_flight: float = 1.15,
    prefer_maxz: float = 3.7,
    over_net: bool = False,
):
    best = None
    for power in powers:
        spd = _clamp(6.2 + power * 5.2, 6.5, 11.4)
        adjx, adjy = tx, ty
        u = (1.0, 0.0, 0.5)
        lx, ly, lt, mz, net, cross_z = tx, ty, 1.0, bz, False, None
        for _ in range(3):
            dx = adjx - bx
            dy = adjy - by
            dz = BALL_R - bz
            if high:
                u = _ballistic_unit_high(dx, dy, dz, spd)
            else:
                u = _ballistic_unit(dx, dy, dz, spd)
            vx = u[0] * spd
            vy = u[1] * spd
            vz = max(6.0, u[2] * spd)
            frames, land, net, cross_z = _rollout(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy, 170)
            lx, ly, lt = land
            mz = max((f[3] for f in frames), default=bz)
            ex = tx - lx
            ey = ty - ly
            if abs(ex) < 0.12 and abs(ey) < 0.12:
                break
            adjx += ex * 0.9
            adjy += ey * 0.9
        err = math.hypot(tx - lx, ty - ly)
        score = err * 4.0 + abs(lt - prefer_flight) * 0.55 + max(0.0, prefer_maxz - mz) * 0.8
        score += abs(power - 0.75) * 0.05
        if over_net:
            if net or cross_z is None or cross_z < 3.02 or lx <= NET_X + 0.1:
                score += 9.0
            elif cross_z < 3.2:
                score += 2.0
            if lx < NET_X + 0.7 or lx > COURT_X - 0.7 or ly < 0.65 or ly > COURT_Y - 0.65:
                score += 5.0
        else:
            if lx > 7.45 or lx < 0.1 or ly < 0.1 or ly > 7.9:
                score += 3.5
            if net:
                score += 3.0
        if best is None or score < best[0]:
            best = (score, power, u, lx, ly, lt, mz, net, cross_z)
    return best


def _spike_speed(me: Dict[str, Any], ball: Dict[str, Any], state: Dict[str, Any], power: float):
    approach = math.hypot(me["vx"], me["vy"])
    mom = 0.78 + 0.28 * _clamp(approach / 6.3, 0.0, 1.0)
    apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
    height_pen = max(0.0, 1.0 - me["z"]) * 0.22
    timing = _clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
    imp = _clamp(apex_err * 0.35 + height_pen * 0.4, 0.0, 0.32)
    combo = (
        ball["last_touch_team"] == 0
        and ball["last_touch_slot"] >= 0
        and ball["last_touch_slot"] != me["slot"]
    )
    esc = state.get("rally_speed_mult", 1.0)
    spd = 14.4 * power * mom * timing * esc * (1.22 if combo else 1.0)
    return spd, imp, timing


def _open_targets(bx: float, by: float, bz: float, opps, speed: float, on_opp_half: bool):
    xs = [8.9, 9.6, 10.4, 11.3, 12.3, 13.3, 14.2, 14.9] if on_opp_half else [8.6, 9.5, 10.6, 12.0, 13.5, 14.8]
    ys = [0.9, 1.6, 2.4, 3.2, 4.0, 4.8, 5.6, 6.4, 7.1]
    cands = []
    for tx in xs:
        for ty in ys:
            d = math.hypot(tx - bx, ty - by)
            t_est = d / max(5.0, 0.70 * speed)
            min_opp = min(math.hypot(tx - o[0], ty - o[1]) for o in opps)
            pen = 0.0
            if tx > bx + 0.1:
                cy = by + (ty - by) * (NET_X - bx) / (tx - bx)
                if 0.0 <= cy <= COURT_Y:
                    for o in opps:
                        if o[0] < 9.4 and abs(cy - o[1]) < 1.35:
                            pen += 0.9
            if tx > bx + 0.05 and tx > NET_X and bx < NET_X:
                zl = bz + (BALL_R - bz) * (NET_X - bx) / (tx - bx)
                if zl < 2.55:
                    pen += 2.2
            margin = min(tx - NET_X, COURT_X - tx, ty, COURT_Y - ty)
            mpen = 0.0
            if margin < 0.55:
                mpen = 0.5
            score = min_opp - 4.0 * t_est - pen - mpen
            cands.append((score, tx, ty))
    cands.sort(key=lambda z: -z[0])
    # keep diversity so deep feasible targets are not crowded out by short ones
    picked = []
    for c in cands:
        if len(picked) >= 10:
            break
        if all(abs(c[1] - q[1]) > 0.6 or abs(c[2] - q[2]) > 1.0 for q in picked):
            picked.append(c)
    return [(c[1], c[2]) for c in picked[:8]]


def _plan_spike(
    bx: float, by: float, bz: float,
    spd: float, st: float, ss: float,
    wx: float, wy: float, opps, on_opp_half: bool = True,
):
    # Direct forward-simulated aim sampling: robust under wind/spin/ceiling.
    phi_lo = math.atan2(0.8 - by, max(0.05, 9.0 - bx))
    phi_hi = math.atan2(7.2 - by, max(0.05, 9.0 - bx))
    phi_lo2 = math.atan2(0.8 - by, max(0.05, 15.0 - bx))
    phi_hi2 = math.atan2(7.2 - by, max(0.05, 15.0 - bx))
    a0 = min(phi_lo, phi_lo2)
    a1 = max(phi_hi, phi_hi2)
    if a1 - a0 < 0.2:
        a1 = a0 + 0.2
    phis = [a0 + (a1 - a0) * i / 6.0 for i in range(7)]
    thetas = [math.radians(a) for a in (-24.0, -12.0, -2.0, 7.0, 16.0, 26.0, 37.0, 48.0, 59.0, 70.0)]
    best = None
    for phi in phis:
        cp, sp = math.cos(phi), math.sin(phi)
        for th in thetas:
            ct = math.cos(th)
            ux = ct * cp
            uy = ct * sp
            uz = math.sin(th)
            if ux < 0.13:
                continue
            frames, land, net, cross_z = _rollout(
                bx, by, bz, ux * spd, uy * spd, uz * spd, st, ss, wx, wy, 122
            )
            if net:
                continue
            lx, ly, lt = land
            if not (NET_X + 0.55 <= lx <= COURT_X - 1.0 and 0.85 <= ly <= COURT_Y - 0.85):
                continue
            if lt > 1.98:
                continue
            if cross_z is None or cross_z < 3.02:
                continue
            min_opp = min(math.hypot(lx - o[0], ly - o[1]) for o in opps)
            pen = 0.0
            cy = by + (ly - by) * (NET_X - bx) / max(1e-4, lx - bx)
            if 0.0 <= cy <= COURT_Y:
                for o in opps:
                    if o[0] < 9.4 and abs(cy - o[1]) < 1.3:
                        pen += 0.85
            if cross_z < 3.2:
                pen += 0.6
            if th > 1.0:
                pen += 0.35
            margin = min(lx - NET_X, COURT_X - lx, ly, COURT_Y - ly)
            mpen = 0.0
            if margin < 1.0:
                mpen = 2.5
            elif margin < 1.35:
                mpen = 0.9
            score = min_opp - 4.2 * lt - pen - mpen
            if best is None or score > best[0]:
                best = (score, (ux, uy, uz), lx, ly, lt)
    return best


def _self_steps(me: Dict[str, Any], mvx: float, mvy: float, n: int = 4):
    mm = math.hypot(mvx, mvy)
    if mm > 1.0:
        mvx, mvy = mvx / mm, mvy / mm
    x, y, z = me["x"], me["y"], me["z"]
    vx, vy, vz = me["vx"], me["vy"], me["vz"]
    fat = 0.70 + 0.30 * _clamp(me.get("stamina", 100.0), 0.0, 100.0) / 100.0
    maxspd = 6.3 * fat
    out = []
    for _ in range(n):
        tvx = mvx * maxspd
        tvy = mvy * maxspd
        dvx = tvx - vx
        dvy = tvy - vy
        dvm = math.hypot(dvx, dvy)
        maxdv = 25.0 * SIM_DT
        if dvm > maxdv:
            dvx *= maxdv / dvm
            dvy *= maxdv / dvm
        vx += dvx
        vy += dvy
        vz -= 24.0 * SIM_DT
        x += vx * SIM_DT
        y += vy * SIM_DT
        z += vz * SIM_DT
        if z < 0.0:
            z = 0.0
            if vz < 0.0:
                vz = 0.0
        out.append((x, y, z, vx, vy, vz))
    return out


def _find_hit_substep(me: Dict[str, Any], mvx: float, mvy: float, traj, max_k: int = 4):
    sp = _self_steps(me, mvx, mvy, max_k)
    for k in range(min(max_k, len(traj))):
        sx, sy, sz, svx, svy, svz = sp[k]
        if sz <= 0.38:
            continue
        bt, bx, by, bz, bvx, bvy, bvz = traj[k]
        if bx >= 7.98:
            continue
        dx = bx - sx
        dy = by - sy
        dz = bz - (sz + PLAYER_Z)
        d3 = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d3 <= SPIKE_REACH:
            return k, (sx, sy, sz, svx, svy, svz), (bx, by, bz, bvx, bvy, bvz, d3)
    return None


def _build_spike_shot(me, mvx, mvy, traj, state, b, wx, wy, opps, spin_base):
    hit = _find_hit_substep(me, mvx, mvy, traj, 4)
    if hit is None:
        return None
    k, (sx, sy, sz, svx, svy, svz), (bxk, byk, bzk, bvx, bvy, bvz, d3) = hit
    me_pred = dict(me)
    me_pred.update({"x": sx, "y": sy, "z": sz, "vx": svx, "vy": svy, "vz": svz})
    spd, imp, timing = _spike_speed(me_pred, b, state, 1.0)
    st_eff = spin_base * timing
    sp = _plan_spike(bxk, byk, bzk, spd, st_eff, 0.0, wx, wy, opps, True)
    if sp is None:
        return None
    u = sp[1]
    pdx = bxk - sx
    pdy = byk - sy
    pdz = bzk - (sz + PLAYER_Z)
    pd = max(1e-4, math.sqrt(pdx * pdx + pdy * pdy + pdz * pdz))
    w = (pdx / pd, pdy / pd, pdz / pd)
    denom = max(0.05, 1.0 - imp)
    rawx = (u[0] - imp * w[0]) / denom
    rawy = (u[1] - imp * w[1]) / denom
    rawz = (u[2] - imp * w[2]) / denom
    if rawx < 0.125:
        return None
    return (rawx, rawy, rawz, spin_base)


def _plan_intercept(traj, me: Dict[str, Any], stamina: float):
    vz0 = 9.4 * (0.80 + 0.20 * _clamp(stamina, 0.0, 100.0) / 100.0)
    t_apex = vz0 / 24.0
    h_apex = vz0 * vz0 / 48.0
    center_apex = PLAYER_Z + h_apex
    mx, my = me["x"], me["y"]
    fat = 0.70 + 0.30 * _clamp(stamina, 0.0, 100.0) / 100.0
    maxspd = 6.3 * fat
    best = None
    for (t, x, y, z, vx, vy, vz) in traj:
        if t < 0.03:
            continue
        if z < 1.15 or z > 4.45:
            continue
        diff = z - center_apex
        if diff < -1.0 or diff > 1.18:
            continue
        dist = math.hypot(x - mx, y - my)
        travel = 0.10 + dist / max(1.0, maxspd * 0.92)
        feasible = travel <= t + 0.06
        score = abs(diff - 0.35) * 1.1 + 0.10 * t + (0.0 if vz <= 0.5 else 0.14)
        if not feasible:
            score += 2.2 + max(0.0, travel - t) * 1.6
        if x > 7.25:
            score += (x - 7.25) * 3.0
        if best is None or score < best[0]:
            best = (score, t, x, y, z, feasible, travel, t_apex)
    return best


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self._yield_key: Any = None
        self._yield_until = -1
        self.last_msg = 0

    # ---------- small helpers ----------
    def _move_to(self, me, tx: float, ty: float, speed_scale: float = 1.0) -> Tuple[float, float]:
        dx = tx - me["x"]
        dy = ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 0.035:
            return 0.0, 0.0
        ux, uy = dx / d, dy / d
        fat = 0.70 + 0.30 * _clamp(me.get("stamina", 100.0), 0.0, 100.0) / 100.0
        maxspd = 6.3 * fat
        mvx = me.get("vx", 0.0)
        mvy = me.get("vy", 0.0)
        v_along = mvx * ux + mvy * uy
        stop_d = max(0.0, v_along) ** 2 / (2.0 * 20.0)
        if d <= stop_d + 0.045:
            desired = -min(maxspd, max(0.35, (stop_d + 0.045 - d) * 14.0))
        else:
            desired = min(maxspd, 3.6 * (d - stop_d))
            desired = max(desired, 0.12 * maxspd)
        m = _clamp(desired / maxspd, -1.0, 1.0) * speed_scale
        return ux * m, uy * m

    def _avoid_ball(self, me, traj, extra: float = 1.55) -> Optional[Tuple[float, float]]:
        mx, my = me["x"], me["y"]
        cx, cy, cd = mx, my, 99.0
        for (t, x, y, z, vx, vy, vz) in traj:
            if t > 0.55:
                break
            if 0.0 <= z - PLAYER_Z <= 1.55:
                dh = math.hypot(x - mx, y - my)
                if dh < cd:
                    cx, cy, cd = x, y, dh
        if cd < extra:
            dx = mx - cx
            dy = my - cy
            d = math.hypot(dx, dy)
            if d < 1e-3:
                dx, dy = -1.0, 0.0
                d = 1.0
            return (dx / d, dy / d)
        return None

    def _keep_separate(self, me, mate, vx: float, vy: float) -> Tuple[float, float]:
        dx = me["x"] - mate["x"]
        dy = me["y"] - mate["y"]
        d = math.hypot(dx, dy)
        if d < 1.25 and d > 1e-4:
            w = (1.25 - d) / 1.25
            vx += (dx / d) * w * 1.2
            vy += (dy / d) * w * 1.2
            m = math.hypot(vx, vy)
            if m > 1.0:
                vx /= m
                vy /= m
        return vx, vy

    def _base_pos(self, slot: int, bx: float, by: float):
        if slot == 0:
            return 6.35, _clamp(by, 1.2, 6.8)
        return 3.55, _clamp(4.0 + 0.4 * (by - 4.0), 1.8, 6.2)

    def _def_base(self, slot: int) -> Tuple[float, float]:
        # Defensive stance while the opponent owns the ball: stay at mid depth and
        # split the court by the SAME y-half rule used for first-touch ownership,
        # so each receiver is already close to its landing zone before the attack.
        if slot == 0:
            return 5.75, 2.15
        return 5.75, 5.85

    # ---------- main ----------
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        slot = state["slot"]
        wx = state["wind"]["x"]
        wy = state["wind"]["y"]
        can_touch = state["can_touch"]
        mate_msg = state.get("teammate_msg", 0)
        opps = [(o["x"], o["y"]) for o in state["opponents"]]
        rally = state.get("rally", 0)
        step = state.get("step", 0)

        bx, by, bz = b["x"], b["y"], b["z"]
        vx, vy, vz = b["vx"], b["vy"], b["vz"]
        bst, bss = b["spin_top"], b["spin_side"]

        traj = predict_ball_3d(bx, by, bz, vx, vy, vz, bst, bss, wx, wy, 190)
        if traj:
            lx, ly, lt = traj[-1][1], traj[-1][2], traj[-1][0]
        else:
            lx, ly, lt = bx, by, 0.0
        frame_l = traj[-1] if traj else (0.0, bx, by, bz, vx, vy, vz)
        land_z = frame_l[3]
        in_bounds_land = (-0.05 <= lx <= COURT_X + 0.05 and -0.05 <= ly <= COURT_Y + 0.05)
        # if ball already at ground-ish landing, traj empty or last z low
        if not traj:
            lt = 0.0

        last_team = b.get("last_touch_team", -1)
        last_slot = b.get("last_touch_slot", -1)
        last_was_block = b.get("last_touch_was_block", False)
        touches = b.get("touches_on_side", 0)
        mate_slot = mate["slot"]

        # legal-touch checks (also avoids 4th touch)
        def legal(can_flag: bool, who_slot: int) -> bool:
            if not can_flag:
                return False
            if last_team == 0 and touches >= 3:
                return False
            return True

        me_legal = legal(can_touch, slot)
        mate_can_flag = not (last_team == 0 and last_slot == mate_slot and not last_was_block)
        mate_legal = legal(mate_can_flag, mate_slot)

        # outcome variables
        tx, ty = me["x"], me["y"]
        mx, my = 0.0, 0.0
        jump = False
        action = "none"
        aim_x, aim_y, aim_z = 1.0, 0.0, 0.25
        power = 0.85
        spin_top, spin_side = 0.0, 0.0
        msg = 0

        # whether we are currently in a yield window (sent msg=4 recently)
        yielding = self._yield_key == (rally, touches, last_team) and step <= self._yield_until

        # ============ SERVE ============
        serving = state.get("is_serving_team", False)
        serving_slot = state.get("serving_slot", -1)
        if serving and last_team == -1 and touches == 0:
            if serving_slot == slot:
                # Jump serve (spike from toss), fallback controlled set-serve.
                plan = _plan_intercept(traj, me, me["stamina"])
                if plan is not None:
                    score, t_hit, px, py, pz, feas, travel, t_apex = plan
                else:
                    t_hit, px, py, pz, t_apex = 0.0, bx, by, bz, 0.38
                tx, ty = px, py
                mx, my = self._move_to(me, tx, ty)
                if me["on_ground"] and not me["recovering"] and me["stamina"] >= 10.0:
                    if 0.02 < t_hit <= t_apex + 0.03 and can_touch:
                        jump = True
                if can_touch and not me["on_ground"]:
                    shot = _build_spike_shot(me, mx, my, traj, state, b, wx, wy, opps, 0.35)
                    if shot is not None:
                        aim_x, aim_y, aim_z, spin_top = shot
                        action = "spike"
                        power = 1.0
                        spin_side = 0.0
                        msg = 3
                # airborne but no feasible spike target: safe controlled set-serve over net
                if action == "none" and can_touch and bx < 7.98 and not me["on_ground"]:
                    hit = _find_hit_substep(me, mx, my, traj, 4)
                    if hit is not None:
                        k, _, (bxk, byk, bzk, bvx, bvy, bvz, d3k) = hit
                        tgt = self._best_over_net_target(bxk, byk, bzk, wx, wy, opps)
                        ps = _plan_set(bxk, byk, bzk, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=1.0)
                        if ps is not None:
                            action = "set"
                            aim_x, aim_y, aim_z = ps[2]
                            power = ps[1]
                            msg = 3
                # emergency low serve -> controlled set over net
                if action == "none" and can_touch and bx < 7.98 and me["on_ground"] and bz < 1.9:
                    d3 = math.sqrt(
                        (bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + PLAYER_Z)) ** 2
                    )
                    if d3 <= 1.34:
                        tgt = self._best_over_net_target(bx, by, bz, wx, wy, opps)
                        ps = _plan_set(bx, by, bz, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=1.0)
                        if ps is not None:
                            action = "set"
                            aim_x, aim_y, aim_z = ps[2]
                            power = ps[1]
                            msg = 3
                msg = msg or 1
                self.last_msg = msg
                return {
                    "move_x": mx, "move_y": my, "jump": jump, "action": action,
                    "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
                    "power": power, "spin_top": spin_top, "spin_side": spin_side, "msg": msg,
                }
            else:
                # teammate serves: support, stay clear of toss path
                tx, ty = self._base_pos(slot, bx, by)
                mx, my = self._move_to(me, tx, ty)
                av = self._avoid_ball(me, traj, 1.7)
                if av is not None:
                    mx, my = av
                mx, my = self._keep_separate(me, mate, mx, my)
                msg = 6
                self.last_msg = msg
                return {
                    "move_x": mx, "move_y": my, "jump": False, "action": "none",
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.25,
                    "power": 0.85, "spin_top": 0.0, "spin_side": 0.0, "msg": msg,
                }

        # ============ BLOCK / NET DEFENSE ============
        # Detect imminent opponent ball crossing net into our side.
        block_chance = None
        if last_team == 1 and not (not in_bounds_land and lx < -0.05 or ly < -0.05 or ly > COURT_Y + 0.05):
            prevx = bx
            for (t, x, y, z, fvx, fvy, fvz) in traj:
                if prevx >= NET_X and x < NET_X and t <= 0.55:
                    if z >= 1.5 and z <= 4.1:
                        block_chance = (t, y, z)
                    break
                prevx = x
            if bx < NET_X:
                block_chance = None
        if block_chance is not None and bx > 6.8:
            tc, yc, zc = block_chance
            # who can be at net in time?
            def block_ability(p, ps):
                dist = math.hypot(7.05 - p["x"], yc - p["y"])
                travel = dist / max(2.0, 5.8 * (0.7 + 0.3 * p["stamina"] / 100.0))
                ok = travel <= tc + 0.04 and p["stamina"] >= 10.0 and not p.get("recovering", False)
                return ok, travel
            me_ok, me_tr = block_ability(me, slot)
            mate_ok, mate_tr = block_ability(mate, mate_slot)
            if mate_msg == 5:
                me_ok = False
            if me_ok and (not mate_ok or me_tr <= mate_tr + 0.02):
                # I am the blocker
                tx, ty = 7.05, _clamp(yc, 0.8, 7.2)
                mx, my = self._move_to(me, tx, ty)
                if me["on_ground"] and not me["recovering"] and me["stamina"] >= 10.0:
                    if 0.05 <= tc <= 0.37 and math.hypot(me["x"] - tx, me["y"] - ty) < 1.1 and abs(yc - me["y"]) <= 0.28:
                        jump = True
                if not me["on_ground"] and bx > 6.5 and bx < 9.0 and bz >= 1.5:
                    d3 = math.sqrt(
                        (bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + PLAYER_Z)) ** 2
                    )
                    y_err = abs((by + vy * 0.045) - (me["y"] + me["vy"] * 0.045))
                    if d3 <= 1.72 and y_err <= 0.33:
                        action = "block"
                        msg = 5
                self.last_msg = msg or 5
                return {
                    "move_x": mx, "move_y": my, "jump": jump, "action": action,
                    "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.25,
                    "power": 0.85, "spin_top": 0.0, "spin_side": 0.0, "msg": msg or 5,
                }
            else:
                # teammate blocks: cover deep, do not touch ball unless it crosses
                if bx >= NET_X:
                    tx, ty = 3.55, _clamp(4.0 + 0.4 * (yc - 4.0), 2.0, 6.0)
                    mx, my = self._move_to(me, tx, ty)
                    msg = 6
                    self.last_msg = msg
                    return {
                        "move_x": mx, "move_y": my, "jump": False, "action": "none",
                        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.25,
                        "power": 0.85, "spin_top": 0.0, "spin_side": 0.0, "msg": msg,
                    }

        # ============ POSSESSION ON OUR SIDE ============
        ball_our_side = bx < NET_X + 0.02

        # --- Determine team touch plan ---
        # role: 'first', 'setter', 'spiker', 'wait', 'defend', 'avoid'
        role = "defend"
        owner_is_me = False

        if last_team == 0 and touches >= 3:
            role = "avoid"
        elif last_team == 0 and touches == 1:
            if last_slot == slot:
                role = "spiker_wait"  # I hit first touch, mate will set to me
            else:
                role = "setter"
        elif last_team == 0 and touches == 2:
            if last_slot != slot:
                role = "spiker"
            else:
                role = "avoid_after_set"
        else:
            # touches == 0 (incoming, block rebound, or ball returned over net)
            # consider only if ball is on our side or predicted to land on our side
            if last_team == 0 and not last_was_block and last_slot == slot:
                # I touched last, can_touch likely False; general logic below handles eligibility
                pass
            if last_team == -1:
                role = "avoid"
            elif lx > NET_X + 0.15 and bx >= NET_X:
                role = "defend_opp"
            elif last_team == 1 and not in_bounds_land and (lx < -0.05 or ly < -0.05 or ly > COURT_Y + 0.05):
                role = "let_go"
            else:
                # choose first touch owner
                if last_team == 0 and not in_bounds_land:
                    # emergency save; choose closest eligible
                    if me_legal and mate_legal:
                        dm = math.hypot(lx - me["x"], ly - me["y"])
                        dmate = math.hypot(lx - mate["x"], ly - mate["y"])
                        owner_is_me = dm <= dmate + (0.05 if slot == 0 else -0.05)
                    elif me_legal:
                        owner_is_me = True
                    else:
                        owner_is_me = False
                    role = "save" if owner_is_me else "avoid"
                else:
                    if me_legal and not mate_legal:
                        owner_is_me = True
                    elif mate_legal and not me_legal:
                        owner_is_me = False
                    elif not me_legal and not mate_legal:
                        role = "avoid"
                    else:
                        owner_is_me = ((0 if ly < 4.0 else 1) == slot)
                        # teammate yielded via msg 4
                        if not owner_is_me and mate_msg == 1:
                            # honor teammate claim only if I am not clearly closer
                            dm = math.hypot(lx - me["x"], ly - me["y"])
                            dmate = math.hypot(lx - mate["x"], ly - mate["y"])
                            if dm + 0.35 < dmate:
                                owner_is_me = True
                        if (not owner_is_me) and mate_msg == 7:
                            owner_is_me = True
                    # physical reach fallback
                    dm = math.hypot(lx - me["x"], ly - me["y"])
                    dmate = math.hypot(lx - mate["x"], ly - mate["y"])
                    reach_r = 5.8 * max(0.0, lt) + 1.9
                    if owner_is_me and me_legal and mate_legal:
                        if dm > reach_r and dmate < dm - 0.3:
                            owner_is_me = False
                            msg = 7
                            self._yield_key = (rally, touches, last_team)
                            self._yield_until = step + 6
                            yielding = True
                    role = "first" if owner_is_me else "support"

        # --- Local movement target for non-touch roles / initialised below ---
        if role == "first":
            # incoming/block-rebound first touch: controlled pass to mate (setter zone)
            tx, ty = lx, ly
            mx, my = self._move_to(me, tx, ty)
            msg = 1
            # emergency over-net? only if our team touched last and out, then send over
            if last_team == 0 and not in_bounds_land:
                # must keep it in play: urgent/edge cases send a safe ball over the net
                urgent = lt < 0.32 or lx > 6.8 or lx < 0.35 or ly < 0.35 or ly > 7.65
                if urgent:
                    tgt = self._best_over_net_target(bx, by, bz, wx, wy, opps)
                    ps = _plan_set(bx, by, bz, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=1.0)
                else:
                    stx = 5.15
                    sty = _clamp(mate["y"], 1.4, 6.6)
                    ps = _plan_set(bx, by, bz, stx, sty, wx, wy, prefer_flight=1.12, prefer_maxz=3.9, over_net=False)
                if ps is not None:
                    action = "set"
                    aim_x, aim_y, aim_z = ps[2]
                    power = ps[1]
            else:
                # pass to setter zone near net, teammate's y
                stx = 5.15
                sty = _clamp(mate["y"], 1.4, 6.6)
                ps = _plan_set(bx, by, bz, stx, sty, wx, wy, prefer_flight=1.12, prefer_maxz=3.9, over_net=False)
                if ps is not None:
                    action = "set"
                    aim_x, aim_y, aim_z = ps[2]
                    power = ps[1]
            # dive if late
            if me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0:
                d = math.hypot(lx - me["x"], ly - me["y"])
                if 0.06 <= lt <= 0.42 and d > 0.75 and d > 4.2 * lt:
                    action = "dive"
                    jump = False
                    msg = 1
            # don't trigger set before ball crosses onto our side
            if bx >= NET_X - 0.01:
                action = "none" if action != "dive" else "dive"
            # never hold set while yielding / not own turn? owner confirmed
            mx, my = self._keep_separate(me, mate, mx, my)

        elif role == "save":
            tx, ty = lx, ly
            mx, my = self._move_to(me, tx, ty)
            msg = 1
            tgt = self._best_over_net_target(bx, by, bz, wx, wy, opps)
            ps = _plan_set(bx, by, bz, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=1.0)
            if ps is not None:
                action = "set"
                aim_x, aim_y, aim_z = ps[2]
                power = ps[1]
            if me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0:
                d = math.hypot(lx - me["x"], ly - me["y"])
                if 0.06 <= lt <= 0.42 and d > 0.75 and d > 4.2 * lt:
                    action = "dive"
            if bx >= NET_X - 0.01:
                action = "none" if action != "dive" else "dive"
            mx, my = self._keep_separate(me, mate, mx, my)

        elif role == "setter":
            # second touch: jump-spike directly (combo!) if feasible, else high set to mate
            leave_it = (bx < NET_X and lx > NET_X + 0.05 and can_touch)
            plan2 = _plan_intercept(traj, me, me["stamina"])
            spike_ok = False
            if plan2 is not None:
                score2, t_hit2, px2, py2, pz2, feas2, travel2, t_apex2 = plan2
                if feas2 and t_hit2 >= 0.04 and px2 <= 7.38 and me["stamina"] >= 10.0 and not me["recovering"]:
                    spike_ok = True
            if spike_ok:
                tx, ty = px2, py2
                mx, my = self._move_to(me, tx, ty)
                mx, my = self._keep_separate(me, mate, mx, my)
                msg = 4
                if me["on_ground"] and not me["recovering"] and me["stamina"] >= 10.0 and can_touch:
                    if 0.02 < t_hit2 <= t_apex2 + 0.035:
                        jump = True
                if can_touch and bx < 7.98 and not me["on_ground"]:
                    shot = _build_spike_shot(me, mx, my, traj, state, b, wx, wy, opps, 0.40)
                    if shot is not None:
                        aim_x, aim_y, aim_z, spin_top = shot
                        action = "spike"
                        power = 1.0
                        spin_side = 0.0
                if can_touch and bx < 7.98 and action == "none":
                    d3 = math.sqrt(
                        (bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + PLAYER_Z)) ** 2
                    )
                    if not me["on_ground"]:
                        hit = _find_hit_substep(me, mx, my, traj, 4)
                        if hit is not None:
                            k, _, (bxk, byk, bzk, bvx, bvy, bvz, d3k) = hit
                            tgt = self._best_over_net_target(bxk, byk, bzk, wx, wy, opps)
                            ps = _plan_set(bxk, byk, bzk, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=0.95)
                            if ps is not None:
                                action = "set"
                                aim_x, aim_y, aim_z = ps[2]
                                power = ps[1]
                    if action == "none" and (me["on_ground"] or me["z"] < 0.3) and d3 <= 1.32 and (not feas2 or bz < 1.95 or t_hit2 < 0.03):
                        tgt = self._best_over_net_target(bx, by, bz, wx, wy, opps)
                        ps = _plan_set(bx, by, bz, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=0.95)
                        if ps is not None:
                            action = "set"
                            aim_x, aim_y, aim_z = ps[2]
                            power = ps[1]
            elif leave_it:
                tx, ty = self._base_pos(slot, bx, by)
                mx, my = self._move_to(me, tx, ty)
                av = self._avoid_ball(me, traj, 1.5)
                if av is not None:
                    mx, my = av
                mx, my = self._keep_separate(me, mate, mx, my)
                msg = 0
            else:
                tx, ty = lx, ly
                mx, my = self._move_to(me, tx, ty)
                msg = 3
                stx = 6.15
                sty = _clamp(mate["y"], 1.3, 6.7)
                ps = _plan_set(bx, by, bz, stx, sty, wx, wy, prefer_flight=1.18, prefer_maxz=4.3, over_net=False)
                if ps is not None:
                    action = "set"
                    aim_x, aim_y, aim_z = ps[2]
                    power = ps[1]
                if me["on_ground"] and not me["recovering"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 16.0:
                    d = math.hypot(lx - me["x"], ly - me["y"])
                    if 0.06 <= lt <= 0.42 and d > 0.75 and d > 4.2 * lt:
                        action = "dive"
                if bx >= NET_X - 0.01:
                    action = "none" if action != "dive" else "dive"
                mx, my = self._keep_separate(me, mate, mx, my)

        elif role in ("spiker", "spiker_wait"):
            if role == "spiker_wait":
                # I touched first, wait near net attack zone and avoid the pass ball
                tx, ty = 5.6, _clamp(me["y"], 1.4, 6.6)
                mx, my = self._move_to(me, tx, ty)
                av = self._avoid_ball(me, traj, 1.5)
                if av is not None:
                    mx, my = av
                msg = 2
            else:
                # third touch: jump spike (or fallback safe set over net)
                plan = _plan_intercept(traj, me, me["stamina"])
                if plan is not None:
                    score, t_hit, px, py, pz, feas, travel, t_apex = plan
                else:
                    t_hit, px, py, pz, t_apex = 0.0, bx, by, bz, 0.38
                tx, ty = px, py
                mx, my = self._move_to(me, tx, ty)
                mx, my = self._keep_separate(me, mate, mx, my)
                msg = 4
                if me["on_ground"] and not me["recovering"] and me["stamina"] >= 10.0 and can_touch:
                    if 0.02 < t_hit <= t_apex + 0.035:
                        jump = True
                # send spike using exact next-substep hit prediction
                if can_touch and bx < 7.98 and not me["on_ground"]:
                    shot = _build_spike_shot(me, mx, my, traj, state, b, wx, wy, opps, 0.40)
                    if shot is not None:
                        aim_x, aim_y, aim_z, spin_top = shot
                        action = "spike"
                        power = 1.0
                        spin_side = 0.0
                if can_touch and bx < 7.98 and action == "none":
                    d3 = math.sqrt(
                        (bx - me["x"]) ** 2 + (by - me["y"]) ** 2 + (bz - (me["z"] + PLAYER_Z)) ** 2
                    )
                    if not me["on_ground"]:
                        hit = _find_hit_substep(me, mx, my, traj, 4)
                        if hit is not None:
                            k, _, (bxk, byk, bzk, bvx, bvy, bvz, d3k) = hit
                            tgt = self._best_over_net_target(bxk, byk, bzk, wx, wy, opps)
                            ps = _plan_set(bxk, byk, bzk, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=0.95)
                            if ps is not None:
                                action = "set"
                                aim_x, aim_y, aim_z = ps[2]
                                power = ps[1]
                    # fallback safe over-net set when grounded / miss-timed / low ball
                    if action == "none" and (me["on_ground"] or me["z"] < 0.3) and d3 <= 1.32 and (not feas or bz < 1.95 or t_hit < 0.03):
                        tgt = self._best_over_net_target(bx, by, bz, wx, wy, opps)
                        ps = _plan_set(bx, by, bz, tgt[0], tgt[1], wx, wy, over_net=True, prefer_flight=0.95)
                        if ps is not None:
                            action = "set"
                            aim_x, aim_y, aim_z = ps[2]
                            power = ps[1]

        elif role in ("avoid", "avoid_after_set"):
            # never touch; escape ball trajectory and move to safe support
            msg = 2
            av = self._avoid_ball(me, traj, 1.75)
            if av is not None:
                mx, my = av[0], av[1]
            else:
                if role == "avoid_after_set":
                    # I just set (can't touch); move behind attack zone
                    tx, ty = 4.3, _clamp(me["y"], 1.6, 6.4)
                elif last_team == -1 or last_team == 1:
                    # opponent about to serve / owns the ball: pre-split the court
                    tx, ty = self._def_base(slot)
                else:
                    tx, ty = self._base_pos(slot, bx, by)
                mx, my = self._move_to(me, tx, ty)
            mx, my = self._keep_separate(me, mate, mx, my)

        elif role == "support":
            # teammate handles first touch; take useful support position and stay clear
            if yielding:
                msg = 7
                tx, ty = self._base_pos(slot, bx, by)
            else:
                msg = 0
                tx, ty = (4.8 if slot == 0 else 4.4), (2.2 if slot == 0 else 5.8)
            mx, my = self._move_to(me, tx, ty)
            av = self._avoid_ball(me, traj, 1.45)
            if av is not None:
                mx, my = av
            mx, my = self._keep_separate(me, mate, mx, my)

        elif role == "let_go":
            # opponent ball heading out: let it drop, stay clear
            msg = 0
            tx, ty = self._base_pos(slot, bx, by)
            av = self._avoid_ball(me, traj, 1.9)
            if av is not None:
                mx, my = av[0], av[1]
            else:
                mx, my = self._move_to(me, tx, ty)
            mx, my = self._keep_separate(me, mate, mx, my)

        else:
            # defend_opp / general: pre-split court by y-half at mid depth
            tx, ty = self._def_base(slot)
            mx, my = self._move_to(me, tx, ty)
            msg = 6
            av = self._avoid_ball(me, traj, 1.45)
            if av is not None and bx < NET_X:
                mx, my = av
            mx, my = self._keep_separate(me, mate, mx, my)

        self.last_msg = msg
        return {
            "move_x": _clamp(mx, -1.0, 1.0),
            "move_y": _clamp(my, -1.0, 1.0),
            "jump": bool(jump),
            "action": action,
            "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
            "power": _clamp(power, 0.35, 1.0),
            "spin_top": _clamp(spin_top, -1.0, 1.0),
            "spin_side": _clamp(spin_side, -1.0, 1.0),
            "msg": int(_clamp(msg, 0, 255)),
        }

    def _best_over_net_target(self, bx, by, bz, wx, wy, opps):
        # choose a far-from-opponents target on the opponent side
        best = (10.5, 1.5)
        best_score = -1e9
        for tx in (9.0, 10.0, 11.2, 12.5, 13.8, 15.0):
            for ty in (0.8, 2.0, 3.2, 4.0, 4.8, 6.0, 7.2):
                min_opp = min(math.hypot(tx - o[0], ty - o[1]) for o in opps)
                sc = min_opp - 0.08 * math.hypot(tx - bx, ty - by)
                if sc > best_score:
                    best_score = sc
                    best = (tx, ty)
        return best
