"""Team_6 / doubao_seed — cooperative 2v2 beach volleyball bot (halftime rewrite).

Role protocol is fully DETERMINISTIC so the two independent bots agree without
negotiation, and it matches teammate `step_5`'s conventions:
- slot 0 owns Y-low half (<4.0), slot 1 owns Y-high half (>=4.0)
- receive: half-owner of the free-flight landing claims; mate runs the attack lane
- touch #2: eligible player 2-touch combos a hittable set, otherwise sets high
  to the first receiver's lane at x~6.85; touch #3 finishes over the net
- defense: crossing-Y half-owner blocks at x=7.1; mate covers the pocket
- 1-byte msgs: 1=receiving, 3=setting, 4=set done/attack, 6=block, 7=yield, 8=serving
All shots are solved/verified with the exact engine predictor (engine.sim).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import predict_ball_3d, step_ball_3d

NET_X = 8.0
NET_H = 2.42
BALL_R = 0.36
PLAYER_R = 0.56
NAT_R = PLAYER_R + BALL_R + 0.16          # 1.08 natural touch
SPIKE_R = 1.38
SET_R = 1.38
G_BALL = 12.2
VMAX = 6.3
ACC = 25.0
SPIKE_BASE = 14.4
COMBO_MULT = 1.22
H = 1.0 / 60.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.rally = -1

    # ------------------------------------------------------------------ physics
    def _traj(self, b: Dict[str, Any], wind: Tuple[float, float], steps: int = 190):
        return predict_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"], wind[0], wind[1], steps,
        )

    def _free_path(self, b, wind, steps: int = 170):
        """Free-flight integration (no net bounce) — true path of an attack."""
        x, y, z = b["x"], b["y"], b["z"]
        vx, vy, vz = b["vx"], b["vy"], b["vz"]
        st, ss = b["spin_top"], b["spin_side"]
        out = []
        for i in range(1, steps + 1):
            sp = math.hypot(vx, vy)
            sf = _clamp(sp / 10.0, 0.0, 1.35)
            azm = -st * 4.6 * sf
            aym = ss * 3.2 * sf
            vx += wind[0] * H
            vy += (aym + wind[1]) * H
            vz += (-12.2 + azm) * H
            vx *= 0.9982; vy *= 0.9982; vz *= 0.9982
            st *= 0.996; ss *= 0.996
            x += vx * H; y += vy * H; z += vz * H
            out.append((i * H, x, y, z, vx, vy, vz))
            if z <= BALL_R + 0.02 and vz < 0:
                break
        return out

    def _cover_dist(self, who: Dict[str, Any], dx: float, dy: float, t: float) -> float:
        """Distance achievable along (dx,dy) within t seconds."""
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return 99.0
        ux, uy = dx / d, dy / d
        fat = 0.70 + 0.30 * (who["stamina"] / 100.0)
        vmax = VMAX * fat
        vx = who["vx"] * ux + who["vy"] * uy
        x = 0.0
        hh = 0.05
        n = max(1, int(t / hh))
        hh = t / n
        for _ in range(n):
            dv = _clamp(vmax - vx, -ACC * hh, ACC * hh)
            vx += dv
            x += vx * hh
        return x

    def _can_reach(self, who, px: float, py: float, t: float, slack: float = 0.05) -> bool:
        d = math.hypot(px - who["x"], py - who["y"])
        return self._cover_dist(who, px - who["x"], py - who["y"], t) >= d - slack

    def _separate(self, out, me, mate, allow: bool = True):
        """Lateral separation nudge on positioning moves (prevents bonks)."""
        if not allow:
            return
        if out["action"] in ("spike", "set", "dive"):
            return
        sx, sy = me["x"] - mate["x"], me["y"] - mate["y"]
        sd = math.hypot(sx, sy)
        if 0.02 < sd < 1.25:
            nx, ny = sx / sd, sy / sd
            out["move_x"] = _clamp(out["move_x"] + nx * 0.7, -1.0, 1.0)
            out["move_y"] = _clamp(out["move_y"] + ny * 0.7, -1.0, 1.0)

    def _steer(self, me, tx: float, ty: float, arrive_t: Optional[float], urgent: bool = False):
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 1e-3:
            return 0.0, 0.0
        if urgent:
            mag = 1.0 if d > 0.8 else d * 1.2
        elif arrive_t is not None and arrive_t > 0.05:
            need = d / max(0.08, arrive_t - 0.04)
            mag = _clamp(need / VMAX, 0.12, 1.0)
        else:
            mag = _clamp(d * 2.6, 0.10, 0.72)
        return dx / d * mag, dy / d * mag

    def _ground_point(self, path, who, zmax: float = 2.2,
                      x_lo: float = -1.2, x_hi: float = 7.4) -> Optional[Tuple[float, float, float, float]]:
        """Earliest reachable contact on the falling arc."""
        landing = None
        for (t, x, y, z, vx, vy, vz) in path:
            if z <= BALL_R + 0.05 and vz < 0:
                landing = (t, x, y)
                break
        if landing is not None and x_lo - 0.5 <= landing[1] <= x_hi + 0.5:
            lt, lx, ly = landing
            if self._can_reach(who, _clamp(lx, -1.6, 7.5), _clamp(ly, -1.6, 9.6), lt, slack=0.12):
                for (t, x, y, z, vx, vy, vz) in path:
                    if vz > 0.6 or z > zmax or t > lt:
                        continue
                    if x_lo - 0.4 <= x <= x_hi + 0.4 and self._can_reach(who, x, y, t, slack=0.02):
                        return (t, x, y, z)
                return (max(0.28, lt - 0.10), _clamp(lx, x_lo, x_hi),
                        _clamp(ly, -1.6, 9.6), 1.15)
        for (t, x, y, z, vx, vy, vz) in path:
            if vz > 0.6 or z > zmax:
                continue
            if x < x_lo - 0.4 or x > x_hi + 0.4 or y < -2.4 or y > 10.4:
                if t > 1.1:
                    break
                continue
            if self._can_reach(who, x, y, t):
                return (t, x, y, z)
            if t > 1.9:
                break
        return None

    def _air_point(self, path, who, x_near: float = 5.9) -> Optional[Tuple[float, float, float, float]]:
        """Best reachable near-net point for a jump spike."""
        cand = None
        best = -1e9
        for (t, x, y, z, vx, vy, vz) in path:
            if t < 0.10 or t > 1.7:
                continue
            if x_near <= x <= 7.5 and 2.0 <= z <= 3.7 and self._can_reach(who, x, y, t, slack=0.16):
                sc = z + x * 1.2 - abs(t - 0.55) * 0.5
                if sc > best:
                    best, cand = sc, (t, x, y, z)
        return cand

    # ------------------------------------------------------------- shot solvers
    def _solve_set(self, cx, cy, cz, tx, ty, hz, wind,
                   t_lo=0.5, t_hi=1.4, cross_ok=False,
                   net_margin=0.18) -> Optional[Dict[str, float]]:
        """Time-param ballistic set aim, verified exactly against engine rules."""
        best = None
        best_err = 1e9
        tau = t_lo
        while tau <= t_hi + 1e-6:
            vz = (hz - cz) / tau + 0.5 * G_BALL * tau
            vx = (tx - cx) / tau - wind[0] * tau * 0.5
            vy = (ty - cy) / tau - wind[1] * tau * 0.5
            mag = math.sqrt(vx * vx + vy * vy + vz * vz)
            if 0.2 <= mag <= 30 and vz >= 5.5:
                # engine maps set aim -> speed clamp(6.2+5.2p, 6.5, 11.4), vz>=6
                power = _clamp((mag - 6.2) / 5.2, 0.35, 1.0)
                spd = _clamp(6.2 + power * 5.2, 6.5, 11.4)
                nx, ny, nz = vx / mag, vy / mag, vz / mag
                ivz = max(6.0, nz * spd)
                sim = predict_ball_3d(cx, cy, cz, nx * spd, ny * spd, ivz,
                                      0.0, 0.0, wind[0], wind[1], int(tau * 60) + 14)
                ok = True
                cross_h = 9.0
                near_d = 1e9
                for (st, sx, sy, sz, svx, svy, svz) in sim:
                    if not cross_ok and sx > 7.86:
                        ok = False
                        break
                    if cross_ok and sx >= NET_X - 0.14 and cross_h > 8.0:
                        cross_h = sz
                    d = abs(sx - tx) + abs(sy - ty) + 0.55 * abs(sz - hz)
                    if d < near_d:
                        near_d = d
                if (ok and near_d < 1.35 and
                        (not cross_ok or cross_h > NET_H + net_margin)):
                    if cross_ok:
                        lx = ly = None
                        sim2 = predict_ball_3d(cx, cy, cz, nx * spd, ny * spd, ivz,
                                               0.0, 0.0, wind[0], wind[1], 200)
                        for fr in sim2:
                            if fr[3] <= BALL_R + 0.02 and fr[6] < 0:
                                lx, ly = fr[1], fr[2]
                                break
                        if lx is None or not (8.4 < lx < 15.1 and 0.75 < ly < 7.25):
                            tau += 0.035
                            continue
                    err = near_d + abs(tau - 0.85) * 0.12
                    if err < best_err:
                        best_err = err
                        best = {"aim_x": vx, "aim_y": vy, "aim_z": vz, "power": power}
            tau += 0.035
        return best

    def _lead(self, b, wind, n: int = 4):
        x, y, z = b["x"], b["y"], b["z"]
        vx, vy, vz = b["vx"], b["vy"], b["vz"]
        st, ss = b["spin_top"], b["spin_side"]
        for _ in range(n):
            x, y, z, vx, vy, vz, st, ss, _ = step_ball_3d(
                x, y, z, vx, vy, vz, st, ss, wind[0], wind[1])
        return x, y, z

    def _spike_aim(self, b, me, wind, is_combo: bool, esc: float, opps) -> Dict[str, float]:
        """Search aim x power from the true contact state; keep only verified shots."""
        cx, cy, cz = self._lead(b, wind)
        approach = math.hypot(me["vx"], me["vy"])
        mom = 0.78 + 0.28 * _clamp(approach / VMAX, 0.0, 1.0)
        apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - me["z"]) * 0.22
        timing = _clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        mult = SPIKE_BASE * mom * timing * esc * (COMBO_MULT if is_combo else 1.0)
        raw_targets = [(14.2, 1.2), (14.2, 6.8), (12.6, 1.5), (12.6, 6.5),
                       (11.0, 1.6), (11.0, 6.4), (13.4, 4.0), (10.2, 4.0)]
        scored = []
        for (tx, ty) in raw_targets:
            open_ = min(math.hypot(tx - o["x"], ty - o["y"]) for o in opps) if opps else 5.0
            scored.append((open_, tx, ty))
        scored.sort(reverse=True)
        aim_zs = (-0.95, -0.55, -0.18, 0.22)
        powers = (1.0, 0.86, 0.72, 0.58)
        best = None
        best_score = -1e9
        for (open_, tx, ty) in scored[:6]:
            dx, dy = tx - cx, ty - cy
            for az0 in aim_zs:
                n = math.sqrt(dx * dx + dy * dy + az0 * az0)
                ax, ay, azz = dx / n, dy / n, az0 / n
                for p in powers:
                    spd = mult * p
                    sim = predict_ball_3d(cx, cy, cz, ax * spd, ay * spd, azz * spd,
                                          0.45, 0.0, wind[0], wind[1], 120)
                    h_net, lx, ly, lvz = 9.0, None, None, 0.0
                    for (st, sx, sy, sz, svx, svy, svz) in sim:
                        if sx >= NET_X - 0.14 and h_net > 8.0:
                            h_net = sz
                        if sz <= BALL_R + 0.02 and svz < 0:
                            lx, ly, lvz = sx, sy, svz
                            break
                    if lx is None or h_net < NET_H + 0.30:
                        continue
                    if not (NET_X + 0.6 < lx < 14.7 and 1.0 < ly < 7.0):
                        continue
                    margin = min(lx - NET_X - 0.45, 15.05 - lx, ly - 0.8, 7.2 - ly)
                    score = (open_ * 1.2 + margin * 0.7 - math.hypot(lx - tx, ly - ty) * 0.2
                             + abs(lvz) * 0.08 + p * 0.05)
                    if score > best_score:
                        best_score = score
                        best = {"aim_x": ax, "aim_y": ay, "aim_z": azz, "power": p,
                                "spin_top": 0.45, "spin_side": 0.0}
        if best is not None:
            return best
        # fallback: soft high center free ball (never a fault)
        dx, dy = 12.4 - cx, 4.0 - cy
        n = math.sqrt(dx * dx + dy * dy + 1.3)
        return {"aim_x": dx / n, "aim_y": dy / n, "aim_z": 1.15 / n,
                "power": 0.5, "spin_top": 0.2, "spin_side": 0.0}

    # ------------------------------------------------------------- main decide
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if state.get("rally", -1) != self.rally:
            self.rally = state.get("rally", -1)
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        slot = state["slot"]
        wind = (state["wind"]["x"], state["wind"]["y"])
        can_touch = state["can_touch"]
        on_my = b["on_my_side"]
        touches = b["touches_on_side"] if on_my else 0
        last_ours = b["last_touch_team"] == 0
        last_slot = b["last_touch_slot"]
        was_block = b["last_touch_was_block"]
        esc = state["rally_speed_mult"]
        mate_msg = int(state.get("teammate_msg", 0))

        lane = 2.6 if slot == 0 else 5.4           # my attack lane
        mate_lane = 5.4 if slot == 0 else 2.6

        out = {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
               "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2, "power": 0.85,
               "spin_top": 0.0, "spin_side": 0.0, "msg": 0}

        path = self._free_path(b, wind)
        traj = self._traj(b, wind)
        land = None
        for fr in traj:
            if fr[3] <= BALL_R + 0.02 and fr[6] < 0:
                land = (fr[0], fr[1], fr[2])
                break
        fland = None
        for fr in path:
            if fr[3] <= BALL_R + 0.02 and fr[6] < 0:
                fland = (fr[0], fr[1], fr[2])
                break
        # attack reception trusts the net-immune free-flight landing
        eff_land = fland if (fland and b["vx"] < -2.5 and 0.0 < fland[1] < 8.1) else land

        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2
                       + (b["z"] - (me["z"] + 0.74)) ** 2)
        airborne = me["z"] > 0.38

        def do_dive(tx, ty, msg=5):
            d = math.hypot(tx - me["x"], ty - me["y"])
            if d < 1e-3:
                return out
            out["move_x"], out["move_y"] = (tx - me["x"]) / d, (ty - me["y"]) / d
            out["action"], out["msg"] = "dive", msg
            return out

        def set_here(tx, ty, hz, t_lo, t_hi, cross_ok, msg, zcap=2.35, lead=3, nm=0.18):
            if d3 <= SET_R + 0.2 and can_touch and b["z"] < zcap:
                cx, cy, cz = self._lead(b, wind, lead)
                sol = self._solve_set(cx, cy, cz, tx, ty, hz, wind, t_lo, t_hi,
                                      cross_ok=cross_ok, net_margin=nm)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", msg
                    return True
            return False

        # ============ 1. SERVING ============
        if state["is_serving_team"] and b["last_touch_team"] == -1:
            if state["serving_slot"] == slot:
                out["msg"] = 8
                gp = self._ground_point(path, me, zmax=2.2, x_hi=6.6)
                if d3 <= SET_R - 0.05 and can_touch and b["vz"] < 1.4 and b["z"] < 2.3:
                    tgt = (13.0, 6.3 if slot == 0 else 1.7)
                    sol = self._solve_set(b["x"], b["y"], b["z"], tgt[0], tgt[1], 0.4,
                                          wind, t_lo=1.0, t_hi=1.9, cross_ok=True, nm=0.25)
                    if sol is None:
                        sol = self._solve_set(b["x"], b["y"], b["z"], 12.2, 4.0, 0.4,
                                              wind, t_lo=1.0, t_hi=2.0, cross_ok=True, nm=0.25)
                    if sol is not None:
                        out.update(sol)
                        out["action"], out["msg"] = "set", 8
                        return out
                if gp is not None:
                    out["move_x"], out["move_y"] = self._steer(me, gp[1], gp[2], gp[0], urgent=True)
                else:
                    out["move_x"], out["move_y"] = self._steer(me, b["x"] + 0.3, b["y"], 0.3)
                return out
            # server's mate: hold back-center clear of toss, ready to cover
            tx, ty = 2.0, lane
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            self._separate(out, me, mate)
            return out

        # ============ 2. FORBIDDEN TO TOUCH (double-hit protection) ============
        i_am_last = last_ours and last_slot == slot and not was_block
        near_rebound = i_am_last and on_my and math.hypot(b["x"] - me["x"], b["y"] - me["y"]) < 2.3
        must_finish = touches == 2 and last_ours and last_slot != slot and on_my
        if ((not can_touch) or near_rebound) and not must_finish:
            if touches == 1 and last_slot == slot:
                tx, ty = 6.35, lane                    # I become the attack option
            elif touches >= 2 and last_slot == slot:
                tx, ty = 3.2, lane
            elif touches == 1:                         # mate's first touch: run MY lane
                tx, ty = 6.6, lane
            elif touches == 2:                         # mate setting: attack lane
                tx, ty = 6.7, lane
            else:
                tx, ty = (2.4 if me["x"] > 4.2 else 6.2), (6.3 if b["y"] < 4 else 1.7)
            if eff_land is not None and math.hypot(eff_land[1] - tx, eff_land[2] - ty) < 1.7:
                ty = mate_lane
            bd = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
            if bd < 1.5 and abs(b["z"] - (me["z"] + 0.74)) < 1.4:
                ang = math.atan2(me["y"] - b["y"], me["x"] - b["x"])
                tx = _clamp(b["x"] + 2.1 * math.cos(ang), 0.5, 7.2)
                ty = _clamp(b["y"] + 2.1 * math.sin(ang), 0.4, 7.6)
            if math.hypot(mate["x"] - tx, mate["y"] - ty) < 1.0:
                tx = _clamp(mate["x"] - 1.3, 0.5, 7.2)
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None, urgent=(bd < 2.6))
            self._separate(out, me, mate)
            out["msg"] = 2
            return out

        # ============ 3. MATE'S SERVE IN FLIGHT — don't touch ============
        if (state["is_serving_team"] and state["serving_slot"] != slot
                and touches == 1 and last_ours and last_slot == state["serving_slot"]
                and b["vx"] > 0.0):
            tx, ty = 3.0, lane
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 7
            return out

        # ============ 4. DEFENSE — ball on opponent side ============
        if not on_my:
            # free-flight crossing plane
            fc = None
            px_, py_, pz_ = b["x"], b["y"], b["z"]
            for (t, x, y, z, vx, vy, vz) in path:
                if px_ > NET_X >= x and z > 0.3:
                    frac = (px_ - NET_X) / max(1e-6, px_ - x)
                    fc = (t, NET_X, py_ + (y - py_) * frac, pz_ + (z - pz_) * frac)
                    break
                px_, py_, pz_ = x, y, z
                if x < NET_X - 1.5:
                    break
            hard = fc is not None and fc[0] < 0.9 and fc[3] >= 1.8 and abs(b["vx"]) > 5.0
            shaping = (not hard and b["x"] > 8.4 and b["z"] > 1.6 and abs(b["vx"]) < 7.5
                       and (fc is None or fc[0] >= 0.85))
            if hard:
                cy = _clamp(fc[2], 0.7, 7.3)
            elif shaping:
                d0 = math.hypot(opps[0]["x"] - b["x"], opps[0]["y"] - b["y"])
                d1 = math.hypot(opps[1]["x"] - b["x"], opps[1]["y"] - b["y"])
                atk = opps[0] if d0 < d1 else opps[1]
                cy = _clamp(atk["y"], 0.7, 7.3)
            elif fland is not None and fland[1] < 8.1:
                cy = _clamp(fland[2], 0.7, 7.3)
            else:
                cy = _clamp(b["y"], 0.7, 7.3)
            i_block = (cy < 4.0 and slot == 0) or (cy >= 4.0 and slot == 1)

            if hard and i_block:
                tx, ty = 7.06, cy
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, fc[0], urgent=True)
                out["action"] = "block"
                out["msg"] = 6
                if (me["on_ground"] and 0.08 <= fc[0] <= 0.46 and me["x"] > 5.9
                        and abs(me["y"] - cy) < 1.2 and me["stamina"] > 20):
                    out["jump"] = True
                if airborne:
                    out["move_x"] = min(1.0, out["move_x"] + 0.25)
                    out["move_y"] *= 0.4
                return out
            if hard:
                # defender: chase the actual predicted landing (dig) immediately
                if fland is not None and fland[1] < 7.95 and -1.8 < fland[2] < 9.8:
                    ftime, fx_, fy_ = fland
                    tx = _clamp(fx_, 0.4, 6.8)
                    ty = _clamp(fy_, 0.3, 7.7)
                    gp = self._ground_point(path, me, zmax=2.4, x_hi=7.6)
                    if gp is not None:
                        t2, px2, py2, _ = gp
                        d_xy = math.hypot(px2 - me["x"], py2 - me["y"])
                        cov = self._cover_dist(me, px2 - me["x"], py2 - me["y"], t2)
                        if (d_xy - cov > 0.2 and t2 < 0.6 and me["dive_cd"] < 0.05
                                and me["on_ground"] and me["stamina"] > 30):
                            return do_dive(px2, py2, msg=1)
                        out["move_x"], out["move_y"] = self._steer(me, px2, py2, t2, urgent=True)
                    else:
                        out["move_x"], out["move_y"] = self._steer(me, tx, ty, ftime, urgent=True)
                    out["msg"] = 1
                    return out
                tx, ty = 3.6, _clamp(cy + (2.0 if slot == 0 else -2.0), 0.6, 7.4)
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, fc[0], urgent=True)
                return out
            if shaping and i_block:
                # pre-position at the net on the anticipated crossing lane
                tx, ty = 6.9, cy
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, None, urgent=abs(me["x"] - 6.9) > 0.6)
                out["action"] = "block"
                out["msg"] = 6
                return out
            if shaping:
                # deep cover, far Y side, well separated from the blocker
                tx, ty = 3.3, _clamp(cy + (2.3 if slot == 0 else -2.3), 0.5, 7.5)
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
                out["msg"] = 0
                return out
            # soft / free ball / serve toss landing on our side:
            # ONLY the half-owner chases; mate sprints to the attack lane.
            if fland is not None and -1.8 < fland[2] < 9.8 and fland[1] < 8.0:
                ftime, fx_, fy_ = fland
                owner = (fland[2] < 4.0 and slot == 0) or (fland[2] >= 4.0 and slot == 1)
                if owner:
                    tx = _clamp(fx_, 0.5, 6.9)
                    ty = _clamp(fy_, 0.4, 7.6)
                    out["move_x"], out["move_y"] = self._steer(
                        me, tx, ty, ftime if ftime < 1.4 else None, urgent=ftime < 0.85)
                    out["msg"] = 1
                else:
                    out["move_x"], out["move_y"] = self._steer(me, 6.45, lane, None)
                    self._separate(out, me, mate)
                    out["msg"] = 0
                return out
            # ball still on opponent side with no crossing landing: hold shape
            tx, ty = (5.2, 2.4) if slot == 0 else (3.6, 5.6)
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            self._separate(out, me, mate)
            return out

        # ============ 5. BALL ON OUR SIDE ============
        # 5a. clearly-out ball from opponents: let it drop
        if touches == 0 and not last_ours and land is not None and (
            land[1] < -0.12 or land[1] > 8.12 or land[2] < -0.12 or land[2] > 8.12
        ):
            ang = math.atan2(me["y"] - land[2], me["x"] - land[1])
            tx = _clamp(land[1] + 2.2 * math.cos(ang), 0.6, 7.2)
            ty = _clamp(land[2] + 2.2 * math.sin(ang), 0.5, 7.5)
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 7
            return out

        # 5b. net dribble: keep clear unless I am the unique legal rescuer
        if 7.0 < b["x"] < 8.35 and abs(b["vx"]) < 4.2 and b["z"] < 3.4:
            tx = 5.3
            ty = _clamp(b["y"] + (2.0 if slot == 0 else -2.0), 0.6, 7.4)
            may_rescue = can_touch and not i_am_last and touches < 3
            if may_rescue and d3 <= SET_R + 0.12 and b["z"] < 2.3:
                sol = self._solve_set(b["x"], b["y"], b["z"], 2.5, 4.0, 2.6, wind,
                                      t_lo=0.6, t_hi=1.3, cross_ok=False)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", 3
                    return out
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 7
            return out

        # 5c. COMBO FINISH: mate just set (touches==1/2 by mate), hittable arc
        if last_ours and last_slot != slot and not was_block:
            want_combo = touches == 2 or (touches == 1 and b.get("combo_fire"))
            if want_combo:
                airp = self._air_point(path, me, x_near=5.55)
                if airborne and d3 <= SPIKE_R + 0.3 and b["z"] > 1.85:
                    out.update(self._spike_aim(b, me, wind, True, esc, opps))
                    out["action"], out["msg"] = "spike", 9
                    return out
                if airp is not None:
                    t, px, py, pz = airp
                    out["move_x"], out["move_y"] = self._steer(me, px, py, t, urgent=t < 0.8)
                    if me["on_ground"] and t <= 0.42 and math.hypot(px - me["x"], py - me["y"]) < 1.2 \
                            and me["stamina"] > 20:
                        out["jump"] = True
                    out["msg"] = 9
                    return out
                # ball not hittable in the air: get under it
                gp = self._ground_point(path, me, zmax=2.6, x_hi=7.5)
                if gp is not None:
                    out["move_x"], out["move_y"] = self._steer(me, gp[1], gp[2], gp[0], urgent=gp[0] < 0.8)
                else:
                    out["move_x"], out["move_y"] = self._steer(me, b["x"], b["y"], 0.4)
                out["msg"] = 9
                return out

        # 5d. TOUCH #3: must go over (spike or safe free-ball)
        if touches == 2 and last_ours and last_slot != slot:
            airp = self._air_point(path, me, x_near=5.2)
            if airborne and d3 <= SPIKE_R + 0.3 and b["z"] > 1.8:
                out.update(self._spike_aim(b, me, wind, False, esc, opps))
                out["action"], out["msg"] = "spike", 9
                return out
            if airp is not None:
                t, px, py, pz = airp
                out["move_x"], out["move_y"] = self._steer(me, px, py, t, urgent=t < 0.8)
                if me["on_ground"] and t <= 0.44 and math.hypot(px - me["x"], py - me["y"]) < 1.25 \
                        and me["stamina"] > 20:
                    out["jump"] = True
                out["msg"] = 9
                return out
            # grounded emergency: verified free-ball deep
            if d3 <= SET_R + 0.22 and can_touch and b["z"] < 2.7:
                cx, cy, cz = self._lead(b, wind, 3)
                for tgt in ((12.8, 4.0), (11.7, 1.5), (11.7, 6.5)):
                    sol = self._solve_set(cx, cy, cz, tgt[0], tgt[1], 0.4, wind,
                                          t_lo=0.7, t_hi=1.7, cross_ok=True, nm=0.22)
                    if sol is not None:
                        out.update(sol)
                        out["action"], out["msg"] = "set", 4
                        return out
            gp = self._ground_point(path, me, zmax=2.7, x_hi=7.6)
            if gp is not None:
                out["move_x"], out["move_y"] = self._steer(me, gp[1], gp[2], gp[0], urgent=True)
            else:
                out["move_x"], out["move_y"] = self._steer(me, b["x"], b["y"], 0.35, urgent=True)
            out["msg"] = 9
            return out

        # 5e. TOUCH #1: RECEIVE
        if touches == 0:
            gp = self._ground_point(path if b["vx"] < -2.5 else traj, me, zmax=2.2, x_hi=7.6)
            mp = self._ground_point(path if b["vx"] < -2.5 else traj, mate, zmax=2.2, x_hi=7.6)
            owner_half = (eff_land[2] < 4.0) if eff_land is not None else (b["y"] < 4.0)
            i_owner = (owner_half and slot == 0) or (not owner_half and slot == 1)
            mate_claims = mate_msg == 1
            mine = gp is not None and (i_owner or mp is None)
            # emergency steal: owner cannot make it but I can, ball very soon
            if not mine and gp is not None and mp is None and gp[0] < 0.62:
                mine = True
            # yield if mate explicitly claims his half and he is plausibly closer
            if mine and mate_claims and not i_owner:
                mine = False
            if mine and gp is not None:
                t, px, py, pz = gp
                d_xy = math.hypot(px - me["x"], py - me["y"])
                cov = self._cover_dist(me, px - me["x"], py - me["y"], t)
                if (d_xy - cov > 0.22 and t < 0.6 and me["dive_cd"] < 0.05
                        and me["on_ground"] and me["stamina"] > 32 and not me["recovering"]):
                    return do_dive(px, py, msg=1)
                out["move_x"], out["move_y"] = self._steer(me, px, py, t, urgent=t < 0.85)
                # high first pass to the SETTER (mate) near the net
                stx = _clamp(6.5 - max(0.0, 4.6 - px) * 0.45, 6.0, 6.7)
                if set_here(stx, mate_lane, 2.85, 0.6, 1.4, False, msg=1, zcap=2.35):
                    return out
                # last-ditch natural pass safety is automatic; just chase
                out["msg"] = 1
                return out
            # support: run MY OWN attack lane (deterministic — matches mate's set target)
            tx, ty = 6.55, lane
            if eff_land is not None and math.hypot(eff_land[1] - tx, eff_land[2] - ty) < 1.6:
                tx, ty = 5.7, lane
            if math.hypot(mate["x"] - tx, mate["y"] - ty) < 0.9:
                ty = mate_lane
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            self._separate(out, me, mate)
            out["msg"] = 0
            return out

        # 5f. TOUCH #2 (mate's reception pass): 2-touch combo or set to mate
        if touches == 1 and last_ours and last_slot != slot:
            airp = self._air_point(path, me, x_near=5.95)
            if airp is not None and airp[1] >= 5.9:
                t, px, py, pz = airp
                if airborne and d3 <= SPIKE_R + 0.3 and b["z"] > 1.85:
                    out.update(self._spike_aim(b, me, wind, True, esc, opps))
                    out["action"], out["msg"] = "spike", 9
                    return out
                out["move_x"], out["move_y"] = self._steer(me, px, py, t, urgent=t < 0.8)
                if me["on_ground"] and t <= 0.42 and math.hypot(px - me["x"], py - me["y"]) < 1.15 \
                        and me["stamina"] > 20:
                    out["jump"] = True
                out["msg"] = 9
                return out
            gp = self._ground_point(path, me, zmax=2.3, x_hi=7.4)
            if gp is None:
                if (me["dive_cd"] < 0.05 and me["on_ground"] and me["stamina"] > 30
                        and math.hypot(b["x"] - me["x"], b["y"] - me["y"]) > 1.0):
                    return do_dive(b["x"], b["y"], msg=3)
                out["move_x"], out["move_y"] = self._steer(me, b["x"], b["y"], 0.4, urgent=True)
                out["msg"] = 3
                return out
            t, px, py, pz = gp
            d_xy = math.hypot(px - me["x"], py - me["y"])
            cov = self._cover_dist(me, px - me["x"], py - me["y"], t)
            if d_xy - cov > 0.22 and t < 0.6 and me["dive_cd"] < 0.05 \
                    and me["on_ground"] and me["stamina"] > 30:
                return do_dive(px, py, msg=3)
            out["move_x"], out["move_y"] = self._steer(me, px, py, t, urgent=t < 0.85)
            # high set to first receiver's attack lane
            if set_here(6.8, mate_lane, 2.75, 0.5, 1.15, False, msg=4, zcap=2.4):
                return out
            if d3 <= SET_R - 0.02 and can_touch:
                sol = self._solve_set(b["x"], b["y"], b["z"], 12.6, 4.0, 0.4, wind,
                                      0.85, 1.7, cross_ok=True, nm=0.22)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", 4
                    return out
            out["msg"] = 3
            return out

        # fallback: compact diamond
        tx, ty = 4.2, lane
        out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
        self._separate(out, me, mate)
        return out
