"""Team_6 / doubao_seed — cooperative 2v2 beach volleyball bot.

Deterministic role split (both independent bots agree without negotiation):
- touch #1 receiver: predicted landing Y-half owner, with reachability swap
- touch #2: the mate (setter, may fire a 2-touch combo spike at the net)
- touch #3: the first receiver (combo spiker, +22%)
- defense: blocker = Y-half owner of the net-crossing point; mate covers sand
First/second touches use action="set" with a ballistics-solved aim; spikes are
chosen from sim-verified candidates that clear the net and land in bounds.
Hard safety: after touching (and after our 3rd touch) physically leave the
1.08 m natural-touch radius -> never a double-hit / 4-touch fault.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import predict_ball_3d, step_ball_3d

NET_X = 8.0
NET_H = 2.42
BALL_R = 0.36
PLAYER_R = 0.56
NAT_R = PLAYER_R + BALL_R + 0.16          # 1.08 auto (natural) touch radius
SPIKE_R = 1.38
SET_R = 1.38
G_BALL = 12.2
VMAX = 6.3
ACC = 25.0
SPIKE_BASE = 14.4
COMBO_MULT = 1.22
SET_MIN_V = 8.02                          # engine clamps power to >= 0.35
SET_MAX_V = 11.3


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    # ------------------------------------------------------------------ utils
    def _traj(self, b: Dict[str, Any], wind: Tuple[float, float], steps: int = 160):
        return predict_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"], wind[0], wind[1], steps,
        )

    def _free_landing(self, b, wind, steps: int = 150):
        """Landing predicted WITHOUT net collision.

        A hard spike approaching us clips the net in the exact predictor and
        bounces back, poisoning the landing estimate.  For an incoming attack
        the ball is clearing (or will clear) the net, so free-flight extrapolation
        gives the true defensive landing.
        """
        x, y, z = b["x"], b["y"], b["z"]
        vx, vy, vz = b["vx"], b["vy"], b["vz"]
        st, ss = b["spin_top"], b["spin_side"]
        h = 1.0 / 60.0
        for i in range(1, steps + 1):
            sp = math.hypot(vx, vy)
            sf = _clamp(sp / 10.0, 0.0, 1.35)
            azm = -st * 4.6 * sf
            aym = ss * 3.2 * sf
            vx += wind[0] * h
            vy += (aym + wind[1]) * h
            vz += (-12.2 + azm) * h
            vx *= 0.9982
            vy *= 0.9982
            vz *= 0.9982
            st *= 0.996
            ss *= 0.996
            x += vx * h
            y += vy * h
            z += vz * h
            if z <= BALL_R + 0.02 and vz < 0:
                return (i * h, x, y)
        return None

    def _cover(self, who: Dict[str, Any], dx: float, dy: float, t: float) -> float:
        """Distance achievable along (dx,dy) within t seconds (num-integrated)."""
        d = math.hypot(dx, dy)
        if d < 1e-6:
            return 99.0
        ux, uy = dx / d, dy / d
        fat = 0.70 + 0.30 * (who["stamina"] / 100.0)
        vmax = VMAX * fat
        vx = who["vx"] * ux + who["vy"] * uy
        x = 0.0
        h = 0.05
        n = max(1, int(t / h))
        h = t / n
        for _ in range(n):
            dv = _clamp(vmax - vx, -ACC * h, ACC * h)
            vx += dv
            x += vx * h
        return x

    def _can_reach(self, who, px: float, py: float, t: float, slack: float = 0.1) -> bool:
        return self._cover(who, px - who["x"], py - who["y"], t) >= math.hypot(px - who["x"], py - who["y"]) - slack

    def _steer(self, me, tx: float, ty: float, arrive_t: Optional[float]):
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 1e-3:
            return 0.0, 0.0
        if arrive_t is not None and arrive_t > 0.08:
            need = d / max(0.1, arrive_t - 0.05)
            mag = _clamp(need / VMAX, 0.10, 1.0)
        else:
            mag = _clamp(d * 2.2, 0.12, 1.0)
        return dx / d * mag, dy / d * mag

    def _ground_point(self, traj, who, zmax: float = 1.75,
                      x_lo: float = -1.6, x_hi: float = 7.25) -> Optional[Tuple[float, float, float, float]]:
        """Reachable contact on the falling arc; target the landing point early."""
        # Fast incoming spikes: steer toward the future sand landing from the
        # start (the contact happens near there), instead of waiting for the
        # ball to descend into the z window.
        landing = None
        for (t, x, y, z, vx, vy, vz) in traj:
            if z <= BALL_R + 0.05 and vz < 0:
                landing = (t, x, y)
                break
        if landing is not None and x_lo - 0.4 <= landing[1] <= x_hi + 0.4:
            lt, lx, ly = landing
            if self._can_reach(who, lx, ly, lt, slack=0.15):
                # earliest falling sample we can actually arrive at
                for (t, x, y, z, vx, vy, vz) in traj:
                    if vz > 0.6 or z > zmax or t > lt:
                        continue
                    if x_lo - 0.4 <= x <= x_hi + 0.4 and self._can_reach(who, x, y, t, slack=0.05):
                        return (t, x, y, z)
                # arrive under the landing point before it drops
                return (max(0.3, lt - 0.12), _clamp(lx, x_lo, x_hi), _clamp(ly, -1.6, 9.6), 1.2)
        for (t, x, y, z, vx, vy, vz) in traj:
            if vz > 0.6 or z > zmax:
                continue
            if x < x_lo or x > x_hi or y < -2.2 or y > 10.2:
                if t > 1.2:
                    break
                continue
            if self._can_reach(who, x, y, t):
                return (t, x, y, z)
            if t > 2.0:
                break
        return None

    def _air_point(self, traj, who) -> Optional[Tuple[float, float, float, float]]:
        """Best reachable near-net point for a jump spike (high & close to net)."""
        cand = None
        best = -1e9
        for (t, x, y, z, vx, vy, vz) in traj:
            if t < 0.12 or t > 1.7:
                continue
            if 5.55 <= x <= 7.45 and 2.0 <= z <= 3.6 and self._can_reach(who, x, y, t, slack=0.18):
                sc = z + x * 1.3 - abs(t - 0.6) * 0.6
                if sc > best:
                    best, cand = sc, (t, x, y, z)
        return cand

    # -------------------------------------------------------------- aim solvers
    def _solve_set(self, cx, cy, cz, tx, ty, hz, wind,
                   t_lo=0.55, t_hi=1.4, cross_ok=False) -> Optional[Dict[str, float]]:
        """Ballistic set/free-ball aim, verified with the exact predictor.

        Target is the apex: we require the ball to climb to (tx,ty,hz) and
        still be >=1.15 m high there, so a delayed mate contact stays playable.
        """
        best = None
        best_err = 1e9
        tau = t_lo
        while tau <= t_hi + 1e-6:
            vz = (hz - cz) / tau + 0.5 * G_BALL * tau
            vx = (tx - cx) / tau
            vy = (ty - cy) / tau
            v = math.sqrt(vx * vx + vy * vy + vz * vz)
            if SET_MIN_V <= v <= SET_MAX_V and vz >= 6.0:
                nsteps = int(tau * 60) + 12
                sim = predict_ball_3d(cx, cy, cz, vx, vy, vz, 0.0, 0.0, wind[0], wind[1], nsteps)
                ok = True
                cross_h = 9.0
                near_x = near_y = near_z = None
                near_d = 1e9
                for (st, sx, sy, sz, svx, svy, svz) in sim:
                    if not cross_ok and sx > 7.82:
                        ok = False
                        break
                    if cross_ok and sx >= NET_X - 0.14 and cross_h > 8.0:
                        cross_h = sz
                    d = abs(sx - tx) + abs(sy - ty) + 0.6 * abs(sz - hz)
                    if d < near_d:
                        near_d, near_x, near_y, near_z = d, sx, sy, sz
                if (ok and near_x is not None and near_z is not None and near_z >= 1.15
                        and (not cross_ok or cross_h > NET_H + 0.16)):
                    if cross_ok:
                        # free-ball: require an in-bounds landing
                        lx = ly = None
                        sim2 = predict_ball_3d(cx, cy, cz, vx, vy, vz, 0.0, 0.0, wind[0], wind[1], 200)
                        for fr in sim2:
                            if fr[3] <= BALL_R + 0.02 and fr[6] < 0:
                                lx, ly = fr[1], fr[2]
                                break
                        if lx is None or not (8.4 < lx < 15.2 and 0.7 < ly < 7.3):
                            tau += 0.04
                            continue
                    err = near_d + abs(tau - 0.9) * 0.1
                    if err < best_err:
                        best_err = err
                        best = {"aim_x": vx, "aim_y": vy, "aim_z": vz,
                                "power": _clamp((v - 6.2) / 5.2, 0.35, 1.0)}
            tau += 0.04
        return best

    def _lead_ball(self, b: Dict[str, Any], wind, n: int = 4):
        """Ball state n 60Hz substeps after this decision (contact happens then)."""
        x, y, z, vx, vy, vz, st, ss = (
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"], b["spin_top"], b["spin_side"])
        for _ in range(n):
            x, y, z, vx, vy, vz, st, ss, _ = step_ball_3d(
                x, y, z, vx, vy, vz, st, ss, wind[0], wind[1])
        return x, y, z

    def _spike_aim(self, b, me, wind, is_combo: bool, esc: float, opps) -> Dict[str, float]:
        """Search aim dirs x powers from the true contact state; only sims that
        clear the net and land in bounds survive."""
        cx, cy, cz = self._lead_ball(b, wind)
        approach = math.hypot(me["vx"], me["vy"])
        mom = 0.78 + 0.28 * _clamp(approach / VMAX, 0.0, 1.0)
        apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - me["z"]) * 0.22
        timing = _clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        mult = SPIKE_BASE * mom * timing * esc * (COMBO_MULT if is_combo else 1.0)
        raw = [(7.4, 1.0), (7.4, 7.0), (7.4, 4.0), (2.2, 1.2), (2.2, 6.8), (4.8, 4.0)]
        scored = []
        for (rx, ty) in raw:
            tx = NET_X + rx
            open_ = min(math.hypot(tx - o["x"], ty - o["y"]) for o in opps) if opps else 5.0
            scored.append((open_, tx, ty))
        scored.sort(reverse=True)
        aim_zs = (-0.60, -0.38, -0.16, 0.04)
        powers = (0.97, 0.85, 0.72, 0.60, 0.48)
        best = None
        best_score = -1e9
        for (open_, tx, ty) in scored[:5]:
            dx, dy = tx - cx, ty - cy
            for az in aim_zs:
                n = math.sqrt(dx * dx + dy * dy + az * az)
                ax, ay, azz = dx / n, dy / n, az / n
                for p in powers:
                    spd = mult * p
                    # verify with a 6% speed safety margin (contact-state error)
                    vs = spd * 1.06
                    sim = predict_ball_3d(cx, cy, cz, ax * vs, ay * vs, azz * vs,
                                          0.5, 0.0, wind[0], wind[1], 120)
                    h_net, lx, ly, lvz = 9.0, None, None, 0.0
                    for (st, sx, sy, sz, svx, svy, svz) in sim:
                        if sx >= NET_X - 0.14 and h_net > 8.0:
                            h_net = sz
                        if sz <= BALL_R + 0.02 and svz < 0:
                            lx, ly, lvz = sx, sy, svz
                            break
                    if lx is None or h_net < NET_H + 0.42:
                        continue
                    if not (NET_X + 0.5 < lx < 14.8 and 0.9 < ly < 7.1):
                        continue
                    # steep, well-inside landings are safer against state error
                    margin = min(lx - NET_X - 0.3, 15.1 - lx, ly - 0.7, 7.3 - ly)
                    score = (open_ * 1.1 + margin * 0.8 - math.hypot(lx - tx, ly - ty) * 0.25
                             + abs(lvz) * 0.12 + p * 0.1)
                    if score > best_score:
                        best_score = score
                        best = {"aim_x": ax, "aim_y": ay, "aim_z": azz, "power": p,
                                "spin_top": 0.5, "spin_side": 0.0}
        if best is not None:
            return best
        # safe fallback: soft high center free ball
        dx, dy = 12.2 - cx, 4.0 - cy
        n = math.sqrt(dx * dx + dy * dy + 1.2)
        return {"aim_x": dx / n, "aim_y": dy / n, "aim_z": 1.1 / n,
                "power": 0.5, "spin_top": 0.2, "spin_side": 0.0}

    # ------------------------------------------------------------- main decide
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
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

        lane_y = 2.6 if slot == 0 else 5.4
        mate_lane_y = 5.4 if slot == 0 else 2.6

        out = {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
               "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2, "power": 0.85,
               "spin_top": 0.0, "spin_side": 0.0, "msg": 0}

        traj = self._traj(b, wind)
        land = None
        for fr in traj:
            if fr[3] <= BALL_R + 0.02 and fr[6] < 0:
                land = (fr[0], fr[1], fr[2])
                break
        cross = None
        if b["x"] >= NET_X - 0.05:                 # opponent side -> crossing to us
            for fr in traj:
                if fr[1] <= NET_X + 0.02:
                    cross = fr
                    break
        else:                                       # our side -> crossing away
            for fr in traj:
                if fr[1] >= NET_X - 0.02:
                    cross = fr
                    break

        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2
                       + (b["z"] - (me["z"] + 0.74)) ** 2)
        airborne = not me["on_ground"]

        def do_dive(tx, ty, msg=5):
            d = math.hypot(tx - me["x"], ty - me["y"])
            if d < 1e-3:
                return out
            out["move_x"], out["move_y"] = (tx - me["x"]) / d, (ty - me["y"]) / d
            out["action"], out["msg"] = "dive", msg
            return out

        def try_set_contact(tx, ty, hz, t_lo, t_hi, cross_ok=False, msg=3, zcap=2.25, lead=3):
            if d3 <= SET_R + 0.22 and can_touch and b["z"] < zcap:
                cx, cy, cz = self._lead_ball(b, wind, lead)
                sol = self._solve_set(cx, cy, cz, tx, ty, hz, wind, t_lo, t_hi, cross_ok)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", msg
                    return True
            return False

        # ---------- SERVING (reliable standing set-serve, sim-verified deep) ----------
        if state["is_serving_team"] and b["last_touch_team"] == -1:
            if state["serving_slot"] == slot:
                # contact while descending: stand under the toss and set it deep
                gp = self._ground_point(traj, me, zmax=2.15, x_hi=6.6)
                if d3 <= SET_R - 0.08 and can_touch and b["vz"] < 1.2 and b["z"] < 2.2:
                    tgt = (13.2, 6.4 if slot == 0 else 1.6)
                    sol = self._solve_set(b["x"], b["y"], b["z"], tgt[0], tgt[1], 0.4, wind,
                                          t_lo=1.0, t_hi=1.9, cross_ok=True)
                    if sol is None:
                        tgt = (12.2, 4.0)
                        sol = self._solve_set(b["x"], b["y"], b["z"], tgt[0], tgt[1], 0.4, wind,
                                              t_lo=1.0, t_hi=2.0, cross_ok=True)
                    if sol is not None:
                        out.update(sol)
                        out["action"], out["msg"] = "set", 8
                        return out
                if gp is not None:
                    out["move_x"], out["move_y"] = self._steer(me, gp[1], gp[2], gp[0])
                else:
                    out["move_x"], out["move_y"] = self._steer(me, b["x"] + 0.35, b["y"], 0.3)
                out["msg"] = 8
                return out
            else:
                # server's mate: clear far away from toss, ready to cover
                tx, ty = 1.8, mate_lane_y
                if math.hypot(b["x"] - tx, b["y"] - ty) < 2.2:
                    tx, ty = 1.6, lane_y
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
                out["msg"] = 0
                return out

        # ---------- FORBIDDEN to touch: leave the natural-touch radius ----------
        # can_touch already encodes the engine's double-hit rule, BUT a net
        # bounce can return within the same decision window, so additionally
        # treat "I am the last toucher and ball is still close on our side" as
        # forbidden while airborne to guarantee we never re-touch our own shot.
        i_am_last = last_ours and last_slot == slot and not b["last_touch_was_block"]
        near_rebound = i_am_last and on_my and math.hypot(b["x"] - me["x"], b["y"] - me["y"]) < 2.2
        # the legal 3rd-touch player must stay engaged to send it over, never
        # be sent away by the generic clearance rule.
        must_finish = touches == 2 and last_ours and last_slot != slot and on_my
        forbidden = ((not can_touch) or near_rebound) and not must_finish
        if forbidden:
            if touches == 1 and last_slot == slot:
                tx, ty = 6.9, lane_y                 # I become the spiker
            elif touches == 2:
                tx, ty = 2.0, lane_y                 # setter clears to back
            else:
                tx, ty = (2.2 if me["x"] > 4.5 else 6.6), lane_y
            if land is not None and math.hypot(land[1] - tx, land[2] - ty) < 2.0:
                ty = mate_lane_y
            bd = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
            if bd < 1.6 and abs(b["z"] - (me["z"] + 0.74)) < 1.35:
                ang = math.atan2(me["y"] - b["y"], me["x"] - b["x"])
                tx = _clamp(b["x"] + 2.0 * math.cos(ang), 0.5, 7.2)
                ty = _clamp(b["y"] + 2.0 * math.sin(ang), 0.4, 7.6)
            mx, my = self._steer(me, tx, ty, None)
            if math.hypot(mate["x"] - tx, mate["y"] - ty) < 1.1:
                my += 0.3 * (1.0 if ty >= mate["y"] else -1.0)
            out["move_x"], out["move_y"] = _clamp(mx, -1, 1), _clamp(my, -1, 1)
            out["msg"] = 2
            return out

        # ---------- MATE'S SERVE IN FLIGHT: do NOT touch (would be touch #2) ----------
        if (state["is_serving_team"] and state["serving_slot"] != slot
                and touches == 1 and last_ours and b["last_touch_slot"] == state["serving_slot"]
                and b["vx"] > 0.0):
            tx, ty = 2.0, mate_lane_y
            if math.hypot(b["x"] - tx, b["y"] - ty) < 1.6:
                tx, ty = 1.8, lane_y
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 0
            return out

        # ---------- DEFENSE: ball on opponent side ----------
        if not on_my:
            # Predict where a driven ball crosses: the engine predictor bounces
            # off the net, so scan the free-flight path for the net plane.
            def _free_cross(b, wind):
                x, y, z = b["x"], b["y"], b["z"]
                vx, vy, vz = b["vx"], b["vy"], b["vz"]
                st, ss = b["spin_top"], b["spin_side"]
                h = 1.0 / 60.0
                for i in range(120):
                    sp = math.hypot(vx, vy)
                    sf = _clamp(sp / 10.0, 0.0, 1.35)
                    vx += wind[0] * h
                    vy += (ss * 3.2 * sf + wind[1]) * h
                    vz += (-12.2 - st * 4.6 * sf) * h
                    vx *= 0.9982; vy *= 0.9982; vz *= 0.9982
                    st *= 0.996; ss *= 0.996
                    px, py, pz = x, y, z
                    x += vx * h; y += vy * h; z += vz * h
                    if px > NET_X >= x and z > 0.3:
                        frac = (px - NET_X) / max(1e-6, px - x)
                        return (i * h, NET_X, py + (y - py) * frac, pz + (z - pz) * frac, vx)
                    if z < 0.2:
                        break
                return None

            fc = _free_cross(b, wind)
            fl = self._free_landing(b, wind)
            # Imminent spike: the free-flight path reaches the net plane within
            # ~0.85 s at blockable height with strong inward velocity.
            hard_coming = fc is not None and fc[0] < 0.85 and fc[3] >= 2.0 and abs(b["vx"]) > 5.5
            # Their set is still arcing across their front zone to a spiker.
            set_shaping = (
                fc is not None and 0.85 <= fc[0] < 1.6 and fc[3] >= 2.3
                and b["x"] > 8.5 and b["z"] > 1.8 and abs(b["vx"]) < 7.0
            )
            attack_mode = hard_coming or set_shaping
            # block Y: actual crossing y for a driven ball; for a shaping set,
            # track the opponent nearer the ball (the future spiker).
            if hard_coming:
                cy = _clamp(fc[2], 0.7, 7.3)
            elif set_shaping:
                d0 = math.hypot(opps[0]["x"] - b["x"], opps[0]["y"] - b["y"])
                d1 = math.hypot(opps[1]["x"] - b["x"], opps[1]["y"] - b["y"])
                atk = opps[0] if d0 < d1 else opps[1]
                cy = _clamp(atk["y"], 0.7, 7.3)
            else:
                cy = _clamp(b["y"], 0.7, 7.3)
            i_block = (cy < 4.0 and slot == 0) or (cy >= 4.0 and slot == 1)

            if attack_mode and i_block:
                tx, ty = 7.08, cy
                tt = fc[0] if (hard_coming and fc and fc[0] < 0.8) else None
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, tt)
                out["action"] = "block"
                out["msg"] = 6
                if hard_coming and me["on_ground"] and fc is not None and 0.14 <= fc[0] <= 0.40 and me["x"] > 6.1 and me["stamina"] > 20:
                    out["jump"] = True
                if airborne:
                    out["move_x"] = min(1.0, out["move_x"] + 0.2)
                return out
            # non-blocker
            if attack_mode:
                # cover pocket behind the block on the opposite Y side
                tx = 4.3
                ty = _clamp(cy + (1.6 if slot == 0 else -1.6), 0.6, 7.4)
                tt = fc[0] if (fc and fc[0] < 0.9) else None
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, tt)
                out["msg"] = 0
                return out
            # free/soft ball coming: chase the free-flight landing
            if fl is not None and -2.2 < fl[1] < 10.2 and fl[1] < 7.95:
                ftime, fx_, fy_ = fl
                tx = _clamp(fx_, 0.7, 6.9)
                ty = _clamp(fy_, 0.5, 7.5)
                out["move_x"], out["move_y"] = self._steer(me, tx, ty, ftime if ftime < 1.3 else None)
                out["msg"] = 1
                return out
            tx, ty = (4.6 if i_block else 3.0), lane_y
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 0
            return out

        # ---------- BALL ON OUR SIDE ----------
        # Let an clearly-out ball (from opponents) drop: they lose the point.
        if touches == 0 and not last_ours and land is not None and (
            land[1] < -0.15 or land[1] > 8.15 or land[2] < -0.15 or land[2] > 8.15
        ):
            ang = math.atan2(me["y"] - land[2], me["x"] - land[1])
            tx = _clamp(land[1] + 2.1 * math.cos(ang), 0.6, 7.2)
            ty = _clamp(land[2] + 2.1 * math.sin(ang), 0.5, 7.5)
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 7
            return out

        # DANGER: ball dribbling on/through the tape with weak |vx| — its side
        # flag flips every substep and touch accounting is unreliable. Keep
        # clear unless we are the unique legal rescuer and a clean lift exists.
        net_dribble = 7.0 < b["x"] < 8.35 and abs(b["vx"]) < 4.2 and b["z"] < 3.4
        if net_dribble:
            # retreat laterally away from the tape
            tx = 5.4
            ty = _clamp(b["y"] + (2.0 if slot == 0 else -2.0), 0.6, 7.4)
            # rescue only if we still have a fresh touch available and I am
            # legally the next toucher (never the player who last touched it)
            i_am_last2 = last_ours and last_slot == slot and not b["last_touch_was_block"]
            may_rescue = can_touch and not i_am_last2 and touches < 3
            if may_rescue and d3 <= SET_R + 0.1 and b["z"] < 2.3:
                # legal rescuer: lift it high to our back center (never forward)
                sol = self._solve_set(b["x"], b["y"], b["z"], 2.4, 4.0, 2.6, wind,
                                      t_lo=0.6, t_hi=1.3, cross_ok=False)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", 3
                    return out
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 7
            return out

        responsible_t2 = touches == 1 and last_ours and last_slot != slot
        responsible_t3 = touches == 2 and last_ours and last_slot != slot

        # ---- touch #1: RECEIVE ----
        if touches == 0:
            # fast incoming attacks: net-immune free-flight landing is reliable
            fl = self._free_landing(b, wind) if b["vx"] < -3.0 else None
            eff_land = fl if fl is not None and 0.1 < fl[1] < 7.95 else land
            gp = self._ground_point(traj, me, x_hi=7.9)
            if (gp is None and fl is not None and 0.1 < fl[1] < 7.9
                    and self._can_reach(me, fl[1], fl[2], fl[0], slack=0.25)):
                gp = (max(0.25, fl[0] - 0.1), _clamp(fl[1], 0.1, 7.5), fl[2], 1.0)
            mp = self._ground_point(traj, mate, x_hi=7.9)
            owner_half = (eff_land[2] < 4.0) if eff_land is not None else (b["y"] < 4.0)
            i_owner = (owner_half and slot == 0) or (not owner_half and slot == 1)
            mine = gp is not None and (i_owner or mp is None)
            if not mine and gp is not None and mp is None and gp[0] < 0.7:
                mine = True                      # emergency steal
            if mine and gp is not None:
                t, px, py, pz = gp
                d_xy = math.hypot(px - me["x"], py - me["y"])
                cov = self._cover(me, px - me["x"], py - me["y"], t)
                if d_xy - cov > 0.25 and t < 0.65 and me["dive_cd"] < 0.05 and me["on_ground"] and me["stamina"] > 30:
                    return do_dive(px, py, msg=1)
                out["move_x"], out["move_y"] = self._steer(me, px, py, t)
                # high first touch toward the setter's front-zone lane; a deeper
                # contact point uses a nearer x so the arc stays playable
                stx = _clamp(6.35 - max(0.0, (4.6 - px)) * 0.55, 5.7, 6.45)
                if try_set_contact(stx, mate_lane_y, 2.35, 0.65, 1.45, msg=1, zcap=2.3):
                    return out
                out["msg"] = 1
                return out
            # not receiving: front-ready position, clear of the dig lane
            tx = 3.2 if i_owner else 6.6
            if not i_owner:
                tx, ty = 6.55, mate_lane_y
            else:
                tx, ty = 3.0, lane_y
            if land is not None and math.hypot(land[1] - tx, land[2] - ty) < 1.8:
                tx, ty = 2.0, mate_lane_y
            out["move_x"], out["move_y"] = self._steer(me, tx, ty, None)
            out["msg"] = 0
            return out

        # ---- touch #2: SETTER (2-touch combo spike, or a set) ----
        if responsible_t2:
            airp = self._air_point(traj, me)
            if airp is not None and airp[1] >= 5.95:
                t, px, py, pz = airp
                if airborne and d3 <= SPIKE_R + 0.28 and b["z"] > 1.9:
                    out.update(self._spike_aim(b, me, wind, True, esc, opps))
                    out["action"], out["msg"] = "spike", 9
                    return out
                out["move_x"], out["move_y"] = self._steer(me, px, py, t)
                if me["on_ground"] and t <= 0.44 and math.hypot(px - me["x"], py - me["y"]) < 1.15 and me["stamina"] > 20:
                    out["jump"] = True
                out["msg"] = 9
                return out
            gp = self._ground_point(traj, me, zmax=2.1)
            if gp is None:
                if me["dive_cd"] < 0.05 and me["on_ground"] and me["stamina"] > 30 and math.hypot(b["x"] - me["x"], b["y"] - me["y"]) > 1.1:
                    return do_dive(b["x"], b["y"], msg=3)
                out["move_x"], out["move_y"] = self._steer(me, b["x"], b["y"], 0.4)
                out["msg"] = 3
                return out
            t, px, py, pz = gp
            d_xy = math.hypot(px - me["x"], py - me["y"])
            cov = self._cover(me, px - me["x"], py - me["y"], t)
            if d_xy - cov > 0.25 and t < 0.65 and me["dive_cd"] < 0.05 and me["on_ground"] and me["stamina"] > 30:
                return do_dive(px, py, msg=3)
            out["move_x"], out["move_y"] = self._steer(me, px, py, t)
            if try_set_contact(6.85, mate_lane_y, 2.75, 0.55, 1.15, msg=4):
                return out
            if d3 <= SET_R - 0.05 and can_touch:
                # cannot place a good set: free-ball safely over the net
                sol = self._solve_set(b["x"], b["y"], b["z"], 12.6, 4.0, 0.4, wind, 0.9, 1.7, cross_ok=True)
                if sol is not None:
                    out.update(sol)
                    out["action"], out["msg"] = "set", 4
                    return out
            out["msg"] = 3
            return out

        # ---- touch #3: MUST go over the net (spike or emergency free-ball) ----
        if responsible_t3:
            airp = self._air_point(traj, me)
            if airp is not None:
                t, px, py, pz = airp
                if airborne and d3 <= SPIKE_R + 0.28 and b["z"] > 1.9:
                    out.update(self._spike_aim(b, me, wind, True, esc, opps))
                    out["action"], out["msg"] = "spike", 9
                    return out
                out["move_x"], out["move_y"] = self._steer(me, px, py, t)
                if me["on_ground"] and t <= 0.46 and math.hypot(px - me["x"], py - me["y"]) < 1.2 and me["stamina"] > 20:
                    out["jump"] = True
                out["msg"] = 9
                return out
            # no airborne attack available: get to the ball and force it over
            gp = self._ground_point(traj, me, zmax=2.6, x_hi=7.9)
            # immediate contact if already within the set window
            if d3 <= SET_R + 0.22 and can_touch and b["z"] < 2.6:
                cx, cy, cz = self._lead_ball(b, wind, 3)
                for tgt in ((12.8, 4.0), (11.6, 1.4), (11.6, 6.6)):
                    sol = self._solve_set(cx, cy, cz, tgt[0], tgt[1], 0.4, wind,
                                          t_lo=0.7, t_hi=1.7, cross_ok=True)
                    if sol is not None:
                        out.update(sol)
                        out["action"], out["msg"] = "set", 4
                        return out
            if gp is not None:
                out["move_x"], out["move_y"] = self._steer(me, gp[1], gp[2], gp[0])
            else:
                out["move_x"], out["move_y"] = self._steer(me, b["x"], b["y"], 0.4)
            out["msg"] = 9
            return out

        out["move_x"], out["move_y"] = self._steer(me, 3.5, lane_y, None)
        return out
