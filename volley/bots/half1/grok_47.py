"""Team_3 grok_47 — slot-adaptive setter/spiker.

Locked msg protocol with gemini_neon:
    msg = ROLE | (Y_LANE << 3) | (INTENT << 6)
    ROLE   0 idle, 1 receive, 2 set, 3 spike, 4 block, 5 cover, 6 serve, 7 backoff
    Y_LANE 0..7 -> y = 0.8 + lane * 0.9
    INTENT 0 none, 1 I take it, 2 I feed you, 3 I will spike
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_R, NET_H, predict_ball_3d

ROLE_IDLE, ROLE_RECV, ROLE_SET, ROLE_SPIKE = 0, 1, 2, 3
ROLE_BLOCK, ROLE_COVER, ROLE_SERVE, ROLE_BACK = 4, 5, 6, 7
INTENT_NONE, INTENT_TAKE, INTENT_FEED, INTENT_SPIKE = 0, 1, 2, 3

NET_CLEAR_Z = NET_H + BALL_R + 0.08  # 2.86


def _c(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lane(y: float) -> int:
    return int(_c(round((y - 0.8) / 0.9), 0, 7))


def _y(lane: int) -> float:
    return 0.8 + int(_c(lane, 0, 7)) * 0.9


def _msg(role: int, lane: int, intent: int) -> int:
    return (role & 7) | ((lane & 7) << 3) | ((intent & 3) << 6)


def _unmsg(m: int) -> Tuple[int, int, int]:
    m &= 255
    return m & 7, (m >> 3) & 7, (m >> 6) & 3


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        opps = state["opponents"]
        rules = state["rules"]
        slot = int(state["slot"])
        can = bool(state["can_touch"])
        wx, wy = float(state["wind"]["x"]), float(state["wind"]["y"])
        m_role, m_lane, m_intent = _unmsg(int(state.get("teammate_msg", 0)))

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b.get("spin_top", 0.0), b.get("spin_side", 0.0), wx, wy, 180,
        )
        land = self._land(traj, b)
        spike_pt = self._spike_pt(traj)
        touches = int(b["touches_on_side"])
        last_team = int(b["last_touch_team"])
        mate_cannot = last_team == 0 and int(b["last_touch_slot"]) == int(mate["slot"]) and not b["last_touch_was_block"]
        on_our_side = b["x"] < 8.15

        out = self._blank()
        role, intent, lane = ROLE_IDLE, INTENT_NONE, _lane(me["y"])
        tx, ty = (3.2, 2.4) if slot == 0 else (5.8, 5.6)
        mode = "hold"  # hold | take | finish | block | cover | clear

        # Opponent last touch and the ball dies on our floor out of bounds: let it.
        dying_out = (
            last_team == 1
            and land is not None
            and land[1] < 8.0
            and (land[1] < -0.25 or land[2] < -0.25 or land[2] > 8.25)
            and land[0] < 2.6
        )
        if dying_out:
            mode = "clear"
            tx, ty = 3.4, (6.4 if land[2] < 4 else 1.6)
            role = ROLE_BACK
        elif not can:
            mode = "clear"
            role, intent = ROLE_BACK, INTENT_NONE
            # just touched: stay >1.6m off the ball and off the partner's line
            by = land[2] if land else b["y"]
            bx = land[1] if land else b["x"]
            tx = _c(min(bx, b["x"]) - 2.0, 0.5, 5.6)
            ty = _c(by + (2.2 if me["y"] >= by else -2.2), 0.5, 7.5)
            if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.5:
                ty = _c(ty + (1.4 if ty >= 4 else -1.4), 0.5, 7.5)
        elif on_our_side and land is not None and (-0.6 <= land[1] <= 8.7) and (-0.8 <= land[2] <= 8.8):
            lt, lx, ly = land
            i_take = self._i_take(me, mate, lx, ly, slot, m_intent, m_role, mate_cannot, touches)
            if (mate_cannot and touches < 3) or (m_intent == INTENT_FEED and not i_take):
                # teammate already played it (or is feeding): I finish.
                # INTENT 0 while merely running the approach — 3 only once I swing,
                # so the partner does not yield the ball they are still playing.
                mode = "finish"
                role, intent = ROLE_SPIKE, INTENT_NONE
                if spike_pt is not None:
                    tx = _c(spike_pt[1] - 0.15, 4.6, 7.2)
                    ty = _c(spike_pt[2], 0.55, 7.45)
                else:
                    tx = _c(lx - 0.2, 0.6, 7.2)
                    ty = _c(ly, 0.5, 7.5)
                lane = _lane(ty)
            elif i_take:
                mode = "take"
                # receive, and if a teammate can attack, turn it into a set
                can_set = (not mate.get("recovering")) and mate.get("stamina", 100) >= 14 and touches < 2
                reachable_spike = (
                    spike_pt is not None
                    and spike_pt[1] >= 5.4
                    and math.hypot(me["x"] - spike_pt[1], me["y"] - spike_pt[2]) <= spike_pt[0] * 6.2 + 0.5
                    and touches >= 1
                )
                if reachable_spike and touches >= 1:
                    mode = "finish"
                    role, intent = ROLE_SPIKE, INTENT_SPIKE
                    tx = _c(spike_pt[1] - 0.15, 4.8, 7.2)
                    ty = _c(spike_pt[2], 0.55, 7.45)
                    lane = _lane(ty)
                elif can_set:
                    role, intent = (ROLE_SERVE if touches == 0 and last_team < 0 else ROLE_SET), INTENT_FEED
                    tx = _c(lx - 0.1, 0.3, 7.25)
                    ty = _c(ly, 0.4, 7.6)
                    lane = self._feed_lane(mate, opps, ly, me, slot)
                    # own the landing spot; partner is sent wide of it below
                    pass
                else:
                    role, intent = ROLE_RECV, INTENT_TAKE
                    tx = _c(lx - 0.15, 0.3, 7.25)
                    ty = _c(ly, 0.4, 7.6)
                    lane = _lane(ty)
            else:
                # partner takes it — clear their landing spot, then shape the approach
                mode = "finish"
                role, intent = ROLE_SPIKE, INTENT_NONE
                want = _y(m_lane) if m_intent == INTENT_FEED else (6.0 if ly < 4.0 else 2.0)
                lane = _lane(want)
                # until the pass is actually made, stay off the receiver's spot
                if m_intent != INTENT_FEED and touches == 0:
                    tx = 5.4
                    ty = _c(want + (1.6 if want < ly else -1.6), 0.7, 7.3)
                else:
                    tx, ty = 6.2, _c(want, 0.7, 7.3)
        else:
            # ball on their side (or leaving): block / cover
            i_block = (me["x"] > mate["x"] + 0.25) or (abs(me["x"] - mate["x"]) <= 0.25 and slot == 0)
            if mate.get("recovering"):
                i_block = me["x"] >= mate["x"]
            attacker = min(opps, key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"]))
            if i_block and m_role != ROLE_BLOCK:
                mode = "block"
                role = ROLE_BLOCK
                cross_y = self._cross_y(traj, attacker["y"])
                tx, ty = 7.05, _c(cross_y, 0.7, 7.3)
                lane = _lane(ty)
            else:
                mode = "cover"
                role = ROLE_COVER
                by = _y(m_lane) if m_role == ROLE_BLOCK else attacker["y"]
                tip = self._their_land(traj)
                if tip is not None and 0.4 <= tip[0] <= 6.5 and -0.2 <= tip[1] <= 8.2:
                    tx, ty = _c(tip[0] - 0.3, 1.2, 5.5), _c(tip[1], 0.6, 7.4)
                else:
                    tx, ty = 3.9, (6.5 if by < 4.0 else 1.5)
                lane = _lane(ty)

        tx, ty = self._separate(tx, ty, me, mate, mode)
        mx, my = self._steer(me, tx, ty)
        out["move_x"], out["move_y"] = mx, my

        d3 = self._d3(me, b)
        reach = float(rules.get("spike_reach", 1.38))

        if mode == "block":
            if me["on_ground"] and me["stamina"] > 18 and math.hypot(tx - me["x"], ty - me["y"]) < 0.85 and b["vx"] < -0.8 and b["x"] < 11.5 and b["z"] > 1.3:
                out["jump"] = True
            if (not me["on_ground"]) and me["z"] > 0.3 and me["x"] > 6.15:
                out["action"] = "block"
        elif mode in ("take", "finish") and can and land is not None:
            lt, lx, ly = land
            horiz = math.hypot(lx - me["x"], ly - me["y"])
            need = horiz / max(0.08, lt)
            ball_playable = -0.15 <= lx <= 8.3 and -0.15 <= ly <= 8.15
            if (
                mode == "take"
                and ball_playable
                and me["on_ground"]
                and me["dive_cd"] <= 0.0
                and me["stamina"] > 30
                and not me["recovering"]
                and lt < 0.55
                and need > 6.6
                and horiz > 1.35
            ):
                out["action"] = "dive"
                dm = max(1e-4, horiz)
                out["move_x"] = (lx - me["x"]) / dm
                out["move_y"] = (ly - me["y"]) / dm
            elif mode == "finish":
                t_hit = spike_pt[0] if spike_pt is not None else lt
                close = math.hypot(tx - me["x"], ty - me["y"]) < 1.05
                if me["on_ground"] and me["stamina"] > 12 and not me["recovering"] and close and 0.16 <= t_hit <= 0.46:
                    out["jump"] = True
                elif me["on_ground"] and me["stamina"] > 12 and d3 < 1.2 and b["z"] > 1.85 and b["vz"] < 1.5 and me["x"] > 4.8:
                    out["jump"] = True

        # contact
        if can and me.get("hit_cd", 1) <= 0.02 and not me.get("recovering") and d3 <= reach + 0.02 and out["action"] != "block":
            airborne = (not me["on_ground"]) and me["z"] > 0.38
            must_send = touches >= 2
            if airborne and (mode == "finish" or must_send or (mode == "take" and b["x"] > 5.6 and b["z"] > 1.9)):
                ax, ay, az, pwr, st, ss = self._solve_spike(b, me, opps, wx, wy, rules, state, slot)
                out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=st, spin_side=ss)
                intent = INTENT_SPIKE  # only while I actually swing, so partner keeps the ball until then
            elif mode == "take" and touches < 2 and role in (ROLE_SET, ROLE_SERVE, ROLE_RECV) and intent == INTENT_FEED:
                ax, ay, az, pwr = self._solve_set(b, _y(lane), wx, wy)
                out.update(action="set", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=0.0, spin_side=0.0)
            elif must_send:
                ax, ay, az, pwr, st, ss = self._solve_spike(b, me, opps, wx, wy, rules, state, slot)
                if airborne:
                    out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=st, spin_side=ss)
                else:
                    # last touch on the ground: push it over high
                    ty_out = 1.4 if sum(o["y"] for o in opps) / max(1, len(opps)) > 4 else 6.6
                    out.update(action="set", aim_x=13.2 - b["x"], aim_y=ty_out - b["y"], aim_z=6.2, power=0.9, spin_top=0.1, spin_side=0.0)

        out["msg"] = _msg(role, lane, intent)
        return out

    # ----------------------------------------------------------------- roles
    def _i_take(self, me, mate, lx, ly, slot, m_intent, m_role, mate_cannot, touches) -> bool:
        if mate_cannot and touches < 3:
            return False  # they just played it; I must finish
        # partner has called the ball they are about to play
        if m_intent == INTENT_TAKE and m_role in (ROLE_RECV, ROLE_SET, ROLE_SERVE, ROLE_SPIKE):
            return False
        # INTENT_SPIKE means they are taking THIS touch to swing, so I leave it
        if m_intent == INTENT_SPIKE:
            return False
        d_me = self._eta(me, lx, ly)
        d_mate = self._eta(mate, lx, ly)
        if me.get("recovering"):
            d_me += 0.55
        if mate.get("recovering"):
            d_mate += 0.55
        if d_me < d_mate - 0.10:
            return True
        if d_mate < d_me - 0.10:
            return False
        return slot == 0

    def _feed_lane(self, mate, opps, ball_y: float, me, slot: int) -> int:
        """Feed a lane the partner can reach, never within 1.6m of a sideline."""
        # default: the side the partner is already on, else the open side of the pass
        if abs(mate["y"] - 4.0) > 0.8:
            y = 6.0 if mate["y"] >= 4.0 else 2.0
        else:
            y = 2.0 if ball_y > 4.0 else 6.0
        # if I am receiving right where that lane is, push the set to the other pin
        if abs(y - ball_y) < 1.3 and abs(me["y"] - y) < 1.6:
            y = 6.0 if y < 4 else 2.0
        front = [o for o in opps if o["x"] > 6.3]
        if front:
            blk = min(front, key=lambda o: abs(o["y"] - y))
            if abs(blk["y"] - y) < 0.9:
                y = 6.0 if y < 4 else 2.0
        return _lane(y)

    # ----------------------------------------------------------------- shots
    def _solve_set(self, b, ty: float, wx: float, wy: float) -> Tuple[float, float, float, float]:
        """Aim a set so it descends through x≈6.5, y≈ty, z≈2.6-3.2."""
        tx = 6.5
        # keep the set inside the pins no matter what the caller asked
        ty = _c(ty, 1.7, 6.3)
        bx, by, bz = b["x"], b["y"], b["z"]
        best = None
        for power in (0.3, 0.5, 0.7, 0.9, 1.0):
            for az in (3.6, 4.8, 6.0, 7.4, 9.0):
                ax, ay = (tx - bx) - 0.40 * wx, (ty - by) - 0.40 * wy
                vx, vy, vz = self._set_v(ax, ay, az, power)
                traj = predict_ball_3d(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy, 140)
                for t, x, y, z, _, _, vz_ in traj:
                    if x >= tx - 0.1 and vz_ < 0.6:
                        if 2.3 <= z <= 3.5 and 0.55 <= t <= 1.45:
                            err = abs(x - tx) * 1.4 + abs(y - ty) + abs(z - 2.9) * 0.5 + abs(t - 0.95) * 0.3
                            if best is None or err < best[0]:
                                best = (err, ax, ay, az, power)
                        break
        if best is None:
            ax, ay = (tx - bx) - 0.45 * wx, (ty - by) - 0.45 * wy
            return ax, ay, 5.4, 0.55
        return best[1], best[2], best[3], best[4]

    def _solve_spike(self, b, me, opps, wx, wy, rules, state, slot):
        is_combo = int(b["last_touch_team"]) == 0 and int(b["last_touch_slot"]) != slot
        approach = math.hypot(me["vx"], me["vy"]) / max(1.0, rules.get("move_speed", 6.3))
        mom = 0.78 + 0.28 * _c(approach, 0, 1)
        apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - me["z"]) * 0.22
        timing = _c(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        base = (
            rules.get("spike_speed", 14.4)
            * _c(state.get("rally_speed_mult", 1.0), 1.0, 1.42)
            * mom * timing * (rules.get("combo_spike_mult", 1.22) if is_combo else 1.0)
        )
        base = min(base, 20.5)
        tx, ty, st, ss = self._pick_target(b, opps)
        ax, ay, az, pwr = self._aim_for(b, tx, ty, base, st, ss, wx, wy, rules)
        return ax, ay, az, pwr, st, ss

    def _pick_target(self, b, opps) -> Tuple[float, float, float, float]:
        by = b["y"]
        if not opps:
            return 14.2, 1.2 if by > 4 else 6.8, 0.7, 0.0
        blocker = min(opps, key=lambda o: o["x"])
        defender = max(opps, key=lambda o: o["x"])
        sealed = blocker["x"] < 10.6 and abs(blocker["y"] - by) < 1.7
        cross = 6.8 if by < 4.0 else 1.2
        line = 1.15 if by < 4.0 else 6.85
        if sealed:
            # tip into the open front if their deep defender is cheating back
            if defender["x"] > 12.0:
                return 10.6, cross, 0.15, (0.5 if cross > 4 else -0.5)
            return 14.4, cross, 0.75, (0.45 if cross > 4 else -0.45)
        spots = [(14.5, line), (14.4, cross), (12.6, line), (10.4, cross), (13.6, 4.0)]
        tx, ty = max(spots, key=lambda s: min(math.hypot(s[0] - o["x"], s[1] - o["y"]) for o in opps))
        return tx, ty, (0.8 if tx > 12 else 0.35), (0.4 if ty > by else -0.4)

    def _aim_for(self, b, tx, ty, base_spd, spin_top, spin_side, wx, wy, rules):
        """Ballistic aim, then verify against the real simulator and loft if it nets."""
        bx, by, bz = b["x"], b["y"], b["z"]
        dx = max(0.9, tx - bx)
        dy = ty - by
        dist = math.hypot(dx, dy)
        g_eff = max(6.0, rules.get("gravity_ball", 12.2) + max(0.0, spin_top) * rules.get("magnus_top", 4.6) * 0.75)
        t_flight = _c(dist / max(7.0, base_spd * 0.78), 0.55, 1.35)
        vx = (dx - 0.5 * wx * t_flight * t_flight) / t_flight
        vy = (dy - 0.5 * (wy + spin_side * rules.get("magnus_side", 3.2) * 0.7) * t_flight * t_flight) / t_flight
        vz = (0.40 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight
        # clear the net
        t_net = (8.0 - bx) / max(0.8, vx)
        if 0.0 < t_net < t_flight:
            z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
            if z_net < 3.15:
                vz += (3.25 - z_net) / max(0.12, t_net)
        spd = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
        aim = (vx / spd, vy / spd, vz / spd)
        pwr = _c(spd / max(8.0, base_spd), 0.45, 1.0)
        # one real rollout; if it nets or flies out, loft and shorten
        if not self._lands_in(bx, by, bz, aim, base_spd * pwr, spin_top, spin_side, wx, wy):
            # too hot: re-aim at a safe deep-middle spot with a higher arc
            tx, ty = 13.0, _c(ty, 2.0, 6.0)
            dx, dy = max(0.9, tx - bx), ty - by
            dist = math.hypot(dx, dy)
            aim = (dx, dy, max(2.2, 0.7 * dist))
            m = math.sqrt(aim[0] ** 2 + aim[1] ** 2 + aim[2] ** 2) or 1.0
            aim = (aim[0] / m, aim[1] / m, aim[2] / m)
            pwr = _c(pwr * 0.7, 0.42, 0.82)
            if not self._lands_in(bx, by, bz, aim, base_spd * pwr, spin_top * 0.5, 0.0, wx, wy):
                pwr = 0.5
        # return un-normalized so tiny components survive; engine normalizes
        scale = 6.0
        return aim[0] * scale, aim[1] * scale, aim[2] * scale, pwr

    def _lands_in(self, bx, by, bz, aim, spd, st, ss, wx, wy) -> bool:
        traj = predict_ball_3d(bx, by, bz, aim[0] * spd, aim[1] * spd, aim[2] * spd, st, ss, wx, wy, 160)
        minz = 99.0
        crossed = False
        for t, x, y, z, *_ in traj:
            if 7.6 <= x <= 8.55:
                crossed = True
                if z < minz:
                    minz = z
            if x > 8.6 and z < NET_CLEAR_Z and not crossed:
                return False
        if not crossed or minz < NET_CLEAR_Z:
            return False
        lx, ly = traj[-1][1], traj[-1][2]
        return 9.0 <= lx <= 15.3 and 0.55 <= ly <= 7.45

    # ----------------------------------------------------------------- geom
    def _land(self, traj, b) -> Optional[Tuple[float, float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if z <= 0.55 and vz <= 0.0:
                return t, x, y
        if traj:
            p = traj[-1]
            return p[0], p[1], p[2]
        return None

    def _spike_pt(self, traj) -> Optional[Tuple[float, float, float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if 4.4 <= x <= 7.5 and 0.35 <= y <= 7.65 and 2.15 <= z <= 3.7 and vz < 2.2:
                return t, x, y, z
        return None

    def _cross_y(self, traj, fallback: float) -> float:
        # ball is on their side (x>8); the crossing is the first sample back on ours
        prev = None
        for t, x, y, z, vx, vy, vz in traj:
            if prev is not None and prev[1] > 8.0 >= x and z > 1.1:
                return y
            if x <= 7.9 and z > 1.1 and vx < 0.0:
                return y
            prev = (t, x, y, z)
        return fallback

    def _their_land(self, traj) -> Optional[Tuple[float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if z <= BALL_R + 0.05 and vz <= 0:
                return x, y
        return None

    def _eta(self, p, x, y) -> float:
        d = math.hypot(p["x"] - x, p["y"] - y)
        spd = 6.3 * (0.72 + 0.28 * p.get("stamina", 80) / 100.0)
        if p.get("recovering"):
            spd *= 0.36
        return d / max(1.6, spd)

    def _separate(self, tx, ty, me, mate, mode) -> Tuple[float, float]:
        if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.2 and math.hypot(me["x"] - mate["x"], me["y"] - mate["y"]) < 2.4:
            if mode in ("finish", "block"):
                ty = _c(ty + (1.25 if me["y"] >= mate["y"] else -1.25), 0.5, 7.5)
            else:
                tx = _c(tx - 0.9, 0.4, 7.2)
        return tx, ty

    def _steer(self, me, tx, ty) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 0.10:
            return 0.0, 0.0
        scale = 1.0 if d > 0.55 else _c(d * 2.6, 0.0, 1.0)
        return dx / d * scale, dy / d * scale

    def _d3(self, p, b) -> float:
        return math.sqrt((b["x"] - p["x"]) ** 2 + (b["y"] - p["y"]) ** 2 + (b["z"] - (p["z"] + 0.74)) ** 2)

    @staticmethod
    def _set_v(ax, ay, az, power):
        az = max(0.35, az)
        mag = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
        spd = _c(6.2 + power * 5.2, 6.5, 11.4)
        return ax / mag * spd, ay / mag * spd, max(6.0, az / mag * spd)

    @staticmethod
    def _blank() -> Dict[str, Any]:
        return {
            "move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
            "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.4,
            "power": 0.8, "spin_top": 0.3, "spin_side": 0.0, "msg": 0,
        }
