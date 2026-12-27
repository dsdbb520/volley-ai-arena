"""Team_3 grok_47 — slot-adaptive setter/spiker.

Locked msg protocol with gemini_neon (and with submission/partner.py):
    msg = ROLE | (Y_LANE << 3) | (INTENT << 6)
    ROLE   0 idle, 1 receive, 2 set, 3 spike, 4 block, 5 cover, 6 serve, 7 backoff
    Y_LANE 0..7 -> y = 0.8 + lane * 0.9
    INTENT 0 none, 1 I take it, 2 I feed you, 3 I will spike

Half-2 fixes (halftime: 30 outs, 33 bonks, block_tool self-outs):
  * never jump-block unless |my.y - cross_y| <= 0.45 (tool threshold is 0.58)
  * look 4 physics substeps ahead so a fast ball is set/spiked before a natural touch
  * spike aim is re-validated against predict_ball_3d; bad shots are lofted in
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_R, NET_H, predict_ball_3d, step_ball_3d

ROLE_IDLE, ROLE_RECV, ROLE_SET, ROLE_SPIKE = 0, 1, 2, 3
ROLE_BLOCK, ROLE_COVER, ROLE_SERVE, ROLE_BACK = 4, 5, 6, 7
INTENT_NONE, INTENT_TAKE, INTENT_FEED, INTENT_SPIKE = 0, 1, 2, 3

NET_CLEAR_Z = NET_H + BALL_R + 0.10  # ~2.88
SUB_DT = 1.0 / 60.0
# a decision tick covers 4 physics substeps (~0.0667s)
LOOKAHEAD = 4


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
        self._logn = getattr(self, "_logn", 0) + 1

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b.get("spin_top", 0.0), b.get("spin_side", 0.0), wx, wy, 180,
        )
        land = self._land(traj, b)
        spike_pt = self._spike_pt(traj)
        touches = int(b["touches_on_side"])
        last_team = int(b["last_touch_team"])
        mate_cannot = (
            last_team == 0
            and int(b["last_touch_slot"]) == int(mate["slot"])
            and not b["last_touch_was_block"]
        )
        on_our_side = b["x"] < 8.15

        out = self._blank()
        role, intent, lane = ROLE_IDLE, INTENT_NONE, _lane(me["y"])
        tx, ty = (3.2, 2.4) if slot == 0 else (5.8, 5.6)
        mode = "hold"

        # A set that is still climbing has its predicted landing on the far
        # side, which would wrongly send me back to defend. While the partner's
        # pass is in the air on our side I stay and hit it.
        their_set_live = (
            mate_cannot and touches < 3 and b["x"] < 8.3 and b["z"] > 0.7 and b["vz"] > -4.0
        )

        dying_out = (
            last_team == 1
            and land is not None
            and land[0] < 2.6
            and land[1] < 8.0
            and (land[1] < -0.25 or land[2] < -0.25 or land[2] > 8.25)
        )
        if their_set_live:
            mode = "finish"
            role, intent = ROLE_SPIKE, INTENT_NONE
            # Plant and let the set arrive. Chasing it backward carries me out
            # from under it during the jump.
            gap = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
            if gap < 2.4 and me["x"] > 4.5:
                tx, ty = me["x"], _c(b["y"], 2.6, 5.4)
            else:
                tx = _c(b["x"] + b["vx"] * 0.3, 4.2, 6.0)
                ty = _c(b["y"], 3.0, 5.0)
            lane = _lane(ty)
        elif dying_out:
            mode = "clear"
            tx, ty = 3.4, (6.4 if land[2] < 4 else 1.6)
            role = ROLE_BACK
        elif not can:
            mode = "clear"
            role, intent = ROLE_BACK, INTENT_NONE
            by = land[2] if land else b["y"]
            bx = land[1] if land else b["x"]
            tx = _c(min(bx, b["x"]) - 2.0, 0.5, 5.6)
            ty = _c(by + (2.2 if me["y"] >= by else -2.2), 0.5, 7.5)
            if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.5:
                ty = _c(ty + (1.4 if ty >= 4 else -1.4), 0.5, 7.5)
        elif on_our_side and land is not None and (-0.6 <= land[1] <= 8.7) and (-0.8 <= land[2] <= 8.8):
            lt, lx, ly = land
            i_take = self._i_take(me, mate, lx, ly, slot, m_intent, m_role, mate_cannot, touches)
            # Finish ONLY after the partner has actually touched the ball.
            # gemini_neon used to advertise INTENT_FEED a touch early; chasing
            # that call before the pass exists is what produced the 33 bonks.
            if mate_cannot and touches < 3:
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
                else:
                    role, intent = ROLE_RECV, INTENT_TAKE
                    tx = _c(lx - 0.15, 0.3, 7.25)
                    ty = _c(ly, 0.4, 7.6)
                    lane = _lane(ty)
            else:
                # Partner is receiving. Get to the lane they are setting to NOW,
                # so I am under the ball when it arrives instead of chasing it
                # across the court. Just stay off their body, not off the lane.
                mode = "finish"
                role, intent = ROLE_SPIKE, INTENT_NONE
                if m_intent == INTENT_FEED:
                    want = _y(m_lane)
                else:
                    want = 4.0
                lane = _lane(want)
                tx = 6.4
                ty = _c(want, 0.8, 7.2)
                if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.5:
                    ty = _c(ty + (1.6 if me["y"] >= mate["y"] else -1.6), 0.8, 7.2)
        else:
            # Ball on their side. Jump-blocking is a trap: |ball.y-my.y| > 0.58
            # forces block_tool and dumps the ball out on OUR side.
            # Teammate (gemini) sends ROLE_BLOCK to mean "you drop to cover x≈2.6".
            # Otherwise the deeper player covers and the front player only jumps
            # when already aligned within 0.45m of the crossing line.
            attacker = min(opps, key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"]))
            if m_role == ROLE_BLOCK:
                mode = "cover"
                role = ROLE_COVER
                tip = self._their_land(traj)
                if tip is not None and 0.4 <= tip[0] <= 6.8 and -0.2 <= tip[1] <= 8.2:
                    tx, ty = _c(tip[0] - 0.2, 1.4, 4.2), _c(tip[1], 0.7, 7.3)
                else:
                    tx, ty = 2.55, _c(attacker["y"], 1.2, 6.8)
                lane = _lane(ty)
            else:
                i_front = (me["x"] > mate["x"] + 0.25) or (abs(me["x"] - mate["x"]) <= 0.25 and slot == 0)
                if mate.get("recovering"):
                    i_front = me["x"] >= mate["x"]
                cross_y = self._cross_y(traj, attacker["y"])
                aligned = abs(me["y"] - cross_y) <= 0.45 and me["x"] > 5.6
                threat = b["vx"] < -1.2 and b["x"] < 12.2 and b["z"] > 1.4
                if i_front and aligned and threat and me["stamina"] > 22:
                    mode = "block"
                    role = ROLE_BLOCK
                    tx, ty = 7.05, _c(cross_y, 0.9, 7.1)
                    lane = _lane(ty)
                elif i_front:
                    # stand the line, do not jump
                    mode = "cover"
                    role = ROLE_COVER
                    tx, ty = 4.4, _c(cross_y, 0.8, 7.2)
                    lane = _lane(ty)
                else:
                    mode = "cover"
                    role = ROLE_COVER
                    tip = self._their_land(traj)
                    if tip is not None and 0.4 <= tip[0] <= 6.5 and -0.2 <= tip[1] <= 8.2:
                        tx, ty = _c(tip[0] - 0.3, 1.2, 5.2), _c(tip[1], 0.6, 7.4)
                    else:
                        by = attacker["y"]
                        tx, ty = 2.55, (6.4 if by < 4.0 else 1.6)
                    lane = _lane(ty)

        tx, ty = self._separate(tx, ty, me, mate, mode)
        # Once the set is in the air and I am the hitter, steer at where the
        # ball WILL be, not at a spot chosen before it was passed.
        if mode == "finish" and mate_cannot and b["x"] < 8.0 and not their_set_live:
            aim_at = spike_pt if spike_pt is not None else None
            if aim_at is not None:
                tx = _c(aim_at[1], 4.4, 7.25)
                ty = _c(aim_at[2], 0.6, 7.4)
            elif b["z"] > 1.2:
                tx = _c(b["x"], 4.4, 7.25)
                ty = _c(b["y"], 0.6, 7.4)
        mx, my = self._steer(me, tx, ty)
        out["move_x"], out["move_y"] = mx, my

        reach = float(rules.get("spike_reach", 1.38))
        # In the air I drift, so give the contact check the room I will cover
        # during this decision tick plus an arm's length.
        soon_reach = reach + (0.9 if (mode == "finish" and not me["on_ground"]) else 0.06)
        soon = self._soon(me, b, wx, wy, soon_reach)

        if mode == "block":
            # jump ONLY when already on the crossing line; otherwise the tool
            # rule (|lat| > 0.58) scores an own-side out
            if (
                me["on_ground"]
                and me["stamina"] > 18
                and abs(me["y"] - ty) <= 0.40
                and abs(me["x"] - 7.05) < 0.9
                and b["vx"] < -0.8
                and 8.05 < b["x"] < 11.2
                and b["z"] > 1.45
            ):
                out["jump"] = True
            if (not me["on_ground"]) and me["z"] > 0.3 and me["x"] > 6.2 and abs(me["y"] - b["y"]) <= 0.50:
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
                and soon is None
            ):
                out["action"] = "dive"
                dm = max(1e-4, horiz)
                out["move_x"] = (lx - me["x"]) / dm
                out["move_y"] = (ly - me["y"]) / dm
            elif mode == "finish" and mate_cannot:
                # A set leaves at vz>=6 and is only reachable at the TOP of my
                # jump, so I have to leave the ground the instant it is played,
                # while I am already standing where it will arrive (~x 6).
                gap = math.hypot(me["x"] - b["x"], me["y"] - b["y"])
                in_zone = 5.2 <= me["x"] <= 6.9 and gap < 1.6 and b["x"] < me["x"] + 0.3
                if (
                    me["on_ground"] and me["stamina"] > 12 and not me["recovering"]
                    and in_zone and b["z"] > 1.5
                ):
                    out["jump"] = True

        # Contact. Prefer an intentional set/spike the moment the ball will
        # enter reach inside this tick, so a natural bump cannot fire first.
        hit_ok = can and me.get("hit_cd", 1) <= 0.02 and not me.get("recovering") and out["action"] != "block"
        contact = soon if (hit_ok and soon is not None) else None
        if hit_ok and contact is None:
            d3_now = self._d3(me, b)
            if d3_now <= reach + 0.02:
                contact = (b["x"], b["y"], b["z"], b["z"])

        if contact is not None:
            cx, cy, cz = contact[0], contact[1], contact[2]
            # Only a body that is ALREADY airborne can spike. Emitting spike on
            # the same tick as the jump still resolves as a plain touch, because
            # the engine checks a.z > 0.38 before it applies this tick's jump.
            airborne = (not me["on_ground"]) and me["z"] > 0.42
            must_send = touches >= 2
            ball_high = (cz >= 1.7 or b["z"] >= 1.7)
            if airborne and ball_high and (mode == "finish" or must_send or (mode == "take" and cx > 5.6)):
                ax, ay, az, pwr, st, ss = self._solve_spike(
                    {"x": cx, "y": cy, "z": cz, "last_touch_team": last_team, "last_touch_slot": int(b["last_touch_slot"])},
                    me, opps, wx, wy, rules, state, slot, True,
                )
                out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=st, spin_side=ss)
                intent = INTENT_SPIKE
            elif mode == "take" and touches < 2 and role in (ROLE_SET, ROLE_SERVE, ROLE_RECV) and intent == INTENT_FEED:
                ax, ay, az, pwr = self._solve_set({"x": cx, "y": cy, "z": cz}, _y(lane), wx, wy)
                out.update(action="set", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=0.0, spin_side=0.0)
            elif airborne and cz >= 1.7 and (must_send or mode == "finish"):
                ax, ay, az, pwr, st, ss = self._solve_spike(
                    {"x": cx, "y": cy, "z": cz, "last_touch_team": last_team, "last_touch_slot": int(b["last_touch_slot"])},
                    me, opps, wx, wy, rules, state, slot, True,
                )
                out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=st, spin_side=ss)
                intent = INTENT_SPIKE
            elif must_send or mode == "finish":
                    ty_out = 1.6 if sum(o["y"] for o in opps) / max(1, len(opps)) > 4 else 6.4
                    out.update(
                        action="set",
                        aim_x=13.0 - cx, aim_y=ty_out - cy, aim_z=6.4,
                        power=0.85, spin_top=0.05, spin_side=0.0,
                    )
            elif mode == "take" and touches < 2:
                # emergency controlled bump over, still a real set so it is aimed
                ty_out = 2.2 if cy > 4.5 else 5.8
                out.update(
                    action="set",
                    aim_x=max(1.2, 12.4 - cx), aim_y=ty_out - cy, aim_z=6.8,
                    power=0.72, spin_top=0.0, spin_side=0.0,
                )

        out["msg"] = _msg(role, lane, intent)
        if self._logn <= 60:
            try:
                with open("/tmp/grok_touch.log", "a") as fh:
                    fh.write(f"n={self._logn} mode={mode} can={int(can)} mc={int(mate_cannot)} bx={b['x']:.2f} bz={b['z']:.2f} vz={b['vz']:.1f} mx={me['x']:.2f} z={me['z']:.2f} act={out['action']} jmp={int(out['jump'])}\n")
            except Exception:
                pass
        return out

    # ----------------------------------------------------------------- roles
    def _i_take(self, me, mate, lx, ly, slot, m_intent, m_role, mate_cannot, touches) -> bool:
        if mate_cannot and touches < 3:
            return False
        if m_intent == INTENT_TAKE and m_role in (ROLE_RECV, ROLE_SET, ROLE_SERVE, ROLE_SPIKE):
            return False
        if m_intent == INTENT_SPIKE:
            return False
        # partner.py announces INTENT_FEED on the reception itself. If they
        # are the one actually next to the ball, leave the first touch to them.
        if m_intent == INTENT_FEED and touches == 0 and m_role in (ROLE_SET, ROLE_SERVE, ROLE_RECV):
            if self._eta(mate, lx, ly) <= self._eta(me, lx, ly) + 0.05:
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
        """Feed an inside lane the partner can reach. Pins stay off the sideline."""
        if abs(mate["y"] - 4.0) > 0.8:
            y = 5.3 if mate["y"] >= 4.0 else 2.6
        else:
            y = 2.6 if ball_y > 4.0 else 5.3
        if abs(y - ball_y) < 1.3 and abs(me["y"] - y) < 1.6:
            y = 5.3 if y < 4 else 2.6
        # only a true net-front opponent seals a lane
        front = [o for o in opps if o["x"] < 10.5]
        if front:
            blk = min(front, key=lambda o: abs(o["y"] - y))
            if abs(blk["y"] - y) < 0.9:
                y = 5.3 if y < 4 else 2.6
        return _lane(_c(y, 2.4, 5.5))

    # ----------------------------------------------------------------- shots
    def _solve_set(self, b, ty: float, wx: float, wy: float) -> Tuple[float, float, float, float]:
        """Place a set that peaks near x=6.55, y=ty, z≈2.9 so the partner can spike it."""
        tx = 6.55
        ty = _c(ty, 2.2, 5.8)
        bx, by, bz = b["x"], b["y"], b["z"]
        best = None
        for power in (0.28, 0.42, 0.55, 0.7, 0.85, 1.0):
            for az in (3.2, 4.4, 5.6, 7.0, 8.6):
                ax, ay = (tx - bx) - 0.35 * wx, (ty - by) - 0.35 * wy
                vx, vy, vz = self._set_v(ax, ay, az, power)
                traj = predict_ball_3d(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy, 140)
                for t, x, y, z, _, _, vz_ in traj:
                    if x >= tx - 0.15 and vz_ < 0.8 and z < 4.2:
                        if 2.35 <= z <= 3.45 and 0.50 <= t <= 1.50 and 1.4 <= y <= 6.6:
                            err = abs(x - tx) * 1.5 + abs(y - ty) + abs(z - 2.92) * 0.6 + abs(t - 0.95) * 0.25
                            if best is None or err < best[0]:
                                best = (err, ax, ay, az, power)
                        break
        if best is None:
            ax, ay = (tx - bx) - 0.4 * wx, (ty - by) - 0.4 * wy
            return ax, ay, 5.6, 0.52
        return best[1], best[2], best[3], best[4]

    def _solve_spike(self, b, me, opps, wx, wy, rules, state, slot, airborne: bool):
        is_combo = int(b["last_touch_team"]) == 0 and int(b["last_touch_slot"]) != slot
        approach = math.hypot(me["vx"], me["vy"]) / max(1.0, rules.get("move_speed", 6.3))
        mom = 0.78 + 0.28 * _c(approach, 0, 1)
        # if we are still on the ground the jump hasn't happened; assume a clean apex
        if airborne and me.get("z", 0) > 0.38:
            apex_err = max(0.0, abs(me.get("vz", 0.0)) - 2.3) / 6.0
            height_pen = max(0.0, 1.0 - me.get("z", 1.0)) * 0.22
        else:
            apex_err, height_pen = 0.05, 0.04
        timing = _c(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        base = (
            rules.get("spike_speed", 14.4)
            * _c(state.get("rally_speed_mult", 1.0), 1.0, 1.42)
            * mom * timing * (rules.get("combo_spike_mult", 1.22) if is_combo else 1.0)
        )
        base = min(base, 20.5)
        # only curve the ball when the contact will actually be clean
        clean = apex_err < 0.08 and height_pen < 0.08
        tx, ty, st, ss = self._pick_target(b, opps, clean)
        ax, ay, az, pwr = self._aim_for(b, tx, ty, base, st, ss, wx, wy, rules, clean)
        return ax, ay, az, pwr, st, ss

    def _pick_target(self, b, opps, clean: bool) -> Tuple[float, float, float, float]:
        by = b["y"]
        if not opps:
            return 14.0, (1.5 if by > 4 else 6.5), (0.45 if clean else 0.0), 0.0
        blocker = min(opps, key=lambda o: o["x"])
        defender = max(opps, key=lambda o: o["x"])
        sealed = blocker["x"] < 10.6 and abs(blocker["y"] - by) < 1.5
        cross = 6.55 if by < 4.0 else 1.45
        line = 1.45 if by < 4.0 else 6.55
        if not clean:
            # dirty contact: no side spin, deep middle, the aim solver will loft it
            return 13.2, 4.0, 0.15, 0.0
        if sealed:
            if defender["x"] > 12.2:
                return 10.8, cross, 0.1, (0.35 if cross > 4 else -0.35)
            return 14.2, cross, 0.55, (0.3 if cross > 4 else -0.3)
        spots = [(14.3, line), (14.2, cross), (12.8, line), (10.6, cross), (13.4, 4.0)]
        tx, ty = max(spots, key=lambda s: min(math.hypot(s[0] - o["x"], s[1] - o["y"]) for o in opps))
        return tx, ty, (0.55 if tx > 12.5 else 0.2), (0.25 if ty > by else -0.25)

    def _aim_for(self, b, tx, ty, base_spd, spin_top, spin_side, wx, wy, rules, clean: bool):
        """Search a handful of (aim, power) pairs and keep the first that lands in."""
        bx, by, bz = float(b["x"]), float(b["y"]), float(b["z"])
        # keep targets inside a 0.4m court margin
        tx = _c(tx, 9.6, 15.2)
        ty = _c(ty, 0.7, 7.3)
        cands: List[Tuple[float, float, float, float, float]] = []

        def add(tx_, ty_, az_bias, pwr, st, ss):
            dx = tx_ - bx
            dy = ty_ - by
            # unit-ish aim; engine normalizes. az_bias is the vertical component before norm.
            ax, ay, az = dx, dy - 0.15 * wy - 0.25 * ss, az_bias
            m = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
            cands.append((ax / m, ay / m, az / m, pwr, st, ss))

        # primary: ballistic guess
        dx = max(0.8, tx - bx)
        dy = ty - by
        dist = math.hypot(dx, dy)
        g_eff = max(6.0, rules.get("gravity_ball", 12.2) + max(0.0, spin_top) * rules.get("magnus_top", 4.6) * 0.55)
        t_flight = _c(dist / max(7.0, base_spd * 0.72), 0.5, 1.25)
        vx = (dx - 0.45 * wx * t_flight * t_flight) / t_flight
        vy = (dy - 0.45 * (wy + spin_side * rules.get("magnus_side", 3.2) * 0.55) * t_flight * t_flight) / t_flight
        vz = (0.55 - bz + 0.5 * g_eff * t_flight * t_flight) / t_flight
        t_net = (8.0 - bx) / max(0.8, vx)
        if 0.0 < t_net < t_flight:
            z_net = bz + vz * t_net - 0.5 * g_eff * t_net * t_net
            if z_net < 3.2:
                vz += (3.35 - z_net) / max(0.12, t_net)
        spd = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
        pwr0 = _c(spd / max(8.0, base_spd), 0.42, 1.0)
        if clean and bz >= 1.6:
            cands.append((vx / spd, vy / spd, vz / spd, pwr0, spin_top, spin_side))
            cands.append((vx / spd, vy / spd, vz / spd, _c(pwr0 * 0.82, 0.4, 0.9), spin_top * 0.5, spin_side * 0.5))

        # safe family: high loft, zero side spin, inside the pins
        for ty_s in (_c(ty, 2.2, 5.8), 4.0, 2.6, 5.4):
            for tx_s in (13.2, 12.2, 14.0, 11.0):
                for az in (3.4, 2.4, 4.6):
                    for pwr in (0.62, 0.5, 0.78):
                        add(tx_s, ty_s, az, pwr, 0.1, 0.0)

        # score the first handful that actually land in; prefer deeper + more power
        best = None
        tried = 0
        for ax, ay, az, pwr, st, ss in cands:
            if tried >= 10:
                break
            tried += 1
            ok, depth, margin = self._lands_in(bx, by, bz, (ax, ay, az), base_spd * pwr, st, ss, wx, wy)
            if not ok:
                continue
            score = depth + pwr * 1.5 + margin
            if best is None or score > best[0]:
                best = (score, ax, ay, az, pwr, st, ss)
                if score > 15.5:
                    break
        if best is None:
            # last resort: very high, slow, dead-center. Always clears.
            ax, ay, az = 4.0, (4.0 - by), 6.5
            m = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
            return ax / m * 6.0, ay / m * 6.0, az / m * 6.0, 0.48
        scale = 6.0
        return best[1] * scale, best[2] * scale, best[3] * scale, best[4]

    def _lands_in(self, bx, by, bz, aim, spd, st, ss, wx, wy):
        traj = predict_ball_3d(bx, by, bz, aim[0] * spd, aim[1] * spd, aim[2] * spd, st, ss, wx, wy, 170)
        if not traj:
            return False, 0.0, 0.0
        minz = 99.0
        crossed = False
        for t, x, y, z, *_ in traj:
            if 7.7 <= x <= 8.5:
                crossed = True
                if z < minz:
                    minz = z
            if x > 8.55 and z < NET_CLEAR_Z and not crossed:
                return False, 0.0, 0.0
        if not crossed or minz < NET_CLEAR_Z:
            return False, 0.0, 0.0
        lx, ly = traj[-1][1], traj[-1][2]
        # 0.4m inside the lines so wind/imperfection cannot walk it out
        if not (9.3 <= lx <= 15.35 and 0.55 <= ly <= 7.45):
            return False, 0.0, 0.0
        margin = min(ly - 0.15, 7.85 - ly)
        return True, lx, margin

    # ----------------------------------------------------------------- geom
    def _soon(self, me, b, wx, wy, reach: float):
        """First of the next 4 substeps where the ball is inside reach of me-now.

        Returns (x, y, z, z) or None. Uses the live player position: we cannot
        move meaningfully in 0.067s, but the ball can.
        """
        x, y, z = float(b["x"]), float(b["y"]), float(b["z"])
        vx, vy, vz = float(b["vx"]), float(b["vy"]), float(b["vz"])
        st, ss = float(b.get("spin_top", 0.0)), float(b.get("spin_side", 0.0))
        px, py, pz = float(me["x"]), float(me["y"]), float(me["z"]) + 0.74
        # also accept the current frame
        if math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) <= reach:
            return (x, y, z, z)
        for _ in range(LOOKAHEAD):
            x, y, z, vx, vy, vz, st, ss, _hn = step_ball_3d(x, y, z, vx, vy, vz, st, ss, wx, wy, SUB_DT)
            if math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) <= reach:
                return (x, y, z, z)
        return None

    def _land(self, traj, b) -> Optional[Tuple[float, float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if z <= 0.55 and vz <= 0.0:
                return t, x, y
        if traj:
            p = traj[-1]
            return p[0], p[1], p[2]
        return None

    def _spike_pt(self, traj) -> Optional[Tuple[float, float, float, float]]:
        best = None
        for t, x, y, z, vx, vy, vz in traj:
            if 4.6 <= x <= 7.45 and 0.4 <= y <= 7.6 and 2.2 <= z <= 3.6 and vz < 1.4:
                # prefer the sample closest to the hitting window (z~2.9, x~6.5)
                err = abs(z - 2.9) + abs(x - 6.5) * 0.4
                if best is None or err < best[0]:
                    best = (err, t, x, y, z)
        if best is None:
            return None
        return best[1], best[2], best[3], best[4]

    def _cross_y(self, traj, fallback: float) -> float:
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
        if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.35 and math.hypot(me["x"] - mate["x"], me["y"] - mate["y"]) < 2.6:
            # slide in Y, never stack — bonks cost 0.36s and were 33 of our halftime damage
            if me["y"] >= mate["y"]:
                ty = _c(max(ty, mate["y"] + 1.5), 0.6, 7.4)
            else:
                ty = _c(min(ty, mate["y"] - 1.5), 0.6, 7.4)
            if mode not in ("finish", "block", "take"):
                tx = _c(tx - 0.4, 0.4, 7.2)
        return tx, ty

    def _steer(self, me, tx, ty) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 0.12:
            return 0.0, 0.0
        scale = 1.0 if d > 0.55 else _c(d * 2.4, 0.0, 1.0)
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
            "power": 0.8, "spin_top": 0.2, "spin_side": 0.0, "msg": 0,
        }
