"""Personal-squad partner for grok_47.

Speaks the same one-byte protocol as submission/player.py so the two can pair,
but the role split is inverted: this bot is the feeder / deep cover, and it
yields any ball the spiker (player.py) has already called.

    msg = ROLE | (Y_LANE << 3) | (INTENT << 6)
    ROLE   0 idle, 1 receive, 2 set, 3 spike, 4 block, 5 cover, 6 serve, 7 backoff
    Y_LANE 0..7 -> y = 0.8 + lane * 0.9
    INTENT 0 none, 1 I take it, 2 I feed you, 3 I will spike

No jump-blocks (block_tool at |dy| > 0.58 is an own-side out). Sets are aimed
at x=6.55 inside the pins. Every attack is checked with predict_ball_3d.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import BALL_R, NET_H, predict_ball_3d, step_ball_3d

ROLE_IDLE, ROLE_RECV, ROLE_SET, ROLE_SPIKE = 0, 1, 2, 3
ROLE_BLOCK, ROLE_COVER, ROLE_SERVE, ROLE_BACK = 4, 5, 6, 7
INTENT_NONE, INTENT_TAKE, INTENT_FEED, INTENT_SPIKE = 0, 1, 2, 3

NET_CLEAR_Z = NET_H + BALL_R + 0.10
SUB_DT = 1.0 / 60.0


def _c(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lane(y: float) -> int:
    return int(_c(round((y - 0.8) / 0.9), 0, 7))


def _y(lane: int) -> float:
    return 0.8 + int(_c(lane, 0, 7)) * 0.9


def _pack(role: int, lane: int, intent: int) -> int:
    return (role & 7) | ((lane & 7) << 3) | ((intent & 3) << 6)


def _unpack(m: int) -> Tuple[int, int, int]:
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
        m_role, m_lane, m_intent = _unpack(int(state.get("teammate_msg", 0)))

        traj = predict_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b.get("spin_top", 0.0), b.get("spin_side", 0.0), wx, wy, 170,
        )
        land = self._land(traj)
        touches = int(b["touches_on_side"])
        last_team = int(b["last_touch_team"])
        mate_just = (
            last_team == 0
            and int(b["last_touch_slot"]) == int(mate["slot"])
            and not b["last_touch_was_block"]
        )
        ours = b["x"] < 8.2

        out = self._blank()
        role, intent, lane = ROLE_IDLE, INTENT_NONE, _lane(me["y"])
        tx, ty = (2.3, 6.2) if slot == 1 else (2.6, 1.8)
        mode = "hold"

        # The spiker calling the ball is authoritative. A bare SPIKE role with
        # no intent is just their approach shape and must NOT make me abandon
        # a ball they are not actually taking.
        mate_wants_ball = m_intent in (INTENT_TAKE, INTENT_SPIKE)

        dying = (
            last_team == 1 and land is not None and land[0] < 2.4
            and (land[1] < -0.2 or land[2] < -0.2 or land[2] > 8.2 or land[1] > 8.3)
        )

        if dying:
            mode = "clear"
            role = ROLE_BACK
            tx, ty = 2.8, (6.6 if land[2] < 4 else 1.4)
        elif not can:
            mode = "clear"
            role = ROLE_BACK
            by = land[2] if land else b["y"]
            tx = 1.8
            ty = _c(by + (2.4 if me["y"] >= by else -2.4), 0.6, 7.4)
        elif ours and land is not None and -0.8 <= land[1] <= 8.8 and -1.0 <= land[2] <= 9.0:
            lt, lx, ly = land
            # One owner per touch. If the partner played it, I get out of the
            # way and only swing when the pass actually crests in my reach —
            # running under their receive is what stacked us and double-hit.
            my_eta = self._eta(me, lx, ly)
            their_eta = self._eta(mate, lx, ly)
            if mate_just and touches < 3:
                # The hitter finishes this ball. I clear out behind it so I can
                # neither double-touch it nor collide with the approach.
                mode = "clear"
                role, intent = ROLE_COVER, INTENT_NONE
                tx, ty = 2.0, _c(6.7 if ly < 4 else 1.3, 0.8, 7.2)
                lane = _lane(ty)
            elif (mate_wants_ball or their_eta + 0.12 < my_eta) and not mate_just:
                mode = "clear"
                role = ROLE_COVER
                # far side of the landing spot, deep, so a natural touch is impossible
                tx = 1.9
                ty = _c(7.0 if ly < 4.2 else 1.0, 0.7, 7.3)
                lane = _lane(ty)
            else:
                # I receive. If the partner can attack, this is a set; else I send it over.
                mode = "take"
                partner_ready = (not mate.get("recovering")) and mate.get("stamina", 100) >= 16
                if partner_ready and touches < 2:
                    role = ROLE_SERVE if (touches == 0 and last_team < 0) else ROLE_SET
                    intent = INTENT_FEED
                    lane = _lane(self._feed_y(mate, opps, ly))
                else:
                    role, intent = ROLE_RECV, INTENT_TAKE
                    lane = _lane(ly)
                tx = _c(lx - 0.25, 0.4, 6.6)
                ty = _c(ly, 0.5, 7.5)
        else:
            # their side: I am the deep cover. Never jump at the net.
            # Advertising ROLE_BLOCK tells player.py to drop to x≈2.6, so I
            # only do that when I am the one standing the front line.
            mode = "cover"
            attacker = min(opps, key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"])) if opps else {"y": 4.0, "x": 12.0}
            i_am_deeper = me["x"] + 0.3 < mate["x"]
            tip = self._floor(traj)
            if i_am_deeper:
                role = ROLE_COVER
                if tip is not None and tip[0] < 7.5:
                    tx, ty = _c(tip[0] - 0.4, 1.0, 4.6), _c(tip[1], 0.7, 7.3)
                else:
                    tx, ty = 2.4, _c(attacker["y"], 1.2, 6.8)
            else:
                # front but grounded: hold x≈4.4 and tell the partner to sit deep
                role = ROLE_BLOCK
                cross = self._cross(traj, attacker["y"])
                tx, ty = 4.35, _c(cross, 0.9, 7.1)
            lane = _lane(ty)

        tx, ty = self._apart(tx, ty, me, mate)
        out["move_x"], out["move_y"] = self._go(me, tx, ty)

        reach = float(rules.get("spike_reach", 1.38))
        soon = self._soon(me, b, wx, wy, reach + 0.05)

        # approach jump only when I am the one finishing and the ball is up
        if mode == "finish" and can and land is not None:
            sp = self._apex(traj)
            t_hit = sp[0] if sp is not None else land[0]
            close = math.hypot(tx - me["x"], ty - me["y"]) < 0.9
            if (
                me["on_ground"] and me["stamina"] > 18 and not me["recovering"]
                and close and 0.20 <= t_hit <= 0.46 and me["x"] > 4.6
            ):
                out["jump"] = True

        hit_ok = can and me.get("hit_cd", 1) <= 0.02 and not me.get("recovering")
        ballp = soon
        if hit_ok and ballp is None and self._d3(me, b) <= reach:
            ballp = (b["x"], b["y"], b["z"])

        if hit_ok and ballp is not None:
            cx, cy, cz = ballp
            airborne = (not me["on_ground"]) and me["z"] > 0.42
            must = touches >= 2
            if intent == INTENT_FEED and touches < 2 and not must and mode == "take":
                ax, ay, az, pwr = self._place_set(cx, cy, cz, _y(lane), wx, wy)
                out.update(action="set", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=0.0, spin_side=0.0)
            elif airborne and cz > 1.9 and mode == "finish" and me["x"] > 4.8:
                ax, ay, az, pwr = self._place_shot(cx, cy, cz, opps, wx, wy, rules, me, state)
                out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=0.1, spin_side=0.0)
                intent = INTENT_SPIKE
            elif must and mode != "clear":
                # third touch: put it over high and safe, wherever I am
                out.update(action="set", aim_x=max(1.6, 12.4 - cx), aim_y=(4.0 - cy), aim_z=7.2, power=0.62, spin_top=0.0, spin_side=0.0)
            elif must or (mode == "take" and touches >= 1 and not (intent == INTENT_FEED)):
                # send it over on a high safe arc rather than bump it blind
                ax, ay, az, pwr = self._place_shot(cx, cy, cz, opps, wx, wy, rules, me, state, force_safe=True)
                if airborne and cz > 1.05:
                    out.update(action="spike", aim_x=ax, aim_y=ay, aim_z=az, power=pwr, spin_top=0.05, spin_side=0.0)
                else:
                    out.update(action="set", aim_x=12.6 - cx, aim_y=(4.0 - cy), aim_z=6.6, power=0.7, spin_top=0.0, spin_side=0.0)
            elif intent == INTENT_TAKE and touches < 2:
                # free ball, partner cannot attack: high push to their deep middle
                out.update(action="set", aim_x=max(1.4, 12.8 - cx), aim_y=(4.0 - cy), aim_z=7.0, power=0.66, spin_top=0.0, spin_side=0.0)

        out["msg"] = _pack(role, lane, intent)
        if out["action"] in ("spike", "set", "dive"):
            try:
                with open("/tmp/grok_touch.log", "a") as fh:
                    fh.write(f"Q {out['action']} mode={mode} slot={slot} touch={touches} bz={b['z']:.2f} bx={b['x']:.2f} myz={me['z']:.2f}\n")
            except Exception:
                pass
        return out

    # ------------------------------------------------------------------ aim
    def _feed_y(self, mate, opps, ball_y: float) -> float:
        # One fixed lane. The hitter pre-positions on it; varying the target
        # per touch is what left them chasing the ball to the sideline.
        return 4.0

    def _open_pin(self, opps, ball_y: float) -> float:
        if not opps:
            return 2.6 if ball_y > 4 else 5.4
        # attack away from the nearer front opponent
        front = min(opps, key=lambda o: o["x"])
        return 6.2 if front["y"] < 4.0 else 1.8

    def _place_set(self, bx, by, bz, ty, wx, wy) -> Tuple[float, float, float, float]:
        # Drop the set where the hitter is already waiting (x≈6.2, z≈2.6).
        # Anything that crests over ~3.2m is above a jumping player's hand.
        tx, ty = 5.9, _c(ty, 3.2, 4.8)
        best = None
        for power in (0.28, 0.4, 0.52, 0.66):
            for az in (1.6, 2.2, 2.8, 3.4):
                ax = (tx - bx) - 0.25 * wx
                ay = (ty - by) - 0.25 * wy
                vx, vy, vz = self._set_v(ax, ay, az, power)
                # the engine floors set vertical speed at 6.0, which lofts a
                # short pass over 4m. Scale the whole set down so it crests low.
                horiz = math.hypot(vx, vy) or 1.0
                want_h = min(horiz, max(1.5, (tx - bx) / 0.7))
                scale = want_h / horiz
                vx, vy, vz = vx * scale, vy * scale, min(vz * scale, 4.2)
                traj = predict_ball_3d(bx, by, bz, vx, vy, vz, 0.0, 0.0, wx, wy, 120)
                peak = max((p[3] for p in traj), default=0.0)
                for t, x, y, z, _, _, vz_ in traj:
                    if vz_ < 0.4 and 5.4 <= x <= 7.1 and z < 3.3:
                        if 2.15 <= z <= 3.0 and 0.4 <= t <= 1.4 and 2.4 <= y <= 5.6 and peak <= 3.5:
                            err = abs(x - tx) * 1.3 + abs(y - ty) + abs(z - 2.6) * 0.8 + max(0.0, peak - 3.1)
                            if best is None or err < best[0]:
                                best = (err, ax, ay, az, power)
                        break
        if best is None:
            ax, ay = (tx - bx), (ty - by)
            # short, low: aim_z small so the engine's min vertical speed is the
            # only lift, and power low so it does not race to the net
            return ax, ay, 0.4, 0.3
        # re-derive the scaled velocity as an aim the engine will accept
        ax, ay, az, power = best[1], best[2], best[3], best[4]
        vx, vy, vz = self._set_v(ax, ay, az, power)
        horiz = math.hypot(vx, vy) or 1.0
        want_h = min(horiz, max(1.5, (tx - bx) / 0.7))
        sc = want_h / horiz
        return vx * sc, vy * sc, min(vz * sc, 4.2), 0.35

    def _place_shot(self, bx, by, bz, opps, wx, wy, rules, me, state, force_safe: bool = False):
        base = min(20.0, rules.get("spike_speed", 14.4) * _c(state.get("rally_speed_mult", 1.0), 1.0, 1.4) * 0.9)
        spots = [(13.4, 4.0), (12.4, 2.2), (12.4, 5.8), (14.0, 1.8), (14.0, 6.2), (11.2, 4.0)]
        if opps and not force_safe:
            spots.sort(key=lambda s: -min(math.hypot(s[0] - o["x"], s[1] - o["y"]) for o in opps))
        else:
            spots = [(13.0, 4.0), (12.2, 4.0), (11.4, 3.2), (11.4, 4.8)]
        for tx, ty in spots:
            for az in (3.6, 2.6, 4.8):
                for pwr in (0.58, 0.46, 0.72):
                    ax, ay = tx - bx, (ty - by) - 0.2 * wy
                    m = math.sqrt(ax * ax + ay * ay + az * az) or 1.0
                    aim = (ax / m, ay / m, az / m)
                    if self._in(bx, by, bz, aim, base * pwr, wx, wy):
                        return aim[0] * 6, aim[1] * 6, aim[2] * 6, pwr
        return 4.0, (4.0 - by) * 0.4, 6.2, 0.46

    def _in(self, bx, by, bz, aim, spd, wx, wy) -> bool:
        traj = predict_ball_3d(bx, by, bz, aim[0] * spd, aim[1] * spd, aim[2] * spd, 0.1, 0.0, wx, wy, 160)
        if not traj:
            return False
        crossed, minz = False, 99.0
        for t, x, y, z, *_ in traj:
            if 7.7 <= x <= 8.5:
                crossed = True
                minz = min(minz, z)
            if x > 8.55 and z < NET_CLEAR_Z and not crossed:
                return False
        if not crossed or minz < NET_CLEAR_Z:
            return False
        lx, ly = traj[-1][1], traj[-1][2]
        return 9.4 <= lx <= 15.3 and 0.6 <= ly <= 7.4

    # ----------------------------------------------------------------- geom
    def _soon(self, me, b, wx, wy, reach: float):
        x, y, z = float(b["x"]), float(b["y"]), float(b["z"])
        vx, vy, vz = float(b["vx"]), float(b["vy"]), float(b["vz"])
        st, ss = float(b.get("spin_top", 0.0)), float(b.get("spin_side", 0.0))
        px, py, pz = float(me["x"]), float(me["y"]), float(me["z"]) + 0.74
        if math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) <= reach:
            return (x, y, z)
        for _ in range(4):
            x, y, z, vx, vy, vz, st, ss, _ = step_ball_3d(x, y, z, vx, vy, vz, st, ss, wx, wy, SUB_DT)
            if math.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2) <= reach:
                return (x, y, z)
        return None

    def _land(self, traj) -> Optional[Tuple[float, float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if z <= 0.55 and vz <= 0:
                return t, x, y
        if traj:
            p = traj[-1]
            return p[0], p[1], p[2]
        return None

    def _apex(self, traj) -> Optional[Tuple[float, float, float, float]]:
        best = None
        for t, x, y, z, vx, vy, vz in traj:
            if 5.0 <= x <= 7.4 and 2.2 <= z <= 3.55 and vz < 1.2 and 0.5 <= y <= 7.5:
                err = abs(z - 2.85) + abs(x - 6.5) * 0.35
                if best is None or err < best[0]:
                    best = (err, t, x, y, z)
        return None if best is None else (best[1], best[2], best[3], best[4])

    def _cross(self, traj, fallback: float) -> float:
        prev = None
        for t, x, y, z, vx, vy, vz in traj:
            if prev is not None and prev[1] > 8.0 >= x and z > 1.0:
                return y
            prev = (t, x, y, z)
        return fallback

    def _floor(self, traj) -> Optional[Tuple[float, float]]:
        for t, x, y, z, vx, vy, vz in traj:
            if z <= BALL_R + 0.06 and vz <= 0:
                return x, y
        return None

    def _eta(self, p, x, y) -> float:
        d = math.hypot(p["x"] - x, p["y"] - y)
        spd = 6.3 * (0.72 + 0.28 * p.get("stamina", 80) / 100.0)
        if p.get("recovering"):
            spd *= 0.36
        return d / max(1.5, spd)

    def _apart(self, tx, ty, me, mate) -> Tuple[float, float]:
        if math.hypot(tx - mate["x"], ty - mate["y"]) < 1.4:
            if me["y"] >= mate["y"]:
                ty = _c(max(ty, mate["y"] + 1.55), 0.6, 7.4)
            else:
                ty = _c(min(ty, mate["y"] - 1.55), 0.6, 7.4)
        return tx, ty

    def _go(self, me, tx, ty) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        d = math.hypot(dx, dy)
        if d < 0.14:
            return 0.0, 0.0
        s = 1.0 if d > 0.6 else d * 2.2
        return dx / d * s, dy / d * s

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
            "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.5,
            "power": 0.7, "spin_top": 0.1, "spin_side": 0.0, "msg": 0,
        }
