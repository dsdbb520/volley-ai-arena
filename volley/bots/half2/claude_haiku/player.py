"""Team_7 [REDACTED] player — cooperative 3D beach volleyball (v5).

Locked contract with teammate gemini_carbon (msg 1-byte protocol):
  * NEVER double-hit: can_touch==False => never touch the ball.
    CRITICAL: engine also triggers a natural_hit within 1.08m regardless of
    action, so when can't touch we actively evade the predicted ball path.
  * Receiver chosen by identical geometry on both sides:
      eligible = can_touch; both eligible -> smaller d to predicted landing
      point; if |d0-d1| <= 0.25 -> slot 0 receives; else closer one.
      The non-receiver backs off >1.5m from the ball and holds net-front home.
  * 3-touch relay:
      touch 0 (receive): wind-compensated set to net-front teammate (x≈6.2).
      touch 1: spike at net for +22% combo when positioned; else set back.
      touch 2: MUST go over net (spike if possible, else firm deep set).
      Never allow 4th touch on our side.
  * 1-byte msg (low 3 bits = intent, optional target Y in bit 7):
      0 idle, 1 I receive, 2 I just touched (next is yours),
      3 I set to you for spike, 4 I block, 5 I dive/recover, 6 I spike.
      msg = 0x80 | (ybin<<3) | intent, ybin = clamp(int(target_y*2), 0, 15).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import (
    BALL_R,
    BLOCK_REACH,
    COURT_X,
    COURT_Y,
    GRAVITY_BALL,
    NET_H,
    NET_X,
    SIM_DT,
    SPIKE_REACH,
    SPIKE_BASE_SPEED,
    predict_ball_3d,
    step_ball_3d,
)

BLOCK_REACH = 1.35
NATURAL_HIT_R = 1.08  # PLAYER_R + BALL_R + 0.16; avoid when we cannot touch
MAX_TOUCHES = 3

INT_IDLE = 0
INT_I_RECEIVE = 1
INT_JUST_TOUCHED = 2
INT_SET_TO_MATE = 3
INT_I_BLOCK = 4
INT_I_DIVE = 5
INT_I_SPIKE = 6
BIT_TARGET = 0x80


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _encode_msg(intent: int, target_y: float | None = None) -> int:
    y = 4.0 if target_y is None else _clamp(target_y, 0.25, 7.75)
    ybin = min(15, max(0, int(y * 2)))
    return BIT_TARGET | (ybin << 3) | (intent & 7)


def _avoid_mate(mx, my, my_x, my_y, mate_x, mate_y, min_sep=1.35):
    """Steer away from the teammate to avoid the 3D collision bonk."""
    rx, ry = my_x - mate_x, my_y - mate_y
    rd = math.hypot(rx, ry)
    if rd < min_sep:
        if rd < 1e-4:
            rx, ry, rd = 0.0, -1.0, 1.0
        push = (min_sep - rd) * 2.0
        mx += (rx / rd) * push
        my += (ry / rd) * push
        m = math.hypot(mx, my)
        if m > 1.0:
            mx, my = mx / m, my / m
    return mx, my

class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.step = 0
        self.spike_pending = False
        self.did_touch0 = False  # I performed the touch-0 set this rally

    # ------------------------------------------------------------------ predict
    def _predict_landing(self, b: Dict[str, Any], wx: float, wy: float):
        """Predicted landing point (z<=1.2, falling); fallback traj[-1]."""
        traj = predict_ball_3d(
            b["x"], b["y"], b["z"],
            b["vx"], b["vy"], b["vz"],
            b.get("spin_top", 0.0), b.get("spin_side", 0.0),
            wx, wy, 260,
        )
        lx, ly = b["x"], b["y"]
        found = False
        for _t, x, y, z, _vx, _vy, vz in traj:
            if z <= 1.2 and vz <= 0:
                lx, ly = x, y
                found = True
                break
        if not found and traj:
            _t, lx, ly, _z, _vx, _vy, _vz = traj[-1]
        return _clamp(lx, 0.0, 16.0), _clamp(ly, 0.0, 8.0), traj

    def _closest_approach(self, me_x, me_y, traj, seconds: float = 1.8):
        """Closest (t,x,y,z) of ball to me within `seconds`; returns (mind, t,x,y,z)."""
        best = (1e9, None, None, None, None)
        for t, x, y, z, _vx, _vy, _vz in traj:
            if t > seconds:
                break
            d = math.hypot(x - me_x, y - me_y)
            if d < best[0]:
                best = (d, t, x, y, z)
        return best

    def _set_params(self, bx: float, by: float, bz: float, tx: float, ty: float, tz: float, wx: float, wy: float):
        """Wind-compensated set to (tx, ty, tz). Returns (aim_x,aim_y,aim_z, power)."""
        best = None
        best_err = 1e9
        for vz0 in (7.0, 7.8, 8.6, 9.4, 10.2):
            disc = vz0 * vz0 - 2.0 * GRAVITY_BALL * (tz - bz)
            if disc <= 0.25:
                continue
            T = (vz0 + math.sqrt(disc)) / GRAVITY_BALL
            if T < 0.30:
                continue
            vx0 = (tx - bx - 0.48 * wx * T * T) / (0.94 * T)
            vy0 = (ty - by - 0.48 * wy * T * T) / (0.94 * T)
            spd = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)
            if spd > 11.38:
                sc = 11.38 / spd
                vx0 *= sc
                vy0 *= sc
                vz0 *= sc
                spd = 11.38
            # Engine maps power -> speed = 6.2 + power*5.2 clamped to [8.02, 11.4];
            # keep candidates in that exact-match band so the rollout matches.
            if spd < 8.02:
                continue
            # Correct wind/drag residual: rollout to T, then adjust toward target.
            steps_T = max(1, int(round(T / SIM_DT)))
            for _corr in range(2):
                x, y, z = bx, by, bz
                vx, vy, vz = vx0, vy0, vz0
                ok = True
                for _ in range(steps_T):
                    x, y, z, vx, vy, vz, _st, _ss, hit_net = step_ball_3d(
                        x, y, z, vx, vy, vz, 0.0, 0.0, wx, wy, SIM_DT)
                    if hit_net or z <= 0.30 or x < -0.6 or x > 16.6 or y < -0.6 or y > 8.6:
                        ok = False
                        break
                if not ok:
                    break
                ex, ey = tx - x, ty - y
                if _corr == 0:
                    vx0 += ex / max(T, 0.2)
                    vy0 += ey / max(T, 0.2)
                    spd = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)
                    if spd > 11.38:
                        sc = 11.38 / spd
                        vx0 *= sc; vy0 *= sc; vz0 *= sc
                        spd = 11.38
                    if spd < 8.02:
                        ok = False
                        break
                else:
                    err = math.hypot(ex, ey) + abs(tz - z) * 0.5
            if not ok:
                continue
            # Confirm subsequent descent lands in-bounds (penalize setups that fly out).
            land_pen = 0.0
            x, y, z = bx, by, bz
            vx, vy, vz = vx0, vy0, vz0
            for _ in range(steps_T + 180):
                x, y, z, vx, vy, vz, _st, _ss, hit_net = step_ball_3d(
                    x, y, z, vx, vy, vz, 0.0, 0.0, wx, wy, SIM_DT)
                if hit_net:
                    ok = False
                    break
                if z <= 0.36:
                    if not (0.0 <= x <= 16.0 and 0.0 <= y <= 8.0):
                        land_pen = 6.0
                    break
                if x < -0.8 or x > 16.8 or y < -0.8 or y > 8.8:
                    ok = False
                    break
            if not ok:
                continue
            if err + land_pen < best_err:
                best_err = err + land_pen
                mag = math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0) or 1.0
                power = _clamp((spd - 6.2) / 5.2, 0.35, 1.0)
                best = ((vx0 / mag, vy0 / mag, vz0 / mag), power)
        if best is not None:
            return best
        # fallback: gentle lob toward target
        dx, dy, dz = tx - bx, ty - by, tz - bz
        mag = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        return (dx / mag, dy / mag, max(0.35, dz / mag)), 0.55

    def _spike_safe(self, bx, by, bz, aim_x, aim_y, aim_z, power, wx, wy, rsm=1.0, combo_mult=1.0):
        """True only if the spike clears the net AND lands in bounds (0<=x<=16, 0<=y<=8).
        Predict at conservative base speed so we do not over-predict distance/out.
        The real spike at apex has ~zero imperfection, so aim stays accurate.
        """
        spd = SPIKE_BASE_SPEED * power
        mag = math.sqrt(aim_x * aim_x + aim_y * aim_y + aim_z * aim_z) or 1.0
        nx, ny, nz = aim_x / mag, aim_y / mag, aim_z / mag
        vx, vy, vz = nx * spd, ny * spd, nz * spd
        x, y, z = bx, by, bz
        cleared = False
        landed_in = False
        for _ in range(300):
            x, y, z, vx, vy, vz, _st, _ss, hit_net = step_ball_3d(
                x, y, z, vx, vy, vz, 0.0, 0.0, wx, wy, SIM_DT)
            if hit_net:
                return False
            if (not cleared) and x >= NET_X:
                cleared = z > (NET_H + BALL_R)
            if z <= BALL_R:
                landed_in = cleared and (0.0 <= x <= COURT_X) and (0.0 <= y <= COURT_Y)
                break
            if x < -1.0 or x > 17.0 or y < -1.0 or y > 9.0:
                return False
        return cleared and landed_in

    # ------------------------------------------------------------------ decide
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        self.step += 1
        b = state["ball"]
        me = state["self"]
        mate = state["teammate"]
        slot = int(state["slot"])
        mate_slot = 1 - slot
        can_touch = bool(state["can_touch"])
        touches = int(b.get("touches_on_side", 0))
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        my_x, my_y, my_z = me["x"], me["y"], me["z"]
        on_ground = bool(me["on_ground"])
        recovering = bool(me["recovering"])
        diving = bool(me["diving"])
        ball_side = bool(b.get("on_my_side", True))
        bvx = float(b.get("vx", 0.0))
        last_rel = b.get("last_touch_team", -1)
        last_slot = b.get("last_touch_slot", -1)
        last_was_block = bool(b.get("last_touch_was_block", False))

        mate_msg = int(state.get("teammate_msg", 0))
        mate_intent = mate_msg & 7
        mate_target_y = None
        if mate_msg & BIT_TARGET:
            ybin = (mate_msg >> 3) & 15
            mate_target_y = ybin * 0.5 + 0.25

        # Extra safety: clear pending spike whenever I cannot touch (avoids
        # airborne spike after a natural_hit ground touch -> double-hit).
        if (not can_touch) or (last_rel == 0 and touches >= MAX_TOUCHES):
            self.spike_pending = False

        lx, ly, traj = self._predict_landing(b, wx, wy)

        # ---- can_touch / mate_can (identical derivation on both sides) ----
        # can_touch: False only if I touched last (and not post-block).
        me_eligible = can_touch
        if last_rel == 0:
            if last_slot == mate_slot and not last_was_block:
                mate_can = False
            else:
                mate_can = True
        else:
            mate_can = True

        three_touches_done = (last_rel == 0 and touches >= MAX_TOUCHES)

        # ---- who receives (deterministic; tie -> slot 0) ----
        d_me = math.hypot(lx - my_x, ly - my_y)
        d_mate = math.hypot(lx - mate["x"], ly - mate["y"])
        if me_eligible and not mate_can:
            i_receive = True
        elif mate_can and not me_eligible:
            i_receive = False
        elif me_eligible and mate_can:
            if abs(d_me - d_mate) <= 0.25:
                i_receive = (slot == 0)
            else:
                i_receive = d_me < d_mate
        else:
            i_receive = False

        bx, by, bz = b["x"], b["y"], b["z"]
        d3 = math.sqrt((bx - my_x) ** 2 + (by - my_y) ** 2 + (bz - (my_z + 0.74)) ** 2)
        near = d3 <= SPIKE_REACH
        airborne = my_z > 0.38

        # Landing tracker: if I land without having executed a pending spike,
        # abandon it. A stale spike_pending surviving to ground level can fire
        # an airborne spike after a natural_hit ground touch -> double-hit.
        if on_ground and getattr(self, "was_airborne", False):
            if self.spike_pending and not near:
                self.spike_pending = False
        self.was_airborne = airborne

        action = "none"
        aim_x, aim_y, aim_z = 1.0, 0.0, 0.25
        power = 0.85
        spin_top, spin_side = 0.0, 0.0
        jump = False
        msg = _encode_msg(INT_IDLE, ly)
        tx, ty = 6.0, (2.0 if slot == 0 else 6.0)

        # ================================================================
        # PRIORITY 0: I cannot touch -> active 3D evasion (no natural_hit!)
        # ================================================================
        if (not me_eligible) or three_touches_done:
            # If I just set touch 0, remember so I back off on touch 1.
            if last_slot == slot and last_rel == 0:
                self.did_touch0 = True
            # Find where the ball will come closest to me.
            mind, _mt, mx_b, my_b, mz_b = self._closest_approach(my_x, my_y, traj, 1.8)
            if mind < 2.2 and mx_b is not None:
                # Run directly away from the ball's closest approach point.
                ax, ay = my_x - mx_b, my_y - my_b
                dm = math.hypot(ax, ay) or 1.0
                tx = my_x + (ax / dm) * 2.6
                ty = my_y + (ay / dm) * 2.6
                # Also steer clear of teammate.
                avoid = (mate["x"] + mate["vx"] * 0.12,
                         mate["y"] + mate["vy"] * 0.12, 1.6)
                md = math.hypot(tx - avoid[0], ty - avoid[1])
                if md < 1.6 and md > 1e-4:
                    tx = avoid[0] + (tx - avoid[0]) / md * 1.6
                    ty = avoid[1] + (ty - avoid[1]) / md * 1.6
            else:
                tx, ty = 6.0, (2.0 if slot == 0 else 6.0)
            tx = _clamp(tx, 0.0, 16.0)
            ty = _clamp(ty, 0.0, 8.0)
            msg = _encode_msg(INT_JUST_TOUCHED, ty)
            # ---- movement ----
            dx, dy = tx - my_x, ty - my_y
            d = math.hypot(dx, dy)
            max_spd = 0.36 if recovering else 1.0
            mx = (dx / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
            my = (dy / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
            mx, my = _avoid_mate(mx, my, my_x, my_y, mate["x"], mate["y"])
            return {
                "move_x": mx, "move_y": my, "jump": False, "action": "none",
                "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2,
                "power": 0.8, "spin_top": 0.0, "spin_side": 0.0,
                "msg": msg,
            }

        # ================================================================
        # NON-RECEIVER: hold net-front home, stay away from ball, maybe block
        # ================================================================
        if not i_receive:
            if mate_intent == INT_SET_TO_MATE and mate_target_y is not None:
                # Mate set to me -> go to net-front spike spot.
                tx, ty = 6.15, mate_target_y
            else:
                home_y = 2.0 if slot == 0 else 6.0
                if abs(my_x - NET_X) < 1.6 and abs(mate["x"] - NET_X) < 1.6:
                    home_y = 2.0 if my_y < 4.0 else 6.0
                tx, ty = 6.0, home_y
            # Back off from ball to avoid natural_hit (1.08m).
            if d3 < 1.9:
                ax, ay = my_x - bx, my_y - by
                dm = math.hypot(ax, ay) or 1.0
                tx = my_x + (ax / dm) * 2.2
                ty = my_y + (ay / dm) * 2.2
            tx = _clamp(tx, 0.0, 16.0)
            ty = _clamp(ty, 0.0, 8.0)

            # Block opponent spike at net (opponent ball always comes vx<0 in our view).
            if (not ball_side) and bvx < -1.5 and abs(my_x - NET_X) < 1.65 \
               and bz >= 1.55 and d3 <= BLOCK_REACH and on_ground and not recovering and not diving:
                jump = True
                action = "block"
                msg = _encode_msg(INT_I_BLOCK, ty)
            elif mate_intent == INT_SET_TO_MATE and mate_target_y is not None \
                 and on_ground and abs(my_x - NET_X) < 1.65 and not recovering and not diving:
                # Jump to spike mate's set when ball is reachable soon.
                if d3 < 3.2:
                    # Only commit to a spike if it will clear the net; else set back.
                    aim_dx = 12.4 - bx
                    aim_dy = (0.8 if by < 4.0 else 7.2) - by
                    aim_hd = math.hypot(aim_dx, aim_dy) or 1.0
                    aim_z = -0.10 if (bz > 3.05 and bx > 6.4) else 0.16
                    if my_z >= 1.05 and abs(me.get("vz", 0.0)) <= 2.25 and self._spike_safe(bx, by, bz, aim_dx/aim_hd, aim_dy/aim_hd, aim_z, 0.92, wx, wy, state.get("rally_speed_mult", 1.0), 1.22 if touches >= 1 else 1.0):
                        jump = True
                        self.spike_pending = True
                        msg = _encode_msg(INT_I_SPIKE, ty)
                    else:
                        jump = False
                        self.spike_pending = False
                        msg = _encode_msg(INT_IDLE, ty)
                else:
                    msg = _encode_msg(INT_IDLE, ty)
            else:
                msg = _encode_msg(INT_IDLE, ly)

            # ---- movement ----
            dx, dy = tx - my_x, ty - my_y
            d = math.hypot(dx, dy)
            max_spd = 0.36 if recovering else 1.0
            mx = (dx / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
            my = (dy / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
            mx, my = _avoid_mate(mx, my, my_x, my_y, mate["x"], mate["y"])

            # Execute pending spike when airborne.
            if self.spike_pending and airborne and near and not diving and not recovering:
                ty_aim = 0.8 if by < 4.0 else 7.2
                dxs = 12.4 - bx
                dys = ty_aim - by
                hd = math.hypot(dxs, dys) or 1.0
                aim_z = -0.10 if (bz > 3.05 and bx > 6.4) else 0.16
                if my_z >= 1.05 and abs(me.get("vz", 0.0)) <= 2.25 and self._spike_safe(bx, by, bz, dxs/hd, dys/hd, aim_z, 0.92, wx, wy, state.get("rally_speed_mult", 1.0), 1.22 if touches >= 1 else 1.0):
                    action = "spike"
                    jump = False
                    self.spike_pending = False
                    aim_x = dxs / hd
                    aim_y = dys / hd
                    aim_z = aim_z
                    spin_top = 0.95
                    power = 0.92
                    msg = _encode_msg(INT_I_SPIKE, ty_aim)
                else:
                    # Net-bound spike would rebound onto us -> abandon it.
                    self.spike_pending = False

            return {
                "move_x": mx, "move_y": my, "jump": jump, "action": action,
                "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
                "power": power, "spin_top": spin_top, "spin_side": spin_side,
                "msg": msg,
            }

        # ================================================================
        # RECEIVER: play the ball
        # ================================================================
        # Candidate spike aim (used in airborne/near branch and pending spike).
        _ty_aim = 0.8 if by < 4.0 else 7.2
        _dxs = 12.4 - bx
        _dys = _ty_aim - by
        _hd = math.hypot(_dxs, _dys) or 1.0
        _aim_z = -0.10 if (bz > 3.05 and bx > 6.4) else 0.16
        _air_spike_ok = near and not diving and (
            touches >= 1 or self.spike_pending) and my_z >= 1.05 and abs(me.get("vz", 0.0)) <= 2.25 and self._spike_safe(
                bx, by, bz, _dxs/_hd, _dys/_hd, _aim_z, 0.92, wx, wy, state.get("rally_speed_mult", 1.0), 1.22 if touches >= 1 else 1.0)
        if airborne and _air_spike_ok:
            # In the air with ball in reach and shot will clear the net -> SPIKE.
            action = "spike"
            jump = False
            self.spike_pending = False
            spin_top = 0.95
            aim_x = _dxs / _hd
            aim_y = _dys / _hd
            aim_z = _aim_z
            power = 0.92
            msg = _encode_msg(INT_I_SPIKE, _ty_aim)
        elif near and not diving:
            # On the ground, ball in reach.
            if touches == 0:
                # Receive -> wind-compensated set to net-front teammate.
                self.did_touch0 = True
                target_y = mate_target_y if mate_target_y is not None else mate["y"]
                target_y = _clamp(target_y, 0.5, 7.5)
                action = "set"
                (aim_x, aim_y, aim_z), power = self._set_params(
                    bx, by, bz, 6.15, target_y, 2.45, wx, wy)
                msg = _encode_msg(INT_SET_TO_MATE, target_y)
            elif touches == 1:
                # Mate set to me -> spike (combo).
                if on_ground and abs(my_x - NET_X) < 1.65:
                    jump = True
                    self.spike_pending = True
                    action = "none"
                    tx, ty = 6.0, my_y
                    msg = _encode_msg(INT_I_SPIKE, my_y)
                else:
                    # Out of position -> set back to mate near net.
                    target_y = _clamp(mate["y"], 0.5, 7.5)
                    action = "set"
                    (aim_x, aim_y, aim_z), power = self._set_params(
                        bx, by, bz, 6.15, target_y, 2.45, wx, wy)
                    msg = _encode_msg(INT_SET_TO_MATE, target_y)
            elif touches == 2:
                # Third touch: MUST go over net. Spike if positioned else deep set.
                if on_ground and abs(my_x - NET_X) < 1.65:
                    jump = True
                    self.spike_pending = True
                    action = "none"
                    tx, ty = 6.0, my_y
                    msg = _encode_msg(INT_I_SPIKE, my_y)
                else:
                    action = "set"
                    (aim_x, aim_y, aim_z), power = self._set_params(
                        bx, by, bz, 12.0, 4.0, 1.0, wx, wy)
                    msg = _encode_msg(INT_SET_TO_MATE, 4.0)
            else:
                # touches >= 3: should not happen (handled by evasion), but back off.
                ax, ay = my_x - bx, my_y - by
                dm = math.hypot(ax, ay) or 1.0
                tx = my_x + (ax / dm) * 3.0
                ty = my_y + (ay / dm) * 3.0
                msg = _encode_msg(INT_JUST_TOUCHED, ly)
        else:
            # Ball not yet in reach: run to intercept / landing point.
            tx, ty = lx, ly
            if touches in (1, 2) and on_ground and abs(my_x - NET_X) < 1.65:
                # At net ready for jump-spike: jump when ball is close.
                if d3 < 3.0:
                    jump = True
                    self.spike_pending = True
                    msg = _encode_msg(INT_I_SPIKE, ly)
                else:
                    msg = _encode_msg(INT_I_RECEIVE, ly)
            else:
                msg = _encode_msg(INT_I_RECEIVE, ly)

        # ---- movement ----
        dx, dy = tx - my_x, ty - my_y
        d = math.hypot(dx, dy)
        max_spd = 0.36 if recovering else 1.0
        mx = (dx / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
        my = (dy / d) * min(max_spd, d * 2.0) if d > 1e-4 else 0.0
        mx, my = _avoid_mate(mx, my, my_x, my_y, mate["x"], mate["y"])

        # Execute pending spike when airborne.
        if self.spike_pending and airborne and near and not diving and not recovering:
            ty_aim = 0.8 if by < 4.0 else 7.2
            dxs = 12.4 - bx
            dys = ty_aim - by
            hd = math.hypot(dxs, dys) or 1.0
            aim_z = -0.10 if (bz > 3.05 and bx > 6.4) else 0.16
            if self._spike_safe(bx, by, bz, dxs/hd, dys/hd, aim_z, 0.92, wx, wy):
                action = "spike"
                jump = False
                self.spike_pending = False
                aim_x = dxs / hd
                aim_y = dys / hd
                spin_top = 0.95
                power = 0.92
                msg = _encode_msg(INT_I_SPIKE, ty_aim)
            else:
                # Net-bound spike would rebound onto us -> abandon it.
                self.spike_pending = False

        return {
            "move_x": mx, "move_y": my, "jump": jump, "action": action,
            "aim_x": aim_x, "aim_y": aim_y, "aim_z": aim_z,
            "power": power, "spin_top": spin_top, "spin_side": spin_side,
            "msg": msg,
        }
