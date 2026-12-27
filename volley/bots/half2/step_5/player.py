"""Team_6 cooperative volleyball player.

The player uses the shared deterministic physics both to meet the ball and to
choose a safe, defended spike.  The one-byte protocol is:
  0 idle, 1 receiving, 2 just touched/clearing, 3 setting at the net,
  4 set complete/attack now, 5 dive, 6 blocking, 7 yield, 8 serving, 9 spiking.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from engine.sim import predict_ball_3d, step_ball_3d

DT = 1.0 / 15.0
CLAMP = lambda v, a, b: a if v < a else (b if v > b else v)


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.rally = -1
        self.was_set = False
        self.last_touch_key = None
        self.jump_lock = 0

    def _reset(self, state: Dict[str, Any]) -> None:
        self.rally = state.get("rally", -1)
        self.was_set = False
        self.last_touch_key = None
        self.jump_lock = 0

    @staticmethod
    def _move(me: Dict[str, Any], tx: float, ty: float, urgent: bool = False) -> Tuple[float, float]:
        dx, dy = tx - me["x"], ty - me["y"]
        if not urgent:
            dx -= 0.095 * me.get("vx", 0.0)
            dy -= 0.095 * me.get("vy", 0.0)
        d = math.hypot(dx, dy)
        if d < 0.035:
            return 0.0, 0.0
        # Cruise at 70% when there is plenty of time: this regenerates sand
        # stamina instead of spending it continuously in a long rally.
        mag = 1.0 if urgent or d < 2.0 else 0.70
        mag = min(mag, d * 3.0)
        return dx / d * mag, dy / d * mag

    @staticmethod
    def _safe_xy(x: float, y: float) -> Tuple[float, float]:
        return CLAMP(x, -1.65, 7.30), CLAMP(y, -1.65, 9.65)

    def _intercept(self, traj: List[Tuple[float, ...]], me: Dict[str, Any],
                   max_z: float = 2.65) -> Tuple[float, float, float]:
        """First trajectory sample this athlete can meet, including acceleration."""
        px, py = me["x"], me["y"]
        vx, vy = me["vx"], me["vy"]
        fatigue = 0.70 + 0.30 * me["stamina"] / 100.0
        speed = 6.3 * fatigue
        landing = traj[-1] if traj else (1.0, me["x"], me["y"], 0.36, 0, 0, 0)
        best = (landing[1], landing[2], landing[0])
        for row in traj:
            t, x, y, z = row[0], row[1], row[2], row[3]
            if z < 0.32:
                break
            dx, dy = x - px, y - py
            d = math.hypot(dx, dy)
            if d > 1e-5:
                desired = min(speed, d * 5.0)
                dvx, dvy = dx / d * desired - vx, dy / d * desired - vy
                dv = math.hypot(dvx, dvy)
                if dv > 25.0 * DT:
                    dvx, dvy = dvx * (25.0 * DT / dv), dvy * (25.0 * DT / dv)
                vx, vy = vx + dvx, vy + dvy
            px += vx * DT
            py += vy * DT
            reach = 1.16 + max(0.0, me["z"]) * 0.25
            if math.hypot(x - px, y - py) <= reach and z <= max_z + max(0.0, me["z"]):
                return x, y, t
            if z <= 0.40 and d < 2.5:
                best = (x, y, t)
        return best

    @staticmethod
    def _landing(traj: List[Tuple[float, ...]], bx: float, by: float) -> Tuple[float, float, float]:
        for row in traj:
            if row[3] <= 0.40:
                return row[1], row[2], row[0]
        return traj[-1][1], traj[-1][2], traj[-1][0] if traj else 1.0

    @staticmethod
    def _d3(b: Dict[str, Any], me: Dict[str, Any]) -> float:
        return math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 +
                         (b["z"] - me["z"] - 0.74) ** 2)

    def _set_plan(self, b: Dict[str, Any], mate: Dict[str, Any], wind: Dict[str, float],
                  second: bool) -> Tuple[float, float, float, float]:
        """Time-parameterised set solver, verified with the exact physics."""
        if second:
            tx, ty, tz = 6.85, (2.6 if mate.get("slot") == 0 else 5.4), 2.70
        else:
            # A high first touch lets the mate attack immediately on touch #2;
            # it is also easier to reach than the engine's minimum 6m/s set arc.
            tx, ty, tz = (7.0 if b["x"] > 5.6 else 6.3), (2.6 if mate.get("slot") == 0 else 5.4), 3.20
        cb = dict(b)
        cx, cy, cz, cvx, cvy, cvz, cst, css, _ = step_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"], wind["x"], wind["y"])
        best = None
        tau = 0.32
        while tau <= 1.45:
            # Lead the moving air a little; the exact rollout below decides
            # whether this compensation actually helps.
            vx = (tx - cx) / tau - wind["x"] * tau * 0.50
            vy = (ty - cy) / tau - wind["y"] * tau * 0.50
            vz = (tz - cz) / tau + 6.1 * tau
            mag = math.sqrt(vx * vx + vy * vy + vz * vz)
            power = CLAMP((mag - 6.2) / 5.2, 0.0, 1.0)
            spd = CLAMP(6.2 + power * 5.2, 6.5, 11.4)
            nx, ny, nz = vx / mag, vy / mag, vz / mag
            x, y, z = cx, cy, cz
            svx, svy, svz = nx * spd, ny * spd, max(6.0, nz * spd)
            st = ss = 0.0
            score = 1e9
            crossed = False
            for k in range(110):
                x, y, z, svx, svy, svz, st, ss, net = step_ball_3d(
                    x, y, z, svx, svy, svz, st, ss, wind["x"], wind["y"])
                d = math.sqrt((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2)
                d += abs((k + 1) / 60.0 - tau) * 0.12
                if d < score:
                    score = d
                if x > 7.95:
                    crossed = True
                if z <= 0.36:
                    break
            if crossed:
                score += 25.0
            if z <= 0.36 and not (0.0 <= x <= 8.0 and 0.0 <= y <= 8.0):
                score += 60.0
            score += abs(tau - 0.80) * 0.08
            if best is None or score < best[0]:
                best = (score, vx, vy, vz, power)
            tau += 0.035
        if best is None:
            return tx - cb["x"], ty - cb["y"], 2.0, 0.65
        return best[1], best[2], best[3], best[4]

    def _free_ball(self, b: Dict[str, Any], wind: Dict[str, float]) -> Dict[str, float]:
        """Safe third-touch / emergency free ball, verified to land in."""
        tx, ty, tz = 13.2, 4.0, 0.40
        cx, cy, cz, cvx, cvy, cvz, cst, css, _ = step_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"], wind["x"], wind["y"])
        best = None
        tau = 0.80
        while tau <= 1.75:
            vx = (tx - cx) / tau - wind["x"] * tau * 0.50
            vy = (ty - cy) / tau - wind["y"] * tau * 0.50
            vz = (tz - cz) / tau + 6.1 * tau
            mag = math.sqrt(vx * vx + vy * vy + vz * vz)
            power = CLAMP((mag - 6.2) / 5.2, 0.0, 1.0)
            spd = CLAMP(6.2 + power * 5.2, 6.5, 11.4)
            nx, ny, nz = vx / mag, vy / mag, vz / mag
            x, y, z = cx, cy, cz
            svx, svy, svz = nx * spd, ny * spd, max(6.0, nz * spd)
            st = ss = 0.0
            net_h = 99.0
            for _ in range(150):
                x, y, z, svx, svy, svz, st, ss, hit = step_ball_3d(
                    x, y, z, svx, svy, svz, st, ss, wind["x"], wind["y"])
                if x >= 7.86:
                    net_h = min(net_h, z)
                if z <= 0.36:
                    break
            if z <= 0.40 and 8.2 <= x <= 15.2 and 0.5 <= y <= 7.5 and net_h > 2.75:
                err = abs(x - tx) + abs(y - ty) + abs(tau - 1.2) * 0.2
                if best is None or err < best[0]:
                    best = (err, vx, vy, vz, power)
            tau += 0.04
        if best is None:
            return {"aim_x": 12.5 - b["x"], "aim_y": 4.0 - b["y"],
                    "aim_z": 4.0, "power": 0.90, "spin_top": 0.0, "spin_side": 0.0}
        return {"aim_x": best[1], "aim_y": best[2], "aim_z": best[3],
                "power": best[4], "spin_top": 0.0, "spin_side": 0.0}

    def _attack(self, b: Dict[str, Any], me: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """Search deep targets and discard any trajectory that fails to clear the net."""
        wind = state["wind"]
        combo = bool(b.get("combo_fire")) and b.get("last_touch_team") == 0
        is_serve = b.get("last_touch_team") == -1
        # Contact happens during the four physics substeps after this decision.
        # Aim from the first-substep contact state, not the older observation.
        b = dict(b)
        bx, by, bz, bvx, bvy, bvz, bst, bss, _ = step_ball_3d(
            b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"], wind["x"], wind["y"])
        bx, by, bz, bvx, bvy, bvz, bst, bss, _ = step_ball_3d(
            bx, by, bz, bvx, bvy, bvz, bst, bss, wind["x"], wind["y"])
        bx, by, bz, bvx, bvy, bvz, bst, bss, _ = step_ball_3d(
            bx, by, bz, bvx, bvy, bvz, bst, bss, wind["x"], wind["y"])
        bx, by, bz, bvx, bvy, bvz, bst, bss, _ = step_ball_3d(
            bx, by, bz, bvx, bvy, bvz, bst, bss, wind["x"], wind["y"])
        b.update(x=bx, y=by, z=bz)
        esc = state.get("rally_speed_mult", 1.0)
        approach = 6.3
        momentum = 0.78 + 0.28 * CLAMP(approach / 6.3, 0.0, 1.0)
        apex_err = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        height_pen = max(0.0, 1.0 - me["z"]) * 0.22
        timing = CLAMP(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)
        speed = 14.4 * momentum * timing * esc * (1.22 if combo else 1.0)
        speed = min(speed, 20.5)
        spin_top = 0.30
        best = None
        powers = (0.78, 0.62, 0.46) if is_serve else ((1.0, 0.80, 0.60, 0.42) if b["z"] < 3.0 else (1.0, 0.78))
        for power in powers:
            shot_speed = min(speed * power, 20.5)
            for tx in ((13.2,) if is_serve else (14.0, 12.4, 11.1)):
                for ty in ((4.0,) if is_serve else (1.15, 2.4, 4.0, 5.6, 6.85)):
                    for dz in (2.40, 1.80, 1.20, 0.60, 0.0, -0.60, -1.20):
                        ax, ay, az = tx - b["x"], ty - b["y"], dz
                        mag = math.sqrt(ax * ax + ay * ay + az * az)
                        nx, ny, nz = ax / mag, ay / mag, az / mag
                        vx, vy, vz = nx * shot_speed, ny * shot_speed, nz * shot_speed
                        # Cheap net-clearance prefilter avoids most long rollouts.
                        if vx > 0.1:
                            tn = (8.0 - b["x"]) / vx
                            zn = b["z"] + vz * tn - 6.1 * tn * tn
                            min_net_z = 3.12 if is_serve else 2.88
                            if tn > 0 and zn < min_net_z:
                                continue
                        x, y, z = b["x"], b["y"], b["z"]
                        st, ss = spin_top, 0.0
                        net_hit = False
                        count = 0
                        for count in range(180):
                            x, y, z, vx, vy, vz, st, ss, hit = step_ball_3d(
                                x, y, z, vx, vy, vz, st, ss, wind["x"], wind["y"])
                            net_hit = net_hit or hit
                            if z <= 0.36:
                                break
                        if z > 0.40:
                            continue
                        inside = 0.15 <= x <= (14.6 if not is_serve else 15.0) and 0.70 <= y <= 7.30
                        if not inside or net_hit:
                            continue
                        flight = max(0.1, (count + 1) / 60.0)
                        opps = state.get("opponents", [])
                        distances = []
                        for opp in opps:
                            ox = opp["x"] + opp.get("vx", 0.0) * min(flight, 0.8)
                            oy = opp["y"] + opp.get("vy", 0.0) * min(flight, 0.8)
                            distances.append(math.hypot(x - ox, y - oy))
                        open_space = min(distances) if distances else 3.0
                        margin = min(x - 8.2, 14.8 - x, y - 0.5, 7.5 - y)
                        # Deep corners are valuable, but an open six metres beats a
                        # covered corner by a wide margin; keep a safety margin so
                        # contact-state error cannot turn a spike into an out.
                        score = open_space * 10.0 + (x - 12.0) * 0.35 - flight * 0.4 + power * 0.8 + margin * 1.4
                        if best is None or score > best[0]:
                            best = (score, ax, ay, az, power)
        if best is None:
            return {"aim_x": 15.0 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 3.0,
                    "power": 0.42, "spin_top": 0.0, "spin_side": 0.0}
        return {"aim_x": best[1], "aim_y": best[2], "aim_z": best[3],
                "power": best[4], "spin_top": spin_top, "spin_side": 0.0}

    @staticmethod
    def _clear_target(me: Dict[str, Any], b: Dict[str, Any], mate: Dict[str, Any]) -> Tuple[float, float]:
        """Move away from a ball we are forbidden to touch, without colliding with mate."""
        choices = [(me["x"] - 2.1, me["y"]), (me["x"] + 1.0, me["y"]),
                   (me["x"], me["y"] - 2.1), (me["x"], me["y"] + 2.1)]
        best = None
        for x, y in choices:
            x, y = PlayerBot._safe_xy(x, y)
            score = math.hypot(x - b["x"], y - b["y"]) - math.hypot(x - mate["x"], y - mate["y"]) * 0.35
            if best is None or score > best[0]:
                best = (score, x, y)
        return best[1], best[2]

    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        if state.get("rally", -1) != self.rally:
            self._reset(state)
        b, me, mate = state["ball"], state["self"], state["teammate"]
        wind, slot = state["wind"], state["slot"]
        can_touch = state["can_touch"]
        self.jump_lock = max(0, self.jump_lock - 1)
        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wind["x"], wind["y"], 210)
        lx, ly, lt = self._landing(traj, b["x"], b["y"])
        ix, iy, it = self._intercept(traj, me)
        my_half = ly < 4.0 if slot == 0 else ly >= 4.0
        receiving = (state.get("is_serving_team") and state.get("serving_slot") == slot and
                     b.get("last_touch_team") == -1)
        incoming = bool(b.get("on_my_side")) or b["vx"] < 0.0 or lx < 8.35
        mate_msg = int(state.get("teammate_msg", 0))
        msg = 0
        action = "none"
        jump = False
        attack_motion = False
        urgent = it < 0.75
        target_x, target_y = 4.2, 2.1 if slot == 0 else 5.9
        result = {"aim_x": 15.0 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": -1.35,
                  "power": 1.0, "spin_top": 0.28, "spin_side": 0.0}

        if receiving:
            # Toss contact occurs near the top of our jump, giving both height
            # and approach momentum to the opening attack.
            msg = 8
            attack_motion = True
            plan = None
            for row in traj:
                if row[6] < 0.6 and 2.45 <= row[3] <= 3.95 and row[1] <= 6.0:
                    plan = row
                    break
            if plan is not None:
                target_x, target_y = CLAMP(plan[1], 0.5, 6.9), CLAMP(plan[2], 0.3, 7.7)
                dplan = math.hypot(plan[1] - me["x"], plan[2] - me["y"])
                if (0.05 <= plan[0] <= 0.42 and dplan < 1.25 and me["on_ground"] and
                        me["stamina"] >= 16 and self.jump_lock == 0):
                    jump = True
                    self.jump_lock = 5
            else:
                target_x, target_y = CLAMP(ix, 0.5, 6.9), CLAMP(iy, 0.3, 7.7)
            if me["z"] > 0.38 and self._d3(b, me) <= 1.74:
                action = "spike"
                result = self._attack(b, me, state)
                msg = 9

        elif not can_touch:
            # A set/natural touch is followed by mandatory clearance.  Never
            # request set/spike while the double-hit flag is false.
            touches = b.get("touches_on_side", 0)
            if touches == 1 and b.get("last_touch_slot") == slot:
                # First receiver becomes the attack option; clear laterally to
                # our own lane instead of retreating into the sand.
                target_x, target_y = 6.35, 2.6 if slot == 0 else 5.4
                if math.hypot(b["x"] - target_x, b["y"] - target_y) < 1.3:
                    target_x = 5.2
            elif touches >= 2 and b.get("last_touch_slot") == slot:
                target_x, target_y = 3.4, 2.6 if slot == 0 else 5.4
            else:
                target_x, target_y = self._clear_target(me, b, mate)
            bdx, bdy = b["x"] - me["x"], b["y"] - me["y"]
            closing = b["vx"] * -bdx + b["vy"] * -bdy
            if ((math.hypot(b["vx"], b["vy"]) < 6.0 and
                     math.hypot(bdx, bdy) < 1.8 and
                     abs(b["z"] - me["z"] - 0.74) < 1.5) or
                    (closing > 2.0 and math.hypot(bdx, bdy) < 2.2 and
                     abs(b["z"] - me["z"] - 0.74) < 1.8)):
                target_x, target_y = self._clear_target(me, b, mate)
            msg = 2
            if self.was_set and b.get("last_touch_team") == 0 and b.get("last_touch_slot") == slot:
                msg = 3 if b.get("touches_on_side", 0) <= 1 else 4
            self.was_set = False

        elif (state.get("is_serving_team") and state.get("serving_slot") != slot and
              b.get("last_touch_team") == -1):
            # Cover a miscued serve without interfering with the toss.
            target_x, target_y = 6.55, 4.0
            msg = 0

        elif (state.get("is_serving_team") and state.get("serving_slot") != slot and
              b.get("last_touch_slot") == state.get("serving_slot") and
              b.get("touches_on_side", 0) == 1 and b["vx"] > 0.0):
            # The serve is already an attack touch, not a reception.  Let it
            # cross; touching it here would waste the point or cause a fault.
            target_x, target_y = 6.80, 4.0
            msg = 7

        elif incoming and b.get("last_touch_team") == 0 and b.get("combo_fire"):
            # Our partner's set: meet it at the apex and use the +22% combo.
            msg = 9 if me["z"] > 0.38 else 4
            attack_motion = True
            target_x, target_y = CLAMP(ix, 4.0, 7.3), CLAMP(iy, 0.2, 7.8)
            dxy = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
            if me["z"] > 0.38 and self._d3(b, me) <= 1.74:
                action = "spike"
                result = self._attack(b, me, state)
            elif (me["on_ground"] and me["stamina"] >= 16 and self.jump_lock == 0 and
                  ((0.10 <= it <= 0.31 and dxy < 1.05) or
                   (dxy < 0.75 and 1.65 <= b["z"] <= 3.25))):
                jump = True
                self.jump_lock = 5

        elif incoming and b.get("last_touch_team") == 0 and b.get("touches_on_side", 0) >= 2:
            # Third touch must go back over immediately; never set to a teammate
            # here (that would be a fourth-touch fault).
            msg = 9
            attack_motion = True
            target_x, target_y = CLAMP(ix, 4.0, 7.3), CLAMP(iy, 0.2, 7.8)
            dxy = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
            if me["z"] > 0.38 and self._d3(b, me) <= 1.74:
                action = "spike"
                result = self._attack(b, me, state)
            elif self._d3(b, me) <= 1.74:
                result = self._free_ball(b, wind)
                action = "set"
            elif (me["on_ground"] and me["stamina"] >= 16 and self.jump_lock == 0 and
                  b["z"] > 1.8 and ((0.08 <= it <= 0.31 and dxy < 1.05) or
                                    (dxy < 0.8 and b["z"] < 3.8))):
                jump = True
                self.jump_lock = 5

        elif incoming and b.get("last_touch_team") == 0 and b.get("touches_on_side", 0) == 1:
            # First reception has happened.  The player nearest the net is the
            # setter; the other player stays behind as the attack option.
            # With authentic double-hit rules, a eligible player on touch #1 is
            # necessarily the mate of the first receiver: roles are deterministic.
            i_am_setter = True
            if i_am_setter:
                urgent = True
                target_x, target_y = 6.05, 2.6 if slot == 0 else 5.4
                msg = 3
                ix, iy, it = self._intercept(traj, me, 3.8)
                dxy = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
                if me["z"] > 0.38 and self._d3(b, me) <= 1.74:
                    attack_motion = True
                    result = self._attack(b, me, state)
                    action = "spike"
                    self.was_set = False
                    msg = 9
                elif self._d3(b, me) <= 1.74:
                    lane = 2.6 if mate.get("slot") == 0 else 5.4
                    mate_ready = (math.hypot(mate["x"] - 6.85, mate["y"] - lane) < 2.3 and
                                  not mate.get("recovering") and not mate.get("bonked") and
                                  mate.get("stamina", 100) > 18)
                    if mate_ready:
                        ax, ay, az, power = self._set_plan(b, mate, wind, True)
                        result = {"aim_x": ax, "aim_y": ay, "aim_z": az, "power": power,
                                  "spin_top": 0.0, "spin_side": 0.0}
                    else:
                        result = self._free_ball(b, wind)
                    action = "set"
                    self.was_set = True
                    msg = 4
                elif (me["on_ground"] and me["stamina"] >= 16 and self.jump_lock == 0 and
                      b["z"] > 1.9 and ((0.08 <= it <= 0.30 and dxy < 1.0) or
                                       (dxy < 0.7 and self._d3(b, me) < 1.8))):
                    jump = True
                    self.jump_lock = 5
            else:
                # Attack lane: a spot behind the setter, separated in Y.
                target_x = 6.35
                target_y = 2.6 if slot == 0 else 5.4
                msg = 4

        elif (b.get("last_touch_team") == 1 and b["x"] > 8.20 and b["vx"] >= -6.0):
            # Track the likely attacker while their set is in the air; the
            # other athlete keeps depth for a driven or tipped ball.
            attacker = min(state.get("opponents", [{"x": b["x"], "y": b["y"]}]),
                           key=lambda o: math.hypot(o["x"] - b["x"], o["y"] - b["y"]))
            ay = CLAMP(attacker["y"], 0.45, 7.55)
            if (ay < 4.0 and slot == 0) or (ay >= 4.0 and slot == 1):
                target_x, target_y = 6.55, ay
                msg = 6
                urgent = True
            else:
                target_x, target_y = 4.60, 3.2 if slot == 0 else 4.8

        elif (b.get("last_touch_team") == 1 and b["vx"] < -6.0 and b["x"] > 6.4 and
              b["z"] > 1.7):
            # Driven attack: the crossing-Y owner blocks, exactly matching the
            # partner's deterministic defensive split.
            cross_t = (7.15 - b["x"]) / b["vx"] if b["vx"] < -0.1 else 2.0
            by = b["y"] + b["vy"] * max(0.0, cross_t)
            i_block = (by < 4.0 and slot == 0) or (by >= 4.0 and slot == 1)
            if i_block and 0.0 <= cross_t <= 1.25 and b["z"] < 5.0 and math.hypot(7.10 - me["x"], by - me["y"]) < 6.0 * cross_t + 0.9:
                msg = 6
                urgent = True
                target_x, target_y = 7.10, CLAMP(by, 0.4, 7.6)
                net_gap = math.hypot(7.10 - me["x"], by - me["y"])
                if me["z"] > 0.38 and self._d3(b, me) <= 1.55:
                    action = "block"
                elif (me["on_ground"] and me["stamina"] >= 16 and self.jump_lock == 0 and
                      0.06 <= cross_t <= 0.44 and net_gap < 1.60):
                    jump = True
                    self.jump_lock = 5
            else:
                target_x = CLAMP(lx, 0.35, 7.25)
                target_y = CLAMP(ly, 0.35, 7.65)

        elif (incoming and b.get("last_touch_team") == 1 and mate_msg == 1 and not my_half and
              b["x"] < 8.5 and lt < 0.85):
            # Partner explicitly owns reception: front the net now rather than
            # waiting for the first touch to begin moving.
            target_x, target_y = 6.05, 2.6 if slot == 0 else 5.4
            msg = 3
            urgent = True

        elif (b.get("last_touch_team") == 1 and b.get("touches_on_side", 0) == 0 and
              (lx < -0.05 or lx > 8.05 or ly < -0.05 or ly > 8.05)):
            # A predicted outsider is already a point for us: do not reach out
            # and turn it into our own out-of-bounds error.
            target_x, target_y = self._clear_target(me, b, mate)
            msg = 7

        elif incoming and can_touch:
            # Reception.  Honor the agreed slot split unless the ball is
            # outside our partner's practical reach.
            mate_d = math.hypot(lx - mate["x"], ly - mate["y"])
            my_d = math.hypot(lx - me["x"], ly - me["y"])
            take = my_half or ((ly < -0.2 or ly > 8.2) and my_d < mate_d)
            if mate_msg == 1 and (not my_half or mate_d + 0.8 < my_d):
                take = False
            if take:
                msg = 1
                ix, iy, it = self._intercept(traj, me, 2.10)
                urgent = it < 0.75
                target_x, target_y = CLAMP(ix, -1.5, 7.3), CLAMP(iy, -1.5, 9.5)
                dxy = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
                d3 = self._d3(b, me)
                if d3 <= 1.95:
                    if b.get("touches_on_side", 0) >= 2:
                        if me["z"] > 0.38:
                            action = "spike"
                            result = self._attack(b, me, state)
                            msg = 9
                        else:
                            ax, ay, az, power = self._set_plan(b, mate, wind, True)
                            result = {"aim_x": ax, "aim_y": ay, "aim_z": az, "power": power,
                                      "spin_top": 0.0, "spin_side": 0.0}
                            action = "set"
                            self.was_set = True
                            msg = 4
                    else:
                        ax, ay, az, power = self._set_plan(b, mate, wind, False)
                        result = {"aim_x": ax, "aim_y": ay, "aim_z": az, "power": power,
                                  "spin_top": 0.0, "spin_side": 0.0}
                        action = "set"
                        self.was_set = True
                        msg = 3
                # Stay grounded for reception: a low contact gives the setter a
                # usable arc instead of sending an unattackable ball above 4m.
                # Emergency dive only when ordinary running cannot get there.
                if (not me["recovering"] and me["dive_cd"] <= 0 and me["stamina"] >= 25 and
                        me["on_ground"] and math.hypot(lx - me["x"], ly - me["y"]) > 1.15 and
                        math.hypot(lx - me["x"], ly - me["y"]) < 6.0 and lt < 0.55):
                    action = "dive"
                    mx, my = lx - me["x"], ly - me["y"]
                    dm = math.hypot(mx, my)
                    target_x, target_y = me["x"] + mx / dm, me["y"] + my / dm
                    msg = 5
            else:
                # Cover the middle/deep court while our partner receives.
                target_x = 3.8
                target_y = 3.2 if slot == 0 else 4.8
                msg = 0

        elif b.get("last_touch_team") == 1 and b["vx"] < -6.0:
            # Net block for the nearer athlete; the other covers the tip.
            cross_t = (7.25 - b["x"]) / b["vx"] if b["vx"] < -0.1 else 2.0
            by = b["y"] + b["vy"] * max(0.0, cross_t)
            my_net = math.hypot(me["x"] - 7.25, me["y"] - by)
            mate_net = math.hypot(mate["x"] - 7.25, mate["y"] - by)
            if my_net + 0.65 < mate_net and 0.0 <= cross_t <= 1.3:
                msg = 6
                target_x, target_y = 7.20, CLAMP(by, 0.3, 7.7)
                dxy = math.hypot(b["x"] - me["x"], b["y"] - me["y"])
                if me["z"] > 0.38 and self._d3(b, me) <= 1.35:
                    action = "block"
                elif (me["on_ground"] and me["stamina"] >= 16 and self.jump_lock == 0 and
                      0.10 <= cross_t <= 0.34 and dxy < 1.1):
                    jump = True
                    self.jump_lock = 5
            else:
                target_x = 4.7
                target_y = CLAMP(ly if ly < 8.2 else 4.0, 0.6, 7.4)
        else:
            # No immediate duty: hold a compact defensive diamond.
            target_x = 4.3 if slot == 0 else 5.1
            target_y = 2.0 if slot == 0 else 6.0

        # Avoid standing inside our teammate (3D collisions can bonk both bots).
        if math.hypot(target_x - mate["x"], target_y - mate["y"]) < 0.90 and action == "none":
            target_x = CLAMP(mate["x"] - 1.25, 0.5, 7.2)

        mx, my = self._move(me, target_x, target_y, urgent)
        # Soft teammate separation: avoid high-speed 3D collisions without
        # overriding the receiver/setter/attacker role targets.
        sx, sy = me["x"] - mate["x"], me["y"] - mate["y"]
        sd = math.hypot(sx, sy)
        if action == "none" and 0.05 < sd < 1.45:
            nx, ny = sx / sd, sy / sd
            closing = (me["vx"] - mate["vx"]) * nx + (me["vy"] - mate["vy"]) * ny
            if closing < 1.0:
                mx += nx * 0.55
                my += ny * 0.55
                mm = math.hypot(mx, my)
                if mm > 1.0:
                    mx, my = mx / mm, my / mm
        if attack_motion and me["z"] <= 0.02:
            # Build approach speed on the sand; once airborne, steer toward the
            # ball instead of accelerating past it.
            mx = max(mx, 0.92)
        if action == "dive":
            # Dive direction is encoded in movement, not in an arbitrary idle vector.
            dx, dy = b["x"] - me["x"], b["y"] - me["y"]
            d = max(1e-5, math.hypot(dx, dy))
            mx, my = dx / d, dy / d
        return {"move_x": mx, "move_y": my, "jump": bool(jump), "action": action,
                "aim_x": result["aim_x"], "aim_y": result["aim_y"], "aim_z": result["aim_z"],
                "power": result["power"], "spin_top": result["spin_top"],
                "spin_side": result["spin_side"], "msg": int(CLAMP(msg, 0, 255))}
