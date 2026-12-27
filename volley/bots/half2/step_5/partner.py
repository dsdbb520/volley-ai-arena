"""Independent second-half partner bot for Team_6.

The two athletes use a compact division of labour:
  * the predicted Y-half owns first reception;
  * the non-receiver sets to the receiver's front lane;
  * the receiver becomes the combo attacker;
  * the crossing-Y half owns the net, the other covers the sand.
Only public observations and the existing one-byte message protocol are used.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from engine.sim import predict_ball_3d, step_ball_3d


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(ax - bx, ay - by)


def advance_ball(b: Dict[str, Any], wind: Dict[str, float], n: int = 4) -> Tuple[float, ...]:
    vals = (b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
            b["spin_top"], b["spin_side"])
    for _ in range(n):
        vals = step_ball_3d(*vals, wind["x"], wind["y"])[:8]
    return vals


class PlayerBot:
    def __init__(self, name: str, config: Dict[str, Any]) -> None:
        self.name = name
        self.last_rally = -1
        self.jump_wait = 0
        self.last_touch_seen: Optional[Tuple[int, int, int]] = None

    # ---------------------------------------------------------------- movement
    @staticmethod
    def _fatigue(me: Dict[str, Any]) -> float:
        return 0.70 + 0.30 * clamp(float(me["stamina"]) / 100.0, 0.0, 1.0)

    def _travel(self, me: Dict[str, Any], x: float, y: float, t: float) -> float:
        """Numerically integrate this athlete's ground velocity for t seconds."""
        if t <= 0.0:
            return 0.0
        dx, dy = x - me["x"], y - me["y"]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            return 0.0
        ux, uy = dx / length, dy / length
        v = me["vx"] * ux + me["vy"] * uy
        travelled = 0.0
        left = t
        vmax = 6.3 * self._fatigue(me)
        while left > 1e-7:
            h = min(1.0 / 30.0, left)
            v += clamp(vmax - v, -25.0 * h, 25.0 * h)
            travelled += max(0.0, v) * h
            left -= h
        return travelled

    def _reachable(self, me: Dict[str, Any], x: float, y: float, t: float,
                   radius: float = 1.05) -> bool:
        return self._travel(me, x, y, max(0.0, t)) >= max(0.0, dist(me["x"], me["y"], x, y) - radius)

    def _steer(self, me: Dict[str, Any], x: float, y: float,
               arrive: Optional[float] = None, urgent: bool = False) -> Tuple[float, float]:
        dx, dy = x - me["x"], y - me["y"]
        if not urgent:
            dx -= 0.095 * me.get("vx", 0.0)
            dy -= 0.095 * me.get("vy", 0.0)
        d = math.hypot(dx, dy)
        if d < 0.025:
            return 0.0, 0.0
        if arrive is not None and arrive > 0.06 and not urgent:
            needed = d / max(0.06, arrive - 0.035)
            mag = clamp(needed / (6.3 * self._fatigue(me)), 0.12, 1.0)
        else:
            mag = clamp(d * 3.1, 0.0, 1.0)
        return dx / d * mag, dy / d * mag

    # --------------------------------------------------------------- prediction
    @staticmethod
    def _landing(traj: List[Tuple[float, ...]]) -> Optional[Tuple[float, float, float]]:
        for row in traj:
            if row[3] <= 0.41 and row[6] < 0.0:
                return row[0], row[1], row[2]
        return None

    @staticmethod
    def _free_landing(b: Dict[str, Any], wind: Dict[str, float],
                      steps: int = 180) -> Optional[Tuple[float, float, float]]:
        """Landing extrapolation without net reflection (for incoming attacks)."""
        x, y, z, vx, vy, vz, st, ss = advance_ball(b, wind, 0)
        for i in range(steps):
            hspd = math.hypot(vx, vy)
            sf = clamp(hspd / 10.0, 0.0, 1.35)
            vx += wind["x"] / 60.0
            vy += (ss * 3.2 * sf + wind["y"]) / 60.0
            vz += (-12.2 - st * 4.6 * sf) / 60.0
            vx *= 0.9982
            vy *= 0.9982
            vz *= 0.9982
            st *= 0.996
            ss *= 0.996
            x += vx / 60.0
            y += vy / 60.0
            z += vz / 60.0
            if z <= 0.38 and vz < 0.0:
                return (i + 1) / 60.0, x, y
        return None

    @staticmethod
    def _crossing(b: Dict[str, Any], wind: Dict[str, float]) -> Optional[Tuple[float, float, float]]:
        x, y, z, vx, vy, vz, st, ss = advance_ball(b, wind, 0)
        for i in range(150):
            hspd = math.hypot(vx, vy)
            sf = clamp(hspd / 10.0, 0.0, 1.35)
            vx += wind["x"] / 60.0
            vy += (ss * 3.2 * sf + wind["y"]) / 60.0
            vz += (-12.2 - st * 4.6 * sf) / 60.0
            vx *= 0.9982
            vy *= 0.9982
            vz *= 0.9982
            st *= 0.996
            ss *= 0.996
            px, py, pz = x, y, z
            x += vx / 60.0
            y += vy / 60.0
            z += vz / 60.0
            if px > 8.0 >= x:
                f = (px - 8.0) / max(1e-6, px - x)
                return (i + 1) / 60.0, py + (y - py) * f, pz + (z - pz) * f
            if z < 0.15:
                break
        return None

    def _contact_point(self, traj: List[Tuple[float, ...]], me: Dict[str, Any],
                       zmax: float = 2.25, xmax: float = 7.55) -> Optional[Tuple[float, float, float, float]]:
        landing = self._landing(traj)
        if landing is not None:
            lt, lx, ly = landing
            if -1.8 <= lx <= xmax + 0.35 and -1.8 <= ly <= 9.8:
                if self._reachable(me, lx, ly, lt, 0.18):
                    for row in traj:
                        t, x, y, z, _, _, vz = row
                        if t > lt or z > zmax or vz > 0.4:
                            continue
                        if -1.8 <= x <= xmax + 0.35 and -1.8 <= y <= 9.8 and self._reachable(me, x, y, t, 0.10):
                            return t, x, y, z
                    return max(0.12, lt - 0.10), clamp(lx, 0.1, xmax), clamp(ly, 0.2, 7.8), 1.0
        for row in traj:
            t, x, y, z, _, _, vz = row
            if t > 2.2 or z > zmax or vz > 0.8:
                continue
            if -1.8 <= x <= xmax and -1.8 <= y <= 9.8 and self._reachable(me, x, y, t, 0.08):
                return t, x, y, z
        return None

    # -------------------------------------------------------------- ballistics
    @staticmethod
    def _verified_arc(cx: float, cy: float, cz: float, tx: float, ty: float, tz: float,
                      wind: Dict[str, float], tau: float, cross_required: bool) -> Optional[Tuple[Dict[str, float], float]]:
        vx = (tx - cx) / tau - wind["x"] * tau * 0.45
        vy = (ty - cy) / tau - wind["y"] * tau * 0.45
        vz = (tz - cz) / tau + 6.1 * tau
        mag = math.sqrt(vx * vx + vy * vy + vz * vz)
        if mag < 1e-5:
            return None
        power = clamp((mag - 6.2) / 5.2, 0.0, 1.0)
        speed = clamp(6.2 + power * 5.2, 6.5, 11.4)
        nx, ny, nz = vx / mag, vy / mag, vz / mag
        x, y, z = cx, cy, cz
        svx, svy, svz = nx * speed, ny * speed, max(6.0, nz * speed)
        st = ss = 0.0
        best = 1e9
        net_h = 99.0
        landed: Optional[Tuple[float, float]] = None
        for k in range(180):
            x, y, z, svx, svy, svz, st, ss, hit = step_ball_3d(
                x, y, z, svx, svy, svz, st, ss, wind["x"], wind["y"])
            if x >= 7.84:
                net_h = min(net_h, z)
            best = min(best, math.sqrt((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2))
            if z <= 0.37:
                landed = (x, y)
                break
        if not cross_required:
            if x > 7.82:
                return None
            return ({"aim_x": vx, "aim_y": vy, "aim_z": vz, "power": power,
                     "spin_top": 0.0, "spin_side": 0.0}, best + abs(tau - 0.85) * 0.05)
        if landed is None or net_h < 2.72:
            return None
        lx, ly = landed
        if not (8.25 <= lx <= 15.25 and 0.45 <= ly <= 7.55):
            return None
        return ({"aim_x": vx, "aim_y": vy, "aim_z": vz, "power": power,
                 "spin_top": 0.0, "spin_side": 0.0}, abs(lx - tx) + abs(ly - ty))

    def _arc(self, b: Dict[str, Any], wind: Dict[str, float], tx: float, ty: float, tz: float,
             over_net: bool, tau_lo: float, tau_hi: float) -> Optional[Dict[str, float]]:
        cx, cy, cz = advance_ball(b, wind, 4)[:3]
        best = None
        tau = tau_lo
        while tau <= tau_hi + 1e-8:
            ans = self._verified_arc(cx, cy, cz, tx, ty, tz, wind, tau, over_net)
            if ans is not None and (best is None or ans[1] < best[0]):
                best = (ans[1], ans[0])
            tau += 0.045
        return None if best is None else best[1]

    def _safe_free(self, b: Dict[str, Any], wind: Dict[str, float]) -> Dict[str, float]:
        for tx, ty in ((12.7, 4.0), (13.4, 2.0), (13.4, 6.0), (11.8, 4.0)):
            sol = self._arc(b, wind, tx, ty, 0.40, True, 0.85, 1.85)
            if sol is not None:
                return sol
        return {"aim_x": 12.5 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 4.5,
                "power": 0.72, "spin_top": 0.0, "spin_side": 0.0}

    # ------------------------------------------------------------------ attack
    def _spike(self, b: Dict[str, Any], me: Dict[str, Any], state: Dict[str, Any],
               combo: bool) -> Dict[str, float]:
        wind = state["wind"]
        bx, by, bz = advance_ball(b, wind, 4)[:3]
        approach = math.hypot(me["vx"], me["vy"])
        momentum = 0.78 + 0.28 * clamp(approach / 6.3, 0.0, 1.0)
        apex = max(0.0, abs(me["vz"]) - 2.3) / 6.0
        timing = clamp(1.0 - apex * 0.24 - max(0.0, 1.0 - me["z"]) * 0.22, 0.72, 1.0)
        base = 14.4 * momentum * timing * state.get("rally_speed_mult", 1.0) * (1.22 if combo else 1.0)
        targets = ((14.0, 1.0), (14.0, 7.0), (12.6, 1.25), (12.6, 6.75),
                   (10.8, 1.0), (10.8, 7.0), (13.2, 4.0))
        best = None
        for power in (1.0, 0.82, 0.66, 0.50):
            speed = min(20.5, base * power)
            for tx, ty in targets:
                for dz in (0.55, 0.15, -0.25, -0.65, -1.05):
                    ax, ay, az = tx - bx, ty - by, dz
                    mag = math.sqrt(ax * ax + ay * ay + az * az)
                    nx, ny, nz = ax / mag, ay / mag, az / mag
                    x, y, z = bx, by, bz
                    vx, vy, vz = nx * speed, ny * speed, nz * speed
                    st, ss = 0.24, 0.0
                    net_hit = False
                    net_h = 99.0
                    landing = None
                    for k in range(190):
                        x, y, z, vx, vy, vz, st, ss, hit = step_ball_3d(
                            x, y, z, vx, vy, vz, st, ss, wind["x"], wind["y"])
                        net_hit = net_hit or hit
                        if x >= 7.84:
                            net_h = min(net_h, z)
                        if z <= 0.37:
                            landing = (x, y, (k + 1) / 60.0)
                            break
                    if landing is None or net_hit or net_h < 2.70:
                        continue
                    lx, ly, flight = landing
                    if not (8.35 <= lx <= 15.1 and 0.55 <= ly <= 7.45):
                        continue
                    open_space = min((dist(lx, ly, o["x"], o["y"]) for o in state.get("opponents", [])), default=4.0)
                    margin = min(lx - 8.2, 15.2 - lx, ly - 0.45, 7.55 - ly)
                    score = open_space * 9.0 + margin * 0.9 - flight * 0.35 + power * 0.25
                    if best is None or score > best[0]:
                        best = (score, {"aim_x": nx, "aim_y": ny, "aim_z": nz, "power": power,
                                        "spin_top": 0.24, "spin_side": 0.0})
        if best is not None:
            return best[1]
        return self._safe_free(b, wind)

    # ---------------------------------------------------------------- decisions
    def decide(self, state: Dict[str, Any]) -> Dict[str, Any]:
        b, me, mate = state["ball"], state["self"], state["teammate"]
        wind, slot = state["wind"], state["slot"]
        opps = state.get("opponents", [])
        can_touch = bool(state["can_touch"])
        touches = int(b.get("touches_on_side", 0))
        ours = b.get("last_touch_team") == 0
        last_slot = b.get("last_touch_slot", -1)
        lane = 2.55 if slot == 0 else 5.45
        mate_lane = 5.45 if slot == 0 else 2.55
        self.jump_wait = max(0, self.jump_wait - 1)

        out: Dict[str, Any] = {"move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
                              "aim_x": 13.0 - b["x"], "aim_y": 4.0 - b["y"], "aim_z": 3.0,
                              "power": 0.75, "spin_top": 0.0, "spin_side": 0.0, "msg": 0}
        traj = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wind["x"], wind["y"], 210)
        land = self._landing(traj)
        free_land = self._free_landing(b, wind)
        cross = self._crossing(b, wind)
        d3 = math.sqrt((b["x"] - me["x"]) ** 2 + (b["y"] - me["y"]) ** 2 +
                       (b["z"] - me["z"] - 0.74) ** 2)
        pb = advance_ball(b, wind, 4)
        pd3 = math.sqrt((pb[0] - me["x"]) ** 2 + (pb[1] - me["y"]) ** 2 +
                        (pb[2] - me["z"] - 0.74) ** 2)

        def move_to(x: float, y: float, arrive: Optional[float] = None, urgent: bool = False) -> None:
            out["move_x"], out["move_y"] = self._steer(me, x, y, arrive, urgent)

        def clear_from_ball() -> None:
            choices = ((2.1, lane), (6.5, lane), (me["x"], lane - 2.0), (me["x"], lane + 2.0))
            x, y = max(choices, key=lambda p: dist(p[0], p[1], b["x"], b["y"]) - 0.25 * dist(p[0], p[1], mate["x"], mate["y"]))
            move_to(clamp(x, 0.4, 7.3), clamp(y, 0.4, 7.6), urgent=True)
            out["msg"] = 2

        def contact_set(target_y: float, height: float, msg: int) -> bool:
            pb = advance_ball(b, wind, 4)
            pd3 = math.sqrt((pb[0] - me["x"]) ** 2 + (pb[1] - me["y"]) ** 2 +
                            (pb[2] - me["z"] - 0.74) ** 2)
            if can_touch and pd3 <= 1.58 and b["x"] < 8.05 and me["hit_cd"] <= 0.0:
                sol = self._arc(b, wind, 6.75, target_y, height, False, 0.55, 1.30)
                if sol is None:
                    sol = self._safe_free(b, wind)
                out.update(sol)
                out["action"] = "set"
                out["msg"] = msg
                return True
            return False

        # The server uses a controlled, verified set-serve.  Its partner stays
        # away from the toss and then becomes the first-touch receiver if needed.
        if state.get("is_serving_team") and b.get("last_touch_team") == -1:
            if state.get("serving_slot") == slot:
                gp = self._contact_point(traj, me, 2.20, 7.0)
                if gp is not None:
                    move_to(gp[1], gp[2], gp[0], urgent=gp[0] < 0.65)
                else:
                    move_to(clamp(b["x"], 0.4, 6.8), clamp(b["y"], 0.3, 7.7), 0.25, True)
                out["msg"] = 8
                if can_touch and pd3 <= 1.55 and b["vz"] < 2.0 and b["z"] < 2.65:
                    sol = self._arc(b, wind, 13.0, 6.2 if slot == 0 else 1.8, 0.40, True, 0.95, 1.95)
                    if sol is not None:
                        out.update(sol)
                        out["action"] = "set"
                return out
            move_to(2.0, mate_lane, urgent=True)
            return out

        # Never re-touch our own previous shot.  Move laterally rather than
        # retreating through the ball's current path.
        if not can_touch:
            clear_from_ball()
            return out

        # Opponent is shaping or has hit the ball: block by crossing Y, cover
        # by the opposite half.  Free-flight prediction avoids net-bounce lies.
        if b.get("last_touch_team") == 1 and (b["x"] > 7.75 or b["vx"] < -0.5):
            hard = cross is not None and cross[0] < 0.95 and cross[2] > 1.75 and abs(b["vx"]) > 6.0
            shaping = cross is not None and 0.85 <= cross[0] < 1.65 and cross[2] > 2.2 and b["x"] > 8.3
            if not hard and b["x"] > 8.20 and b["vx"] > -6.0:
                # Track the likely attacker while their set is in the air; the
                # other athlete keeps depth for a driven or tipped ball.
                attacker = min(opps or [{"x": b["x"], "y": b["y"]}],
                               key=lambda o: dist(o["x"], o["y"], b["x"], b["y"]))
                ay = clamp(attacker["y"], 0.45, 7.55)
                if (ay < 4.0 and slot == 0) or (ay >= 4.0 and slot == 1):
                    move_to(6.55, ay, urgent=True)
                    out["msg"] = 6
                else:
                    move_to(4.60, 3.2 if slot == 0 else 4.8, urgent=True)
                return out
            cy = clamp(cross[1] if cross else b["y"], 0.55, 7.45)
            if shaping and not hard:
                move_to(4.15, lane, urgent=True)
                return out
            owner = (cy < 4.0 and slot == 0) or (cy >= 4.0 and slot == 1)
            if hard and owner and cross is not None and self._reachable(me, 7.05, cy, cross[0], 0.55):
                move_to(7.05, cy, cross[0] if hard else None, urgent=True)
                out["msg"] = 6
                if me["on_ground"] and me["stamina"] >= 18 and self.jump_wait == 0:
                    gap = dist(me["x"], me["y"], 7.05, cy)
                    if hard and cross is not None and 0.10 <= cross[0] <= 0.40 and gap < 1.35:
                        out["jump"] = True
                        self.jump_wait = 5
                if me["z"] > 0.38 and pd3 <= 1.62:
                    out["action"] = "block"
                return out
            if hard:
                land_owner = ((free_land[2] < 4.0 and slot == 0) or
                              (free_land[2] >= 4.0 and slot == 1)) if free_land is not None else owner
                if land_owner and free_land is not None and free_land[1] < 7.95:
                    t, tx, ty = free_land
                    tx, ty = clamp(tx, 0.25, 7.25), clamp(ty, 0.25, 7.75)
                    gap = dist(me["x"], me["y"], tx, ty)
                    if (me["on_ground"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 24 and
                            t < 0.58 and gap > 1.15 and gap > self._travel(me, tx, ty, t) + 0.20):
                        out["action"] = "dive"
                        out["msg"] = 5
                        out["move_x"], out["move_y"] = (tx - me["x"]) / max(1e-5, gap), (ty - me["y"]) / max(1e-5, gap)
                        return out
                    move_to(tx, ty, t, urgent=True)
                    out["msg"] = 1
                    return out
                cover_y = clamp(cy + (-1.65 if slot == 0 else 1.65), 0.55, 7.45)
                move_to(4.65, cover_y, cross[0] if cross else None, urgent=True)
                return out
            if free_land is not None and free_land[1] < 7.95:
                move_to(clamp(free_land[1], 0.45, 7.15), clamp(free_land[2], 0.35, 7.65),
                        free_land[0] if free_land[0] < 1.25 else None, urgent=free_land[0] < 0.7)
                out["msg"] = 1 if free_land[0] < 0.85 else 0
                return out
            move_to(3.4, lane)
            return out

        # An obvious outsider is already ours: avoid turning it into a touch.
        if b.get("last_touch_team") == 1 and touches == 0 and land is not None and not (-0.15 <= land[1] <= 8.15 and -0.15 <= land[2] <= 8.15):
            clear_from_ball()
            out["msg"] = 7
            return out

        if touches == 0:
            # Fast attacks should use the net-immune extrapolation.
            eff_land = free_land if b["vx"] < -3.0 and free_land is not None and 0.0 < free_land[1] < 7.95 else land
            gp = self._contact_point(traj, me, 2.15, 7.55)
            mp = self._contact_point(traj, mate, 2.15, 7.55) if eff_land is not None else None
            owner_half = (eff_land[2] < 4.0) if eff_land is not None else (b["y"] < 4.0)
            owner = (owner_half and slot == 0) or (not owner_half and slot == 1)
            take = gp is not None and (owner or mp is None)
            if take and gp is not None:
                t, x, y, z = gp
                out["msg"] = 1
                gap = dist(me["x"], me["y"], x, y)
                if (me["on_ground"] and me["dive_cd"] <= 0.0 and me["stamina"] >= 34 and
                        t < 0.46 and gap > 1.2 and not self._reachable(me, x, y, t, 0.12)):
                    out["action"] = "dive"
                    out["msg"] = 5
                    out["move_x"], out["move_y"] = (x - me["x"]) / max(1e-5, gap), (y - me["y"]) / max(1e-5, gap)
                    return out
                move_to(x, y, t, urgent=t < 0.65)
                if contact_set(mate_lane, 3.05, 1):
                    return out
                if pd3 <= 1.72 and can_touch:
                    out.update(self._safe_free(b, wind))
                    out["action"] = "set"
                    out["msg"] = 1
                return out
            # Support player: front-ready in the mate's lane, away from the dig.
            move_to(6.35, mate_lane, urgent=True)
            return out

        if touches == 1 and ours and last_slot != slot:
            # Second touch: set high into the first receiver's front lane.
            gp = self._contact_point(traj, me, 2.35, 7.55)
            if gp is not None:
                t, x, y, z = gp
                move_to(x, y, t, urgent=t < 0.70)
            else:
                move_to(clamp(b["x"], 0.4, 7.25), clamp(b["y"], 0.3, 7.7), 0.30, True)
            out["msg"] = 3
            if contact_set(mate_lane, 3.10, 4):
                return out
            if pd3 <= 1.78:
                out.update(self._safe_free(b, wind))
                out["action"] = "set"
                out["msg"] = 4
            return out

        if touches == 2 and ours and last_slot != slot:
            # Third touch: attack at the apex, or force a safe free ball.
            gp = self._contact_point(traj, me, 3.55, 7.55)
            if gp is not None:
                t, x, y, z = gp
                move_to(x, y, t, urgent=t < 0.65)
                gap = dist(me["x"], me["y"], x, y)
                if (me["on_ground"] and me["stamina"] >= 17 and self.jump_wait == 0 and
                        ((0.08 <= t <= 0.34 and gap < 1.10) or (gap < 0.72 and 1.6 <= z <= 3.3))):
                    out["jump"] = True
                    self.jump_wait = 5
            else:
                move_to(clamp(b["x"], 0.4, 7.25), clamp(b["y"], 0.3, 7.7), 0.30, True)
            out["msg"] = 9
            if me["z"] > 0.38 and pd3 <= 1.55 and b["z"] > 1.55:
                out.update(self._spike(b, me, state, True))
                out["action"] = "spike"
                out["msg"] = 9
                return out
            if pd3 <= 1.65 and b["z"] < 2.8:
                out.update(self._safe_free(b, wind))
                out["action"] = "set"
                out["msg"] = 4
            return out

        # A mate-owned touch is in progress.  Hold the ready attack lane unless
        # we are the only athlete who can legally finish the next touch.
        if ours and touches >= 1 and last_slot == slot:
            move_to(5.4, lane, urgent=True)
            out["msg"] = 4
            return out

        # Default compact coverage, separated from the mate to avoid bonks.
        move_to(4.5 if slot == 0 else 5.2, lane)
        if action_is_clear := (out["action"] == "none"):
            sx, sy = me["x"] - mate["x"], me["y"] - mate["y"]
            sd = math.hypot(sx, sy)
            if 0.05 < sd < 1.35:
                out["move_x"] += sx / sd * 0.45
                out["move_y"] += sy / sd * 0.45
                mm = math.hypot(out["move_x"], out["move_y"])
                if mm > 1.0:
                    out["move_x"] /= mm
                    out["move_y"] /= mm
        return out
