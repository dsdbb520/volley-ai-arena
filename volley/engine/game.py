"""3D 2v2 Beach Volleyball Physics Engine (4-Independent-PlayerBot League Edition).

Key competitive rules:
- 4 independent players (Team 0: slots 0,1 on Left X in [0,8]; Team 1: slots 0,1 on Right X in [8,16]).
- Each player runs its own `PlayerBot.decide(state) -> action_dict` and communicates with its
  teammate ONLY via a 1-byte integer `msg: 0..255` (delivered next step as `teammate_msg`, hidden from opponents).
- Authentic Beach Volleyball Double-Hit Fault: the same player CANNOT touch the ball twice in a row
  (exception: touching the ball on a Net Block does not prevent that player from digging the rebound).
  This forces genuine 2-AI cooperation on every rally!
- Realistic server toss over the serving player (alternates slot 0/1) + dynamic stadium wind +
  approach-momentum & jump-apex timing + 3D Magnus spin + 3D Net Stuff-Block + dive recovery penalty.
- 180-deg rotational symmetry: every player ALWAYS sees itself on the Left half attacking +X.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from .sim import (
    ARENA_MARGIN,
    BALL_MAX_SPEED,
    BALL_R,
    BLOCK_REACH,
    COMBO_SPIKE_MULT,
    COURT_X,
    COURT_Y,
    COURT_Z,
    DECISION_SUBSTEPS,
    DIVE_COOLDOWN,
    DIVE_DURATION,
    DIVE_RECOVERY,
    DIVE_SPEED,
    DIVE_VZ,
    GRAVITY_BALL,
    GRAVITY_PLAYER,
    HIT_COOLDOWN,
    JUMP_VZ,
    MAGNUS_SIDE_ACCEL,
    MAGNUS_TOP_ACCEL,
    MAX_TOUCHES_PER_SIDE,
    MOVE_ACCEL,
    MOVE_SPEED,
    NET_H,
    NET_HALF_THICK,
    NET_X,
    PLAYER_R,
    RALLY_ESCALATION_MAX,
    RALLY_ESCALATION_STEP,
    RALLY_TIMEOUT,
    REPLAY_SUBSTEPS,
    SIM_DT,
    SIM_HZ,
    SPIKE_BASE_SPEED,
    SPIKE_REACH,
    STAMINA_DIVE_COST,
    STAMINA_JUMP_COST,
    STAMINA_MAX,
    STAMINA_REGEN,
    STAMINA_SPRINT_DRAIN,
    clamp,
    in_bounds,
    step_ball_3d,
)

TEAM_COLORS = ["#2563eb", "#dc2626"]


@dataclass
class VolleyConfig:
    points_to_win: int = 7
    max_rallies: int = 25
    max_errors_per_match: int = 30
    record_replay: bool = False


class PlayerBotAdapter(Protocol):
    name: str

    def decide(self, state: Dict[str, Any]) -> Tuple[Any, Optional[str]]:
        ...


@dataclass
class Athlete:
    team: int
    slot: int
    player_name: str
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    stamina: float = STAMINA_MAX
    dive_timer: float = 0.0
    recover_timer: float = 0.0
    dive_cd: float = 0.0
    hit_cd: float = 0.0
    bonk_timer: float = 0.0
    spike_anim: float = 0.0
    block_anim: float = 0.0
    last_msg: int = 0
    errors: int = 0
    timeouts: int = 0
    disabled: bool = False

    @property
    def center_z(self) -> float:
        return self.z + 0.74


@dataclass
class Ball:
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    spin_top: float = 0.0
    spin_side: float = 0.0
    combo_fire: float = 0.0
    last_touch_team: int = -1
    last_touch_slot: int = -1
    last_touch_was_block: bool = False
    touches_on_side: int = 0
    current_side: int = 0
    net_crossings: int = 0
    just_spiked_by: int = -1


@dataclass
class TeamStats:
    name: str
    color: str
    player_names: Tuple[str, str]
    score: int = 0
    touches: int = 0
    spikes: int = 0
    combo_spikes: int = 0
    blocks: int = 0
    dives: int = 0
    bonks: int = 0
    out_errors: int = 0
    faults_4touch: int = 0
    faults_double: int = 0
    errors: int = 0
    timeouts: int = 0


def _spawn_rally(
    serving_team: int,
    serving_slot: int,
    player_names: Tuple[str, str, str, str],
    rng: random.Random,
) -> Tuple[List[Athlete], Ball, Tuple[float, float]]:
    # Diagonal beach-volleyball stances; serving player stands near back-center ready for serve!
    jy = rng.uniform(-1.2, 1.2)
    s_y = clamp(4.0 + jy, 1.8, 6.2)
    mate_y = 6.0 if s_y < 4.0 else 2.0

    pos_t0 = [(2.2, s_y), (5.5, mate_y)] if serving_slot == 0 else [(5.5, mate_y), (2.2, s_y)]
    pos_t1 = [(COURT_X - 2.2, COURT_Y - s_y), (COURT_X - 5.5, COURT_Y - mate_y)] if serving_slot == 0 else [
        (COURT_X - 5.5, COURT_Y - mate_y), (COURT_X - 2.2, COURT_Y - s_y)
    ]

    athletes = [
        Athlete(team=0, slot=0, player_name=player_names[0], x=pos_t0[0][0], y=pos_t0[0][1]),
        Athlete(team=0, slot=1, player_name=player_names[1], x=pos_t0[1][0], y=pos_t0[1][1]),
        Athlete(team=1, slot=0, player_name=player_names[2], x=pos_t1[0][0], y=pos_t1[0][1]),
        Athlete(team=1, slot=1, player_name=player_names[3], x=pos_t1[1][0], y=pos_t1[1][1]),
    ]

    wind_x = round(rng.uniform(-1.35, 1.35), 2)
    wind_y = round(rng.uniform(-1.55, 1.55), 2)

    # High serve toss just ahead of the serving player so server can jump-serve or bump-set!
    srv = athletes[serving_team * 2 + serving_slot]
    fwd = 1.0 if serving_team == 0 else -1.0
    ball = Ball(
        x=srv.x + fwd * 0.75,
        y=srv.y,
        z=4.7,
        vx=fwd * rng.uniform(0.35, 0.85),
        vy=rng.uniform(-0.25, 0.25),
        vz=2.5,
        last_touch_team=-1,
        last_touch_slot=-1,
        last_touch_was_block=False,
        touches_on_side=0,
        current_side=serving_team,
        net_crossings=0,
        just_spiked_by=-1,
    )
    return athletes, ball, (wind_x, wind_y)


def _build_player_obs(
    athlete_idx: int,
    rally_num: int,
    decision_step: int,
    rally_t: float,
    scores: Tuple[int, int],
    athletes: List[Athlete],
    ball: Ball,
    wind: Tuple[float, float],
    serving_team: int,
    serving_slot: int,
    cfg: VolleyConfig,
) -> Dict[str, Any]:
    me_a = athletes[athlete_idx]
    team_idx = me_a.team
    mate_a = athletes[team_idx * 2 + (1 - me_a.slot)]
    opp0 = athletes[(1 - team_idx) * 2]
    opp1 = athletes[(1 - team_idx) * 2 + 1]
    rot = team_idx == 1

    def rx(x: float) -> float:
        return round((COURT_X - x) if rot else x, 3)

    def ry(y: float) -> float:
        return round((COURT_Y - y) if rot else y, 3)

    def rv(v: float) -> float:
        return round((-v) if rot else v, 3)

    def pack(a: Athlete) -> Dict[str, Any]:
        return {
            "slot": a.slot,
            "x": rx(a.x),
            "y": ry(a.y),
            "z": round(a.z, 3),
            "vx": rv(a.vx),
            "vy": rv(a.vy),
            "vz": round(a.vz, 3),
            "stamina": round(a.stamina, 1),
            "on_ground": a.z <= 0.02,
            "diving": a.dive_timer > 0.0,
            "recovering": a.recover_timer > 0.0,
            "dive_cd": round(a.dive_cd, 2),
            "hit_cd": round(a.hit_cd, 2),
            "bonked": a.bonk_timer > 0.0,
        }

    last_team_rel = -1
    if ball.last_touch_team >= 0:
        last_team_rel = 0 if ball.last_touch_team == team_idx else 1

    can_touch = not (
        last_team_rel == 0
        and ball.last_touch_slot == me_a.slot
        and not ball.last_touch_was_block
    )

    esc_mult = min(RALLY_ESCALATION_MAX, 1.0 + ball.net_crossings * RALLY_ESCALATION_STEP)
    return {
        "slot": me_a.slot,
        "rally": rally_num,
        "step": decision_step,
        "max_steps": int(round(RALLY_TIMEOUT * SIM_HZ)) // DECISION_SUBSTEPS,
        "rally_time": round(rally_t, 2),
        "score_self": scores[team_idx],
        "score_opp": scores[1 - team_idx],
        "points_to_win": cfg.points_to_win,
        "is_serving_team": serving_team == team_idx,
        "serving_slot": serving_slot if serving_team == team_idx else -1,
        "rally_speed_mult": round(esc_mult, 3),
        "teammate_msg": mate_a.last_msg,
        "can_touch": can_touch,
        "wind": {"x": rv(wind[0]), "y": rv(wind[1])},
        "rules": {
            "court_x": COURT_X,
            "court_y": COURT_Y,
            "court_z": COURT_Z,
            "arena_margin": ARENA_MARGIN,
            "net_x": NET_X,
            "net_h": NET_H,
            "player_r": PLAYER_R,
            "ball_r": BALL_R,
            "gravity_player": GRAVITY_PLAYER,
            "gravity_ball": GRAVITY_BALL,
            "magnus_top": MAGNUS_TOP_ACCEL,
            "magnus_side": MAGNUS_SIDE_ACCEL,
            "move_speed": MOVE_SPEED,
            "move_accel": MOVE_ACCEL,
            "jump_vz": JUMP_VZ,
            "dive_recovery": DIVE_RECOVERY,
            "spike_reach": SPIKE_REACH,
            "spike_speed": SPIKE_BASE_SPEED,
            "combo_spike_mult": COMBO_SPIKE_MULT,
            "block_reach": BLOCK_REACH,
            "max_touches": MAX_TOUCHES_PER_SIDE,
            "double_hit_forbidden": True,
            "decision_dt": round(SIM_DT * DECISION_SUBSTEPS, 4),
        },
        "ball": {
            "x": rx(ball.x),
            "y": ry(ball.y),
            "z": round(ball.z, 3),
            "vx": rv(ball.vx),
            "vy": rv(ball.vy),
            "vz": round(ball.vz, 3),
            "spin_top": round(ball.spin_top, 2),
            "spin_side": round((-ball.spin_side) if rot else ball.spin_side, 2),
            "on_my_side": rx(ball.x) < NET_X,
            "touches_on_side": ball.touches_on_side,
            "last_touch_team": last_team_rel,
            "last_touch_slot": ball.last_touch_slot,
            "last_touch_was_block": ball.last_touch_was_block,
            "combo_fire": ball.combo_fire > 0.0,
            "net_crossings": ball.net_crossings,
        },
        "self": pack(me_a),
        "teammate": pack(mate_a),
        "opponents": [pack(opp0), pack(opp1)],
    }


def _parse_single_action(raw: Any, rot: bool) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not isinstance(raw, dict):
        return None, "player action must be a dict"
    try:
        mx = float(raw.get("move_x", 0.0))
        my = float(raw.get("move_y", 0.0))
        mm = math.hypot(mx, my)
        if mm > 1.0:
            mx, my = mx / mm, my / mm
        jmp = bool(raw.get("jump", False))
        act = str(raw.get("action", "none")).lower()
        if act not in ("none", "spike", "set", "dive", "block"):
            act = "none"
        ax = float(raw.get("aim_x", 1.0))
        ay = float(raw.get("aim_y", 0.0))
        az = float(raw.get("aim_z", -0.1))
        pwr = clamp(float(raw.get("power", 1.0)), 0.35, 1.0)
        st = clamp(float(raw.get("spin_top", 0.0)), -1.0, 1.0)
        ss = clamp(float(raw.get("spin_side", 0.0)), -1.0, 1.0)
        msg = int(raw.get("msg", 0))
        if not (0 <= msg <= 255):
            msg = 0
        if not all(math.isfinite(v) for v in (mx, my, ax, ay, az, pwr, st, ss)):
            return None, "non-finite float in action"
    except Exception as exc:
        return None, f"invalid action field: {exc}"
    if rot:
        mx, my = -mx, -my
        ax, ay = -ax, -ay
        ss = -ss
    return {
        "move_x": mx, "move_y": my, "jump": jmp, "action": act,
        "aim_x": ax, "aim_y": ay, "aim_z": az, "power": pwr,
        "spin_top": st, "spin_side": ss, "msg": msg,
    }, None


def _step_physics(
    athletes: List[Athlete],
    ball: Ball,
    actions: List[Dict[str, Any]],
    wind: Tuple[float, float],
    stats: List[TeamStats],
    events: List[Dict[str, Any]],
) -> Optional[Tuple[int, str]]:
    dt = SIM_DT
    esc_mult = min(RALLY_ESCALATION_MAX, 1.0 + ball.net_crossings * RALLY_ESCALATION_STEP)

    # 1. Athlete 3D kinematics, stamina, dives & dive recovery
    for idx, a in enumerate(athletes):
        act = actions[idx]
        a.last_msg = act["msg"]
        a.dive_cd = max(0.0, a.dive_cd - dt)
        a.hit_cd = max(0.0, a.hit_cd - dt)
        a.bonk_timer = max(0.0, a.bonk_timer - dt)
        a.spike_anim = max(0.0, a.spike_anim - dt)
        a.block_anim = max(0.0, a.block_anim - dt)

        on_ground = a.z <= 0.02
        fatigue_scale = 0.70 + 0.30 * (a.stamina / STAMINA_MAX)

        if a.dive_timer > 0.0:
            a.dive_timer = max(0.0, a.dive_timer - dt)
            a.vx *= 0.95
            a.vy *= 0.95
            if a.dive_timer <= 0.0:
                a.recover_timer = DIVE_RECOVERY
        elif a.recover_timer > 0.0:
            a.recover_timer = max(0.0, a.recover_timer - dt)
            tvx = act["move_x"] * MOVE_SPEED * 0.36
            tvy = act["move_y"] * MOVE_SPEED * 0.36
            a.vx += clamp(tvx - a.vx, -12.0 * dt, 12.0 * dt)
            a.vy += clamp(tvy - a.vy, -12.0 * dt, 12.0 * dt)
            if on_ground:
                a.stamina = min(STAMINA_MAX, a.stamina + STAMINA_REGEN * 0.4 * dt)
        elif a.bonk_timer <= 0.0:
            req_mag = math.hypot(act["move_x"], act["move_y"])
            max_spd = MOVE_SPEED * fatigue_scale
            tvx = act["move_x"] * max_spd
            tvy = act["move_y"] * max_spd
            dvx, dvy = tvx - a.vx, tvy - a.vy
            dvm = math.hypot(dvx, dvy)
            max_dv = MOVE_ACCEL * dt
            if dvm > max_dv:
                dvx *= max_dv / dvm
                dvy *= max_dv / dvm
            a.vx += dvx
            a.vy += dvy

            if on_ground:
                if req_mag > 0.72:
                    a.stamina = max(0.0, a.stamina - STAMINA_SPRINT_DRAIN * dt)
                else:
                    a.stamina = min(STAMINA_MAX, a.stamina + STAMINA_REGEN * dt)

                if act["action"] == "dive" and a.dive_cd <= 0.0 and a.stamina >= 16.0:
                    dx_d, dy_d = act["move_x"], act["move_y"]
                    if math.hypot(dx_d, dy_d) < 0.1:
                        dx_d, dy_d = ball.x - a.x, ball.y - a.y
                    dm = math.hypot(dx_d, dy_d)
                    dx_d, dy_d = ((1.0 if a.team == 0 else -1.0), 0.0) if dm < 1e-5 else (dx_d / dm, dy_d / dm)
                    a.vx = dx_d * DIVE_SPEED
                    a.vy = dy_d * DIVE_SPEED
                    a.vz = DIVE_VZ
                    a.dive_timer = DIVE_DURATION
                    a.dive_cd = DIVE_COOLDOWN
                    a.stamina = max(0.0, a.stamina - STAMINA_DIVE_COST)
                    stats[a.team].dives += 1
                    events.append({"type": "dive", "team": a.team, "slot": a.slot, "x": round(a.x, 2), "y": round(a.y, 2), "z": 0.4})
                elif act["jump"] and a.stamina >= 10.0:
                    a.vz = JUMP_VZ * (0.80 + 0.20 * (a.stamina / STAMINA_MAX))
                    a.stamina = max(0.0, a.stamina - STAMINA_JUMP_COST)

        a.vz -= GRAVITY_PLAYER * dt
        a.x += a.vx * dt
        a.y += a.vy * dt
        a.z += a.vz * dt

        if a.z < 0.0:
            a.z = 0.0
            if a.vz < 0.0:
                a.vz = 0.0

        if a.team == 0:
            min_x, max_x = -ARENA_MARGIN + PLAYER_R, NET_X - NET_HALF_THICK - PLAYER_R
        else:
            min_x, max_x = NET_X + NET_HALF_THICK + PLAYER_R, COURT_X + ARENA_MARGIN - PLAYER_R
        min_y, max_y = -ARENA_MARGIN + PLAYER_R, COURT_Y + ARENA_MARGIN - PLAYER_R

        if a.x < min_x:
            a.x, a.vx = min_x, max(0.0, a.vx)
        elif a.x > max_x:
            a.x, a.vx = max_x, min(0.0, a.vx)
        if a.y < min_y:
            a.y, a.vy = min_y, max(0.0, a.vy)
        elif a.y > max_y:
            a.y, a.vy = max_y, min(0.0, a.vy)

    # 2. Teammate 3D collision
    for team_idx in (0, 1):
        p0, p1 = athletes[team_idx * 2], athletes[team_idx * 2 + 1]
        dx = p1.x - p0.x
        dy = p1.y - p0.y
        dz = p1.center_z - p0.center_z
        dist_xy = math.hypot(dx, dy)
        min_xy = PLAYER_R * 1.95
        if dist_xy < min_xy and abs(dz) < 1.25:
            nx, ny = (1.0, 0.0) if dist_xy < 1e-5 else (dx / dist_xy, dy / dist_xy)
            ov = (min_xy - dist_xy) * 0.5
            p0.x -= nx * ov
            p1.x += nx * ov
            p0.y -= ny * ov
            p1.y += ny * ov
            rvn = (p1.vx - p0.vx) * nx + (p1.vy - p0.vy) * ny
            if rvn < -1.4:
                imp = -rvn * 0.85
                p0.vx -= nx * imp
                p1.vx += nx * imp
                p0.vy -= ny * imp
                p1.vy += ny * imp
                if (p0.z > 0.35 or p1.z > 0.35 or abs(rvn) > 5.5) and p0.bonk_timer <= 0.0 and p1.bonk_timer <= 0.0:
                    p0.bonk_timer = 0.36
                    p1.bonk_timer = 0.36
                    stats[team_idx].bonks += 1
                    events.append({
                        "type": "bonk", "team": team_idx,
                        "x": round((p0.x + p1.x) * 0.5, 2),
                        "y": round((p0.y + p1.y) * 0.5, 2),
                        "z": round(max(p0.center_z, p1.center_z) + 0.5, 2),
                    })

    # 3. Ball 3D kinematics via shared exact sim.py
    prev_vx = ball.vx
    ball.x, ball.y, ball.z, ball.vx, ball.vy, ball.vz, ball.spin_top, ball.spin_side, hit_net = step_ball_3d(
        ball.x, ball.y, ball.z, ball.vx, ball.vy, ball.vz,
        ball.spin_top, ball.spin_side, wind[0], wind[1], dt,
    )
    ball.combo_fire = max(0.0, ball.combo_fire - dt)
    if hit_net:
        ball.combo_fire = 0.0
        ball.just_spiked_by = -1
        events.append({
            "type": "net_hit",
            "y": round(ball.y, 2), "z": round(ball.z, 2),
            "dir": 1 if prev_vx >= 0 else -1,
            "strength": round(clamp(abs(prev_vx) / 14.0, 0.2, 1.2), 2),
        })

    new_side = 0 if ball.x < NET_X else 1
    if new_side != ball.current_side and abs(ball.x - NET_X) > 0.22:
        ball.current_side = new_side
        ball.touches_on_side = 0
        ball.net_crossings += 1

    # 4. Athlete-to-Ball 3D interactions (with authentic Double-Hit Fault!)
    for idx, a in enumerate(athletes):
        if a.hit_cd > 0.0 or a.bonk_timer > 0.12:
            continue
        act = actions[idx]
        dx = ball.x - a.x
        dy = ball.y - a.y
        dz = ball.z - a.center_z
        dist3 = math.sqrt(dx * dx + dy * dy + dz * dz)
        airborne = a.z > 0.38 and a.recover_timer <= 0.0
        near_net = abs(a.x - NET_X) < 1.65

        # A) 3D Net Stuff-Block (never counts as a double-hit and resets eligibility!)
        ball_coming = (ball.vx < -1.5 if a.team == 0 else ball.vx > 1.5)
        wants_block = (
            airborne and near_net and ball.z >= 1.55 and dist3 <= BLOCK_REACH
            and (act["action"] == "block" or (ball.just_spiked_by == 1 - a.team and ball_coming))
        )
        if wants_block and ball.last_touch_team == 1 - a.team:
            forward_sign = 1.0 if a.team == 0 else -1.0
            lat_off = dy
            a.hit_cd = HIT_COOLDOWN
            a.block_anim = 0.30
            ball.last_touch_team = a.team
            ball.last_touch_slot = a.slot
            ball.last_touch_was_block = True
            ball.touches_on_side = 0
            ball.combo_fire = 0.0
            ball.just_spiked_by = -1
            ball.spin_top = 0.35
            ball.spin_side = 0.0
            stats[a.team].touches += 1
            stats[a.team].blocks += 1

            if abs(lat_off) > 0.58:
                ball.vx = -forward_sign * 4.4 + ball.vx * 0.25
                ball.vy = math.copysign(7.0, lat_off)
                ball.vz = 5.4
                events.append({"type": "block_tool", "team": a.team, "slot": a.slot, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
            else:
                ball.vx = forward_sign * 8.6
                ball.vy = clamp(lat_off * 3.6, -2.6, 2.6)
                ball.vz = -4.2
                events.append({"type": "block", "team": a.team, "slot": a.slot, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
            continue

        # B) Spike / Set / Natural Dig
        wants_spike = (act["action"] == "spike") and airborne and (dist3 <= SPIKE_REACH)
        wants_set = (act["action"] == "set") and (a.recover_timer <= 0.0) and (dist3 <= SPIKE_REACH)
        natural_hit = dist3 <= (PLAYER_R + BALL_R + 0.16)

        if wants_spike or wants_set or natural_hit:
            prev_team = ball.last_touch_team
            prev_slot = ball.last_touch_slot
            prev_was_block = ball.last_touch_was_block

            # Authentic Double-Hit Fault: same player cannot touch twice in a row (unless post-block)!
            if prev_team == a.team and prev_slot == a.slot and not prev_was_block:
                stats[a.team].faults_double += 1
                events.append({"type": "double_hit", "team": a.team, "slot": a.slot, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
                return 1 - a.team, "double_hit_fault"

            if prev_team == a.team:
                ball.touches_on_side += 1
            else:
                ball.touches_on_side = 1
            ball.last_touch_team = a.team
            ball.last_touch_slot = a.slot
            ball.last_touch_was_block = False
            a.hit_cd = HIT_COOLDOWN
            stats[a.team].touches += 1

            if ball.touches_on_side > MAX_TOUCHES_PER_SIDE:
                stats[a.team].faults_4touch += 1
                events.append({"type": "fault", "team": a.team, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
                return 1 - a.team, "4_touch_fault"

            if wants_spike:
                is_combo = (prev_team == a.team) and (prev_slot != a.slot)
                ax, ay, az = act["aim_x"], act["aim_y"], act["aim_z"]
                forward_sign = 1.0 if a.team == 0 else -1.0
                if ax * forward_sign < 0.12:
                    ax = forward_sign * 0.5
                approach_spd = math.hypot(a.vx, a.vy)
                momentum_mult = 0.78 + 0.28 * clamp(approach_spd / MOVE_SPEED, 0.0, 1.0)
                apex_err = max(0.0, abs(a.vz) - 2.3) / 6.0
                height_pen = max(0.0, (1.0 - a.z)) * 0.22
                timing_mult = clamp(1.0 - apex_err * 0.24 - height_pen, 0.72, 1.0)

                imperfection = clamp(apex_err * 0.35 + height_pen * 0.4, 0.0, 0.32)
                if imperfection > 0.02 and dist3 > 1e-4:
                    ax = ax * (1.0 - imperfection) + (dx / dist3) * imperfection
                    ay = ay * (1.0 - imperfection) + (dy / dist3) * imperfection
                    az = az * (1.0 - imperfection) + (dz / dist3) * imperfection

                mag = math.sqrt(ax * ax + ay * ay + az * az)
                nx, ny, nz = ax / max(1e-5, mag), ay / max(1e-5, mag), az / max(1e-5, mag)
                spd = SPIKE_BASE_SPEED * act["power"] * momentum_mult * timing_mult * esc_mult * (COMBO_SPIKE_MULT if is_combo else 1.0)
                ball.vx = nx * spd
                ball.vy = ny * spd
                ball.vz = nz * spd
                ball.spin_top = act["spin_top"] * timing_mult
                ball.spin_side = act["spin_side"] * timing_mult
                ball.just_spiked_by = a.team
                a.spike_anim = 0.26
                stats[a.team].spikes += 1
                if is_combo:
                    ball.combo_fire = 1.25
                    stats[a.team].combo_spikes += 1
                    events.append({"type": "combo_spike", "team": a.team, "slot": a.slot, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
                else:
                    ball.combo_fire = 0.0
                    events.append({"type": "spike", "team": a.team, "slot": a.slot, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
            elif wants_set:
                ax, ay, az = act["aim_x"], act["aim_y"], max(0.35, act["aim_z"])
                mag = math.sqrt(ax * ax + ay * ay + az * az)
                nx, ny, nz = ax / max(1e-5, mag), ay / max(1e-5, mag), az / max(1e-5, mag)
                spd = clamp(6.2 + act["power"] * 5.2, 6.5, 11.4)
                ball.vx = nx * spd
                ball.vy = ny * spd
                ball.vz = max(6.0, nz * spd)
                ball.spin_top = 0.0
                ball.spin_side = 0.0
                ball.combo_fire = 0.0
                ball.just_spiked_by = -1
                events.append({"type": "set", "team": a.team, "slot": a.slot, "touch_num": ball.touches_on_side, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})
            else:
                forward_sign = 1.0 if a.team == 0 else -1.0
                if a.dive_timer > 0.0:
                    tx = 5.2 if a.team == 0 else COURT_X - 5.2
                    ty = COURT_Y * 0.5
                    ball.vx = clamp((tx - ball.x) * 1.12, -4.5, 4.5)
                    ball.vy = clamp((ty - ball.y) * 1.12, -3.5, 3.5)
                    ball.vz = 9.4
                else:
                    ball.vx = clamp(forward_sign * 3.4 + a.vx * 0.45 + dx * 2.2, -8.0, 8.0)
                    ball.vy = clamp(a.vy * 0.45 + dy * 2.2, -5.5, 5.5)
                    ball.vz = clamp(8.6 + max(0.0, a.vz) * 0.25, 7.6, 10.6)
                ball.spin_top = 0.0
                ball.spin_side = 0.0
                ball.combo_fire = 0.0
                ball.just_spiked_by = -1
                events.append({"type": "touch", "team": a.team, "slot": a.slot, "touch_num": ball.touches_on_side, "x": round(ball.x, 2), "y": round(ball.y, 2), "z": round(ball.z, 2)})

            bspd = math.sqrt(ball.vx ** 2 + ball.vy ** 2 + ball.vz ** 2)
            if bspd > BALL_MAX_SPEED:
                sc = BALL_MAX_SPEED / bspd
                ball.vx *= sc
                ball.vy *= sc
                ball.vz *= sc

    # 5. Sand landing -> IN BOUNDS vs OUT OF BOUNDS
    if ball.z <= BALL_R:
        ball.z = BALL_R
        if in_bounds(ball.x, ball.y):
            scoring_team = 1 if ball.x < NET_X else 0
            reason = "in_bounds"
        else:
            if ball.last_touch_team in (0, 1):
                stats[ball.last_touch_team].out_errors += 1
                scoring_team = 1 - ball.last_touch_team
            else:
                scoring_team = 1 if ball.x < NET_X else 0
            reason = "out_of_bounds"

        events.append({
            "type": "point",
            "scorer": scoring_team,
            "reason": reason,
            "x": round(ball.x, 2),
            "y": round(ball.y, 2),
            "z": round(BALL_R, 2),
        })
        return scoring_team, reason

    return None


def run_match(
    players: Sequence[PlayerBotAdapter],
    seed: int = 1000,
    config: Optional[VolleyConfig] = None,
    team_names: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Run a 3D 2v2 match with 4 independent PlayerBot adapters: [A0, A1, B0, B1]."""
    if len(players) != 4:
        raise ValueError(f"run_match requires 4 PlayerBot adapters [A0, A1, B0, B1], got {len(players)}")
    cfg = config or VolleyConfig()
    rng = random.Random(seed)
    pnames = (players[0].name, players[1].name, players[2].name, players[3].name)
    tn0 = team_names[0] if team_names else (pnames[0] if pnames[0] == pnames[1] else f"{pnames[0]}+{pnames[1]}")
    tn1 = team_names[1] if team_names else (pnames[2] if pnames[2] == pnames[3] else f"{pnames[2]}+{pnames[3]}")

    stats = [
        TeamStats(name=tn0, color=TEAM_COLORS[0], player_names=(pnames[0], pnames[1])),
        TeamStats(name=tn1, color=TEAM_COLORS[1], player_names=(pnames[2], pnames[3])),
    ]
    serving_team = seed % 2
    rallies_log: List[Dict[str, Any]] = []
    replay_rallies: List[Dict[str, Any]] = []
    total_sim_time = 0.0

    default_act = {
        "move_x": 0.0, "move_y": 0.0, "jump": False, "action": "none",
        "aim_x": 1.0, "aim_y": 0.0, "aim_z": 0.2, "power": 0.85,
        "spin_top": 0.0, "spin_side": 0.0, "msg": 0,
    }
    p_errors = [0, 0, 0, 0]
    p_timeouts = [0, 0, 0, 0]
    p_disabled = [False, False, False, False]

    for rally_num in range(1, cfg.max_rallies + 1):
        if stats[0].score >= cfg.points_to_win or stats[1].score >= cfg.points_to_win:
            break

        serving_slot = (rally_num + seed) % 2
        athletes, ball, wind = _spawn_rally(serving_team, serving_slot, pnames, rng)
        last_actions: List[Dict[str, Any]] = [dict(default_act) for _ in range(4)]
        frames: List[Dict[str, Any]] = []
        pending_events: List[Dict[str, Any]] = []
        rally_t = 0.0
        scorer: Optional[int] = None
        end_reason = "timeout"

        max_steps = int(round(RALLY_TIMEOUT * SIM_HZ))
        for step in range(max_steps):
            if step % DECISION_SUBSTEPS == 0:
                scores = (stats[0].score, stats[1].score)
                # Build all 4 observations simultaneously from current state before any actions apply
                obs_list = [
                    _build_player_obs(i, rally_num, step // DECISION_SUBSTEPS, rally_t, scores, athletes, ball, wind, serving_team, serving_slot, cfg)
                    for i in range(4)
                ]
                for i in range(4):
                    if p_disabled[i]:
                        last_actions[i] = dict(default_act)
                        continue
                    raw, err = players[i].decide(obs_list[i])
                    if err:
                        p_errors[i] += 1
                        if "timeout" in err.lower():
                            p_timeouts[i] += 1
                        if p_errors[i] >= cfg.max_errors_per_match:
                            p_disabled[i] = True
                    else:
                        parsed, perr = _parse_single_action(raw, rot=(i >= 2))
                        if perr or parsed is None:
                            p_errors[i] += 1
                        else:
                            last_actions[i] = parsed

            res = _step_physics(athletes, ball, last_actions, wind, stats, pending_events)
            rally_t = (step + 1) * SIM_DT

            if cfg.record_replay and (step % REPLAY_SUBSTEPS == 0 or res is not None):
                frames.append({
                    "t": round(rally_t, 2),
                    "b": [
                        round(ball.x, 3), round(ball.y, 3), round(ball.z, 3),
                        round(ball.vx, 2), round(ball.vy, 2), round(ball.vz, 2),
                        ball.touches_on_side, 1 if ball.combo_fire > 0.0 else 0,
                        round(ball.spin_top, 2), round(ball.spin_side, 2),
                    ],
                    "p": [
                        [
                            round(a.x, 3), round(a.y, 3), round(a.z, 3),
                            round(a.vx, 2), round(a.vy, 2), round(a.vz, 2),
                            round(a.stamina),
                            1 if a.dive_timer > 0.0 else 0,
                            1 if a.recover_timer > 0.0 else 0,
                            1 if a.bonk_timer > 0.0 else 0,
                            1 if a.spike_anim > 0.0 else 0,
                            1 if a.block_anim > 0.0 else 0,
                            a.last_msg,
                        ]
                        for a in athletes
                    ],
                    "ev": pending_events,
                })
                pending_events = []
            elif pending_events:
                pending_events = []

            if res is not None:
                scorer, end_reason = res
                break

        total_sim_time += rally_t
        if scorer is None:
            scorer = 1 if ball.x < NET_X else 0
            end_reason = "rally_timeout"

        stats[scorer].score += 1
        serving_team = scorer

        rallies_log.append({
            "rally": rally_num,
            "duration": round(rally_t, 2),
            "wind": [wind[0], wind[1]],
            "scorer": stats[scorer].name,
            "scorer_idx": scorer,
            "reason": end_reason,
            "score_after": [stats[0].score, stats[1].score],
        })
        if cfg.record_replay:
            replay_rallies.append({
                "rally": rally_num,
                "duration": round(rally_t, 2),
                "wind": [wind[0], wind[1]],
                "scorer_idx": scorer,
                "scorer": stats[scorer].name,
                "reason": end_reason,
                "score_after": [stats[0].score, stats[1].score],
                "frames": frames,
            })

    stats[0].errors = p_errors[0] + p_errors[1]
    stats[1].errors = p_errors[2] + p_errors[3]
    stats[0].timeouts = p_timeouts[0] + p_timeouts[1]
    stats[1].timeouts = p_timeouts[2] + p_timeouts[3]

    if stats[0].score > stats[1].score:
        winner = stats[0].name
    elif stats[1].score > stats[0].score:
        winner = stats[1].name
    else:
        winner = "draw"

    summary: Dict[str, Any] = {
        "game": "volley_2v2_3d_coop",
        "seed": seed,
        "duration": round(total_sim_time, 2),
        "rallies_played": len(rallies_log),
        "winner": winner,
        "players": [
            {"name": stats[0].name, "color": stats[0].color, "members": list(stats[0].player_names)},
            {"name": stats[1].name, "color": stats[1].color, "members": list(stats[1].player_names)},
        ],
        "individual_names": list(pnames),
        "standings": [
            {
                "name": st.name,
                "color": st.color,
                "members": list(st.player_names),
                "won": winner == st.name,
                "score": st.score,
                "touches": st.touches,
                "spikes": st.spikes,
                "combo_spikes": st.combo_spikes,
                "blocks": st.blocks,
                "dives": st.dives,
                "bonks": st.bonks,
                "out_errors": st.out_errors,
                "faults_double": st.faults_double,
                "faults_4touch": st.faults_4touch,
                "errors": st.errors,
                "timeouts": st.timeouts,
            }
            for st in stats
        ],
        "rallies": rallies_log,
    }

    if cfg.record_replay:
        summary["replay"] = {
            "court": {
                "x": COURT_X, "y": COURT_Y, "z": COURT_Z,
                "margin": ARENA_MARGIN, "net_x": NET_X, "net_h": NET_H,
                "player_r": PLAYER_R, "ball_r": BALL_R,
            },
            "rallies": replay_rallies,
        }
    return summary
