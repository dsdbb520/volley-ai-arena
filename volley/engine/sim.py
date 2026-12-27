"""Shared deterministic 3D physics constants & exact ball trajectory predictor.

Contestant bots may import `engine.sim` (just like `#include "soccer.hpp"`) to run
exact ball landing prediction, Magnus + wind trajectory rollouts, and intercept search.
"""
from __future__ import annotations

import math
from typing import List, Tuple

COURT_X = 16.0
COURT_Y = 8.0
COURT_Z = 11.0
ARENA_MARGIN = 2.4

NET_X = 8.0
NET_H = 2.42
NET_HALF_THICK = 0.14

PLAYER_R = 0.56
PLAYER_H = 1.45
BALL_R = 0.36

SIM_HZ = 60
SIM_DT = 1.0 / SIM_HZ
DECISION_SUBSTEPS = 4       # 15 discrete decision steps/sec
REPLAY_SUBSTEPS = 2         # 30 Hz replay frames

GRAVITY_PLAYER = 24.0
GRAVITY_BALL = 12.2
BALL_AIR_DRAG = 0.9982
MAGNUS_TOP_ACCEL = 4.6
MAGNUS_SIDE_ACCEL = 3.2
BALL_MAX_SPEED = 20.5

MOVE_SPEED = 6.3
MOVE_ACCEL = 25.0
JUMP_VZ = 9.4
DIVE_SPEED = 9.8
DIVE_VZ = 3.6
DIVE_DURATION = 0.32
DIVE_RECOVERY = 0.52        # Slow scramble-up penalty on sand after diving
DIVE_COOLDOWN = 1.15

STAMINA_MAX = 100.0
STAMINA_REGEN = 28.0
STAMINA_SPRINT_DRAIN = 11.0
STAMINA_JUMP_COST = 16.0
STAMINA_DIVE_COST = 28.0

SPIKE_REACH = 1.38
SPIKE_BASE_SPEED = 14.4
COMBO_SPIKE_MULT = 1.22
BLOCK_REACH = 1.35
HIT_COOLDOWN = 0.22
MAX_TOUCHES_PER_SIDE = 3
RALLY_TIMEOUT = 26.0
RALLY_ESCALATION_STEP = 0.028
RALLY_ESCALATION_MAX = 1.42


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def in_bounds(x: float, y: float) -> bool:
    return (0.0 <= x <= COURT_X) and (0.0 <= y <= COURT_Y)


def step_ball_3d(
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    spin_top: float, spin_side: float,
    wind_x: float = 0.0, wind_y: float = 0.0,
    dt: float = SIM_DT,
) -> Tuple[float, float, float, float, float, float, float, float, bool]:
    """Advance ball by one 60Hz substep with gravity, Magnus curve, wind & net collision.

    Returns (x, y, z, vx, vy, vz, spin_top, spin_side, hit_net).
    """
    horiz_spd = math.hypot(vx, vy)
    sf = clamp(horiz_spd / 10.0, 0.0, 1.35)
    az_magnus = -spin_top * MAGNUS_TOP_ACCEL * sf
    ay_magnus = spin_side * MAGNUS_SIDE_ACCEL * sf

    vx += wind_x * dt
    vy += (ay_magnus + wind_y) * dt
    vz += (-GRAVITY_BALL + az_magnus) * dt

    vx *= BALL_AIR_DRAG
    vy *= BALL_AIR_DRAG
    vz *= BALL_AIR_DRAG
    spin_top *= 0.996
    spin_side *= 0.996

    x += vx * dt
    y += vy * dt
    z += vz * dt

    if z > COURT_Z - BALL_R:
        z = COURT_Z - BALL_R
        vz = -abs(vz) * 0.72

    hit_net = False
    if -0.25 <= y <= COURT_Y + 0.25:
        cx = clamp(x, NET_X - NET_HALF_THICK, NET_X + NET_HALF_THICK)
        cz = clamp(z, 0.0, NET_H)
        dx = x - cx
        dz = z - cz
        d2 = dx * dx + dz * dz
        if d2 < BALL_R * BALL_R:
            hit_net = True
            d = math.sqrt(d2)
            if d < 1e-6:
                nx, nz = 0.0, 1.0
                pen = BALL_R
            else:
                nx, nz = dx / d, dz / d
                pen = BALL_R - d
            x += nx * pen
            z += nz * pen
            vn = vx * nx + vz * nz
            if vn < 0.0:
                rest = 0.56 if abs(nx) > 0.5 else 0.70
                vx -= (1.0 + rest) * vn * nx
                vz -= (1.0 + rest) * vn * nz
                vy *= 0.88

    return x, y, z, vx, vy, vz, spin_top, spin_side, hit_net


def predict_ball_3d(
    x: float, y: float, z: float,
    vx: float, vy: float, vz: float,
    spin_top: float = 0.0, spin_side: float = 0.0,
    wind_x: float = 0.0, wind_y: float = 0.0,
    steps: int = 190,
) -> List[Tuple[float, float, float, float, float, float, float]]:
    """Exact bit-consistent ball trajectory rollout (t, x, y, z, vx, vy, vz) until sand hit."""
    traj: List[Tuple[float, float, float, float, float, float, float]] = []
    for i in range(1, steps + 1):
        x, y, z, vx, vy, vz, spin_top, spin_side, _ = step_ball_3d(
            x, y, z, vx, vy, vz, spin_top, spin_side, wind_x, wind_y, SIM_DT
        )
        traj.append((i * SIM_DT, x, y, z, vx, vy, vz))
        if z <= BALL_R:
            break
    return traj
