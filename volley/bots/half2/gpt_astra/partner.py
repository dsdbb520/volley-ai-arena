"""Personal team. The first message identifies the setter to the attacker."""
from math import hypot, sqrt

from engine.sim import BALL_AIR_DRAG, clamp, predict_ball_3d


READY, RECEIVE, CLEAR, PASS, ATTACK, BLOCK, DIVE, PAIR = range(8)


def travel(n):
    """Position coefficients for initial speed and constant acceleration at 60 Hz."""
    q = BALL_AIR_DRAG
    a = q * (1 - q ** n) / (60 * (1 - q))
    return a, q * (n / 60 - a) / (60 * (1 - q))


FLIGHT = [travel(i) for i in range(151)]


def descending(path, height):
    for point in path:
        if point[3] <= height and point[6] < 0:
            return point
    return path[-1]


def steer(p, x, y, rush=False):
    dx, dy = x - p["x"], y - p["y"]
    if not rush:
        dx -= .095 * p["vx"]
        dy -= .095 * p["vy"]
    d = hypot(dx, dy)
    if d < .001:
        return 0., 0.
    cap = 1. if rush or d > 2.1 else .7
    scale = min(cap / d, 2.3 if rush else 1.15)
    return dx * scale, dy * scale


def contact(p, move, jump, path):
    """First contact during the four ticks controlled by this decision."""
    x, y, z = p["x"], p["y"], p["z"]
    vx, vy, vz = p["vx"], p["vy"], p["vz"]
    stamina = p["stamina"]
    for point in path[:4]:
        t, bx, by, bz = point[:4]
        if p["diving"]:
            vx *= .95
            vy *= .95
        elif not p["bonked"]:
            cap = 6.3 * (.7 + .003 * stamina)
            ax, ay = cap * move[0] - vx, cap * move[1] - vy
            scale = min(1., (25 / 60) / max(.001, hypot(ax, ay)))
            vx += ax * scale
            vy += ay * scale
            if z <= .02:
                stamina = clamp(stamina + (-11 if hypot(*move) > .72 else 28) / 60, 0, 100)
                if jump and stamina >= 10:
                    vz = 9.4 * (.8 + .002 * stamina)
                    stamina = max(0., stamina - 16)
        vz -= .4
        x += vx / 60
        y += vy / 60
        z += vz / 60
        if z < 0:
            z = vz = 0.
        if x > 7.3:
            x, vx = 7.3, 0.
        if t + .004 >= p["hit_cd"] and (x-bx)**2 + (y-by)**2 + (z+.74-bz)**2 <= 1.38**2:
            return point, z, vz, hypot(vx, vy)
    return None


def set_ball(hit, tx, ty, tz, wx, wy):
    """Aim for the first tick of the receiver's next contact window."""
    t, x, y, z = hit[:4]
    start = 88 - (round(t*60) - 1) % 4
    for n in range(start, 47, -4):
        a, b = FLIGHT[n]
        vx, vy = (tx - x - b * wx) / a, (ty - y - b * wy) / a
        vz = max(6., (tz - z + 12.2 * b) / a)
        speed = sqrt(vx*vx + vy*vy + vz*vz)
        if speed < 11.38:
            return dict(action="set", aim_x=vx, aim_y=vy, aim_z=vz,
                        power=clamp((speed-6.2)/5.2, .35, 1.)), n
    return None, 0


def action(move, role, y, jump=False, **fields):
    return dict(move_x=move[0], move_y=move[1], jump=jump,
                msg=(int(clamp(round(y*4), 0, 31)) << 3) | role, **fields)


def forecast(ball, wx, wy):
    return predict_ball_3d(ball["x"], ball["y"], ball["z"],
                           ball["vx"], ball["vy"], ball["vz"],
                           ball["spin_top"], ball["spin_side"], wx, wy, 150)


def low_side(p, q):
    return (p["y"], p["slot"]) < (q["y"], q["slot"])


def sideline(path):
    """A low pass approaching the end of the net outside the court."""
    _, x, y = descending(path, 1.8)[:3]
    return 7.60 < x < 8.45 and (y < -.35 or y > 8.35)


def guard(p, low, hx, hy, path):
    """Split the passing lanes without following an opponent's set across the net."""
    side_y = hy if low else 8 - hy
    x, y = 4.43, 2.08
    if hx < 8.55:
        x = 4.76
        y = clamp(2.17 + .09 * (side_y - 4), 1.76, 2.48)
    if side_y < 0:
        x, y = 5.12, .18
    elif side_y > 8:
        x, y = 4.74, 3.04
    if sideline(path) and (hx > 8.65 or descending(path, 3.76)[3] < 3.5):
        near = low == (path[-1][2] < 4)
        x, y = (6.38, .18) if near else (4.55, 3.25)
    ty = y if low else 8 - y
    return action(steer(p, x, ty), READY, ty)


def can_jump(p):
    return p["on_ground"] and not (p["diving"] or p["recovering"] or p["bonked"])


SLIDE = [9.8 / 3 * (1 - .95 ** n) for n in range(20)]


def save(p, path):
    """Compare reachable contact points before the ball touches the sand."""
    tx, ty = descending(path, 1.25)[1:3]
    dist = hypot(tx-p["x"]-.13*p["vx"], ty-p["y"]-.13*p["vy"])
    if p["recovering"] or p["bonked"]:
        dist += 1.5
    if path[-1][0] > .63:
        return 4 - dist, steer(p, tx, ty, dist > 4.), False, False
    if p["diving"]:
        return 3., (0., 0.), False, False
    can = can_jump(p)
    can_dive = can and p["dive_cd"] <= .01 and p["stamina"] >= 17
    jump_speed = 9.4 * (.8 + .002 * p["stamina"])
    speed = 6.3 * (.70 + .003 * p["stamina"])
    best = -100.
    dive = jump = False
    for i, (t, x, y, z, *_) in enumerate(path, 1):
        if z <= .36 or z > 3.9 or t < p["hit_cd"]-.004:
            continue
        dx, dy = x-p["x"], y-p["y"]
        acc = min(t, speed/25)
        run = 12.5 * acc * (acc + 1/60) + (t-acc) * speed
        inertia = min(t, .15)
        rx, ry = dx-inertia*p["vx"], dy-inertia*p["vy"]
        gap = max(0., hypot(rx, ry)-run)
        height = max(0., p["z"] + t*(p["vz"]-.2-12*t))
        margin = 1.38 - hypot(gap, z-.74-height)
        if margin > best:
            best, dive, jump = margin, False, False
            tx, ty = p["x"] + rx, p["y"] + ry
        if can and z > 1.55:
            h = max(0., t*(jump_speed-.2-12*t))
            margin = 1.29 - hypot(gap, z-h-.74)
            if margin > best:
                best, dive, jump = margin, False, True
                tx, ty = p["x"] + rx, p["y"] + ry
        if can_dive and i < 20:
            h = max(0., i*(3.6-.2*(i+1))/60)
            reach = 1.08 if i <= 4 else 1.38
            margin = reach - hypot(hypot(dx, dy)-SLIDE[i], z-h-.74)
            if margin - .04 > best:
                best, dive, jump = margin-.04, True, False
                tx, ty = x, y
    return best, steer(p, tx, ty, True), dive, jump


def receive(p, q, path):
    mine = save(p, path)
    other = save(q, path)
    active = (mine[0], -p["slot"]) > (other[0], -q["slot"])
    return active, mine


def setup(hit, attacker, attack_low, wx, wy):
    """Allow room for a full approach. Use the middle if the line is too far away."""
    for x, y, z in ((8.12, -.84, 1.55), (8.12, -1.36, 1.55), (7.72, 3.6, 3.68), (6.9, 2.2, 3.64)):
        ty = y if attack_low else 8 - y
        fields, ticks = set_ball(hit, x, ty, z, wx, wy)
        distance = hypot(min(x, 7.12) - attacker["x"] - .14 * attacker["vx"],
                         ty - attacker["y"] - .14 * attacker["vy"])
        if fields and (distance < (ticks-10)*.092 or x < 7):
            if x > 8:
                path = predict_ball_3d(*hit[1:4], fields["aim_x"], fields["aim_y"],
                                       fields["aim_z"], 0., 0., wx, wy, ticks)
                if abs(path[-1][3]-z) > .005:
                    continue
            return fields, ty
    return dict(action="set", aim_x=6.-hit[1], aim_y=4.-hit[2], aim_z=9.), 4.


class PlayerBot:
    """Personal setter. The other player finishes both service and reception plays."""

    def __init__(self, name, config):
        self.name = name

    def decide(self, state):
        p, q, b = state["self"], state["teammate"], state["ball"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        path = forecast(b, wx, wy)
        _, ex, ey = path[-1][:3]
        _, hx, hy, hz = descending(path, 3.76)[:4]
        low = low_side(p, q)
        prev = b["last_touch_team"]
        own = prev == 0
        toss = prev == -1 and state["is_serving_team"]
        pair = state["step"] == 0
        active = False
        plan = None
        if toss:
            active = state["slot"] == state["serving_slot"]
        elif own:
            active = state["can_touch"] and b["touches_on_side"] < 3 and ex < 8.
        elif (prev == 1 and -.02 <= ex <= 8 and -.02 <= ey <= 8.02
              and not (b["x"] > 8 and hx > 8 and hz > 3.1 and not b["combo_fire"]
                       and b["touches_on_side"] < 3 and b["vx"] > -7)):
            active, plan = receive(p, q, path)

        if not active:
            if toss or (prev == 1 and ex < 8. and (b["combo_fire"] or b["x"] < 8.)):
                ty = 2.0 if low else 6.0
                return action(steer(p, 4.55, ty), PAIR if pair else READY, ty)
            if own and not state["can_touch"]:
                ty = 2. if low else 6.
                return action(steer(p, 4.3, ty), CLEAR, ty)
            a = guard(p, low, hx, hy, path)
            if pair:
                a["msg"] = PAIR
            return a

        _, move, dive, jump = plan or save(p, path)
        ty = 8.84 if low else -.84
        if dive:
            return action(move, DIVE, ty, action="dive")
        hit = contact(p, move, jump, path)
        if hit:
            if b["touches_on_side"] >= 2 and own or state["max_steps"] - state["step"] < 29:
                fields, _ = set_ball(hit[0], 12., 4., .3, wx, wy)
                fields = fields or dict(action="set", aim_x=5., aim_y=0., aim_z=7.)
            else:
                fields, ty = setup(hit[0], q, not low, wx, wy)
        else:
            fields = dict(action="set", aim_x=7.-ex, aim_y=4.-ey, aim_z=9.)
        return action(move, PAIR if pair else PASS, ty, jump, **fields)
