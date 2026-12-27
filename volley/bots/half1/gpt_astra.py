"""Team 5. The low three message bits describe intent, the rest encode court Y."""
from math import hypot, sqrt

from engine.sim import BALL_AIR_DRAG, clamp, predict_ball_3d, step_ball_3d


READY, RECEIVE, CLEAR, PASS, ATTACK, BLOCK, DIVE = range(7)


def travel(n):
    """Distance multipliers for initial speed and constant acceleration."""
    q = BALL_AIR_DRAG
    a = q * (1 - q ** n) / (60 * (1 - q))
    return a, q * (n / 60 - a) / (60 * (1 - q))


FLIGHT = [travel(i) for i in range(151)]


def descending(path, height):
    for point in path:
        if point[3] <= height and point[6] < 0:
            return point
    return path[-1]


def claim(p, x, y):
    penalty = 1.5 if p["recovering"] or p["bonked"] else 0
    return hypot(x - p["x"] - .13 * p["vx"], y - p["y"] - .13 * p["vy"]) + penalty + .12*p["slot"]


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
    """Locate the first set/spike contact within this decision's four physics ticks."""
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


def set_ball(hit, tx, target_y, wx, wy):
    """Place a pass at standing or jumping reach, or send the last touch over."""
    _, x, y, z = hit[:4]
    back = tx < 4
    target_z = 2.01 if back else .26 if tx > 8 else 3.72
    # Time the backcourt pass for the start of the setter's next decision.
    start = 88 - (round(hit[0]*60) - 1) % 4 if back else 88
    for n in range(start, 53, -4):
        a, b = FLIGHT[n]
        vx = (tx - x - b * wx) / a
        vy = (target_y - y - b * wy) / a
        vz = max(6., (target_z - z + 12.2 * b) / a)
        speed = sqrt(vx*vx + vy*vy + vz*vz)
        if speed < 11.35:
            break
    return dict(action="set", aim_x=vx, aim_y=vy, aim_z=vz, power=clamp((speed-6.2)/5.2, .35, 1.))


def defense_zones(opponents, release):
    """Opponent positions and reaches relative to the first tick after contact."""
    delay = 4 - round(60 * release)
    zones = [[] for _ in range(81)]
    for p in opponents:
        ground = p["on_ground"] and not p["recovering"]
        can_dive = ground and not p["diving"] and p["stamina"] > 16 and p["dive_cd"] <= .05
        for i in range(1, len(zones)):
            ticks = max(0, i-delay)
            t = ticks/60
            dt = i/60 + release
            inertia = min(dt, .20)
            px, py = p["x"]+p["vx"]*inertia, p["y"]+p["vy"]*inertia
            z = max(0., p["z"] + p["vz"]*dt - 12*dt*dt)
            if ground:
                z = min(1.75, 9.4*t - 12.0*t*t) if t < .39 else 1.75
            r = 12.5*t*(t+1/60) if t < .25 else 6.2*(t-.116)
            if p["recovering"] or p["bonked"]:
                r *= .5
            dive, h = 0., 0.
            if can_dive and ticks > 0:
                j = min(19, ticks)
                dive = 9.8/3 * (1-.95**j) + 6.0 * max(0, t-j/60-.12)
                h = max(0., j*(3.6-.2*(j+1))/60)
            zones[i].append((px, py, z+.74, r, dive, h+.74))
    return zones


def shot_score(position, velocity, spin, wind, n, zones, best):
    """Simulate the contact window. A net collision calls for a higher arc."""
    x, y, z = position
    vx, vy, vz = velocity
    speed = sqrt(vx*vx + vy*vy + vz*vz)
    margin = 20.
    for i in range(1, n + 4):
        x, y, z, vx, vy, vz, spin, _, net = step_ball_3d(
            x, y, z, vx, vy, vz, spin, 0, *wind)
        if net:
            return None
        if z <= .36:
            if 8.05 < x < 15.96 and .035 < y < 7.965:
                return margin - .018*i + .023*speed
            return -1000.
        if x < 7.3 or (z > 2.45 and i % 2 == 0):
            continue
        for px, py, h, run, dive, dh in zones[i]:
            gap = hypot(x-px, y-py)
            d = hypot(max(0., gap-run), max(0., z-h))
            if dive > run and z < 2.45:
                d = min(d, hypot(max(0., gap-dive), z-dh))
            margin = min(margin, d-1.38)
        # Both the worst clearance and the time bonus can only decrease.
        if margin - .018*i + .023*speed <= best:
            return -1000.
    return -1000.


def spike(hit, mult, opponents, wx, wy):
    """Compare fast line, seam and cross-court shots from the predicted contact."""
    point, height, rise, speed = hit
    _, x, y, z = point[:4]
    timing = max(.72, 1 - .04 * max(0, abs(rise)-2.3) - .22 * max(0, 1-height))
    full = 14.4 * (.78 + .28 * min(1., speed/6.3)) * timing * mult * 1.22
    cap = min(20.45, full)
    zones = defense_zones(opponents, point[0])
    seam = clamp((opponents[0]["y"]+opponents[1]["y"])/2, 1., 7.)
    best = -1000
    shot = None
    # Sample short angles most densely where net clearance limits the shot.
    for tx in (9.15, 9.47, 9.7, 9.85, 9.96, 10.04, 10.10, 10.16,
               10.21, 10.26, 10.31, 10.4, 10.7, 11.4, 12.75, 15.9):
        for ty in (.071, 7.929, seam, 2., 6.):
            dist = hypot(tx-x, ty-y)
            for n in range(max(8, int(dist * 60 / cap)), 78):
                a, b = FLIGHT[n]
                if ty == seam:
                    # Cross between the two receivers one tick before landing.
                    a_y, b_y = FLIGHT[n-1]
                else:
                    a_y, b_y = a, b
                vx, vy = (tx-x-b*wx)/a, (ty-y-b_y*wy)/a_y
                g = 12.2 + timing * 4.6 * min(1.35, hypot(vx, vy)*.095) * (1-.0013*n)
                vz = (.334 - z + b*g) / a
                s = sqrt(vx*vx+vy*vy+vz*vz)
                if s > cap or s < full * .35:
                    continue
                if x < 8.25:
                    tnet = (8.14-x) / max(.1, vx)
                    if z + tnet * (vz - .5 * g * tnet) < 2.77:
                        continue
                score = shot_score((x, y, z), (vx, vy, vz), timing, (wx, wy), n, zones, best)
                if score is None:
                    continue
                if score > best:
                    best = score
                    shot = dict(action="spike", aim_x=100*vx, aim_y=100*vy,
                                aim_z=100*vz, power=s/full, spin_top=1.)
                break
    return shot or set_ball(point, 13., 4., wx, wy)


def intercept(p, path, can_dive):
    """Find a playable tick before the sand, accounting for inertia and dive deceleration."""
    tx, ty = path[-1][1:3]
    best = dive_margin = -100.
    speed = 6.3 * (.70 + .003 * p["stamina"])
    for i, (t, x, y, z, *_) in enumerate(path, 1):
        if z > 2.4 or z <= .36:
            continue
        dx, dy = x-p["x"], y-p["y"]
        accel_t = min(t, speed/25)
        run = 12.5 * accel_t * (accel_t + 1/60) + (t-accel_t) * speed
        inertia = min(t, .13)
        gap = hypot(dx-inertia*p["vx"], dy-inertia*p["vy"])
        margin = 1.38 - hypot(max(0., gap-run), z-.74)
        if margin > best:
            best, tx, ty = margin, x, y
        if can_dive and i < 20:
            slide = 9.8/60*(1-.95**i)/.05
            h = max(0., i*(3.6-.2*(i+1))/60)
            reach = 1.08 if i <= 4 else 1.38
            margin = reach - hypot(hypot(dx, dy)-slide, z-h-.74)
            if margin > dive_margin:
                dive_margin, dive_x, dive_y = margin, x, y
    if best < .085 and dive_margin > max(-.06, best):
        return steer(p, dive_x, dive_y, True), True
    return steer(p, tx, ty, best < .65), False


def action(move, role, y, jump=False, **fields):
    return dict(move_x=move[0], move_y=move[1], jump=jump,
                msg=(int(clamp(round(y*4), 0, 31)) << 3) | role, **fields)


class PlayerBot:
    def __init__(self, name, config):
        self.name = name

    def decide(self, state):
        b, p, q = state["ball"], state["self"], state["teammate"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        path = predict_ball_3d(b["x"], b["y"], b["z"], b["vx"], b["vy"], b["vz"],
                               b["spin_top"], b["spin_side"], wx, wy, 150)
        end_t, ex, ey = path[-1][:3]
        _, x, y = descending(path, 1.25)[:3]
        high_t, hx, hy, hz = descending(path, 3.76)[:4]
        low = (p["y"], p["slot"]) < (q["y"], q["slot"])
        home_y = 2. if low else 6.
        prev = b["last_touch_team"]
        own = prev == 0
        count = b["touches_on_side"] if own else 0
        toss = prev == -1 and state["is_serving_team"]
        mine = claim(p, x, y) < claim(q, x, y)
        inside = -.025 <= ex <= 8.025 and -.025 <= ey <= 8.025
        can_jump = p["on_ground"] and not (p["diving"] or p["recovering"] or p["bonked"])
        msg = state["teammate_msg"]
        intent, call_y = msg & 7, (msg >> 3) / 4

        # On a tight opposing set, cover the hitter and signal the far lane to the partner.
        if (prev == 1 and b["x"] > 8 and 8.03 < hx < 8.6 and hz > 3.1
                and b["touches_on_side"] < 3 and not b["combo_fire"] and b["vx"] > -7):
            ty = 2.35 if hy < 4 else 5.65
            stage_x = 5.5 if high_t > .29 else 3.8
            return action(steer(p, stage_x, ty), RECEIVE, 8 - ty)
        if toss:
            active = state["slot"] == state["serving_slot"]
        elif own:
            active = (state["can_touch"] and count < 3 and
                      (ex < 8 or (hx < 8.23 and b["x"] < 8.2 and hz > 3.0)) and
                      (not b["last_touch_was_block"] or mine))
        else:
            active = inside and (mine or p["diving"])

        if not active:
            role = READY if state["can_touch"] else CLEAR
            tx, ty = 3.8, 2.35 if low else 5.65
            # Step forward during an opposing set, then drop into the open lane.
            if prev == 1 and hx > 8.0 and high_t > .30 and b["touches_on_side"] < 3:
                tx, ty = 5.35, 3.55 if low else 4.45
            if toss:
                ty = 2.5 if low else 5.5
                return action(steer(p, 5.03, ty), ATTACK, ty)
            if not own and inside:
                tx = 5.0
                if intent == PASS and abs(call_y-q["y"]) > 1.35:
                    ty = clamp(call_y, 1.4, 6.6)
                if hypot(tx-x,ty-y) < 2.:
                    ty = 6.4 if y < 4 else 1.6
            if own and (ex < 8 or hx < 8.23) and count < 3:
                tx = 5.05 if hx < 4 else 3.35
                ty = home_y
            if not own and not inside and ex < 8 and end_t < .55:
                tx, ty = p["x"] + (p["x"] - x), p["y"] + (p["y"] - y)
            move = steer(p, tx, ty)
            return action(move, role, ty)

        # Build the run-up behind the predicted high contact point.
        attack = own and not b["last_touch_was_block"] and (count >= 2 or
                 (hx >= 5.1 and hz > 3 and hypot(hx-p["x"],hy-p["y"]) < high_t*5.8+1.2))
        if attack:
            if high_t > .49:
                move = steer(p, min(hx-.14, 7.12)-2.11, hy)
            else:
                move = steer(p, hx+.16, hy, True)
            jump = can_jump and .115 < high_t <= .42
            hit = contact(p, move, jump, path)
            # At the end of a decision a high ball can wait one tick.
            # Hitting on the first tick leaves three ticks before a defender can react.
            if hit and hit[1] > .38 and hit[0][0] > .05 and hit[0][3] > 3.68:
                return action(move, ATTACK, hy, jump)
            if hit and hit[1] > .38:
                shot = spike(hit, state["rally_speed_mult"], state["opponents"], wx, wy)
                return action(move, ATTACK, hy, jump, **shot)
            if high_t > .08 or not p["on_ground"]:
                return action(move, ATTACK, hy, jump, action="spike")

        move, dive = intercept(p, path, can_jump and p["dive_cd"] <= .01 and p["stamina"] >= 17)
        if dive:
            return action(move, DIVE, y, action="dive")
        target_y = 5.3 if low else 2.7
        hit = contact(p, move, False, path)
        if hit:
            remaining = state["max_steps"] - state["step"]
            # Leave time for the backcourt pass, return set and approach.
            if count >= 2 or remaining < 30:
                tx, target_y = 13., 4.
            elif count == 0 and remaining > 63:
                tx = 1.55
            else:
                tx = 7.25
            fields = set_ball(hit[0], tx, target_y, wx, wy)
            return action(move, PASS, target_y, **fields)
        return action(move, PASS, target_y, action="set", aim_z=9., aim_x=7.18-x, aim_y=target_y-y)
