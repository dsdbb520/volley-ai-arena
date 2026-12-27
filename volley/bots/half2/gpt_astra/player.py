"""Team 5 attacker. The low three message bits describe intent, the rest encode court Y."""
from math import hypot, sqrt

from engine.sim import BALL_AIR_DRAG, clamp, predict_ball_3d, step_ball_3d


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
        if x < 7.3:
            continue
        for px, py, h, run, dive, dh in zones[i]:
            gap = hypot(x-px, y-py)
            d = hypot(max(0., gap-run), max(0., z-h))
            if dive > run and z < 2.45:
                d = min(d, hypot(max(0., gap-dive), z-dh))
            if px < 9.65 and h > 1.12 and 1.55 < z and abs(y-py) > .64 + run:
                # A lateral block sends the ball behind the blocker.
                d = max(d, 1.47)
            margin = min(margin, d-1.38)
        # Both the worst clearance and the time bonus can only decrease.
        if margin - .018*i + .023*speed <= best:
            return -1000.
    return -1000.


def targets(x, y, opponents):
    seam = clamp((opponents[0]["y"]+opponents[1]["y"])/2, .5, 7.5)
    if y < 0 or y > 8:
        line = .04 if y < 0 else 7.96
        for tx in (8.74, 8.81, 8.87, 8.97, 9.15, 9.45):
            yield tx, line, False
        for tx in (15.88, 13., 11., 10., 9.65):
            for ty in (line, 8-line, seam, 2., 6.):
                yield tx, ty, False
    else:
        for tx in (15.90, 9.28, 9.45, 9.60, 9.72, 9.85, 9.96,
                   10.04, 10.10, 10.16, 10.21, 10.26, 10.31, 10.4, 10.7, 11.4, 12.75):
            for ty in (.065, 7.935, seam, 2., 6.):
                yield tx, ty, ty == seam


def spike(hit, mult, opponents, wx, wy):
    """Search the fastest legal trajectories, preferring the largest defensive gap."""
    point, height, rise, speed = hit
    _, x, y, z = point[:4]
    timing = max(.72, 1 - .04 * max(0, abs(rise)-2.3) - .22 * max(0, 1-height))
    full = 14.4 * (.78 + .28 * min(1., speed/6.3)) * timing * mult * 1.22
    cap = min(20.45, full)
    zones = defense_zones(opponents, point[0])
    best = -1000
    shot = None
    for tx, ty, seam in targets(x, y, opponents):
        dist = hypot(tx-x, ty-y)
        n0 = max(7, int(dist * 60 / cap))
        for n in range(n0, min(77, n0 + 18)):
            a, b = FLIGHT[n]
            a_y, b_y = FLIGHT[n-1] if seam else (a, b)
            vx, vy = (tx-x-b*wx)/a, (ty-y-b_y*wy)/a_y
            g = 12.2 + timing * 4.6 * min(1.35, hypot(vx, vy)*.098) * (1-.0013*n)
            vz = (.326 - z + b*g) / a
            s = sqrt(vx*vx+vy*vy+vz*vz)
            if s > cap:
                continue
            if s < full * .35 or vx < .05:
                break
            if x < 8.14 and -.25 < y < 8.25:
                tnet = (8.14-x) / vx
                if z + tnet * (vz - .5 * g * tnet) < 2.76:
                    break
            score = shot_score((x, y, z), (vx, vy, vz), timing, (wx, wy), n, zones, best)
            if score is None:
                break
            if score > best:
                best = score
                shot = dict(action="spike", aim_x=100*vx, aim_y=100*vy,
                            aim_z=100*vz, power=s/full, spin_top=1.)
            if best > .74:
                return shot
            break
    if shot:
        return shot
    return set_ball(point, 12., 4., .3, wx, wy)[0] or dict(action="set", aim_x=6., aim_z=8.)


def claim(p, x, y):
    penalty = 1.5 if p["recovering"] or p["bonked"] else 0
    return hypot(x - p["x"] - .13 * p["vx"], y - p["y"] - .13 * p["vy"]) + penalty + .12*p["slot"]


def line_attack(state, path, target, wx, wy):
    """Strike just above the sand from the sideline, with a late running jump."""
    p = state["self"]
    t, x, y = target[:3]
    jump = can_jump(p) and .03 < t <= .10
    if t > .43:
        move = steer(p, 5.09, y)
    else:
        move = steer(p, x, y, True)
    if t <= .067:
        hit = contact(p, move, jump, path)
        if hit and hit[1] > .38:
            shot = spike(hit, state["rally_speed_mult"], state["opponents"], wx, wy)
            return action(move, ATTACK, y, jump, **shot)
    return action(move, ATTACK, y, jump)


def attack(state, path, wx, wy):
    p = state["self"]
    t, x, y = descending(path, 3.71)[:3]
    if t > .49:
        # The last full sprint starts 26 to 29 ticks before contact.
        run_ticks = 26 + (round(t*60) - 2) % 4
        stage = min(x - .12, 7.17) - .10 * (run_ticks - 6.7)
        if abs(y - p["y"]) > .85 and hypot(x - p["x"], y - p["y"]) > 5.55 * (t - .1):
            stage = min(x, 7.1)
        move = steer(p, stage, y)
    else:
        move = steer(p, x+.65, y, True)
    jump = can_jump(p) and .115 < t <= .42
    hit = contact(p, move, jump, path)
    if hit and hit[1] > .38:
        if hit[0][0] > .05 and hit[0][3] > 3.68:
            return action(move, ATTACK, y, jump)
        shot = spike(hit, state["rally_speed_mult"], state["opponents"], wx, wy)
        return action(move, ATTACK, y, jump, **shot)
    if t > .08 or not p["on_ground"]:
        return action(move, ATTACK, y, jump)
    return None


class PlayerBot:
    def __init__(self, name, config):
        self.name = name
        self.paired = False

    def decide(self, state):
        p, q, b = state["self"], state["teammate"], state["ball"]
        wx, wy = state["wind"]["x"], state["wind"]["y"]
        msg = state["teammate_msg"]
        intent, call_y = msg & 7, (msg >> 3) / 4
        if state["step"] == 1:
            self.paired = intent == PAIR
        path = forecast(b, wx, wy)
        end_t, ex, ey = path[-1][:3]
        _, x, y = descending(path, 1.25)[:3]
        high_t, hx, hy, hz = descending(path, 3.76)[:4]
        low = low_side(p, q)
        home_y = 2. if low else 6.
        prev = b["last_touch_team"]
        own = prev == 0
        count = b["touches_on_side"] if own else 0
        toss = prev == -1 and state["is_serving_team"]
        mine = claim(p, x, y) < claim(q, x, y)
        inside = -.02 <= ex <= 8.02 and -.02 <= ey <= 8.02
        plan = None
        if toss:
            active = state["slot"] == state["serving_slot"]
            if not active:
                ty = 2.5 if low else 5.5
                if self.paired:
                    toss_y = descending(path, 2.12)[2]
                    ty = -.84 if toss_y + .68 * wy < 4 else 8.84
                return action(steer(p, 5.09, ty), ATTACK, ty)
        elif own:
            active = (state["can_touch"] and count < 3 and
                      (ex < 8 or (hx < 8.23 and b["x"] < 8.2 and hz > 3.0)) and
                      (not b["last_touch_was_block"] or mine))
        else:
            threat = (prev == 1 and b["x"] > 8 and hx > 8 and hz > 3.1
                      and b["touches_on_side"] < 3 and not b["combo_fire"] and b["vx"] > -7)
            if threat or prev == -1 or (self.paired and not b['combo_fire'] and sideline(path)):
                if self.paired:
                    return guard(p, low, hx, hy, path)
                if threat and hx < 9.6:
                    ty = 2.34 if q["y"] > 4 else 5.66
                    return action(steer(p, 4.43, ty), RECEIVE, 8-ty)
                ty = 3.45 if low else 4.55
                return action(steer(p, 5.35, ty), READY, ty)
            if self.paired and inside:
                active, plan = receive(p, q, path)
            else:
                active = inside and (mine or p["diving"])

        if own and self.paired and state["can_touch"] and count < 3:
            target = descending(path, 1.60)
            if target[1] > 7.95 and (target[2] < -.4 or target[2] > 8.4):
                return line_attack(state, path, target, wx, wy)

        if not active:
            role = READY if state["can_touch"] else CLEAR
            tx, ty = 4.42, home_y
            if not own and inside:
                tx = 4.84
                if not self.paired and intent == PASS and abs(call_y-q["y"]) > 1.35:
                    ty = clamp(call_y, 1.4, 6.6)
                if hypot(tx-x,ty-y) < 2.:
                    ty = 6.4 if y < 4 else 1.6
            if own and (ex < 8 or hx < 8.23) and count < 3:
                tx = 5.05 if hx < 4 else 3.35
                if self.paired:
                    tx, ty = 5.09, -.84 if low else 8.84
            if not own and not inside and ex < 8 and end_t < .55:
                tx, ty = p["x"] + (p["x"] - x), p["y"] + (p["y"] - y)
            return action(steer(p, tx, ty), role, ty)

        if own and not b["last_touch_was_block"] and (count >= 2 or
                (hx >= 5.1 and hz > 3 and hypot(hx-p["x"],hy-p["y"]) < high_t*5.8+1.2)):
            play = attack(state, path, wx, wy)
            if play:
                return play

        _, move, dive, jump = plan or save(p, path)
        if dive:
            return action(move, DIVE, y, action="dive")
        target_y = 5.3 if low else 2.7
        hit = contact(p, move, jump, path)
        if hit:
            remaining = state["max_steps"] - state["step"]
            if count >= 2 or remaining < 30:
                tx, target_y, tz = 13., 4., .26
            elif count == 0 and remaining > 63:
                tx, tz = 1.55, 2.01
                if self.paired:
                    tx, target_y = 4.23, 4.0
            else:
                tx, tz = 7.25, 3.72
            fields, _ = set_ball(hit[0], tx, target_y, tz, wx, wy)
            if fields:
                return action(move, PASS, target_y, jump, **fields)
        return action(move, PASS, target_y, jump, action="set", aim_z=9., aim_x=7.18-x, aim_y=target_y-y)
