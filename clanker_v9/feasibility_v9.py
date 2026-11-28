"""
feasibility_v9.py -- can each curriculum stage actually be passed?

A scripted (non-learned) mecanum driver plans a path on a grid built from
the env's own geometry, then follows it through env.step() with all the
randomization on (drive lag, wheel mismatch, strafe slip, mass). It keeps
its heading fixed and strafes, which a mecanum robot can do and the old
sim could not. It uses the TRUE pose (perfect localization), so a pass
here means "physically passable within the budget", not "easy to learn".

    python feasibility_v9.py --phase 3 --stages 6 7 13 16 --episodes 8
    python feasibility_v9.py --phase 1 --stages 8 9 --episodes 8
    python feasibility_v9.py --phase 3 --stages 7 --episodes 4 --drive rollers

Prints pass / solve / mean collisions per stage. A stage where this
driver cannot pass is a layout problem to fix before training on it.
"""

import argparse
import heapq
import math
import multiprocessing as mp
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np

import clanker_core_v9 as C

RES = 0.02                      # grid resolution (m)
PLAN_MARGIN = 0.015             # extra clearance the path must keep (m)
SOFT_MARGINS = ((0.06, 4.0), (0.15, 1.5), (0.30, 0.5))   # (margin m, cost) -> prefer the middle
SPEED_OPEN, SPEED_TIGHT = 0.30, 0.12                     # m/s
LOOKAHEAD = 0.20
YAW_LOCK = 0.0                  # heading held while driving (robot faces +x)


def env_class(phase):
    if phase == 1:
        from house_env_v9_p1 import HouseEnvP1
        return HouseEnvP1
    if phase == 2:
        from house_env_v9_p2 import HouseEnvP2
        return HouseEnvP2
    from house_env_v9_p3 import HouseEnvP3
    return HouseEnvP3


# ---------------------------------------------------------------------
# Occupancy grid
# ---------------------------------------------------------------------
class Grid:
    def __init__(self, bounds, prims):
        self.x0, x1, self.y0, y1 = bounds
        self.nx = int(math.ceil((x1 - self.x0) / RES)) + 1
        self.ny = int(math.ceil((y1 - self.y0) / RES)) + 1
        xs = self.x0 + RES * np.arange(self.nx)
        ys = self.y0 + RES * np.arange(self.ny)
        self.X, self.Y = np.meshgrid(xs, ys, indexing="ij")
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        for pr in prims:
            occ |= self._raster(pr)
        self.occ = occ

    def _raster(self, pr):
        X, Y = self.X, self.Y
        if pr[0] == "circle":
            (cx, cy), r = pr[1], pr[2]
            return (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
        if pr[0] == "rect":
            (cx, cy), (hx, hy), yaw = pr[1], pr[2], pr[3]
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = X - cx, Y - cy
            return (np.abs(dx * c + dy * s) <= hx) & (np.abs(-dx * s + dy * c) <= hy)
        (ax, ay), (bx, by), ht = pr[1], pr[2], pr[3]
        vx, vy = bx - ax, by - ay
        L2 = vx * vx + vy * vy + 1e-12
        t = np.clip(((X - ax) * vx + (Y - ay) * vy) / L2, 0.0, 1.0)
        return (X - (ax + t * vx)) ** 2 + (Y - (ay + t * vy)) ** 2 <= ht * ht

    def dilate(self, hx, hy):
        """Cells where a robot-sized rectangle (half extents hx, hy, axis-aligned)
        would overlap an obstacle."""
        kx, ky = int(math.ceil(hx / RES)), int(math.ceil(hy / RES))
        out = self.occ.astype(np.int32)
        for axis, k in ((0, kx), (1, ky)):
            cs = np.cumsum(np.pad(out, [(k + 1, k) if a == axis else (0, 0) for a in (0, 1)]), axis=axis)
            hi = np.take(cs, np.arange(2 * k + 1, cs.shape[axis]), axis=axis)
            lo = np.take(cs, np.arange(0, cs.shape[axis] - 2 * k - 1), axis=axis)
            out = (hi - lo > 0).astype(np.int32)
        return out.astype(bool)

    def cell(self, x, y):
        return (int(round((x - self.x0) / RES)), int(round((y - self.y0) / RES)))

    def xy(self, c):
        return self.x0 + c[0] * RES, self.y0 + c[1] * RES


def astar(blocked, cost, start, goal):
    nx, ny = blocked.shape
    moves = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
    g = {start: 0.0}
    prev = {}
    h = lambda c: math.hypot(c[0] - goal[0], c[1] - goal[1])
    pq = [(h(start), start)]
    while pq:
        _, c = heapq.heappop(pq)
        if c == goal:
            path = [c]
            while c in prev:
                c = prev[c]
                path.append(c)
            return path[::-1]
        for dx, dy, w in moves:
            n = (c[0] + dx, c[1] + dy)
            if not (0 <= n[0] < nx and 0 <= n[1] < ny) or blocked[n]:
                continue
            ng = g[c] + w * (1.0 + cost[n])
            if ng < g.get(n, 1e18):
                g[n] = ng
                prev[n] = c
                heapq.heappush(pq, (ng + h(n), n))
    return None


def nearest_free(blocked, c, max_r=12):
    if not blocked[c]:
        return c
    for r in range(1, max_r + 1):
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                n = (c[0] + dx, c[1] + dy)
                if 0 <= n[0] < blocked.shape[0] and 0 <= n[1] < blocked.shape[1] and not blocked[n]:
                    return n
    return c


# ---------------------------------------------------------------------
def run_episode(phase, stage, seed, drive):
    env = env_class(phase)(stage=stage, obs_noise=False, drive=drive)
    env.reset(seed=seed)
    grid = Grid(env.world_bounds(), env.planar_obstacles())
    hx, hy = C.ROBOT_HALF_LENGTH_M, C.ROBOT_HALF_WIDTH_M
    blocked = grid.dilate(hx + PLAN_MARGIN, hy + PLAN_MARGIN)
    cost = np.zeros(blocked.shape)
    tight = grid.dilate(hx + SOFT_MARGINS[0][0], hy + SOFT_MARGINS[0][0])
    for m, w in SOFT_MARGINS:
        cost += w * grid.dilate(hx + m, hy + m)

    x, y, yaw = env.true_pose()
    cur = grid.cell(x, y)
    blocked[cur] = False
    legs = []                                   # one path per waypoint, followed in order
    for wx, wy, _, _ in env.route[:env.required_waypoints]:
        goal = nearest_free(blocked, grid.cell(wx, wy))
        leg = astar(blocked, cost, cur, goal)
        if leg is None:
            env.close()
            return dict(plannable=False, solved=False, collisions=0, passed=False)
        legs.append(np.array([grid.xy(c) for c in leg]))
        cur = goal
    leg_i = -1

    budget = env.stage_cfg["budget"]
    info = {"stage_solved": False, "collisions": 0}
    k = 0
    done = False
    while not done:
        x, y, yaw = env.true_pose()
        dyaw = math.atan2(math.sin(YAW_LOCK - yaw), math.cos(YAW_LOCK - yaw))
        w_cmd = float(np.clip(2.5 * dyaw, -C.W_MAX, C.W_MAX))
        if abs(dyaw) > 0.35:                       # line up first (rotate in place)
            vx_w = vy_w = 0.0
        else:
            if env.rooms_cleared != leg_i:         # waypoint reached -> next leg
                leg_i = min(env.rooms_cleared, len(legs) - 1)
                pts, k = legs[leg_i], 0
            d = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
            k = k + int(np.argmin(d[k:k + 60]))
            j = k
            while j < len(pts) - 1 and math.hypot(pts[j, 0] - x, pts[j, 1] - y) < LOOKAHEAD:
                j += 1
            tx, ty = pts[j]
            dist = math.hypot(tx - x, ty - y)
            c = grid.cell(x, y)
            in_tight = (0 <= c[0] < tight.shape[0] and 0 <= c[1] < tight.shape[1] and tight[c])
            v = min(SPEED_TIGHT if in_tight else SPEED_OPEN, 2.0 * dist)
            vx_w, vy_w = (v * (tx - x) / dist, v * (ty - y) / dist) if dist > 1e-6 else (0.0, 0.0)
        cy_, sy_ = math.cos(yaw), math.sin(yaw)
        vx_b = vx_w * cy_ + vy_w * sy_
        vy_b = -vx_w * sy_ + vy_w * cy_
        a = np.array([w_cmd / C.W_MAX, vx_b / C.V_MAX, vy_b / C.V_MAX], dtype=np.float32)
        _, _, te, tr, info = env.step(np.clip(a, -1, 1))
        done = te or tr
    env.close()
    return dict(plannable=True, solved=bool(info["stage_solved"]), collisions=int(info["collisions"]),
                passed=bool(info["stage_solved"]) and int(info["collisions"]) <= budget)


def _job(args):
    return args, run_episode(*args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--stages", type=int, nargs="+", default=None)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    ap.add_argument("--drive", choices=("twist", "rollers"), default="twist")
    a = ap.parse_args()
    Env = env_class(a.phase)
    stages = a.stages or list(Env.CURRICULUM)
    jobs = [(a.phase, s, 1000 + e, a.drive) for s in stages for e in range(a.episodes)]
    res = {}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for (ph, s, sd, dr), r in pool.imap_unordered(_job, jobs):
            res.setdefault(s, []).append(r)
    print(f"\nscripted mecanum driver, phase {a.phase}, drive={a.drive}, randomization ON")
    for s in stages:
        rs = res[s]
        n = len(rs)
        print(f"stage {s:2d} (budget {Env.CURRICULUM[s]['budget']}): pass {sum(r['passed'] for r in rs)}/{n}  "
              f"solve {sum(r['solved'] for r in rs)}/{n}  mean coll "
              f"{np.mean([r['collisions'] for r in rs]):.2f}  unplannable "
              f"{sum(not r['plannable'] for r in rs)}")


if __name__ == "__main__":
    main()
