"""
house_env_v9_p2.py -- PHASE 2 (obstacle avoidance), v9 mecanum.

Same house as Phase 1 with the doors at Phase 1's final width (0.62 m),
plus house_env_v7f.py's furniture: 0-3 items per room drawn from blocks,
lone thin legs, chairs and tables (4-leg clusters). As in v7f the leg
radius starts thick (easy for the LiDAR) and narrows to real width.

  stage  task      leg thickness   collision budget
    1    1 room    3.0x            3
    2    2 rooms   3.0x            3
    3    3 rooms   3.0x            3
    4    full lap  3.0x            3
    5    full lap  2.0x            3
    6    full lap  1.4x            3
    7    full lap  1.0x (real)     3
    8    full lap  1.0x            1     <- MAX_STAGE
    9    full lap  1.0x            0, 70 % of the time   <- CHALLENGE

Placement fixes carried over from v8f (they were missing in v7f): an
item's size is drawn BEFORE its position so its whole footprint is kept
off waypoints, doorways and the spawn point; an item that can't be placed
is skipped instead of being forced onto a fallback spot.
"""

import math

from house_env_v9_p1 import (HouseEnvP1, ROOM_BOUNDS, ROOM_WAYPOINTS, OBSTACLE_HEIGHT,
                             OBSTACLE_MIN_HALF_SIZE, OBSTACLE_MAX_HALF_SIZE,
                             OBSTACLE_MIN_DIST_FROM_WAYPOINT, door_points)
from clanker_core_v9 import ROBOT_BOUND_RADIUS_M

P2_DOOR_WIDTH = 0.62

N_OBSTACLES_MIN, N_OBSTACLES_MAX = 0, 3
FURNITURE_TYPES = ["block", "thin_leg", "chair", "table"]
FURNITURE_WEIGHTS = [0.35, 0.30, 0.20, 0.15]
ITEM_MIN_SEPARATION = 0.5
DOOR_KEEPOUT_M = 0.75

CHAIR_FOOTPRINT_RANGE = (0.35, 0.45)
CHAIR_LEG_RADIUS_RANGE = (0.018, 0.025)
CHAIR_LEG_HEIGHT_RANGE = (0.42, 0.48)
TABLE_WIDTH_RANGE = (0.55, 0.80)
TABLE_DEPTH_RANGE = (0.40, 0.60)
TABLE_LEG_RADIUS_RANGE = (0.020, 0.030)
TABLE_LEG_HEIGHT_RANGE = (0.68, 0.75)
THIN_LEG_RADIUS_RANGE = (0.015, 0.030)
THIN_LEG_HEIGHT_RANGE = (0.40, 0.75)


def _stage(rooms, leg, budget, step_frac=1.0):
    return dict(rooms=rooms, door=P2_DOOR_WIDTH, leg=leg, budget=budget, step_frac=step_frac)


CURRICULUM_P2 = {
    1: _stage(1, 3.0, 3),
    2: _stage(2, 3.0, 3),
    3: _stage(3, 3.0, 3),
    4: _stage(4, 3.0, 3),
    5: _stage(4, 2.0, 3),
    6: _stage(4, 1.4, 3),
    7: _stage(4, 1.0, 3),
    8: _stage(4, 1.0, 1),
    9: _stage(4, 1.0, 0, 0.70),
}


class HouseEnvP2(HouseEnvP1):
    CURRICULUM = CURRICULUM_P2
    MAX_STAGE = 8
    CHALLENGE_STAGE = 9
    PHASE = 2

    def _sample_item(self, ftype):
        rng = self.np_random
        m = self.stage_cfg["leg"]
        if ftype == "block":
            half = float(rng.uniform(OBSTACLE_MIN_HALF_SIZE, OBSTACLE_MAX_HALF_SIZE))
            return dict(half=half), half * math.sqrt(2.0)
        if ftype == "thin_leg":
            r = float(rng.uniform(*THIN_LEG_RADIUS_RANGE)) * m
            return dict(radius=r, height=float(rng.uniform(*THIN_LEG_HEIGHT_RANGE))), r
        if ftype == "chair":
            fp = float(rng.uniform(*CHAIR_FOOTPRINT_RANGE))
            lr = float(rng.uniform(*CHAIR_LEG_RADIUS_RANGE)) * m
            return (dict(footprint=(fp, fp), leg_radius=lr,
                         leg_height=float(rng.uniform(*CHAIR_LEG_HEIGHT_RANGE))),
                    math.hypot(fp / 2, fp / 2) + lr + 0.03)
        fw = float(rng.uniform(*TABLE_WIDTH_RANGE))
        fd = float(rng.uniform(*TABLE_DEPTH_RANGE))
        lr = float(rng.uniform(*TABLE_LEG_RADIUS_RANGE)) * m
        return (dict(footprint=(fw, fd), leg_radius=lr,
                     leg_height=float(rng.uniform(*TABLE_LEG_HEIGHT_RANGE))),
                math.hypot(fw / 2, fd / 2) + lr + 0.03)

    def _place_obstacles(self):
        rng = self.np_random
        doors = door_points()
        self.obstacle_circles = []
        for (x0, x1, y0, y1), (wx, wy) in zip(ROOM_BOUNDS, ROOM_WAYPOINTS):
            placed = []
            for _ in range(int(rng.integers(N_OBSTACLES_MIN, N_OBSTACLES_MAX + 1))):
                ftype = str(rng.choice(FURNITURE_TYPES, p=FURNITURE_WEIGHTS))
                dims, rad = self._sample_item(ftype)
                for _try in range(60):
                    x = float(rng.uniform(x0, x1))
                    y = float(rng.uniform(y0, y1))
                    if math.hypot(x - wx, y - wy) < OBSTACLE_MIN_DIST_FROM_WAYPOINT + rad:
                        continue
                    if any(math.hypot(x - dx, y - dy) < DOOR_KEEPOUT_M + rad for dx, dy in doors):
                        continue
                    if math.hypot(x - self._spawn_xy[0], y - self._spawn_xy[1]) < \
                            ROBOT_BOUND_RADIUS_M + rad + 0.3:
                        continue
                    if any(math.hypot(x - px, y - py) < max(ITEM_MIN_SEPARATION, rad + pr + 0.05)
                           for px, py, pr in placed):
                        continue
                    placed.append((x, y, rad))
                    self._spawn_item(ftype, x, y, dims)
                    break

    def _spawn_item(self, ftype, cx, cy, dims):
        if ftype == "block":
            h = dims["half"]
            self.make_box(cx, cy, h, h, OBSTACLE_HEIGHT)
            self.obstacle_rects.append((cx, cy, h, h, 0.0))
        elif ftype == "thin_leg":
            self.make_cylinder(cx, cy, dims["radius"], dims["height"])
            self.obstacle_circles.append((cx, cy, dims["radius"]))
        else:
            fw, fd = dims["footprint"]
            rng = self.np_random
            for sx in (-1, 1):
                for sy in (-1, 1):
                    lx = cx + sx * fw / 2 + float(rng.uniform(-0.02, 0.02))
                    ly = cy + sy * fd / 2 + float(rng.uniform(-0.02, 0.02))
                    self.make_cylinder(lx, ly, dims["leg_radius"], dims["leg_height"])
                    self.obstacle_circles.append((lx, ly, dims["leg_radius"]))

    def planar_obstacles(self):
        prims = super().planar_obstacles()
        prims += [("circle", (x, y), r) for x, y, r in getattr(self, "obstacle_circles", [])]
        return prims
