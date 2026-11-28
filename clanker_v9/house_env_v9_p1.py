"""
house_env_v9_p1.py -- PHASE 1 (navigation), v9 mecanum.

Same 8 m x 8 m four-room house and lap task as house_env_v6f.py, on the
v9 robot (corrected size, real strafing -- see clanker_core_v9.py).

ONE NEW CURRICULUM AXIS: DOOR WIDTH. v6f/v7f only ever used 1.2 m doors,
then Phase 3 suddenly asked the robot to fit through a 0.457 m gap. That
jump is where precision was never learned. Here, once the full lap is
learned, the doors narrow 1.20 -> 0.95 -> 0.80 -> 0.70 -> 0.62 m (the
robot is 0.388 m wide, so 0.62 m leaves 11.6 cm per side). One change per
stage, as in every curriculum since v6f.

  stage  task      door    collision budget
    1    1 room    1.20    3
    2    2 rooms   1.20    3
    3    3 rooms   1.20    3
    4    full lap  1.20    3
    5    full lap  0.95    3
    6    full lap  0.80    3
    7    full lap  0.70    3
    8    full lap  0.62    3
    9    full lap  0.62    1     <- MAX_STAGE
   10    full lap  0.62    0, 70 % of the time   <- CHALLENGE

One box per room (as v6f), now kept clear of the doorways so a narrow
door can't be blocked.
"""

import math

import numpy as np
import pybullet as p

from clanker_core_v9 import (ClankerBaseEnvV9, ROBOT_BOUND_RADIUS_M, SPAWN_POS_NOISE,
                             SPAWN_YAW_NOISE)

HOUSE_HALF_SIZE = 4.0
WALL_THICKNESS = 0.05
WALL_HEIGHT = 0.3
DOOR_CENTERS = (-3.0, -1.0, 1.0, 3.0)

ROOM_WAYPOINTS = [(-2.0, -2.0), (2.0, -2.0), (2.0, 2.0), (-2.0, 2.0)]   # A B C D
ROOM_BOUNDS = [(-3.5, -0.8, -3.5, -0.8), (0.8, 3.5, -3.5, -0.8),
               (0.8, 3.5, 0.8, 3.5), (-3.5, -0.8, 0.8, 3.5)]
CAPTURE_RADIUS = 0.40

OBSTACLE_MIN_HALF_SIZE = 0.10
OBSTACLE_MAX_HALF_SIZE = 0.22
OBSTACLE_HEIGHT = 0.25
OBSTACLE_MIN_DIST_FROM_WAYPOINT = 0.7
DOOR_KEEPOUT_M = 0.75          # obstacle edge to door center, minimum


def _stage(rooms, door, budget, step_frac=1.0):
    return dict(rooms=rooms, door=door, budget=budget, step_frac=step_frac)


CURRICULUM_P1 = {
    1: _stage(1, 1.20, 3),
    2: _stage(2, 1.20, 3),
    3: _stage(3, 1.20, 3),
    4: _stage(4, 1.20, 3),
    5: _stage(4, 0.95, 3),
    6: _stage(4, 0.80, 3),
    7: _stage(4, 0.70, 3),
    8: _stage(4, 0.62, 3),
    9: _stage(4, 0.62, 1),
    10: _stage(4, 0.62, 0, 0.70),
}


def door_points():
    """World (x, y) of every door center: the four inner walls each have two."""
    pts = []
    for c in (-3.0, -1.0):
        pts += [(0.0, c), (c, 0.0)]
    for c in (1.0, 3.0):
        pts += [(0.0, c), (c, 0.0)]
    return pts


class HouseEnvP1(ClankerBaseEnvV9):
    CURRICULUM = CURRICULUM_P1
    MAX_STAGE = 9
    CHALLENGE_STAGE = 10
    PHASE = 1

    # ------------------------------------------------------------------
    def door_width(self):
        return self.stage_cfg["door"]

    def _world_signature(self):
        return ("p1", round(self.door_width(), 4))

    def _build_world(self):
        h = HOUSE_HALF_SIZE
        self.wall_segments = []
        for a, b in [((-h, -h), (h, -h)), ((-h, h), (h, h)), ((-h, -h), (-h, h)), ((h, -h), (h, h))]:
            self._wall(a, b)
        d = self.door_width() / 2.0
        for axis, lo, hi, doors in [("x", -h, 0.0, (-3.0, -1.0)), ("x", 0.0, h, (1.0, 3.0)),
                                    ("y", -h, 0.0, (-3.0, -1.0)), ("y", 0.0, h, (1.0, 3.0))]:
            prev = lo
            for c in doors:
                if c - d > prev:
                    self._axis_wall(axis, prev, c - d)
                self._door_marker(axis, c, d)
                prev = c + d
            if hi > prev:
                self._axis_wall(axis, prev, hi)

    def _wall(self, a, b):
        self.add_wall(a, b, WALL_THICKNESS, WALL_HEIGHT)
        self.wall_segments.append((a, b))

    def _axis_wall(self, axis, s, e):
        if axis == "x":      # wall along x = 0, spanning y in [s, e]
            self._wall((0.0, s), (0.0, e))
        else:                # wall along y = 0, spanning x in [s, e]
            self._wall((s, 0.0), (e, 0.0))

    def _door_marker(self, axis, c, half):
        he = [0.35, half * 0.9, 0.005] if axis == "x" else [half * 0.9, 0.35, 0.005]
        pos = [0.0, c, 0.006] if axis == "x" else [c, 0.0, 0.006]
        vis = self.p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=[1.0, 0.85, 0.0, 1])
        self.p.createMultiBody(baseMass=0, baseVisualShapeIndex=vis, basePosition=pos)

    # ------------------------------------------------------------------
    def _pick_spawn_pose(self):
        x, y = ROOM_WAYPOINTS[0]
        nx, ny = ROOM_WAYPOINTS[1]
        yaw = math.atan2(ny - y, nx - x)
        if self.domain_randomization:
            rng = self.np_random
            x += float(rng.uniform(-SPAWN_POS_NOISE, SPAWN_POS_NOISE))
            y += float(rng.uniform(-SPAWN_POS_NOISE, SPAWN_POS_NOISE))
            yaw += float(rng.uniform(-SPAWN_YAW_NOISE, SPAWN_YAW_NOISE))
        self._spawn_xy = (x, y)
        return x, y, yaw

    def _layout_episode(self):
        self.route = [(wx, wy, CAPTURE_RADIUS, "room") for wx, wy in
                      ROOM_WAYPOINTS[1:] + ROOM_WAYPOINTS[:1]]
        self.required_waypoints = self.stage_cfg["rooms"]
        self.clear_obstacles()
        self.obstacle_rects = []
        self._place_obstacles()

    def _place_obstacles(self):
        rng = self.np_random
        doors = door_points()
        for (x0, x1, y0, y1), (wx, wy) in zip(ROOM_BOUNDS, ROOM_WAYPOINTS):
            half = float(rng.uniform(OBSTACLE_MIN_HALF_SIZE, OBSTACLE_MAX_HALF_SIZE))
            rad = half * math.sqrt(2.0)
            for _ in range(40):
                x = float(rng.uniform(x0, x1))
                y = float(rng.uniform(y0, y1))
                if math.hypot(x - wx, y - wy) < OBSTACLE_MIN_DIST_FROM_WAYPOINT + rad:
                    continue
                if any(math.hypot(x - dx, y - dy) < DOOR_KEEPOUT_M + rad for dx, dy in doors):
                    continue
                if math.hypot(x - self._spawn_xy[0], y - self._spawn_xy[1]) < ROBOT_BOUND_RADIUS_M + rad + 0.3:
                    continue
                self.make_box(x, y, half, half, OBSTACLE_HEIGHT)
                self.obstacle_rects.append((x, y, half, half, 0.0))
                break

    # ------------------------------------------------------------------
    def planar_obstacles(self):
        prims = [("seg", a, b, WALL_THICKNESS / 2.0) for a, b in self.wall_segments]
        prims += [("rect", (x, y), (hx, hy), yaw) for x, y, hx, hy, yaw in self.obstacle_rects]
        return prims

    def static_planar_obstacles(self):
        """Walls only -- used for the shortest-path reward shaping."""
        return [("seg", a, b, WALL_THICKNESS / 2.0) for a, b in self.wall_segments]

    def world_bounds(self):
        h = HOUSE_HALF_SIZE
        return (-h - 0.1, h + 0.1, -h - 0.1, h + 0.1)

    def overview_camera(self):
        return 0.0, 0.0, 9.0
