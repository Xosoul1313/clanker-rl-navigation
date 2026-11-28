"""
house_env_v9_p3.py -- PHASE 3 (the real two-room house), v9 mecanum.

The house_env_v8f.py layout and fixes (route along the corridor centre
line, clutter keep-out around the gap, footprint-aware placement, spawns
kept off walls, gap measured from the wall face, strict gap zone, no
circle bonus), on the v9 robot.

What changes vs v8f:
  * the robot is 0.388 m wide (was 0.342). At the real 1.5 ft gap
    (0.457 m) that leaves 3.4 cm per side instead of 5.8 cm, so one more
    gap step is added between 1.75 ft and 1.5 ft;
  * the robot can strafe, so lining up in the corridor no longer needs a
    wide arc;
  * the v8f legacy switches are gone (all v8f fixes are always on).

  stage  route  gap ft  clutter  spawn          budget
    1    entry  3.0     1        anchor         3
    2    full   3.0     1        anchor         3
    3    full   2.5     1        anchor         3
    4    full   2.0     1        anchor         3
    5    full   1.75    1        anchor         3
    6    full   1.625   1        anchor         3   <- new half-step
    7    full   1.5     1        anchor         3   (the real gap)
    8    full   1.5     3        anchor         3
    9    full   1.5     5        anchor         3
   10    full   1.5     8        anchor         3
   11    full   1.5     8        0.75 m disk    3
   12    full   1.5     8        1.5 m disk     3
   13    full   1.5     8        anywhere rm 1  3
   14    full   1.5     8        anywhere       2
   15    full   1.5     8        anywhere       1
   16    full   1.5     8        anywhere       0   <- MAX_STAGE
   17    full   1.5     8        anywhere       0, 70 % time <- CHALLENGE
"""

import math

from clanker_core_v9 import (ClankerBaseEnvV9, ROBOT_BOUND_RADIUS_M, SPAWN_POS_NOISE,
                             SPAWN_YAW_NOISE, point_in_polygon, dist_point_segment,
                             dist_point_rect)

WALL_HEIGHT = 0.3
WALL_THICKNESS = 0.05

# ---- real room geometry (meters), unchanged from house_env_v8.py ----
A = (0.0, 0.0)
B = (3.556, 0.0)
C = (3.556, 4.318)
P = (2.8448, 4.318)
D = (1.143, 4.318)
E = (0.0, 3.175)
ROOM1_POLYGON_M = [A, B, C, P, D, E]
OPENING_Y_MAX = 3.048
F0 = (3.556, 0.0)
F1 = (7.874, 0.0)
F2 = (7.874, 3.937)
F3 = (6.477, 3.937)
F4 = (4.8749, 2.8152)
F5 = (3.556, 3.048)
ROOM2_POLYGON_M = [F0, F1, F2, F3, F4, F5]
COUCH_WALL_X = F1[0]
ROOM1_BBOX = (0.0, 3.556, 0.0, 4.318)
ROOM2_BBOX = (3.556, 7.874, 0.0, 3.937)
WALL_SEGMENTS_M = [
    (A, B), ((3.556, OPENING_Y_MAX), C), (C, P), (P, D), (D, E), (E, A),
    (F0, F1), (F1, F2), (F2, F3), (F3, F4), (F4, F5),
]

ROUND_OBJECT_RADIUS_M = 0.6096
ROUND_OBJECT_HEIGHT_M = 0.45       # PLACEHOLDER (carried over from v8)
ROUND_OBJECT_Y_M = 2.2             # PLACEHOLDER (carried over from v8)
ROOM2_ENTRY_M = (4.3, 1.5)         # PLACEHOLDER (carried over from v8)
ROOM2_GOAL_M = (7.3, 3.4)          # PLACEHOLDER (carried over from v8)
SPAWN_ANCHOR_M = (1.7, 0.5)        # PLACEHOLDER (carried over from v8)
SPAWN_ANCHOR_YAW = math.pi / 2

MOUTH_OFFSET_M = 0.45
EXIT_OFFSET_M = 0.35
WAYPOINT_CAPTURE = {"entry": 0.40, "mouth": 0.20, "pinch": 0.25, "exit": 0.30, "goal": 0.40}
KEEPOUT_PAD_M = 0.10
KEEPOUT_APPROACH_X_M = 0.45
KEEPOUT_APPROACH_Y_M = 0.90
SPAWN_WALL_CLEARANCE = ROBOT_BOUND_RADIUS_M + 0.09
STRICT_GAP_HALF_Y = 0.25
GAP_BONUS = 15.0

FURNITURE_TYPES = ["block", "thin_leg", "chair", "table"]
FURNITURE_WEIGHTS = [0.35, 0.30, 0.20, 0.15]
ITEM_MIN_SEPARATION = 0.5
OBSTACLE_MIN_HALF_SIZE = 0.10
OBSTACLE_MAX_HALF_SIZE = 0.22
OBSTACLE_HEIGHT = 0.25
OBSTACLE_MIN_DIST_FROM_WAYPOINT = 0.7
ROUND_OBJECT_EXCLUSION_M = ROUND_OBJECT_RADIUS_M + 0.3
SPAWN_EXCLUSION_M = 0.6
CHAIR_FOOTPRINT_RANGE = (0.35, 0.45)
CHAIR_LEG_RADIUS_RANGE = (0.018, 0.025)
CHAIR_LEG_HEIGHT_RANGE = (0.42, 0.48)
TABLE_WIDTH_RANGE = (0.55, 0.80)
TABLE_DEPTH_RANGE = (0.40, 0.60)
TABLE_LEG_RADIUS_RANGE = (0.020, 0.030)
TABLE_LEG_HEIGHT_RANGE = (0.68, 0.75)
THIN_LEG_RADIUS_RANGE = (0.015, 0.030)
THIN_LEG_HEIGHT_RANGE = (0.40, 0.75)


def _polygon_area(poly):
    a = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


ROOM1_AREA_M2 = _polygon_area(ROOM1_POLYGON_M)
ROOM2_AREA_M2 = _polygon_area(ROOM2_POLYGON_M)


def min_wall_distance(x, y):
    return min(dist_point_segment(x, y, a, b) for a, b in WALL_SEGMENTS_M)


def _sample_point_in_room(rng, polygon, bbox, exclusions=(), min_sep_pts=(), min_sep=0.0,
                          max_tries=60, reject_fn=None):
    xmin, xmax, ymin, ymax = bbox
    for _ in range(max_tries):
        x = float(rng.uniform(xmin, xmax))
        y = float(rng.uniform(ymin, ymax))
        if not point_in_polygon(x, y, polygon):
            continue
        if any(math.hypot(x - ex, y - ey) < er for ex, ey, er in exclusions):
            continue
        if any(math.hypot(x - px, y - py) < min_sep for px, py in min_sep_pts):
            continue
        if reject_fn is not None and reject_fn(x, y):
            continue
        return x, y
    return None


def _stage(route, gap_ft, objects, spawn_r, budget, step_frac=1.0):
    return dict(route=route, gap_ft=gap_ft, objects=objects, spawn_r=spawn_r,
                budget=budget, step_frac=step_frac)


CURRICULUM_P3 = {
    1: _stage("entry", 3.0, 1, 0.0, 3),
    2: _stage("full", 3.0, 1, 0.0, 3),
    3: _stage("full", 2.5, 1, 0.0, 3),
    4: _stage("full", 2.0, 1, 0.0, 3),
    5: _stage("full", 1.75, 1, 0.0, 3),
    6: _stage("full", 1.625, 1, 0.0, 3),
    7: _stage("full", 1.5, 1, 0.0, 3),
    8: _stage("full", 1.5, 3, 0.0, 3),
    9: _stage("full", 1.5, 5, 0.0, 3),
    10: _stage("full", 1.5, 8, 0.0, 3),
    11: _stage("full", 1.5, 8, 0.75, 3),
    12: _stage("full", 1.5, 8, 1.5, 3),
    13: _stage("full", 1.5, 8, None, 3),
    14: _stage("full", 1.5, 8, None, 2),
    15: _stage("full", 1.5, 8, None, 1),
    16: _stage("full", 1.5, 8, None, 0),
    17: _stage("full", 1.5, 8, None, 0, 0.70),
}


class HouseEnvP3(ClankerBaseEnvV9):
    CURRICULUM = CURRICULUM_P3
    MAX_STAGE = 16
    CHALLENGE_STAGE = 17
    PHASE = 3

    # ------------------------------------------------------------------
    def couch_inner_x(self):
        return COUCH_WALL_X - WALL_THICKNESS / 2.0

    def table_center_x(self):
        return self.couch_inner_x() - self.stage_cfg["gap_ft"] * 0.3048 - ROUND_OBJECT_RADIUS_M

    def corridor_centerline_x(self):
        return (self.round_x + ROUND_OBJECT_RADIUS_M + self.couch_inner_x()) / 2.0

    def _world_signature(self):
        return ("p3",)

    def _build_world(self):
        for a, b in WALL_SEGMENTS_M:
            self.add_wall(a, b, WALL_THICKNESS, WALL_HEIGHT)
        self.round_x = self.table_center_x()

    # ------------------------------------------------------------------
    def _base_spawn(self):
        r = self.stage_cfg["spawn_r"]
        rng = self.np_random
        if r is None:
            pt = _sample_point_in_room(rng, ROOM1_POLYGON_M, ROOM1_BBOX, max_tries=30)
            x, y = pt if pt else SPAWN_ANCHOR_M
            return x, y, float(rng.uniform(-math.pi, math.pi))
        if r == 0.0:
            return SPAWN_ANCHOR_M[0], SPAWN_ANCHOR_M[1], SPAWN_ANCHOR_YAW
        for _ in range(20):
            a = float(rng.uniform(0, 2 * math.pi))
            d = float(rng.uniform(0, r))
            x = SPAWN_ANCHOR_M[0] + d * math.cos(a)
            y = SPAWN_ANCHOR_M[1] + d * math.sin(a)
            if point_in_polygon(x, y, ROOM1_POLYGON_M):
                return x, y, SPAWN_ANCHOR_YAW + float(rng.uniform(-math.pi / 2, math.pi / 2))
        return SPAWN_ANCHOR_M[0], SPAWN_ANCHOR_M[1], SPAWN_ANCHOR_YAW

    def _pick_spawn_pose(self):
        rng = self.np_random
        for _ in range(60):
            x, y, yaw = self._base_spawn()
            if self.domain_randomization:
                x += float(rng.uniform(-SPAWN_POS_NOISE, SPAWN_POS_NOISE))
                y += float(rng.uniform(-SPAWN_POS_NOISE, SPAWN_POS_NOISE))
                yaw += float(rng.uniform(-SPAWN_YAW_NOISE, SPAWN_YAW_NOISE))
            if point_in_polygon(x, y, ROOM1_POLYGON_M) and min_wall_distance(x, y) >= SPAWN_WALL_CLEARANCE:
                self._spawn_xy = (x, y)
                return x, y, yaw
        self._spawn_xy = SPAWN_ANCHOR_M
        return SPAWN_ANCHOR_M[0], SPAWN_ANCHOR_M[1], SPAWN_ANCHOR_YAW

    # ------------------------------------------------------------------
    def _route_points(self):
        if self.stage_cfg["route"] == "entry":
            return [(ROOM2_ENTRY_M[0], ROOM2_ENTRY_M[1], WAYPOINT_CAPTURE["entry"], "entry")]
        ry, r = ROUND_OBJECT_Y_M, ROUND_OBJECT_RADIUS_M
        xc = self.corridor_centerline_x()
        pts = [(ROOM2_ENTRY_M, "entry"), ((xc, ry - r - MOUTH_OFFSET_M), "mouth"),
               ((xc, ry), "pinch"), ((xc, ry + r + EXIT_OFFSET_M), "exit"), (ROOM2_GOAL_M, "goal")]
        return [(x, y, WAYPOINT_CAPTURE[k], k) for (x, y), k in pts]

    def corridor_keepout_rect(self):
        rx, ry, r = self.round_x, ROUND_OBJECT_Y_M, ROUND_OBJECT_RADIUS_M
        return (rx + r - KEEPOUT_APPROACH_X_M, self.couch_inner_x(),
                ry - r - MOUTH_OFFSET_M - KEEPOUT_APPROACH_Y_M, ry + r + EXIT_OFFSET_M + 0.20)

    def _sample_item(self, ftype):
        rng = self.np_random
        if ftype == "block":
            half = float(rng.uniform(OBSTACLE_MIN_HALF_SIZE, OBSTACLE_MAX_HALF_SIZE))
            return dict(half=half), half * math.sqrt(2.0)
        if ftype == "thin_leg":
            r = float(rng.uniform(*THIN_LEG_RADIUS_RANGE))
            return dict(radius=r, height=float(rng.uniform(*THIN_LEG_HEIGHT_RANGE))), r
        if ftype == "chair":
            fp = float(rng.uniform(*CHAIR_FOOTPRINT_RANGE))
            lr = float(rng.uniform(*CHAIR_LEG_RADIUS_RANGE))
            return (dict(footprint=(fp, fp), leg_radius=lr,
                         leg_height=float(rng.uniform(*CHAIR_LEG_HEIGHT_RANGE))),
                    math.hypot(fp / 2, fp / 2) + lr + 0.03)
        fw = float(rng.uniform(*TABLE_WIDTH_RANGE))
        fd = float(rng.uniform(*TABLE_DEPTH_RANGE))
        lr = float(rng.uniform(*TABLE_LEG_RADIUS_RANGE))
        return (dict(footprint=(fw, fd), leg_radius=lr,
                     leg_height=float(rng.uniform(*TABLE_LEG_HEIGHT_RANGE))),
                math.hypot(fw / 2, fd / 2) + lr + 0.03)

    def _layout_episode(self):
        rng = self.np_random
        self.clear_obstacles()
        self.obstacle_rects, self.obstacle_circles = [], []
        self.round_x = self.table_center_x()
        rx, ry, r = self.round_x, ROUND_OBJECT_Y_M, ROUND_OBJECT_RADIUS_M
        self.round_object_id = self.make_cylinder(rx, ry, r, ROUND_OBJECT_HEIGHT_M,
                                                  color=(0.75, 0.55, 0.15, 1))
        self.obstacle_circles.append((rx, ry, r))
        self.gap_zone = (rx + r, self.couch_inner_x(), ry - STRICT_GAP_HALF_Y, ry + STRICT_GAP_HALF_Y)
        self.route = self._route_points()
        self.required_waypoints = len(self.route)

        keepout = self.corridor_keepout_rect()
        room1_frac = ROOM1_AREA_M2 / (ROOM1_AREA_M2 + ROOM2_AREA_M2)
        placed = []
        for _ in range(self.stage_cfg["objects"]):
            ftype = str(rng.choice(FURNITURE_TYPES, p=FURNITURE_WEIGHTS))
            dims, rad = self._sample_item(ftype)
            in1 = bool(rng.uniform() < room1_frac)
            excl = ([(x, y, OBSTACLE_MIN_DIST_FROM_WAYPOINT + rad) for x, y, _, _ in self.route]
                    + [(rx, ry, ROUND_OBJECT_EXCLUSION_M + rad)]
                    + [(self._spawn_xy[0], self._spawn_xy[1], SPAWN_EXCLUSION_M + rad)])
            pt = _sample_point_in_room(
                rng, ROOM1_POLYGON_M if in1 else ROOM2_POLYGON_M, ROOM1_BBOX if in1 else ROOM2_BBOX,
                exclusions=excl, min_sep_pts=placed, min_sep=ITEM_MIN_SEPARATION,
                reject_fn=lambda x, y, _r=rad: dist_point_rect(x, y, keepout) < _r + KEEPOUT_PAD_M)
            if pt is None:
                continue
            placed.append(pt)
            self._spawn_item(ftype, pt[0], pt[1], dims)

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

    # ------------------------------------------------------------------
    def _on_reset(self):
        self.gap_used = False

    def _extra_step(self, pos):
        bonus = 0.0
        if not self.gap_used:
            x0, x1, y0, y1 = self.gap_zone
            if x0 <= pos[0] <= x1 and y0 <= pos[1] <= y1:
                self.gap_used = True
                bonus = GAP_BONUS
        return bonus, (self.stage_cfg["route"] == "entry" or self.gap_used)

    def _extra_info(self):
        return {"gap_used": self.gap_used}

    # ------------------------------------------------------------------
    def planar_obstacles(self):
        prims = [("seg", a, b, WALL_THICKNESS / 2.0) for a, b in WALL_SEGMENTS_M]
        prims += [("rect", (x, y), (hx, hy), yaw) for x, y, hx, hy, yaw in self.obstacle_rects]
        prims += [("circle", (x, y), r) for x, y, r in self.obstacle_circles]
        return prims

    def static_planar_obstacles(self):
        """Walls + the round table -- used for the shortest-path reward shaping."""
        return ([("seg", a, b, WALL_THICKNESS / 2.0) for a, b in WALL_SEGMENTS_M]
                + [("circle", (self.round_x, ROUND_OBJECT_Y_M), ROUND_OBJECT_RADIUS_M)])

    def _geo_key(self):
        return (self._world_key, round(self.round_x, 4))

    def world_bounds(self):
        return (-0.2, 8.1, -0.2, 4.5)

    def overview_camera(self):
        return 3.95, 2.15, 7.0
