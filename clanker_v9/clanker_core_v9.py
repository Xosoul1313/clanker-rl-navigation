"""
clanker_core_v9.py -- shared robot, drivetrain, sensors and reward for the
v9 (mecanum) Phase 1 / 2 / 3 environments.

WHY THIS FILE EXISTS (what was wrong in v6f -> v7f -> v8f, measured):

  1. THE SIM ROBOT COULD NOT STRAFE. Every earlier env drove four plain
     cylinder wheels with near-zero sideways friction. In the sim:
       pure strafe command (0,0,1)      -> 0.008 m/s sideways (nothing)
       forward + strafe (0,1,1)         -> 0.03 m/s forward (almost stops)
       straight forward (0,1,0)         -> 4-7 cm/s sideways sliding
     So the policy learned a skid-steer robot that slides sideways like
     it's on ice, and learned that vy is useless. The real robot strafes.

  2. THE ROBOT WAS THE WRONG SIZE. New measurements (2026-11-25):
     wheelbase 0.145 m (was 0.178), track width 0.358 m (was 0.311).
     The robot is ~4.6 cm wider than the sim thought.

  3. The action -> motion mapping differed between phases (v6f divided
     by a fixed lxy+2, v7f/v8f by the per-command peak), so the same
     action meant a different speed in Phase 1 than in Phases 2-3.

WHAT v9 DOES INSTEAD -- a drive model that matches the real control path:

  The real robot never sends wheel speeds. robot_main_mecanum.py scales
  the policy action to a BODY velocity (omega rad/s, vx m/s, vy m/s) and
  the Mega does the mecanum mixing + per-wheel PID itself. So v9 models
  exactly that chain, once, for every phase:

    action (omega, vx, vy) in [-1, 1]
      -> 1-step latency (unchanged sim2real #4)
      -> scale: omega * W_MAX, vx * V_MAX, vy * V_MAX     (physical units)
      -> mecanum inverse kinematics with the MEASURED geometry
      -> desaturate: if any wheel would exceed its max surface speed,
         scale all four down together (direction preserved)
      -> per-wheel first-order motor lag (randomized time constant)
      -> per-wheel surface-speed mismatch (wheel radius / calibration)
      -> forward kinematics -> body twist, times per-axis efficiency
         (mecanum strafing slips more than driving forward)
      -> a force/torque controller makes the chassis track that twist,
         limited by floor traction. Walls and furniture still stop the
         robot physically, because it is pushed by forces, not teleported.

  The wheels are frictionless supports in the physics (they still spin,
  for the GUI). The 45-degree rollers are drawn on the wheels (visual
  only) -- simulating each roller as its own joint is slow and jittery
  in PyBullet; see README_v9.md for the comparison.

  Velocity observations (obs[0..2]) are what the Mega's encoders report
  -- forward kinematics of the WHEEL speeds, before slip -- not the true
  chassis motion. That is what the real robot's odometry sees too.

UNCHANGED CONTRACTS: 3-dim action (omega, vx, vy) in [-1, 1], 16-dim
observation in the same order, 20 Hz control (12 x 1/240 s substeps),
8-sector LiDAR from 176 rays, observation noise, 1-step action latency.
"""

import math
import os

import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils import bullet_client
import gymnasium as gym
from gymnasium import spaces

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# =======================================================================
# ROBOT GEOMETRY + ACTION SCALING -- single source of truth is
# mecanum_command_v9.py (numpy only, shared with the robot). Change the
# numbers there, then run make_robot_urdf_v9.py.
# =======================================================================
from mecanum_command_v9 import (WHEEL_RADIUS_M, WHEEL_WIDTH_M, WHEELBASE_M, TRACK_WIDTH_M,
                                CHASSIS_LENGTH_M, CHASSIS_WIDTH_M, HALF_WHEELBASE_M,
                                HALF_TRACK_WIDTH_M, LXY_M, MAX_WHEEL_RAD_S, V_WHEEL_MAX,
                                V_MAX, W_MAX, WHEELS, body_to_wheels, wheels_to_body,
                                action_to_body_command)

WHEEL_AXLE_Z_M = -0.01         # axle height relative to base_link origin

# Footprint (union of plate and wheels), used for spawn/keep-out geometry.
ROBOT_HALF_WIDTH_M = max(CHASSIS_WIDTH_M / 2.0, HALF_TRACK_WIDTH_M + WHEEL_WIDTH_M / 2.0)
ROBOT_HALF_LENGTH_M = max(CHASSIS_LENGTH_M / 2.0, HALF_WHEELBASE_M + WHEEL_RADIUS_M)
ROBOT_BOUND_RADIUS_M = max(
    math.hypot(CHASSIS_LENGTH_M / 2.0, CHASSIS_WIDTH_M / 2.0),
    math.hypot(HALF_WHEELBASE_M + WHEEL_RADIUS_M, HALF_TRACK_WIDTH_M + WHEEL_WIDTH_M / 2.0))
ROBOT_SPAWN_Z_M = WHEEL_RADIUS_M - WHEEL_AXLE_Z_M + 0.004   # wheels ~4 mm above floor

ROBOT_URDF = os.path.join(THIS_DIR, "robot_v9.urdf")                  # drive="twist"
ROBOT_URDF_ROLLERS = os.path.join(THIS_DIR, "robot_v9_rollers.urdf")  # drive="rollers"

# =======================================================================
# DRIVE MODEL -- the real command path (see header)
# =======================================================================
# Action scaling: V_MAX (0.52 m/s) and W_MAX (2.07 rad/s) come from
# mecanum_command_v9.py; robot_main must use action_to_body_command().

# Per-episode randomization (nominal value used when domain_randomization=False)
MOTOR_TAU_RANGE = (0.06, 0.15);   MOTOR_TAU_NOM = 0.10   # s, wheel speed lag
WHEEL_SCALE_RANGE = (0.97, 1.03)                         # per-wheel surface-speed mismatch
EFF_X_RANGE = (0.95, 1.00);       EFF_X_NOM = 1.00       # forward efficiency
EFF_Y_RANGE = (0.75, 0.95);       EFF_Y_NOM = 0.85       # strafe efficiency (roller slip)
EFF_W_RANGE = (0.88, 1.00);       EFF_W_NOM = 0.95       # rotation efficiency
TRACTION_MU_RANGE = (0.5, 0.9);   TRACTION_MU_NOM = 0.7  # max planar force = mu*m*g
MASS_RANGE_KG = (7.5, 11.0);      MASS_NOM_KG = 8.0      # unchanged from v6f-v8f
TRACK_TAU_S = 0.02            # chassis velocity-tracking time constant (fast inner loop)

# drive="rollers" only (physical sphere rollers, ~2.5x slower to simulate)
ROLLER_MOTOR_FORCE_RANGE = (2.5, 5.0);  ROLLER_MOTOR_FORCE_NOM = 4.0   # N*m per wheel
ROLLER_FRICTION_RANGE = (0.6, 1.0);     ROLLER_FRICTION_NOM = 0.8
DRIVE_MODELS = ("twist", "rollers")

# =======================================================================
# SIM RATE + SENSORS -- unchanged contracts
# =======================================================================
PHYSICS_HZ = 240.0
CONTROL_SUBSTEPS = 12                     # 20 Hz decisions (robot_main CONTROL_HZ = 20)
SUB_DT = 1.0 / PHYSICS_HZ
CONTROL_DT = CONTROL_SUBSTEPS * SUB_DT

PLATFORM_THICKNESS = 0.015
LIDAR_HEIGHT_ABOVE_PLATFORM = 0.0508
CAM_FOV_VERTICAL = 54.0
CAM_FOV_HORIZONTAL = 69.0

N_SECTORS = 8
DENSE_RAYS = 176                # same in all three phases now (v6f used 64)
LIDAR_MAX_RANGE = 3.0
LIDAR_NOISE_STD = 0.02
LIDAR_DROPOUT_P = 0.02

VEL_NOISE_STD = 0.02
YAWRATE_NOISE_STD = 0.02
HEADING_NOISE_STD = 0.03
DIST_NOISE_STD = 0.03

SPAWN_POS_NOISE = 0.15
SPAWN_YAW_NOISE = 0.20

# =======================================================================
# REWARD -- v4..v8 terms; V9 changes are marked
# =======================================================================
PROGRESS_WEIGHT = 5.0          # V9: was 2.5. Safe to raise now that progress
                               # follows the shortest path (no wall traps).
HEADING_WEIGHT = 0.05
FORWARD_VELOCITY_BONUS = 0.01
# V9: smoothness 0.05 -> 0.01 and the turn-flip penalty removed. Both were
# charged on the SAMPLED (noisy) action, so exploration noise alone cost
# reward -- and the cheapest way to hide noise is to pin the mean at +-1,
# where the clip swallows it (and a turn pinned one way never "flips").
# Measured: with them, a Phase-1 policy collapsed to a constant full spin
# + full backward + full strafe (all three outputs at +-0.99). They paid
# for exactly the bang-bang control we're trying to remove.
SMOOTHNESS_WEIGHT = 0.01
TURN_FLIP_PENALTY = 0.0
CLEARANCE_MARGIN = 0.35
CLEARANCE_WEIGHT = 0.05
TIME_PENALTY = -0.01
LOITER_RADIUS = 1.0
LOITER_GRACE_STEPS = 150
LOITER_PENALTY = -0.05
WAYPOINT_BONUS = 5.0
SOLVED_BONUS = 50.0
COLLISION_PENALTY_PER_STEP = -1.0
# V9: each NEW contact also costs a one-off penalty. The curriculum gate
# counts contact EVENTS, but the old reward only charged per step in
# contact, so a quick graze (1 step, -1) was cheaper than slowing down to
# line up. This makes the reward agree with what the gate measures.
COLLISION_EVENT_PENALTY = -2.0
COLLISION_STUCK_TRUNCATE_STEPS = 300
# V9: progress and heading shaping follow the SHORTEST PATH around walls
# (and the Phase-3 table), not the straight line. The straight line from
# room A to room B ends in the wall between the two doors, so the old
# progress reward pulled the robot into that wall (a local minimum every
# phase inherited). Reward only -- the observation still carries the
# straight-line distance/heading the real robot's odometry gives.
GEODESIC_SHAPING = True
GEO_RES = 0.05            # m per cell
GEO_INFLATE = 0.10        # walls grown by this much (keeps 0.46 m gaps open on the grid)


class MecanumDriveV9:
    """Body-velocity drive model. One instance per env; reset() per episode."""

    def __init__(self, pb):
        self.p = pb
        self.robot = None
        self.wheel_joints = {}
        self.target_wheels = np.zeros(4)      # commanded surface speeds (m/s)
        self.wheels = np.zeros(4)             # actual (lagged) surface speeds as commanded by PID
        self.set_nominal()

    def set_nominal(self):
        self.tau = MOTOR_TAU_NOM
        self.wheel_scale = np.ones(4)
        self.eff = np.array([EFF_X_NOM, EFF_Y_NOM, EFF_W_NOM])
        self.mu = TRACTION_MU_NOM
        self.mass = MASS_NOM_KG

    def randomize(self, rng):
        self.tau = float(rng.uniform(*MOTOR_TAU_RANGE))
        self.wheel_scale = rng.uniform(*WHEEL_SCALE_RANGE, size=4)
        self.eff = np.array([rng.uniform(*EFF_X_RANGE), rng.uniform(*EFF_Y_RANGE),
                             rng.uniform(*EFF_W_RANGE)])
        self.mu = float(rng.uniform(*TRACTION_MU_RANGE))
        self.mass = float(rng.uniform(*MASS_RANGE_KG))

    def attach(self, robot_id, wheel_joints):
        """Called after loadURDF: sets mass/inertia, makes wheels
        frictionless supports, zeroes the drive state."""
        pb = self.p
        self.robot = robot_id
        self.wheel_joints = wheel_joints
        m0, _, inertia0 = pb.getDynamicsInfo(robot_id, -1)[0:3]
        k = self.mass / m0
        pb.changeDynamics(robot_id, -1, mass=self.mass,
                          localInertiaDiagonal=[i * k for i in inertia0],
                          linearDamping=0.0, angularDamping=0.0)
        self.izz = inertia0[2] * k
        for j in wheel_joints.values():
            pb.changeDynamics(robot_id, j, lateralFriction=0.0, spinningFriction=0.0,
                              rollingFriction=0.0)
        self.target_wheels[:] = 0.0
        self.wheels[:] = 0.0

    def command(self, action):
        w, vx, vy = action_to_body_command(action)
        self.target_wheels = body_to_wheels(vx, vy, w)
        # spin the (frictionless) wheels for the GUI / videos -- once per
        # control step is plenty, and keeps the per-substep loop cheap
        self.p.setJointMotorControlArray(
            self.robot, [self.wheel_joints[n] for n in WHEELS], self.p.VELOCITY_CONTROL,
            targetVelocities=list(self.target_wheels / WHEEL_RADIUS_M), forces=[0.3] * 4)

    def substep(self):
        """Call once before every p.stepSimulation()."""
        pb = self.p
        alpha = SUB_DT / max(self.tau, SUB_DT)
        self.wheels += (self.target_wheels - self.wheels) * alpha
        vx_t, vy_t, w_t = wheels_to_body(self.wheels * self.wheel_scale)
        vx_t *= self.eff[0]
        vy_t *= self.eff[1]
        w_t *= self.eff[2]

        pos, orn = pb.getBasePositionAndOrientation(self.robot)
        lin, ang = pb.getBaseVelocity(self.robot)
        qx, qy, qz, qw = orn
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        c, s = math.cos(yaw), math.sin(yaw)
        vx_b = lin[0] * c + lin[1] * s
        vy_b = -lin[0] * s + lin[1] * c

        fx_b = self.mass * (vx_t - vx_b) / TRACK_TAU_S
        fy_b = self.mass * (vy_t - vy_b) / TRACK_TAU_S
        f_max = self.mu * self.mass * 9.81
        fn = math.hypot(fx_b, fy_b)
        if fn > f_max:
            fx_b *= f_max / fn
            fy_b *= f_max / fn
        tz = self.izz * (w_t - ang[2]) / TRACK_TAU_S
        t_max = f_max * LXY_M
        tz = max(-t_max, min(t_max, tz))

        fx_w = fx_b * c - fy_b * s
        fy_w = fx_b * s + fy_b * c
        pb.applyExternalForce(self.robot, -1, [fx_w, fy_w, 0.0], pos, pb.WORLD_FRAME)
        pb.applyExternalTorque(self.robot, -1, [0.0, 0.0, tz], pb.WORLD_FRAME)

    def encoder_twist(self):
        """What the Mega reports: FK of the wheel speeds it measures (its
        own encoders), before roller slip and chassis contact."""
        vx, vy, w = wheels_to_body(self.wheels)
        return vx, vy, w


class MecanumRollerDriveV9:
    """Same interface as MecanumDriveV9, but the motion comes from PyBullet
    contact physics: each wheel is velocity-controlled (like the Mega's
    per-wheel PID, torque-limited) and 12 sphere rollers on passive 45-deg
    joints touch the floor. Slower, but nothing about strafing is assumed."""

    def __init__(self, pb):
        self.p = pb
        self.robot = None
        self.wheel_joints = {}
        self.target = np.zeros(4)
        self.set_nominal()

    def set_nominal(self):
        self.force = ROLLER_MOTOR_FORCE_NOM
        self.mu = ROLLER_FRICTION_NOM
        self.wheel_scale = np.ones(4)
        self.mass = MASS_NOM_KG

    def randomize(self, rng):
        self.force = float(rng.uniform(*ROLLER_MOTOR_FORCE_RANGE))
        self.mu = float(rng.uniform(*ROLLER_FRICTION_RANGE))
        self.wheel_scale = rng.uniform(*WHEEL_SCALE_RANGE, size=4)
        self.mass = float(rng.uniform(*MASS_RANGE_KG))

    def attach(self, robot_id, wheel_joints):
        pb = self.p
        self.robot = robot_id
        self.wheel_joints = wheel_joints
        m0, _, inertia0 = pb.getDynamicsInfo(robot_id, -1)[0:3]
        k = self.mass / m0
        pb.changeDynamics(robot_id, -1, mass=self.mass,
                          localInertiaDiagonal=[i * k for i in inertia0])
        for j in range(pb.getNumJoints(robot_id)):
            if pb.getJointInfo(robot_id, j)[1].decode("utf-8").startswith("joint_roller_"):
                pb.setJointMotorControl2(robot_id, j, pb.VELOCITY_CONTROL, force=0.0)
                pb.changeDynamics(robot_id, j, lateralFriction=self.mu,
                                  rollingFriction=0.0, spinningFriction=0.0)
        self.target[:] = 0.0
        self.command(np.zeros(3))

    def command(self, action):
        w, vx, vy = action_to_body_command(action)
        self.target = body_to_wheels(vx, vy, w) * self.wheel_scale
        for k, name in enumerate(WHEELS):
            self.p.setJointMotorControl2(self.robot, self.wheel_joints[name], self.p.VELOCITY_CONTROL,
                                         targetVelocity=self.target[k] / WHEEL_RADIUS_M,
                                         force=self.force)

    def substep(self):
        pass

    def encoder_twist(self):
        s = [self.p.getJointState(self.robot, self.wheel_joints[n])[1] * WHEEL_RADIUS_M
             for n in WHEELS]
        return wheels_to_body(s)


def make_drive(pb, drive):
    if drive == "twist":
        return MecanumDriveV9(pb)
    if drive == "rollers":
        return MecanumRollerDriveV9(pb)
    raise ValueError(f"drive must be one of {DRIVE_MODELS}, got {drive!r}")


# =======================================================================
# Geometry helpers shared by the phase envs and the tools
# =======================================================================
def point_in_polygon(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def dist_point_segment(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def dist_point_rect(px, py, rect):
    xmin, xmax, ymin, ymax = rect
    dx = max(xmin - px, 0.0, px - xmax)
    dy = max(ymin - py, 0.0, py - ymax)
    return math.hypot(dx, dy)


def rasterize(prims, bounds, res):
    """Boolean occupancy grid (nx, ny) of 2-D primitives:
    ("seg", a, b, half_thickness) | ("circle", c, r) | ("rect", c, (hx, hy), yaw)."""
    x0, x1, y0, y1 = bounds
    nx, ny = int(math.ceil((x1 - x0) / res)) + 1, int(math.ceil((y1 - y0) / res)) + 1
    X, Y = np.meshgrid(x0 + res * np.arange(nx), y0 + res * np.arange(ny), indexing="ij")
    occ = np.zeros((nx, ny), dtype=bool)
    for pr in prims:
        if pr[0] == "circle":
            (cx, cy), r = pr[1], pr[2]
            occ |= (X - cx) ** 2 + (Y - cy) ** 2 <= r * r
        elif pr[0] == "rect":
            (cx, cy), (hx, hy), yaw = pr[1], pr[2], pr[3]
            c, s_ = math.cos(yaw), math.sin(yaw)
            dx, dy = X - cx, Y - cy
            occ |= (np.abs(dx * c + dy * s_) <= hx) & (np.abs(-dx * s_ + dy * c) <= hy)
        else:
            (ax, ay), (bx, by), ht = pr[1], pr[2], pr[3]
            vx, vy = bx - ax, by - ay
            t = np.clip(((X - ax) * vx + (Y - ay) * vy) / (vx * vx + vy * vy + 1e-12), 0.0, 1.0)
            occ |= (X - (ax + t * vx)) ** 2 + (Y - (ay + t * vy)) ** 2 <= ht * ht
    return occ


def geodesic_field(blocked, goal_cell, res):
    """Shortest-path distance (m) from every free cell to goal_cell, 8-connected."""
    import heapq
    nx, ny = blocked.shape
    dist = np.full((nx, ny), np.inf)
    gx, gy = goal_cell
    gx, gy = min(max(gx, 0), nx - 1), min(max(gy, 0), ny - 1)
    dist[gx, gy] = 0.0
    pq = [(0.0, gx, gy)]
    steps = [(1, 0, res), (-1, 0, res), (0, 1, res), (0, -1, res),
             (1, 1, res * 1.41421356), (1, -1, res * 1.41421356),
             (-1, 1, res * 1.41421356), (-1, -1, res * 1.41421356)]
    while pq:
        d, x, y = heapq.heappop(pq)
        if d > dist[x, y]:
            continue
        for dx, dy, w in steps:
            u, v = x + dx, y + dy
            if 0 <= u < nx and 0 <= v < ny and not blocked[u, v] and d + w < dist[u, v]:
                dist[u, v] = d + w
                heapq.heappush(pq, (d + w, u, v))
    return dist


# =======================================================================
# Base environment
# =======================================================================
class ClankerBaseEnvV9(gym.Env):
    """Robot, drive, sensors, reward and episode bookkeeping. A phase env
    subclasses this and provides the world + curriculum through these
    hooks:

      CURRICULUM (dict stage -> cfg with at least 'budget', 'step_frac'),
      MAX_STAGE, CHALLENGE_STAGE                       (class attributes)
      _build_world()            static geometry, called once per stage change
      _layout_episode()         per-episode obstacles; must set self.route =
                                [(x, y, capture_radius, kind), ...] and
                                self.required_waypoints
      _pick_spawn_pose()        -> (x, y, yaw)
      _extra_step(pos) -> (bonus, solve_ok)   optional phase-specific reward
      planar_obstacles()        2-D primitives for the planning tools
      static_planar_obstacles() walls (+ fixed furniture) for the shortest-path
                                reward shaping; world_bounds() its extent
    """

    metadata = {"render_modes": ["human", None]}
    CURRICULUM = {}
    MAX_STAGE = 1
    CHALLENGE_STAGE = 1

    def __init__(self, render_mode=None, max_steps=4000, stage=1,
                 obs_noise=True, domain_randomization=True, drive="twist"):
        super().__init__()
        self.drive_model = drive
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.obs_noise = obs_noise
        self.domain_randomization = domain_randomization

        mode = p.GUI if render_mode == "human" else p.DIRECT
        self.p = bullet_client.BulletClient(connection_mode=mode)
        self.p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.p.setPhysicsEngineParameter(fixedTimeStep=SUB_DT)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(5 + N_SECTORS + 3,), dtype=np.float32)

        self.drive = make_drive(self.p, drive)
        self.robot_id = None
        self.plane_id = None
        self.wall_ids = []
        self.obstacle_ids = []
        self.top_platform_link_idx = None
        self.route = [(0.0, 0.0, 0.4, "goal")]
        self.required_waypoints = 1
        self.waypoint_idx = 0
        self.rooms_cleared = 0
        self.step_count = 0
        self._world_key = None
        self._geo_cache = {}

        self.stage = None
        self.stage_cfg = None
        self.set_stage(stage)
        self._reset_counters()

    # ------------------------------------------------------------------
    def set_stage(self, stage):
        """Takes effect at the next reset() (the trainer always resets
        after set_stage)."""
        self.stage = int(np.clip(stage, 1, self.CHALLENGE_STAGE))
        self.stage_cfg = self.CURRICULUM[self.stage]

    def _world_signature(self):
        """Static geometry that depends on the stage (e.g. door width).
        The world is rebuilt only when this changes."""
        return None

    def _reset_counters(self):
        self._prev_action = np.zeros(3, dtype=np.float32)
        self._delayed_action = np.zeros(3, dtype=np.float32)
        self._prev_turn = 0.0
        self._consecutive_contact_steps = 0
        self._collision_event_count = 0
        self._was_colliding = False
        self._steps_in_room = 0
        self._room_entry_pos = (0.0, 0.0, 0.0)

    # ------------------------------------------------------------------
    def _rebuild_world_if_needed(self):
        key = self._world_signature()
        if self.plane_id is not None and key == self._world_key:
            return
        pb = self.p
        pb.resetSimulation()
        pb.setGravity(0, 0, -9.81)
        pb.setPhysicsEngineParameter(fixedTimeStep=SUB_DT)
        self.plane_id = pb.loadURDF("plane.urdf")
        self.wall_ids, self.obstacle_ids = [], []
        self.robot_id = None
        self._build_world()
        self._world_key = key

    def add_wall(self, p1, p2, thickness=0.05, height=0.3, color=(0.85, 0.85, 0.8, 1)):
        x1, y1 = p1
        x2, y2 = p2
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 1e-6:
            return
        yaw = math.atan2(y2 - y1, x2 - x1)
        he = [length / 2, thickness / 2, height / 2]
        col = self.p.createCollisionShape(p.GEOM_BOX, halfExtents=he)
        vis = self.p.createVisualShape(p.GEOM_BOX, halfExtents=he, rgbaColor=list(color))
        self.wall_ids.append(self.p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=[(x1 + x2) / 2, (y1 + y2) / 2, height / 2],
            baseOrientation=p.getQuaternionFromEuler([0, 0, yaw])))

    def make_box(self, cx, cy, hx, hy, height, yaw=0.0, color=(0.9, 0.4, 0.05, 1)):
        col = self.p.createCollisionShape(p.GEOM_BOX, halfExtents=[hx, hy, height / 2])
        vis = self.p.createVisualShape(p.GEOM_BOX, halfExtents=[hx, hy, height / 2],
                                       rgbaColor=list(color))
        self.obstacle_ids.append(self.p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=[cx, cy, height / 2],
            baseOrientation=p.getQuaternionFromEuler([0, 0, yaw])))
        return self.obstacle_ids[-1]

    def make_cylinder(self, cx, cy, radius, height, color=(0.55, 0.35, 0.2, 1)):
        col = self.p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
        vis = self.p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height,
                                       rgbaColor=list(color))
        self.obstacle_ids.append(self.p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=col, baseVisualShapeIndex=vis,
            basePosition=[cx, cy, height / 2]))
        return self.obstacle_ids[-1]

    def clear_obstacles(self):
        for b in self.obstacle_ids:
            self.p.removeBody(b)
        self.obstacle_ids = []

    # ------------------------------------------------------------------
    def _load_robot(self, x, y, yaw):
        pb = self.p
        if self.robot_id is not None:
            pb.removeBody(self.robot_id)
        urdf = ROBOT_URDF if self.drive_model == "twist" else ROBOT_URDF_ROLLERS
        if not os.path.exists(urdf):
            raise FileNotFoundError(f"{urdf} not found -- run: python make_robot_urdf_v9.py")
        self.robot_id = pb.loadURDF(urdf, basePosition=[x, y, ROBOT_SPAWN_Z_M],
                                    baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]))
        names = {"joint_wheel_fl": "fl", "joint_wheel_fr": "fr",
                 "joint_wheel_rl": "rl", "joint_wheel_rr": "rr"}
        wheel_joints = {}
        self.top_platform_link_idx = None
        for j in range(pb.getNumJoints(self.robot_id)):
            info = pb.getJointInfo(self.robot_id, j)
            name = info[1].decode("utf-8")
            if name in names:
                wheel_joints[names[name]] = j
                ox, oy = info[14][0], info[14][1]
                if (abs(abs(ox) - HALF_WHEELBASE_M) > 1e-3
                        or abs(abs(oy) - HALF_TRACK_WIDTH_M) > 1e-3):
                    raise RuntimeError(
                        f"{os.path.basename(ROBOT_URDF)}: wheel {name} at ({ox:.4f}, {oy:.4f}) "
                        f"does not match WHEELBASE_M/TRACK_WIDTH_M in mecanum_command_v9.py "
                        f"(+/-{HALF_WHEELBASE_M:.4f}, +/-{HALF_TRACK_WIDTH_M:.4f}). "
                        f"Run make_robot_urdf_v9.py after changing the geometry.")
            elif name == "joint_top_platform":
                self.top_platform_link_idx = j
        missing = set(names.values()) - set(wheel_joints)
        if missing or self.top_platform_link_idx is None:
            raise RuntimeError(f"{ROBOT_URDF}: missing joints {sorted(missing)} / top platform")
        self.drive.attach(self.robot_id, wheel_joints)

    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._rebuild_world_if_needed()
        if self.domain_randomization:
            self.drive.randomize(self.np_random)
        else:
            self.drive.set_nominal()
        x, y, yaw = self._pick_spawn_pose()
        self._load_robot(x, y, yaw)
        self._layout_episode()
        # settle on the floor (wheels start ~4 mm up)
        for _ in range(10):
            self.p.stepSimulation()

        self.waypoint_idx = 0
        self.rooms_cleared = 0
        self.step_count = 0
        self._reset_counters()
        pos0, _ = self.p.getBasePositionAndOrientation(self.robot_id)
        self._room_entry_pos = pos0
        self._on_reset()
        return self._get_obs(), {}

    def _on_reset(self):
        pass

    def _extra_step(self, pos):
        return 0.0, True

    def _extra_info(self):
        return {}

    # ------------------------------------------------------------------
    def step(self, action):
        pb = self.p
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        executed = self._delayed_action
        self._delayed_action = action.copy()
        self.drive.command(executed)

        pos_before, _ = pb.getBasePositionAndOrientation(self.robot_id)
        dist_before, _ = self._path_dist_and_dir(pos_before)
        for _ in range(CONTROL_SUBSTEPS):
            self.drive.substep()
            pb.stepSimulation()
        self.step_count += 1
        self._steps_in_room += 1

        pos, orn = pb.getBasePositionAndOrientation(self.robot_id)
        yaw = pb.getEulerFromQuaternion(orn)[2]
        dist_after = self._dist_to_waypoint(pos)
        path_after, path_dir = self._path_dist_and_dir(pos)

        # ---- reward (v4..v8 terms; progress + heading along the shortest path) ----
        progress = (dist_before - path_after) * PROGRESS_WEIGHT
        heading_r = math.cos(path_dir - yaw) * HEADING_WEIGHT
        lin, _ = pb.getBaseVelocity(self.robot_id)
        fwd = lin[0] * math.cos(yaw) + lin[1] * math.sin(yaw)
        fwd_bonus = FORWARD_VELOCITY_BONUS * max(0.0, fwd)
        smooth = -SMOOTHNESS_WEIGHT * float(np.sum((action - self._prev_action) ** 2))
        turn_now = float(action[0])
        flip = TURN_FLIP_PENALTY if turn_now * self._prev_turn < 0.0 else 0.0
        self._prev_turn = turn_now
        self._prev_action = action.copy()
        sectors = self._lidar_sectors(pos, yaw, noisy=False)
        front_min = min(sectors[0], sectors[1], sectors[7])
        clearance = -CLEARANCE_WEIGHT * max(0.0, CLEARANCE_MARGIN - front_min)
        loiter = 0.0
        if (self._steps_in_room > LOITER_GRACE_STEPS
                and math.hypot(pos[0] - self._room_entry_pos[0],
                               pos[1] - self._room_entry_pos[1]) < LOITER_RADIUS):
            loiter = LOITER_PENALTY
        extra_bonus, extra_solve_ok = self._extra_step(pos)
        reward = (progress + heading_r + fwd_bonus + smooth + flip + clearance
                  + TIME_PENALTY + loiter + extra_bonus)

        # ---- waypoints / solve ----
        stage_solved = False
        if dist_after < self.route[self.waypoint_idx][2]:
            reward += WAYPOINT_BONUS
            self.rooms_cleared += 1
            self.waypoint_idx = (self.waypoint_idx + 1) % len(self.route)
            self._room_entry_pos = pos
            self._steps_in_room = 0
            if self.rooms_cleared >= self.required_waypoints:
                if extra_solve_ok:
                    reward += SOLVED_BONUS
                    stage_solved = True

        # ---- collisions (never terminal) ----
        collided = self._check_collision()
        if collided:
            reward += COLLISION_PENALTY_PER_STEP
            self._consecutive_contact_steps += 1
            if not self._was_colliding:
                self._collision_event_count += 1
                reward += COLLISION_EVENT_PENALTY
        else:
            self._consecutive_contact_steps = 0
        self._was_colliding = collided

        terminated = bool(stage_solved)
        stuck = self._consecutive_contact_steps >= COLLISION_STUCK_TRUNCATE_STEPS
        timeout = self.step_count >= int(self.max_steps * self.stage_cfg.get("step_frac", 1.0))
        truncated = bool(timeout or stuck)

        info = {
            "waypoint_idx": self.waypoint_idx,
            "rooms_cleared": self.rooms_cleared,
            "route_len": self.required_waypoints,
            "stage": self.stage,
            "stage_solved": stage_solved,
            "collided": bool(collided),
            "collisions": self._collision_event_count,
            "stuck": bool(stuck and not terminated),
            "timeout": bool(timeout and not terminated),
        }
        info.update(self._extra_info())
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------
    def _dist_to_waypoint(self, pos):
        wx, wy = self.route[self.waypoint_idx][:2]
        return math.hypot(pos[0] - wx, pos[1] - wy)

    # ---- shortest-path shaping (reward only) ----
    def static_planar_obstacles(self):
        return None

    def _geo_key(self):
        return self._world_key

    def _geo_field(self):
        """(field, bounds) for the current waypoint, cached per world."""
        prims = self.static_planar_obstacles() if GEODESIC_SHAPING else None
        if prims is None:
            return None
        wx, wy = self.route[self.waypoint_idx][:2]
        key = (self._geo_key(), round(wx, 3), round(wy, 3))
        hit = self._geo_cache.get(key)
        if hit is None:
            b = self.world_bounds()
            grow = [(pr[0], pr[1], pr[2], pr[3] + GEO_INFLATE) if pr[0] == "seg" else
                    (pr[0], pr[1], pr[2] + GEO_INFLATE) if pr[0] == "circle" else
                    (pr[0], pr[1], (pr[2][0] + GEO_INFLATE, pr[2][1] + GEO_INFLATE), pr[3])
                    for pr in prims]
            blocked = rasterize(grow, b, GEO_RES)
            goal = (int(round((wx - b[0]) / GEO_RES)), int(round((wy - b[2]) / GEO_RES)))
            blocked[max(goal[0] - 2, 0):goal[0] + 3, max(goal[1] - 2, 0):goal[1] + 3] = False
            hit = (geodesic_field(blocked, goal, GEO_RES), b)
            if len(self._geo_cache) > 64:
                self._geo_cache.clear()
            self._geo_cache[key] = hit
        return hit

    def _path_dist_and_dir(self, pos):
        """Shortest-path distance to the current waypoint and the world
        direction (radians) that shortens it fastest. Falls back to the
        straight line where the grid has no answer."""
        euclid = self._dist_to_waypoint(pos)
        wx, wy = self.route[self.waypoint_idx][:2]
        straight = math.atan2(wy - pos[1], wx - pos[0])
        fb = self._geo_field()
        if fb is None:
            return euclid, straight
        f, (x0, _, y0, _) = fb
        gx, gy = (pos[0] - x0) / GEO_RES, (pos[1] - y0) / GEO_RES
        i, j = int(math.floor(gx)), int(math.floor(gy))
        if not (0 <= i < f.shape[0] - 1 and 0 <= j < f.shape[1] - 1):
            return euclid, straight
        q = f[i:i + 2, j:j + 2]
        if np.all(np.isfinite(q)):
            tx, ty = gx - i, gy - j
            d = (q[0, 0] * (1 - tx) * (1 - ty) + q[1, 0] * tx * (1 - ty)
                 + q[0, 1] * (1 - tx) * ty + q[1, 1] * tx * ty)
            ddx = (q[1, 0] - q[0, 0]) * (1 - ty) + (q[1, 1] - q[0, 1]) * ty
            ddy = (q[0, 1] - q[0, 0]) * (1 - tx) + (q[1, 1] - q[1, 0]) * tx
            if euclid < 0.5 or (ddx == 0.0 and ddy == 0.0):
                return float(d), straight
            return float(d), math.atan2(-ddy, -ddx)
        # touching a (grown) wall: nearest finite cell around us
        win = f[max(i - 3, 0):i + 5, max(j - 3, 0):j + 5]
        if np.isfinite(win).any():
            return float(np.min(win[np.isfinite(win)])) + 0.1, straight
        return euclid, straight

    def _check_collision(self):
        for b in self.wall_ids + self.obstacle_ids:
            if self.p.getContactPoints(bodyA=self.robot_id, bodyB=b):
                return True
        return False

    def _get_obs(self):
        pb = self.p
        pos, orn = pb.getBasePositionAndOrientation(self.robot_id)
        yaw = pb.getEulerFromQuaternion(orn)[2]
        fwd_vel, lat_vel, yaw_rate = self.drive.encoder_twist()
        wx, wy = self.route[self.waypoint_idx][:2]
        ta = math.atan2(wy - pos[1], wx - pos[0])
        heading_error = math.atan2(math.sin(ta - yaw), math.cos(ta - yaw))
        dist = self._dist_to_waypoint(pos)
        sectors = self._lidar_sectors(pos, yaw, noisy=self.obs_noise)
        if self.obs_noise:
            rng = self.np_random
            fwd_vel += float(rng.normal(0.0, VEL_NOISE_STD))
            lat_vel += float(rng.normal(0.0, VEL_NOISE_STD))
            yaw_rate += float(rng.normal(0.0, YAWRATE_NOISE_STD))
            heading_error += float(rng.normal(0.0, HEADING_NOISE_STD))
            dist = max(0.0, dist + float(rng.normal(0.0, DIST_NOISE_STD)))
        return np.array([fwd_vel, lat_vel, yaw_rate, heading_error, dist] + sectors
                        + [float(v) for v in self._delayed_action], dtype=np.float32)

    def _lidar_sectors(self, pos, yaw, noisy=True):
        pb = self.p
        ls = pb.getLinkState(self.robot_id, self.top_platform_link_idx,
                             computeForwardKinematics=True)
        rot = pb.getMatrixFromQuaternion(ls[1])
        up = (rot[2], rot[5], rot[8])
        h = PLATFORM_THICKNESS / 2 + LIDAR_HEIGHT_ABOVE_PLATFORM
        o = [ls[0][i] + up[i] * h for i in range(3)]
        ang = yaw + 2.0 * math.pi * np.arange(DENSE_RAYS) / DENSE_RAYS
        ends = np.stack([o[0] + LIDAR_MAX_RANGE * np.cos(ang),
                         o[1] + LIDAR_MAX_RANGE * np.sin(ang),
                         np.full(DENSE_RAYS, o[2])], axis=1)
        res = pb.rayTestBatch([o] * DENSE_RAYS, ends.tolist())
        d = np.array([r[2] for r in res]) * LIDAR_MAX_RANGE
        rps = DENSE_RAYS // N_SECTORS
        k = ((np.arange(DENSE_RAYS) + rps // 2) // rps) % N_SECTORS
        sectors = [float(d[k == i].min()) for i in range(N_SECTORS)]
        if noisy:
            rng = self.np_random
            for i in range(N_SECTORS):
                if rng.uniform() < LIDAR_DROPOUT_P:
                    sectors[i] = LIDAR_MAX_RANGE
                else:
                    sectors[i] = float(np.clip(sectors[i] + rng.normal(0.0, LIDAR_NOISE_STD),
                                               0.0, LIDAR_MAX_RANGE))
        return sectors

    # ------------------------------------------------------------------
    def get_pov_camera_frame(self, width=624, height=480):
        pb = self.p
        ls = pb.getLinkState(self.robot_id, self.top_platform_link_idx,
                             computeForwardKinematics=True)
        rot = pb.getMatrixFromQuaternion(ls[1])
        fwd = [rot[0], rot[3], rot[6]]
        up = [rot[2], rot[5], rot[8]]
        cam = [ls[0][i] + up[i] * 0.06 + fwd[i] * 0.08 for i in range(3)]
        pr = math.radians(12.0)
        tf = [fwd[i] * math.cos(pr) - up[i] * math.sin(pr) for i in range(3)]
        view = pb.computeViewMatrix(cam, [cam[i] + tf[i] for i in range(3)], up)
        aspect = (math.tan(math.radians(CAM_FOV_HORIZONTAL / 2))
                  / math.tan(math.radians(CAM_FOV_VERTICAL / 2)))
        proj = pb.computeProjectionMatrixFOV(CAM_FOV_VERTICAL, aspect, 0.05, 20)
        img = pb.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)
        return np.reshape(img[2], (height, width, 4)).astype(np.uint8)[:, :, :3]

    def get_overview_frame(self, width=640, height=480, distance=None, target=None):
        pb = self.p
        cx, cy, dist = self.overview_camera() if target is None else (*target, distance)
        view = pb.computeViewMatrixFromYawPitchRoll([cx, cy, 0], dist, 0, -89, 0, 2)
        proj = pb.computeProjectionMatrixFOV(60, width / height, 0.1, 50)
        img = pb.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER)
        return np.reshape(img[2], (height, width, 4)).astype(np.uint8)[:, :, :3]

    def overview_camera(self):
        return 0.0, 0.0, 9.0

    def true_pose(self):
        pos, orn = self.p.getBasePositionAndOrientation(self.robot_id)
        return pos[0], pos[1], self.p.getEulerFromQuaternion(orn)[2]

    def planar_obstacles(self):
        return []

    def close(self):
        try:
            self.p.disconnect()
        except Exception:
            pass
