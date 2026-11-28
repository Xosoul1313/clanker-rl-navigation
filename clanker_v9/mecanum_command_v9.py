"""
mecanum_command_v9.py -- the ONE place the robot's geometry and the
policy-action -> body-velocity conversion live. numpy only, so it runs on
the Orange Pi too.

The sim (clanker_core_v9.py) imports everything from here, so the robot
must use the same function or the trained policy will see different
motion than it learned:

    # robot_main_mecanum.py, step 6 -- replace the three scaling lines with:
    from mecanum_command_v9 import action_to_body_command
    omega_cmd, vx_cmd, vy_cmd = action_to_body_command(action)

That also replaces MAX_YAW_RATE_RAD_S = 2.13 (computed from the old
0.2445 m geometry) with W_MAX = 2.07 for the measured geometry, and adds
the same wheel-limit desaturation the sim uses.
"""

import numpy as np

# ---- measured geometry (2026-11-25) ----
WHEEL_RADIUS_M = 0.0325        # 65 mm mecanum wheels
WHEEL_WIDTH_M = 0.0304
WHEELBASE_M = 0.1450           # front-to-rear axle centers (x)
TRACK_WIDTH_M = 0.358          # left-to-right wheel centers (y); center-to-center assumed
CHASSIS_LENGTH_M = 0.3048      # 12 in plate (x)
CHASSIS_WIDTH_M = 0.3048       # 12 in plate (y)

HALF_WHEELBASE_M = WHEELBASE_M / 2.0
HALF_TRACK_WIDTH_M = TRACK_WIDTH_M / 2.0
LXY_M = HALF_WHEELBASE_M + HALF_TRACK_WIDTH_M          # 0.2515

# ---- speed limits ----
MAX_WHEEL_RAD_S = 16.0                                  # CALIBRATE: loaded wheel speed at full command
V_WHEEL_MAX = MAX_WHEEL_RAD_S * WHEEL_RADIUS_M          # 0.52 m/s wheel surface speed
V_MAX = V_WHEEL_MAX                                     # action vx/vy = +-1  ->  +-0.52 m/s
W_MAX = V_WHEEL_MAX / LXY_M                             # action omega = +-1 -> +-2.07 rad/s

# Mixer sign convention (same as the v6f-v8f sim and the Mega firmware):
#   FL = vx - vy - w*l   FR = vx + vy + w*l   RL = vx + vy - w*l   RR = vx - vy + w*l
WHEELS = ("fl", "fr", "rl", "rr")
_IK = np.array([[1.0, -1.0, -LXY_M],
                [1.0, 1.0, LXY_M],
                [1.0, 1.0, -LXY_M],
                [1.0, -1.0, LXY_M]])


def body_to_wheels(vx, vy, w):
    """Body twist (m/s, m/s, rad/s) -> wheel surface speeds (m/s), order fl fr rl rr."""
    return _IK @ np.array([vx, vy, w], dtype=np.float64)


def wheels_to_body(s):
    """Wheel surface speeds (fl fr rl rr) -> body twist (vx, vy, w)."""
    fl, fr, rl, rr = s
    return ((fl + fr + rl + rr) / 4.0,
            (-fl + fr + rl - rr) / 4.0,
            (-fl + fr - rl + rr) / (4.0 * LXY_M))


def action_to_body_command(action):
    """Policy action (omega, vx, vy) in [-1, 1] -> (omega rad/s, vx m/s, vy m/s).
    If the combination would ask any wheel for more than V_WHEEL_MAX, all three
    are scaled down together, so the direction of motion is kept."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    w, vx, vy = a[0] * W_MAX, a[1] * V_MAX, a[2] * V_MAX
    peak = float(np.max(np.abs(body_to_wheels(vx, vy, w))))
    if peak > V_WHEEL_MAX:
        k = V_WHEEL_MAX / peak
        w, vx, vy = w * k, vx * k, vy * k
    return float(w), float(vx), float(vy)


if __name__ == "__main__":
    print(f"V_MAX {V_MAX:.3f} m/s, W_MAX {W_MAX:.3f} rad/s, l+w {LXY_M:.4f} m")
    for act in [(0, 1, 0), (0, 0, 1), (1, 0, 0), (0.5, 1, 0), (0, 1, 1)]:
        print(act, "->", tuple(round(v, 3) for v in action_to_body_command(act)))
