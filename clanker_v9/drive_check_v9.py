"""
drive_check_v9.py -- does the sim robot move the way a mecanum robot should?

    python drive_check_v9.py                 # both drive models, numbers only
    python drive_check_v9.py --gui           # watch it (twist drive)
    python drive_check_v9.py --gui --drive rollers

Runs fixed commands for 2 s each on an empty floor with randomization off
and prints the TRUE motion next to what the encoders report. Expected
(twist drive): forward ~0.48 m/s, strafe ~0.41 m/s sideways with no
forward creep, diagonal moving diagonally, turning ~110 deg/s once up to
speed. The old robot.urdf sim gave 0.008 m/s for a pure strafe command.

Compare these numbers with the real robot (tape measure + stopwatch) and
adjust MAX_WHEEL_RAD_S in mecanum_command_v9.py and the EFF_*_RANGE /
MOTOR_TAU_RANGE randomization in clanker_core_v9.py to bracket them.
"""

import argparse
import math
import os
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import numpy as np

import clanker_core_v9 as C

COMMANDS = [("forward      ( 0, 1, 0)", (0, 1, 0)), ("backward     ( 0,-1, 0)", (0, -1, 0)),
            ("strafe left  ( 0, 0, 1)", (0, 0, 1)), ("strafe right ( 0, 0,-1)", (0, 0, -1)),
            ("diagonal     ( 0, 1, 1)", (0, 1, 1)), ("turn left    ( 1, 0, 0)", (1, 0, 0)),
            ("arc          (.5, 1, 0)", (0.5, 1, 0)), ("slow strafe  ( 0, 0,.2)", (0, 0, 0.2))]


class OpenFloor(C.ClankerBaseEnvV9):
    CURRICULUM = {1: dict(budget=3, step_frac=1.0)}
    MAX_STAGE = 1
    CHALLENGE_STAGE = 1

    def _build_world(self):
        pass

    def _layout_episode(self):
        self.route = [(50.0, 0.0, 0.4, "goal")]
        self.required_waypoints = 1

    def _pick_spawn_pose(self):
        return 0.0, 0.0, 0.0


def run(drive, gui, steps=40):
    print(f"\n--- drive = {drive} ---   (true motion over {steps * C.CONTROL_DT:.0f} s | encoder reading)")
    for name, cmd in COMMANDS:
        env = OpenFloor(render_mode="human" if gui else None, obs_noise=False,
                        domain_randomization=False, drive=drive)
        env.reset(seed=0)
        x0, y0, yaw0 = env.true_pose()
        turned, prev = 0.0, yaw0
        for _ in range(steps):
            obs, *_ = env.step(np.array(cmd, dtype=np.float32))
            _, _, yaw = env.true_pose()
            turned += math.atan2(math.sin(yaw - prev), math.cos(yaw - prev))
            prev = yaw
            if gui:
                time.sleep(C.CONTROL_DT)
        x1, y1, _ = env.true_pose()
        T = steps * C.CONTROL_DT
        dx, dy = x1 - x0, y1 - y0
        fwd = (dx * math.cos(yaw0) + dy * math.sin(yaw0)) / T
        side = (-dx * math.sin(yaw0) + dy * math.cos(yaw0)) / T
        print(f"{name}: fwd {fwd:+.3f} m/s  side {side:+.3f} m/s  yaw {math.degrees(turned) / T:+6.1f} deg/s"
              f"  | enc vx {obs[0]:+.2f} vy {obs[1]:+.2f} w {obs[2]:+.2f}")
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--drive", choices=("twist", "rollers", "both"), default=None)
    a = ap.parse_args()
    drives = ["twist", "rollers"] if (a.drive in (None, "both") and not a.gui) else [a.drive or "twist"]
    print(f"robot footprint {2 * C.ROBOT_HALF_LENGTH_M:.3f} m long x {2 * C.ROBOT_HALF_WIDTH_M:.3f} m wide; "
          f"V_MAX {C.V_MAX:.2f} m/s, W_MAX {C.W_MAX:.2f} rad/s ({math.degrees(C.W_MAX):.0f} deg/s)")
    for d in drives:
        run(d, a.gui)
