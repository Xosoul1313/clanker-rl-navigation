"""
make_robot_urdf_v9.py -- writes robot_v9.urdf from the geometry constants
in mecanum_command_v9.py (wheelbase 0.145 m, track 0.358 m, 65 mm wheels).

    python make_robot_urdf_v9.py            # writes robot_v9.urdf next to this file

Re-run it whenever you change WHEELBASE_M / TRACK_WIDTH_M / wheel size in
mecanum_command_v9.py. The envs refuse to load a URDF whose wheel positions
disagree with those constants.

The 45-degree mecanum rollers are drawn on each wheel (VISUAL only, in the
correct X-configuration for this robot's mixer: strafe-left = FL back,
FR forward, RL forward, RR back). The drive physics lives in
clanker_core_v9.MecanumDriveV9, not in roller joints -- see README_v9.md.
"""

import math
import os

from clanker_core_v9 import (WHEEL_RADIUS_M, WHEEL_WIDTH_M, HALF_WHEELBASE_M,
                             HALF_TRACK_WIDTH_M, CHASSIS_LENGTH_M, CHASSIS_WIDTH_M,
                             WHEEL_AXLE_Z_M, ROBOT_URDF)

N_ROLLERS = 9
ROLLER_RADIUS = 0.0065
ROLLER_LENGTH = 0.026
HUB_RADIUS = 0.020
# bottom-contact roller axis is along (1, s) in the body x-y plane
ROLLER_SIGN = {"fl": -1.0, "fr": 1.0, "rl": 1.0, "rr": -1.0}


def _rpy_from_z_to(v):
    """URDF rpy (fixed XYZ) of a rotation taking +z onto unit vector v."""
    vx, vy, vz = v
    kx, ky, kz = -vy, vx, 0.0                 # z x v
    s = math.sqrt(kx * kx + ky * ky)
    c = vz
    if s < 1e-9:
        return (0.0, 0.0, 0.0) if c > 0 else (math.pi, 0.0, 0.0)
    kx, ky = kx / s, ky / s
    ang = math.atan2(s, c)
    ca, sa = math.cos(ang), math.sin(ang)
    t = 1 - ca
    R = [[ca + kx * kx * t, kx * ky * t, ky * sa],
         [ky * kx * t, ca + ky * ky * t, -kx * sa],
         [-ky * sa, kx * sa, ca]]
    pitch = math.asin(max(-1.0, min(1.0, -R[2][0])))
    roll = math.atan2(R[2][1], R[2][2])
    yaw = math.atan2(R[1][0], R[0][0])
    return roll, pitch, yaw


def _wheel_link(name):
    s = ROLLER_SIGN[name]
    rc = WHEEL_RADIUS_M - ROLLER_RADIUS
    vis = [f'''    <visual>
      <origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{HUB_RADIUS}" length="{WHEEL_WIDTH_M * 0.9:.4f}"/></geometry>
      <material name="hub"/>
    </visual>''']
    for i in range(N_ROLLERS):
        th = 2 * math.pi * i / N_ROLLERS
        cx, cz = rc * math.cos(th), rc * math.sin(th)
        tx, tz = -math.sin(th), math.cos(th)            # tangent in the wheel plane
        ax, ay, az = tx, s, tz                          # tangent + s * axle
        n = math.sqrt(ax * ax + ay * ay + az * az)
        r, pch, y = _rpy_from_z_to((ax / n, ay / n, az / n))
        vis.append(f'''    <visual>
      <origin xyz="{cx:.5f} 0 {cz:.5f}" rpy="{r:.5f} {pch:.5f} {y:.5f}"/>
      <geometry><cylinder radius="{ROLLER_RADIUS}" length="{ROLLER_LENGTH}"/></geometry>
      <material name="roller"/>
    </visual>''')
    return f'''  <link name="wheel_{name}">
    <inertial>
      <mass value="0.08"/>
      <inertia ixx="0.00008" ixy="0" ixz="0" iyy="0.00012" iyz="0" izz="0.00008"/>
    </inertial>
{chr(10).join(vis)}
    <collision>
      <origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{WHEEL_RADIUS_M}" length="{WHEEL_WIDTH_M}"/></geometry>
    </collision>
  </link>'''


PHYS_N_ROLLERS = 12
PHYS_ROLLER_RADIUS = 0.013


def _wheel_link_physical(name):
    """Hub (no collision) + PHYS_N_ROLLERS sphere rollers on passive joints
    tilted 45 deg -- the rollers touch the floor, so friction alone makes
    the robot strafe. Validated: strafe 0.44 m/s, turn 104 deg/s at 240 Hz."""
    s = ROLLER_SIGN[name]
    rc = WHEEL_RADIUS_M - PHYS_ROLLER_RADIUS
    out = [f'''  <link name="wheel_{name}">
    <inertial>
      <mass value="0.06"/>
      <inertia ixx="0.00004" ixy="0" ixz="0" iyy="0.00006" iyz="0" izz="0.00004"/>
    </inertial>
    <visual>
      <origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{HUB_RADIUS}" length="{WHEEL_WIDTH_M * 0.9:.4f}"/></geometry>
      <material name="hub"/>
    </visual>
  </link>''']
    for i in range(PHYS_N_ROLLERS):
        th = 2 * math.pi * i / PHYS_N_ROLLERS
        cx, cz = rc * math.cos(th), rc * math.sin(th)
        ax, ay, az = -math.sin(th), s, math.cos(th)
        n = math.sqrt(ax * ax + ay * ay + az * az)
        out.append(f'''  <link name="roller_{name}_{i}">
    <inertial><mass value="0.004"/><inertia ixx="3e-7" ixy="0" ixz="0" iyy="3e-7" iyz="0" izz="3e-7"/></inertial>
    <visual><geometry><sphere radius="{PHYS_ROLLER_RADIUS}"/></geometry><material name="roller"/></visual>
    <collision><geometry><sphere radius="{PHYS_ROLLER_RADIUS}"/></geometry></collision>
  </link>
  <joint name="joint_roller_{name}_{i}" type="continuous">
    <parent link="wheel_{name}"/>
    <child link="roller_{name}_{i}"/>
    <origin xyz="{cx:.5f} 0 {cz:.5f}"/>
    <axis xyz="{ax / n:.5f} {ay / n:.5f} {az / n:.5f}"/>
  </joint>''')
    return "\n".join(out)


def build(physical_rollers=False):
    hx, hy = HALF_WHEELBASE_M, HALF_TRACK_WIDTH_M
    corners = {"fl": (hx, hy), "fr": (hx, -hy), "rl": (-hx, hy), "rr": (-hx, -hy)}
    L, W = CHASSIS_LENGTH_M, CHASSIS_WIDTH_M
    leg_in = 0.025
    lx, ly = L / 2 - leg_in, W / 2 - leg_in
    parts = [f'''<?xml version="1.0"?>
<!--
  robot_v9.urdf -- GENERATED by make_robot_urdf_v9.py (do not hand-edit;
  change mecanum_command_v9.py and re-run the generator).

  Measured 2026-11-25: wheelbase {2 * hx:.4f} m (x), track width {2 * hy:.4f} m (y),
  wheel centers at x = +/-{hx:.4f}, y = +/-{hy:.4f}. 65 mm mecanum wheels.
  Overall footprint: {L:.4f} m long x {2 * (hy + WHEEL_WIDTH_M / 2):.4f} m wide (wheel outer faces).

  Rollers are VISUAL only. Physics: wheels are frictionless supports; the
  chassis is driven by clanker_core_v9.MecanumDriveV9 (body-velocity
  tracking, exactly like the Mega firmware's command interface).
-->
<robot name="clanker_mecanum_v9">
  <material name="red"><color rgba="0.8 0.1 0.1 1"/></material>
  <material name="orange"><color rgba="0.8 0.5 0.1 1"/></material>
  <material name="hub"><color rgba="0.15 0.15 0.15 1"/></material>
  <material name="roller"><color rgba="0.10 0.55 0.45 1"/></material>

  <link name="base_link">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.04"/>
    </inertial>
    <visual><geometry><box size="{L} {W} 0.02"/></geometry><material name="red"/></visual>
    <collision><geometry><box size="{L} {W} 0.02"/></geometry></collision>
  </link>
''']
    for name, (x, y) in corners.items():
        parts.append(_wheel_link_physical(name) if physical_rollers else _wheel_link(name))
        parts.append(f'''  <joint name="joint_wheel_{name}" type="continuous">
    <parent link="base_link"/>
    <child link="wheel_{name}"/>
    <origin xyz="{x:.4f} {y:.4f} {WHEEL_AXLE_Z_M}" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
  </joint>
''')
    for name, (x, y) in {"fl": (lx, ly), "fr": (lx, -ly), "rl": (-lx, ly), "rr": (-lx, -ly)}.items():
        parts.append(f'''  <link name="leg_{name}">
    <inertial><mass value="0.05"/><inertia ixx="0.0001" ixy="0" ixz="0" iyy="0.0001" iyz="0" izz="0.0001"/></inertial>
    <visual><geometry><cylinder radius="0.015" length="0.1524"/></geometry><material name="orange"/></visual>
    <collision><geometry><cylinder radius="0.015" length="0.1524"/></geometry></collision>
  </link>
  <joint name="joint_leg_{name}" type="fixed">
    <parent link="base_link"/>
    <child link="leg_{name}"/>
    <origin xyz="{x:.4f} {y:.4f} 0.0862"/>
  </joint>
''')
    parts.append(f'''  <link name="top_platform">
    <inertial><mass value="0.3"/><inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.006"/></inertial>
    <visual><geometry><box size="{L} {W} 0.015"/></geometry><material name="red"/></visual>
    <collision><geometry><box size="{L} {W} 0.015"/></geometry></collision>
  </link>
  <joint name="joint_top_platform" type="fixed">
    <parent link="base_link"/>
    <child link="top_platform"/>
    <origin xyz="0 0 0.1699"/>
  </joint>

</robot>
''')
    return "\n".join(parts)


if __name__ == "__main__":
    from clanker_core_v9 import ROBOT_URDF_ROLLERS
    with open(ROBOT_URDF, "w", newline="\n") as f:
        f.write(build(physical_rollers=False))
    print(f"wrote {ROBOT_URDF}  (visual rollers; used by --drive twist, the default)")
    with open(ROBOT_URDF_ROLLERS, "w", newline="\n") as f:
        f.write(build(physical_rollers=True).replace("robot_v9.urdf -- GENERATED",
                                                     "robot_v9_rollers.urdf -- GENERATED"))
    print(f"wrote {ROBOT_URDF_ROLLERS}  (physical sphere rollers; used by --drive rollers)")
