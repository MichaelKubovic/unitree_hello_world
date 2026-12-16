import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path(
    "unitree_mujoco/unitree_robots/r1/scene.xml"
)

for name in [
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]:
    joint = model.joint(name)
    body = model.body(int(joint.bodyid[0]))

    print(f"\nJoint: {name}")
    print("  ID:", joint.id)
    print("  Limits (rad):", joint.range)
    print("  Limits (deg):", np.degrees(joint.range))
    print("  Limited:", joint.limited)
    print("  Axis:", joint.axis)
    print("  Body:", body.name)
    print("  Geometries:", body.geomnum)
    print("  Mass:", body.mass)
