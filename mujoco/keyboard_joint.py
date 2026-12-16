import mujoco
import mujoco.viewer
import math
import time

model = mujoco.MjModel.from_xml_path(
    "unitree_mujoco/unitree_robots/r1/scene.xml"
)
data = mujoco.MjData(model)

joint = model.joint("left_elbow_joint")
address = joint.qposadr[0]

minimum, maximum = joint.range
angle = 0.0


def key_callback(key):
    global angle

    if key == ord("W"):
        angle += math.radians(5)

    elif key == ord("S"):
        angle -= math.radians(5)

    elif key == ord("R"):
        angle = 0.0

    else:
        return

    # Respect joint limits
    angle = max(minimum, min(maximum, angle))

    print(f"Target angle: {math.degrees(angle):.1f}°")


mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback
) as viewer:

    while viewer.is_running():

        with viewer.lock():
            data.qpos[address] = angle
            mujoco.mj_forward(model, data)

        viewer.sync()
        time.sleep(0.02)
