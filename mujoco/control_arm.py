import mujoco
import mujoco.viewer
import numpy as np
import math
import time

model = mujoco.MjModel.from_xml_path(
    "unitree_mujoco/unitree_robots/r1/scene.xml"
)
data = mujoco.MjData(model)

JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
]

joints = [model.joint(name) for name in JOINT_NAMES]

addresses = [joint.qposadr[0] for joint in joints]
minimum = np.array([joint.range[0] for joint in joints])
maximum = np.array([joint.range[1] for joint in joints])

current = np.zeros(len(joints))
target = np.zeros(len(joints))

selected = 0

MAX_SPEED = math.radians(45)
STEP = math.radians(15)


def key_callback(key):
    global selected

    if ord("1") <= key <= ord("7"):
        selected = key - ord("1")
        print("Selected:", JOINT_NAMES[selected])
        return

    if key == ord("W"):
        target[selected] += STEP

    elif key == ord("S"):
        target[selected] -= STEP

    elif key == ord("R"):
        target[:] = 0

    else:
        return

    np.clip(target, minimum, maximum, out=target)

    print(
        JOINT_NAMES[selected],
        f"{math.degrees(target[selected]):.1f}°"
    )


mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback
) as viewer:

    previous_time = time.monotonic()

    while viewer.is_running():
        now = time.monotonic()
        dt = min(now - previous_time, 0.05)
        previous_time = now

        difference = target - current
        max_step = MAX_SPEED * dt

        current += np.clip(
            difference, -max_step, max_step
        )

        with viewer.lock():
            data.qpos[addresses] = current
            mujoco.mj_forward(model, data)

        viewer.sync()
        time.sleep(0.02)
