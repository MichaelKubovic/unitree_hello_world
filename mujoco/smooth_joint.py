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

target_angle = 0.0
current_angle = 0.0

MAX_SPEED = math.radians(45)


def key_callback(key):
    global target_angle

    if key == ord("W"):
        target_angle += math.radians(30)

    elif key == ord("S"):
        target_angle -= math.radians(30)

    elif key == ord("R"):
        target_angle = 0.0

    else:
        return

    target_angle = max(minimum, min(maximum, target_angle))

    print(f"Target: {math.degrees(target_angle):.1f}°")


mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(
    model, data, key_callback=key_callback
) as viewer:

    previous_time = time.monotonic()

    while viewer.is_running():

        now = time.monotonic()
        dt = min(now - previous_time, 0.05)
        previous_time = now

        difference = target_angle - current_angle
        max_step = MAX_SPEED * dt

        current_angle += max(
            -max_step, min(max_step, difference)
        )

        with viewer.lock():
            data.qpos[address] = current_angle
            mujoco.mj_forward(model, data)

        viewer.sync()
        time.sleep(0.02)
