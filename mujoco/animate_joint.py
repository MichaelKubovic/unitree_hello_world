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

mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.monotonic()

    while viewer.is_running():
        t = time.monotonic() - start

        # Oscillate between 0 and 90 degrees
        angle = 45 + 45 * math.sin(t)

        with viewer.lock():
            data.qpos[address] = math.radians(angle)
            mujoco.mj_forward(model, data)

        viewer.sync()

        time.sleep(0.02)
