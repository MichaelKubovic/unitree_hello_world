import mujoco
import mujoco.viewer
import math

model = mujoco.MjModel.from_xml_path(
    "unitree_mujoco/unitree_robots/r1/scene.xml"
)
data = mujoco.MjData(model)

joint = model.joint("left_elbow_joint")

print("Joint ID:", joint.id)
print("Position address:", joint.qposadr)
print("Joint limits:", joint.range)

# Set elbow position to 45 degrees
data.qpos[joint.qposadr[0]] = math.radians(45)

# Recalculate robot geometry
mujoco.mj_forward(model, data)

# Display the robot
mujoco.viewer.launch(model, data)
