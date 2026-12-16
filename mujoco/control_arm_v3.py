import mujoco
import mujoco.viewer
import numpy as np
import math
import time

MODEL_PATH = "unitree_mujoco/unitree_robots/r1/scene.xml"

model = mujoco.MjModel.from_xml_path(MODEL_PATH)
data = mujoco.MjData(model)

JOINT_NAMES = [
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
]

joints = [model.joint(name) for name in JOINT_NAMES]

qpos_addresses = [
    joint.qposadr[0] for joint in joints
]

dof_addresses = [
    joint.dofadr[0] for joint in joints
]

minimum = np.array([joint.range[0] for joint in joints])
maximum = np.array([joint.range[1] for joint in joints])

hand = model.body("left_wrist_roll_link")

MAX_SPEED = math.radians(45)
STEP = 0.02
DAMPING = 0.05
GAIN = 5.0
UPDATE_INTERVAL = 0.02

# Calculate initial pose
mujoco.mj_forward(model, data)

initial_joints = data.qpos[qpos_addresses].copy()
initial_position = data.xpos[hand.id].copy()

target_position = initial_position.copy()

# Jacobian buffers
jacp = np.zeros((3, model.nv))
jacr = np.zeros((3, model.nv))


def key_callback(key):

    if key == ord("W"):
        target_position[0] += STEP

    elif key == ord("S"):
        target_position[0] -= STEP

    elif key == ord("A"):
        target_position[1] += STEP

    elif key == ord("D"):
        target_position[1] -= STEP

    elif key == ord("Q"):
        target_position[2] += STEP

    elif key == ord("E"):
        target_position[2] -= STEP

    elif key == ord("R"):
        target_position[:] = initial_position

    else:
        return

    print("Target:", np.round(target_position, 3))


print("R1 Arm Controller v3 — Inverse Kinematics")
print("W/S: Forward / Backward")
print("A/D: Left / Right")
print("Q/E: Up / Down")
print("R: Reset target")
print("Initial position:", initial_position)


with mujoco.viewer.launch_passive(
    model,
    data,
    key_callback=key_callback
) as viewer:

    previous_time = time.monotonic()
    last_print = 0.0

    while viewer.is_running():

        now = time.monotonic()
        dt = min(now - previous_time, 0.05)
        previous_time = now

        with viewer.lock():

            # Current wrist position
            position = data.xpos[hand.id].copy()

            # Cartesian position error
            error = target_position - position

            # Calculate Jacobian
            mujoco.mj_jacBody(
                model,
                data,
                jacp,
                jacr,
                hand.id
            )

            # Select only left arm DOFs
            J = jacp[:, dof_addresses]

            # Damped least squares inverse kinematics
            dq = J.T @ np.linalg.solve(
                J @ J.T + DAMPING**2 * np.eye(3),
                GAIN * error
            )

            # Limit joint velocity
            dq = np.clip(dq, -MAX_SPEED, MAX_SPEED)

            # Calculate new joint positions
            current = data.qpos[qpos_addresses].copy()

            current += dq * dt

            # Enforce joint limits
            current = np.clip(
                current,
                minimum,
                maximum
            )

            data.qpos[qpos_addresses] = current

            # Update forward kinematics
            mujoco.mj_forward(model, data)

            position = data.xpos[hand.id].copy()

        if now - last_print >= 1.0:

            distance = np.linalg.norm(
                target_position - position
            )

            print(
                f"Target: {np.round(target_position, 3)} "
                f"Actual: {np.round(position, 3)} "
                f"Error: {distance * 1000:.1f} mm"
            )

            last_print = now

        viewer.sync()
        time.sleep(UPDATE_INTERVAL)
