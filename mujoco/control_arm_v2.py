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

addresses = [joint.qposadr[0] for joint in joints]

minimum = np.array([joint.range[0] for joint in joints])
maximum = np.array([joint.range[1] for joint in joints])

# End-effector body
hand = model.body("left_wrist_roll_link")

# Joint positions
current = data.qpos[addresses].copy()
target = current.copy()
initial = current.copy()

selected = 0

MAX_SPEED = math.radians(45)
STEP = math.radians(15)
UPDATE_INTERVAL = 0.02
PRINT_INTERVAL = 1.0


def key_callback(key):
    global selected

    # Select joint
    if ord("1") <= key <= ord("5"):
        selected = key - ord("1")
        print("Selected:", JOINT_NAMES[selected])
        return

    # Change target angle
    if key == ord("W"):
        target[selected] += STEP

    elif key == ord("S"):
        target[selected] -= STEP

    elif key == ord("R"):
        target[:] = initial

    else:
        return

    # Enforce joint limits
    np.clip(target, minimum, maximum, out=target)

    print(
        f"Target: {JOINT_NAMES[selected]} = "
        f"{math.degrees(target[selected]):.1f}°"
    )


print("R1 Arm Controller v2")
print("--------------------")

for i, name in enumerate(JOINT_NAMES):
    print(f"{i + 1}: {name}")

print("W/S: Move selected joint")
print("R: Reset arm")
print("--------------------")

# Calculate initial forward kinematics
mujoco.mj_forward(model, data)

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

        # Velocity-limited movement
        difference = target - current
        max_step = MAX_SPEED * dt

        current += np.clip(
            difference,
            -max_step,
            max_step
        )

        with viewer.lock():

            # Update joint positions
            data.qpos[addresses] = current

            # Calculate forward kinematics
            mujoco.mj_forward(model, data)

            # Read wrist position in world coordinates
            position = data.xpos[hand.id].copy()

        # Report wrist position once per second
        if now - last_print >= PRINT_INTERVAL:

            x, y, z = position

            print(
                f"Hand: "
                f"X={x:+.3f}, "
                f"Y={y:+.3f}, "
                f"Z={z:+.3f} m"
            )

            last_print = now

        viewer.sync()
        time.sleep(UPDATE_INTERVAL)
