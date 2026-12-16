import mujoco

model = mujoco.MjModel.from_xml_path(
    "unitree_mujoco/unitree_robots/r1/scene.xml"
)
data = mujoco.MjData(model)

mujoco.mj_forward(model, data)

for i in range(model.njnt):
    name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_JOINT, i
    )

    if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE:
        address = model.jnt_qposadr[i]
        position = data.qpos[address]

        print(f"{i:2d} {name:35s} {position:8.3f} rad")

