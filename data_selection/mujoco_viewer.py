import mujoco
import mujoco.viewer

xml_path = "/home/hanyu/Code/factr_ws/factr_teleoperator/franka_fr3/fr3_with_hand.xml"

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
if key_id == -1:
    raise ValueError("Keyframe 'home' not found")

mujoco.mj_resetDataKeyframe(model, data, key_id)
mujoco.mj_forward(model, data)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        viewer.sync()
