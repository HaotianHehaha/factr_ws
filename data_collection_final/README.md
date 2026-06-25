# data_collection_final

Config-driven multimodal data collection built on top of
`data_collection_relay.FrankaDataCollector`.

It records:

- teleoperation relay data from `TeleopFrame`
- multiple RealSense cameras
- one ATI force sensor

Each episode:

- press `r` to start
- press space to stop
- saves as one `.h5` file

## Sensor backend

The image and ATI collection logic now follows
`imitation_learning/franka_base_env.py`:

- cameras use `RSCapture + AsyncVideoCapture`
- ATI uses `HighPriorityFTSampler`

This means the collector expects the same runtime dependencies to be available,
especially:

- `pyrealsense2`
- `NetFT`
- `opencv-python`
- `scipy`

The needed `camera/` and `FT_base/` modules are vendored directly inside
`data_collection_final/src/data_collection_final/`.

## Layout

```text
data_collection_final/
  pyproject.toml
  README.md
  configs/
    example.yaml
  src/
    data_collection_final/
      __init__.py
      config.py
      collector.py
      main.py
```

## Example config

See:
[example.yaml](/home/hanyu/Code/factr_ws/data_collection_final/configs/example.yaml)

## Run

From the workspace root:

```bash
cd data_collection_final

# If needed, install package deps into your uv/.venv environment first
uv pip install -e .

python -m data_collection_final.main --config configs/example2.yaml
```

Or:

```bash
cd data_collection_final
collect-final-data --config configs/example.yaml
```

## HDF5 structure

Each episode is saved as:

```text
/
  config_yaml
  teleop/
    q_cmd
    q_leader
    dq_leader
    tau_leader
    q_follower
    dq_follower
    tau_ext
    ee_pose
    gripper_action
    gripper_state
    timestamp_us
  cameras/
    <camera_name>/
      timestamp_us
      frames
  force_sensor/
    timestamp_us
    relative_time_s
    wrench_raw
    wrench_filtered
```

Camera frames are stored as dense numpy arrays after the same style of crop /
resize / BGR→RGB conversion used in `franka_base_env.py`.

`teleop/gripper_state` is a dense state derived at save time from
`gripper_action`, using:

- `0 = open`
- `1 = close`

with the episode start assumed to be open.
