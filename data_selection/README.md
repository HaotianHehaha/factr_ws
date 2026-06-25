# data_selection

Rerun visualization tools for HDF5 episodes saved by `data_collection_final`.

Current scripts:

- `rerun_hdf5.py`: visualize `.h5` episodes containing:
  - `teleop/`
  - `cameras/`
  - `force_sensor/`
- `qcmd_to_cmd_ee_pose.py`: use MuJoCo FK to convert `teleop/q_cmd` into
  `teleop/cmd_ee_pose`
- `hdf5_to_lerobot_rerun_select.py`: preview each episode in Rerun, manually
  choose teleop `idx` start/end, then convert only the selected window into
  LeRobot format

## Run

```bash
cd /home/hanyu/Code/factr_ws/data_selection

python rerun_hdf5.py \
  --data-dir /path/to/h5_dir \
  --pattern "*.h5"
```

e.g.
```
uv run python rerun_hdf5.py   --data-dir /home/hanyu/Code/factr_ws/data_collection_final/runs/pivot_box   --pattern "*.h5" --start 0 --end 2
```

```bash
cd /home/hanyu/Code/factr_ws/data_selection

python qcmd_to_cmd_ee_pose.py \
  /path/to/h5_dir \
  --xml-path /home/hanyu/Code/factr_ws/factr_teleoperator/franka_fr3/fr3_with_hand.xml \
  --frame-type body \
  --frame-name hand
```

e.g.
```
python qcmd_to_cmd_ee_pose.py   /home/hanyu/Code/factr_ws/data_collection_final/runs/pivot_box   --xml-path /home/hanyu/Code/factr_ws/factr_teleoperator/franka_fr3/fr3_with_hand.xml   --frame-type site   --frame-name custom_tcp   --overwrite 
```

convert to lerobot dataset format

e.g.
```
python hdf5_to_lerobot_multirate.py --input-dir /home/hanyu/Code/factr_ws/data_collection_final/runs/wipe_vase --output-root /home/hanyu/Code/factr_ws/lerobot_data --domain wipe_vase_origin --task-name 'Wipe the vase.' --overwrite 
```

manual trim with Rerun, then convert

e.g.
```
python hdf5_to_lerobot_rerun_select.py \
  --input-dir /home/hanyu/Code/factr_ws/data_collection_final/runs/press_button \
  --output-root /home/hanyu/Code/factr_ws/lerobot_data \
  --domain press_button_30fps_trimmed \
  --task-name 'Press the blue button on the power strip.' \
  --overwrite
```

Notes for the manual-trim workflow:

- The script logs one episode at a time to Rerun and asks for an inclusive
  teleop frame range using the `idx` timeline shown in Rerun.
- Enter `start_idx end_idx` to keep that sub-trajectory, `skip` to drop the
  episode, or `quit` to stop selection and convert the episodes selected so far.
- Selections are saved to
  `OUTPUT_ROOT/.selection_manifests/<domain>.json` by default, so rerunning the
  script resumes from the saved choices unless `--reselect` is used.


send to server

```
rsync -avhP -e "ssh -p 18122" /home/hanyu/Code/factr_ws/lerobot_data/wipe_vase_origin root@110.157.241.3:/root/lerobot_data/

rsync -avhP -e "ssh -p 18122" root@110.157.241.3:/root/ForceWM/outputs/peel_cucumber/action_post_ft_v3_pred/2026_04_25_10_25_04/step_20000  /home/hanyu/Code/factr_ws/ckpt/

rsync -avhP -e "ssh -p 18124" /home/hanyu/Code/factr_ws/lerobot_data/slice_cucumber_mix root@110.157.241.3:/root/lerobot_data/
```

## Notes

- This script is adapted from
  [imitation_learning/teleop_check/rerun_hdf5.py](/home/hanyu/Code/factr_ws/imitation_learning/teleop_check/rerun_hdf5.py)
- It is designed for the newer `data_collection_final` HDF5 layout
- Camera frames are shown on the teleop timeline using the latest frame at or
  before each teleop timestamp
- Force data is shown the same way, using the latest sample at or before each
  teleop timestamp
- `qcmd_to_cmd_ee_pose.py` writes a `(N, 4, 4)` homogeneous transform dataset
  in row-major numpy layout, matching the style used by `teleop/ee_pose`

<!-- python qcmd_to_cmd_ee_pose.py \
  /home/hanyu/Code/factr_ws/data_collection_final/runs/wipe_board/episode_0000_20260324_141951.h5 \
  --xml-path /home/hanyu/Code/factr_ws/factr_teleoperator/franka_fr3/fr3_with_hand.xml \
  --frame-type site \
  --frame-name custom_tcp \
  --overwrite -->
