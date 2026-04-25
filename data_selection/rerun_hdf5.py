import argparse
import glob
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R
import rerun as rr
import rerun.blueprint as rrb

try:
    import h5py
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit("Missing dependency: h5py. Please install it in this environment.") from exc


os.environ["RUST_LOG"] = "error"
logger = logging.getLogger(__name__)

TELEOP_VECTOR_KEYS = ("q_cmd", "q_follower")
TELEOP_SCALAR_KEYS = ("gripper_action", "gripper_state")


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm <= 0:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return quat / norm


def _latest_index(timestamps: np.ndarray | None, target: int, limit: int) -> int | None:
    if limit <= 0:
        return None
    if timestamps is None or timestamps.size == 0:
        return min(limit - 1, 0)
    idx = int(np.searchsorted(timestamps, target, side="right") - 1)
    if idx < 0:
        return None
    if idx >= limit:
        idx = limit - 1
    return idx


@dataclass
class EpisodeData:
    teleop: dict[str, np.ndarray]
    teleop_timestamp_us: np.ndarray
    cameras: dict[str, np.ndarray]
    camera_timestamps_us: dict[str, np.ndarray]
    force_sensor: dict[str, np.ndarray]

    @property
    def length(self) -> int:
        return int(self.teleop_timestamp_us.shape[0])

    @property
    def relative_time_s(self) -> np.ndarray:
        if self.teleop_timestamp_us.size == 0:
            return np.zeros(0, dtype=np.float64)
        return (self.teleop_timestamp_us - self.teleop_timestamp_us[0]) * 1e-6


class HDF5EpisodeReader:
    def __init__(self, h5_path: str | Path):
        self.h5_path = str(h5_path)

    def load(self) -> EpisodeData:
        with h5py.File(self.h5_path, "r") as f:
            if "teleop" not in f:
                raise ValueError(
                    f"{self.h5_path} does not look like a data_collection_final HDF5 file: "
                    "missing /teleop"
                )

            teleop_group = f["teleop"]
            teleop = {
                key: np.asarray(teleop_group[key])
                for key in teleop_group.keys()
                if key != "timestamp_us"
            }
            teleop_timestamp_us = np.asarray(teleop_group["timestamp_us"], dtype=np.int64)

            cameras = {}
            camera_timestamps_us = {}
            if "cameras" in f:
                for camera_name in f["cameras"].keys():
                    cam_group = f["cameras"][camera_name]
                    cameras[camera_name] = np.asarray(cam_group["frames"])
                    camera_timestamps_us[camera_name] = np.asarray(
                        cam_group["timestamp_us"], dtype=np.int64
                    )

            force_sensor = {}
            if "force_sensor" in f:
                force_group = f["force_sensor"]
                for key in force_group.keys():
                    force_sensor[key] = np.asarray(force_group[key])

        length = teleop_timestamp_us.shape[0]
        for key, arr in list(teleop.items()):
            if arr.shape[0] != length:
                logger.warning(
                    "teleop '%s' length %s does not match timestamp length %s; dropping",
                    key,
                    arr.shape[0],
                    length,
                )
                teleop.pop(key)

        for key, arr in list(cameras.items()):
            ts = camera_timestamps_us.get(key)
            if ts is None or ts.shape[0] != arr.shape[0]:
                logger.warning(
                    "camera '%s' frame count %s does not match its timestamp count %s; dropping",
                    key,
                    arr.shape[0],
                    None if ts is None else ts.shape[0],
                )
                cameras.pop(key)
                camera_timestamps_us.pop(key, None)

        return EpisodeData(
            teleop=teleop,
            teleop_timestamp_us=teleop_timestamp_us,
            cameras=cameras,
            camera_timestamps_us=camera_timestamps_us,
            force_sensor=force_sensor,
        )


class RerunHDF5Logger:
    def __init__(self, prefix="", idx_range=None, memory_limit=None, example_episode=None):
        self.prefix = prefix
        self.idx_range = idx_range
        self.pose_histories = {}

        rr.init(datetime.now().strftime("Runtime_%Y%m%d_%H%M%S"))
        if memory_limit:
            rr.spawn(memory_limit=memory_limit, hide_welcome_screen=True)
        else:
            rr.spawn(hide_welcome_screen=True)

        if example_episode is not None:
            self.setup_blueprint(example_episode)

    def _make_time_view(self, origin):
        if self.idx_range:
            return rrb.TimeSeriesView(
                origin=origin,
                time_ranges=[
                    rrb.VisibleTimeRange(
                        "idx",
                        start=rrb.TimeRangeBoundary.cursor_relative(seq=-self.idx_range),
                        end=rrb.TimeRangeBoundary.cursor_relative(),
                    )
                ],
                plot_legend=rrb.PlotLegend(visible=True),
            )
        return rrb.TimeSeriesView(
            origin=origin,
            plot_legend=rrb.PlotLegend(visible=True),
        )

    def setup_blueprint(self, example_episode: EpisodeData):
        series_views = []
        image_views = []
        spatial_views = []

        if "q_cmd" in example_episode.teleop and "q_follower" in example_episode.teleop:
            series_views.append(self._make_time_view(f"{self.prefix}teleop/q_error"))
        if "gripper_state" in example_episode.teleop:
            series_views.append(self._make_time_view(f"{self.prefix}teleop/gripper_state"))
        if "ee_pose" in example_episode.teleop and "cmd_ee_pose" in example_episode.teleop:
            series_views.append(self._make_time_view(f"{self.prefix}teleop/pose_error_xyz"))

        if "ee_pose" in example_episode.teleop or "cmd_ee_pose" in example_episode.teleop:
            spatial_views.append(rrb.Spatial3DView(origin=f"{self.prefix}teleop/pose_compare"))

        if example_episode.force_sensor:
            if "wrench_raw" in example_episode.force_sensor:
                series_views.append(self._make_time_view(f"{self.prefix}force_sensor/wrench_raw"))
            if "wrench_filtered" in example_episode.force_sensor:
                series_views.append(self._make_time_view(f"{self.prefix}force_sensor/wrench_filtered"))

        for key in sorted(example_episode.cameras.keys()):
            image_views.append(rrb.Spatial2DView(origin=f"{self.prefix}cameras/{key}"))

        columns = []
        if series_views:
            columns.append(rrb.Vertical(contents=series_views))
        if spatial_views:
            columns.append(rrb.Vertical(contents=spatial_views))
        if image_views:
            columns.append(rrb.Vertical(contents=image_views))

        if not columns:
            return

        grid = rrb.Horizontal(contents=columns)
        blueprint_content = [
            grid,
            rr.blueprint.SelectionPanel(state=rrb.PanelState.Collapsed),
            rr.blueprint.TimePanel(state=rrb.PanelState.Collapsed),
        ]
        rr.send_blueprint(rrb.Vertical(contents=blueprint_content))

    def _log_vector(self, prefix, values):
        values = np.asarray(values).reshape(-1)
        for idx, val in enumerate(values):
            rr.log(f"{prefix}/{idx}", rr.Scalars(float(val)))

    def _log_pose_matrix(
        self,
        matrix: np.ndarray,
        pose_key: str,
        point_color: list[int],
        line_color: list[int],
    ):
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            logger.warning("%s has unexpected shape: %s", pose_key, matrix.shape)
            return

        position = matrix[:3, 3]
        quat = _normalize_quat(R.from_matrix(matrix[:3, :3]).as_quat())
        pose_path = f"{self.prefix}teleop/pose_compare/{pose_key}/pose"

        positions = self.pose_histories.setdefault(pose_key, [])
        positions.append(position.copy())

        axis_length = 0.08
        rr.log(
            pose_path,
            rr.Transform3D(
                translation=position,
                rotation=rr.Quaternion(xyzw=quat),
            ),
        )
        rr.log(
            f"{pose_path}/frame",
            rr.Arrows3D(
                origins=[position, position, position],
                vectors=[
                    [axis_length, 0, 0],
                    [0, axis_length, 0],
                    [0, 0, axis_length],
                ],
                colors=[[255, 0, 0], [0, 255, 0], [0, 0, 255]],
            ),
        )

        position_array = np.asarray(positions)
        rr.log(
            f"{pose_path}/trajectory_points",
            rr.Points3D(positions=position_array, colors=point_color, radii=[0.003]),
        )
        if len(position_array) > 1:
            rr.log(
                f"{pose_path}/trajectory_line",
                rr.LineStrips3D([position_array], colors=line_color, radii=[0.002]),
            )

    def _log_camera_frame(self, camera_name: str, frame: np.ndarray):
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[2] >= 3:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame[..., :3]))
        elif frame.ndim == 2:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame))
        elif frame.ndim == 3 and frame.shape[2] == 1:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame[..., 0]))

    def log_frame(self, idx: int, episode: EpisodeData):
        ts_us = int(episode.teleop_timestamp_us[idx])
        rr.set_time_sequence("idx", sequence=int(idx))

        rr.log(
            f"{self.prefix}teleop/timestamp_us",
            rr.Scalars(float(ts_us)),
        )

        if "ee_pose" in episode.teleop:
            self._log_pose_matrix(
                episode.teleop["ee_pose"][idx],
                pose_key="ee_pose",
                point_color=[100, 255, 100],
                line_color=[0, 255, 255],
            )
        if "cmd_ee_pose" in episode.teleop:
            self._log_pose_matrix(
                episode.teleop["cmd_ee_pose"][idx],
                pose_key="cmd_ee_pose",
                point_color=[255, 180, 80],
                line_color=[255, 120, 0],
            )

        for key in TELEOP_VECTOR_KEYS:
            if key in episode.teleop:
                self._log_vector(f"{self.prefix}teleop/{key}", episode.teleop[key][idx])

        for key in TELEOP_SCALAR_KEYS:
            if key in episode.teleop:
                value = np.asarray(episode.teleop[key][idx]).reshape(-1)
                scalar = float(value[0]) if value.size > 0 else 0.0
                rr.log(f"{self.prefix}teleop/{key}", rr.Scalars(scalar))

        if "q_cmd" in episode.teleop and "q_follower" in episode.teleop:
            q_error = np.asarray(episode.teleop["q_cmd"][idx]) - np.asarray(
                episode.teleop["q_follower"][idx]
            )
            self._log_vector(f"{self.prefix}teleop/q_error", q_error)

        if "ee_pose" in episode.teleop and "cmd_ee_pose" in episode.teleop:
            ee_pose = np.asarray(episode.teleop["ee_pose"][idx], dtype=np.float64)
            cmd_ee_pose = np.asarray(episode.teleop["cmd_ee_pose"][idx], dtype=np.float64)
            if ee_pose.shape == (4, 4) and cmd_ee_pose.shape == (4, 4):
                pose_error_xyz = cmd_ee_pose[:3, 3] - ee_pose[:3, 3]
                self._log_vector(f"{self.prefix}teleop/pose_error_xyz", pose_error_xyz)

        for camera_name, frames in episode.cameras.items():
            cam_ts = episode.camera_timestamps_us[camera_name]
            cam_idx = _latest_index(cam_ts, ts_us, frames.shape[0])
            if cam_idx is not None:
                self._log_camera_frame(camera_name, frames[cam_idx])

        if episode.force_sensor:
            force_ts = episode.force_sensor.get("timestamp_us")
            raw = episode.force_sensor.get("wrench_raw")
            filtered = episode.force_sensor.get("wrench_filtered")
            force_length = None
            if raw is not None:
                force_length = raw.shape[0]
            elif filtered is not None:
                force_length = filtered.shape[0]

            if force_ts is not None and force_length is not None:
                force_idx = _latest_index(force_ts, ts_us, force_length)
                if force_idx is not None:
                    if raw is not None and raw.shape[0] > force_idx:
                        self._log_vector(
                            f"{self.prefix}force_sensor/wrench_raw",
                            raw[force_idx],
                        )
                    if filtered is not None and filtered.shape[0] > force_idx:
                        self._log_vector(
                            f"{self.prefix}force_sensor/wrench_filtered",
                            filtered[force_idx],
                        )


def _wait_for_enter(prompt):
    try:
        input(prompt)
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt")
        raise SystemExit(0)


def _find_hdf5_files(data_dir, pattern):
    files = sorted(glob.glob(os.path.join(data_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No h5 files found in {data_dir} with pattern {pattern}")
    return files


def main():
    parser = argparse.ArgumentParser(
        description="Visualize data_collection_final HDF5 episodes with Rerun"
    )
    parser.add_argument("--data-dir", required=True, help="Directory containing .h5 files")
    parser.add_argument("--pattern", default="*.h5", help="Glob pattern for h5 files")
    parser.add_argument("--start", type=int, default=0, help="Start index in sorted file list")
    parser.add_argument("--end", type=int, default=None, help="End index in sorted file list (inclusive)")
    parser.add_argument("--frame-step", type=int, default=1, help="Frame stride when iterating")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames per episode")
    parser.add_argument("--idx-range", type=int, default=60, help="Visible time range for time series")
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for Enter between episodes",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--memory-limit", default=None, help="Optional Rerun memory limit, e.g. 25%")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
    )

    files = _find_hdf5_files(args.data_dir, args.pattern)
    if args.end is None or args.end >= len(files):
        end_idx = len(files) - 1
    else:
        end_idx = args.end
    start_idx = max(args.start, 0)

    logger.info("Found %s episodes in %s", len(files), args.data_dir)

    for list_idx in range(start_idx, end_idx + 1):
        h5_path = files[list_idx]
        logger.info("Loading %s", h5_path)
        episode = HDF5EpisodeReader(h5_path).load()

        rerun_logger = RerunHDF5Logger(
            prefix=f"offline/episode_{list_idx:04d}/",
            idx_range=args.idx_range,
            memory_limit=args.memory_limit,
            example_episode=episode,
        )

        max_frames = args.max_frames or episode.length
        for frame_idx in range(0, min(episode.length, max_frames), args.frame_step):
            rerun_logger.log_frame(frame_idx, episode)

        logger.info("Episode %s complete", list_idx)
        if args.wait and list_idx < end_idx:
            _wait_for_enter("Press Enter to continue, or Ctrl+C to exit...")
        elif args.wait and list_idx == end_idx:
            _wait_for_enter("All episodes processed. Press Enter to exit...")


if __name__ == "__main__":
    main()
