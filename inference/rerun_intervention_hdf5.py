import argparse
import glob
import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation as R

try:
    import h5py
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit("Missing dependency: h5py. Please install it in this environment.") from exc


os.environ["RUST_LOG"] = "error"
logger = logging.getLogger(__name__)

ACTION_LABELS = ("x", "y", "z", "qx", "qy", "qz", "qw", "gripper")
FORCE_LABELS = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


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
    return min(idx, limit - 1)


def _nearest_index(timestamps: np.ndarray | None, target: int, limit: int) -> int | None:
    if limit <= 0:
        return None
    if timestamps is None or timestamps.size == 0:
        return min(limit - 1, 0)
    insert = int(np.searchsorted(timestamps, target))
    prev_idx = max(0, min(insert - 1, limit - 1))
    next_idx = max(0, min(insert, limit - 1))
    prev_delta = abs(int(target) - int(timestamps[prev_idx]))
    next_delta = abs(int(timestamps[next_idx]) - int(target))
    return next_idx if next_delta < prev_delta else prev_idx


def _first_timestamp_us(*timestamp_arrays: np.ndarray | None) -> int:
    first_values = [int(ts[0]) for ts in timestamp_arrays if ts is not None and ts.size]
    if not first_values:
        return 0
    return min(first_values)


class InterventionEpisode:
    def __init__(self, h5_path: str | Path):
        self.h5_path = str(h5_path)
        self.h5: h5py.File | None = None
        self.control_ts: np.ndarray | None = None
        self.teleop_ts: np.ndarray | None = None
        self.camera_ts: dict[str, np.ndarray] = {}
        self.force_ts: np.ndarray | None = None

    def __enter__(self):
        self.h5 = h5py.File(self.h5_path, "r")
        if "control/timestamp_us" not in self.h5:
            raise ValueError(f"{self.h5_path} is missing /control/timestamp_us")
        self.control_ts = np.asarray(self.h5["control/timestamp_us"], dtype=np.int64)

        if "cameras" in self.h5:
            for camera_name in self.h5["cameras"].keys():
                ts_path = f"cameras/{camera_name}/timestamp_us"
                if ts_path in self.h5:
                    self.camera_ts[camera_name] = np.asarray(self.h5[ts_path], dtype=np.int64)

        if "force_sensor/timestamp_us" in self.h5:
            self.force_ts = np.asarray(self.h5["force_sensor/timestamp_us"], dtype=np.int64)
        else:
            self.force_ts = None

        if "teleop/timestamp_us" in self.h5:
            self.teleop_ts = np.asarray(self.h5["teleop/timestamp_us"], dtype=np.int64)
        else:
            self.teleop_ts = None

        return self

    def __exit__(self, exc_type, exc, tb):
        if self.h5 is not None:
            self.h5.close()
        self.h5 = None

    @property
    def length(self) -> int:
        return 0 if self.control_ts is None else int(self.control_ts.shape[0])

    @property
    def attrs(self):
        if self.h5 is None:
            return {}
        return dict(self.h5.attrs.items())

    def has(self, path: str) -> bool:
        return self.h5 is not None and path in self.h5

    def dataset(self, path: str):
        if self.h5 is None:
            raise RuntimeError("HDF5 file is not open")
        return self.h5[path]

    def control_timestamp_us(self, idx: int) -> int:
        if self.control_ts is None:
            raise RuntimeError("control timestamps not loaded")
        return int(self.control_ts[idx])


class RerunInterventionLogger:
    def __init__(self, prefix: str = "", idx_range: int | None = 120, memory_limit: str | None = None):
        self.prefix = prefix
        self.idx_range = idx_range
        self.pose_history: list[np.ndarray] = []
        self.current_chunk_index: int | None = None

        rr.init(datetime.now().strftime("Intervention_%Y%m%d_%H%M%S"))
        if memory_limit:
            rr.spawn(memory_limit=memory_limit, hide_welcome_screen=True)
        else:
            rr.spawn(hide_welcome_screen=True)

        self.setup_blueprint()

    def _make_time_view(self, origin: str):
        if self.idx_range:
            return rrb.TimeSeriesView(
                origin=origin,
                time_ranges=[
                    rrb.VisibleTimeRange(
                        "time",
                        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-float(self.idx_range)),
                        end=rrb.TimeRangeBoundary.cursor_relative(),
                    )
                ],
                plot_legend=rrb.PlotLegend(visible=True),
            )
        return rrb.TimeSeriesView(origin=origin, plot_legend=rrb.PlotLegend(visible=True))

    def setup_blueprint(self) -> None:
        image_views = [
            rrb.Spatial2DView(origin=f"{self.prefix}cameras/wrist"),
            rrb.Spatial2DView(origin=f"{self.prefix}cameras/side_1"),
            rrb.Spatial2DView(origin=f"{self.prefix}cameras/side_2"),
        ]
        series_views = [
            self._make_time_view(f"{self.prefix}control/is_human_intervention"),
            self._make_time_view(f"{self.prefix}control/policy_action_pose7"),
            self._make_time_view(f"{self.prefix}teleop/ee_pose_xyz"),
            self._make_time_view(f"{self.prefix}control/policy_force_pred"),
            self._make_time_view(f"{self.prefix}force_sensor/wrench_filtered"),
            self._make_time_view(f"{self.prefix}force_sensor/wrench_raw"),
        ]
        force_compare_views = [
            self._make_time_view(f"{self.prefix}force_compare/{label}") for label in FORCE_LABELS
        ]
        spatial_views = [
            rrb.Spatial3DView(origin=f"{self.prefix}teleop/ee_pose_3d"),
        ]

        blueprint_content = [
            rrb.Horizontal(
                contents=[
                    rrb.Vertical(contents=image_views),
                    rrb.Vertical(contents=series_views),
                    rrb.Vertical(contents=force_compare_views),
                    rrb.Vertical(contents=spatial_views),
                ]
            ),
            rr.blueprint.SelectionPanel(state=rrb.PanelState.Collapsed),
            rr.blueprint.TimePanel(state=rrb.PanelState.Collapsed),
        ]
        rr.send_blueprint(rrb.Vertical(contents=blueprint_content))

    def _log_vector(self, prefix: str, values: np.ndarray, labels: tuple[str, ...]) -> None:
        values = np.asarray(values).reshape(-1)
        for idx, label in enumerate(labels[: values.shape[0]]):
            rr.log(f"{prefix}/{label}", rr.Scalars(float(values[idx])))

    def _start_chunk_if_needed(self, chunk_index: int) -> None:
        if self.current_chunk_index is None:
            self.current_chunk_index = int(chunk_index)
            return
        if int(chunk_index) == self.current_chunk_index:
            return

        # Keep the same entity names/legends, but clear policy outputs at chunk
        # boundaries so Rerun starts new visible segments instead of connecting
        # unrelated policy chunks.
        for path in (
            f"{self.prefix}control/policy_action_pose7",
            f"{self.prefix}control/policy_force_pred",
        ):
            rr.log(path, rr.Clear(recursive=True))
        for label in FORCE_LABELS:
            rr.log(f"{self.prefix}force_compare/{label}/policy_pred", rr.Clear(recursive=True))

        self.current_chunk_index = int(chunk_index)

    def _log_camera_frame(self, camera_name: str, frame: np.ndarray) -> None:
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[2] >= 3:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame[..., :3]))
        elif frame.ndim == 2:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame))
        elif frame.ndim == 3 and frame.shape[2] == 1:
            rr.log(f"{self.prefix}cameras/{camera_name}", rr.Image(frame[..., 0]))

    def _log_ee_pose(self, matrix: np.ndarray) -> None:
        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (4, 4):
            return

        position = matrix[:3, 3]
        self._log_vector(f"{self.prefix}teleop/ee_pose_xyz", position, ("x", "y", "z"))

        try:
            quat = _normalize_quat(R.from_matrix(matrix[:3, :3]).as_quat())
        except ValueError:
            return

        pose_path = f"{self.prefix}teleop/ee_pose_3d/pose"
        self.pose_history.append(position.copy())
        rr.log(
            pose_path,
            rr.Transform3D(
                translation=position,
                rotation=rr.Quaternion(xyzw=quat),
            ),
        )
        axis_length = 0.08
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
        positions = np.asarray(self.pose_history)
        rr.log(
            f"{pose_path}/trajectory_points",
            rr.Points3D(positions=positions, colors=[100, 255, 100], radii=[0.003]),
        )
        if len(positions) > 1:
            rr.log(
                f"{pose_path}/trajectory_line",
                rr.LineStrips3D([positions], colors=[0, 255, 255], radii=[0.002]),
            )

    def _set_time(self, timeline_name: str, idx: int, timestamp_us: int, time_zero_us: int) -> None:
        rr.reset_time()
        rr.set_time(timeline_name, sequence=int(idx))
        rr.set_time("time", duration=(int(timestamp_us) - int(time_zero_us)) * 1e-6)

    def log_control_frame(self, control_idx: int, episode: InterventionEpisode, time_zero_us: int) -> None:
        ts_us = episode.control_timestamp_us(control_idx)
        self._set_time("control_idx", control_idx, ts_us, time_zero_us)
        if episode.has("control/policy_chunk_index"):
            chunk_index = int(episode.dataset("control/policy_chunk_index")[control_idx])
        else:
            chunk_index = 0
        self._start_chunk_if_needed(chunk_index)

        if episode.has("control/is_human_intervention"):
            value = bool(episode.dataset("control/is_human_intervention")[control_idx])
            rr.log(f"{self.prefix}control/is_human_intervention/value", rr.Scalars(float(value)))

        if episode.has("control/policy_action_pose7"):
            self._log_vector(
                f"{self.prefix}control/policy_action_pose7",
                episode.dataset("control/policy_action_pose7")[control_idx],
                ACTION_LABELS,
            )

        if episode.has("control/policy_force_pred"):
            policy_force = np.asarray(episode.dataset("control/policy_force_pred")[control_idx], dtype=np.float32)
            self._log_vector(f"{self.prefix}control/policy_force_pred", policy_force, FORCE_LABELS)
        else:
            policy_force = None

        ati_force = None
        if episode.has("force_sensor/wrench_filtered"):
            force_data = episode.dataset("force_sensor/wrench_filtered")
            force_idx = _nearest_index(episode.force_ts, ts_us, force_data.shape[0])
            if force_idx is not None:
                ati_force = np.asarray(force_data[force_idx], dtype=np.float32)

        if policy_force is not None and ati_force is not None:
            for axis_idx, label in enumerate(FORCE_LABELS):
                rr.log(
                    f"{self.prefix}force_compare/{label}/policy_pred",
                    rr.Scalars(float(policy_force[axis_idx])),
                )
                rr.log(
                    f"{self.prefix}force_compare/{label}/ati_filtered",
                    rr.Scalars(float(ati_force[axis_idx])),
                )

    def log_teleop_pose(self, teleop_idx: int, episode: InterventionEpisode, time_zero_us: int) -> None:
        if episode.teleop_ts is None or not episode.has("teleop/ee_pose"):
            return
        teleop_ee_pose = episode.dataset("teleop/ee_pose")
        if teleop_idx >= teleop_ee_pose.shape[0]:
            return
        ts_us = int(episode.teleop_ts[teleop_idx])
        self._set_time("teleop_idx", teleop_idx, ts_us, time_zero_us)
        self._log_ee_pose(teleop_ee_pose[teleop_idx])

    def log_control_pose_fallback(self, control_idx: int, episode: InterventionEpisode, time_zero_us: int) -> None:
        if not episode.has("control/ee_pose"):
            return
        ts_us = episode.control_timestamp_us(control_idx)
        self._set_time("control_idx", control_idx, ts_us, time_zero_us)
        self._log_ee_pose(episode.dataset("control/ee_pose")[control_idx])

    def log_force_sample(self, force_idx: int, episode: InterventionEpisode, time_zero_us: int) -> None:
        if episode.force_ts is None:
            return
        ts_us = int(episode.force_ts[force_idx])
        self._set_time("force_idx", force_idx, ts_us, time_zero_us)

        if episode.has("force_sensor/wrench_raw"):
            raw = episode.dataset("force_sensor/wrench_raw")
            if force_idx < raw.shape[0]:
                self._log_vector(f"{self.prefix}force_sensor/wrench_raw", raw[force_idx], FORCE_LABELS)

        if episode.has("force_sensor/wrench_filtered"):
            filtered = episode.dataset("force_sensor/wrench_filtered")
            if force_idx < filtered.shape[0]:
                self._log_vector(f"{self.prefix}force_sensor/wrench_filtered", filtered[force_idx], FORCE_LABELS)

    def log_camera_frame(
        self,
        camera_name: str,
        camera_idx: int,
        episode: InterventionEpisode,
        time_zero_us: int,
    ) -> None:
        if camera_name not in episode.camera_ts:
            return
        frames_path = f"cameras/{camera_name}/frames"
        if not episode.has(frames_path):
            return
        frames = episode.dataset(frames_path)
        if camera_idx >= frames.shape[0]:
            return
        ts_us = int(episode.camera_ts[camera_name][camera_idx])
        self._set_time(f"camera_{camera_name}_idx", camera_idx, ts_us, time_zero_us)
        self._log_camera_frame(camera_name, frames[camera_idx])

    def log_episode(
        self,
        episode: InterventionEpisode,
        *,
        frame_step: int = 1,
        max_frames: int | None = None,
    ) -> None:
        frame_step = max(1, int(frame_step))
        time_zero_us = _first_timestamp_us(
            episode.control_ts,
            episode.teleop_ts,
            episode.force_ts,
            *(episode.camera_ts.values()),
        )

        control_count = episode.length if max_frames is None else min(episode.length, max_frames)
        for control_idx in range(0, control_count, frame_step):
            self.log_control_frame(control_idx, episode, time_zero_us)

        if episode.teleop_ts is not None and episode.has("teleop/ee_pose"):
            teleop_count = int(episode.teleop_ts.shape[0]) if max_frames is None else min(int(episode.teleop_ts.shape[0]), max_frames)
            for teleop_idx in range(0, teleop_count, frame_step):
                self.log_teleop_pose(teleop_idx, episode, time_zero_us)
        else:
            for control_idx in range(0, control_count, frame_step):
                self.log_control_pose_fallback(control_idx, episode, time_zero_us)

        if episode.force_ts is not None:
            force_count = int(episode.force_ts.shape[0]) if max_frames is None else min(int(episode.force_ts.shape[0]), max_frames)
            for force_idx in range(0, force_count, frame_step):
                self.log_force_sample(force_idx, episode, time_zero_us)

        if episode.has("cameras"):
            for camera_name in episode.h5["cameras"].keys():
                if camera_name not in episode.camera_ts:
                    continue
                camera_count = int(episode.camera_ts[camera_name].shape[0])
                if max_frames is not None:
                    camera_count = min(camera_count, max_frames)
                for camera_idx in range(0, camera_count, frame_step):
                    self.log_camera_frame(camera_name, camera_idx, episode, time_zero_us)


def _find_hdf5_files(data_dir: str | Path, pattern: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(str(data_dir), pattern)))
    if not files:
        raise FileNotFoundError(f"No h5 files found in {data_dir} with pattern {pattern}")
    return files


def _resolve_files(args: argparse.Namespace) -> list[str]:
    if args.file:
        return [str(Path(path).expanduser().resolve()) for path in args.file]
    if args.data_dir:
        return _find_hdf5_files(args.data_dir, args.pattern)
    raise SystemExit("Provide --file or --data-dir")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize intervention-recording HDF5 episodes with Rerun"
    )
    parser.add_argument("--file", action="append", help="Specific intervention .h5 file to visualize")
    parser.add_argument("--data-dir", default=None, help="Directory containing intervention .h5 files")
    parser.add_argument("--pattern", default="*.h5", help="Glob pattern used with --data-dir")
    parser.add_argument("--start", type=int, default=0, help="Start index in sorted file list")
    parser.add_argument("--end", type=int, default=None, help="End index in sorted file list, inclusive")
    parser.add_argument("--frame-step", type=int, default=1, help="Stride applied independently to each logged source")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames/samples per source per episode")
    parser.add_argument("--idx-range", type=int, default=120, help="Visible time range in seconds for time series")
    parser.add_argument("--memory-limit", default=None, help="Optional Rerun memory limit, e.g. 25%%")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-7s  %(message)s",
    )

    files = _resolve_files(args)
    end_idx = len(files) - 1 if args.end is None or args.end >= len(files) else args.end
    start_idx = max(args.start, 0)

    logger.info("Found %s intervention episodes", len(files))
    for list_idx in range(start_idx, end_idx + 1):
        h5_path = files[list_idx]
        logger.info("Opening %s", h5_path)
        with InterventionEpisode(h5_path) as episode:
            logger.info("attrs: %s", episode.attrs)
            rerun_logger = RerunInterventionLogger(
                prefix=f"intervention/episode_{list_idx:04d}/",
                idx_range=args.idx_range,
                memory_limit=args.memory_limit,
            )

            rerun_logger.log_episode(
                episode,
                frame_step=args.frame_step,
                max_frames=args.max_frames,
            )

        logger.info("Episode %s complete", list_idx)


if __name__ == "__main__":
    main()
