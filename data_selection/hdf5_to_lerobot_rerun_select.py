#!/usr/bin/env python3
import argparse
import json
import logging
import math
import os

import h5py
import numpy as np
import pandas as pd

from hdf5_to_lerobot_multirate import (
    _build_force_chunks,
    _ensure_2d,
    _feature_spec,
    _gather_h5_files,
    _latest_indices,
    _matrix_to_pose7_sequence,
    _parse_cam_map,
    _write_mp4,
)
from rerun_hdf5 import HDF5EpisodeReader, RerunHDF5Logger


logger = logging.getLogger(__name__)


def _parse_selection_text(raw: str, episode_len: int):
    text = raw.strip()
    if not text:
        raise ValueError("Empty input")

    lowered = text.lower()
    if lowered in {"skip", "s"}:
        return {"status": "skip"}
    if lowered in {"quit", "q", "exit"}:
        return {"status": "quit"}

    for separator in (",", ":"):
        text = text.replace(separator, " ")
    parts = [part for part in text.split() if part]
    if len(parts) != 2:
        raise ValueError("Expected exactly two integers: <start_idx> <end_idx>")

    start_idx = int(parts[0])
    end_idx = int(parts[1])
    if start_idx < 0 or end_idx < 0:
        raise ValueError("Indices must be non-negative")
    if start_idx >= episode_len or end_idx >= episode_len:
        raise ValueError(f"Indices must be within [0, {episode_len - 1}]")
    if start_idx >= end_idx:
        raise ValueError("start_idx must be smaller than end_idx")

    return {
        "status": "selected",
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
    }


def _default_manifest_path(output_root: str, domain: str) -> str:
    return os.path.join(output_root, ".selection_manifests", f"{domain}.json")


def _load_manifest(path: str) -> dict[str, dict]:
    if not os.path.exists(path):
        return {}

    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    records = payload.get("episodes", [])
    manifest = {}
    for record in records:
        h5_path = os.path.abspath(record["h5_path"])
        manifest[h5_path] = record
    return manifest


def _write_manifest(path: str, ordered_records: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {
        "version": 1,
        "episodes": ordered_records,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def _ordered_manifest_records(h5_files: list[str], manifest: dict[str, dict]) -> list[dict]:
    ordered = []
    for h5_path in h5_files:
        record = manifest.get(os.path.abspath(h5_path))
        if record is not None:
            ordered.append(record)
    return ordered


def _preview_episode(
    episode_index: int,
    h5_path: str,
    frame_step: int,
    max_frames: int | None,
    idx_range: int,
    memory_limit: str | None,
):
    logger.info("Loading %s", h5_path)
    episode = HDF5EpisodeReader(h5_path).load()
    rerun_logger = RerunHDF5Logger(
        prefix=f"selection/episode_{episode_index:04d}/",
        idx_range=idx_range,
        memory_limit=memory_limit,
        example_episode=episode,
    )

    upper = episode.length if max_frames is None else min(episode.length, max_frames)
    for frame_idx in range(0, upper, frame_step):
        rerun_logger.log_frame(frame_idx, episode)

    return episode


def _prompt_for_selection(episode_index: int, total: int, h5_path: str, episode) -> dict:
    print()
    print("=" * 80)
    print(f"Episode {episode_index + 1}/{total}")
    print(h5_path)
    print(f"Teleop idx range: 0 .. {episode.length - 1}")
    print("Inspect the Rerun 'idx' timeline, then enter an inclusive frame range.")
    print("Input examples: `120 540`, `120:540`, `skip`, `quit`.")
    print("=" * 80)

    while True:
        try:
            raw = input("Selection> ")
        except KeyboardInterrupt:
            print()
            return {"status": "quit"}

        try:
            parsed = _parse_selection_text(raw, episode.length)
        except ValueError as exc:
            print(f"Invalid input: {exc}")
            continue

        if parsed["status"] != "selected":
            return parsed

        start_idx = parsed["start_idx"]
        end_idx = parsed["end_idx"]
        start_time_s = (episode.teleop_timestamp_us[start_idx] - episode.teleop_timestamp_us[0]) / 1e6
        end_time_s = (episode.teleop_timestamp_us[end_idx] - episode.teleop_timestamp_us[0]) / 1e6
        print(
            f"Selected teleop idx [{start_idx}, {end_idx}] "
            f"({start_time_s:.3f}s -> {end_time_s:.3f}s)"
        )
        return parsed


def _collect_selections(h5_files: list[str], args) -> tuple[dict[str, dict], bool]:
    manifest = _load_manifest(args.selection_manifest)
    quit_requested = False

    for episode_index, h5_path in enumerate(h5_files):
        h5_path = os.path.abspath(h5_path)
        if not args.reselect and h5_path in manifest:
            record = manifest[h5_path]
            logger.info(
                "Using existing selection for %s: %s",
                os.path.basename(h5_path),
                record.get("status"),
            )
            continue

        episode = _preview_episode(
            episode_index=episode_index,
            h5_path=h5_path,
            frame_step=args.frame_step,
            max_frames=args.max_frames,
            idx_range=args.idx_range,
            memory_limit=args.memory_limit,
        )
        parsed = _prompt_for_selection(
            episode_index=episode_index,
            total=len(h5_files),
            h5_path=h5_path,
            episode=episode,
        )
        if parsed["status"] == "quit":
            quit_requested = True
            break

        record = {
            "h5_path": h5_path,
            "teleop_length": int(episode.length),
            "status": parsed["status"],
        }
        if parsed["status"] == "selected":
            start_idx = parsed["start_idx"]
            end_idx = parsed["end_idx"]
            record.update(
                {
                    "start_idx": int(start_idx),
                    "end_idx": int(end_idx),
                    "start_timestamp_us": int(episode.teleop_timestamp_us[start_idx]),
                    "end_timestamp_us": int(episode.teleop_timestamp_us[end_idx]),
                }
            )

        manifest[h5_path] = record
        _write_manifest(args.selection_manifest, _ordered_manifest_records(h5_files, manifest))

    return manifest, quit_requested


def _count_existing_outputs(domain_root: str) -> int:
    if not os.path.exists(domain_root):
        return 0
    count = 0
    for _root, _dirs, files in os.walk(domain_root):
        count += len(files)
    return count


def _write_selection_manifest_copy(meta_root: str, ordered_records: list[dict]) -> None:
    out_path = os.path.join(meta_root, "selection_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "episodes": ordered_records}, f, indent=2, ensure_ascii=False)


def _convert_selected(h5_files: list[str], manifest: dict[str, dict], args) -> None:
    selected_records = []
    for h5_path in h5_files:
        record = manifest.get(os.path.abspath(h5_path))
        if record is not None and record.get("status") == "selected":
            selected_records.append(record)

    if not selected_records:
        logger.warning("No selected episodes found. Nothing to convert.")
        return

    cam_map = _parse_cam_map(args.cam_map)
    if not cam_map:
        raise ValueError("cam_map is empty")
    src_camera_keys = [src for src, _ in cam_map]
    if args.ref_camera not in src_camera_keys:
        raise ValueError(
            f"ref_camera '{args.ref_camera}' must appear in cam_map sources: {src_camera_keys}"
        )

    domain_root = os.path.join(args.output_root, args.domain)
    data_root = os.path.join(domain_root, "data")
    videos_root = os.path.join(domain_root, "videos")
    meta_root = os.path.join(domain_root, "meta")

    existing_file_count = _count_existing_outputs(domain_root)
    if existing_file_count > 0 and not args.overwrite:
        raise FileExistsError(
            f"Output dir already contains {existing_file_count} file(s): {domain_root}. "
            "Use --overwrite to continue."
        )

    os.makedirs(data_root, exist_ok=True)
    os.makedirs(videos_root, exist_ok=True)
    os.makedirs(meta_root, exist_ok=True)

    episodes_meta = []
    total_frames = 0
    output_fps = float(args.fps)
    if output_fps <= 0:
        raise ValueError(f"fps must be positive, got {output_fps}")
    frame_period_us = 1e6 / output_fps
    action_dim = None
    cam_shapes = {}

    state_specs = {
        "observation.state.q_cmd": _feature_spec("float32", [7], [f"q_cmd_{i}" for i in range(7)]),
        "observation.state.q": _feature_spec("float32", [7], [f"q_{i}" for i in range(7)]),
        "observation.state.ee_pose": _feature_spec(
            "float32",
            [7],
            ["ee_pose_x", "ee_pose_y", "ee_pose_z", "ee_pose_qx", "ee_pose_qy", "ee_pose_qz", "ee_pose_qw"],
            info={"pose_format": "xyz_quat_xyzw", "source_matrix_shape": [4, 4]},
        ),
        "observation.state.ee_pose_cmd": _feature_spec(
            "float32",
            [7],
            [
                "ee_pose_cmd_x",
                "ee_pose_cmd_y",
                "ee_pose_cmd_z",
                "ee_pose_cmd_qx",
                "ee_pose_cmd_qy",
                "ee_pose_cmd_qz",
                "ee_pose_cmd_qw",
            ],
            info={"pose_format": "xyz_quat_xyzw", "source_matrix_shape": [4, 4]},
        ),
        "observation.state.gripper_state": _feature_spec("float32", [1], ["gripper_state"]),
        "observation.state.wrench_raw_chunk": _feature_spec(
            "float32",
            [args.force_chunk_size * 6],
            [f"wrench_raw_chunk_{i}" for i in range(args.force_chunk_size * 6)],
            info={
                "chunk_shape": [args.force_chunk_size, 6],
                "window_s": float(args.force_window_s),
                "channel_names": ["fx", "fy", "fz", "tx", "ty", "tz"],
            },
        ),
        "observation.state.wrench_filtered_chunk": _feature_spec(
            "float32",
            [args.force_chunk_size * 6],
            [f"wrench_filtered_chunk_{i}" for i in range(args.force_chunk_size * 6)],
            info={
                "chunk_shape": [args.force_chunk_size, 6],
                "window_s": float(args.force_window_s),
                "channel_names": ["fx", "fy", "fz", "tx", "ty", "tz"],
            },
        ),
        "observation.state.wrench_chunk_valid_len": _feature_spec(
            "int64",
            [1],
            ["valid_len"],
            info={"max_valid_len": int(args.force_chunk_size)},
        ),
    }

    for output_episode_index, record in enumerate(selected_records):
        h5_path = record["h5_path"]
        with h5py.File(h5_path, "r") as f:
            if args.teleop_group not in f:
                raise KeyError(f"Missing group {args.teleop_group} in {h5_path}")
            if args.cameras_group not in f:
                raise KeyError(f"Missing group {args.cameras_group} in {h5_path}")
            if args.force_group not in f:
                raise KeyError(f"Missing group {args.force_group} in {h5_path}")

            teleop_group = f[args.teleop_group]
            cameras_group = f[args.cameras_group]
            force_group = f[args.force_group]

            teleop_ts_us = np.asarray(teleop_group["timestamp_us"], dtype=np.int64)
            start_idx = int(record["start_idx"])
            end_idx = int(record["end_idx"])
            if start_idx >= teleop_ts_us.shape[0] or end_idx >= teleop_ts_us.shape[0]:
                raise ValueError(
                    f"Stored selection out of range for {h5_path}: "
                    f"[{start_idx}, {end_idx}] vs len={teleop_ts_us.shape[0]}"
                )

            force_ts_us = np.asarray(force_group["timestamp_us"], dtype=np.int64)
            force_raw_values = _ensure_2d(
                np.asarray(force_group[args.force_key], dtype=np.float32),
                args.force_key,
            )
            force_filtered_values = _ensure_2d(
                np.asarray(force_group[args.force_filtered_key], dtype=np.float32),
                args.force_filtered_key,
            )

            q_cmd = _ensure_2d(np.asarray(teleop_group["q_cmd"], dtype=np.float32), "q_cmd")
            q = _ensure_2d(np.asarray(teleop_group["q_follower"], dtype=np.float32), "q_follower")
            ee_pose = _matrix_to_pose7_sequence(np.asarray(teleop_group["ee_pose"]), "ee_pose")
            ee_pose_cmd = _matrix_to_pose7_sequence(np.asarray(teleop_group["cmd_ee_pose"]), "cmd_ee_pose")
            gripper_state = _ensure_2d(
                np.asarray(teleop_group["gripper_state"], dtype=np.float32),
                "gripper_state",
            )

            teleop_len = teleop_ts_us.shape[0]
            for name, arr in {
                "q_cmd": q_cmd,
                "q_follower": q,
                "ee_pose": ee_pose,
                "cmd_ee_pose": ee_pose_cmd,
                "gripper_state": gripper_state,
            }.items():
                if arr.shape[0] != teleop_len:
                    raise ValueError(
                        f"{name} length mismatch in {h5_path}: {arr.shape[0]} vs {teleop_len}"
                    )

            force_len = force_ts_us.shape[0]
            for name, arr in {
                args.force_key: force_raw_values,
                args.force_filtered_key: force_filtered_values,
            }.items():
                if arr.shape[0] != force_len:
                    raise ValueError(
                        f"{name} length mismatch in {h5_path}: {arr.shape[0]} vs {force_len}"
                    )

            camera_timestamps = {}
            for src_cam in src_camera_keys:
                if src_cam not in cameras_group:
                    raise KeyError(f"Missing camera {args.cameras_group}/{src_cam} in {h5_path}")
                camera_timestamps[src_cam] = np.asarray(
                    cameras_group[src_cam]["timestamp_us"], dtype=np.int64
                )

            selected_start_us = int(teleop_ts_us[start_idx])
            selected_end_us = int(teleop_ts_us[end_idx])
            overlap_start_us = max(
                [selected_start_us, int(force_ts_us[0])] + [int(ts[0]) for ts in camera_timestamps.values()]
            )
            overlap_end_us = min(
                [selected_end_us, int(force_ts_us[-1])] + [int(ts[-1]) for ts in camera_timestamps.values()]
            )
            if overlap_start_us > overlap_end_us:
                raise ValueError(f"No overlapping time range after selection in {h5_path}")

            duration_us = float(overlap_end_us - overlap_start_us)
            episode_len = int(np.floor(duration_us / frame_period_us)) + 1
            if episode_len <= 0:
                raise ValueError(f"No frames fit inside selected window in {h5_path}")

            master_ts_us = np.round(
                overlap_start_us + np.arange(episode_len, dtype=np.float64) * frame_period_us
            ).astype(np.int64)
            master_ts_us = np.clip(master_ts_us, overlap_start_us, overlap_end_us)
            if master_ts_us.size == 0:
                raise ValueError(f"Failed to build uniform {output_fps:.3f}Hz timeline in {h5_path}")

            teleop_indices = _latest_indices(teleop_ts_us, master_ts_us)
            force_raw_chunks, force_valid_len = _build_force_chunks(
                force_values=force_raw_values,
                force_timestamps_us=force_ts_us,
                target_timestamps_us=master_ts_us,
                chunk_size=args.force_chunk_size,
            )
            force_filtered_chunks, force_filtered_valid_len = _build_force_chunks(
                force_values=force_filtered_values,
                force_timestamps_us=force_ts_us,
                target_timestamps_us=master_ts_us,
                chunk_size=args.force_chunk_size,
            )
            if not np.array_equal(force_valid_len, force_filtered_valid_len):
                raise ValueError("Force chunk valid lengths differ between raw and filtered signals")

            q_cmd_rows = q_cmd[teleop_indices]
            q_rows = q[teleop_indices]
            ee_pose_rows = ee_pose[teleop_indices]
            ee_pose_cmd_rows = ee_pose_cmd[teleop_indices]
            gripper_state_rows = gripper_state[teleop_indices]
            action_rows = np.concatenate([ee_pose_cmd_rows, gripper_state_rows], axis=1).astype(np.float32)
            timestamps_s = ((master_ts_us - master_ts_us[0]).astype(np.float64) / 1e6).astype(np.float32)

            episode_len = master_ts_us.shape[0]
            total_frames += episode_len
            if action_dim is None:
                action_dim = int(action_rows.shape[1])
            elif action_dim != int(action_rows.shape[1]):
                raise ValueError(
                    f"Action dim mismatch: expected {action_dim}, got {action_rows.shape[1]} in {h5_path}"
                )

            episode_chunk = output_episode_index // args.chunk_size
            data_dir = os.path.join(data_root, f"chunk-{episode_chunk:03d}")
            os.makedirs(data_dir, exist_ok=True)
            parquet_path = os.path.join(data_dir, f"episode_{output_episode_index:06d}.parquet")

            df = pd.DataFrame(
                {
                    "action": [action_rows[i] for i in range(episode_len)],
                    "timestamp": timestamps_s,
                    "frame_index": np.arange(episode_len, dtype=np.int64),
                    "episode_index": np.full(episode_len, output_episode_index, dtype=np.int64),
                    "index": np.arange(episode_len, dtype=np.int64),
                    "task_index": np.zeros(episode_len, dtype=np.int64),
                    "observation.state.q_cmd": [q_cmd_rows[i] for i in range(episode_len)],
                    "observation.state.q": [q_rows[i] for i in range(episode_len)],
                    "observation.state.ee_pose": [ee_pose_rows[i] for i in range(episode_len)],
                    "observation.state.ee_pose_cmd": [ee_pose_cmd_rows[i] for i in range(episode_len)],
                    "observation.state.gripper_state": [gripper_state_rows[i] for i in range(episode_len)],
                    "observation.state.wrench_raw_chunk": force_raw_chunks,
                    "observation.state.wrench_filtered_chunk": force_filtered_chunks,
                    "observation.state.wrench_chunk_valid_len": force_valid_len,
                }
            )
            df.to_parquet(parquet_path, index=False)

            for src_cam, dst_cam in cam_map:
                frames = np.asarray(cameras_group[src_cam]["frames"])
                if frames.shape[0] != camera_timestamps[src_cam].shape[0]:
                    raise ValueError(
                        f"Camera length mismatch for {src_cam} in {h5_path}: "
                        f"frames {frames.shape[0]} vs timestamps {camera_timestamps[src_cam].shape[0]}"
                    )
                aligned_indices = _latest_indices(camera_timestamps[src_cam], master_ts_us)
                aligned_frames = frames[aligned_indices]
                if aligned_frames.shape[0] != episode_len:
                    raise ValueError(
                        f"Aligned frame length mismatch for {src_cam} in {h5_path}: "
                        f"{aligned_frames.shape[0]} vs {episode_len}"
                    )

                if dst_cam in cam_shapes:
                    if tuple(cam_shapes[dst_cam]) != tuple(aligned_frames.shape[1:]):
                        raise ValueError(
                            f"Camera shape mismatch for {dst_cam}: "
                            f"expected {cam_shapes[dst_cam]} got {aligned_frames.shape[1:]}"
                        )
                else:
                    cam_shapes[dst_cam] = aligned_frames.shape[1:]

                video_dir = os.path.join(videos_root, dst_cam, f"chunk-{episode_chunk:03d}")
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, f"episode_{output_episode_index:06d}.mp4")
                _write_mp4(aligned_frames, video_path, output_fps)

        episodes_meta.append(
            {
                "episode_index": output_episode_index,
                "tasks": [args.task_name],
                "length": int(episode_len),
            }
        )
        logger.info(
            "[%s/%s] wrote %s -> episode_%06d",
            output_episode_index + 1,
            len(selected_records),
            h5_path,
            output_episode_index,
        )

    tasks_path = os.path.join(meta_root, "tasks.jsonl")
    with open(tasks_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"task_index": 0, "task": args.task_name}) + "\n")

    episodes_path = os.path.join(meta_root, "episodes.jsonl")
    with open(episodes_path, "w", encoding="utf-8") as f:
        for item in episodes_meta:
            f.write(json.dumps(item) + "\n")

    _write_selection_manifest_copy(meta_root, selected_records)

    total_chunks = int(math.ceil(len(episodes_meta) / float(args.chunk_size)))
    features = {
        "action": _feature_spec(
            "float32",
            [int(action_dim)],
            [
                "ee_pose_cmd_x",
                "ee_pose_cmd_y",
                "ee_pose_cmd_z",
                "ee_pose_cmd_qx",
                "ee_pose_cmd_qy",
                "ee_pose_cmd_qz",
                "ee_pose_cmd_qw",
                "gripper_state",
            ],
            info={"action_source": "ee_pose_cmd_plus_gripper_state", "pose_format": "xyz_quat_xyzw"},
        ),
        "timestamp": _feature_spec("float32", [1], None),
        "frame_index": _feature_spec("int64", [1], None),
        "episode_index": _feature_spec("int64", [1], None),
        "index": _feature_spec("int64", [1], None),
        "task_index": _feature_spec("int64", [1], None),
    }
    features.update(state_specs)

    for cam_name, shape in cam_shapes.items():
        features[cam_name] = _feature_spec(
            "video",
            [int(shape[0]), int(shape[1]), int(shape[2])],
            ["height", "width", "channels"],
            info={
                "video.height": int(shape[0]),
                "video.width": int(shape[1]),
                "video.codec": "libx264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": float(output_fps),
                "video.channels": int(shape[2]),
                "has_audio": False,
            },
        )

    info = {
        "codebase_version": "v3.0",
        "robot_type": "franka_fr3",
        "total_episodes": len(episodes_meta),
        "total_frames": int(total_frames),
        "total_tasks": 1,
        "chunks_size": int(args.chunk_size),
        "total_chunks": total_chunks,
        "fps": float(output_fps),
        "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/episode_{episode_index:06d}.mp4",
        "features": features,
    }
    with open(os.path.join(meta_root, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    logger.info(
        "Done. Wrote %s selected episode(s) into %s",
        len(episodes_meta),
        domain_root,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Preview HDF5 episodes in Rerun, select start/end idx, then convert to LeRobot format."
    )
    parser.add_argument(
        "--input-dir",
        nargs="+",
        required=True,
        help="One or more directories or files containing .h5/.hdf5 episodes",
    )
    parser.add_argument("--output-root", required=True, help="Output root for LeRobot dataset")
    parser.add_argument("--domain", required=True, help="Dataset domain name under output root")
    parser.add_argument("--task-name", default="task_0", help="Task name stored in tasks.jsonl")
    parser.add_argument(
        "--cam-map",
        default="side_1=side_1,side_2=side_2,wrist=wrist",
        help="Comma-separated camera mapping: h5_key=video_key",
    )
    parser.add_argument(
        "--ref-camera",
        default="side_1",
        help="Reference camera key under cameras/ used as the 30Hz master timeline",
    )
    parser.add_argument("--teleop-group", default="teleop", help="HDF5 group for teleop data")
    parser.add_argument("--cameras-group", default="cameras", help="HDF5 group for camera data")
    parser.add_argument("--force-group", default="force_sensor", help="HDF5 group for force data")
    parser.add_argument(
        "--force-key",
        default="wrench_raw",
        help="Dataset key under force-group for the raw 6D wrench signal",
    )
    parser.add_argument(
        "--force-filtered-key",
        default="wrench_filtered",
        help="Dataset key under force-group for the filtered 6D wrench signal",
    )
    parser.add_argument(
        "--force-window-s",
        type=float,
        default=0.5,
        help="Semantic window size for each force chunk, stored in metadata only",
    )
    parser.add_argument(
        "--force-chunk-size",
        type=int,
        default=60,
        help="Number of raw force samples kept per output frame",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Fixed output FPS used to build the uniform video/state timeline",
    )
    parser.add_argument("--chunk-size", type=int, default=1000, help="Episodes per output chunk directory")
    parser.add_argument("--limit", type=int, default=None, help="Only inspect the first N episodes")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory")
    parser.add_argument(
        "--selection-manifest",
        default=None,
        help="Path to save/load manual episode selections. Defaults to output-root/.selection_manifests/<domain>.json",
    )
    parser.add_argument(
        "--reselect",
        action="store_true",
        help="Ignore any existing manifest entries and ask again for every episode",
    )
    parser.add_argument("--frame-step", type=int, default=1, help="Frame stride when logging to Rerun")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max frames to log per episode")
    parser.add_argument("--idx-range", type=int, default=120, help="Visible time range for time series in Rerun")
    parser.add_argument("--memory-limit", default=None, help="Optional Rerun memory limit, e.g. 25%%")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s")

    if args.frame_step <= 0:
        raise ValueError(f"frame_step must be positive, got {args.frame_step}")

    h5_files = _gather_h5_files(args.input_dir)
    if args.limit is not None:
        h5_files = h5_files[: args.limit]
    logger.info("Found %s episode file(s)", len(h5_files))

    if args.selection_manifest is None:
        args.selection_manifest = _default_manifest_path(args.output_root, args.domain)
    args.selection_manifest = os.path.abspath(args.selection_manifest)
    logger.info("Selection manifest: %s", args.selection_manifest)

    manifest, quit_requested = _collect_selections(h5_files, args)
    ordered_records = _ordered_manifest_records(h5_files, manifest)
    selected_count = sum(1 for record in ordered_records if record.get("status") == "selected")
    skipped_count = sum(1 for record in ordered_records if record.get("status") == "skip")
    logger.info(
        "Selection summary: %s selected, %s skipped, %s total recorded",
        selected_count,
        skipped_count,
        len(ordered_records),
    )

    if quit_requested:
        logger.info("Selection interrupted by user. Converting the selected episodes collected so far.")

    _convert_selected(h5_files, manifest, args)


if __name__ == "__main__":
    main()
