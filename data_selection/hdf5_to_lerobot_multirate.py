#!/usr/bin/env python3
import argparse
import glob
import json
import math
import os
import re
import sys
import subprocess

import cv2
import h5py
import numpy as np
import pandas as pd
import yaml


def _parse_cam_map(value):
    mapping = []
    for item in value.split(','):
        item = item.strip()
        if not item:
            continue
        if '=' in item:
            src, dst = item.split('=', 1)
        else:
            src = item
            dst = item
        mapping.append((src.strip(), dst.strip()))
    return mapping


def _parse_int_tuple(value, expected_len, name, allow_none=False):
    if isinstance(value, str):
        parts = [part.strip() for part in re.split(r'[,\sxX*:]+', value) if part.strip()]
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        raise ValueError(f'{name} must be a string or a list/tuple, got {type(value).__name__}')

    if len(parts) != expected_len:
        raise ValueError(
            f'{name} must contain exactly {expected_len} integers, got {len(parts)} from: {value!r}'
        )

    parsed = []
    for part in parts:
        if part is None:
            if allow_none:
                parsed.append(None)
                continue
            raise ValueError(f'{name} must contain integers only, got None in: {value!r}')
        if isinstance(part, str):
            stripped = part.strip()
            if allow_none and stripped.lower() in {'none', 'null'}:
                parsed.append(None)
                continue
            part = stripped
        try:
            parsed.append(int(part))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{name} must contain integers only, got: {value!r}') from exc
    return tuple(parsed)


def _parse_crop_box(value, name='video_crop', allow_open_ended=False):
    if value is None:
        return None
    y0, y1, x0, x1 = _parse_int_tuple(value, 4, name, allow_none=allow_open_ended)
    if y0 is None:
        y0 = 0
    if x0 is None:
        x0 = 0
    if y0 < 0 or x0 < 0:
        raise ValueError(f'{name} coordinates must be non-negative, got {value!r}')
    if y1 is not None and y1 <= y0:
        raise ValueError(f'{name} must satisfy y1 > y0, got {value!r}')
    if x1 is not None and x1 <= x0:
        raise ValueError(f'{name} must satisfy x1 > x0, got {value!r}')
    return x0, y0, x1, y1


def _parse_video_size(value, name='video_size'):
    if value is None:
        return None
    width, height = _parse_int_tuple(value, 2, name)
    if width <= 0 or height <= 0:
        raise ValueError(f'{name} must be positive, got {value!r}')
    return width, height


def _crop_box_to_y0y1x0x1(crop_box):
    if crop_box is None:
        return None
    x0, y0, x1, y1 = crop_box
    return [y0, y1, x0, x1]


def _resolve_crop_box(crop_box, frame_height, frame_width, name):
    if crop_box is None:
        return None
    x0, y0, x1, y1 = crop_box
    if x1 is None:
        x1 = frame_width
    if y1 is None:
        y1 = frame_height
    if x1 > frame_width or y1 > frame_height:
        raise ValueError(
            f'{name} is out of bounds for frames with shape {(frame_height, frame_width)}: '
            f'{_crop_box_to_y0y1x0x1((x0, y0, x1, y1))}'
        )
    return x0, y0, x1, y1


def _parse_video_transform_entry(raw, name):
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f'{name} must be a mapping, got {type(raw).__name__}')
    return {
        'crop': _parse_crop_box(raw.get('crop'), f'{name}.crop', allow_open_ended=True),
        'output_size': _parse_video_size(raw.get('output_size'), f'{name}.output_size'),
    }


def _load_video_config(path):
    if path is None:
        return {
            'defaults': {'crop': None, 'output_size': None},
            'cameras': {},
        }

    with open(path, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f'video_config must load to a mapping, got {type(raw).__name__}')

    defaults = _parse_video_transform_entry(raw.get('defaults'), 'defaults')
    cameras_raw = raw.get('cameras') or {}
    cameras = {}

    if isinstance(cameras_raw, list):
        for idx, item in enumerate(cameras_raw):
            if not isinstance(item, dict):
                raise ValueError(
                    f'cameras[{idx}] in video_config must be a mapping, got {type(item).__name__}'
                )
            cam_name = item.get('name')
            if not cam_name:
                raise ValueError(f'cameras[{idx}] in video_config is missing a camera name')
            cameras[str(cam_name)] = _parse_video_transform_entry(item, f'cameras[{cam_name}]')
    elif isinstance(cameras_raw, dict):
        for cam_name, item in cameras_raw.items():
            cameras[str(cam_name)] = _parse_video_transform_entry(item, f'cameras[{cam_name}]')
    else:
        raise ValueError(
            f'video_config cameras must be a list or mapping, got {type(cameras_raw).__name__}'
        )

    return {
        'defaults': defaults,
        'cameras': cameras,
    }


def _get_camera_video_transform(video_config, src_cam, dst_cam):
    cameras = video_config['cameras']
    if src_cam in cameras:
        return cameras[src_cam]
    if dst_cam in cameras:
        return cameras[dst_cam]
    return {}


def _gather_h5_files(inputs):
    files = []
    for item in inputs:
        if os.path.isfile(item):
            if item.endswith(('.h5', '.hdf5')):
                files.append(os.path.abspath(item))
            continue
        if not os.path.isdir(item):
            raise FileNotFoundError(f'Input path not found: {item}')
        for pattern in ('*.h5', '*.hdf5'):
            files.extend(glob.glob(os.path.join(item, '**', pattern), recursive=True))
    files = sorted(set(os.path.abspath(path) for path in files))
    if not files:
        raise FileNotFoundError(f'No .h5/.hdf5 files found in: {inputs}')
    return files


def _infer_fps_from_us(timestamps_us, fallback_fps):
    if timestamps_us is None or len(timestamps_us) < 2:
        return float(fallback_fps)
    diffs_us = np.diff(np.asarray(timestamps_us, dtype=np.float64))
    diffs_us = diffs_us[np.isfinite(diffs_us) & (diffs_us > 0)]
    if diffs_us.size == 0:
        return float(fallback_fps)
    fps = 1e6 / np.median(diffs_us)
    if not np.isfinite(fps) or fps <= 0:
        return float(fallback_fps)
    return float(fps)


def _write_mp4(frames, out_path, fps):
    if frames.dtype != np.uint8:
        frames = np.clip(frames, 0, 255).astype(np.uint8)

    height, width = frames.shape[1], frames.shape[2]
    cmd = [
        'ffmpeg', '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}',
        '-pix_fmt', 'rgb24',
        '-r', str(fps),
        '-i', '-',
        '-c:v', 'libx264',
        '-crf', '18',
        '-preset', 'medium',
        '-pix_fmt', 'yuv420p',
        out_path,
    ]

    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        proc.stdin.write(frames.tobytes())
        proc.stdin.close()
        stderr = proc.stderr.read()
        proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f'FFmpeg failed: {stderr.decode()}')
    except FileNotFoundError:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f'Failed to open video writer: {out_path}')
        for frame in frames:
            writer.write(frame[..., ::-1])
        writer.release()


def _transform_video_frames(frames, crop_box=None, output_size=None):
    frames = np.asarray(frames)
    if frames.ndim != 4:
        raise ValueError(f'Expected video frames with shape (N, H, W, C), got {frames.shape}')

    if crop_box is not None:
        left, top, right, bottom = crop_box
        frames = frames[:, top:bottom, left:right, :]

    if output_size is not None:
        target_width, target_height = output_size
        resized_frames = np.empty(
            (frames.shape[0], target_height, target_width, frames.shape[3]),
            dtype=frames.dtype,
        )
        for idx, frame in enumerate(frames):
            resized_frames[idx] = cv2.resize(
                frame,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
        frames = resized_frames

    return np.ascontiguousarray(frames)


def _latest_indices(source_timestamps_us, target_timestamps_us):
    source_timestamps_us = np.asarray(source_timestamps_us, dtype=np.int64)
    target_timestamps_us = np.asarray(target_timestamps_us, dtype=np.int64)
    if source_timestamps_us.ndim != 1 or source_timestamps_us.size == 0:
        raise ValueError('source_timestamps_us must be a non-empty 1D array')
    indices = np.searchsorted(source_timestamps_us, target_timestamps_us, side='right') - 1
    return np.clip(indices, 0, source_timestamps_us.shape[0] - 1)


def _ensure_2d(arr, name):
    arr = np.asarray(arr)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f'{name} must be 2D after reshape, got shape {arr.shape}')
    return arr


def _rotation_matrix_to_quaternion_xyzw(rotations):
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.ndim != 3 or rotations.shape[1:] != (3, 3):
        raise ValueError(f'rotations must have shape (N, 3, 3), got {rotations.shape}')

    m00 = rotations[:, 0, 0]
    m01 = rotations[:, 0, 1]
    m02 = rotations[:, 0, 2]
    m10 = rotations[:, 1, 0]
    m11 = rotations[:, 1, 1]
    m12 = rotations[:, 1, 2]
    m20 = rotations[:, 2, 0]
    m21 = rotations[:, 2, 1]
    m22 = rotations[:, 2, 2]

    quat = np.empty((rotations.shape[0], 4), dtype=np.float64)
    trace = m00 + m11 + m22

    mask_trace = trace > 0.0
    if np.any(mask_trace):
        s = 2.0 * np.sqrt(trace[mask_trace] + 1.0)
        quat[mask_trace, 0] = (m21[mask_trace] - m12[mask_trace]) / s
        quat[mask_trace, 1] = (m02[mask_trace] - m20[mask_trace]) / s
        quat[mask_trace, 2] = (m10[mask_trace] - m01[mask_trace]) / s
        quat[mask_trace, 3] = 0.25 * s

    mask_x = (~mask_trace) & (m00 > m11) & (m00 > m22)
    if np.any(mask_x):
        s = 2.0 * np.sqrt(1.0 + m00[mask_x] - m11[mask_x] - m22[mask_x])
        quat[mask_x, 0] = 0.25 * s
        quat[mask_x, 1] = (m01[mask_x] + m10[mask_x]) / s
        quat[mask_x, 2] = (m02[mask_x] + m20[mask_x]) / s
        quat[mask_x, 3] = (m21[mask_x] - m12[mask_x]) / s

    mask_y = (~mask_trace) & (~mask_x) & (m11 > m22)
    if np.any(mask_y):
        s = 2.0 * np.sqrt(1.0 + m11[mask_y] - m00[mask_y] - m22[mask_y])
        quat[mask_y, 0] = (m01[mask_y] + m10[mask_y]) / s
        quat[mask_y, 1] = 0.25 * s
        quat[mask_y, 2] = (m12[mask_y] + m21[mask_y]) / s
        quat[mask_y, 3] = (m02[mask_y] - m20[mask_y]) / s

    mask_z = (~mask_trace) & (~mask_x) & (~mask_y)
    if np.any(mask_z):
        s = 2.0 * np.sqrt(1.0 + m22[mask_z] - m00[mask_z] - m11[mask_z])
        quat[mask_z, 0] = (m02[mask_z] + m20[mask_z]) / s
        quat[mask_z, 1] = (m12[mask_z] + m21[mask_z]) / s
        quat[mask_z, 2] = 0.25 * s
        quat[mask_z, 3] = (m10[mask_z] - m01[mask_z]) / s

    norms = np.linalg.norm(quat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    quat = quat / norms
    return quat.astype(np.float32)


def _matrix_to_pose7_sequence(arr, name):
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (4, 4):
        raise ValueError(f'{name} must have shape (N, 4, 4), got {arr.shape}')
    pos = arr[:, :3, 3]
    quat = _rotation_matrix_to_quaternion_xyzw(arr[:, :3, :3])
    return np.concatenate([pos, quat], axis=1).astype(np.float32, copy=False)


def _build_force_chunks(force_values, force_timestamps_us, target_timestamps_us, chunk_size):
    force_values = _ensure_2d(np.asarray(force_values, dtype=np.float32), 'force_values')
    force_timestamps_us = np.asarray(force_timestamps_us, dtype=np.int64)
    target_timestamps_us = np.asarray(target_timestamps_us, dtype=np.int64)
    if force_values.shape[0] != force_timestamps_us.shape[0]:
        raise ValueError(
            f'Force length mismatch: values {force_values.shape[0]} vs timestamps {force_timestamps_us.shape[0]}'
        )
    if chunk_size <= 0:
        raise ValueError(f'chunk_size must be positive, got {chunk_size}')

    force_dim = force_values.shape[1]
    end_indices = np.searchsorted(force_timestamps_us, target_timestamps_us, side='right')
    chunks = []
    valid_lengths = np.zeros(target_timestamps_us.shape[0], dtype=np.int64)

    for row_idx, end_idx in enumerate(end_indices):
        start_idx = max(0, end_idx - chunk_size)
        chunk = force_values[start_idx:end_idx]
        valid_len = int(chunk.shape[0])
        valid_lengths[row_idx] = valid_len

        if valid_len == 0:
            padded = np.zeros((chunk_size, force_dim), dtype=np.float32)
        elif valid_len < chunk_size:
            pad = np.repeat(chunk[:1], chunk_size - valid_len, axis=0)
            padded = np.concatenate([pad, chunk], axis=0)
        else:
            padded = chunk

        chunks.append(padded.reshape(chunk_size * force_dim).astype(np.float32, copy=False))

    return chunks, valid_lengths


def _feature_spec(dtype, shape, names=None, info=None):
    spec = {
        'dtype': dtype,
        'shape': list(shape),
        'names': names,
    }
    if info is not None:
        spec['info'] = info
    return spec


def main():
    parser = argparse.ArgumentParser(
        description='Convert multi-rate HDF5 episodes to LeRobot-style parquet + mp4'
    )
    parser.add_argument(
        '--input-dir',
        nargs='+',
        required=True,
        help='One or more directories or files containing .h5/.hdf5 episodes',
    )
    parser.add_argument('--output-root', required=True, help='Output root for LeRobot dataset')
    parser.add_argument('--domain', required=True, help='Dataset domain name under output root')
    parser.add_argument('--task-name', default='task_0', help='Task name stored in tasks.jsonl')
    parser.add_argument(
        '--cam-map',
        default='side_1=side_1,side_2=side_2,wrist=wrist',
        help='Comma-separated camera mapping: h5_key=video_key',
    )
    parser.add_argument(
        '--ref-camera',
        default='side_1',
        help='Reference camera key under cameras/ used as the 30Hz master timeline',
    )
    parser.add_argument('--teleop-group', default='teleop', help='HDF5 group for teleop data')
    parser.add_argument('--cameras-group', default='cameras', help='HDF5 group for camera data')
    parser.add_argument('--force-group', default='force_sensor', help='HDF5 group for force data')
    parser.add_argument(
        '--force-key',
        default='wrench_raw',
        help='Dataset key under force-group for the raw 6D wrench signal',
    )
    parser.add_argument(
        '--force-filtered-key',
        default='wrench_filtered',
        help='Dataset key under force-group for the filtered 6D wrench signal',
    )
    parser.add_argument(
        '--force-window-s',
        type=float,
        default=0.5,
        help='Semantic window size for each force chunk, stored in metadata only',
    )
    parser.add_argument(
        '--force-chunk-size',
        type=int,
        default=60,
        help='Number of raw force samples kept per 30Hz frame',
    )
    parser.add_argument('--fps', type=float, default=30.0, help='Fixed output FPS used to build the uniform video/state timeline')
    parser.add_argument(
        '--video-crop',
        default=None,
        help='Global default crop as y0,y1,x0,x1 in source pixels, matching collection config style',
    )
    parser.add_argument(
        '--video-size',
        default=None,
        help='Global default output video size formatted as width,height, e.g. 256,192',
    )
    parser.add_argument(
        '--video-config',
        default=None,
        help='YAML config with per-camera crop/output_size, keyed by camera name or cameras list',
    )
    parser.add_argument('--chunk-size', type=int, default=1000, help='Episodes per output chunk directory')
    parser.add_argument('--limit', type=int, default=None, help='Only convert the first N episodes')
    parser.add_argument('--overwrite', action='store_true', help='Allow writing into an existing output directory')
    args = parser.parse_args()

    cam_map = _parse_cam_map(args.cam_map)
    if not cam_map:
        raise ValueError('cam_map is empty')
    src_camera_keys = [src for src, _ in cam_map]
    if args.ref_camera not in src_camera_keys:
        raise ValueError(
            f"ref_camera '{args.ref_camera}' must appear in cam_map sources: {src_camera_keys}"
        )

    h5_files = _gather_h5_files(args.input_dir)
    if args.limit is not None:
        h5_files = h5_files[: args.limit]
    print(f'Found {len(h5_files)} episode files.')

    domain_root = os.path.join(args.output_root, args.domain)
    data_root = os.path.join(domain_root, 'data')
    videos_root = os.path.join(domain_root, 'videos')
    meta_root = os.path.join(domain_root, 'meta')

    if os.path.exists(domain_root) and os.listdir(domain_root) and not args.overwrite:
        raise FileExistsError(
            f'Output dir not empty: {domain_root}. Use --overwrite to continue.'
        )

    os.makedirs(data_root, exist_ok=True)
    os.makedirs(videos_root, exist_ok=True)
    os.makedirs(meta_root, exist_ok=True)

    episodes_meta = []
    total_frames = 0
    output_fps = float(args.fps)
    if output_fps <= 0:
        raise ValueError(f'fps must be positive, got {output_fps}')
    frame_period_us = 1e6 / output_fps
    video_crop = _parse_crop_box(args.video_crop)
    video_size = _parse_video_size(args.video_size)
    video_config = _load_video_config(args.video_config)
    action_dim = None
    cam_shapes = {}
    cam_transform_specs = {}
    state_specs = {
        'observation.state.q_cmd': _feature_spec('float32', [7], [f'q_cmd_{i}' for i in range(7)]),
        'observation.state.q': _feature_spec('float32', [7], [f'q_{i}' for i in range(7)]),
        'observation.state.ee_pose': _feature_spec(
            'float32',
            [7],
            ['ee_pose_x', 'ee_pose_y', 'ee_pose_z', 'ee_pose_qx', 'ee_pose_qy', 'ee_pose_qz', 'ee_pose_qw'],
            info={'pose_format': 'xyz_quat_xyzw', 'source_matrix_shape': [4, 4]},
        ),
        'observation.state.ee_pose_cmd': _feature_spec(
            'float32',
            [7],
            [
                'ee_pose_cmd_x',
                'ee_pose_cmd_y',
                'ee_pose_cmd_z',
                'ee_pose_cmd_qx',
                'ee_pose_cmd_qy',
                'ee_pose_cmd_qz',
                'ee_pose_cmd_qw',
            ],
            info={'pose_format': 'xyz_quat_xyzw', 'source_matrix_shape': [4, 4]},
        ),
        'observation.state.gripper_state': _feature_spec(
            'float32',
            [1],
            ['gripper_state'],
        ),
        'observation.state.wrench_raw_chunk': _feature_spec(
            'float32',
            [args.force_chunk_size * 6],
            [f'wrench_raw_chunk_{i}' for i in range(args.force_chunk_size * 6)],
            info={
                'chunk_shape': [args.force_chunk_size, 6],
                'window_s': float(args.force_window_s),
                'channel_names': ['fx', 'fy', 'fz', 'tx', 'ty', 'tz'],
            },
        ),
        'observation.state.wrench_filtered_chunk': _feature_spec(
            'float32',
            [args.force_chunk_size * 6],
            [f'wrench_filtered_chunk_{i}' for i in range(args.force_chunk_size * 6)],
            info={
                'chunk_shape': [args.force_chunk_size, 6],
                'window_s': float(args.force_window_s),
                'channel_names': ['fx', 'fy', 'fz', 'tx', 'ty', 'tz'],
            },
        ),
        'observation.state.wrench_chunk_valid_len': _feature_spec(
            'int64',
            [1],
            ['valid_len'],
            info={
                'max_valid_len': int(args.force_chunk_size),
            },
        ),
    }

    for episode_index, h5_path in enumerate(h5_files):
        with h5py.File(h5_path, 'r') as f:
            if args.teleop_group not in f:
                raise KeyError(f'Missing group {args.teleop_group} in {h5_path}')
            if args.cameras_group not in f:
                raise KeyError(f'Missing group {args.cameras_group} in {h5_path}')
            if args.force_group not in f:
                raise KeyError(f'Missing group {args.force_group} in {h5_path}')

            teleop_group = f[args.teleop_group]
            cameras_group = f[args.cameras_group]
            force_group = f[args.force_group]

            teleop_ts_us = np.asarray(teleop_group['timestamp_us'], dtype=np.int64)
            force_ts_us = np.asarray(force_group['timestamp_us'], dtype=np.int64)
            force_raw_values = _ensure_2d(
                np.asarray(force_group[args.force_key], dtype=np.float32),
                args.force_key,
            )
            force_filtered_values = _ensure_2d(
                np.asarray(force_group[args.force_filtered_key], dtype=np.float32),
                args.force_filtered_key,
            )

            q_cmd = _ensure_2d(np.asarray(teleop_group['q_cmd'], dtype=np.float32), 'q_cmd')
            q = _ensure_2d(np.asarray(teleop_group['q_follower'], dtype=np.float32), 'q_follower')
            ee_pose = _matrix_to_pose7_sequence(np.asarray(teleop_group['ee_pose']), 'ee_pose')
            ee_pose_cmd = _matrix_to_pose7_sequence(np.asarray(teleop_group['cmd_ee_pose']), 'cmd_ee_pose')
            gripper_state = _ensure_2d(
                np.asarray(teleop_group['gripper_state'], dtype=np.float32),
                'gripper_state',
            )

            teleop_len = teleop_ts_us.shape[0]
            for name, arr in {
                'q_cmd': q_cmd,
                'q_follower': q,
                'ee_pose': ee_pose,
                'cmd_ee_pose': ee_pose_cmd,
                'gripper_state': gripper_state,
            }.items():
                if arr.shape[0] != teleop_len:
                    raise ValueError(
                        f'{name} length mismatch in {h5_path}: {arr.shape[0]} vs {teleop_len}'
                    )

            force_len = force_ts_us.shape[0]
            for name, arr in {
                args.force_key: force_raw_values,
                args.force_filtered_key: force_filtered_values,
            }.items():
                if arr.shape[0] != force_len:
                    raise ValueError(
                        f'{name} length mismatch in {h5_path}: {arr.shape[0]} vs {force_len}'
                    )

            camera_timestamps = {}
            for src_cam in src_camera_keys:
                if src_cam not in cameras_group:
                    raise KeyError(f'Missing camera {args.cameras_group}/{src_cam} in {h5_path}')
                camera_timestamps[src_cam] = np.asarray(
                    cameras_group[src_cam]['timestamp_us'], dtype=np.int64
                )

            overlap_start_us = max(
                [int(teleop_ts_us[0]), int(force_ts_us[0])] + [int(ts[0]) for ts in camera_timestamps.values()]
            )
            overlap_end_us = min(
                [int(teleop_ts_us[-1]), int(force_ts_us[-1])] + [int(ts[-1]) for ts in camera_timestamps.values()]
            )
            if overlap_start_us > overlap_end_us:
                raise ValueError(f'No overlapping time range across streams in {h5_path}')

            duration_us = float(overlap_end_us - overlap_start_us)
            episode_len = int(np.floor(duration_us / frame_period_us)) + 1
            if episode_len <= 0:
                raise ValueError(f'No frames fit inside overlap window in {h5_path}')

            master_ts_us = np.round(
                overlap_start_us + np.arange(episode_len, dtype=np.float64) * frame_period_us
            ).astype(np.int64)
            master_ts_us = np.clip(master_ts_us, overlap_start_us, overlap_end_us)
            if master_ts_us.size == 0:
                raise ValueError(f'Failed to build uniform {output_fps:.3f}Hz timeline in {h5_path}')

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
                raise ValueError('Force chunk valid lengths differ between raw and filtered signals')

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
                    f'Action dim mismatch: expected {action_dim}, got {action_rows.shape[1]} in {h5_path}'
                )

            episode_chunk = episode_index // args.chunk_size
            data_dir = os.path.join(data_root, f'chunk-{episode_chunk:03d}')
            os.makedirs(data_dir, exist_ok=True)
            parquet_path = os.path.join(data_dir, f'episode_{episode_index:06d}.parquet')

            data_dict = {
                'action': [action_rows[i] for i in range(episode_len)],
                'timestamp': timestamps_s,
                'frame_index': np.arange(episode_len, dtype=np.int64),
                'episode_index': np.full(episode_len, episode_index, dtype=np.int64),
                'index': np.arange(episode_len, dtype=np.int64),
                'task_index': np.zeros(episode_len, dtype=np.int64),
                'observation.state.q_cmd': [q_cmd_rows[i] for i in range(episode_len)],
                'observation.state.q': [q_rows[i] for i in range(episode_len)],
                'observation.state.ee_pose': [ee_pose_rows[i] for i in range(episode_len)],
                'observation.state.ee_pose_cmd': [ee_pose_cmd_rows[i] for i in range(episode_len)],
                'observation.state.gripper_state': [gripper_state_rows[i] for i in range(episode_len)],
                'observation.state.wrench_raw_chunk': force_raw_chunks,
                'observation.state.wrench_filtered_chunk': force_filtered_chunks,
                'observation.state.wrench_chunk_valid_len': force_valid_len,
            }
            df = pd.DataFrame(data_dict)
            df.to_parquet(parquet_path, index=False)

            for src_cam, dst_cam in cam_map:
                frames = np.asarray(cameras_group[src_cam]['frames'])
                if frames.shape[0] != camera_timestamps[src_cam].shape[0]:
                    raise ValueError(
                        f'Camera length mismatch for {src_cam} in {h5_path}: '
                        f'frames {frames.shape[0]} vs timestamps {camera_timestamps[src_cam].shape[0]}'
                    )
                aligned_indices = _latest_indices(camera_timestamps[src_cam], master_ts_us)
                aligned_frames = frames[aligned_indices]
                if aligned_frames.shape[0] != episode_len:
                    raise ValueError(
                        f'Aligned frame length mismatch for {src_cam} in {h5_path}: '
                        f'{aligned_frames.shape[0]} vs {episode_len}'
                    )

                cam_transform = _get_camera_video_transform(video_config, src_cam, dst_cam)
                cam_crop = cam_transform.get('crop')
                if cam_crop is None:
                    cam_crop = video_crop if video_crop is not None else video_config['defaults']['crop']
                cam_size = cam_transform.get('output_size')
                if cam_size is None:
                    cam_size = video_size if video_size is not None else video_config['defaults']['output_size']

                resolved_crop = _resolve_crop_box(
                    cam_crop,
                    frame_height=aligned_frames.shape[1],
                    frame_width=aligned_frames.shape[2],
                    name=f'camera {src_cam}',
                )
                aligned_frames = _transform_video_frames(
                    aligned_frames,
                    crop_box=resolved_crop,
                    output_size=cam_size,
                )

                cam_transform_spec = {
                    'crop': resolved_crop,
                    'output_size': cam_size,
                }
                if dst_cam in cam_transform_specs:
                    if cam_transform_specs[dst_cam] != cam_transform_spec:
                        raise ValueError(
                            f'Camera transform mismatch for {dst_cam}: '
                            f'expected {cam_transform_specs[dst_cam]} got {cam_transform_spec}'
                        )
                else:
                    cam_transform_specs[dst_cam] = cam_transform_spec

                if dst_cam in cam_shapes:
                    if tuple(cam_shapes[dst_cam]) != tuple(aligned_frames.shape[1:]):
                        raise ValueError(
                            f'Camera shape mismatch for {dst_cam}: '
                            f'expected {cam_shapes[dst_cam]} got {aligned_frames.shape[1:]}'
                        )
                else:
                    cam_shapes[dst_cam] = aligned_frames.shape[1:]

                video_dir = os.path.join(videos_root, dst_cam, f'chunk-{episode_chunk:03d}')
                os.makedirs(video_dir, exist_ok=True)
                video_path = os.path.join(video_dir, f'episode_{episode_index:06d}.mp4')
                _write_mp4(aligned_frames, video_path, output_fps)

        episodes_meta.append(
            {
                'episode_index': episode_index,
                'tasks': [args.task_name],
                'length': int(episode_len),
            }
        )
        print(f'[{episode_index + 1}/{len(h5_files)}] wrote {h5_path}')

    tasks_path = os.path.join(meta_root, 'tasks.jsonl')
    with open(tasks_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps({'task_index': 0, 'task': args.task_name}) + '\n')

    episodes_path = os.path.join(meta_root, 'episodes.jsonl')
    with open(episodes_path, 'w', encoding='utf-8') as f:
        for item in episodes_meta:
            f.write(json.dumps(item) + '\n')

    total_chunks = int(math.ceil(len(episodes_meta) / float(args.chunk_size)))
    features = {
        'action': _feature_spec(
            'float32',
            [int(action_dim)],
            [
                'ee_pose_cmd_x',
                'ee_pose_cmd_y',
                'ee_pose_cmd_z',
                'ee_pose_cmd_qx',
                'ee_pose_cmd_qy',
                'ee_pose_cmd_qz',
                'ee_pose_cmd_qw',
                'gripper_state',
            ],
            info={'action_source': 'ee_pose_cmd_plus_gripper_state', 'pose_format': 'xyz_quat_xyzw'},
        ),
        'timestamp': _feature_spec('float32', [1], None),
        'frame_index': _feature_spec('int64', [1], None),
        'episode_index': _feature_spec('int64', [1], None),
        'index': _feature_spec('int64', [1], None),
        'task_index': _feature_spec('int64', [1], None),
    }
    features.update(state_specs)

    for cam_name, shape in cam_shapes.items():
        cam_transform_spec = cam_transform_specs.get(cam_name, {'crop': None, 'output_size': None})
        features[cam_name] = _feature_spec(
            'video',
            [int(shape[0]), int(shape[1]), int(shape[2])],
            ['height', 'width', 'channels'],
            info={
                'video.height': int(shape[0]),
                'video.width': int(shape[1]),
                'video.codec': 'libx264',
                'video.pix_fmt': 'yuv420p',
                'video.is_depth_map': False,
                'video.fps': float(output_fps),
                'video.channels': int(shape[2]),
                'has_audio': False,
                'source_crop_y0y1x0x1': _crop_box_to_y0y1x0x1(cam_transform_spec['crop']),
                'source_resize_wh': list(cam_transform_spec['output_size'])
                if cam_transform_spec['output_size'] is not None
                else None,
            },
        )

    info = {
        'codebase_version': 'v3.0',
        'robot_type': 'franka_fr3',
        'total_episodes': len(episodes_meta),
        'total_frames': int(total_frames),
        'total_tasks': 1,
        'chunks_size': int(args.chunk_size),
        'total_chunks': total_chunks,
        'fps': float(output_fps),
        'data_path': 'data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet',
        'video_path': 'videos/{video_key}/chunk-{chunk_index:03d}/episode_{episode_index:06d}.mp4',
        'features': features,
    }
    info_path = os.path.join(meta_root, 'info.json')
    with open(info_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)

    print(f'Done. Output dataset at {domain_root}')


if __name__ == '__main__':
    sys.exit(main())


# uv run python hdf5_to_lerobot_multirate.py --input-dir /home/hanyu/Code/factr_ws/data_collection_final/runs/press_button --output-root /home/hanyu/Code/factr_ws/lerobot_data --domain press_button_resize --task-name 'Press the red button'  --overwrite --video-config /home/hanyu/Code/factr_ws/data_selection/configs/video_transform_example.yaml 
