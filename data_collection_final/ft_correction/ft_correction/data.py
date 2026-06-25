from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class NormalizationStats:
    input_mean: np.ndarray
    input_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "input_mean": self.input_mean.astype(float).tolist(),
            "input_std": self.input_std.astype(float).tolist(),
            "target_mean": self.target_mean.astype(float).tolist(),
            "target_std": self.target_std.astype(float).tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NormalizationStats":
        return cls(
            input_mean=np.asarray(data["input_mean"], dtype=np.float32),
            input_std=np.asarray(data["input_std"], dtype=np.float32),
            target_mean=np.asarray(data["target_mean"], dtype=np.float32),
            target_std=np.asarray(data["target_std"], dtype=np.float32),
        )


@dataclass
class ForceJointArrays:
    features: np.ndarray
    target: np.ndarray
    timestamp_us: np.ndarray
    source_file: np.ndarray
    source_index: np.ndarray
    file_paths: list[str]


def _read_dataset(h5: h5py.File, key: str) -> np.ndarray:
    if key not in h5:
        raise KeyError(f"Missing dataset /{key}")
    return np.asarray(h5[key], dtype=np.float32)


def load_force_joint_arrays(
    h5_paths: list[str | Path],
    input_keys: list[str],
    target_key: str,
    time_key: str,
) -> ForceJointArrays:
    feature_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    timestamp_chunks: list[np.ndarray] = []
    source_file_chunks: list[np.ndarray] = []
    source_index_chunks: list[np.ndarray] = []
    file_paths: list[str] = []

    for file_id, raw_path in enumerate(h5_paths):
        path = Path(raw_path).expanduser().resolve()
        file_paths.append(str(path))
        with h5py.File(path, "r") as h5:
            inputs = [_read_dataset(h5, key) for key in input_keys]
            target = _read_dataset(h5, target_key)
            timestamp_us = np.asarray(h5[time_key], dtype=np.int64)

        if target.ndim != 2:
            raise ValueError(f"Expected target /{target_key} to be 2D, got {target.shape}")
        n = target.shape[0]
        for key, arr in zip(input_keys, inputs, strict=True):
            if arr.ndim != 2:
                raise ValueError(f"Expected input /{key} to be 2D, got {arr.shape}")
            if arr.shape[0] != n:
                raise ValueError(f"Input /{key} length {arr.shape[0]} != target length {n}")
        if timestamp_us.shape[0] != n:
            raise ValueError(f"Time /{time_key} length {timestamp_us.shape[0]} != target length {n}")

        features = np.concatenate(inputs, axis=1).astype(np.float32, copy=False)
        feature_chunks.append(features)
        target_chunks.append(target.astype(np.float32, copy=False))
        timestamp_chunks.append(timestamp_us)
        source_file_chunks.append(np.full(n, file_id, dtype=np.int32))
        source_index_chunks.append(np.arange(n, dtype=np.int64))

    return ForceJointArrays(
        features=np.concatenate(feature_chunks, axis=0),
        target=np.concatenate(target_chunks, axis=0),
        timestamp_us=np.concatenate(timestamp_chunks, axis=0),
        source_file=np.concatenate(source_file_chunks, axis=0),
        source_index=np.concatenate(source_index_chunks, axis=0),
        file_paths=file_paths,
    )


def build_sample_indices(
    arrays: ForceJointArrays,
    history: int,
    validation_last_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    if history <= 0:
        raise ValueError(f"history must be positive, got {history}")

    train_indices: list[int] = []
    val_indices: list[int] = []
    for file_id in np.unique(arrays.source_file):
        file_positions = np.flatnonzero(arrays.source_file == file_id)
        if file_positions.size < history:
            continue
        file_timestamps = arrays.timestamp_us[file_positions]
        split_timestamp = int(file_timestamps[-1] - float(validation_last_s) * 1e6)
        valid_positions = file_positions[history - 1 :]
        for idx in valid_positions:
            if arrays.timestamp_us[idx] >= split_timestamp:
                val_indices.append(int(idx))
            else:
                train_indices.append(int(idx))

    return np.asarray(train_indices, dtype=np.int64), np.asarray(val_indices, dtype=np.int64)


def compute_normalization(
    arrays: ForceJointArrays,
    train_indices: np.ndarray,
    history: int,
    eps: float,
) -> NormalizationStats:
    if train_indices.size == 0:
        raise ValueError("No training samples available for normalization")

    feature_sums = np.zeros(arrays.features.shape[1], dtype=np.float64)
    feature_sq_sums = np.zeros(arrays.features.shape[1], dtype=np.float64)
    count = 0
    for idx in train_indices:
        window = arrays.features[idx - history + 1 : idx + 1].astype(np.float64)
        feature_sums += window.sum(axis=0)
        feature_sq_sums += np.square(window).sum(axis=0)
        count += window.shape[0]

    input_mean = feature_sums / max(count, 1)
    input_var = feature_sq_sums / max(count, 1) - np.square(input_mean)
    input_std = np.sqrt(np.maximum(input_var, 0.0))

    target_train = arrays.target[train_indices].astype(np.float64)
    target_mean = target_train.mean(axis=0)
    target_std = target_train.std(axis=0)

    input_std = np.maximum(input_std, float(eps))
    target_std = np.maximum(target_std, float(eps))
    return NormalizationStats(
        input_mean=input_mean.astype(np.float32),
        input_std=input_std.astype(np.float32),
        target_mean=target_mean.astype(np.float32),
        target_std=target_std.astype(np.float32),
    )


class ForceJointWindowDataset(Dataset):
    def __init__(
        self,
        arrays: ForceJointArrays,
        sample_indices: np.ndarray,
        history: int,
        stats: NormalizationStats,
    ):
        self.arrays = arrays
        self.sample_indices = np.asarray(sample_indices, dtype=np.int64)
        self.history = int(history)
        self.stats = stats

    def __len__(self) -> int:
        return int(self.sample_indices.shape[0])

    def __getitem__(self, item: int) -> dict[str, torch.Tensor]:
        idx = int(self.sample_indices[item])
        x = self.arrays.features[idx - self.history + 1 : idx + 1]
        y = self.arrays.target[idx]
        x_norm = (x - self.stats.input_mean[None, :]) / self.stats.input_std[None, :]
        y_norm = (y - self.stats.target_mean) / self.stats.target_std
        return {
            "input": torch.from_numpy(x_norm.astype(np.float32, copy=False)),
            "target": torch.from_numpy(y_norm.astype(np.float32, copy=False)),
            "target_raw": torch.from_numpy(y.astype(np.float32, copy=False)),
            "sample_index": torch.tensor(idx, dtype=torch.long),
        }

