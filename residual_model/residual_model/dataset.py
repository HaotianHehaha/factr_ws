from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .normalizer import SampleNormalizer


INPUT_SEQUENCE_FIELDS = [
    "future_ref_force",
    "future_base_action",
    "past_force_error",
]


class ResidualHDF5Dataset(Dataset):
    """In-memory dataset for residual intervention samples.

    The regression target is normalized delta_action_label. The gate target is a
    raw 0/1 intervention_label and is not normalized.
    """

    def __init__(
        self,
        sample_h5: str | Path,
        stats_json: str | Path,
        *,
        normalize_eps: float = 1e-6,
        target_field: str = "delta_action_label",
    ):
        self.sample_h5 = Path(sample_h5).expanduser().resolve()
        self.stats_json = Path(stats_json).expanduser().resolve()
        self.target_field = target_field
        self.normalizer = SampleNormalizer.from_json(self.stats_json, eps=normalize_eps)

        arrays = self._load_arrays(self.sample_h5)
        self.num_samples = int(arrays["state"].shape[0])

        self.force_history = self.normalizer.normalize(
            "force_history_wrench_filtered",
            arrays["force_history_wrench_filtered"],
        )
        other_parts = [
            self.normalizer.normalize(field, arrays[field]).reshape(self.num_samples, -1)
            for field in INPUT_SEQUENCE_FIELDS
        ]
        other_parts.append(self.normalizer.normalize("state", arrays["state"]).reshape(self.num_samples, -1))
        self.other_input = np.concatenate(other_parts, axis=1).astype(np.float32, copy=False)
        self.delta_target = self.normalizer.normalize(target_field, arrays[target_field]).reshape(self.num_samples, -1)
        self.delta_target = self.delta_target.astype(np.float32, copy=False)
        self.gate_target = arrays["intervention_label"].reshape(self.num_samples, 1).astype(np.float32, copy=False)

        self.force_history_shape = tuple(self.force_history.shape[1:])
        self.other_input_dim = int(self.other_input.shape[1])
        self.target_dim = int(self.delta_target.shape[1])
        self.positive_count = int(np.count_nonzero(self.gate_target.reshape(-1) >= 0.5))
        self.negative_count = int(self.num_samples - self.positive_count)

    @staticmethod
    def _load_arrays(sample_h5: Path) -> dict[str, np.ndarray]:
        required = [
            "force_history_wrench_filtered",
            "future_ref_force",
            "future_base_action",
            "past_force_error",
            "state",
            "delta_action_label",
        ]
        arrays: dict[str, np.ndarray] = {}
        with h5py.File(sample_h5, "r") as h5:
            for field in required:
                path = f"samples/{field}"
                if path not in h5:
                    raise KeyError(f"Missing required dataset: {path}")
                arrays[field] = np.asarray(h5[path], dtype=np.float32)
            label_path = "samples/intervention_label"
            if label_path in h5:
                arrays["intervention_label"] = np.asarray(h5[label_path], dtype=np.float32)

        n = arrays["state"].shape[0]
        if "intervention_label" not in arrays:
            arrays["intervention_label"] = np.ones((n,), dtype=np.float32)
        for field, array in arrays.items():
            if array.shape[0] != n:
                raise ValueError(f"{field} has {array.shape[0]} samples, expected {n}")
            if not np.isfinite(array).all():
                raise ValueError(f"{field} contains NaN or Inf")
        return arrays

    def balanced_sampling_weights(self, indices: np.ndarray | list[int]) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        labels = self.gate_target.reshape(-1)[indices] >= 0.5
        pos_count = int(np.count_nonzero(labels))
        neg_count = int(labels.size - pos_count)
        if pos_count == 0 or neg_count == 0:
            raise ValueError(
                "Balanced sampling requires both intervention and non-intervention samples "
                f"in the selected split, got positives={pos_count}, negatives={neg_count}"
            )
        weights = np.empty(labels.shape[0], dtype=np.float64)
        weights[labels] = 0.5 / pos_count
        weights[~labels] = 0.5 / neg_count
        return weights

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "force_history": torch.from_numpy(self.force_history[idx]),
            "other_input": torch.from_numpy(self.other_input[idx]),
            "delta_target": torch.from_numpy(self.delta_target[idx]),
            "gate_target": torch.from_numpy(self.gate_target[idx]),
            "target": torch.from_numpy(self.delta_target[idx]),
            "index": int(idx),
        }
