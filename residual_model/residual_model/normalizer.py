from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class SampleNormalizer:
    """Normalizes residual sample HDF5 fields using compute_residual_sample_stats.py JSON."""

    def __init__(self, stats: dict[str, Any], eps: float = 1e-6):
        self.stats = stats
        self.eps = float(eps)
        self._sample_stats = self._resolve_sample_stats(stats)

    @classmethod
    def from_json(cls, path: str | Path, eps: float = 1e-6) -> "SampleNormalizer":
        with Path(path).expanduser().open("r", encoding="utf-8") as f:
            return cls(json.load(f), eps=eps)

    @staticmethod
    def _resolve_sample_stats(stats: dict[str, Any]) -> dict[str, Any]:
        if "samples" in stats:
            return stats["samples"]
        if "fields" in stats:
            # Compatibility with the first stats script version.
            return stats["fields"]
        raise KeyError("Stats JSON must contain either 'samples' or 'fields'")

    def _entry_stats(self, field: str) -> dict[str, Any]:
        if field not in self._sample_stats:
            raise KeyError(f"Missing stats for field {field!r}")
        entry = self._sample_stats[field]
        if "stats" in entry:
            return entry["stats"]
        if "per_channel" in entry:
            return entry["per_channel"]
        if "per_feature" in entry:
            return entry["per_feature"]
        raise KeyError(f"Stats for {field!r} must contain 'stats', 'per_channel', or 'per_feature'")

    def mean_std(self, field: str) -> tuple[np.ndarray, np.ndarray]:
        stat = self._entry_stats(field)
        mean = np.asarray(stat["mean"], dtype=np.float32)
        std = np.asarray(stat["std"], dtype=np.float32)
        std = np.maximum(std, self.eps).astype(np.float32, copy=False)
        return mean, std

    def normalize(self, field: str, array: np.ndarray) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        mean, std = self.mean_std(field)
        return ((array - mean) / std).astype(np.float32, copy=False)

    def unnormalize(self, field: str, array: np.ndarray) -> np.ndarray:
        array = np.asarray(array, dtype=np.float32)
        mean, std = self.mean_std(field)
        return (array * std + mean).astype(np.float32, copy=False)

