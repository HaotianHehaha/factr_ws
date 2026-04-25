"""Config loading for data_collection_final."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class TeleopConfig:
    relay_ip: str = "127.0.0.1"
    relay_port: int = 5560
    connect_timeout_s: float = 5.0


@dataclass
class OutputConfig:
    directory: str = "./runs"
    prefix: str = "episode"


@dataclass
class CameraConfig:
    name: str
    serial_number: str
    fps: float
    enabled: bool = True
    width: int = 640
    height: int = 480
    exposure: int = 40000
    depth: bool = False
    crop: list[int | None] | None = None
    output_size: list[int] | None = None


@dataclass
class ForceSensorConfig:
    ip: str = "192.168.1.1"
    fps: float = 100.0
    enabled: bool = False
    test_times: int = 3000
    lowpass_cutoff_hz: float = 10.0
    lowpass_order: int = 2


@dataclass
class AppConfig:
    teleop: TeleopConfig = field(default_factory=TeleopConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    cameras: list[CameraConfig] = field(default_factory=list)
    force_sensor: ForceSensorConfig = field(default_factory=ForceSensorConfig)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    teleop_cfg = TeleopConfig(**(raw.get("teleop") or {}))
    output_cfg = OutputConfig(**(raw.get("output") or {}))
    camera_cfgs = [CameraConfig(**item) for item in (raw.get("cameras") or [])]
    force_cfg = ForceSensorConfig(**(raw.get("force_sensor") or {}))

    return AppConfig(
        teleop=teleop_cfg,
        output=output_cfg,
        cameras=camera_cfgs,
        force_sensor=force_cfg,
    )
