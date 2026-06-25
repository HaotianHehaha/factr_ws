#!/usr/bin/env python3
from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "factr_teleoperator" / "src"]:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)

from inference.run_forcevla_wipe_board_inference import (
    ForceVLAWipeBoardInferenceRunner,
    load_yaml,
    resolve_path,
)
from inference.tavla_policy import TavlaPolicyClient


class TavlaWipeBoardInferenceRunner(ForceVLAWipeBoardInferenceRunner):
    policy_client_cls = TavlaPolicyClient
    policy_config_key = "tavla"
    policy_display_name = "TA-VLA"


def main() -> None:
    parser = argparse.ArgumentParser(description="TA-VLA wipe-board remote inference runner")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default=str(Path(__file__).with_name("config_remote_tavla_wipe_board.yaml")),
        help="Path to inference YAML config",
    )
    parser.add_argument(
        "--num-episodes",
        "-n",
        type=int,
        default=None,
        help="Override inference.num_episodes",
    )
    parser.add_argument(
        "--max-steps",
        "-s",
        type=int,
        default=None,
        help="Override inference.max_steps",
    )
    parser.add_argument(
        "--max-joint-delta",
        type=float,
        default=None,
        help="Override inference.max_joint_delta for joint_qcmd actions",
    )
    args = parser.parse_args()

    config_path = resolve_path(args.config, Path.cwd())
    if config_path is None or not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    config = load_yaml(config_path)

    if args.num_episodes is not None:
        config.setdefault("inference", {})["num_episodes"] = args.num_episodes
    if args.max_steps is not None:
        config.setdefault("inference", {})["max_steps"] = args.max_steps
    if args.max_joint_delta is not None:
        config.setdefault("inference", {})["max_joint_delta"] = args.max_joint_delta

    runner = TavlaWipeBoardInferenceRunner(config=config, config_path=config_path)

    def _handle_signal(signum, _frame) -> None:
        print(f"Received signal {signum}, stopping after current step...")
        runner.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        runner.run()
    finally:
        runner.close()


if __name__ == "__main__":
    main()
