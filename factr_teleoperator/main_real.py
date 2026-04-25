#!/usr/bin/env python3
"""
FACTR Teleoperation - Real Franka FR3 follower.
"""

import argparse
import logging
import os

from factr_teleop.factr_teleop_franka_real import (
    FACTRHILTeleopFrankaReal,
    FACTRTeleopFrankaReal,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="FACTR Teleop with real Franka FR3 follower"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join(
            PROJECT_ROOT, "src", "factr_teleop", "configs", "franka_real.yaml"
        ),
        help="Path to the YAML config file",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Use legacy FACTRTeleopFrankaReal without runtime mode switching",
    )
    parser.add_argument(
        "--force-recalibrate",
        action="store_true",
        help="Ignore stored offsets and force live calibration",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    teleop_cls = FACTRTeleopFrankaReal if args.legacy else FACTRHILTeleopFrankaReal
    teleop = teleop_cls(
        config_path=args.config,
        force_recalibrate=args.force_recalibrate,
    )
    teleop.run()


if __name__ == "__main__":
    main()