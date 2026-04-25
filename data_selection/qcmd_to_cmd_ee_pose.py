import argparse
import glob
import logging
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "Missing dependency: h5py. Install it in the environment used to run this script."
    ) from exc

try:
    import mujoco
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "Missing dependency: mujoco. Install it in the environment used to run this script."
    ) from exc


logger = logging.getLogger(__name__)

DEFAULT_XML_PATH = (
    "/home/hanyu/Code/factr_ws/factr_teleoperator/franka_fr3/fr3_with_hand.xml"
)
DEFAULT_JOINT_NAMES = tuple(f"fr3_joint{i}" for i in range(1, 8))


def _matrix_from_pos_xmat(position: np.ndarray, xmat_flat: np.ndarray) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = np.asarray(xmat_flat, dtype=np.float64).reshape(3, 3)
    matrix[:3, 3] = np.asarray(position, dtype=np.float64)
    return matrix


def _resolve_frame_id(model: mujoco.MjModel, frame_type: str, frame_name: str) -> int:
    if frame_type == "body":
        obj_type = mujoco.mjtObj.mjOBJ_BODY
    elif frame_type == "site":
        obj_type = mujoco.mjtObj.mjOBJ_SITE
    else:  # pragma: no cover - argparse constrains this
        raise ValueError(f"Unsupported frame_type: {frame_type}")

    frame_id = mujoco.mj_name2id(model, obj_type, frame_name)
    if frame_id == -1:
        raise ValueError(f"{frame_type} '{frame_name}' not found in model")
    return int(frame_id)


def _extract_frame_pose(
    data: mujoco.MjData,
    frame_type: str,
    frame_id: int,
) -> np.ndarray:
    if frame_type == "body":
        return _matrix_from_pos_xmat(data.xpos[frame_id], data.xmat[frame_id])
    if frame_type == "site":
        return _matrix_from_pos_xmat(data.site_xpos[frame_id], data.site_xmat[frame_id])
    raise ValueError(f"Unsupported frame_type: {frame_type}")


def _resolve_joint_qpos_indices(
    model: mujoco.MjModel,
    joint_names: tuple[str, ...],
) -> list[int]:
    qpos_indices: list[int] = []
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id == -1:
            raise ValueError(f"Joint '{joint_name}' not found in model")
        qpos_adr = int(model.jnt_qposadr[joint_id])
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f"Joint '{joint_name}' is not a hinge joint")
        qpos_indices.append(qpos_adr)
    return qpos_indices


def _apply_keyframe_if_requested(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    keyframe_name: str | None,
) -> None:
    if not keyframe_name:
        return
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe_name)
    if key_id == -1:
        raise ValueError(f"Keyframe '{keyframe_name}' not found in model")
    mujoco.mj_resetDataKeyframe(model, data, int(key_id))


def compute_cmd_ee_pose(
    q_cmd: np.ndarray,
    xml_path: str,
    frame_type: str,
    frame_name: str,
    keyframe_name: str | None,
) -> np.ndarray:
    q_cmd = np.asarray(q_cmd, dtype=np.float64)
    if q_cmd.ndim != 2 or q_cmd.shape[1] != len(DEFAULT_JOINT_NAMES):
        raise ValueError(
            f"q_cmd must have shape (N, {len(DEFAULT_JOINT_NAMES)}), got {q_cmd.shape}"
        )

    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)
    _apply_keyframe_if_requested(model, data, keyframe_name)
    base_qpos = data.qpos.copy()

    qpos_indices = _resolve_joint_qpos_indices(model, DEFAULT_JOINT_NAMES)
    frame_id = _resolve_frame_id(model, frame_type, frame_name)

    output = np.zeros((q_cmd.shape[0], 4, 4), dtype=np.float64)
    for idx, joint_values in enumerate(q_cmd):
        data.qpos[:] = base_qpos
        for qpos_idx, joint_value in zip(qpos_indices, joint_values, strict=True):
            data.qpos[qpos_idx] = float(joint_value)
        mujoco.mj_forward(model, data)
        output[idx] = _extract_frame_pose(data, frame_type, frame_id)
    return output


def _collect_h5_paths(inputs: list[str], pattern: str) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            paths.extend(sorted(Path(p).resolve() for p in glob.glob(str(path / pattern))))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Input path not found: {path}")
    deduped = sorted(dict.fromkeys(paths))
    if not deduped:
        raise FileNotFoundError(f"No .h5 files found for inputs={inputs} pattern={pattern}")
    return deduped


def _write_dataset(
    h5_path: Path,
    teleop_group: str,
    joint_dataset: str,
    output_dataset: str,
    xml_path: str,
    frame_type: str,
    frame_name: str,
    keyframe_name: str | None,
    overwrite: bool,
) -> None:
    with h5py.File(h5_path, "r+") as h5:
        if teleop_group not in h5:
            raise ValueError(f"{h5_path} is missing group '{teleop_group}'")
        group = h5[teleop_group]
        if joint_dataset not in group:
            raise ValueError(f"{h5_path} is missing dataset '{teleop_group}/{joint_dataset}'")

        q_cmd = np.asarray(group[joint_dataset], dtype=np.float64)
        cmd_ee_pose = compute_cmd_ee_pose(
            q_cmd=q_cmd,
            xml_path=xml_path,
            frame_type=frame_type,
            frame_name=frame_name,
            keyframe_name=keyframe_name,
        )

        if output_dataset in group:
            if not overwrite:
                raise ValueError(
                    f"{h5_path} already contains '{teleop_group}/{output_dataset}'. "
                    "Use --overwrite to replace it."
                )
            del group[output_dataset]

        ds = group.create_dataset(output_dataset, data=cmd_ee_pose, compression="gzip")
        ds.attrs["source_joint_dataset"] = joint_dataset
        ds.attrs["xml_path"] = xml_path
        ds.attrs["frame_type"] = frame_type
        ds.attrs["frame_name"] = frame_name
        if keyframe_name:
            ds.attrs["keyframe_name"] = keyframe_name


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert teleop/q_cmd in HDF5 episodes to teleop/cmd_ee_pose via MuJoCo FK."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more .h5 files or directories containing .h5 files.",
    )
    parser.add_argument(
        "--pattern",
        default="*.h5",
        help="Glob pattern used when an input is a directory.",
    )
    parser.add_argument(
        "--xml-path",
        default=DEFAULT_XML_PATH,
        help="MuJoCo XML used for forward kinematics.",
    )
    parser.add_argument(
        "--teleop-group",
        default="teleop",
        help="HDF5 group containing q_cmd and cmd_ee_pose.",
    )
    parser.add_argument(
        "--joint-dataset",
        default="q_cmd",
        help="Dataset under teleop-group containing the 7D joint command.",
    )
    parser.add_argument(
        "--output-dataset",
        default="cmd_ee_pose",
        help="Dataset name to create under teleop-group.",
    )
    parser.add_argument(
        "--frame-type",
        choices=("body", "site"),
        default="body",
        help="Which MuJoCo object type to export pose from.",
    )
    parser.add_argument(
        "--frame-name",
        default="hand",
        help="MuJoCo body/site name used as the cmd_ee_pose frame.",
    )
    parser.add_argument(
        "--keyframe",
        default=None,
        help="Optional keyframe to apply before setting q_cmd each frame.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite teleop/output-dataset if it already exists.",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s  %(message)s")

    h5_paths = _collect_h5_paths(args.inputs, args.pattern)
    xml_path = str(Path(args.xml_path).expanduser().resolve())

    logger.info(
        "Using XML=%s, frame=%s:%s, output=%s/%s",
        xml_path,
        args.frame_type,
        args.frame_name,
        args.teleop_group,
        args.output_dataset,
    )

    for h5_path in h5_paths:
        logger.info("Processing %s", h5_path)
        _write_dataset(
            h5_path=h5_path,
            teleop_group=args.teleop_group,
            joint_dataset=args.joint_dataset,
            output_dataset=args.output_dataset,
            xml_path=xml_path,
            frame_type=args.frame_type,
            frame_name=args.frame_name,
            keyframe_name=args.keyframe,
            overwrite=args.overwrite,
        )
        logger.info("Wrote %s/%s to %s", args.teleop_group, args.output_dataset, h5_path)


if __name__ == "__main__":
    main()
