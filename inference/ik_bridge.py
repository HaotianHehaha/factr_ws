from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        'Missing dependency: mujoco. Install it in the environment used for inference.'
    ) from exc


DEFAULT_JOINT_NAMES = [
    'fr3_joint1',
    'fr3_joint2',
    'fr3_joint3',
    'fr3_joint4',
    'fr3_joint5',
    'fr3_joint6',
    'fr3_joint7',
]


def normalize_quaternion_xyzw(quat: np.ndarray) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm == 0.0:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (quat / norm).astype(np.float32)


def pose7_to_matrix(pose7: np.ndarray) -> np.ndarray:
    pose7 = np.asarray(pose7, dtype=np.float64).reshape(7)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = pose7[:3]
    transform[:3, :3] = Rotation.from_quat(normalize_quaternion_xyzw(pose7[3:7])).as_matrix()
    return transform.astype(np.float32)


def matrix_to_pose7(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    quat = normalize_quaternion_xyzw(quat)
    return np.concatenate([matrix[:3, 3].astype(np.float32), quat], axis=0)


@dataclass
class IKResult:
    success: bool
    q_target: np.ndarray
    position_error: float
    rotation_error: float
    iterations: int


def _resolve_frame_id(model: mujoco.MjModel, frame_type: str, frame_name: str) -> int:
    if frame_type == 'body':
        obj_type = mujoco.mjtObj.mjOBJ_BODY
    elif frame_type == 'site':
        obj_type = mujoco.mjtObj.mjOBJ_SITE
    else:
        raise ValueError(f'Unsupported frame_type: {frame_type}')

    frame_id = mujoco.mj_name2id(model, obj_type, frame_name)
    if frame_id < 0:
        raise ValueError(f'Frame not found: type={frame_type}, name={frame_name}')
    return int(frame_id)


def _resolve_joint_indices(
    model: mujoco.MjModel,
    joint_names: Iterable[str],
) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    qpos_ids: list[int] = []
    dof_ids: list[int] = []
    q_min = []
    q_max = []
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f'Joint not found in model: {joint_name}')
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError(f'Joint must be hinge: {joint_name}')
        qpos_ids.append(int(model.jnt_qposadr[joint_id]))
        dof_ids.append(int(model.jnt_dofadr[joint_id]))
        if bool(model.jnt_limited[joint_id]):
            q_min.append(float(model.jnt_range[joint_id][0]))
            q_max.append(float(model.jnt_range[joint_id][1]))
        else:
            q_min.append(-np.inf)
            q_max.append(np.inf)
    return qpos_ids, dof_ids, np.asarray(q_min, dtype=np.float64), np.asarray(q_max, dtype=np.float64)


class MuJoCoIKBridge:
    def __init__(
        self,
        xml_path: str,
        frame_type: str = 'body',
        frame_name: str = 'hand',
        keyframe: str | None = None,
        joint_names: Iterable[str] = DEFAULT_JOINT_NAMES,
        max_iters: int = 80,
        damping: float = 0.03,
        step_size: float = 0.7,
        position_tolerance: float = 0.003,
        rotation_tolerance: float = 0.08,
        position_weight: float = 1.0,
        rotation_weight: float = 0.35,
    ):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.frame_type = frame_type
        self.frame_name = frame_name
        self.frame_id = _resolve_frame_id(self.model, frame_type, frame_name)
        self.qpos_ids, self.dof_ids, self.q_min, self.q_max = _resolve_joint_indices(self.model, joint_names)
        self.joint_names = list(joint_names)
        self.max_iters = int(max_iters)
        self.damping = float(damping)
        self.step_size = float(step_size)
        self.position_tolerance = float(position_tolerance)
        self.rotation_tolerance = float(rotation_tolerance)
        self.position_weight = float(position_weight)
        self.rotation_weight = float(rotation_weight)
        self.base_qpos = self.data.qpos.copy()

        if keyframe is not None:
            key_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
            if key_id < 0:
                raise ValueError(f'Keyframe not found: {keyframe}')
            mujoco.mj_resetDataKeyframe(self.model, self.data, int(key_id))
            self.base_qpos = self.data.qpos.copy()

    def _set_arm_q(self, q_target: np.ndarray) -> None:
        self.data.qpos[:] = self.base_qpos
        for qpos_id, value in zip(self.qpos_ids, q_target, strict=True):
            self.data.qpos[qpos_id] = float(value)
        mujoco.mj_forward(self.model, self.data)

    def get_current_pose7(self, q_target: np.ndarray) -> np.ndarray:
        self._set_arm_q(q_target)
        return self._get_frame_pose7()

    def _get_frame_pose7(self) -> np.ndarray:
        if self.frame_type == 'site':
            pos = np.asarray(self.data.site_xpos[self.frame_id], dtype=np.float64)
            rot = np.asarray(self.data.site_xmat[self.frame_id], dtype=np.float64).reshape(3, 3)
        else:
            pos = np.asarray(self.data.xpos[self.frame_id], dtype=np.float64)
            rot = np.asarray(self.data.xmat[self.frame_id], dtype=np.float64).reshape(3, 3)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, 3] = pos
        matrix[:3, :3] = rot
        return matrix_to_pose7(matrix)

    def _compute_jacobian(self) -> np.ndarray:
        jac_pos = np.zeros((3, self.model.nv), dtype=np.float64)
        jac_rot = np.zeros((3, self.model.nv), dtype=np.float64)
        if self.frame_type == 'site':
            mujoco.mj_jacSite(self.model, self.data, jac_pos, jac_rot, self.frame_id)
        else:
            mujoco.mj_jacBody(self.model, self.data, jac_pos, jac_rot, self.frame_id)
        jacobian = np.vstack([
            self.position_weight * jac_pos[:, self.dof_ids],
            self.rotation_weight * jac_rot[:, self.dof_ids],
        ])
        return jacobian

    def solve(self, target_pose7: np.ndarray, q_init: np.ndarray) -> IKResult:
        target_pose7 = np.asarray(target_pose7, dtype=np.float64).reshape(7)
        q = np.asarray(q_init, dtype=np.float64).reshape(len(self.qpos_ids)).copy()
        q = np.clip(q, self.q_min, self.q_max)

        target_rotation = Rotation.from_quat(normalize_quaternion_xyzw(target_pose7[3:7]))
        last_position_error = np.inf
        last_rotation_error = np.inf

        for iteration in range(1, self.max_iters + 1):
            self._set_arm_q(q)
            current_pose7 = self._get_frame_pose7().astype(np.float64)
            current_rotation = Rotation.from_quat(normalize_quaternion_xyzw(current_pose7[3:7]))

            pos_error = target_pose7[:3] - current_pose7[:3]
            rot_error = (target_rotation * current_rotation.inv()).as_rotvec()
            last_position_error = float(np.linalg.norm(pos_error))
            last_rotation_error = float(np.linalg.norm(rot_error))

            if (
                last_position_error <= self.position_tolerance
                and last_rotation_error <= self.rotation_tolerance
            ):
                return IKResult(True, q.astype(np.float32), last_position_error, last_rotation_error, iteration)

            error = np.concatenate([
                self.position_weight * pos_error,
                self.rotation_weight * rot_error,
            ])
            jacobian = self._compute_jacobian()
            hessian = jacobian.T @ jacobian + (self.damping ** 2) * np.eye(jacobian.shape[1], dtype=np.float64)
            try:
                delta_q = np.linalg.solve(hessian, jacobian.T @ error)
            except np.linalg.LinAlgError:
                delta_q = np.linalg.lstsq(hessian, jacobian.T @ error, rcond=None)[0]

            q = q + self.step_size * delta_q
            q = np.clip(q, self.q_min, self.q_max)

        return IKResult(False, q.astype(np.float32), last_position_error, last_rotation_error, self.max_iters)
