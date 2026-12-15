
"""MuJoCo Cartesian kinematics and damped least-squares IK for ALOHA."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class ArmConfiguration:
    side: str
    body_name: str
    joint_names: tuple[str, ...]
    action_slice: slice


ARM_CONFIGS = {
    "left": ArmConfiguration(
        side="left",
        body_name="vx300s_left/gripper_link",
        joint_names=(
            "vx300s_left/waist",
            "vx300s_left/shoulder",
            "vx300s_left/elbow",
            "vx300s_left/forearm_roll",
            "vx300s_left/wrist_angle",
            "vx300s_left/wrist_rotate",
        ),
        action_slice=slice(0, 6),
    ),
    "right": ArmConfiguration(
        side="right",
        body_name="vx300s_right/gripper_link",
        joint_names=(
            "vx300s_right/waist",
            "vx300s_right/shoulder",
            "vx300s_right/elbow",
            "vx300s_right/forearm_roll",
            "vx300s_right/wrist_angle",
            "vx300s_right/wrist_rotate",
        ),
        action_slice=slice(7, 13),
    ),
}


def rotation_matrix_error(
    target_rotation: np.ndarray,
    current_rotation: np.ndarray,
) -> np.ndarray:
    """Return the world-frame axis-angle error from current to target."""
    target = np.asarray(target_rotation, dtype=np.float64)
    current = np.asarray(current_rotation, dtype=np.float64)

    if target.shape != (3, 3) or current.shape != (3, 3):
        raise ValueError("Rotation matrices must both have shape (3, 3).")

    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(current)):
        raise ValueError("Rotation matrices must contain finite values.")

    error_rotation = target @ current.T

    cosine = np.clip(
        (np.trace(error_rotation) - 1.0) / 2.0,
        -1.0,
        1.0,
    )
    angle = float(np.arccos(cosine))

    if angle < 1e-8:
        return np.zeros(3, dtype=np.float64)

    if np.pi - angle < 1e-5:
        symmetric = 0.5 * (error_rotation + error_rotation.T)
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
        axis = eigenvectors[:, int(np.argmax(eigenvalues))]

        skew = np.array(
            [
                error_rotation[2, 1] - error_rotation[1, 2],
                error_rotation[0, 2] - error_rotation[2, 0],
                error_rotation[1, 0] - error_rotation[0, 1],
            ]
        )

        if np.dot(axis, skew) < 0:
            axis = -axis

        return angle * axis

    axis = np.array(
        [
            error_rotation[2, 1] - error_rotation[1, 2],
            error_rotation[0, 2] - error_rotation[2, 0],
            error_rotation[1, 0] - error_rotation[0, 1],
        ],
        dtype=np.float64,
    ) / (2.0 * np.sin(angle))

    return angle * axis


class AlohaKinematics:
    """Cartesian forward kinematics and damped least-squares IK."""

    def __init__(
        self,
        physics,
        side: str,
        damping: float = 0.01,
        max_joint_step: float = 0.04,
        orientation_weight: float = 0.10,
    ):
        if side not in ARM_CONFIGS:
            raise ValueError(f"Unknown arm side: {side}")

        if damping <= 0:
            raise ValueError("Damping must be positive.")

        if max_joint_step <= 0:
            raise ValueError("Maximum joint step must be positive.")

        if orientation_weight <= 0:
            raise ValueError("Orientation weight must be positive.")

        self.physics = physics
        self.model = physics.model
        self.data = physics.data
        self.config = ARM_CONFIGS[side]

        self.damping = float(damping)
        self.max_joint_step = float(max_joint_step)
        self.orientation_weight = float(orientation_weight)

        self.body_id = self.model.name2id(
            self.config.body_name,
            "body",
        )

        qpos_addresses = []
        dof_addresses = []
        joint_limits = []

        for joint_name in self.config.joint_names:
            joint_id = self.model.name2id(joint_name, "joint")

            qpos_addresses.append(
                int(self.model.jnt_qposadr[joint_id])
            )
            dof_addresses.append(
                int(self.model.jnt_dofadr[joint_id])
            )

            lower, upper = self.model.jnt_range[joint_id]
            joint_limits.append((float(lower), float(upper)))

        self.qpos_addresses = np.asarray(
            qpos_addresses,
            dtype=int,
        )
        self.dof_addresses = np.asarray(
            dof_addresses,
            dtype=int,
        )
        self.joint_limits = np.asarray(
            joint_limits,
            dtype=np.float64,
        )

        if len(self.qpos_addresses) != 6:
            raise RuntimeError("Expected six arm joints.")

    def _forward(self) -> None:
        mujoco.mj_forward(self.model.ptr, self.data.ptr)

    def forward_position(self) -> np.ndarray:
        """Return gripper-link position in world coordinates."""
        self._forward()
        return self.data.xpos[self.body_id].copy()

    def forward_rotation(self) -> np.ndarray:
        """Return gripper-link orientation in world coordinates."""
        self._forward()
        return self.data.xmat[self.body_id].reshape(3, 3).copy()

    def joint_positions(self) -> np.ndarray:
        """Return the actual six arm joint positions."""
        qpos = np.asarray(self.data.qpos)
        return qpos[self.qpos_addresses].copy()

    def _body_jacobians(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 3x6 position and angular-velocity Jacobians."""
        self._forward()

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        mujoco.mj_jacBody(
            self.model.ptr,
            self.data.ptr,
            jacp,
            jacr,
            self.body_id,
        )

        return (
            jacp[:, self.dof_addresses].copy(),
            jacr[:, self.dof_addresses].copy(),
        )

    def position_jacobian(self) -> np.ndarray:
        """Return the 3x6 translational Jacobian."""
        jacp, _ = self._body_jacobians()
        return jacp

    def orientation_jacobian(self) -> np.ndarray:
        """Return the 3x6 world-frame angular-velocity Jacobian."""
        _, jacr = self._body_jacobians()
        return jacr

    def _bounded_joint_update(
        self,
        delta_q: np.ndarray,
        joint_position: np.ndarray,
    ) -> np.ndarray:
        """Limit one update and enforce the arm's joint limits."""
        largest_step = float(np.max(np.abs(delta_q)))

        if largest_step > self.max_joint_step:
            delta_q = delta_q * (
                self.max_joint_step / largest_step
            )

        updated_target = joint_position + delta_q

        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]

        return np.clip(updated_target, lower, upper)

    def _validate_joint_target(
        self,
        joint_target: np.ndarray | None,
    ) -> None:
        """Retain input validation for the existing public IK interface."""
        if joint_target is None:
            return

        result = np.asarray(joint_target, dtype=np.float64)

        if result.shape != (6,):
            raise ValueError("Joint target must have shape (6,).")

        if not np.all(np.isfinite(result)):
            raise ValueError("Joint target must be finite.")

    def solve_step(
        self,
        target_position: np.ndarray,
        joint_target: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute a bounded position-only DLS joint-target update.

        The update starts from actual MuJoCo joint positions, not the
        previous commanded target.
        """
        target_position = np.asarray(
            target_position,
            dtype=np.float64,
        )

        if target_position.shape != (3,):
            raise ValueError("Target position must have shape (3,).")

        if not np.all(np.isfinite(target_position)):
            raise ValueError("Target position must contain finite values.")

        self._validate_joint_target(joint_target)

        actual_joints = self.joint_positions()

        position = self.forward_position()
        error = target_position - position
        jacobian = self.position_jacobian()

        regularized = (
            jacobian @ jacobian.T
            + self.damping**2 * np.eye(3)
        )

        delta_q = jacobian.T @ np.linalg.solve(
            regularized,
            error,
        )

        return self._bounded_joint_update(
            delta_q,
            actual_joints,
        )

    def solve_pose_step(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        joint_target: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute one bounded 6D position-and-orientation DLS update.

        Feedback errors are measured from the actual MuJoCo state.
        The resulting joint command is anchored to actual joint positions,
        avoiding accumulation on top of commands the arm has not reached.
        """
        target_position = np.asarray(
            target_position,
            dtype=np.float64,
        )
        target_rotation = np.asarray(
            target_rotation,
            dtype=np.float64,
        )

        if target_position.shape != (3,):
            raise ValueError("Target position must have shape (3,).")

        if target_rotation.shape != (3, 3):
            raise ValueError("Target rotation must have shape (3, 3).")

        if not np.all(np.isfinite(target_position)):
            raise ValueError("Target position must contain finite values.")

        if not np.all(np.isfinite(target_rotation)):
            raise ValueError("Target rotation must contain finite values.")

        self._validate_joint_target(joint_target)

        # Important correction:
        # use actual simulated joint positions as the update reference.
        actual_joints = self.joint_positions()

        current_position = self.forward_position()
        current_rotation = self.forward_rotation()

        position_error = target_position - current_position
        orientation_error = rotation_matrix_error(
            target_rotation,
            current_rotation,
        )

        jacp, jacr = self._body_jacobians()

        weight = self.orientation_weight

        task_error = np.concatenate(
            [
                position_error,
                weight * orientation_error,
            ]
        )

        task_jacobian = np.vstack(
            [
                jacp,
                weight * jacr,
            ]
        )

        regularized = (
            task_jacobian @ task_jacobian.T
            + self.damping**2 * np.eye(6)
        )

        delta_q = task_jacobian.T @ np.linalg.solve(
            regularized,
            task_error,
        )

        return self._bounded_joint_update(
            delta_q,
            actual_joints,
        )


# ---------------------------------------------------------------------------
# Offline (scratch-state) inverse kinematics used by the scripted oracle.
# ---------------------------------------------------------------------------


def axis_angle_to_matrix(rotation_vector: np.ndarray) -> np.ndarray:
    """Rodrigues formula: rotation vector (axis * angle) -> 3x3 matrix."""
    rotation_vector = np.asarray(rotation_vector, dtype=np.float64)
    angle = float(np.linalg.norm(rotation_vector))

    if angle < 1e-12:
        return np.eye(3)

    axis = rotation_vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )

    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def interpolate_rotation(
    start: np.ndarray,
    goal: np.ndarray,
    fraction: float,
) -> np.ndarray:
    """Geodesic (slerp-equivalent) interpolation between two rotations."""
    world_error = rotation_matrix_error(goal, start)
    return axis_angle_to_matrix(fraction * world_error) @ start


class ArmIKSolver:
    """Damped least-squares IK solved on a private copy of the MuJoCo state.

    Unlike ``AlohaKinematics.solve_pose_step`` this never touches the live
    simulation: it copies the current ``qpos`` into a scratch ``MjData`` and
    iterates to convergence there. The result is an absolute joint target
    for a tool-centre point (TCP) given in the gripper-link frame.
    """

    def __init__(
        self,
        physics,
        side: str,
        tcp_offset: np.ndarray,
        damping: float = 1e-3,
        orientation_weight: float = 0.3,
        max_iterations: int = 300,
        max_joint_step: float = 0.2,
        position_tolerance: float = 1e-4,
        orientation_tolerance: float = 1e-3,
    ):
        if side not in ARM_CONFIGS:
            raise ValueError(f"Unknown arm side: {side}")

        self.physics = physics
        self.model = physics.model.ptr
        self.live_data = physics.data.ptr
        self.data = mujoco.MjData(self.model)

        self.config = ARM_CONFIGS[side]
        self.tcp_offset = np.asarray(tcp_offset, dtype=np.float64).copy()

        if self.tcp_offset.shape != (3,):
            raise ValueError("TCP offset must have shape (3,).")

        self.damping = float(damping)
        self.orientation_weight = float(orientation_weight)
        self.max_iterations = int(max_iterations)
        self.max_joint_step = float(max_joint_step)
        self.position_tolerance = float(position_tolerance)
        self.orientation_tolerance = float(orientation_tolerance)

        self.body_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_BODY,
            self.config.body_name,
        )

        if self.body_id < 0:
            raise RuntimeError(f"Body not found: {self.config.body_name}")

        joint_ids = []
        for name in self.config.joint_names:
            joint_id = mujoco.mj_name2id(
                self.model,
                mujoco.mjtObj.mjOBJ_JOINT,
                name,
            )
            if joint_id < 0:
                raise RuntimeError(f"Joint not found: {name}")
            joint_ids.append(joint_id)

        self.qpos_addresses = np.array(
            [self.model.jnt_qposadr[j] for j in joint_ids],
            dtype=int,
        )
        self.dof_addresses = np.array(
            [self.model.jnt_dofadr[j] for j in joint_ids],
            dtype=int,
        )
        self.joint_limits = np.array(
            [self.model.jnt_range[j] for j in joint_ids],
            dtype=np.float64,
        )

    # -- state helpers -----------------------------------------------------

    def live_joint_positions(self) -> np.ndarray:
        return np.asarray(self.live_data.qpos)[self.qpos_addresses].copy()

    def _load(self, joint_positions: np.ndarray) -> None:
        self.data.qpos[:] = self.live_data.qpos
        self.data.qpos[self.qpos_addresses] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def _tcp_pose_loaded(self) -> tuple[np.ndarray, np.ndarray]:
        rotation = self.data.xmat[self.body_id].reshape(3, 3).copy()
        position = self.data.xpos[self.body_id] + rotation @ self.tcp_offset
        return position, rotation

    def forward(
        self,
        joint_positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """TCP world position and gripper-link rotation for given joints."""
        self._load(np.asarray(joint_positions, dtype=np.float64))
        return self._tcp_pose_loaded()

    def live_tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """TCP pose of the live simulation state."""
        rotation = np.asarray(
            self.live_data.xmat[self.body_id],
            dtype=np.float64,
        ).reshape(3, 3).copy()
        position = (
            np.asarray(self.live_data.xpos[self.body_id], dtype=np.float64)
            + rotation @ self.tcp_offset
        )
        return position, rotation

    # -- solver --------------------------------------------------------------

    def solve(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        initial_joints: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """Return (joint solution, report) for a TCP pose target."""
        target_position = np.asarray(target_position, dtype=np.float64)
        target_rotation = np.asarray(target_rotation, dtype=np.float64)
        q = np.asarray(initial_joints, dtype=np.float64).copy()

        if target_position.shape != (3,) or target_rotation.shape != (3, 3):
            raise ValueError("Target must be a (3,) position and (3, 3) rotation.")

        if not (
            np.all(np.isfinite(target_position))
            and np.all(np.isfinite(target_rotation))
            and np.all(np.isfinite(q))
        ):
            raise ValueError("IK inputs must be finite.")

        lower = self.joint_limits[:, 0]
        upper = self.joint_limits[:, 1]
        q = np.clip(q, lower, upper)

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)

        position_error_norm = np.inf
        orientation_error_norm = np.inf
        iterations = 0

        for iterations in range(1, self.max_iterations + 1):
            self._load(q)
            position, rotation = self._tcp_pose_loaded()

            position_error = target_position - position
            orientation_error = rotation_matrix_error(target_rotation, rotation)

            position_error_norm = float(np.linalg.norm(position_error))
            orientation_error_norm = float(np.linalg.norm(orientation_error))

            if (
                position_error_norm <= self.position_tolerance
                and orientation_error_norm <= self.orientation_tolerance
            ):
                break

            mujoco.mj_jac(
                self.model,
                self.data,
                jacp,
                jacr,
                position,
                self.body_id,
            )

            jp = jacp[:, self.dof_addresses]
            jr = jacr[:, self.dof_addresses]

            weight = self.orientation_weight
            task_jacobian = np.vstack([jp, weight * jr])
            task_error = np.concatenate(
                [position_error, weight * orientation_error]
            )

            delta_q = task_jacobian.T @ np.linalg.solve(
                task_jacobian @ task_jacobian.T
                + self.damping**2 * np.eye(6),
                task_error,
            )

            largest = float(np.max(np.abs(delta_q)))
            if largest > self.max_joint_step:
                delta_q *= self.max_joint_step / largest

            q = np.clip(q + delta_q, lower, upper)

        converged = (
            position_error_norm <= self.position_tolerance
            and orientation_error_norm <= self.orientation_tolerance
        )

        report = {
            "converged": bool(converged),
            "iterations": iterations,
            "position_error": position_error_norm,
            "orientation_error": orientation_error_norm,
        }

        return q, report

