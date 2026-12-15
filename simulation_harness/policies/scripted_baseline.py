"""Privileged MuJoCo oracle for ALOHA TransferCube.

This baseline uses simulator state for control. It is not a vision-only
policy and should be reported separately from image-based policies.

Cartesian targets refer to the midpoint between the two finger collision
geometries, not the gripper-link origin. The corresponding gripper-link
target is calculated using a model-derived local-frame offset.
"""

from __future__ import annotations

from enum import Enum, auto

import numpy as np

from simulation_harness.config.task_spec import TaskSpec
from simulation_harness.policies.base import Policy
from simulation_harness.policies.kinematics import (
    AlohaKinematics,
    rotation_matrix_error,
)


class ControllerPhase(Enum):
    APPROACH = auto()
    DESCEND = auto()
    GRASP = auto()
    LIFT = auto()
    LEFT_APPROACH = auto()
    LEFT_CONTACT = auto()
    TRANSFER_HOLD = auto()
    DONE = auto()


class ScriptedBaselinePolicy(Policy):
    """Simulator-privileged Cartesian controller."""

    CUBE_GEOM = "red_box"
    RIGHT_ARM_PREFIX = "vx300s_right/"

    GRIPPER_BODY = "vx300s_right/gripper_link"

    FINGER_GEOMS = (
        "vx300s_right/10_left_gripper_finger",
        "vx300s_right/10_right_gripper_finger",
    )

    NON_FINGER_GRIPPER_GEOMS = (
        "vx300s_right/6_wrist",
        "vx300s_right/7_gripper",
        "vx300s_right/9_gripper_bar",
    )

    CARTESIAN_MAX_STEP = 0.004

    def __init__(
        self,
        adapter,
        waypoint_height: float = 0.14,
        position_tolerance: float = 0.008,
        damping: float = 0.01,
        max_joint_step: float = 0.04,
        control_repeat: int = 3,
        cube_rest_height: float = 0.02,
        track_cube: bool = False,
        halt_on_unintended_contact: bool = True,
        orientation_weight: float = 0.3,
        pitch_deg: float = 60.0,
        hover_height: float = 0.14,
        grasp_dz: float = 0.038,
        orientation_tolerance: float = 0.05,
        close_steps: int = 25,
        lift_height: float = 0.12,
    ):
        self.adapter = adapter
        self.physics = adapter.physics

        self.right_kinematics = AlohaKinematics(
            self.physics,
            side="right",
            damping=damping,
            max_joint_step=max_joint_step,
            orientation_weight=orientation_weight,
        )

        self.left_kinematics = AlohaKinematics(
            self.physics,
            side="left",
            damping=damping,
            max_joint_step=max_joint_step,
            orientation_weight=orientation_weight,
        )

        self.waypoint_height = float(hover_height)
        self.position_tolerance = float(position_tolerance)
        self.control_repeat = int(control_repeat)
        self.orientation_weight = float(orientation_weight)

        self.pitch_deg = float(pitch_deg)
        self.grasp_dz = float(grasp_dz)
        self.orientation_tolerance = float(orientation_tolerance)
        self.close_steps = int(close_steps)
        self.lift_height = float(lift_height)

        if self.close_steps <= 0:
            raise ValueError("close_steps must be positive.")
        if self.waypoint_height <= 0.0:
            raise ValueError("hover_height must be positive.")
        if self.lift_height <= 0.0:
            raise ValueError("lift_height must be positive.")
        if self.grasp_dz < 0.0:
            raise ValueError("grasp_dz cannot be negative.")

        self.cube_rest_height = float(cube_rest_height)
        self.track_cube = bool(track_cube)
        self.halt_on_unintended_contact = bool(
            halt_on_unintended_contact
        )

        self.phase = ControllerPhase.APPROACH
        self.phase_steps = 0

        self.joint_targets = {}
        self.gripper_commands = {"left": 1.0, "right": 1.0}
        self.waypoints = {}
        self.cube_anchor = None

        self.right_target_rotation = None
        self.finger_center_offset_local = None

        self.grasp_trigger = None
        self.collision = None

    @staticmethod
    def _pitched_rotation(pitch_deg: float) -> np.ndarray:
        """Build the right-gripper target orientation from the measured reset frame."""
        phi = np.radians(pitch_deg)

        x_axis = np.array(
            [-np.cos(phi), 0.0, -np.sin(phi)],
            dtype=float,
        )
        y_axis = np.array([0.0, -1.0, 0.0], dtype=float)
        z_axis = np.cross(x_axis, y_axis)

        rotation = np.column_stack([x_axis, y_axis, z_axis])

        if not np.allclose(
            rotation.T @ rotation,
            np.eye(3),
            atol=1e-8,
        ):
            raise RuntimeError("Pitched gripper rotation is not orthonormal.")

        if np.linalg.det(rotation) < 0.999999:
            raise RuntimeError("Pitched gripper rotation is not right-handed.")

        return rotation

    @staticmethod
    def _rate_limit(
        goal: np.ndarray,
        current: np.ndarray,
        max_step: float,
    ) -> np.ndarray:
        """Limit Cartesian target displacement per control step."""
        delta = np.asarray(goal, dtype=float) - np.asarray(
            current,
            dtype=float,
        )
        distance = float(np.linalg.norm(delta))

        if distance <= max_step:
            return np.asarray(goal, dtype=float)

        return (
            np.asarray(current, dtype=float)
            + delta * (max_step / distance)
        )

    def _measure_finger_center_offset(self) -> np.ndarray:
        """Measure the finger-geometry midpoint in the gripper-link frame."""
        model = self.physics.model
        data = self.physics.data

        try:
            gripper_body_id = model.name2id(
                self.GRIPPER_BODY,
                "body",
            )

            finger_geom_ids = [
                model.name2id(name, "geom")
                for name in self.FINGER_GEOMS
            ]

        except Exception as exc:
            raise RuntimeError(
                "Could not identify the right gripper body or both "
                "finger collision geometries. Check the MuJoCo model "
                "names before running the scripted baseline."
            ) from exc

        gripper_position = np.asarray(
            data.xpos[gripper_body_id],
            dtype=float,
        )

        gripper_rotation = np.asarray(
            data.xmat[gripper_body_id],
            dtype=float,
        ).reshape(3, 3)

        finger_positions = np.asarray(
            [
                data.geom_xpos[geom_id]
                for geom_id in finger_geom_ids
            ],
            dtype=float,
        )

        finger_midpoint_world = finger_positions.mean(axis=0)

        return (
            gripper_rotation.T
            @ (finger_midpoint_world - gripper_position)
        )

    def _gripper_target_for_finger_center(
        self,
        finger_center_target: np.ndarray,
    ) -> np.ndarray:
        """Convert a desired finger midpoint into a gripper-link target."""
        if (
            self.right_target_rotation is None
            or self.finger_center_offset_local is None
        ):
            raise RuntimeError(
                "Gripper geometry calibration has not been initialized. "
                "Call reset() before requesting Cartesian targets."
            )

        world_offset = (
            self.right_target_rotation
            @ self.finger_center_offset_local
        )

        return (
            np.asarray(finger_center_target, dtype=float)
            - world_offset
        )

    def finger_target(
        self,
        phase: ControllerPhase,
        cube_ref: np.ndarray,
    ) -> np.ndarray:
        """Return the finger-midpoint target for the requested phase."""
        if phase == ControllerPhase.APPROACH:
            height = self.waypoint_height
        elif phase in (
            ControllerPhase.DESCEND,
            ControllerPhase.GRASP,
        ):
            height = self.grasp_dz
        else:
            raise ValueError(
                f"No finger target is defined for phase {phase.name}."
            )

        return (
            np.asarray(cube_ref, dtype=float)
            + np.array([0.0, 0.0, height], dtype=float)
        )

    def _cube_reference(
        self,
        cube_position: np.ndarray,
    ) -> np.ndarray:
        """Return the fixed or live cube reference used by the controller."""
        if self.track_cube:
            return np.array(
                [
                    cube_position[0],
                    cube_position[1],
                    max(
                        float(cube_position[2]),
                        self.cube_rest_height,
                    ),
                ],
                dtype=float,
            )

        return self.cube_anchor.copy()

    @classmethod
    def _unintended_cube_contacts(cls, contacts) -> list[str]:
        """Right-arm geoms, including fingers, currently touching the cube."""
        found = []

        for pair in contacts or []:
            if len(pair) != 2 or cls.CUBE_GEOM not in pair:
                continue

            for name in pair:
                name = str(name)
                if (
                    name != cls.CUBE_GEOM
                    and name.startswith(cls.RIGHT_ARM_PREFIX)
                ):
                    found.append(name)

        return sorted(set(found))

    @classmethod
    def _unintended_table_contacts(cls, contacts) -> list[str]:
        """Detect non-finger right-arm geoms contacting the table."""
        found = []

        for pair in contacts or []:
            if len(pair) != 2 or "table" not in pair:
                continue

            for name in pair:
                name = str(name)
                if (
                    name.startswith(cls.RIGHT_ARM_PREFIX)
                    and name not in cls.FINGER_GEOMS
                ):
                    found.append(name)

        return sorted(set(found))

    def _record_collision(
        self,
        diagnostics: dict,
        cube_position: np.ndarray,
        current_position: np.ndarray,
        diagnostic_cube_ref: np.ndarray,
        offending_geoms: list[str],
    ) -> None:
        actual_rotation = self.right_kinematics.forward_rotation()
        actual_joints = self.right_kinematics.joint_positions()

        desired_finger_center = self.finger_target(
            self.phase,
            diagnostic_cube_ref,
        )

        desired_gripper_position = (
            self._gripper_target_for_finger_center(
                desired_finger_center
            )
        )

        actual_finger_center = (
            current_position
            + actual_rotation @ self.finger_center_offset_local
        )

        position_error = (
            desired_gripper_position - current_position
        )

        orientation_error = rotation_matrix_error(
            self.right_target_rotation,
            actual_rotation,
        )

        self.collision = {
            "phase": self.phase.name,
            "geoms": sorted(set(offending_geoms)),
            "cube_position": cube_position.copy(),
            "right_gripper_position": current_position.copy(),
            "right_gripper_rotation": actual_rotation.copy(),
            "actual_joints": actual_joints.copy(),
            "commanded_joints": self.joint_targets["right"].copy(),
            "desired_gripper_position": desired_gripper_position.copy(),
            "desired_finger_center": desired_finger_center.copy(),
            "actual_finger_center": actual_finger_center.copy(),
            "position_error": position_error.copy(),
            "orientation_error_rad": orientation_error.copy(),
            "orientation_error_norm_rad": float(
                np.linalg.norm(orientation_error)
            ),
        }

        self.joint_targets["right"] = np.array(
            actual_joints,
            dtype=float,
        )

    def reset(self, task_spec: TaskSpec) -> None:
        self.phase = ControllerPhase.APPROACH
        self.phase_steps = 0
        self.grasp_trigger = None
        self.collision = None

        self.joint_targets = {
            "left": self.left_kinematics.joint_positions(),
            "right": self.right_kinematics.joint_positions(),
        }

        self.gripper_commands = {
            "left": 1.0,
            "right": 1.0,
        }

        reset_rotation = self.right_kinematics.forward_rotation()

        assert reset_rotation[0, 0] < -0.9, (
            "Unexpected reset orientation; measured gripper-frame "
            "assumption is no longer valid."
        )

        self.right_target_rotation = self._pitched_rotation(
            self.pitch_deg
        )

        self.finger_center_offset_local = (
            self._measure_finger_center_offset()
        )

        diagnostics = self.adapter.get_diagnostics()

        cube = np.asarray(
            diagnostics["cube_position"],
            dtype=float,
        )

        self.cube_anchor = np.array(
            [
                cube[0],
                cube[1],
                self.cube_rest_height,
            ],
            dtype=float,
        )

        self.waypoints = {
            "approach": self.finger_target(
                ControllerPhase.APPROACH,
                self.cube_anchor,
            ),
            "descend": self.finger_target(
                ControllerPhase.DESCEND,
                self.cube_anchor,
            ),
        }

        print("\n=== SCRIPTED BASELINE GRIPPER CALIBRATION ===")
        print(
            "Finger midpoint offset in gripper-local frame:",
            np.round(self.finger_center_offset_local, 5),
        )
        print(
            "Finger midpoint offset in target world frame:",
            np.round(
                self.right_target_rotation
                @ self.finger_center_offset_local,
                5,
            ),
        )
        print(
            f"Target pitch: {self.pitch_deg:.1f} degrees; "
            f"grasp dz: {self.grasp_dz:.3f} m; "
            f"hover height: {self.waypoint_height:.3f} m"
        )

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Return one 14D ALOHA action."""
        action = np.zeros(14, dtype=np.float32)

        action[0:6] = self.joint_targets["left"]

        self.gripper_commands["left"] = 1.0
        action[6] = self.gripper_commands["left"]

        diagnostics = self.adapter.get_diagnostics()

        cube_position = np.asarray(
            diagnostics["cube_position"],
            dtype=float,
        )

        current_position = np.asarray(
            diagnostics["right_gripper_position"],
            dtype=float,
        )

        cube_distance = float(
            diagnostics["right_gripper_cube_distance"]
        )

        right_contact = bool(
            diagnostics["right_gripper_cube_contact"]
        )

        right_both_fingers_contact = bool(
            diagnostics.get("right_both_fingers_contact", False)
        )

        contacts = diagnostics.get("contacts", [])

        if (
            self.halt_on_unintended_contact
            and self.collision is None
            and self.phase in (
                ControllerPhase.APPROACH,
                ControllerPhase.DESCEND,
            )
        ):
            unintended_cube = self._unintended_cube_contacts(contacts)
            unintended_table = self._unintended_table_contacts(contacts)
            unintended = sorted(
                set(unintended_cube + unintended_table)
            )

            if unintended:
                cube_ref_for_diagnostic = self._cube_reference(
                    cube_position
                )

                self._record_collision(
                    diagnostics,
                    cube_position,
                    current_position,
                    cube_ref_for_diagnostic,
                    unintended,
                )

        if self.collision is not None:
            self.gripper_commands["right"] = 1.0
            action[13] = self.gripper_commands["right"]
            action[7:13] = self.joint_targets["right"]
            return action.astype(np.float32)

        cube_ref = self._cube_reference(cube_position)

        approach_finger_target = self.finger_target(
            ControllerPhase.APPROACH,
            cube_ref,
        )

        descend_finger_target = self.finger_target(
            ControllerPhase.DESCEND,
            cube_ref,
        )

        approach_target = self._gripper_target_for_finger_center(
            approach_finger_target
        )

        descend_target = self._gripper_target_for_finger_center(
            descend_finger_target
        )

        if self.phase == ControllerPhase.APPROACH:
            target = approach_target
        elif self.phase == ControllerPhase.DESCEND:
            target = descend_target
        elif self.phase == ControllerPhase.LIFT:
            target = descend_target + np.array(
                [0.0, 0.0, self.lift_height]
            )
        else:
            target = current_position

        if self.phase in (
            ControllerPhase.APPROACH,
            ControllerPhase.DESCEND,
            ControllerPhase.LIFT,
        ):
            rate_limited_target = self._rate_limit(
                target,
                current_position,
                self.CARTESIAN_MAX_STEP,
            )

            self.joint_targets["right"] = (
                self.right_kinematics.solve_pose_step(
                    target_position=rate_limited_target,
                    target_rotation=self.right_target_rotation,
                    joint_target=self.joint_targets["right"],
                )
            )

        actual_rotation = self.right_kinematics.forward_rotation()

        orientation_error = float(
            np.linalg.norm(
                rotation_matrix_error(
                    self.right_target_rotation,
                    actual_rotation,
                )
            )
        )

        actual_finger_center = (
            current_position
            + actual_rotation @ self.finger_center_offset_local
        )

        if self.phase == ControllerPhase.APPROACH:
            xy_error = float(
                np.linalg.norm(
                    approach_finger_target[:2]
                    - actual_finger_center[:2]
                )
            )

            position_error = float(
                np.linalg.norm(
                    approach_target - current_position
                )
            )

            if (
                xy_error <= self.position_tolerance
                and position_error <= self.position_tolerance
                and orientation_error <= self.orientation_tolerance
            ):
                # Re-anchor XY at the end of approach, before descent.
                self.cube_anchor[:2] = cube_position[:2]
                cube_ref = self.cube_anchor.copy()

                approach_finger_target = self.finger_target(
                    ControllerPhase.APPROACH,
                    cube_ref,
                )

                descend_finger_target = self.finger_target(
                    ControllerPhase.DESCEND,
                    cube_ref,
                )

                self.waypoints = {
                    "approach": approach_finger_target.copy(),
                    "descend": descend_finger_target.copy(),
                }

                descend_target = (
                    self._gripper_target_for_finger_center(
                        descend_finger_target
                    )
                )

                self.phase = ControllerPhase.DESCEND
                self.phase_steps = 0

        elif self.phase == ControllerPhase.DESCEND:
            # Translation error is equivalent in link and finger-midpoint
            # coordinates because the calibrated offset is fixed.
            err = descend_target - current_position
            xy_error = float(np.linalg.norm(err[:2]))
            z_error = float(abs(err[2]))

            finger_table_contact = any(
                len(pair) == 2
                and "table" in pair
                and any(
                    str(name) in self.FINGER_GEOMS
                    for name in pair
                )
                for pair in contacts or []
            )

            ready = (
                xy_error <= 0.004
                and (
                    z_error <= 0.006
                    or (
                        finger_table_contact
                        and z_error <= 0.015
                    )
                )
            )

            if ready:
                cube_displacement = float(
                    np.linalg.norm(cube_position - self.cube_anchor)
                )

                self.phase = ControllerPhase.GRASP
                self.phase_steps = 0

                self.grasp_trigger = {
                    "right_gripper_cube_contact": right_contact,
                    "right_both_fingers_contact": (
                        right_both_fingers_contact
                    ),
                    "right_gripper_cube_distance": cube_distance,
                    "cube_position": cube_position.copy(),
                    "cube_displacement": cube_displacement,
                    "right_gripper_position": current_position.copy(),
                    "right_gripper_rotation": actual_rotation.copy(),
                    "finger_center_position": actual_finger_center.copy(),
                    "finger_error_xy": xy_error,
                    "finger_error_z": z_error,
                    "finger_table_contact": finger_table_contact,
                }

        if self.phase == ControllerPhase.GRASP:
            self.phase_steps += 1

            self.gripper_commands["right"] = max(
                0.0,
                1.0 - self.phase_steps / self.close_steps,
            )

            if (
                self.phase_steps >= self.close_steps + 10
                and right_both_fingers_contact
            ):
                self.phase = ControllerPhase.LIFT
                self.phase_steps = 0

        elif self.phase in (
            ControllerPhase.LIFT,
            ControllerPhase.LEFT_APPROACH,
            ControllerPhase.LEFT_CONTACT,
            ControllerPhase.TRANSFER_HOLD,
            ControllerPhase.DONE,
        ):
            self.gripper_commands["right"] = 0.0

        else:
            self.gripper_commands["right"] = 1.0

        if self.phase == ControllerPhase.LIFT:
            lift_target_finger = (
                descend_finger_target
                + np.array([0.0, 0.0, self.lift_height])
            )

            lift_error = np.linalg.norm(
                lift_target_finger - actual_finger_center
            )

            if (
                lift_error <= self.position_tolerance
                and cube_position[2] > self.cube_rest_height + 0.03
                and right_both_fingers_contact
            ):
                self.phase = ControllerPhase.LEFT_APPROACH
                self.phase_steps = 0

        action[7:13] = self.joint_targets["right"]
        action[13] = self.gripper_commands["right"]

        return action.astype(np.float32)
