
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

    def __init__(
        self,
        adapter,
        waypoint_height: float = 0.12,
        position_tolerance: float = 0.008,
        damping: float = 0.01,
        max_joint_step: float = 0.04,
        control_repeat: int = 3,
        cube_rest_height: float = 0.02,
        track_cube: bool = False,
        halt_on_unintended_contact: bool = True,
        orientation_weight: float = 0.10,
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

        self.waypoint_height = waypoint_height
        self.position_tolerance = position_tolerance
        self.control_repeat = control_repeat
        self.orientation_weight = orientation_weight

        self.cube_rest_height = cube_rest_height
        self.track_cube = track_cube
        self.halt_on_unintended_contact = halt_on_unintended_contact

        self.phase = ControllerPhase.APPROACH
        self.joint_targets = {}
        self.gripper_commands = {"left": 1.0, "right": 1.0}
        self.waypoints = {}
        self.cube_anchor = None

        self.right_target_rotation = None
        self.finger_center_offset_local = None

        self.grasp_trigger = None
        self.collision = None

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

        offset_local = (
            gripper_rotation.T
            @ (finger_midpoint_world - gripper_position)
        )

        return offset_local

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

        return np.asarray(
            finger_center_target,
            dtype=float,
        ) - world_offset

    def reset(self, task_spec: TaskSpec) -> None:
        self.phase = ControllerPhase.APPROACH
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

        # Capture the reset orientation exactly once.
        self.right_target_rotation = (
            self.right_kinematics.forward_rotation()
        )

        # Calibrate the local offset using the actual finger geometries.
        self.finger_center_offset_local = (
            self._measure_finger_center_offset()
        )

        diagnostics = self.adapter.get_diagnostics()

        cube = np.array(
            diagnostics["cube_position"],
            dtype=float,
        )

        # The cube may still be falling at reset. Anchor its target
        # to its expected resting height.
        self.cube_anchor = np.array(
            [
                cube[0],
                cube[1],
                self.cube_rest_height,
            ],
            dtype=float,
        )

        # These are desired positions of the finger midpoint.
        self.waypoints = {
            "approach": self.cube_anchor + np.array(
                [0.0, 0.0, self.waypoint_height]
            ),
            "descend": self.cube_anchor + np.array(
                [0.0, 0.0, 0.025]
            ),
        }

        print("\n=== SCRIPTED BASELINE GRIPPER CALIBRATION ===")
        print(
            "Finger midpoint offset in gripper-local frame:",
            np.round(self.finger_center_offset_local, 5),
        )
        print(
            "Finger midpoint offset in world frame:",
            np.round(
                self.right_target_rotation
                @ self.finger_center_offset_local,
                5,
            ),
        )

    @classmethod
    def _unintended_cube_contacts(cls, contacts) -> list[str]:
        """Right-arm geoms other than fingers currently touching the cube."""
        found = []

        for pair in contacts or []:
            if len(pair) != 2 or cls.CUBE_GEOM not in pair:
                continue

            for name in pair:
                if (
                    name != cls.CUBE_GEOM
                    and str(name).startswith(cls.RIGHT_ARM_PREFIX)
                    and "finger" not in str(name)
                ):
                    found.append(str(name))

        return found

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Return one 14D ALOHA action."""

        action = np.zeros(14, dtype=np.float32)

        action[0:6] = self.joint_targets["left"]

        # Keep the left gripper open; this baseline only controls
        # the right arm during the initial approach.
        self.gripper_commands["left"] = 1.0
        action[6] = self.gripper_commands["left"]

        # Keep the right gripper open during approach and descent.
        self.gripper_commands["right"] = 1.0
        action[13] = self.gripper_commands["right"]

        diagnostics = self.adapter.get_diagnostics()

        cube_position = np.asarray(
            diagnostics["cube_position"],
            dtype=float,
        )

        current_position = np.asarray(
            diagnostics["right_gripper_position"],
            dtype=float,
        )

        cube_distance = diagnostics[
            "right_gripper_cube_distance"
        ]

        right_contact = diagnostics[
            "right_gripper_cube_contact"
        ]

        # Stop if the hand body (not a finger) touches the cube.
        if (
            self.halt_on_unintended_contact
            and self.collision is None
            and self.phase in (
                ControllerPhase.APPROACH,
                ControllerPhase.DESCEND,
            )
        ):
            unintended = self._unintended_cube_contacts(
                diagnostics.get("contacts", [])
            )

            if unintended:
                actual_rotation = (
                    self.right_kinematics.forward_rotation()
                )

                actual_joints = (
                    self.right_kinematics.joint_positions()
                )

                if self.track_cube:
                    diagnostic_cube_ref = np.array(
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
                else:
                    diagnostic_cube_ref = self.cube_anchor.copy()

                if self.phase == ControllerPhase.APPROACH:
                    diagnostic_height = self.waypoint_height
                else:
                    diagnostic_height = 0.025

                desired_finger_center = (
                    diagnostic_cube_ref
                    + np.array([0.0, 0.0, diagnostic_height])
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
                    "geoms": sorted(set(unintended)),
                    "cube_position": cube_position.copy(),
                    "right_gripper_position": current_position.copy(),
                    "right_gripper_rotation": actual_rotation.copy(),
                    "actual_joints": actual_joints.copy(),
                    "commanded_joints": self.joint_targets["right"].copy(),
                    "desired_gripper_position": (
                        desired_gripper_position.copy()
                    ),
                    "desired_finger_center": (
                        desired_finger_center.copy()
                    ),
                    "actual_finger_center": (
                        actual_finger_center.copy()
                    ),
                    "position_error": position_error.copy(),
                    "orientation_error_rad": orientation_error.copy(),
                    "orientation_error_norm_rad": float(
                        np.linalg.norm(orientation_error)
                    ),
                }

                # Hold the current arm configuration instead of
                # continuing to push into the cube.
                self.joint_targets["right"] = np.array(
                    self.right_kinematics.joint_positions(),
                    dtype=float,
                )

        if self.collision is not None:
            action[0:6] = self.joint_targets["left"]
            action[7:13] = self.joint_targets["right"]
            return action.astype(np.float32)

        # Use the anchored reset xy by default. Optional tracking follows
        # live cube xy but never chases it below the expected table height.
        if self.track_cube:
            cube_ref = np.array(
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
        else:
            cube_ref = self.cube_anchor.copy()

        # These targets describe where the finger midpoint should be.
        approach_finger_target = cube_ref + np.array(
            [0.0, 0.0, self.waypoint_height]
        )

        descend_finger_target = cube_ref + np.array(
            [0.0, 0.0, 0.025]
        )

        # Convert finger-midpoint targets into gripper-link targets.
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

        else:
            target = current_position

        if self.phase in (
            ControllerPhase.APPROACH,
            ControllerPhase.DESCEND,
        ):
            self.joint_targets["right"] = (
                self.right_kinematics.solve_pose_step(
                    target_position=target,
                    target_rotation=self.right_target_rotation,
                    joint_target=self.joint_targets["right"],
                )
            )

            waypoint_error = np.linalg.norm(
                target - current_position
            )

            if (
                self.phase == ControllerPhase.APPROACH
                and waypoint_error <= self.position_tolerance
            ):
                self.phase = ControllerPhase.DESCEND

            elif (
                self.phase == ControllerPhase.DESCEND
                and right_contact
            ):
                # Proximity alone is not a grasp. Require actual finger contact.
                self.phase = ControllerPhase.GRASP

                self.grasp_trigger = {
                    "right_gripper_cube_contact": bool(
                        right_contact
                    ),
                    "right_gripper_cube_distance": float(
                        cube_distance
                    ),
                    "cube_position": cube_position.copy(),
                    "right_gripper_position": current_position.copy(),
                    "right_gripper_rotation": (
                        self.right_kinematics.forward_rotation()
                    ),
                }

        action[7:13] = self.joint_targets["right"]

        return action.astype(np.float32)

