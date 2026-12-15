"""Privileged MuJoCo oracle for ALOHA TransferCube.

This baseline reads simulator state (cube pose, contacts) for control. It is
not a vision policy and must be reported separately from image-based
policies. Its purpose is to validate the environment and the evaluator.

How it works
------------
The task is executed as a phase-gated script. On entering a phase, the
oracle plans a joint-space trajectory for that phase **once** (inverse
kinematics is solved on a private copy of the MuJoCo state, see
``ArmIKSolver``) and then streams one absolute joint target per control step.
Phase transitions are gated on measured state (tracking error, finger
contacts), with timeouts, so failures are visible rather than hidden.

Why the previous controller failed
----------------------------------
1. Velocity starvation. Each step it re-anchored the command on the *actual*
   joints and added one small damped-least-squares step. The position servos
   only cover part of that step within one 20 ms control period, so the arm
   crawled at ~0.75 mm/step and spent 293 of the 300-step horizon reaching
   the hover point.
2. Wrong grasp point. Its Cartesian targets referred to the centroid of the
   finger meshes (x = 0.093 m in the gripper frame), but the collision
   fingers span x = 0.064 .. 0.154 m. At 60 degrees pitch that put the pads
   about 2.3 cm to the side of the cube centre and 4 cm too high.
3. The CLOSE -> LIFT gate read a ``right_both_fingers_contact`` key that the
   adapter never produced, so it could never lift.

Tool-centre point (TCP)
-----------------------
The TCP is a point on the gripper-link x axis between the two finger pads.
At x = 0.135 m, with the 60 degree pick pitch, the cube centre sits in the
distal pad region and the fingertips (x = 0.154 m) stay above the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto

import numpy as np

from simulation_harness.config.task_spec import TaskSpec
from simulation_harness.policies.base import Policy
from simulation_harness.policies.kinematics import (
    ArmIKSolver,
    interpolate_rotation,
    rotation_matrix_error,
)


CUBE_HALF_SIZE = 0.02


class ControllerPhase(Enum):
    REACH = auto()          # right: move above the cube; left: move to stand-off
    DESCEND = auto()        # right: straight-line descent around the cube
    CLOSE = auto()          # right: close gripper until both fingers touch
    LIFT = auto()           # right: vertical lift off the table
    TRANSPORT = auto()      # right: carry cube to the handover point
    LEFT_APPROACH = auto()  # left: straight-line approach onto the cube
    LEFT_CLOSE = auto()     # left: close gripper until both fingers touch
    RIGHT_RELEASE = auto()  # right: open gripper
    RIGHT_RETREAT = auto()  # right: back away along its approach axis
    HOLD = auto()           # both: hold; left keeps the cube in the air
    FAILED = auto()         # a gate timed out; arms hold their last targets


@dataclass(frozen=True)
class OracleConfig:
    """Tunable geometry and timing for the scripted oracle (steps at 50 Hz)."""

    tcp_offset: tuple[float, float, float] = (0.135, 0.0, 0.0)

    pick_pitch_deg: float = 60.0
    pregrasp_height: float = 0.08     # TCP height above the cube centre
    grasp_height: float = 0.006       # TCP height above the cube centre
    lift_height: float = 0.08

    handover_position: tuple[float, float, float] = (0.0, 0.5, 0.22)
    left_standoff: float = 0.10       # pre-approach distance along left x axis
    # Left TCP stops short of the cube centre so its upper finger does not
    # brush the right fingers (measured: 0 arm-arm contacts over 200 seeds).
    left_insertion: float = -0.015
    right_retreat_distance: float = 0.10

    reach_steps: int = 50
    left_prepare_steps: int = 80
    descend_steps: int = 25
    lift_steps: int = 20
    transport_steps: int = 45
    left_align_steps: int = 10
    left_approach_steps: int = 30
    right_retreat_steps: int = 25

    settle_tolerance: float = 0.004   # TCP error (m) required before closing
    settle_timeout: int = 20
    close_min_steps: int = 6
    close_timeout: int = 30
    release_steps: int = 10


def _min_jerk(fraction: float) -> float:
    s = float(np.clip(fraction, 0.0, 1.0))
    return s**3 * (10.0 - 15.0 * s + 6.0 * s**2)


def _rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _quaternion_to_matrix(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(
        quaternion
    )
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class _Trajectory:
    """Pre-planned joint targets, one row per control step."""

    def __init__(self, joints: np.ndarray):
        self.joints = np.asarray(joints, dtype=np.float64)
        self.index = 0

    def next(self) -> np.ndarray:
        row = self.joints[min(self.index, len(self.joints) - 1)]
        self.index += 1
        return row.copy()

    @property
    def done(self) -> bool:
        return self.index >= len(self.joints)

    @property
    def final(self) -> np.ndarray:
        return self.joints[-1].copy()


class ScriptedBaselinePolicy(Policy):
    """Simulator-privileged, phase-gated scripted oracle for TransferCube."""

    name = "scripted_oracle"

    CUBE_GEOM = "red_box"
    # Nominal poses need |roll| <= ~pi/2 (the left handover pose uses a 90 deg
    # wrist rotation); beyond 0.75*pi the IK has flipped the wrist.
    MAX_ROLL = 0.75 * np.pi

    def __init__(
        self,
        adapter,
        config: OracleConfig | None = None,
        verbose: bool = False,
    ):
        self.adapter = adapter
        self.physics = adapter.physics
        self.config = config or OracleConfig()
        self.verbose = bool(verbose)

        tcp = np.asarray(self.config.tcp_offset, dtype=np.float64)
        self.right_ik = ArmIKSolver(self.physics, "right", tcp)
        self.left_ik = ArmIKSolver(self.physics, "left", tcp)

        self._clear_episode_state()

    # ------------------------------------------------------------------
    # Episode state
    # ------------------------------------------------------------------

    def _clear_episode_state(self) -> None:
        self.phase = ControllerPhase.REACH
        self.phase_steps = 0
        self.step_count = 0

        self.joint_targets: dict[str, np.ndarray] = {}
        self.gripper_commands = {"left": 1.0, "right": 1.0}
        self.trajectories: dict[str, _Trajectory | None] = {
            "left": None,
            "right": None,
        }
        self.targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        self.right_pick_rotation: np.ndarray | None = None
        self.left_grasp_rotation: np.ndarray | None = None

        self.phase_log: list[tuple[int, str]] = []
        self.events: dict[str, dict] = {}
        self.failure_reason: str | None = None

    def reset(self, task_spec: TaskSpec) -> None:
        """Plan the first phase from the freshly reset simulator state."""
        self._clear_episode_state()
        self.task_spec = task_spec

        self.joint_targets = {
            "left": self.left_ik.live_joint_positions(),
            "right": self.right_ik.live_joint_positions(),
        }

        cube_position, cube_rotation = self._cube_pose()
        self.right_pick_rotation = self._pick_rotation(cube_rotation)

        # Right arm: hover above the cube (TCP above the cube centre at the
        # resting height; the cube is still settling right after reset).
        rest_centre = np.array(
            [cube_position[0], cube_position[1], CUBE_HALF_SIZE]
        )
        hover = rest_centre + np.array([0.0, 0.0, self.config.pregrasp_height])
        self.trajectories["right"] = self._plan_joint_move(
            "right", hover, self.right_pick_rotation, self.config.reach_steps
        )

        # Left arm: move to a stand-off in front of the handover point.
        handover = np.asarray(self.config.handover_position, dtype=np.float64)
        left_rotation = self._nominal_left_rotation()
        standoff = handover - self.config.left_standoff * left_rotation[:, 0]
        self.trajectories["left"] = self._plan_joint_move(
            "left", standoff, left_rotation, self.config.left_prepare_steps
        )

        self.phase_log.append((0, self.phase.name))
        self._log(
            f"reset: cube={np.round(cube_position, 4)} "
            f"hover={np.round(hover, 4)} standoff={np.round(standoff, 4)}"
        )

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    def _cube_pose(self) -> tuple[np.ndarray, np.ndarray]:
        state = np.asarray(self.adapter.task.get_env_state(self.physics))
        return state[:3].copy(), _quaternion_to_matrix(state[3:7])

    def _pick_rotation(self, cube_rotation: np.ndarray) -> np.ndarray:
        """Right-gripper pick orientation, pitched down, aligned to cube yaw.

        The nominal frame (yaw 0) points the gripper x axis towards -x and
        down by ``pick_pitch_deg``, with the fingers closing along world y.
        The cube is 90-degree symmetric, so we pick the face-aligned yaw
        closest to nominal.
        """
        phi = np.radians(self.config.pick_pitch_deg)
        x_axis = np.array([-np.cos(phi), 0.0, -np.sin(phi)])
        y_axis = np.array([0.0, -1.0, 0.0])
        nominal = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])

        cube_x = cube_rotation[:, 0]
        cube_yaw = np.arctan2(cube_x[1], cube_x[0])
        yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4

        return _rotation_z(yaw) @ nominal

    @staticmethod
    def _nominal_left_rotation() -> np.ndarray:
        """Left gripper pointing +x with its fingers closing along world z."""
        return np.column_stack(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
        )

    def _left_grasp_rotation(self, cube_rotation: np.ndarray) -> np.ndarray:
        """Align the left gripper with the faces of the (held) cube.

        The finger-closing axis (left local y) follows the cube axis closest
        to world z; the approach axis (local x) follows the cube axis closest
        to world +x. Falls back to nominal if the cube is badly tilted.
        """
        nominal = self._nominal_left_rotation()
        axes = [cube_rotation[:, i] for i in range(3)]

        def closest(direction, exclude=None):
            best, best_dot, best_index = None, -np.inf, None
            for index, axis in enumerate(axes):
                if index == exclude:
                    continue
                for sign in (1.0, -1.0):
                    dot = float(sign * axis @ direction)
                    if dot > best_dot:
                        best, best_dot, best_index = sign * axis, dot, index
            return best, best_dot, best_index

        y_axis, y_dot, y_index = closest(nominal[:, 1])
        x_axis, x_dot, _ = closest(nominal[:, 0], exclude=y_index)

        if y_dot < np.cos(np.radians(35)) or x_dot < np.cos(np.radians(35)):
            return nominal

        rotation = np.column_stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
        return rotation

    def _solver(self, side: str) -> ArmIKSolver:
        return self.right_ik if side == "right" else self.left_ik

    def _ik(
        self,
        side: str,
        position: np.ndarray,
        rotation: np.ndarray,
        seed: np.ndarray,
    ) -> np.ndarray:
        joints, report = self._solver(side).solve(position, rotation, seed)
        if not report["converged"]:
            raise RuntimeError(
                f"{side} IK did not converge for TCP {np.round(position, 4)}: "
                f"{report}"
            )
        # The two roll joints can reach the same pose with a ~pi flip, which
        # then runs into the +/-pi joint limits on later moves.
        rolls = np.abs(joints[[3, 5]])
        if np.any(rolls > self.MAX_ROLL):
            raise RuntimeError(
                f"{side} IK switched to a flipped-wrist branch for TCP "
                f"{np.round(position, 4)}: joints {np.round(joints, 3)}"
            )
        return joints

    def _ik_best(
        self,
        side: str,
        position: np.ndarray,
        rotation: np.ndarray,
        start_joints: np.ndarray,
    ) -> np.ndarray:
        """Solve a far-away IK goal from several seeds; keep the tidiest.

        The reset pose has wrist_angle = -0.3 rad, close to the wrist
        singularity where forearm_roll and wrist_rotate are nearly parallel.
        A single DLS solve (or a Cartesian continuation) from there can slide
        onto a branch with large counter-rotating rolls that later runs into
        the +/-pi limits. We therefore also seed from roll-free postures and
        pick the converged solution with the least roll, then the least
        joint travel.
        """
        start = np.asarray(start_joints, dtype=np.float64)
        seeds = [start]
        for wrist_angle in (0.6, 1.2, -0.6):
            for wrist_rotate in (0.0, np.pi / 2, -np.pi / 2):
                seed = start.copy()
                seed[3] = 0.0
                seed[4] = wrist_angle
                seed[5] = wrist_rotate
                seeds.append(seed)

        best, best_cost = None, np.inf
        for seed in seeds:
            joints, report = self._solver(side).solve(position, rotation, seed)
            if not report["converged"]:
                continue
            roll = float(np.abs(joints[3]) + np.abs(joints[5]))
            cost = roll + 0.25 * float(np.linalg.norm(joints - start))
            if cost < best_cost:
                best, best_cost = joints, cost

        if best is None:
            raise RuntimeError(
                f"{side} IK did not converge from any seed for TCP "
                f"{np.round(position, 4)}"
            )

        # Re-run through the guarded solver for the branch check.
        return self._ik(side, position, rotation, best)

    def _plan_joint_move(
        self,
        side: str,
        position: np.ndarray,
        rotation: np.ndarray,
        steps: int,
    ) -> _Trajectory:
        """Min-jerk joint-space interpolation to an IK goal."""
        start = self.joint_targets[side].copy()
        goal = self._ik_best(side, position, rotation, start)
        self.targets[side] = (np.asarray(position).copy(), rotation.copy())

        rows = [
            start + _min_jerk((k + 1) / steps) * (goal - start)
            for k in range(steps)
        ]
        return _Trajectory(np.array(rows))

    def _plan_cartesian_move(
        self,
        side: str,
        position: np.ndarray,
        rotation: np.ndarray,
        steps: int,
        start_joints: np.ndarray | None = None,
    ) -> _Trajectory:
        """Straight-line TCP path (geodesic rotation), min-jerk timed."""
        if start_joints is None:
            start_joints = self.joint_targets[side]
        start_joints = np.asarray(start_joints, dtype=np.float64).copy()
        start_position, start_rotation = self._solver(side).forward(start_joints)

        rows = []
        seed = start_joints
        for k in range(steps):
            s = _min_jerk((k + 1) / steps)
            waypoint = start_position + s * (np.asarray(position) - start_position)
            waypoint_rotation = interpolate_rotation(start_rotation, rotation, s)
            seed = self._ik(side, waypoint, waypoint_rotation, seed)
            rows.append(seed.copy())

        self.targets[side] = (np.asarray(position).copy(), rotation.copy())
        return _Trajectory(np.array(rows))

    def _tcp_error(self, side: str) -> float:
        if side not in self.targets:
            return float("inf")
        target_position, _ = self.targets[side]
        position, _ = self._solver(side).live_tcp_pose()
        return float(np.linalg.norm(target_position - position))

    # ------------------------------------------------------------------
    # Contacts (privileged)
    # ------------------------------------------------------------------

    def _finger_contacts(self) -> dict[str, bool]:
        diagnostics = self.adapter.get_diagnostics()
        return {
            "right_both": bool(diagnostics["right_both_fingers_cube_contact"]),
            "left_both": bool(diagnostics["left_both_fingers_cube_contact"]),
            "right_any": bool(diagnostics["right_any_finger_cube_contact"]),
            "left_any": bool(diagnostics["left_any_finger_cube_contact"]),
            "table": bool(diagnostics["cube_table_contact"]),
        }

    # ------------------------------------------------------------------
    # Phase machine
    # ------------------------------------------------------------------

    def _enter(self, phase: ControllerPhase, **event) -> None:
        self.phase = phase
        self.phase_steps = 0
        self.phase_log.append((self.step_count, phase.name))
        cube_position, _ = self._cube_pose()
        self.events[phase.name] = {
            "step": self.step_count,
            "cube_position": cube_position,
            **event,
        }
        self._log(f"step {self.step_count:3d}: -> {phase.name} {event}")

    def _fail(self, reason: str) -> None:
        self.failure_reason = reason
        self.trajectories = {"left": None, "right": None}
        self._enter(ControllerPhase.FAILED, reason=reason)

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[oracle] {message}")

    def _advance_trajectories(self) -> None:
        for side in ("left", "right"):
            trajectory = self.trajectories[side]
            if trajectory is not None:
                self.joint_targets[side] = trajectory.next()

    def _done(self, side: str) -> bool:
        trajectory = self.trajectories[side]
        return trajectory is None or trajectory.done

    def _update_phase(self) -> None:
        cfg = self.config
        phase = self.phase

        if phase == ControllerPhase.REACH:
            self.gripper_commands["right"] = 1.0
            self.gripper_commands["left"] = 1.0

            if self._done("right"):
                hover_error = self._tcp_error("right")
                cube_position, _ = self._cube_pose()
                grasp = cube_position + np.array([0.0, 0.0, cfg.grasp_height])
                self.trajectories["right"] = self._plan_cartesian_move(
                    "right", grasp, self.right_pick_rotation, cfg.descend_steps
                )
                self._enter(
                    ControllerPhase.DESCEND,
                    grasp_target=grasp,
                    hover_error=hover_error,
                )

        elif phase == ControllerPhase.DESCEND:
            if self._done("right"):
                error = self._tcp_error("right")
                settled = error <= cfg.settle_tolerance
                late = self.phase_steps >= cfg.descend_steps + cfg.settle_timeout

                if settled or late:
                    self._enter(
                        ControllerPhase.CLOSE,
                        tcp_error=error,
                        settled=settled,
                    )

        elif phase == ControllerPhase.CLOSE:
            self.gripper_commands["right"] = 0.0
            contacts = self._finger_contacts()

            if (
                self.phase_steps >= cfg.close_min_steps
                and contacts["right_both"]
            ):
                position, rotation = self.right_ik.forward(
                    self.joint_targets["right"]
                )
                lift = position + np.array([0.0, 0.0, cfg.lift_height])
                self.trajectories["right"] = self._plan_cartesian_move(
                    "right", lift, rotation, cfg.lift_steps
                )
                self._enter(ControllerPhase.LIFT)

            elif self.phase_steps >= cfg.close_timeout:
                self._fail("right gripper did not close on the cube")

        elif phase == ControllerPhase.LIFT:
            self.gripper_commands["right"] = 0.0

            if self._done("right"):
                # Carry the cube to the handover point with the nominal
                # (zero-yaw) wrist, so the cube arrives face-aligned with the
                # left gripper even if it was picked up at a yaw.
                handover = np.asarray(cfg.handover_position, dtype=np.float64)
                self.trajectories["right"] = self._plan_cartesian_move(
                    "right",
                    handover,
                    self._pick_rotation(np.eye(3)),
                    cfg.transport_steps,
                )
                self._enter(
                    ControllerPhase.TRANSPORT,
                    cube_lifted=not self._finger_contacts()["table"],
                )

        elif phase == ControllerPhase.TRANSPORT:
            self.gripper_commands["right"] = 0.0

            if self._done("right") and self._done("left"):
                cube_position, cube_rotation = self._cube_pose()
                rotation = self._left_grasp_rotation(cube_rotation)
                self.left_grasp_rotation = rotation

                # Re-centre the stand-off on the cube as it is actually held,
                # then approach in a straight line along the left x axis.
                standoff = cube_position - cfg.left_standoff * rotation[:, 0]
                goal = cube_position + cfg.left_insertion * rotation[:, 0]

                align = self._plan_cartesian_move(
                    "left", standoff, rotation, cfg.left_align_steps
                )
                approach = self._plan_cartesian_move(
                    "left",
                    goal,
                    rotation,
                    cfg.left_approach_steps,
                    start_joints=align.final,
                )
                self.trajectories["left"] = _Trajectory(
                    np.vstack([align.joints, approach.joints])
                )
                self._enter(
                    ControllerPhase.LEFT_APPROACH,
                    held_cube_position=cube_position,
                )

        elif phase == ControllerPhase.LEFT_APPROACH:
            self.gripper_commands["right"] = 0.0
            self.gripper_commands["left"] = 1.0

            if self._done("left"):
                error = self._tcp_error("left")
                late = self.phase_steps >= (
                    cfg.left_align_steps
                    + cfg.left_approach_steps
                    + cfg.settle_timeout
                )
                if error <= cfg.settle_tolerance or late:
                    self._enter(ControllerPhase.LEFT_CLOSE, tcp_error=error)

        elif phase == ControllerPhase.LEFT_CLOSE:
            self.gripper_commands["right"] = 0.0
            self.gripper_commands["left"] = 0.0
            contacts = self._finger_contacts()

            if (
                self.phase_steps >= cfg.close_min_steps
                and contacts["left_both"]
            ):
                self._enter(ControllerPhase.RIGHT_RELEASE)
            elif self.phase_steps >= cfg.close_timeout:
                self._fail("left gripper did not close on the cube")

        elif phase == ControllerPhase.RIGHT_RELEASE:
            self.gripper_commands["right"] = 1.0
            self.gripper_commands["left"] = 0.0

            if self.phase_steps >= cfg.release_steps:
                position, rotation = self.right_ik.forward(
                    self.joint_targets["right"]
                )
                retreat = position - cfg.right_retreat_distance * rotation[:, 0]
                self.trajectories["right"] = self._plan_cartesian_move(
                    "right", retreat, rotation, cfg.right_retreat_steps
                )
                self._enter(ControllerPhase.RIGHT_RETREAT)

        elif phase == ControllerPhase.RIGHT_RETREAT:
            self.gripper_commands["right"] = 1.0
            self.gripper_commands["left"] = 0.0

            if self._done("right"):
                self._enter(ControllerPhase.HOLD)

        elif phase in (ControllerPhase.HOLD, ControllerPhase.FAILED):
            pass

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Return one 14-D ALOHA action (absolute joints + normalised grippers)."""
        if not self.joint_targets:
            raise RuntimeError("Call reset() before act().")

        self._update_phase()
        self._advance_trajectories()

        action = np.empty(14, dtype=np.float32)
        action[0:6] = self.joint_targets["left"]
        action[6] = self.gripper_commands["left"]
        action[7:13] = self.joint_targets["right"]
        action[13] = self.gripper_commands["right"]

        self.phase_steps += 1
        self.step_count += 1

        return action

    # ------------------------------------------------------------------
    # Introspection for tests and the evaluator
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        return {
            "final_phase": self.phase.name,
            "failure_reason": self.failure_reason,
            "phase_log": list(self.phase_log),
            "events": dict(self.events),
        }


__all__ = [
    "ControllerPhase",
    "OracleConfig",
    "ScriptedBaselinePolicy",
    "rotation_matrix_error",
]
