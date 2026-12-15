
"""Test the scripted oracle's approach and descend phases.

Before the approach test, inspect the right gripper with both grippers
commanded open and both arms held stationary.

The approach test reports an unsuccessful approach honestly:
- GRASP is only accepted if the policy entered it on real finger contact.
- The first non-finger contact with the cube fails the test.
- Initial and collision-time geometry and orientation are printed.
- MuJoCo contact geometry is captured at the first collision.
- Cartesian tracking error is recorded at every policy update.
"""

import numpy as np

from simulation_harness.config.task_spec import load_task_spec
from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)
from simulation_harness.policies.scripted_baseline import (
    ControllerPhase,
    ScriptedBaselinePolicy,
)


CUBE_HALF_SIZE = 0.02
TRACE_EVERY = 25
OPEN_GRIPPER_STEPS = 100
NOT_PROVIDED = "<not provided by adapter>"

LEFT_FINGER_GEOM = "vx300s_right/10_left_gripper_finger"
RIGHT_FINGER_GEOM = "vx300s_right/10_right_gripper_finger"

REPORT_GEOMS = [
    "red_box",
    "vx300s_right/6_wrist",
    "vx300s_right/7_gripper",
    "vx300s_right/9_gripper_bar",
    LEFT_FINGER_GEOM,
    RIGHT_FINGER_GEOM,
]

GRIPPER_BODY = "vx300s_right/gripper_link"

REPORT_BODIES = [
    "vx300s_right/gripper_link",
    "vx300s_right/left_finger_link",
    "vx300s_right/right_finger_link",
]


def get(diagnostics, key):
    return diagnostics.get(key, NOT_PROVIDED)


def geom_positions(physics):
    """Return world positions of the reported geometry origins."""
    out = {}

    for name in REPORT_GEOMS:
        try:
            out[name] = np.array(
                physics.named.data.geom_xpos[name],
                dtype=float,
            )
        except Exception:
            out[name] = None

    return out


def capture_mujoco_contacts(physics):
    """Copy all current MuJoCo contacts involving the cube."""
    model = physics.model
    data = physics.data
    contacts = []

    for i in range(data.ncon):
        contact = data.contact[i]

        geom1_id = int(contact.geom1)
        geom2_id = int(contact.geom2)

        geom1_name = model.id2name(geom1_id, "geom")
        geom2_name = model.id2name(geom2_id, "geom")

        if "red_box" not in (geom1_name, geom2_name):
            continue

        contacts.append(
            {
                "index": i,
                "geom1": geom1_name,
                "geom2": geom2_name,
                "position": np.asarray(
                    contact.pos,
                    dtype=float,
                ).copy(),
                "distance": float(contact.dist),
                "frame": np.asarray(
                    contact.frame,
                    dtype=float,
                ).reshape(3, 3).copy(),
            }
        )

    return contacts


def print_mujoco_contacts(contacts):
    """Print a previously captured MuJoCo contact snapshot."""
    print("\n=== MUJOCO CONTACT GEOMETRY ===")

    if not contacts:
        print("No cube contacts were captured in the MuJoCo contact buffer.")
        return

    for contact in contacts:
        print(f"\nContact {contact['index']}:")
        print("  geom1:", contact["geom1"])
        print("  geom2:", contact["geom2"])
        print(
            "  contact position:",
            np.round(contact["position"], 6),
        )
        print(
            "  contact distance:",
            round(contact["distance"], 8),
        )
        print("  contact frame:")
        print(np.round(contact["frame"], 6))


def hand_orientation(physics):
    """Angle between each gripper-body axis and world-down."""
    try:
        rotation = np.array(
            physics.named.data.xmat[GRIPPER_BODY],
            dtype=float,
        ).reshape(3, 3)
    except Exception:
        return None

    down = np.array([0.0, 0.0, -1.0])

    return [
        float(
            np.degrees(
                np.arccos(
                    np.clip(rotation[:, i] @ down, -1.0, 1.0)
                )
            )
        )
        for i in range(3)
    ]


def print_gripper_orientation(physics, label):
    """Print the gripper body's world rotation matrix and local axes."""
    model = physics.model
    data = physics.data

    body_id = model.name2id(GRIPPER_BODY, "body")

    rotation = np.asarray(
        data.xmat[body_id],
        dtype=float,
    ).reshape(3, 3)

    print(f"\n=== {label}: RIGHT GRIPPER ORIENTATION ===")
    print("Rotation matrix:")
    print(np.round(rotation, 4))

    for axis, name in enumerate(("local X", "local Y", "local Z")):
        direction = rotation[:, axis]
        angle = np.degrees(
            np.arccos(
                np.clip(-direction[2], -1.0, 1.0)
            )
        )

        print(
            f"{name}: {np.round(direction, 4)} "
            f"| world-down angle: {angle:.2f} deg"
        )


def print_open_gripper_geometry(physics, diagnostics):
    """Report finger-body and finger-geom placement with the gripper open."""
    model = physics.model
    data = physics.data

    print("\n" + "=" * 72)
    print("OPEN-GRIPPER GEOMETRY DIAGNOSTIC")
    print("=" * 72)

    cube = np.asarray(
        diagnostics["cube_position"],
        dtype=float,
    )

    print("Cube centre:", np.round(cube, 5))
    print(
        "Cube top:",
        round(float(cube[2] + CUBE_HALF_SIZE), 5),
    )

    try:
        gripper_id = model.name2id(GRIPPER_BODY, "body")
    except Exception:
        print(f"\nCould not find gripper body: {GRIPPER_BODY}")
        return

    gripper_position = np.asarray(
        data.xpos[gripper_id],
        dtype=float,
    ).copy()

    gripper_rotation = np.asarray(
        data.xmat[gripper_id],
        dtype=float,
    ).reshape(3, 3).copy()

    print("\nGripper-link world position:")
    print(np.round(gripper_position, 5))

    print("\nFinger and gripper body positions:")
    print(
        "Body name".ljust(43),
        "world xyz".ljust(29),
        "gripper-local xyz",
    )

    for name in REPORT_BODIES:
        try:
            body_id = model.name2id(name, "body")
        except Exception:
            print(f"{name.ljust(43)} <body not found>")
            continue

        position = np.asarray(data.xpos[body_id], dtype=float)

        local_position = (
            gripper_rotation.T
            @ (position - gripper_position)
        )

        print(
            f"{name.ljust(43)} "
            f"{str(np.round(position, 5)).ljust(29)} "
            f"{np.round(local_position, 5)}"
        )

        rotation = np.asarray(
            data.xmat[body_id],
            dtype=float,
        ).reshape(3, 3)

        print(" " * 4 + "body rotation:")
        print(np.round(rotation, 4))

    print("\nFinger and gripper geom positions:")
    print(
        "Geom name".ljust(43),
        "world xyz".ljust(29),
        "gripper-local xyz",
    )

    for name in REPORT_GEOMS:
        try:
            geom_id = model.name2id(name, "geom")
        except Exception:
            print(f"{name.ljust(43)} <geom not found>")
            continue

        position = np.asarray(
            data.geom_xpos[geom_id],
            dtype=float,
        )

        local_position = (
            gripper_rotation.T
            @ (position - gripper_position)
        )

        print(
            f"{name.ljust(43)} "
            f"{str(np.round(position, 5)).ljust(29)} "
            f"{np.round(local_position, 5)}"
        )

        print(
            " " * 4
            + f"geom type={int(model.geom_type[geom_id])}, "
            + f"size={np.round(model.geom_size[geom_id], 5)}"
        )

    print("\nFinger geom offsets from cube centre:")

    for name in (LEFT_FINGER_GEOM, RIGHT_FINGER_GEOM):
        try:
            geom_id = model.name2id(name, "geom")
        except Exception:
            print(f"{name}: geom not found")
            continue

        position = np.asarray(
            data.geom_xpos[geom_id],
            dtype=float,
        )

        print(
            f"{name}: "
            f"xy offset={np.linalg.norm(position[:2] - cube[:2]):.5f} m, "
            f"z offset from cube centre={position[2] - cube[2]:+.5f} m"
        )

    print("\n" + "=" * 72)


def run_open_gripper_diagnostic(adapter, task_spec):
    """Open both grippers while holding both arms at their reset positions."""
    obs, info = adapter.reset(seed=1000)

    policy = ScriptedBaselinePolicy(adapter)
    policy.reset(task_spec)

    left_targets = np.asarray(
        policy.joint_targets["left"],
        dtype=float,
    ).copy()

    right_targets = np.asarray(
        policy.joint_targets["right"],
        dtype=float,
    ).copy()

    print("\n=== OPEN-GRIPPER DIAGNOSTIC SETUP ===")
    print("Left arm held at:", np.round(left_targets, 5))
    print("Right arm held at:", np.round(right_targets, 5))
    print("Left gripper command: 1.0 (open)")
    print("Right gripper command: 1.0 (open)")
    print("Simulation steps:", OPEN_GRIPPER_STEPS)

    action = np.concatenate(
        [
            left_targets,
            np.array([1.0]),
            right_targets,
            np.array([1.0]),
        ]
    ).astype(np.float32)

    for step in range(OPEN_GRIPPER_STEPS):
        obs, reward, terminated, truncated, info = adapter.step(action)

        if terminated or truncated:
            print(
                "Environment ended during open-gripper diagnostic "
                f"at step {step + 1}."
            )
            break

    diagnostics = adapter.get_diagnostics()

    print_open_gripper_geometry(
        adapter.physics,
        diagnostics,
    )

    print_gripper_orientation(
        adapter.physics,
        "OPEN GRIPPER",
    )

    print("\nOpen-gripper diagnostics:")
    print(
        "Right gripper position:",
        get(diagnostics, "right_gripper_position"),
    )
    print("Cube position:", get(diagnostics, "cube_position"))
    print(
        "Right finger contact:",
        get(diagnostics, "right_gripper_cube_contact"),
    )
    print("Contact pairs:", get(diagnostics, "contacts"))


def joint_target_gap(policy):
    """Distance between commanded and actual right-arm joint positions."""
    try:
        target = np.array(
            policy.joint_targets["right"],
            dtype=float,
        )
        actual = np.array(
            policy.right_kinematics.joint_positions(),
            dtype=float,
        )
        return float(np.linalg.norm(target - actual))
    except Exception:
        return float("nan")


def cartesian_tracking_snapshot(policy, physics, phase):
    """Measure desired-versus-actual Cartesian position before a sim step.

    The target finger centre follows the policy's existing waypoint
    definitions. The actual finger centre is measured directly from
    the two finger geom origins in MuJoCo.
    """
    if phase not in (
        ControllerPhase.APPROACH,
        ControllerPhase.DESCEND,
    ):
        return None

    cube_anchor = np.asarray(
        policy.cube_anchor,
        dtype=float,
    ).copy()

    if phase == ControllerPhase.APPROACH:
        height = float(policy.waypoint_height)
    else:
        height = 0.025

    desired_finger = cube_anchor + np.array(
        [0.0, 0.0, height],
        dtype=float,
    )

    # Use the policy's own calibrated conversion from finger-centre
    # target to gripper-link target.
    desired_link = np.asarray(
        policy._gripper_target_for_finger_center(
            desired_finger
        ),
        dtype=float,
    )

    actual_link = np.asarray(
        policy.right_kinematics.forward_position(),
        dtype=float,
    ).copy()

    # Measure the actual finger centre from the MuJoCo geom positions.
    left_geom_id = physics.model.name2id(
        LEFT_FINGER_GEOM,
        "geom",
    )
    right_geom_id = physics.model.name2id(
        RIGHT_FINGER_GEOM,
        "geom",
    )

    left_finger = np.asarray(
        physics.data.geom_xpos[left_geom_id],
        dtype=float,
    ).copy()

    right_finger = np.asarray(
        physics.data.geom_xpos[right_geom_id],
        dtype=float,
    ).copy()

    actual_finger = 0.5 * (left_finger + right_finger)

    link_error_xyz = desired_link - actual_link
    finger_error_xyz = desired_finger - actual_finger

    return {
        "target_phase": phase.name,
        "desired_link": desired_link.copy(),
        "actual_link": actual_link.copy(),
        "link_error_xyz": link_error_xyz.copy(),
        "link_error": float(np.linalg.norm(link_error_xyz)),
        "desired_finger": desired_finger.copy(),
        "actual_finger": actual_finger.copy(),
        "finger_error_xyz": finger_error_xyz.copy(),
        "finger_error": float(np.linalg.norm(finger_error_xyz)),
        "finger_error_z": float(finger_error_xyz[2]),
    }


def print_geometry(label, physics, diagnostics):
    """Print world-space geom origins and offsets from the cube."""
    cube = np.array(
        diagnostics["cube_position"],
        dtype=float,
    )
    cube_top = cube[2] + CUBE_HALF_SIZE

    print(f"\n--- {label} ---")
    print(
        f"Cube centre: {np.round(cube, 4)} "
        f"| cube top z: {cube_top:.4f}"
    )

    for name, pos in geom_positions(physics).items():
        if pos is None:
            print(f"  {name:42s} <geom not found>")
            continue

        xy_offset = np.linalg.norm(pos[:2] - cube[:2])

        print(
            f"  {name:42s} "
            f"xyz={np.round(pos, 4)} "
            f"xy_offset={xy_offset:.4f}"
        )

    angles = hand_orientation(physics)

    if angles is None:
        print(
            f"  Gripper orientation unavailable "
            f"(body '{GRIPPER_BODY}' not found)"
        )
    else:
        closest = int(np.argmin(angles))
        print(
            "  Gripper-body axis angles to world-down (deg): "
            f"{np.round(angles, 1)} "
            f"| closest: axis {closest} at {angles[closest]:.1f} deg"
        )


def print_geom_metadata(physics):
    """Print the MuJoCo collision-geometry definitions."""
    model = physics.model

    names = [
        "vx300s_right/6_wrist",
        "vx300s_right/7_gripper",
        "vx300s_right/9_gripper_bar",
        LEFT_FINGER_GEOM,
        RIGHT_FINGER_GEOM,
    ]

    print("\n=== RIGHT GRIPPER GEOM METADATA ===")

    for name in names:
        try:
            geom_id = model.name2id(name, "geom")
        except Exception:
            print(f"\n{name}: not found as a geom")
            continue

        body_id = int(model.geom_bodyid[geom_id])

        print(f"\n{name}")
        print("  geom_id:", geom_id)
        print("  geom_type:", int(model.geom_type[geom_id]))
        print("  parent body:", model.id2name(body_id, "body"))
        print(
            "  local position:",
            np.round(model.geom_pos[geom_id], 6),
        )
        print(
            "  local quaternion:",
            np.round(model.geom_quat[geom_id], 6),
        )
        print("  size:", np.round(model.geom_size[geom_id], 6))
        print("  contype:", int(model.geom_contype[geom_id]))
        print("  conaffinity:", int(model.geom_conaffinity[geom_id]))


def main():
    task_spec = load_task_spec(
        "simulation_harness/config/transfer_cube.yaml"
    )

    adapter = AlohaTransferCubeAdapter()

    try:
        # First pass: inspect the actual open-gripper geometry without
        # moving either arm toward the cube.
        run_open_gripper_diagnostic(
            adapter,
            task_spec,
        )

        # Second pass: reset to the same initial state and run the
        # scripted approach test.
        obs, info = adapter.reset(seed=1000)

        policy = ScriptedBaselinePolicy(adapter)
        policy.reset(task_spec)

        initial_cube = np.array(
            info["diagnostics"]["cube_position"],
            dtype=float,
        )

        print("\n\n" + "=" * 72)
        print("SCRIPTED BASELINE APPROACH TEST")
        print("=" * 72)

        print("Initial phase:", policy.phase.name)
        print("Initial cube position:", initial_cube)

        print("\n=== INITIAL RIGHT ARM ===")
        print(
            "Joint positions:",
            np.round(policy.right_kinematics.joint_positions(), 6),
        )
        print(
            "Gripper-link position:",
            np.round(
                info["diagnostics"]["right_gripper_position"],
                6,
            ),
        )

        print_geometry(
            "INITIAL GRIPPER GEOMETRY",
            adapter.physics,
            info["diagnostics"],
        )

        print_gripper_orientation(
            adapter.physics,
            "INITIAL",
        )

        print_geom_metadata(adapter.physics)

        max_steps = 500
        phase_history = []
        trace = []
        collision_step = None
        collision_snapshot = None

        for step in range(max_steps):
            previous_phase = policy.phase

            action = policy.act(obs)

            # Capture the exact state at the first collision flagged by
            # the policy. This happens before the next adapter.step().
            if policy.collision is not None and collision_step is None:
                collision_step = step + 1

                collision_snapshot = (
                    adapter.get_diagnostics(),
                    geom_positions(adapter.physics),
                    hand_orientation(adapter.physics),
                    np.array(
                        adapter.physics.data.xmat[
                            adapter.physics.model.name2id(
                                GRIPPER_BODY,
                                "body",
                            )
                        ],
                        dtype=float,
                    ).reshape(3, 3).copy(),
                    capture_mujoco_contacts(adapter.physics),
                )

            # Measure Cartesian tracking before applying this action.
            # This records the actual state from which the policy
            # generated its current joint command.
            tracking = cartesian_tracking_snapshot(
                policy,
                adapter.physics,
                previous_phase,
            )

            obs, reward, terminated, truncated, info = adapter.step(action)

            diagnostics = info["diagnostics"]

            trace.append(
                {
                    "step": step + 1,
                    "phase": policy.phase.name,
                    "cube_z": float(
                        diagnostics["cube_position"][2]
                    ),
                    "gripper_z": float(
                        diagnostics["right_gripper_position"][2]
                    ),
                    "joint_gap": joint_target_gap(policy),
                    "tracking": tracking,
                }
            )

            if tracking is not None and previous_phase == ControllerPhase.DESCEND:
                print(
                    f"DESCEND {step + 1:3d} | "
                    f"link_err={tracking['link_error']:.4f} m | "
                    f"finger_err={tracking['finger_error']:.4f} m | "
                    f"finger_dz={tracking['finger_error_z']:+.4f} m | "
                    f"finger_xyz={np.round(tracking['finger_error_xyz'], 4)}"
                )

            if policy.phase != previous_phase:
                phase_history.append(
                    (
                        step + 1,
                        previous_phase.name,
                        policy.phase.name,
                    )
                )

                print(
                    f"Step {step + 1}: "
                    f"{previous_phase.name} -> {policy.phase.name}"
                )

            if policy.collision is not None:
                print(
                    f"Step {step + 1}: "
                    "unintended contact -> controller halted"
                )
                break

            if terminated or truncated:
                print(
                    f"Environment ended at step {step + 1} "
                    f"(terminated={terminated}, truncated={truncated})."
                )
                break

            if policy.phase == ControllerPhase.GRASP:
                break

        diagnostics = adapter.get_diagnostics()

        print("\n=== APPROACH TEST RESULTS ===")
        print("Final controller phase:", policy.phase.name)
        print(
            "Right gripper position:",
            get(diagnostics, "right_gripper_position"),
        )
        print(
            "Left gripper position:",
            get(diagnostics, "left_gripper_position"),
        )
        print("Cube position:", get(diagnostics, "cube_position"))
        print(
            "Gripper-cube distance:",
            get(diagnostics, "right_gripper_cube_distance"),
        )
        print(
            "Right finger contact:",
            get(diagnostics, "right_gripper_cube_contact"),
        )
        print(
            "Cube-table contact:",
            get(diagnostics, "cube_table_contact"),
        )
        print("Contact pairs:", get(diagnostics, "contacts"))
        print("Native reward:", get(diagnostics, "native_reward"))
        print("Phase transitions:", phase_history)

        print(f"\n=== TRACE (every {TRACE_EVERY} steps) ===")
        print(" step  phase      cube_z   gripper_z  joint_target_gap(rad)")

        trace_to_print = trace[::TRACE_EVERY]

        if trace and (
            not trace_to_print
            or trace_to_print[-1]["step"] != trace[-1]["step"]
        ):
            trace_to_print.append(trace[-1])

        for row in trace_to_print:
            print(
                f" {row['step']:4d}  "
                f"{row['phase']:9s} "
                f"{row['cube_z']:+.4f}   "
                f"{row['gripper_z']:+.4f}    "
                f"{row['joint_gap']:.3f}"
            )

        max_gap = max(
            (
                row["joint_gap"]
                for row in trace
                if np.isfinite(row["joint_gap"])
            ),
            default=float("nan"),
        )

        print(
            f"Max commanded-vs-actual joint gap: "
            f"{max_gap:.3f} rad"
        )

        # Summarize the Cartesian tracking errors across the descent.
        descend_tracking = [
            row["tracking"]
            for row in trace
            if (
                row["tracking"] is not None
                and row["tracking"]["target_phase"] == "DESCEND"
            )
        ]

        if descend_tracking:
            link_errors = np.array(
                [item["link_error"] for item in descend_tracking],
                dtype=float,
            )
            finger_errors = np.array(
                [item["finger_error"] for item in descend_tracking],
                dtype=float,
            )
            vertical_errors = np.array(
                [item["finger_error_z"] for item in descend_tracking],
                dtype=float,
            )

            print("\n=== DESCEND TRACKING SUMMARY ===")
            print("Number of DESCEND measurements:", len(descend_tracking))
            print(
                "Link error min / max:",
                f"{link_errors.min():.4f} / {link_errors.max():.4f} m",
            )
            print(
                "Finger-centre error min / max:",
                f"{finger_errors.min():.4f} / {finger_errors.max():.4f} m",
            )
            print(
                "Finger vertical error first / last:",
                f"{vertical_errors[0]:+.4f} / "
                f"{vertical_errors[-1]:+.4f} m",
            )

        print("\n=== UNINTENDED CONTACT ===")

        if policy.collision is None:
            print(
                "None: no non-finger contact with the cube "
                "during approach/descend."
            )
        else:
            collision = policy.collision

            print(
                f"First non-finger cube contact at step {collision_step} "
                f"(phase {collision['phase']})"
            )
            print(
                "  Geoms touching the cube:",
                collision["geoms"],
            )
            print(
                "  Cube position:",
                np.round(collision["cube_position"], 4),
            )
            print(
                "  Right gripper position:",
                np.round(collision["right_gripper_position"], 4),
            )

            (
                snap_diag,
                snap_geoms,
                snap_angles,
                snap_rotation,
                snap_contacts,
            ) = collision_snapshot

            cube = np.array(
                snap_diag["cube_position"],
                dtype=float,
            )
            cube_top = cube[2] + CUBE_HALF_SIZE

            print(f"  Cube top z: {cube_top:.4f}")

            for name, pos in snap_geoms.items():
                if pos is None:
                    print(f"  {name:42s} <geom not found>")
                    continue

                xy_offset = np.linalg.norm(pos[:2] - cube[:2])

                print(
                    f"  {name:42s} "
                    f"xyz={np.round(pos, 4)} "
                    f"(vs cube top z={pos[2] - cube_top:+.4f}) "
                    f"xy_offset={xy_offset:.4f}"
                )

            if snap_angles is None:
                print("  Gripper orientation: unavailable")
            else:
                print(
                    "  Gripper-body axis angles to world-down (deg):",
                    np.round(snap_angles, 1),
                )

            print_mujoco_contacts(snap_contacts)

            print("\n=== CARTESIAN TRACKING DIAGNOSTICS ===")

            for key in (
                "desired_gripper_position",
                "right_gripper_position",
                "desired_finger_center",
                "actual_finger_center",
                "position_error",
                "actual_joints",
                "commanded_joints",
                "orientation_error_rad",
            ):
                value = policy.collision.get(key)
                if value is not None:
                    print(f"{key}: {np.round(value, 6)}")

            print(
                "Orientation error magnitude (rad):",
                round(
                    policy.collision.get(
                        "orientation_error_norm_rad",
                        float("nan"),
                    ),
                    6,
                ),
            )

            print("\n=== COLLISION: RIGHT GRIPPER ORIENTATION ===")
            print("Rotation matrix:")
            print(np.round(snap_rotation, 4))

            for axis, name in enumerate(
                ("local X", "local Y", "local Z")
            ):
                direction = snap_rotation[:, axis]
                angle = np.degrees(
                    np.arccos(
                        np.clip(-direction[2], -1.0, 1.0)
                    )
                )

                print(
                    f"{name}: {np.round(direction, 4)} "
                    f"| world-down angle: {angle:.2f} deg"
                )

            print(
                "  Contact pairs:",
                snap_diag.get("contacts", NOT_PROVIDED),
            )

        print_geometry(
            "FINAL STATE",
            adapter.physics,
            diagnostics,
        )

        # --- Assertions -------------------------------------------------

        assert phase_history, "Controller did not complete approach."

        assert policy.phase in (
            ControllerPhase.DESCEND,
            ControllerPhase.GRASP,
        ), f"Unexpected final phase: {policy.phase.name}"

        # GRASP must be entered on actual finger contact.
        assert policy.phase != ControllerPhase.GRASP or (
            policy.grasp_trigger is not None
            and policy.grasp_trigger["right_gripper_cube_contact"]
        ), "GRASP phase reached without finger contact."

        # Do not silently accept pushing the cube with the gripper body.
        assert policy.collision is None, (
            "Hand body (not fingers) touched the cube during "
            "approach/descend: "
            f"{policy.collision['geoms']}"
        )

    finally:
        adapter.close()


if __name__ == "__main__":
    main()

