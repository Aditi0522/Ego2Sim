"""End-to-end test of the scripted oracle on ALOHA TransferCube (WP 5.4).

Runs full episodes through the real ``AlohaTransferCubeAdapter`` (gym_aloha,
rendering, TimeLimit) and checks, for every seed:

- every action is inside the adapter's action space;
- the native gym_aloha reward reaches 4 (left finger on cube, cube off table);
- the diagnostic phases are reached in order: reach, grasp, lift, transfer,
  release;
- no non-finger geometry touches the cube and the two arms never touch;
- with ``--full``, the episode keeps running after native success until the
  horizon, and at the end the left gripper alone holds the cube in the air;
- the same seed replays to an identical action sequence.

Usage:
    python -m simulation_harness.tests.test_scripted_baseline
    python -m simulation_harness.tests.test_scripted_baseline --seeds 1000 1001 --verbose
    python -m simulation_harness.tests.test_scripted_baseline --full
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from simulation_harness.config.task_spec import load_task_spec
from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)
from simulation_harness.policies.scripted_baseline import (
    ControllerPhase,
    ScriptedBaselinePolicy,
)


CONFIG_PATH = (
    Path(__file__).resolve().parents[1] / "config" / "transfer_cube.yaml"
)

PHASE_ORDER = ("reach", "grasp", "lift", "transfer", "release")

# The gripper-link origin sits 0.135 m behind the oracle TCP, so "reach"
# is measured on the link-to-cube distance with that offset plus margin.
REACH_DISTANCE = 0.16


def phase_evidence(diagnostics: dict) -> dict[str, bool]:
    """Per-step evidence for the diagnostic phases in transfer_cube.yaml."""
    table = diagnostics["cube_table_contact"]
    right_any = diagnostics["right_any_finger_cube_contact"]
    left_both = diagnostics["left_both_fingers_cube_contact"]

    return {
        "reach": diagnostics["right_gripper_cube_distance"] <= REACH_DISTANCE,
        "grasp": diagnostics["right_both_fingers_cube_contact"],
        "lift": right_any and not table,
        "transfer": left_both and not table,
        "release": left_both and not right_any and not table,
    }


def run_episode(adapter, policy, task_spec, seed, full=False, verbose=False):
    obs, info = adapter.reset(seed=seed)
    policy.reset(task_spec)

    first_step = {name: None for name in PHASE_ORDER}
    actions = []
    other_contacts = set()
    arm_arm_steps = 0
    native_success_step = None
    max_reward = 0
    steps = 0

    for step in range(1, task_spec.task.horizon + 1):
        action = policy.act(obs)

        assert adapter.action_space.contains(action), (
            f"seed {seed} step {step}: action outside action space: {action}"
        )
        actions.append(action.copy())

        obs, reward, terminated, truncated, info = adapter.step(action)
        diagnostics = info["diagnostics"]
        steps = step

        max_reward = max(max_reward, float(reward))
        other_contacts |= set(diagnostics["cube_other_contacts"])
        arm_arm_steps += int(diagnostics["arm_arm_contact"])

        for name, reached in phase_evidence(diagnostics).items():
            if reached and first_step[name] is None:
                first_step[name] = step

        if reward >= task_spec.success.reward_threshold and native_success_step is None:
            native_success_step = step

        if verbose and step % 25 == 0:
            print(
                f"  step {step:3d} {policy.phase.name:13s} reward={reward} "
                f"cube={np.round(diagnostics['cube_position'], 3)}"
            )

        if truncated or (terminated and not full):
            break

    final = adapter.get_diagnostics()

    return {
        "seed": seed,
        "steps": steps,
        "native_success_step": native_success_step,
        "max_reward": max_reward,
        "first_step": first_step,
        "other_contacts": sorted(other_contacts),
        "arm_arm_steps": arm_arm_steps,
        "final_phase": policy.phase.name,
        "failure_reason": policy.failure_reason,
        "final_held_by_left_only": bool(
            final["left_both_fingers_cube_contact"]
            and not final["right_any_finger_cube_contact"]
            and not final["cube_table_contact"]
        ),
        "final_cube_position": final["cube_position"],
        "actions": np.array(actions),
    }


def check_episode(result, full):
    seed = result["seed"]
    problems = []

    if result["native_success_step"] is None:
        problems.append(f"native reward never reached 4 (max {result['max_reward']})")

    if result["failure_reason"]:
        problems.append(f"oracle failed: {result['failure_reason']}")

    reached = [result["first_step"][name] for name in PHASE_ORDER]
    missing = [n for n, s in zip(PHASE_ORDER, reached) if s is None]

    if full and missing:
        problems.append(f"phases never reached: {missing}")
    elif not full:
        # Native success ends the episode before the right gripper lets go.
        missing = [n for n in missing if n != "release"]
        if missing:
            problems.append(f"phases never reached: {missing}")

    present = [s for s in reached if s is not None]
    if present != sorted(present):
        problems.append(f"phases out of order: {result['first_step']}")

    if result["other_contacts"]:
        problems.append(f"non-finger cube contact: {result['other_contacts']}")

    if result["arm_arm_steps"]:
        problems.append(f"arms touched each other for {result['arm_arm_steps']} steps")

    if full:
        if result["final_phase"] != ControllerPhase.HOLD.name:
            problems.append(f"final controller phase {result['final_phase']}")
        if not result["final_held_by_left_only"]:
            problems.append("cube not held by the left gripper alone at the horizon")

    return [f"seed {seed}: {p}" for p in problems]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1000, 1001, 1002, 1003, 1004],
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="keep stepping after native success to verify release and hold",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    task_spec = load_task_spec(CONFIG_PATH)
    adapter = AlohaTransferCubeAdapter()
    policy = ScriptedBaselinePolicy(adapter, verbose=args.verbose)

    problems = []
    results = []

    try:
        print(
            f"{'seed':>5} {'success@':>8} {'steps':>5}  "
            + " ".join(f"{name:>8}" for name in PHASE_ORDER)
            + "  final_phase   held_by_left"
        )

        for seed in args.seeds:
            result = run_episode(
                adapter, policy, task_spec, seed,
                full=args.full, verbose=args.verbose,
            )
            results.append(result)
            problems += check_episode(result, args.full)

            first = result["first_step"]
            print(
                f"{seed:>5} {str(result['native_success_step']):>8} "
                f"{result['steps']:>5}  "
                + " ".join(f"{str(first[name]):>8}" for name in PHASE_ORDER)
                + f"  {result['final_phase']:<13} "
                f"{result['final_held_by_left_only']}"
            )

        # Reproducibility: replaying the first seed must give identical actions.
        replay = run_episode(
            adapter, policy, task_spec, args.seeds[0], full=args.full
        )
        if not np.array_equal(replay["actions"], results[0]["actions"]):
            problems.append(f"seed {args.seeds[0]}: replay produced different actions")
        else:
            print(f"\nReplay of seed {args.seeds[0]}: identical actions "
                  f"({len(replay['actions'])} steps).")

    finally:
        adapter.close()

    successes = sum(r["native_success_step"] is not None for r in results)
    print(f"Native success: {successes}/{len(results)}")

    if problems:
        print("\nPROBLEMS:")
        for problem in problems:
            print("  " + problem)
        raise AssertionError(f"{len(problems)} problem(s) found")

    print("Scripted oracle test passed.")


if __name__ == "__main__":
    main()
