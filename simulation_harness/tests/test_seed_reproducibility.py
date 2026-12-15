
import numpy as np

from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)


def capture_initial_state(env, seed):
    obs, info = env.reset(seed=seed)
    diagnostics = info["diagnostics"]

    return {
        "cube_position": diagnostics["cube_position"].copy(),
        "cube_quaternion": diagnostics["cube_quaternion"].copy(),
        "left_gripper_position": diagnostics["left_gripper_position"].copy(),
        "right_gripper_position": diagnostics["right_gripper_position"].copy(),
        "observation": obs["top"].copy(),
    }


def main():
    env = AlohaTransferCubeAdapter()

    try:
        seeds = range(1000, 1010)
        first_pass = {}

        print("First pass:")
        for seed in seeds:
            state = capture_initial_state(env, seed)
            first_pass[seed] = state

            print(
                f"seed={seed}",
                f"cube={np.round(state['cube_position'], 5)}",
                f"right_distance="
                f"{np.linalg.norm(state['right_gripper_position'] - state['cube_position']):.5f}",
            )

        print("\nReplaying seeds:")
        for seed in seeds:
            replay = capture_initial_state(env, seed)
            original = first_pass[seed]

            position_match = np.array_equal(
                original["cube_position"],
                replay["cube_position"],
            )
            image_match = np.array_equal(
                original["observation"],
                replay["observation"],
            )

            print(
                f"seed={seed}",
                f"cube_position_match={position_match}",
                f"image_match={image_match}",
            )

            assert position_match, f"Cube position changed for seed {seed}"
            assert image_match, f"Initial image changed for seed {seed}"

        unique_positions = {
            tuple(np.round(state["cube_position"], 6))
            for state in first_pass.values()
        }

        print(
            f"\nDistinct cube positions: "
            f"{len(unique_positions)} / {len(first_pass)}"
        )

        assert len(unique_positions) > 1, (
            "Different seeds did not produce different cube positions."
        )

        print("\nSeed reproducibility test passed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()

