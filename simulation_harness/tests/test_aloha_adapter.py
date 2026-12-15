
import numpy as np

from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)


def main():
    env = AlohaTransferCubeAdapter()

    try:
        obs, info = env.reset(seed=123)

        print("Observation keys:", list(obs))
        print("Initial diagnostics:")

        diagnostics = info["diagnostics"]

        for key, value in diagnostics.items():
            if key != "contacts":
                print(f"  {key}: {value}")

        print("Initial contacts:", diagnostics["contacts"])

        action = np.zeros(
            env.action_space.shape,
            dtype=np.float32,
        )

        for step in range(10):
            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            diagnostics = info["diagnostics"]

            print(
                f"step={step + 1:02d}",
                f"reward={reward}",
                f"cube={diagnostics['cube_position']}",
                f"right_contact={diagnostics['right_gripper_cube_contact']}",
                f"left_contact={diagnostics['left_gripper_cube_contact']}",
            )

            if terminated or truncated:
                break

        print("\nAdapter smoke test passed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()

