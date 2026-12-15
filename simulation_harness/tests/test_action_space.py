
"""Verify that the adapter exposes valid ALOHA command ranges."""

import numpy as np

from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)


def main():
    env = AlohaTransferCubeAdapter()

    try:
        env.reset(seed=1000)

        assert env.action_space.shape == (14,)

        # The starting elbow target (1.16 rad) must be accepted.
        action = np.zeros(14, dtype=np.float32)
        action[2] = 1.16

        assert env.action_space.contains(action)

        # Gripper commands are normalized to [0, 1].
        assert env.action_space.low[6] == 0.0
        assert env.action_space.high[6] == 1.0
        assert env.action_space.low[13] == 0.0
        assert env.action_space.high[13] == 1.0

        # Left arm limits must match MuJoCo actuator limits.
        assert np.allclose(
            env.action_space.low[0:6],
            env.physics.model.actuator_ctrlrange[0:6, 0],
        )
        assert np.allclose(
            env.action_space.high[0:6],
            env.physics.model.actuator_ctrlrange[0:6, 1],
        )

        # Right arm limits must match MuJoCo actuator limits.
        assert np.allclose(
            env.action_space.low[7:13],
            env.physics.model.actuator_ctrlrange[8:14, 0],
        )
        assert np.allclose(
            env.action_space.high[7:13],
            env.physics.model.actuator_ctrlrange[8:14, 1],
        )

        # Verify that the corrected action reaches the simulator.
        _, reward, terminated, truncated, info = env.step(action)

        print("Action-space regression test passed.")
        print("Elbow target 1.16 accepted and executed.")
        print("Reward:", reward)

    finally:
        env.close()


if __name__ == "__main__":
    main()

