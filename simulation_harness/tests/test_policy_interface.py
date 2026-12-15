
"""Smoke test for the common policy interface."""

from pathlib import Path

import numpy as np

from simulation_harness.config.task_spec import load_task_spec
from simulation_harness.environment.aloha_adapter import AlohaTransferCubeAdapter
from simulation_harness.policies import Policy


class ZeroActionPolicy(Policy):
    """Minimal test policy; does not attempt to solve the task."""

    def __init__(self, action_dim: int):
        self.action_dim = action_dim
        self.task_spec = None

    def reset(self, task_spec):
        self.task_spec = task_spec

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if set(obs) != {"top"}:
            raise ValueError(f"Unexpected policy observation keys: {list(obs)}")

        if obs["top"].shape != (480, 640, 3):
            raise ValueError(f"Unexpected top image shape: {obs['top'].shape}")

        return np.zeros(self.action_dim, dtype=np.float32)


def main():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "transfer_cube.yaml"
    )
    task_spec = load_task_spec(config_path)

    env = AlohaTransferCubeAdapter()

    try:
        policy = ZeroActionPolicy(action_dim=env.action_space.shape[0])

        obs, info = env.reset(seed=task_spec.evaluation.seed_start)
        policy.reset(task_spec)

        assert policy.task_spec is task_spec
        assert set(obs) == {"top"}

        action = policy.act(obs)

        assert action.shape == env.action_space.shape
        assert action.dtype == np.float32
        assert np.all(np.isfinite(action))
        assert env.action_space.contains(action)

        next_obs, reward, terminated, truncated, info = env.step(action)

        assert set(next_obs) == {"top"}
        assert isinstance(reward, (int, float, np.number))
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

        print("Policy interface smoke test passed.")
        print(f"Task received by policy: {policy.task_spec.task.name}")
        print(f"Observation keys: {list(obs)}")
        print(f"Observation shape: {obs['top'].shape}")
        print(f"Action shape: {action.shape}")
        print(f"Action dtype: {action.dtype}")
        print(f"First environment step reward: {reward}")

    finally:
        env.close()


if __name__ == "__main__":
    main()

