
"""Policy-agnostic adapter for the ALOHA TransferCube environment."""

from __future__ import annotations

import numpy as np
import gymnasium as gym
import gym_aloha  # noqa: F401 -- registers ALOHA environments


class AlohaTransferCubeAdapter:
    ENV_ID = "gym_aloha/AlohaTransferCube-v0"

    def __init__(self, render_mode=None):
        self.env = gym.make(self.ENV_ID, render_mode=render_mode)
        self.base = self.env.unwrapped
        self.control_env = self.base._env
        self.physics = self.control_env.physics
        self.task = self.control_env.task

        # Upstream Gym space incorrectly restricts every dimension to [-1, 1].
        # ALOHA arm actions are absolute joint positions, while grippers
        # use normalized commands in [0, 1].
        model = self.physics.model

        low = np.empty(14, dtype=np.float32)
        high = np.empty(14, dtype=np.float32)

        # Left arm joint targets.
        low[0:6] = model.actuator_ctrlrange[0:6, 0]
        high[0:6] = model.actuator_ctrlrange[0:6, 1]

        # Left gripper command.
        low[6], high[6] = 0.0, 1.0

        # Right arm joint targets.
        low[7:13] = model.actuator_ctrlrange[8:14, 0]
        high[7:13] = model.actuator_ctrlrange[8:14, 1]

        # Right gripper command.
        low[13], high[13] = 0.0, 1.0

        self.action_space = gym.spaces.Box(
           low=low,
           high=high,
           dtype=np.float32,
        )
        self.observation_space = self.env.observation_space

        self._body_ids = {
            self.physics.model.id2name(i, "body"): i
            for i in range(self.physics.model.nbody)
        }

    def reset(self, seed: int):
        observation, info = self.env.reset(seed=seed)

        diagnostics = self.get_diagnostics()
        info = {
            **info,
            "seed": seed,
            "diagnostics": diagnostics,
        }

        return observation, info

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)

        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, "
                f"got {action.shape}"
            )

        if not np.all(np.isfinite(action)):
            raise ValueError("Action contains NaN or infinite values.")

        if not self.action_space.contains(action):
            raise ValueError(
                f"Action is outside the action space: {action}"
            )

        observation, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        diagnostics = self.get_diagnostics()

        info = {
            **info,
            "native_reward": float(reward),
            "diagnostics": diagnostics,
        }

        return observation, reward, terminated, truncated, info

    def get_diagnostics(self):
        physics = self.physics
        model = physics.model
        data = physics.data

        env_state = np.asarray(
            self.task.get_env_state(physics)
        ).copy()

        cube_position = env_state[:3]

        def body_position(name):
            body_id = self._body_ids.get(name)
            if body_id is None:
                raise KeyError(f"MuJoCo body not found: {name}")
            return data.xpos[body_id].copy()

        left_gripper_position = body_position(
            "vx300s_left/gripper_link"
        )
        right_gripper_position = body_position(
            "vx300s_right/gripper_link"
        )

        contacts = set()

        for i in range(data.ncon):
            contact = data.contact[i]
            geom_a = model.id2name(contact.geom1, "geom")
            geom_b = model.id2name(contact.geom2, "geom")

            if geom_a is not None and geom_b is not None:
                contacts.add(frozenset((geom_a, geom_b)))

        def touching(geom_a, geom_b):
            return frozenset((geom_a, geom_b)) in contacts

        # These two match the native gym_aloha reward exactly: it only
        # checks one finger per arm.
        left_contact = touching(
            "red_box",
            "vx300s_left/10_left_gripper_finger",
        )
        right_contact = touching(
            "red_box",
            "vx300s_right/10_right_gripper_finger",
        )
        table_contact = touching("red_box", "table")

        finger_contacts = {
            side: {
                finger: touching(
                    "red_box",
                    f"vx300s_{side}/10_{finger}_gripper_finger",
                )
                for finger in ("left", "right")
            }
            for side in ("left", "right")
        }

        # Anything other than the four fingers and the table touching the
        # cube (wrist, gripper body, arm links) is a failure signal.
        finger_names = {
            f"vx300s_{side}/10_{finger}_gripper_finger"
            for side in ("left", "right")
            for finger in ("left", "right")
        }
        cube_other_contacts = sorted(
            {
                name
                for pair in contacts
                if "red_box" in pair
                for name in pair
                if name not in finger_names | {"red_box", "table"}
            }
        )

        arm_arm_contact = any(
            any(str(n).startswith("vx300s_left/") for n in pair)
            and any(str(n).startswith("vx300s_right/") for n in pair)
            for pair in contacts
        )

        native_reward = int(self.task.get_reward(physics))

        return {
            "cube_position": cube_position.copy(),
            "cube_quaternion": env_state[3:7].copy(),
            "left_gripper_position": left_gripper_position,
            "right_gripper_position": right_gripper_position,
            "left_gripper_cube_distance": float(
                np.linalg.norm(left_gripper_position - cube_position)
            ),
            "right_gripper_cube_distance": float(
                np.linalg.norm(right_gripper_position - cube_position)
            ),
            "left_gripper_cube_contact": left_contact,
            "right_gripper_cube_contact": right_contact,
            "left_any_finger_cube_contact": any(
                finger_contacts["left"].values()
            ),
            "left_both_fingers_cube_contact": all(
                finger_contacts["left"].values()
            ),
            "right_any_finger_cube_contact": any(
                finger_contacts["right"].values()
            ),
            "right_both_fingers_cube_contact": all(
                finger_contacts["right"].values()
            ),
            "cube_table_contact": table_contact,
            "cube_other_contacts": cube_other_contacts,
            "arm_arm_contact": arm_arm_contact,
            "native_reward": native_reward,
            "contacts": [sorted(pair) for pair in contacts],
        }

    def close(self):
        self.env.close()

