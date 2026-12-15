
"""Basic kinematics and IK validation against the ALOHA simulator."""

import numpy as np

from simulation_harness.environment.aloha_adapter import (
    AlohaTransferCubeAdapter,
)
from simulation_harness.policies.kinematics import AlohaKinematics


def main():
    env = AlohaTransferCubeAdapter()

    try:
        _, info = env.reset(seed=1000)

        ik = AlohaKinematics(env.physics, side="right")

        position = ik.forward_position()
        joints = ik.joint_positions()
        jacobian = ik.position_jacobian()

        print("=== KINEMATICS ===")
        print("Gripper position:", position)
        print("Joint positions:", joints)
        print("Jacobian shape:", jacobian.shape)
        print("Jacobian rank:", np.linalg.matrix_rank(jacobian))

        assert position.shape == (3,)
        assert joints.shape == (6,)
        assert jacobian.shape == (3, 6)
        assert np.linalg.matrix_rank(jacobian) == 3

        # Ask the gripper to move 1 cm toward the cube.
        cube_position = info["diagnostics"]["cube_position"]
        target = position + 0.01 * (
            cube_position - position
        ) / np.linalg.norm(cube_position - position)

        updated = ik.solve_step(target, joints)

        assert updated.shape == (6,)
        assert np.all(np.isfinite(updated))
        assert np.all(updated >= ik.joint_limits[:, 0])
        assert np.all(updated <= ik.joint_limits[:, 1])

        print("\n=== DLS UPDATE ===")
        print("Target position:", target)
        print("Updated joint target:", updated)
        print("Joint update:", updated - joints)
        print("Maximum joint update:", np.max(np.abs(updated - joints)))

        print("\nKinematics test passed.")

    finally:
        env.close()


if __name__ == "__main__":
    main()

