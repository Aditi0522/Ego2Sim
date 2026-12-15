
from pathlib import Path

from simulation_harness.config.task_spec import load_task_spec


def main():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / "transfer_cube.yaml"
    )

    spec = load_task_spec(config_path)

    assert spec.task.name == "transfer_cube"
    assert spec.task.environment_id == "gym_aloha/AlohaTransferCube-v0"
    assert spec.task.horizon == 300

    assert spec.success.source == "gym_aloha"
    assert spec.success.reward_threshold == 4
    assert spec.success.requires_right_gripper_release is False

    assert [phase.name for phase in spec.phases] == [
        "reach",
        "grasp",
        "lift",
        "transfer",
        "release",
    ]

    release_phase = next(
        phase for phase in spec.phases if phase.name == "release"
    )
    assert release_phase.required_for_success is False

    assert spec.evaluation.seed_start == 1000
    assert spec.evaluation.seed_count == 100
    assert list(spec.evaluation.seeds) == list(range(1000, 1100))

    assert spec.policies["scripted_oracle"]["enabled"] is True
    assert spec.policies["act"]["enabled"] is False
    assert spec.perturbations["enabled"] is False

    print("Task specification loaded successfully.")
    print(f"Task: {spec.task.name}")
    print(f"Environment: {spec.task.environment_id}")
    print(f"Horizon: {spec.task.horizon}")
    print(f"Success: {spec.success.condition}")
    print(f"Diagnostic phases: {[p.name for p in spec.phases]}")
    print(
        f"Seeds: {spec.evaluation.seed_start}–"
        f"{spec.evaluation.seed_start + spec.evaluation.seed_count - 1}"
    )
    print("WP5.2 task specification test passed.")


if __name__ == "__main__":
    main()

