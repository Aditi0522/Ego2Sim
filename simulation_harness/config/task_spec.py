
"""Load and validate simulation task specifications."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class TaskDefinition:
    name: str
    environment_id: str
    horizon: int
    description: str


@dataclass(frozen=True)
class SuccessDefinition:
    source: str
    reward_threshold: float
    condition: str
    requires_right_gripper_release: bool


@dataclass(frozen=True)
class PhaseDefinition:
    name: str
    description: str
    evidence: str | tuple[str, ...]
    type: str
    required_for_success: bool = False


@dataclass(frozen=True)
class EvaluationDefinition:
    seed_start: int
    seed_count: int
    save_success_videos: bool
    save_failure_videos: bool

    @property
    def seeds(self) -> range:
        return range(self.seed_start, self.seed_start + self.seed_count)


@dataclass(frozen=True)
class TaskSpec:
    task: TaskDefinition
    success: SuccessDefinition
    phases: tuple[PhaseDefinition, ...]
    evaluation: EvaluationDefinition
    policies: dict[str, Any]
    perturbations: dict[str, Any]



def _require( mapping: dict, key: str, expected_type: type | tuple[type, ...], ):
    """Return a required field, raising a useful error if it is invalid."""
    if key not in mapping:
        raise ValueError(f"Missing required configuration field: {key}")

    value = mapping[key]

    numeric_types = (int, float)
    accepts_number = expected_type in numeric_types or expected_type == numeric_types

    if accepts_number and isinstance(value, bool):
        raise ValueError(f"Configuration field '{key}' must be numeric, not boolean.")

    if not isinstance(value, expected_type):
        if isinstance(expected_type, tuple):
            expected_name = " or ".join(t.__name__ for t in expected_type)
        else:
            expected_name = expected_type.__name__

        raise ValueError(
            f"Configuration field '{key}' must be {expected_name}; "
            f"got {type(value).__name__}"
        )

    return value



def load_task_spec(path: str | Path) -> TaskSpec:
    """Load a YAML task specification and validate its required fields."""
    path = Path(path)

    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    if not isinstance(raw, dict):
        raise ValueError("Task specification must contain a YAML mapping.")

    task_raw = _require(raw, "task", dict)
    success_raw = _require(raw, "success", dict)
    evaluation_raw = _require(raw, "evaluation", dict)
    phases_raw = _require(raw, "phases", list)
    policies_raw = _require(raw, "policies", dict)
    perturbations_raw = _require(raw, "perturbations", dict)

    task = TaskDefinition(
        name=_require(task_raw, "name", str),
        environment_id=_require(task_raw, "environment_id", str),
        horizon=_require(task_raw, "horizon", int),
        description=_require(task_raw, "description", str),
    )

    success = SuccessDefinition(
        source=_require(success_raw, "source", str),
        reward_threshold=_require(success_raw, "reward_threshold", (int, float)),
        condition=_require(success_raw, "condition", str),
        requires_right_gripper_release=_require(
            success_raw, "requires_right_gripper_release", bool
        ),
    )

    phases = []
    for index, phase_raw in enumerate(phases_raw):
        if not isinstance(phase_raw, dict):
            raise ValueError(f"Phase at index {index} must be a mapping.")

        evidence = phase_raw.get("evidence")
        if isinstance(evidence, list):
            evidence = tuple(evidence)
        elif not isinstance(evidence, str):
            raise ValueError(
                f"Phase '{phase_raw.get('name', index)}' evidence "
                "must be a string or list of strings."
            )

        phases.append(
            PhaseDefinition(
                name=_require(phase_raw, "name", str),
                description=_require(phase_raw, "description", str),
                evidence=evidence,
                type=_require(phase_raw, "type", str),
                required_for_success=phase_raw.get(
                    "required_for_success", False
                ),
            )
        )

    evaluation = EvaluationDefinition(
        seed_start=_require(evaluation_raw, "seed_start", int),
        seed_count=_require(evaluation_raw, "seed_count", int),
        save_success_videos=_require(
            evaluation_raw, "save_success_videos", bool
        ),
        save_failure_videos=_require(
            evaluation_raw, "save_failure_videos", bool
        ),
    )

    # Basic semantic validation.
    if task.horizon <= 0:
        raise ValueError("Task horizon must be greater than zero.")

    if success.reward_threshold < 0:
        raise ValueError("Success reward threshold cannot be negative.")

    if evaluation.seed_start < 0:
        raise ValueError("Seed start cannot be negative.")

    if evaluation.seed_count <= 0:
        raise ValueError("Seed count must be greater than zero.")

    phase_names = [phase.name for phase in phases]
    if len(phase_names) != len(set(phase_names)):
        raise ValueError("Phase names must be unique.")

    if not phases:
        raise ValueError("At least one diagnostic phase must be defined.")

    if not isinstance(
        success.requires_right_gripper_release, bool
    ):
        raise ValueError("requires_right_gripper_release must be boolean.")

    return TaskSpec(
        task=task,
        success=success,
        phases=tuple(phases),
        evaluation=evaluation,
        policies=policies_raw,
        perturbations=perturbations_raw,
    )

