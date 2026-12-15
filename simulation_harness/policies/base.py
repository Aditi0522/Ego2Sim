
"""Common interface for all simulation policies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from simulation_harness.config.task_spec import TaskSpec


class Policy(ABC):
    """Base class every benchmark policy must implement.

    Policies receive public observations only. Simulator diagnostics and
    privileged state must remain with the evaluator.
    """

    @abstractmethod
    def reset(self, task_spec: TaskSpec) -> None:
        """Prepare the policy for a new episode."""
        raise NotImplementedError

    @abstractmethod
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """Return one action for the current public observation."""
        raise NotImplementedError

