from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from algo.algorithm import PopulationAlgorithm
    from problem.problem import Problem

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {}
PROBLEMS: dict[str, type[Problem]] = {}


def _register(registry: dict, kind: str, name: str):
    def decorator(cls):
        if name in registry:
            raise ValueError(f"{kind} with name '{name}' already exists")
        registry[name] = cls
        return cls

    return decorator


def register_algorithm(name: str):
    """Class decorator that registers a PopulationAlgorithm under `name`."""
    return _register(ALGORITHMS, "Algorithm", name)


def register_problem(name: str):
    """Class decorator that registers a Problem under `name`."""
    return _register(PROBLEMS, "Problem", name)
