# Define the problem modules here so the registry can be filled during runtime
from .ackley import Ackley
from .problem import Problem

PROBLEMS: dict[str, type[Problem]] = {
    "ackley": Ackley,
}


__all__ = ["Ackley", "Problem"]
