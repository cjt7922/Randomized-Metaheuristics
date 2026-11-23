# Define the problem modules here so the registry can be filled during runtime
from problem.problem import Problem
from problem.ackley import Ackley

PROBLEMS: dict[str, type[Problem]] = {
    "ackley": Ackley,
}

