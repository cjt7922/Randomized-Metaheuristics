# Define the problem modules here so the registry can be filled during runtime
from .ackley import Ackley
from .easom import Easom
from .eggcrate import Eggcrate
from .four_peak import FourPeak
from .rosenbrock import Rosenbrock
from .problem import Problem

PROBLEMS: dict[str, type[Problem]] = {
    "ackley": Ackley,
    "easom": Easom,
    "eggcrate": Eggcrate,
    "four_peak": FourPeak,
    "rosenbrock": Rosenbrock
}


__all__ = ["Problem", "PROBLEMS"]
