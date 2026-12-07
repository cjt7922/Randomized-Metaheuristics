from .problem import Problem
from numpy.random import Generator
import numpy as np


class Ackley(Problem):
    display_name = "Ackley Function"

    def __init__(self, rng: Generator, params: dict, objective=None):
        def func(x: np.ndarray):
            return -20 * np.exp(-0.2 * np.sqrt((x ** 2).mean(axis=1))) - np.exp(np.cos(2 * np.pi * x).mean(axis=1)) + np.e + 20

        super().__init__(rng, params, func)

    @property
    def true_best(self):
        # Ackley's global minimum is the origin, so it always matches the current dimensionality
        return np.zeros((1, self.dimensions))

    @true_best.setter
    def true_best(self, _value):
        pass
