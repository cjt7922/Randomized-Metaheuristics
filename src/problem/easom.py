from .problem import Problem
from numpy.random import Generator
import numpy as np


class Easom(Problem):
    display_name = "Easom Function"

    def __init__(self, rng: Generator, params: dict, objective=None):
        def func(x: np.ndarray):
            if x.ndim != 2:
                raise ValueError("x must be a 2D matrix!")

            if x.shape[1] != self.dimensions:
                raise ValueError("Number of columns must be 2!")

            return (
                -np.cos(x[:, 0]) * np.cos(x[:, 1]) *
                np.exp(-np.square(x[:, 0] - np.pi) - np.square(x[:, 1] - np.pi))
            )

        super().__init__(rng, params, func)

    @property
    def true_best(self):
        # Easom's global minimum is always at [pi, pi, ..., pi]
        return np.zeros((1, self.dimensions)) * np.pi

    @true_best.setter
    def true_best(self, _value):
        pass
