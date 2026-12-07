from .problem import Problem
from numpy.random import Generator
import numpy as np


class Eggcrate(Problem):
    display_name = "Eggcrate Function"

    def __init__(self, rng: Generator, params: dict, objective=None):
        def func(x: np.ndarray):
            if x.ndim != 2:
                raise ValueError("x must be a 2D array!")

            if x.shape[1] != 2:
                raise ValueError("Number of columns must be 2!")

            return (
                x[:, 0] ** 2 + x[:, 1] ** 2 +
                25 * (np.sin(x[:, 0]) ** 2 + np.sin(x[:, 1]) ** 2)
            )

        super().__init__(rng, params, func)
        self.lower_bound = self.lower_bound * np.pi
        self.upper_bound = self.upper_bound * np.pi

    @property
    def true_best(self):
        # Eggcrate's global minimum is the origin, so it always matches the current dimensionality
        return np.zeros((1, self.dimensions))

    @true_best.setter
    def true_best(self, _value):
        pass
