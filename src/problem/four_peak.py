from .problem import Problem
from numpy.random import Generator
import numpy as np


class FourPeak(Problem):
    display_name = "Four Peaks Function"

    def __init__(self, rng: Generator, params: dict, objective=None):
        def func(x: np.ndarray) -> np.ndarray:
            if x.ndim != 2:
                raise ValueError("x must be a 2D array!")

            if x.shape[1] != 2:
                raise ValueError("Number of columns must be 2!")

            return (
                np.exp(-(x[:, 0] - 4) ** 2 - (x[:, 1] - 4) ** 2)
                + np.exp(-(x[:, 0] + 4) ** 2 - (x[:, 1] - 4) ** 2)
                + 2 * ((np.exp(-x[:, 0] ** 2 - x[:, 1] ** 2)) + np.exp(-x[:, 0] ** 2 - (x[:, 1] + 4) ** 2))
            )

        super().__init__(rng, params, func)

    @property
    def true_best(self):
        # This has two global optima, the first one is at [0, 0], and the second one is at [0, -0.4]
        return np.array([[0.0, 0.0], [0.0, -4.0]])

    @true_best.setter
    def true_best(self, _value):
        pass