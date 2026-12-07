from .problem import Problem
from numpy.random import Generator
import numpy as np


class Rosenbrock(Problem):
    display_name = "Rosenbrock Function"

    def __init__(self, rng: Generator, params: dict, objective=None):
        def func(x: np.ndarray):
            if x.ndim != 2:
                raise ValueError("x must be a 2D array!")

            # Slice the xi values from the vector
            xi0 = x[:, 0:-1]
            # Slice the xi+1 values from the vector
            xi1 = x[:, 1:]

            # Return the 2D result of the Rosenbrock function
            return np.sum(
                np.power(xi0 - 1, 2) + 100 * np.square(xi1 - np.square(xi0)), axis=1
            )

        super().__init__(rng, params, func)

    @property
    def true_best(self):
        # Rosenbrock's global minimum is always at (1, 1, ..., 1)
        return np.ones((1, self.dimensions))

    @true_best.setter
    def true_best(self, _value):
        pass
