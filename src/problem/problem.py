from typing import Callable

import numpy as np
from numpy.random import Generator

from util.display import format_block, format_repr, format_value

class Problem:
    display_name: str | None = None

    def __init__(self,
                 rng: Generator,
                 options: dict,
                 objective: Callable[[np.ndarray], np.ndarray] | None = None):
        self.rng = rng

        if objective is None:
            raise ValueError("Objective function must be provided")
        self.objective = objective

        self.lb = options.get('lower_bound', -25)
        self.ub = options.get('upper_bound', 25)
        self.dims = options.get('dimensions', 2)
        self.type = options.get('type', 'min')

        self.true_best = options.get('true_best', None)

    @property
    def params(self) -> dict:
        """The problem's configuration, keyed by its config name."""
        return {
            'dimensions': self.dims,
            'lower_bound': self.lb,
            'upper_bound': self.ub,
            'type': self.type,
        }

    def describe(self) -> dict:
        """Labelled fields shown by `str()`."""
        fields = {
            'Dimensions': self.dims,
            'Bounds': f"[{format_value(self.lb)}, {format_value(self.ub)}]",
            'Objective': 'minimize' if self.type == 'min' else 'maximize',
        }
        if self.true_best is not None:
            fields['Optimum x*'] = self.true_best
            fields['f(x*)'] = self.evaluate(np.atleast_2d(self.true_best))[0]
        return fields

    def __repr__(self) -> str:
        return format_repr(type(self).__name__, self.params)

    def __str__(self) -> str:
        return format_block(type(self).__name__, self.describe(), self.display_name)

    def generate_initial_population(self, size):
        return self.rng.uniform(self.lb, self.ub, size=(size, self.dims))

    def get_global_best(self, population, evaluations):
        best_idx = np.argmin(evaluations) if self.type == 'min' else np.argmax(evaluations)
        return population[best_idx]

    def get_personal_bests(self, population, personal_bests):
        f_pop = self.evaluate(population)
        f_pb = self.evaluate(personal_bests)

        if self.type == 'max':
            f_pop, f_pb = -f_pb, -f_pop

        return np.where(f_pop[:, np.newaxis] < f_pb[:, np.newaxis], population, personal_bests)

    def evaluate(self, population):
        if population.ndim != 2:
            raise ValueError(f'Population must have rows and columns')

        if population.shape[1] != self.dims:
            raise ValueError(f'Population must have {self.dims} columns')

        return self.objective(population)

    def bound_population(self, population):
        return np.clip(population, self.lb, self.ub)

    def find_deviation(self, population, best_candidate):
        return population - best_candidate

    def compare_best(self, best_candidate, previous_best=None, improvement_threshold=0.0) -> tuple[np.ndarray, bool]:
        """Return the new best global solution and a boolean indicating if enough improvement was made."""
        if previous_best is None:
            return best_candidate, True

        f_bc = self.evaluate(np.atleast_2d(best_candidate))[0]
        f_pb = self.evaluate(np.atleast_2d(previous_best))[0]

        if self.type == 'min':
            gain = f_pb - f_bc
        elif self.type == 'max':
            gain = f_bc - f_pb
        else:
            raise ValueError(f'Invalid type: {self.type}')

        best = best_candidate if gain > 0 else previous_best
        return best, gain >= improvement_threshold
