from typing import Callable

import numpy as np
from numpy.random import Generator


class Problem:
    def __init__(self,
                 rng: Generator,
                 objective: Callable[[np.ndarray], np.ndarray],
                 options: dict):
        self.rng = rng
        self.objective = objective

        self.lb = options.get('lower_bound', -25)
        self.ub = options.get('upper_bound', 25)
        self.dims = options.get('dimensions', 2)
        self.type = options.get('type', 'min')

        self.true_best = options.get('true_best', None)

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

    def find_deviations(self, population, best_candidate):
        return population - best_candidate

    def compare_best(self, best_candidate, previous_best=None, improvement_threshold=0.0) -> tuple[np.ndarray, bool]:
        """Return the new best global solution and a boolean indicating if enough improvement was made."""
        if previous_best is None:
            return best_candidate, True

        bc, pb = np.atleast_2d(best_candidate), np.atleast_2d(previous_best)

        if self.type == 'min':
            if self.evaluate(pb) - self.evaluate(bc) >= improvement_threshold:
                return bc, True
            else:
                return pb, False

        if self.type == 'max':
            if self.evaluate(bc) - self.evaluate(pb) >= improvement_threshold:
                return bc, True
            else:
                return pb, False

        raise ValueError(f'Invalid type: {self.type}')


class Ackley(Problem):
    def __init__(self, rng: Generator, options: dict):
        def objective(x: np.ndarray):
            return -20 * np.exp(-0.2 * np.sqrt(0.5 * (x ** 2).sum(axis=1))) - np.exp(0.5 * (np.cos(2 * np.pi * x)).sum(axis=1)) + np.e + 20

        if "dimensions" not in options:
            raise ValueError("Ackley requires 'dims' to be defined")
        true_best = {'true_best': np.zeros((1, options.get('dimensions')))}
        super().__init__(rng, objective, options | true_best)