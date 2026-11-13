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

    def get_global_best(self, population):
        best_idx = np.argmin(population) if self.type == 'min' else np.argmax(population)
        return population[best_idx]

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

    def compare_best(self, best_candidate):
        return self.true_best - best_candidate


class Ackley(Problem):
    def __init__(self, rng: Generator, options: dict):
        def objective(x: np.ndarray):
            return -20 * np.exp(-0.2 * np.sqrt(0.5 * (x ** 2).sum(axis=1))) - np.exp(0.5 * (np.cos(2 * np.pi * x)).sum(axis=1)) + np.e + 20

        if "dims" not in options:
            raise ValueError("Ackley requires 'dims' to be defined")
        true_best = {'true_best': np.zeros((1, options.get('dimensions')))}
        super().__init__(rng, objective, options | true_best)