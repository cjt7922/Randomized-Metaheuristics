from typing import Callable

import numpy as np
from numpy.random import Generator

from ..util.display import format_block, format_repr, format_value

class Problem:
    display_name: str | None = None

    def __init__(self,
                 rng: Generator,
                 params: dict,
                 objective: Callable[[np.ndarray], np.ndarray] | None = None):
        # NumPy random number-generating instance
        self.rng = rng

        # The objective function to be optimized, which takes in a numpy array of dimensions (n, d)
        # and returns a numpy array of shape (n,), where n is the number of individuals and d is the number of
        # dimensions.
        if objective is None:
            raise ValueError("Objective function must be provided")
        self.objective = objective

        # Additional problem parameters
        self.lower_bound = params.get('lower_bound', -25)
        self.upper_bound = params.get('upper_bound', 25)
        self.dimensions = params.get('dimensions', 2)
        self.type = params.get('type', 'min')

        # If a true global optimum is known, it can be provided here
        tb = params.get('true_best', None)
        if tb is not None and isinstance(tb, (list, tuple)):
            self.true_best = np.array(tb)
        else:
            self.true_best = None


    def setup_params(self, params: dict):
        """Setup any additional parameters for the problem."""
        for k, v in params.items():
            try:
                setattr(self, k, v)
            except AttributeError:
                pass

    def generate_initial_population(self, size):
        """Generate a random population of size `size` within the problem bounds."""
        return self.rng.uniform(self.lower_bound, self.upper_bound, size=(size, self.dimensions))

    def get_global_best(self, population, evaluations):
        """Return the best individual in the population based on the provided fitness evaluations."""
        best_idx = np.argmin(evaluations) if self.type == 'min' else np.argmax(evaluations)
        return population[best_idx].copy()

    def get_personal_bests(self, population, personal_bests):
        """Return the personal best solutions for each individual in the population."""
        f_pop = self.evaluate(population)
        f_pb = self.evaluate(personal_bests)

        if self.type == 'max':
            f_pop, f_pb = -f_pop, -f_pb

        return np.where(f_pop[:, np.newaxis] < f_pb[:, np.newaxis], population, personal_bests)

    def evaluate(self, population, override_dims: bool = False):
        """Evaluate the fitness of a population of solutions."""
        if population.ndim != 2:
            raise ValueError(f'Population must have rows and columns')

        if not override_dims and population.shape[1] != self.dimensions:
            raise ValueError(f'Population must have {self.dimensions} columns, provided: {population.shape[1]}')

        return self.objective(population)

    def bound_population(self, population):
        """Bound the fitness values of a population of solutions."""
        return np.clip(population, self.lower_bound, self.upper_bound)

    def find_deviation(self, population, best_candidate):
        """Return the deviation of a population from its best candidate. (Maybe not needed?)"""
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


    # Mostly display stuff
    @property
    def params(self) -> dict:
        """The problem's configuration, keyed by its config name."""
        return {
            'dimensions': self.dimensions,
            'lower_bound': self.lower_bound,
            'upper_bound': self.upper_bound,
            'type': self.type,
        }

    def describe(self) -> dict:
        """Labelled fields shown by `str()`."""
        fields = {
            'Dimensions': self.dimensions,
            'Bounds': f"[{format_value(self.lower_bound)}, {format_value(self.upper_bound)}]",
            'Objective': 'minimize' if self.type == 'min' else 'maximize',
        }
        if self.true_best is not None:
            fields['Optimum x*'] = self.true_best
            fields['f(x*)'] = self.evaluate(np.atleast_2d(self.true_best))[0]
        return fields

    @property
    def abrv(self) -> str:
        name = self.display_name or type(self).__name__
        return name[:3].lower()

    def __repr__(self) -> str:
        return format_repr(type(self).__name__, self.params)

    def __str__(self) -> str:
        return format_block(type(self).__name__, self.describe(), self.display_name)
