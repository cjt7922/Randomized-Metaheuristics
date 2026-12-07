from abc import ABC, abstractmethod

import numpy as np
from numpy.random import Generator

from ..problem import Problem
from ..util.display import format_block, format_repr


class PopulationAlgorithm(ABC):
    display_name: str | None = None

    def __init__(self, rng: Generator, params: dict, problem: Problem | None = None):
        self.rng = rng
        self.problem = problem
        self.setup_params(params)

    def setup_params(self, params: dict):
        """
        Takes in a dictionary of parameters and assigns them to the corresponding attributes of the algorithm.

        Args:
            params (dict): A dictionary of parameters to be assigned to the algorithm.
        """
        for key, value in params.items():
            if not hasattr(self, key):
                raise ValueError(f"Invalid parameter: {key}")
            setattr(self, key, value)


    @abstractmethod
    def update(
            self,
            global_best: np.ndarray,
            personal_bests: np.ndarray,
            population: np.ndarray,
            current_generation: int = None,
            max_generation: int = None
    ):
        """
        Defines the update rule for a metaheuristic algorithm. This method should return the updated population.

        Args:
            global_best: The current global best solution.
            personal_bests: The current personal best solutions.
            population: The current population.
            evaluated_population: The fitness of a population after applying an objective function.
            current_generation: The generation number of the current population.
            max_generation: The maximum number of generations.

        Returns:
            (np.ndarray): The updated population.
        """
        pass

    @abstractmethod
    def initialize(self, population: np.ndarray):
        """
        Defines the initialization behavior of an algorithm. This method should be executed before the first update.

        Args:
            population (np.ndarray): The initial population of the metaheuristic algorithm.
        """
        pass

    # Mostly display stuff
    @property
    def params(self) -> dict:
        """The algorithm's tunable parameters, keyed by their config name."""
        return {}

    def describe(self) -> dict:
        """Labelled fields shown by `str()`. Defaults to `params`."""
        return self.params

    @property
    def abrv(self) -> str:
        name = self.display_name or type(self).__name__
        return name[:3].lower()

    def __repr__(self) -> str:
        return format_repr(type(self).__name__, self.params)

    def __str__(self) -> str:
        return format_block(type(self).__name__, self.describe(), self.display_name)
