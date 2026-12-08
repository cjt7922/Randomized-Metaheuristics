from abc import abstractmethod
from numpy.random import Generator
import numpy as np

from ..util.display import format_block, format_repr
from .algorithm import PopulationAlgorithm

'''
https://optimization.cbe.cornell.edu/index.php?title=Differential_evolution

Implementation of the Differential Evolution algorithm. The algorithm is a population-based optimization 
algorithm that relies on mutation and crossover to update a population, similar to a genetic algorithm.
A more in-depth description can be found in the linked academic paper, as well as common usage examples.
'''

class DE(PopulationAlgorithm):
    display_name: str | None = "Differential Evolution"

    def __init__(self, rng: Generator, params: dict, problem = None):
        """
        Initializes the Differential Evolution algorithm with the given random number generator and parameters.
        Parameters are initialized using a dictionary, `params`, with the following keys:
            - `mutation_factor`: The mutation factor (F) used in the mutation step.
            - `crossover_probability`: The crossover probability (CR) used in the crossover step.
            - `lower_bound`: Lower bound as defined by the problem.
            - `upper_bound`: Upper bound as defined by the problem.
            - `problem_type`: Problem type as defined by the problem.
        """
        super().__init__(rng, params, problem)

    def setup_params(self, params: dict):
        self.mutation_factor = params.get("mutation_factor", 0.8)
        self.crossover_probability = params.get("crossover_probability", 0.7)
        self.lower_bound = params.get("lower_bound", -5.0)
        self.upper_bound = params.get("upper_bound", 5.0)
        self.problem_type = params.get("problem_type", "min")

    def initialize(self, population: np.ndarray):
        """
        The only initialization for the Differential Evolution algorithm is the generation of a uniform 
        random population within the specified bounds. This method checks if the initial population is 
        within the bounds.

        Args:
            population (np.ndarray): The initial population of the metaheuristic algorithm.
        """
        if population.ndim != 2:
            raise ValueError("Population must be a 2D array")

        if np.any(population < self.lower_bound) or np.any(population > self.upper_bound):
            raise ValueError("Population is out of bounds. Ensure that the initial population is within the specified lower and upper bounds.")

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
        evaluated_population = self.problem.evaluate(population)
        # print(f"Population:\n{population}\n")
        for ind in range(population.shape[0]):
            # Mutation
            idxs = [idx for idx in range(population.shape[0]) if idx != ind]
            x1, x2, x3 = population[self.rng.choice(idxs, 3, replace=False)]
            mutant_vector = np.clip(x1 + self.mutation_factor * (x2 - x3), self.lower_bound, self.upper_bound)

            # Crossover
            cross_points = self.rng.random(population.shape[1]) < self.crossover_probability
            # Ensure at least one dimension is taken from the mutant vector, j = j_rand in original paper
            if not np.any(cross_points):
                cross_points[self.rng.integers(0, population.shape[1])] = True

            trial_vector = np.where(cross_points, mutant_vector, population[ind])

            # Selection
            trial_fitness = evaluated_population[ind]  # Assuming evaluated_population is the fitness of the current population
            if self.problem_type == "min":
                if trial_fitness < evaluated_population[ind]:
                    population[ind] = trial_vector
            elif self.problem_type == "max":  # For maximization problems
                if trial_fitness > evaluated_population[ind]:
                    population[ind] = trial_vector
            else:
                raise ValueError("Invalid problem type. Must be 'min' or 'max'.")

        return population

    # Mostly display stuff
    @property
    def params(self) -> dict:
        """The algorithm's tunable parameters, keyed by their config name."""
        return {
            "mutation_factor": self.mutation_factor,
            "crossover_probability": self.crossover_probability,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "problem_type": self.problem_type
        }

    def describe(self) -> dict:
        return {
            "Mutation Factor": self.mutation_factor,
            "Crossover Probability": self.crossover_probability,
            "Lower Bound": self.lower_bound,
            "Upper Bound": self.upper_bound,
            "Problem Type": self.problem_type
        }

    def __repr__(self) -> str:
        return format_repr(type(self).__name__, self.params)

    def __str__(self) -> str:
        return format_block(type(self).__name__, self.describe(), self.display_name)
