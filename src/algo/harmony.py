import math

import numpy as np

from . import PopulationAlgorithm
from ..problem import Problem

'''
https://www.sciencedirect.com/science/article/pii/S1568494616306718

Implementation of the Improved Harmony Search algorithm. The algorithm is a population-based evolutionary 
algorithm that relies on a combination of creating new harmonics and adjusting previous harmonics.
A more in-depth description can be found in the linked academic paper, as well as common usage examples.
'''

class HarmonySearch(PopulationAlgorithm):
    display_name = "Harmony Search"

    def __init__(self, rng: np.random.Generator, params: dict, problem: Problem | None = None):
        super().__init__(rng, params, problem)

    def initialize(self, population: np.ndarray):
        # Cache the fitness of the harmony memory so it isn't re-evaluated every generation
        pass

    def setup_params(self, params: dict):
        self.hmcr = params.get("hmcr", 0.9)
        self.par_min = params.get("par_min", 0.3)
        self.par_max = params.get("par_max", 0.9)
        self.bw_min = params.get("bw_min", 1e-6)
        self.bw_max = params.get("bw_max", 0.05)
        if not (0 < self.bw_min <= self.bw_max):
            raise ValueError("Bandwidth must satisfy 0 < bw_min <= bw_max")
        self.harmonic_count = params.get("harmonic_count", None)

    def _minimization_fitness(self, population: np.ndarray) -> np.ndarray:
        """Fitness where lower is always better, regardless of the problem type."""
        fitness = self.problem.evaluate(population)
        return -fitness if self.problem.type == 'max' else fitness

    def _adjust_par(self, current_generation, max_generation):
        # Linearly increases from par_min to par_max
        return self.par_min + ((self.par_max - self.par_min) / max_generation) * current_generation

    def _adjust_bw(self, current_generation, max_generation):
        # Exponentially decays from bw_max to bw_min, scaled to the search range
        c = math.log(self.bw_min / self.bw_max) / max_generation
        bw_fraction = self.bw_max * math.exp(c * current_generation)
        return bw_fraction * (self.problem.upper_bound - self.problem.lower_bound)

    def update(self, global_best: np.ndarray, personal_bests: np.ndarray, population: np.ndarray,
               current_generation: int = None, max_generation: int = None):
        # Work on a copy so other references to the population (e.g. personal bests) aren't mutated
        population = population.copy()
        lb, ub = self.problem.lower_bound, self.problem.upper_bound
        dims = population.shape[1]

        n_harmonics = self.harmonic_count if self.harmonic_count is not None else population.shape[0]
        harmonic_shape = (n_harmonics, dims)

        memory_fitness = self._minimization_fitness(population)

        # Consider previous harmonics with a probability of hmcr (exploitation), else pick a random value
        random_harmonic = self.rng.uniform(lb, ub, harmonic_shape)
        hmcr_probs = self.rng.uniform(0, 1, harmonic_shape)
        random_indices = self.rng.integers(0, population.shape[0], harmonic_shape)
        prev_values = population[random_indices, np.arange(dims)]
        harmonic_hmcr = np.where(
            hmcr_probs < self.hmcr,
            prev_values,
            random_harmonic
        )

        # Pitch-adjust remembered values with probability PAR. Randomly generated values are not adjusted.
        par_probs = self.rng.uniform(0, 1, harmonic_shape)
        noise = self.rng.uniform(-1, 1, harmonic_shape)
        adjust = (hmcr_probs < self.hmcr) & (par_probs < self._adjust_par(current_generation, max_generation))
        harmonic_adjusted = np.where(
            adjust,
            harmonic_hmcr + self._adjust_bw(current_generation, max_generation) * noise,
            harmonic_hmcr
        )
        new_harmonics = self.problem.bound_population(harmonic_adjusted)
        new_fitness = self._minimization_fitness(new_harmonics)

        # Select the top harmonics
        combined = np.vstack([population, new_harmonics])
        combined_fitness = np.concatenate([memory_fitness, new_fitness])
        top_indices = np.argsort(combined_fitness, kind='stable')[:population.shape[0]]
        return combined[top_indices]

    # Mostly display stuff
    @property
    def params(self) -> dict:
        return {
            'hmcr': self.hmcr,
            'par_min': self.par_min,
            'par_max': self.par_max,
            'bw_min': self.bw_min,
            'bw_max': self.bw_max
        }

    def describe(self) -> dict:
        return {
            'Consider rate': self.hmcr,
            'Pitch adjustment rate': f"{self.par_min:g} -> {self.par_max:g} (linear increase)",
            'Bandwidth (fraction of range)': f"{self.bw_max:g} -> {self.bw_min:g} (exp decay)",
        }

    @property
    def abrv(self) -> str:
        return "HS"
