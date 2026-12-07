from .algorithm import PopulationAlgorithm
import numpy as np
from numpy.random import Generator

'''
https://pws.npru.ac.th/sartthong/data/files/Pham06%20-%20The%20Bee%20Algorithm.pdf

Implementation of the Bees Algorithm. The algorithm is a swarm-based algorithm based on the behavior
of honey bees when they forage for food. It is similar to a randomized neighborhood search that can
be used for both cominatorial and funtional optimization. A more in-depth description can be found
in the linked academic paper, as well as an overview of how bees interact in the real world.
'''

class Bees(PopulationAlgorithm):
    display_name = "The Bees Algorithm Optimization"

    def __init__(self, rng: Generator, params: dict, problem = None):
        """
        Updates a swarm using the Bees Algorithm. Parameters are initialized using a dictionary,
        `params`, with the following keys:
            - `scout_bees`: The number of scout bees
            - `sites_selected`: The number of sites selected out of visited sites
            - `best_sites`: The number of 'best' sites out of the sites that have been selected
            - `best_bees`: The number of bees recruited for the 'best' sites
            - `other_bees`: The number of bees recruited for all other selected sites
            - `init_patch_size`: The initial size of patches (site and neighborhood and stopping criterion)
            - `lower_bound`: Lower bound as defined by the problem
            - `upper_bound`: Upper bound as defined by the problem
            - `problem_type`: Problem type as defined by the problem
        """

        self.patch_slices = None
        self.scout_start = None
        self.generation = 0

        super().__init__(rng, params, problem)

    def setup_params(self, params: dict):
        self.scout_bees = params.get("scout_bees", 350)
        self.sites_selected = params.get("sites_selected", 20)
        self.best_sites = params.get("best_sites", 5)
        self.best_bees = params.get("best_bees", 40)
        self.other_bees = params.get("other_bees", 30)
        self.init_patch_size = params.get("init_patch_size", 1.0)

        self.lower_bound = params.get("lower_bound", -32.768)
        self.upper_bound = params.get("upper_bound", 32.768)
        self.problem_type = params.get("type", "min")

    def initialize(self, population):
        if population.ndim != 2:
            raise ValueError("Populaiton must be a 2D array")

        if self.sites_selected < 1:
            raise ValueError("At least one site must be selected")

        if self.best_sites < 1 or self.best_sites > self.sites_selected:
            raise ValueError("Number of best sites must be between 1 and # of sites selected")

        if self.scout_bees < 1:
            raise ValueError("Must have at least one scout bee")

        if self.best_bees < 1 or self.other_bees < 1:
            raise ValueError("At least one scout bee type must be specified")

        if self.init_patch_size < 0:
            raise ValueError("Must have a positive initial patch size")

        if self.problem_type not in ("min", "max"):
            raise ValueError("Problem type must be in (\"min\", \"max\")")

        # Per-dimension bounds tracking
        self.lower_bound_d = np.broadcast_to(self.lower_bound, (population.shape[1], ))
        self.upper_bound_d = np.broadcast_to(self.upper_bound, (population.shape[1], ))

        if np.any(self.lower_bound_d > self.upper_bound_d):
            raise ValueError("Invalid problem bounds")

        self.patch_slices = None
        self.scout_start = None
        self.generation = 0

    def update(self, global_best, personal_bests, population, current_generation=None, max_generation=None):
        if self.problem is None:
            raise ValueError("Problem must be set before calling update.")

        population_size, dimensions = population.shape

        evaluated_population = self.problem.bound_population(self.problem.evaluate(population))
        fitness = np.asarray(evaluated_population).reshape(-1)

        if fitness.shape[0] != population_size:
            raise ValueError("Fitness array must have one value per individual.")

        # get the best bee from each previously explored patch
        if self.patch_slices is not None:
            candidates = []
            candidate_fitness = []

            for start, end in self.patch_slices:
                patch_fitness = fitness[start:end]
                best_idx = self._get_fitness(patch_fitness)[0]

                candidates.append(population[start + best_idx])
                candidate_fitness.append(patch_fitness[best_idx])

            # Include scout bees in site selection.
            if self.scout_start < population_size:
                candidates.extend(population[self.scout_start:])
                candidate_fitness.extend(fitness[self.scout_start:])

            candidates = np.asarray(candidates)
            candidate_fitness = np.asarray(candidate_fitness)

        else:
            # all initial bees are potential sites
            candidates = population
            candidate_fitness = fitness

        if len(candidates) < self.sites_selected:
            raise ValueError("Not enough bees to select sites.")

        # select best sites
        order = self._get_fitness(candidate_fitness)
        selected_sites = candidates[order[:self.sites_selected]]

        # neighborhood size
        patch_size = self._get_patch_size(current_generation, max_generation)

        new_population = []
        patch_slices = []
        cursor = 0

        # explored selected
        for i, site in enumerate(selected_sites):
            num_bees = (self.best_bees if i < self.best_sites else self.other_bees)

            patch = self._create_patch(site, num_bees, patch_size)

            new_population.append(patch)
            patch_slices.append((cursor, cursor + num_bees))
            cursor += num_bees

        # fill with random scout bees
        remaining = population_size - cursor

        if remaining != self.scout_bees:
            raise ValueError(f"Population size mismatch: expected "
                            f"{cursor + self.scout_bees} bees, but received "
                            f"{population_size}. "
                            f"Recruitment: {cursor}, scouts: {self.scout_bees}."
                            )

        scouts = self.rng.uniform(self.lower_bound_d, self.upper_bound_d, size=(remaining, dimensions))

        new_population.append(scouts)

        # update for next generation
        self.patch_slices = patch_slices
        self.scout_start = cursor
        self.generation += 1

        return np.vstack(new_population)

    def _get_fitness(self, fitness: np.ndarray):
        fitness = np.asarray(fitness).reshape(-1)

        if self.problem_type == "max":
            fitness = -fitness

        fitness = np.where(np.isfinite(fitness), fitness, np.inf)

        return np.argsort(fitness)

    def _get_patch_size(self, current_generation, max_generation):
        if max_generation is None or max_generation <= 0:
            return self.init_patch_size

        generation = (self.generation if current_generation is None else current_generation)

        progress = np.clip(generation / max_generation, 0.0, 1.0)

        min_patch_size = self.init_patch_size * 0.01

        return min_patch_size + ((self.init_patch_size - min_patch_size) * (1.0 - progress))

    def _create_patch(self, site, num_bees, patch_size):
        dimensions = site.shape[0]

        if num_bees == 1:
            return site.reshape(1, dimensions).copy()

        patch_range = (self.upper_bound_d - self.lower_bound_d) * (self.init_patch_size / 100)

        offsets = self.rng.uniform(
            -patch_range * (patch_size / self.init_patch_size),
            patch_range * (patch_size / self.init_patch_size),
            size=(num_bees - 1, dimensions)
        )

        candidates = site + offsets
        candidates = np.clip(candidates, self.lower_bound_d, self.upper_bound_d)

        return np.vstack((site, candidates))

    # Mostly display stuff
    @property
    def params(self) -> dict:
        return {
            'scout_bees': self.scout_bees,
            'sites_selected': self.sites_selected,
            'best_sites': self.best_sites,
            'best_bees': self.best_bees,
            'other_bees': self.other_bees,
            'init_patch_size': self.init_patch_size,
            'lower_bound': self.lower_bound,
            'upper_bound': self.upper_bound,
            'problem_type': self.problem_type
        }

    def describe(self) -> dict:
        return {
            'Number of scout bees': self.scout_bees,
            'Number of sites selected': self.sites_selected,
            'Number of \'best\' sites': self.best_sites,
            'Number of bees for \'best\' sites': self.best_bees,
            'Number of bees for remaining sites': self.other_bees,
            'Initial size of patches (site, neighborhood, stopping criterion)': self.init_patch_size,
            'Lower bound of the problem': self.lower_bound,
            'Upper bound of the problem': self.upper_bound,
            'Problem type': self.problem_type,
        }
