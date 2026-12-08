from .algorithm import PopulationAlgorithm
import numpy as np
from numpy.random import Generator
from..problem import Problem

'''
Implementation of a bat algorithm. The algorithm is a swarm-based algorithm modeled
on the echolocation of microbats.
'''
class Bat(PopulationAlgorithm):
    display_name = "Bat Algorithm"
    n_bats: int
    min_freq: float
    max_freq: float
    min_amp: float
    max_amp: float
    max_init_pulse: float
    step_factor: float
    amp_factor: float
    pulse_factor: float
    problem_type: str
    
    def __init__(self, rng: Generator, params: dict, problem: Problem | None = None):
        """
        Update a swarm using the bat algorithm. Parameters are initialized using a dictionary,
        `params`, with the following keys:
            - `n_bats`: The total number of bats
            - `min_freq`: The minimum frequency
            - `max_freq`: The maximum frequency
            - `min_amp`: The minimum loudness
            - `max_amp`: The maximum loudness
            - `max_init_pulse`: The maximum initial pulse rate
            - `step_factor`: Controls the range for local search
            - `amp_factor`: Controls the rate of amplitude decrease
            - `pulse_factor`: Controls the rate of pulse emission rate increase
            - `problem_type`: Problem type as defined by the problem
        """
        super().__init__(rng, params, problem)

    def setup_params(self, params: dict):
        self.n_bats = params.get("n_bats", 20)
        self.min_freq = params.get("min_freq", 0)
        self.max_freq = params.get("max_freq", 1)
        self.min_amp = params.get("min_amp", 0)
        self.max_amp = params.get("max_amp", 1)
        self.max_init_pulse = params.get("max_init_pulse", 0.1)
        self.step_factor = params.get("step_factor", 0.01)
        self.amp_factor = params.get("amp_factor", 0.9)
        self.pulse_factor = params.get("pulse_factor", 0.9)
        self.problem_type = params.get("problem_type", "min")

    def initialize(self, population: np.ndarray):
        n_bats = self.n_bats
        self.velocities = np.zeros((n_bats, population.shape[1]))
        self.pulse_rates = [self.max_init_pulse * self.rng.random() for _ in range(n_bats)]
        self.initial_pulse_rates = self.pulse_rates.copy()
        self.amplitudes = [1.0 for _ in range(n_bats)]
        self.frequencies = [self.rng.uniform(self.min_freq, self.max_freq) for _ in range(n_bats)]

    def update(
            self,
            global_best: np.ndarray,
            personal_bests: np.ndarray,
            population: np.ndarray,
            current_generation: int = None,
            max_generation: int = None,
    ):
        if self.problem is None:
            raise ValueError("Problem must be set before calling update.")
        
        new_population = np.empty_like(population)
        for i in range(self.n_bats):
            # Update bat location
            self.frequencies[i] = self.rng.uniform(self.min_freq, self.max_freq)
            self.velocities[i] = self.velocities[i] + self.frequencies[i] * (population[i] - global_best)
            new_population[i] = population[i] + self.velocities[i]

            # Generate local solution around best solution
            if self.rng.random() > self.pulse_rates[i]:
                new_population[i] = global_best + self.step_factor * self.rng.standard_normal(population.shape[1]) * np.average(self.amplitudes)

            # Potentially accept new solution
            cmp_pop = np.asarray([population[i], new_population[i]])
            fitness = self.problem.bound_population(self.problem.evaluate(cmp_pop))

            cmp = fitness[1] <= fitness[0] if self.problem_type == "min" else fitness[1] >= fitness[0]
            if self.rng.random() < self.amplitudes[i] and cmp:
                population[i] = new_population[i]
                self.amplitudes[i] = self.amplitudes[i] * self.amp_factor
                self.pulse_rates[i] = self.initial_pulse_rates[i] * (1 - np.exp(-self.pulse_factor * current_generation))

            # Update current best
            cmp_pop = np.asarray([population[i], global_best])
            fitness = self.problem.bound_population(self.problem.evaluate(cmp_pop))
            cmp = fitness[1] <= fitness[0] if self.problem_type == "min" else fitness[1] >= fitness[0]
            if cmp:
                global_best = population[i].copy()
        return population
            

    @property
    def params(self) -> dict:
        return {
            "n_bats": self.n_bats,
            "min_freq": self.min_freq,
            "max_freq": self.max_freq,
            "min_amp": self.min_amp,
            "max_amp": self.max_amp,
            "max_init_pulse": self.max_init_pulse,
            "step_factor": self.step_factor,
            "amp_factor": self.amp_factor,
            "pulse_factor": self.pulse_factor,
            "problem_type": self.problem_type,
        }

    def describe(self) -> dict:
        return {
            "Number of bats": self.n_bats,
            "Minimum frequency": self.min_freq,
            "Maximum frequency": self.max_freq,
            "Minimum amplitude": self.min_amp,
            "Maximum amplitude": self.max_amp,
            "Maximum initial pulse rate": self.max_init_pulse,
            "Local search factor": self.step_factor,
            "Rate of amplitude decrease": self.amp_factor,
            "Rate of pulse emission rate increase": self.pulse_factor,
            "Problem type": self.problem_type,
        }
