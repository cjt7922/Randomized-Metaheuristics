from display import format_repr
from .algorithm import PopulationAlgorithm
import numpy as np
from numpy.random import Generator

from mh_registry import register_algorithm

@register_algorithm("pso")
class PSO(PopulationAlgorithm):
    display_name = "Particle Swarm Optimization"

    def __init__(self, rng: Generator, params: dict):
        """
        Updates a swarm using Particle Swarm Optimization (PSO). Parameters are initialized using a dictionary,
        `params`, with the following keys:
            - `alpha`: The global interaction weight
            - `beta`: The self-interaction weight
            - `theta_min`: The minimum inertia weight
            - `theta_max`: The maximum inertia weight
            - `vmax`: The max velocity of a particle can move in both negative and positive direction.
        """
        super().__init__(rng, params)
        self.velocities = None

    def setup_params(self, params: dict):
        self.alpha = params.get("alpha", 2)  # The global interaction weight
        self.beta = params.get("beta", 2)  # The self-interaction weight
        self.theta_min = params.get("theta_min", 0.5)  # The minimum inertia weight
        self.theta_max = params.get("theta_max", 0.9)  # The maximum inertia weight
        self.vmax = params.get("vmax",None) # The max velocity of a particle can move in both negative and positive direction.

    def initialize(self, population):
        self.velocities = np.zeros(population.shape)

    def update(self, global_best, personal_bests, population, evaluated_population, current_generation=None, max_generation=None):
        if current_generation is None or max_generation is None:
            inertia = self.theta_min
        else:
            inertia = self.theta_max - ((self.theta_max - self.theta_min) / max_generation) * current_generation
        noise = self.rng.uniform(size=(2, population.shape[0], population.shape[1]))

        self.velocities = np.clip(
            inertia * self.velocities
            + ((self.alpha * noise[0, :]) * (global_best - population))
            + ((self.beta * noise[1, :]) * (personal_bests - population)),
            -self.vmax, self.vmax
        )
        return population + self.velocities


    # Mostly display stuff
    @property
    def params(self) -> dict:
        return {
            'alpha': self.alpha,
            'beta': self.beta,
            'theta_min': self.theta_min,
            'theta_max': self.theta_max,
            'vmax': self.vmax,
        }

    def describe(self) -> dict:
        return {
            'Global weight (alpha)': self.alpha,
            'Personal weight (beta)': self.beta,
            'Inertia (theta)': f"{self.theta_max:g} -> {self.theta_min:g} (linear decay)",
            'Max velocity (vmax)': "unbounded" if self.vmax is None else f"+/-{self.vmax:g}",
        }
