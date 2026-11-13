from .algorithm import PopulationAlgorithm
import numpy as np
from numpy.random import Generator

class PSO(PopulationAlgorithm):
    def __init__(self, rng: Generator, params: dict):
        super().__init__(rng)
        self.velocities = None
        self.personal_bests = None
        self.setup_params(params)

    def setup_params(self, params: dict):
        self.alpha = params.get("alpha", 2)  # The global interaction weight
        self.beta = params.get("beta", 2)  # The self-interaction weight
        self.inertia = params.get("inertia", 0.5)
        self.vmax = params.get("vmax",None) # The max velocity of a particle can move in both negative and positive direction.

    def initialize(self, population):
        self.velocities = np.zeros(population.shape)

    def update(self, global_best, personal_bests, population, evaluated_population):
        epsilon = self.rng.uniform(size=(2, population.shape[0], population.shape[1]))
        self.velocities = np.clip(
            self.inertia * self.velocities
            + ((self.alpha * epsilon[0, :]) * (global_best - population))
            + ((self.beta * epsilon[1, :]) * (personal_bests - population)),
            -self.vmax, self.vmax
        )
        return population + self.velocities
