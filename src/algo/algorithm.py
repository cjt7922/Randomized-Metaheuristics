from abc import ABC, abstractmethod
from numpy.random import Generator


class PopulationAlgorithm(ABC):
    def __init__(self, rng: Generator):
        self.rng = rng

    @abstractmethod
    def update(self, global_best, personal_bests, population, evaluated_population):
        pass

    @abstractmethod
    def initialize(self, population):
        pass
