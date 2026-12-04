# Define the algorithm modules here so the registry can be filled during runtime
from .algorithm import PopulationAlgorithm
from .pso import ParticleSwarm
from .bees import Bees

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": ParticleSwarm,
    "bees": Bees,
}

__all__ = ["ParticleSwarm", "PopulationAlgorithm"]