# Define the algorithm modules here so the registry can be filled during runtime
from .algorithm import PopulationAlgorithm
from .pso import ParticleSwarm

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": ParticleSwarm,
}

__all__ = ["ParticleSwarm", "PopulationAlgorithm"]