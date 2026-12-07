# Define the algorithm modules here so the registry can be filled during runtime
from .algorithm import PopulationAlgorithm
from .pso import ParticleSwarm
from .bees import Bees
from .differential import DE
from .harmony import HarmonySearch

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": ParticleSwarm,
    "bees": Bees,
    "diff": DE
    "harmony": HarmonySearch
}

__all__ = ["ALGORITHMS", "ParticleSwarm", "PopulationAlgorithm"]
