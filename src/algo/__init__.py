# Define the algorithm modules here so the registry can be filled during runtime
from .algorithm import PopulationAlgorithm
from .pso import ParticleSwarm
from .bees import Bees
from .differential import DE
from .harmony import HarmonySearch
from .bat import Bat

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": ParticleSwarm,
    "bees": Bees,
    "diff": DE,
    "harmony": HarmonySearch,
    "bat": Bat
}

__all__ = ["ALGORITHMS", "ParticleSwarm", "PopulationAlgorithm"]
