# Define the algorithm modules here so the registry can be filled during runtime
from algo.algorithm import PopulationAlgorithm
from algo.pso import PSO
from algo.bees import Bees
from algo.differential import DE

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": PSO,
    "bees": Bees,
    "diff": DE
}