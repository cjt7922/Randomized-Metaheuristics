# Define the algorithm modules here so the registry can be filled during runtime
from algo.algorithm import PopulationAlgorithm
from algo.pso import PSO

ALGORITHMS: dict[str, type[PopulationAlgorithm]] = {
    "pso": PSO,
}