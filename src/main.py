from optimizer import Optimizer
from algo.pso import PSO
from problem import Ackley
from metrics import Metrics
from numpy.random import default_rng

SEED = 1738

rng = default_rng(SEED)

algo_params = {
    'alpha': 1.5,
    'beta': 1.5,
    'inertia': 0.7,
    'vmax': 5
}
algorithm = PSO(rng, algo_params)

prob_params = {
    'dimensions': 2,
    'type': 'min'
}
problem = Ackley(rng, prob_params)

metrics = Metrics(5)

options = {
    "population_size": 50,
    "max_iterations": 1000,
    "improvement_threshold": 0.00005,
}
optimizer = Optimizer(algorithm, problem, metrics, options)
gbest = optimizer.optimize()
print(gbest)