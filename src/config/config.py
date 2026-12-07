import json

from numpy.random import Generator, default_rng

from ..algo import PopulationAlgorithm, ALGORITHMS
from ..problem import Problem, PROBLEMS
from ..optimizer import Optimizer


def dict_from_config(filename):
    with open(filename) as f:
        parsed = json.loads(f.read())
        f.close()
        return parsed


def init_from_config(filename):
    cfg = dict_from_config(filename)
    is_experiment = cfg.get("experiment", False)
    print("Experiment:", is_experiment)

    if is_experiment:
        print("Creating experiments...")
        return cfg
    
    print("Creating single run...")

    seed = cfg.get('seed', 500)
    rng = default_rng(seed)

    problem = create_problem(rng, cfg)
    algorithm = create_algo(rng, cfg, problem)

    # Create the optimizer. Most exceptions will be raised here.
    return Optimizer(
        algorithm,
        problem,
        cfg.get("optimization", {})
    )

def create_algo(rng: Generator, cfg: dict = {}, problem: Problem | None = None):
    if 'algorithm' not in cfg:
        raise ValueError("No algorithm specified in config")
    algo = cfg['algorithm']

    if 'type' not in cfg['algorithm']:
        raise ValueError("No algorithm type specified in config")

    algo_type = algo['type']
    algo_params = algo.get('params', {})

    algo_instance = empty_algorithm(algo_type, algo_params, rng)
    algo_instance.problem = problem
    return algo_instance

def create_problem(rng: Generator, cfg: dict = {}):
    if 'problem' not in cfg:
        raise ValueError("No problem specified in config")
    prob = cfg['problem']

    if 'type' not in cfg['problem']:
        raise ValueError("No problem type specified in config")

    prob_type = prob['type']
    prob_params = prob.get('params', {})

    prob_instance = empty_problem(prob_type, prob_params, rng)
    return prob_instance


# Functions for creating empty instances (used in experiments)
def empty_optimizer(_type: str | None, params: dict, _rng: Generator) -> Optimizer:
    return Optimizer(None, None, params)

def empty_algorithm(algo_type: str | None, params: dict, rng: Generator) -> PopulationAlgorithm:
    if algo_type is None:
        raise ValueError("No algorithm type specified in config")
    if algo_type not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm type '{algo_type}'. Available: {list(ALGORITHMS)}")
    return ALGORITHMS[algo_type](rng, params, None)

def empty_problem(prob_type: str | None, params: dict, rng: Generator) -> Problem:
    if prob_type is None:
        raise ValueError("No problem type specified in config")
    if prob_type not in PROBLEMS:
        raise KeyError(f"Unknown problem type '{prob_type}'. Available: {list(PROBLEMS)}")
    return PROBLEMS[prob_type](rng, params)
