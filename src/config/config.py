import json

from numpy.random import Generator, default_rng

# Importing the packages runs their __init__, which imports each module and fills the registries
from ..algo import ALGORITHMS
from ..optimizer import Optimizer
from ..problem import PROBLEMS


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

    # Create the optimizer. Most exceptions will be raised here.
    return Optimizer(
        create_algo(cfg, rng),
        create_problem(cfg, rng),
        cfg.get("optimization", {})
    )

def create_algo(cfg: dict, rng: Generator):
    if 'algorithm' not in cfg:
        raise ValueError("No algorithm specified in config")
    algo = cfg['algorithm']

    if 'type' not in cfg['algorithm']:
        raise ValueError("No algorithm type specified in config")

    algo_type = algo['type']
    algo_params = algo.get('params', {})

    algo_class = ALGORITHMS[algo_type]
    return algo_class(rng, algo_params)

def create_problem(cfg: dict, rng: Generator):
    if 'problem' not in cfg:
        raise ValueError("No problem specified in config")
    prob = cfg['problem']

    if 'type' not in cfg['problem']:
        raise ValueError("No problem type specified in config")

    prob_type = prob['type']
    prob_params = prob.get('params', {})

    prob_class = PROBLEMS[prob_type]
    return prob_class(rng, prob_params)
