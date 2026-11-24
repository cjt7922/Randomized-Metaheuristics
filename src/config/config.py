import json

from util.metrics import Metrics

# Importing the packages runs their __init__, which imports each module and fills the registries
import algo as a
import problem as p

from optimizer import Optimizer
from numpy.random import default_rng, Generator


def init_from_config(filename):
    """Create an `Optimizer` instance from a JSON configuration file."""
    with open(filename) as f:
        cfg = json.loads(f.read())

        # Set up the random number generator with a seed
        seed = cfg.get('seed', 500)
        rng = default_rng(seed)

        # Create the optimizer. Most exceptions will be raised here.
        return Optimizer(
            create_algo(cfg, rng),
            create_problem(cfg, rng),
            create_metrics(cfg),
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

    algo_class = a.ALGORITHMS[algo_type]
    return algo_class(rng, algo_params)

def create_problem(cfg: dict, rng: Generator):
    if 'problem' not in cfg:
        raise ValueError("No problem specified in config")
    prob = cfg['problem']

    if 'type' not in cfg['problem']:
        raise ValueError("No problem type specified in config")

    prob_type = prob['type']
    prob_params = prob.get('params', {})

    prob_class = p.PROBLEMS[prob_type]
    return prob_class(rng, prob_params)

def create_metrics(cfg: dict):
    return Metrics(5)