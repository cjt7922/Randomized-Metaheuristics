import json

from metrics import Metrics

# Importing the packages runs their __init__, which imports each module and fills the registries
import algo  # noqa: F401
import problem  # noqa: F401
from mh_registry import ALGORITHMS, PROBLEMS

from optimizer import Optimizer
from numpy.random import default_rng, Generator


def init_from_config(filename):
    with open(filename) as f:
        cfg = json.loads(f.read())

        seed = cfg.get('seed', 500)
        rng = default_rng(seed)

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

def create_metrics(cfg: dict):
    return Metrics(5)