from itertools import product
from typing import Callable

import numpy as np
from numpy.random import Generator

from ..algo import ALGORITHMS, PopulationAlgorithm
from ..optimizer import Optimizer
from ..problem import PROBLEMS, Problem
from .metrics import RunResult

TargetClass = PopulationAlgorithm | Problem | Optimizer
FactoryFunction = Callable[[str | None, dict, Generator], TargetClass]


class Experiment:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.seed = cfg.get("seed", 1)
        self.optimizers: list[Optimizer] = []
        self.problems: list[Problem] = []
        self.algorithms: list[PopulationAlgorithm] = []
        self.num_runs = cfg.get("num_runs", 1)

    def init_experiments(self) -> None:
        # Instances are built with a placeholder rng. Each run gets a freshly seeded one in run_experiments
        rng = np.random.default_rng(self.seed)

        self.optimizers = self._make_instances("optimization", create_optimizer, rng, has_params_section=False)
        self.algorithms = self._make_instances("algorithm", create_algorithm, rng)
        self.problems = self._make_instances("problem", create_problem, rng)

    def run_experiments(self) -> list[RunResult]:
        results = []
        combinations = list(product(self.optimizers, self.algorithms, self.problems))
        for i, (optimizer, algorithm, problem) in enumerate(combinations, start=1):
            rng = np.random.default_rng(self.seed)
            algorithm.rng = rng
            problem.rng = rng
            run_results = RunResult({
                "optimization": optimizer.params,
                "algorithm": {"type": self.cfg["algorithm"].get("type"), **algorithm.params},
                "problem": {"type": self.cfg["problem"].get("type"), **problem.params},
            }, id=i)
            print(f"Run {i}/{len(combinations)}: {optimizer.params} | {algorithm.params} | {problem.params}")

            populations = rng.uniform(
                low=problem.lower_bound,
                high=problem.upper_bound,
                size=(self.num_runs, optimizer.population_size, problem.dimensions)
            )

            for run in range(self.num_runs):
                optimizer.reset()
                optimizer.algorithm = algorithm
                optimizer.problem = problem
                run_results.results.append(optimizer.optimize(populations[run, :, :]))

            results.append(run_results)

        return results

    def _make_instances(self,
                        name: str,
                        factory: FactoryFunction,
                        rng: Generator,
                        has_params_section: bool = True) -> list:
        if name not in self.cfg:
            raise KeyError(f'{name} section not found in config file')
        settings = self.cfg[name]
        class_type = settings.get("type")

        # Shared parameters: algorithm/problem keep them under "params"; optimization keeps them at the top level
        if has_params_section:
            base = dict(settings.get("params", {}))
        else:
            base = {k: v for k, v in settings.items() if k != "type"}

        # Locate the test list (section level takes priority over params level)
        test = settings.get("test", base.get("test"))
        base.pop("test", None)

        if test is None:
            return [factory(class_type, base, rng)]

        if not isinstance(test, list) or len(test) == 0:
            raise ValueError(f'{name} test section must be a non-empty list')

        instances = []
        for option in test:
            if not isinstance(option, dict):
                raise ValueError(f'{name} test options must be dictionaries')
            instances.append(factory(class_type, base | option, rng))
        return instances


def create_optimizer(_type: str | None, params: dict, _rng: Generator) -> Optimizer:
    return Optimizer(None, None, params)


def create_algorithm(algo_type: str | None, params: dict, rng: Generator) -> PopulationAlgorithm:
    if algo_type is None:
        raise ValueError("No algorithm type specified in config")
    if algo_type not in ALGORITHMS:
        raise KeyError(f"Unknown algorithm type '{algo_type}'. Available: {list(ALGORITHMS)}")
    return ALGORITHMS[algo_type](rng, params)


def create_problem(prob_type: str | None, params: dict, rng: Generator) -> Problem:
    if prob_type is None:
        raise ValueError("No problem type specified in config")
    if prob_type not in PROBLEMS:
        raise KeyError(f"Unknown problem type '{prob_type}'. Available: {list(PROBLEMS)}")
    return PROBLEMS[prob_type](rng, params)
