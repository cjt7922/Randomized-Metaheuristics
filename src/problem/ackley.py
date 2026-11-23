from problem.problem import Problem
from numpy.random import Generator
import numpy as np

from mh_registry import register_problem


@register_problem("ackley")
class Ackley(Problem):
    display_name = "Ackley Function"

    def __init__(self, rng: Generator, options: dict, objective=None):
        def func(x: np.ndarray):
            return -20 * np.exp(-0.2 * np.sqrt((x ** 2).mean(axis=1))) - np.exp(np.cos(2 * np.pi * x).mean(axis=1)) + np.e + 20

        if "dimensions" not in options:
            raise ValueError("Ackley requires 'dims' to be defined")

        true_best = {'true_best': np.zeros((1, options.get('dimensions')))}
        super().__init__(rng, options | true_best, func)
