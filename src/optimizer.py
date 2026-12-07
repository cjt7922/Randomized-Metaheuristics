import numpy as np

from .algo import PopulationAlgorithm
from .problem import Problem
from .util.display import format_block, format_repr, format_value
from .util.metrics import OptimizationResult


class Optimizer:
    def __init__(self,
                 algorithm: PopulationAlgorithm | None,
                 problem: Problem | None,
                 options: dict):
        # Defines the algorithm used to update the swarm
        self.algorithm = algorithm
        # Defines the problem looking to be optimized
        self.problem = problem

        # Number of agents searching the solution space
        self.population_size = options.get('population_size', 1)

        # Improvement threshold options. Used to detect global best plateaus
        self.improvement_threshold = options.get('improvement_threshold', 0.0001)
        self.max_failed_improvements = options.get('max_failed_improvements', 100)
        # Tracks the current number of failed improvements. Resets when improved global best is found
        self.current_failed_improvements = 0
        
        # Define an upper bound for generations/iterations
        self.max_generations = options.get('max_generations', 100)
        
        # Define the interval at which runtime metrics are recorded
        self.log_interval = options.get('log_interval', 10)
        # Number of generations to play before stopping animation
        self.max_animation_generation = options.get('max_animation_generation', 200)
        # Records runtime metrics
        self.result = OptimizationResult(None, self.log_interval, self.max_animation_generation)

        # The current global best solution (g_best)
        self.global_best = None
        # The local best solutions for each individual agent (p_best)
        self.personal_bests = None
        # Tracks the current generation count 
        self.generation = 1
        # The current positions of each agent
        self.population = None

    @property
    def opt_key(self):
        return f"{self.algorithm.abrv}_{self.problem.abrv}_{self.population_size}"

    def optimize(self, initial_population=None) -> OptimizationResult:
        # Either use a pre-generated population (for experimental runs) or generate a new one
        if initial_population is not None:
            if initial_population.shape[0] != self.population_size:
                raise ValueError(f"Initial population must have {self.population_size} individuals")
            self.population = initial_population
        else:
            self.population = self.problem.generate_initial_population(self.population_size)

        # Personal bests are initialized to the initial population at start
        self.personal_bests = self.population.copy()

        # Initialize any variables used by the algorithm
        self.algorithm.initialize(self.population)

        # Iterate until stopping criteria is met
        while not self.should_stop():
            # Evaluate the current population's fitness
            population_evaluations = self.problem.evaluate(self.population)
            if self.generation == 1:
                self.global_best = self.problem.get_global_best(self.population, population_evaluations)

            # Update the population (bounded problem boundaries) via the algorithm's update function
            self.population = self.problem.bound_population(
                self.algorithm.update(
                    self.global_best,
                    self.personal_bests,
                    self.population,
                    self.generation,
                    self.max_generations
                )
            )

            # Update the local best solutions for each individual agent
            self.personal_bests = self.problem.get_personal_bests(self.population, self.personal_bests)

            # Locate the best solution among the current best solutions
            candidate_best = self.problem.get_global_best(self.personal_bests, self.problem.evaluate(self.personal_bests))

            # Compare the new best solution to the current global best and determine if sufficient improvement was made
            self.global_best, improvement = self.problem.compare_best(candidate_best, self.global_best,
                                                          self.improvement_threshold)

            # Update the number of failed improvements
            if not improvement:
                self.current_failed_improvements += 1
            else:
                self.current_failed_improvements = 0

            # Update the generation count and record results at a defined interval
            self.generation += 1
            if self.generation % self.log_interval == 0:
                self.result.snapshot(self.population, self.global_best, self.generation)

        # Return the final global best solution when the loop ends
        self.result.global_best = self.global_best
        self.result.fitness = self.problem.evaluate(np.atleast_2d(self.result.global_best))[0]
        self.result.generations = self.generation
        self.result.problem = self.problem
        return self.result

    def should_stop(self):
        # Stop when max iterations or max failed improvements are reached
        return self.max_generations == self.generation or self.current_failed_improvements == self.max_failed_improvements


    def reset(self):
        self.global_best = None
        self.personal_bests = None
        self.generation = 1
        self.population = None
        self.current_failed_improvements = 0
        self.result = OptimizationResult(None)


    # Display stuff
    @property
    def params(self) -> dict:
        """The optimizer's tunable parameters, keyed by their config name."""
        return {
            'population_size': self.population_size,
            'improvement_threshold': self.improvement_threshold,
            'max_failed_improvements': self.max_failed_improvements,
            'max_generations': self.max_generations,
            'log_interval': self.log_interval
        }

    def describe(self) -> dict:
        """Labelled fields shown by `str()`."""
        fields = {
            'Population Size': self.population_size,
            'Improvement Threshold': format_value(self.improvement_threshold),
            'Max Failed Improvements': self.max_failed_improvements,
            'Max Generations': self.max_generations,
            'Log Interval': self.log_interval
        }
        return fields

    def __repr__(self) -> str:
        # Algorithm and problem are objects, not strings, so they go in unquoted
        return format_repr(type(self).__name__, {
            'algorithm': self.algorithm,
            'problem': self.problem,
            **self.params,
        })

    def __str__(self) -> str:
        """Full run configuration: optimizer settings, then the algorithm and problem."""
        rule = "=" * 50
        sections = [
            format_block(type(self).__name__, self.describe()),
            str(self.algorithm),
            str(self.problem),
        ]
        return "\n".join([rule, "\n\n".join(sections), rule])
    

