from algo.algorithm import PopulationAlgorithm
from metrics import Metrics
from problem import Problem

class Optimizer:
    def __init__(self,
                 algorithm: PopulationAlgorithm,
                 problem: Problem,
                 metrics: Metrics,
                 options: dict):
        # Defines the algorithm used to update the swarm
        self.algorithm = algorithm
        # Defines the problem looking to be optimized
        self.problem = problem
        # Records runtime metrics
        self.metrics = metrics

        # Number of agents searching the solution space
        self.population_size = options.get('population_size', 1)

        # Improvement threshold options. Used to detect global best plateaus
        self.improvement_threshold = options.get('improvement_threshold', 0.0001)
        self.max_failed_improvements = options.get('max_failed_improvements', 100)
        # Tracks the current number of failed improvements. Resets when improved global best is found
        self.current_failed_improvements = 0
        
        # Define an upper bound for generations/iterations
        self.max_iterations = options.get('max_iterations', 100)
        
        # Define the interval at which runtime metrics are recorded
        self.log_interval = options.get('log_interval', 10)

        # The current global best solution (g_best)
        self.global_best = None
        # The local best solutions for each individual agent (p_best)
        self.personal_bests = None
        # Tracks the current generation count 
        self.generation = 1
        # The current positions of each agent
        self.population = None



    def optimize(self, initial_population=None):
        # Either use a pre-generated population (for experimental runs) or generate a new one
        if initial_population:
            if initial_population.shape[0] != self.population_size:
                raise ValueError(f"Initial population must have {self.population_size} individuals")
            self.population = initial_population
        else:
            self.population = self.problem.generate_initial_population(self.population_size)

        self.personal_bests = self.population

        self.algorithm.initialize(self.population)

        # Iterate until stopping criteria is met
        while not self.should_stop():
            population_evaluations = self.problem.evaluate(self.population)
            if self.generation == 1:
                self.global_best = self.problem.get_global_best(self.population, population_evaluations)

            self.population = self.problem.bound_population(
                self.algorithm.update(self.global_best, self.personal_bests, self.population, population_evaluations)
            )

            self.personal_bests = self.problem.get_personal_bests(self.population, self.personal_bests)
            candidate_best = self.problem.get_global_best(self.personal_bests, self.problem.evaluate(self.personal_bests))
            self.global_best, improvement = self.problem.compare_best(candidate_best, self.global_best,
                                                                      self.improvement_threshold)
            if not improvement:
                self.current_failed_improvements += 1
            else:
                self.current_failed_improvements = 0

            self.generation += 1

            if self.generation % self.metrics.snapshot_interval == 0:
                self.metrics.snapshot()

        return self.global_best


    def should_stop(self):
        return self.max_iterations == self.generation or self.current_failed_improvements == self.max_failed_improvements
