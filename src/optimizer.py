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

        # Personal bests are initialized to the initial population at start
        self.personal_bests = self.population

        # Initialize any variables used by the algorithm
        self.algorithm.initialize(self.population)

        # Iterate until stopping criteria is met
        while not self.should_stop():
            # Evaluate the current population's fitness
            population_evaluations = self.problem.evaluate(self.population)
            if self.generation == 1:
                self.global_best = self.problem.get_global_best(self.population, population_evaluations)

            # Update the population (bounded within problem) via the algorithm's update function
            # TODO: The parameters of "update" might change to a more standardized version
            self.population = self.problem.bound_population(
                self.algorithm.update(self.global_best, self.personal_bests, self.population, population_evaluations)
            )

            # Update the local best solutions for each individual agent
            self.personal_bests = self.problem.get_personal_bests(self.population, self.personal_bests)

            # Locate the best solution among the current best solutions
            candidate_best = self.problem.get_global_best(self.personal_bests, self.problem.evaluate(self.personal_bests))

            # Compare the new best solution to the current global best, and determine if sufficient improvement was made
            self.global_best, improvement = self.problem.compare_best(candidate_best, self.global_best,
                                                          self.improvement_threshold)

            # Update the number of failed improvements
            if not improvement:
                self.current_failed_improvements += 1
            else:
                self.current_failed_improvements = 0

            # Update the generation count and record metrics at a defined interval
            self.generation += 1
            if self.generation % self.metrics.snapshot_interval == 0:
                self.metrics.snapshot()

        # Return the final global best solution when the loop ends
        return self.global_best


    def should_stop(self):
        # Stop when max iterations or max failed improvements are reached
        return self.max_iterations == self.generation or self.current_failed_improvements == self.max_failed_improvements
