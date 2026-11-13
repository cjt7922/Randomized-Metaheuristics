class Optimizer:
    def __init__(self,
                 algorithm,
                 problem,
                 stopping_criteria,
                 metrics,
                 options: dict):
        self.algorithm = algorithm
        self.problem = problem
        self.stopping_criteria = stopping_criteria
        self.metrics = metrics
        self.population_size = options.get('population_size', 1)

        self.global_best = None
        self.generation = 1
        self.population = []

    def optimize(self, initial_population=None):
        if initial_population:
            if initial_population.shape[0] != self.population_size:
                raise ValueError(f"Initial population must have {self.population_size} individuals")
            self.population = initial_population
        else:
            self.population = self.problem.generate_initial_population(self.population_size)

        while not self.stopping_criteria.should_stop(self.global_best, self.generation):
            evaluated_population = self.problem.evaluate_population(self.population)

            if self.generation == 1:
                self.global_best = self.problem.get_global_best(evaluated_population)

            self.population = self.problem.bound_population(
                self.algorithm.update(self.global_best, self.population, evaluated_population)
            )
            self.global_best = self.problem.get_global_best(evaluated_population)
            self.generation += 1

            if self.generation % self.metrics.snapshot_interval == 0:
                self.metrics.snapshot(self.global_best, self.generation)

        return self.global_best


