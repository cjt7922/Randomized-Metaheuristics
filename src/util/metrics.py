from .display import format_block

class OptimizationResult:
    def __init__(self, global_best, fitness=None):
        self.global_best = global_best
        # Objective value of the global best solution
        self.fitness = fitness
        # Number of generations the run took
        self.generations = None


    def snapshot(self):
        # print(self.global_best)
        pass

    def describe(self) -> dict:
        return {
            "best": self.global_best,
            "fitness": self.fitness,
            "generations": self.generations,
        }

    def __repr__(self) -> str:
        parts = [f"best={self.global_best}"]
        if self.fitness is not None:
            parts.append(f"fitness={self.fitness:.6g}")
        if self.generations is not None:
            parts.append(f"generations={self.generations}")
        return f"Result({', '.join(parts)})"

    def __str__(self) -> str:
        return format_block("Result", self.describe(), precision=None)

class RunResult:
    def __init__(self, config: dict | None = None, id: int | None = None):
        self.results: list[OptimizationResult] = []
        # The optimizer/algorithm/problem parameters that produced this result (set by experiments)
        self.config = config
        self.id = id

    def _get_mean(self) -> float | None:
        if not self.results:
            return None
        total = 0
        for result in self.results:
            total += result.fitness
        return total / len(self.results)

    def _get_std(self) -> float | None:
        if not self.results:
            return None
        mean = self._get_mean()
        if mean is None:
            return None
        total = 0
        for result in self.results:
            total += (result.fitness - mean) ** 2
        return (total / len(self.results)) ** 0.5

    def get_stats(self):
        return {
            "mean": self._get_mean(),
            "std": self._get_std(),
        }

    def __repr__(self) -> str:
        parts = []
        if self.config is not None:
            parts.append(f"config={self.config}")
        return f"RunResult({', '.join(parts)})"

    def __str__(self) -> str:
        return format_block(f"Run Result ({self.id})", self.get_stats() | self.config)




