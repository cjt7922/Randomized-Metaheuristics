import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from ..problem import Problem
from .display import format_block

class OptimizationResult:
    def __init__(self, global_best, fitness=None):
        self.global_best = global_best
        # Objective value of the global best solution
        self.fitness = fitness
        # Number of generations the run took
        self.generations = None
        # Snapshots taken during the run of the population
        self.snapshots: list[tuple[np.ndarray, float, int]] = []
        # The problem that was optimized
        self.problem: Problem | None = None

    def snapshot(self, population=None, fitness=None, generation=None):
        # Copy so later in-place updates to the population don't alter recorded history
        population = None if population is None else np.array(population, copy=True)
        fitness = None if fitness is None else np.array(fitness, copy=True)
        self.snapshots.append((population, fitness, generation))

    def animate_positions(self,
        title: str | None = None,
        heatmap: bool = True,
        step_size: int = 1,
        levels: int = 200,
        interval_ms: float = 100,
        repeat: bool = True,
        save_path: str | None = None
    ):
        if self.problem is None or self.problem.dimensions != 2:
            print("Animation is only supported for 2D problems")
            return None

        if len(self.snapshots) == 0:
            print("No snapshots to animate")
            return None

        lb, ub = self.problem.lower_bound, self.problem.upper_bound
        if lb is None or ub is None:
            print("Cannot animate without bounds")
            return None

        title = title or "Optimization"
        fig, ax = plt.subplots()
        ax.set_xlim(lb, ub)
        ax.set_ylim(lb, ub)
        ax.set_aspect('equal')
        ax.set_title(title)

        # Static heatmap of the objective landscape drawn underneath the particles
        if heatmap:
            x1 = np.linspace(lb, ub, (ub - lb) // step_size + 1)
            x2 = np.linspace(lb, ub, (ub - lb) // step_size + 1)
            x, y = np.meshgrid(x1, x2)
            fx = np.zeros_like(x)

            for i in range(fx.shape[0]):
                for j in range(fx.shape[1]):
                    point = np.array([[x1[i], x2[j]]])  # 1x2 row vector
                    fx[i, j] = self.problem.evaluate(point)[0]

            plt.contourf(x, y, fx, levels, cmap='viridis', levels=levels)

        population, best, _ = self.snapshots[0]
        particles = ax.scatter(
            population[:, 0], population[:, 1],
            s=15, c='white', edgecolors='black', linewidths=0.5, label='Population'
        )

        def update(i):
            population, best, generation = self.snapshots[i]
            new_title = f"{title} - Generation {generation}" if generation is not None else title
            ax.set_title(new_title)

            particles.set_offsets(population[:, :2])
            return particles, new_title

        animated = FuncAnimation(
            fig,
            update,
            frames=len(self.snapshots),
            interval=interval_ms,
            repeat=repeat
        )

        if save_path is not None:
            print(f"Saving animation to {save_path}")
            fps = max(1, round(1000 / interval_ms))
            writer = 'pillow' if save_path.endswith('.gif') else 'ffmpeg'
            animated.save(save_path, writer=writer, fps=fps)

        plt.show()
        return animated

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




