import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from ..problem import Problem
from .display import format_block

class OptimizationResult:
    def __init__(self, global_best,
                 log_interval: int = 10,
                 max_animation_generation: int = 100,
                 fitness=None):
        self.global_best = global_best
        # Objective value of the global best solution
        self.fitness = fitness
        # Number of generations the run took
        self.generations = None
        # Number of generations between logging
        self.log_interval = log_interval
        # Number of generations to play before stopping animation
        self.max_animation_generation = max_animation_generation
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
        interval_ms: float = 200,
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
            n_points = int((ub - lb) / step_size) + 1
            x1 = np.linspace(lb, ub, n_points)
            x2 = np.linspace(lb, ub, n_points)
            x, y = np.meshgrid(x1, x2)

            # Evaluate the whole grid at once; row k of `grid` is the point (x.flat[k], y.flat[k]),
            # so reshaping keeps fx aligned with the meshgrid (fx[i, j] = f(x[i, j], y[i, j]))
            grid = np.column_stack([x.ravel(), y.ravel()])
            fx = self.problem.evaluate(grid).reshape(x.shape)

            ax.contourf(x, y, fx, levels=levels, cmap='viridis')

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

        if self.generations < self.max_animation_generation:
            frames = len(self.snapshots)
        else:
            frames = self.max_animation_generation // self.log_interval


        animated = FuncAnimation(
            fig,
            update,
            frames=frames,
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

    def _calc_mean(self, metric: str) -> float | None:
        if not self.results:
            return None
        total = 0.0
        for result in self.results:
            total += getattr(result, metric)
        return total / len(self.results)

    def _calc_std(self, metric: str) -> float | None:
        if not self.results:
            return None
        mean = self._calc_mean(metric)
        if mean is None:
            return None
        total = 0.0
        for result in self.results:
            total += (getattr(result, metric) - mean) ** 2
        return (total / len(self.results)) ** 0.5

    def get_stats(self):
        return {
            "mean_f": self._calc_mean("fitness"),
            "std_f": self._calc_std("fitness"),
            "mean_g": self._calc_mean("generations"),
            "std_g": self._calc_std("generations"),
        }

    def __repr__(self) -> str:
        parts = []
        if self.config is not None:
            parts.append(f"config={self.config}")
        return f"RunResult({', '.join(parts)})"

    def __str__(self) -> str:
        return format_block(f"Run Result ({self.id})", self.get_stats() | self.config)




