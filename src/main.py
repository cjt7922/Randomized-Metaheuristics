import argparse
import pathlib

from .config.config import init_from_config
from .util.experiment import Experiment
from .optimizer import Optimizer


def main():
    print("CWD: ", pathlib.Path.cwd(), "\n")

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="config.json", help="Path to the config file")
    parser.add_argument("--animate", action="store_true", help="Animate the optimization process")
    args = parser.parse_args()

    optimization: dict | Optimizer = init_from_config(args.path)
    if isinstance(optimization, Optimizer):
        print(optimization, '\n')
        result = optimization.optimize()
        print(str(result) + '\n')
        if args.animate:
            key = optimization.opt_key
            result.animate_positions(f"Optimization History", save_path=f"{key}_history.gif")

    elif isinstance(optimization, dict):
        experiment = Experiment(optimization)
        experiment.init_experiments()
        results = experiment.run_experiments()
        print(f"\nCompleted {len(results)} runs:")
        for result in results:
            print(str(result))
    else:
        raise TypeError(f"Invalid optimization config: {type(optimization)}")


if __name__ == "__main__":
    main()