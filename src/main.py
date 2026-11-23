import argparse
import pathlib

from optimizer import Optimizer
from config.config import init_from_config


def main():
    print("CWD: ", pathlib.Path.cwd(), "\n")

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="config.json", help="Path to the config file")
    args = parser.parse_args()

    optimizer: Optimizer = init_from_config(args.path)
    print(optimizer, '\n')

    g_best = optimizer.optimize()
    print(f"Best global solution found:\n {g_best}")


if __name__ == "__main__":
    main()