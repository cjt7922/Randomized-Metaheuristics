# Randomized-Metaheuristics
Project for CSCI 667

## Directions to Run

1. Clone the repository
2. Install the requirements using `pip install -r requirements.txt`
3. To run the program, run `python -m src.main --path <path to config file> --animate`

| Flag | Description                     |
|------|---------------------------------------------------------------|
| --path | Path to the config file (e.g. `"src/config/pso/ackley.json"`                                                  |
| --animate | Whether to animate the optimization process. <br/>Only 2D problems supported. GIF output is saved to root directory. |


## File Directory Overview

```
src/
 |-- main.py ................. Program entry point.
 |-- optimizer.py ............ Includes the Optimizer class which executes the metaheuristic search framework.
 
 |-- util/   ..................... Utility functionality
      |-- display.py ............. Display formatting functions
      |-- metrics.py ............. Classes to record, calculate, and display run metrics.
      |-- experiment.py .......... Class to run combinations of hyperparameter configurations.
 
 |-- problem/ .................... Objective function/problem classes
      |-- __init__.py ............ Imports and loads all problems classes and registers them globally.
      |-- problem.py ............. Base class for all problems
      |-- ackley.py  ............. Example implementation of Ackley function
      |-- ...
 
 |-- algo/ ....................... Metaheuristic algoritm update functionality
      |-- __init__.py ............ Imports and loads all algorithm classes and registers them globally.
      |-- algorithm.py ........... Base class for all algorithms
      |-- pso.py ................. Example implementation of Particle Swarm Optimization
      |-- ...
 
 |-- config/ ...................... Configuration file reading and parsing
      |-- pso/ .................... Configuration files for Particle Swarm Optimization runs
           |-- experiment/ ........ Directory containing experiment configurations
                |-- ackley.json ... Example configuration file that runs Ackley experiments with PSO.
           |-- single/ ............ Directory containing single run configurations
                |-- ackley.json ... Example configuration file that runs a single Ackley run with PSO.
      |-- ...
      |-- config.py ............... Reads configuration files and initializes components.
 
```
