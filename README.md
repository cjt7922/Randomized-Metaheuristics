# Randomized-Metaheuristics
Project for CSCI 667


## File Directory Overview

```
src/
 |-- main.py ................. Program entry point to run
 |-- optimizer.py ............ Includes the Optimizer class which executes the metaheuristic search.
 |-- experiment.py ........... Will include functionality to run multiple runs for different configurations.
 
 |-- util/   ................. Utility functionality
      |-- display.py ......... Display formatting functions
      |-- metrics.py ......... Classes to record, calculate, and display metrics.
 
 |-- problem/ ................ Objective function/problem classes
      |-- __init__.py ........ Imports and loads all problems classes and registers them globally.
      |-- problem.py ......... Base class for all problems
      |-- ackley.py  ......... Example implementation of Ackley function
 
 |-- algo/ ................... Metaheuristic algoritm update functionality
      |-- __init__.py ........ Imports and loads all algorithm classes and registers them globally.
      |-- algorithm.py ....... Base class for all algorithms
      |-- pso.py ............. Example implementation of Particle Swarm Optimization
 
 |-- config/ ................. Configuration file reading and parsing
      |-- pso/ ............... Configuration files for Particle Swarm Optimization runs
      |-- config.py .......... Reads configuration files and initializes Optimizer instances.
 
```
