#!/bin/sh
# Every BBOB configuration in the report: baseline GA, random search, hill climber, a one-at-a-time sensitivity sweep around the
# baseline (config.yaml: sigma 0.1, mutation prob 0.15, population 30, tournament 3, 2 elites) and an elitism ablation.
# Finished configurations are skipped, so it can be restarted. About 30-60 min on a laptop.
set -e
cd "$(dirname "$0")/.."   # rock_climber/, so the benchmarks package imports
b() { uv run python -m benchmarks.run_bbob "$@"; }
b --algo ga
b --algo random
b --algo hill
for s in 0.02 0.05 0.2; do b --algo ga --set mutation_sigma=$s --name ga_sigma$s; done
for p in 0.05 0.5; do b --algo ga --set mutation_prob=$p --name ga_mutprob$p; done
for n in 10 100; do b --algo ga --set population_size=$n --name ga_pop$n; done
for t in 2 5; do b --algo ga --set tournament_size=$t --name ga_tourn$t; done
b --algo ga --set elites=0 --name ga_no_elitism
b --summary
