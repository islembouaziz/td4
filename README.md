# TD4 - Algorithms and Metaheuristics

Python implementations covering three exercises from TD4:

1. Schema theorem for a canonical genetic algorithm
2. Particle Swarm Optimization (PSO)
3. Ant Colony Optimization (ACO) for the 0/1 knapsack problem

> This folder contains two ACO implementations: `exo4_aco_knapsack.py` is a concise
> version with the TD demonstration, while `sac_a_dos_aco.py` adds several
> benchmark instances, traces, greedy comparison, and plotting.

## Requirements

- Python 3.10 or newer
- Standard library only for the normal runs
- Optional: `matplotlib` for PSO and ACO plots

Install plotting support with:

```bash
python -m pip install matplotlib
```

## Files

| File | Description |
|---|---|
| `exo1_schemas.py` | Computes the schema theorem bounds and verifies them with Monte Carlo simulation. |
| `exo3_pso.py` | Maximizes `f(x) = -x^2 + 4x` with PSO on `[-5, 5]`. |
| `exo4_aco_knapsack.py` | Concise ACO implementation for a 10-object 0/1 knapsack instance. |
| `sac_a_dos_aco.py` | Full ACO demonstration with multiple instances, reference methods, traces, and plots. |

## Exercise 1 - Schema Theorem

Run:

```bash
python exo1_schemas.py
```

The program calculates:

- `m(H)`: number of individuals belonging to each schema
- `o(H)`: schema order
- `delta(H)`: defining length
- Average fitness of the schema and population
- The lower-bound factor predicted by the schema theorem
- An empirical estimate obtained over 100,000 simulated generations

The generated population and probabilities are predefined in `POPULATION`, `PC`, and `PM`.

## Exercise 3 - Particle Swarm Optimization

Run with the default settings:

```bash
python exo3_pso.py
```

Run a custom swarm and display convergence graphs:

```bash
python exo3_pso.py --n 40 --iterations 150 --graine 7 --plot
```

Available options:

| Option | Default | Purpose |
|---|---:|---|
| `--n` | `30` | Number of particles |
| `--iterations` | `100` | Maximum number of iterations |
| `--graine` | `2026` | Random seed |
| `--plot` | disabled | Show convergence and particle trajectory plots |

The objective is:

```text
maximize f(x) = -x^2 + 4x
optimum: x = 2, f(x) = 4
```

## Exercise 4 - 0/1 Knapsack with ACO

The concise implementation can be run with:

```bash
python exo4_aco_knapsack.py
```

Custom ACO settings:

```bash
python exo4_aco_knapsack.py --modele binaire --iterations 150 --runs 30
python exo4_aco_knapsack.py --modele objet --fourmis 20 --alpha 1.0 --beta 2.0 --rho 0.15
```

The full version supports predefined and random instances:

```bash
python sac_a_dos_aco.py --instance td --runs 30 --plot
python sac_a_dos_aco.py --instance petite --trace
python sac_a_dos_aco.py --instance piege
python sac_a_dos_aco.py --instance aleatoire --n 25 --iterations 200 --modele binaire
```

Available ACO options:

| Option | Default | Purpose |
|---|---:|---|
| `--instance` | `td` | Instance: `petite`, `piege`, `td`, or `aleatoire` |
| `--n` | `25` | Number of objects in an `aleatoire` instance |
| `--modele` | `objet` | Pheromone model: `objet` or `binaire` |
| `--iterations` | `100` | Maximum number of cycles |
| `--fourmis` | `n` | Number of ants per cycle |
| `--alpha` | `1.0` | Pheromone influence |
| `--beta` | `2.0` | Heuristic influence |
| `--rho` | `0.15` | Pheromone evaporation rate |
| `--graine` | `2026` | Random seed |
| `--runs` | `20` | Number of independent runs |
| `--trace` | disabled | Print one ant's construction step by step |
| `--plot` | disabled | Plot ACO convergence and pheromone values |

The knapsack formulation is:

```text
maximize  sum(Vi * xi)
subject to sum(pi * xi) <= C
xi in {0, 1}
```

ACO solutions are compared with:

- Greedy value-density selection
- Exact dynamic programming
- Exhaustive enumeration for small instances

## Project Structure

```text
td4/
├── exo1_schemas.py
├── exo3_pso.py
├── exo4_aco_knapsack.py
├── sac_a_dos_aco.py
└── README.md
```

## Running from the Folder

From PowerShell, on Windows:

```powershell
cd "C:\Users\Islem\Desktop\9raya_ma7nona\algo\td4"
python exo1_schemas.py
python exo3_pso.py --plot
python sac_a_dos_aco.py --instance td --runs 30 --plot
```
