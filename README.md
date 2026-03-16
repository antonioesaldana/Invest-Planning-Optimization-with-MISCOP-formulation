# Invest-Planning-Optimization-with-MISCOP-formulation

> **Current version: 1.4.0** — Python 3.12

Python code of the investment planning optimization in my doctoral thesis.  
Implements a **Mixed Integer Stochastic Combinatorial Optimization Problem (MISCOP)**
formulation for multi-period investment portfolio selection under uncertainty.

---

## Version history

| Version | Description |
|---------|-------------|
| 1.0.0 | Initial release — deterministic MILP baseline |
| 1.1.0 | Added stochastic scenarios and scenario-weighted NPV objective |
| 1.2.0 | Added multi-period planning horizon and technology capacity constraints |
| 1.3.0 | Introduced budget carryover between periods and complementarity cuts |
| **1.4.0** | CSV-based I/O, results export, and command-line interface *(current)* |

---

## Problem formulation

### Decision variables

| Symbol | Type | Description |
|--------|------|-------------|
| `x[i]` | Binary | 1 if project *i* is selected for investment |
| `y[i,s]` | Continuous [0,1] | Operational level of project *i* under scenario *s* |

### Objective

Maximise the **expected Net Present Value (NPV)** over all stochastic scenarios,
weighted by their probabilities:

```
max  Σ_s Σ_i  π_s · NPV(i,s) · y[i,s]
```

where `NPV(i,s)` is the discounted cash-flow of project *i* under scenario *s*
and `π_s` is the probability of scenario *s*.

### Constraints

1. **Budget** — total capital expenditure ≤ available budget  
2. **Minimum capacity** — selected portfolio must meet a minimum installed capacity (MW)  
3. **Linking** — `y[i,s] ≤ x[i]` (operate only selected projects)  
4. **Complementarity** — at most one project per technology group  
5. **Minimum portfolio size** — at least *k* projects must be selected  

---

## Repository structure

```
.
├── miscop_optimization.py   # Main MISCOP solver (v1.4.0)
├── requirements.txt         # Python dependencies
├── .python-version          # Pinned Python version (3.12)
├── data/
│   ├── projects.csv         # Investment project definitions
│   ├── scenarios.csv        # Stochastic scenario definitions
│   ├── parameters.csv       # Scalar model parameters
│   └── revenue_matrix.csv   # Per-project per-scenario annual revenue
└── results/                 # Generated output files (CSV)
    ├── decisions.csv
    ├── operational_results.csv
    └── summary.csv
```

---

## Installation

```bash
# Requires Python 3.12 (see .python-version)
pip install -r requirements.txt
```

---

## Usage

```bash
# Run with default data/ and results/ directories
python miscop_optimization.py

# Specify custom paths
python miscop_optimization.py --data-dir /path/to/data --results-dir /path/to/results

# Set solver time limit (seconds)
python miscop_optimization.py --time-limit 600

# Print version
python miscop_optimization.py --version
```

### Example output

```
MISCOP Investment Planning Optimisation — version 1.4.0
Python 3.12.3
Loading data from: data/
  Projects  : 10
  Scenarios : 4
  Parameters: {'discount_rate': 0.08, 'budget': 600000000.0, ...}

Building MISCOP model …
  Variables  : 50
  Constraints: 46

Solving (time limit 300s) …
  Solver status: Optimal

=== Solution Summary ===
  Expected NPV       : 69,616,807.15
  Total investment   : 570,000,000.00
  Projects selected  : 3
  Selected IDs       : ['P01', 'P08', 'P10']
Results written to: results/
```

---

## Input file format

### `data/projects.csv`

| Column | Type | Description |
|--------|------|-------------|
| `project_id` | string | Unique project identifier |
| `name` | string | Human-readable project name |
| `initial_cost` | float | Capital expenditure (currency units) |
| `lifetime_years` | int | Project lifetime for NPV calculation |
| `technology` | string | Technology group (used for complementarity constraint) |
| `capacity_mw` | float | Installed capacity in MW (optional) |

### `data/scenarios.csv`

| Column | Type | Description |
|--------|------|-------------|
| `scenario_id` | string | Unique scenario identifier |
| `probability` | float | Scenario probability (must sum to 1) |
| `demand_factor` | float | Demand multiplier relative to base case |
| `price_factor` | float | Price multiplier relative to base case |

### `data/parameters.csv`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `discount_rate` | 0.08 | Annual discount rate |
| `budget` | 600,000,000 | Total investment budget |
| `min_capacity_mw` | 300 | Minimum required installed capacity (MW) |
| `min_projects` | 3 | Minimum number of projects to select |

### `data/revenue_matrix.csv`

Columns: `project_id`, `scenario_id`, `annual_revenue`

---

## Output file format

| File | Description |
|------|-------------|
| `results/decisions.csv` | Binary selection decision per project |
| `results/operational_results.csv` | Operational level and NPV per (project, scenario) |
| `results/summary.csv` | Scalar KPIs: expected NPV, total investment, project count |

---

## Dependencies

| Package | Version |
|---------|---------|
| `pulp` | ≥ 2.7.0 |
| `pandas` | ≥ 2.0.0 |
| `numpy` | ≥ 1.25.0 |

The solver backend is CBC (included with PuLP) — no additional solver licence required.
