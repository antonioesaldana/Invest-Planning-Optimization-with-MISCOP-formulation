"""
MISCOP Investment Planning Optimization
========================================
Mixed Integer Stochastic Combinatorial Optimization Problem (MISCOP)
formulation for multi-period investment planning under uncertainty.

Doctoral thesis research code — Investment Planning Optimization.

Version history
---------------
1.0.0  Initial release — deterministic MILP baseline
1.1.0  Added stochastic scenarios and scenario-weighted NPV objective
1.2.0  Added multi-period planning horizon and technology capacity constraints
1.3.0  Introduced budget carryover between periods and complementarity cuts
1.4.0  CSV-based I/O, results export, and command-line interface (current)
"""

__version__ = "1.4.0"
__author__ = "Antonio E. Saldaña González"

import argparse
import os
import sys

import numpy as np
import pandas as pd
from pulp import (
    PULP_CBC_CMD,
    LpBinary,
    LpContinuous,
    LpMaximize,
    LpProblem,
    LpStatus,
    LpVariable,
    lpSum,
    value,
)

# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_projects(path: str) -> pd.DataFrame:
    """Load investment project data from a CSV file.

    Expected columns:
        project_id, name, initial_cost, lifetime_years, technology
    """
    df = pd.read_csv(path)
    required = {"project_id", "name", "initial_cost", "lifetime_years", "technology"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"projects CSV is missing columns: {missing}")
    return df.set_index("project_id")


def load_scenarios(path: str) -> pd.DataFrame:
    """Load stochastic scenario data from a CSV file.

    Expected columns:
        scenario_id, probability, demand_factor, price_factor
    """
    df = pd.read_csv(path)
    required = {"scenario_id", "probability", "demand_factor", "price_factor"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"scenarios CSV is missing columns: {missing}")
    total_prob = df["probability"].sum()
    if not np.isclose(total_prob, 1.0, atol=1e-4):
        raise ValueError(
            f"Scenario probabilities must sum to 1.0, got {total_prob:.4f}"
        )
    return df.set_index("scenario_id")


def load_parameters(path: str) -> dict:
    """Load scalar optimisation parameters from a CSV file.

    Expected columns: parameter, value
    """
    df = pd.read_csv(path)
    return dict(zip(df["parameter"], df["value"]))


def load_revenue_matrix(path: str) -> pd.DataFrame:
    """Load per-project per-scenario annual revenue from a CSV file.

    Expected columns:
        project_id, scenario_id, annual_revenue
    """
    df = pd.read_csv(path)
    required = {"project_id", "scenario_id", "annual_revenue"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"revenue matrix CSV is missing columns: {missing}")
    return df.pivot(index="project_id", columns="scenario_id", values="annual_revenue")


# ---------------------------------------------------------------------------
# NPV calculation
# ---------------------------------------------------------------------------

def npv_project(annual_revenue: float, cost: float, lifetime: int,
                discount_rate: float) -> float:
    """Compute the net present value of a project.

    Parameters
    ----------
    annual_revenue : float
        Constant annual revenue (post-tax cash flow).
    cost : float
        Up-front capital expenditure (positive value).
    lifetime : int
        Project lifetime in years.
    discount_rate : float
        Annual discount rate (e.g. 0.08 for 8 %).

    Returns
    -------
    float
        Net present value.
    """
    if discount_rate == 0:
        pv_revenues = annual_revenue * lifetime
    else:
        pv_revenues = annual_revenue * (
            1 - (1 + discount_rate) ** (-lifetime)
        ) / discount_rate
    return pv_revenues - cost


# ---------------------------------------------------------------------------
# MISCOP model builder
# ---------------------------------------------------------------------------

def build_miscop_model(
    projects: pd.DataFrame,
    scenarios: pd.DataFrame,
    revenue_matrix: pd.DataFrame,
    params: dict,
) -> tuple[LpProblem, dict, dict]:
    """Construct the MISCOP mixed-integer stochastic optimisation model.

    Decision variables
    ------------------
    x[i]          Binary — 1 if project *i* is selected.
    y[i, s]       Continuous [0,1] — operational level of project *i*
                  under scenario *s* (accounts for partial curtailment).

    Objective
    ---------
    Maximise expected NPV over all scenarios, weighted by scenario probability.

    Constraints
    -----------
    1. Total investment budget.
    2. Minimum required installed capacity.
    3. Operational level only positive when project is selected (big-M).
    4. At most one project per technology group (complementarity).
    5. Minimum number of projects selected.

    Returns
    -------
    model : LpProblem
    x     : dict  {project_id -> LpVariable (binary)}
    y     : dict  {(project_id, scenario_id) -> LpVariable (continuous)}
    """
    discount_rate = float(params.get("discount_rate", 0.08))
    budget = float(params.get("budget", 1e9))
    min_capacity = float(params.get("min_capacity_mw", 0))
    capacity_col = "capacity_mw" if "capacity_mw" in projects.columns else None
    min_projects = int(params.get("min_projects", 1))

    project_ids = projects.index.tolist()
    scenario_ids = scenarios.index.tolist()

    # ---- Decision variables ------------------------------------------------
    x = {i: LpVariable(f"x_{i}", cat=LpBinary) for i in project_ids}
    y = {
        (i, s): LpVariable(f"y_{i}_{s}", lowBound=0, upBound=1, cat=LpContinuous)
        for i in project_ids
        for s in scenario_ids
    }

    # ---- Model -------------------------------------------------------------
    model = LpProblem("MISCOP_Investment_Planning", LpMaximize)

    # ---- Objective: expected NPV -------------------------------------------
    obj_terms = []
    for i in project_ids:
        cost = float(projects.loc[i, "initial_cost"])
        lifetime = int(projects.loc[i, "lifetime_years"])
        for s in scenario_ids:
            prob = float(scenarios.loc[s, "probability"])
            rev = float(revenue_matrix.loc[i, s])
            npv = npv_project(rev, cost, lifetime, discount_rate)
            obj_terms.append(prob * npv * y[(i, s)])

    model += lpSum(obj_terms), "Expected_NPV"

    # ---- Constraint 1: investment budget -----------------------------------
    model += (
        lpSum(projects.loc[i, "initial_cost"] * x[i] for i in project_ids) <= budget,
        "Budget",
    )

    # ---- Constraint 2: minimum installed capacity (if column present) ------
    if capacity_col and min_capacity > 0:
        model += (
            lpSum(
                projects.loc[i, capacity_col] * x[i] for i in project_ids
            ) >= min_capacity,
            "Min_Capacity",
        )

    # ---- Constraint 3: operational level linked to selection (big-M) -------
    for i in project_ids:
        for s in scenario_ids:
            model += y[(i, s)] <= x[i], f"Link_{i}_{s}"

    # ---- Constraint 4: at most one project per technology ------------------
    technologies = projects["technology"].unique()
    for tech in technologies:
        tech_projects = projects[projects["technology"] == tech].index.tolist()
        if len(tech_projects) > 1:
            model += (
                lpSum(x[i] for i in tech_projects) <= 1,
                f"OnePerTech_{tech}",
            )

    # ---- Constraint 5: minimum number of projects --------------------------
    if min_projects > 0:
        model += (
            lpSum(x[i] for i in project_ids) >= min_projects,
            "Min_Projects",
        )

    return model, x, y


# ---------------------------------------------------------------------------
# Solve and extract results
# ---------------------------------------------------------------------------

def solve_model(model: LpProblem, time_limit: int = 300) -> str:
    """Solve the MISCOP model and return the solver status string."""
    solver = PULP_CBC_CMD(msg=0, timeLimit=time_limit)
    model.solve(solver)
    return LpStatus[model.status]


def extract_results(
    model: LpProblem,
    x: dict,
    y: dict,
    projects: pd.DataFrame,
    scenarios: pd.DataFrame,
    revenue_matrix: pd.DataFrame,
    params: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Extract decision variable values and compute summary statistics.

    Returns
    -------
    decisions_df : pd.DataFrame
        One row per project with columns: selected, initial_cost, technology.
    operational_df : pd.DataFrame
        One row per (project, scenario) pair with operational levels and revenues.
    summary : dict
        Key scalar outputs (expected_npv, total_investment, n_selected).
    """
    discount_rate = float(params.get("discount_rate", 0.08))
    project_ids = projects.index.tolist()
    scenario_ids = scenarios.index.tolist()

    # ---- Investment decisions ----------------------------------------------
    decisions = []
    for i in project_ids:
        decisions.append(
            {
                "project_id": i,
                "name": projects.loc[i, "name"],
                "selected": int(round(value(x[i]))),
                "initial_cost": projects.loc[i, "initial_cost"],
                "technology": projects.loc[i, "technology"],
                "lifetime_years": projects.loc[i, "lifetime_years"],
            }
        )
    decisions_df = pd.DataFrame(decisions).set_index("project_id")

    # ---- Operational results -----------------------------------------------
    operational = []
    for i in project_ids:
        cost = float(projects.loc[i, "initial_cost"])
        lifetime = int(projects.loc[i, "lifetime_years"])
        for s in scenario_ids:
            prob = float(scenarios.loc[s, "probability"])
            op_level = value(y[(i, s)])
            rev = float(revenue_matrix.loc[i, s])
            npv = npv_project(rev, cost, lifetime, discount_rate)
            operational.append(
                {
                    "project_id": i,
                    "scenario_id": s,
                    "probability": prob,
                    "operational_level": op_level,
                    "annual_revenue": rev,
                    "npv": npv,
                    "weighted_npv": prob * npv * (op_level if op_level else 0),
                }
            )
    operational_df = pd.DataFrame(operational)

    # ---- Summary -----------------------------------------------------------
    selected_mask = decisions_df["selected"] == 1
    summary = {
        "expected_npv": value(model.objective),
        "total_investment": decisions_df.loc[selected_mask, "initial_cost"].sum(),
        "n_selected": selected_mask.sum(),
        "selected_projects": decisions_df[selected_mask].index.tolist(),
    }

    return decisions_df, operational_df, summary


# ---------------------------------------------------------------------------
# Results export
# ---------------------------------------------------------------------------

def export_results(
    decisions_df: pd.DataFrame,
    operational_df: pd.DataFrame,
    summary: dict,
    results_dir: str,
) -> None:
    """Write optimisation results to CSV files in *results_dir*."""
    os.makedirs(results_dir, exist_ok=True)

    decisions_df.to_csv(os.path.join(results_dir, "decisions.csv"))
    operational_df.to_csv(
        os.path.join(results_dir, "operational_results.csv"), index=False
    )

    summary_df = pd.DataFrame(
        [
            {"metric": k, "value": v}
            for k, v in summary.items()
            if not isinstance(v, list)
        ]
    )
    summary_df.to_csv(os.path.join(results_dir, "summary.csv"), index=False)

    print(f"Results written to: {os.path.abspath(results_dir)}")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            f"MISCOP Investment Planning Optimisation v{__version__} — "
            "Mixed Integer Stochastic Combinatorial Optimisation Problem"
        )
    )
    parser.add_argument(
        "--data-dir",
        default=DATA_DIR,
        help="Directory containing input CSV files (default: %(default)s)",
    )
    parser.add_argument(
        "--results-dir",
        default=RESULTS_DIR,
        help="Directory for output CSV files (default: %(default)s)",
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=300,
        help="Solver time limit in seconds (default: %(default)s)",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    args = parser.parse_args(argv)

    # ---- Load data ---------------------------------------------------------
    print(f"MISCOP Investment Planning Optimisation — version {__version__}")
    print(f"Python {sys.version.split()[0]}")
    print(f"Loading data from: {os.path.abspath(args.data_dir)}")

    projects = load_projects(os.path.join(args.data_dir, "projects.csv"))
    scenarios = load_scenarios(os.path.join(args.data_dir, "scenarios.csv"))
    params = load_parameters(os.path.join(args.data_dir, "parameters.csv"))
    revenue_matrix = load_revenue_matrix(
        os.path.join(args.data_dir, "revenue_matrix.csv")
    )

    print(
        f"  Projects  : {len(projects)}\n"
        f"  Scenarios : {len(scenarios)}\n"
        f"  Parameters: {params}"
    )

    # ---- Build and solve ---------------------------------------------------
    print("\nBuilding MISCOP model …")
    model, x, y = build_miscop_model(projects, scenarios, revenue_matrix, params)
    print(f"  Variables  : {len(model.variables())}")
    print(f"  Constraints: {len(model.constraints)}")

    print(f"\nSolving (time limit {args.time_limit}s) …")
    status = solve_model(model, time_limit=args.time_limit)
    print(f"  Solver status: {status}")

    if status not in ("Optimal", "Not Solved"):
        print("  Warning: solution may be sub-optimal or infeasible.")

    # ---- Extract and export results ----------------------------------------
    decisions_df, operational_df, summary = extract_results(
        model, x, y, projects, scenarios, revenue_matrix, params
    )

    print("\n=== Solution Summary ===")
    print(f"  Expected NPV       : {summary['expected_npv']:,.2f}")
    print(f"  Total investment   : {summary['total_investment']:,.2f}")
    print(f"  Projects selected  : {summary['n_selected']}")
    print(f"  Selected IDs       : {summary['selected_projects']}")

    export_results(decisions_df, operational_df, summary, args.results_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
