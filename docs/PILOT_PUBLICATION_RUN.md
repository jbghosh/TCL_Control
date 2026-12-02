> **Note.** This file documents the first publication chain (notebooks 01 → 02 → 03 → 04, request fraction alpha = 0.25). The final results use the retuned chain 01 → 02B → 03B → 05 → 07 described in the main README.

# Corrected publication-run workflow

This repository preserves the original pilot notebooks/results and adds a corrected publication workflow. The old `ireland_qubo_results/` directory should be treated as **pilot output only**.

## Run order

1. **`01_prepare_ireland_data_PUBLICATION.ipynb`**
   - Uses the archived EirGrid/Met Éireann pipeline.
   - Fixes the reverse-rolling event-index bug with explicit forward-window statistics.
   - Selects a sustained high-SNSP event, a largest positive 3-hour wind-ramp context, and a neutral control window.
   - Rewrites `prepared_ireland_data/event_windows.csv` and its manifest.

2. **`02_publication_parameter_screening.ipynb`**
   - Generates a design-sized heterogeneous heat-pump fleet.
   - Screens `(alpha_flex, rho_switch)` with reduced-cost Ocean SA.
   - Maps served-flexibility/comfort/cycling trade-offs.
   - Saves every case incrementally to `publication_screening/screening_results.csv` and writes a transparent recommendation.

3. **`03_publication_final_closed_loop.ipynb`**
   - Loads the screened parameter pair (or explicit manual fallback).
   - Runs thermostat baseline, CPLEX, and publication-quality SA on the corrected events.
   - Reports **realized closed-loop cost** separately from the overlapping MPC horizon objective.
   - Exports CPLEX status, best bound, and MIP gap at every step.
   - Exports a baseline-derived bank of identical high-SNSP BQMs for solver benchmarking.

4. **`04_publication_common_instance_solver_benchmark.ipynb`**
   - Solves exactly the same frozen BQMs with SA, CPLEX from scratch, and CPLEX seeded by the SA bit string.
   - Restores the dropped QUBO constant before comparing CPLEX lower bounds.
   - Reports a certified bound on the SA solution gap without treating a time-limited CPLEX incumbent as an exact optimum.

## Shared implementation

`hp_qubo_publication_core.py` contains the exact QUBO construction, design-sized fleet generation, thermostat baseline, direct/BQM equivalence checks, solvers, realized-cost accounting, and common-instance export.

The exact logical structure is retained. For the main `N_L=50, N=12` configuration:

- binary variables: `600`
- explicit constraints: `0`
- unique quadratic edges: `18,000`
- logical degree: `60`

The switching penalty only modifies already-present temporal edges, so it does not add a new edge class.

## Corrected event table from the archived February 2024 data

The corrected data-preparation notebook has already been executed once in this package. It selects:

- `high_snsp`: 2024-02-02 16:00 to 22:00, mean SNSP 74.451%, minimum 73.313%, all 72 five-minute samples >= 70%.
- `wind_ramp`: 2024-02-20 22:00 to 2024-02-21 04:00, containing a +1572 MW 3-hour wind ramp.
- `neutral_control`: 2024-02-18 15:45 to 21:45, mean SNSP 54.993%, no sample >= 70%.

## Interpretation guardrails

- High SNSP produces an **upward heat-pump flexibility request**.
- `flex_request` is not labelled measured curtailment/dispatch-down energy.
- Closed-loop CPLEX versus SA trajectories are controller comparisons because their states diverge after the first action.
- Solver-quality claims must use notebook 04, where the BQM instances are identical.
- `sum_horizon_objective` is a diagnostic; `realized_cost_total` is the non-overlapping closed-loop cost.

## Environment

Install the packages in `requirements.txt`. CPLEX must be available through `docplex` + `cplex`; Ocean SA requires `dwave-ocean-sdk`.
