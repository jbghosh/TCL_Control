# Comfort-Preserving Heat-Pump Fleet Flexibility: Exact QUBO Model Predictive Control and Quantum Optimization

This repository contains the complete implementation and experimental results for **exact penalty-free binary MPC of a heterogeneous residential heat-pump fleet**, with integration of classical (CPLEX, simulated annealing) and quantum-hybrid (D-Wave Leap) optimizers.

## Overview

The project demonstrates that:

1. **Exact QUBO reduction without penalties**: All linear thermal states in a heterogeneous fleet are eliminated analytically before optimization, yielding an unconstrained binary quadratic model (QUBO) with no dynamic constraints and no auxiliary variables.

2. **Structured interaction graph**: The quadratic matrix exhibits the rook-graph topology $K_{N_L} \square K_N$ with known sparsity, coupling dwelling-level thermal dynamics and time-indexed fleet-level power tracking.

3. **Real-world demonstration**: A 50-dwelling fleet driven by archetype-calibrated Irish thermal parameters, EirGrid grid data (demand, wind, SNSP), and Met Éireann ambient temperatures delivers quantified flexibility during high-renewable penetration events.

4. **Quantum-classical hybrid evaluation**: The frozen 600-binary-variable model is executed unchanged in 216 consecutive D-Wave Leap hybrid BQM solutions across three complete six-hour closed-loop trajectories, with full resource accounting.

## Key Results

- **Sustained high-SNSP event** (Feb 2, 2024, 16:00–22:00): 15.12 kWh upward flexibility delivered with 20.4% tracking RMSE reduction
- **Wind-ramp event** (Feb 20–21, 2024): 44.7% delivery fraction with 38.4% tracking improvement
- **Flexibility-comfort frontier**: As thermal comfort band widens from ±0.5°C to ±2°C, delivery rises to 93.9%
- **D-Wave hybrid performance**: Lowest realized closed-loop cost across all tested backends with sub-second decision latency

## Manuscript and Citation

**Publication**: Submitted to *Applied Energy* / *IEEE Transactions on Smart Grid* / *Energy and Buildings*

**Full title**: *Comfort-Preserving Heat-Pump Fleet Flexibility in a High-Renewable Power System: Exact Penalty-Free Binary MPC and Quantum-Classical Hybrid Optimization*

**Authors**: Kumar Ghosh, Biswajit Basu  
**Affiliations**: E.ON Digital Technology GmbH (Hannover), School of Engineering (Trinity College Dublin)

See `Draft/main_TCL.tex` for the full manuscript draft with theoretical derivations, proofs, and complete numerical results.

## Repository Structure

```
.
├── 01_prepare_ireland_data_PUBLICATION.ipynb     # Data ingestion & event selection
├── 02_publication_parameter_screening.ipynb       # Physical parameter sweep
├── 02B_publication_lambda_rho_retuning.ipynb      # Objective-weight calibration
├── 03_publication_final_closed_loop.ipynb         # CPLEX + SA closed-loop runs
├── 03B_publication_final_closed_loop_RETUNED.ipynb # Retuned closed-loop
├── 04_publication_common_instance_solver_benchmark.ipynb  # Identical-instance CPLEX/SA/QPU
├── 05_dwave_leap_hybrid_closed_loop.ipynb         # D-Wave Leap hybrid solver integration
├── 06_dwave_hybrid_manuscript_analysis_and_plots.ipynb    # Figure generation
│
├── hp_qubo_publication_core.py                    # Shared QUBO construction, solvers, metrics
├── hp_qubo_dwave_hybrid.py                        # D-Wave Leap-specific helpers
│
├── prepared_ireland_data/                         # Cached grid/weather data & event table
├── publication_screening/                         # Parameter sweep results
├── publication_final_results/                     # CPLEX + SA closed-loop outputs
├── publication_final_results_retuned/             # Retuned closed-loop outputs
├── publication_dwave_hybrid_results/              # D-Wave hybrid outputs (216 jobs)
├── publication_solver_benchmark/                  # Identical-instance solver comparison
│
├── manuscript_figures_pdf/                        # Exported PDF figures for manuscript
├── eirgrid_downloader_reference/                  # Historical EirGrid/Met Éireann data
│
├── PUBLICATION_RUN_README.md                      # Full publication workflow
├── PUBLICATION_RUN_GAMEPLAN.md                    # Scientific methodology & claims
├── RUN_THESE_ONLY.md                              # Minimal rerun for retuning only
├── requirements.txt                               # Python package list
└── README.md                                      # This file
```

## Notebook Execution Order

### Full Publication Run (First Time)

```bash
# 1. Data preparation: download/cache EirGrid & Met Éireann, select three events
jupyter notebook 01_prepare_ireland_data_PUBLICATION.ipynb

# 2. Fleet generation & physical parameter sweep on high-SNSP event
jupyter notebook 02_publication_parameter_screening.ipynb

# 3. Closed-loop control: thermostat baseline, CPLEX, classical SA
# Generates identical-instance BQM bank for solver benchmarking
jupyter notebook 03_publication_final_closed_loop.ipynb

# 4. Solver comparison: CPLEX from scratch, CPLEX with SA seed, SA on identical BQMs
jupyter notebook 04_publication_common_instance_solver_benchmark.ipynb

# 5. (Optional) D-Wave Leap hybrid integration — requires Leap account & API token
jupyter notebook 05_dwave_leap_hybrid_closed_loop.ipynb

# 6. Generate all manuscript PDF figures
jupyter notebook 06_dwave_hybrid_manuscript_analysis_and_plots.ipynb
```

### Minimal Rerun: Objective-Weight Retuning Only

See `RUN_THESE_ONLY.md` for rerunning only the parameter-tuning workflow without re-downloading data or re-running expensive CPLEX/SA baseline.

## Installation

### Prerequisites

- **Python 3.9+**
- **CPLEX** (via `docplex` + `cplex` packages) — Community Edition limited to 1000 binary variables
- **D-Wave Ocean SDK** (for simulated annealing and Leap integration)

### Step 1: Install Base Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Install CPLEX (Optional but Recommended)

```bash
# Install docplex
pip install docplex

# Install CPLEX itself (Community Edition or licensed)
# For Community Edition, see https://www.ibm.com/products/ilog-cplex-optimization-studio
python -c "import cplex; print('CPLEX installed successfully')"
```

### Step 3: Install D-Wave Ocean SDK (Optional, for Hybrid & SA)

```bash
pip install dwave-ocean-sdk
```

### Step 4: (Optional) D-Wave Leap Account Setup

To run the hybrid solver notebooks, configure your D-Wave Leap API token:

```bash
dwave config create --non-interactive --defaults
dwave config set token [YOUR_LEAP_API_TOKEN]
```

Get your token at https://cloud.dwavesys.com/leap/.

## Execution

Run notebooks from the repository root:

```bash
cd /path/to/Control_system_codes
jupyter notebook
```

Each notebook is self-contained and loads its input data from `prepared_ireland_data/` or preceding output directories. Check the notebook docstrings and markdown cells for per-cell documentation.

## Key Concepts

### Thermal Model

Each dwelling is modeled as a first-order RC equivalent thermal parameter (ETP) system:

$$\theta_i(t+1) = a_i \theta_i(t) + b_i u_i(t) + c_i \theta_{amb}(t)$$

where:
- $\theta_i$ = indoor temperature
- $u_i \in \{0, 1\}$ = binary compressor on/off
- $\theta_{amb}$ = ambient temperature
- $a_i, b_i, c_i$ depend on $R_i$ (thermal resistance), $C_i$ (thermal capacitance), $P_i^{th}$ (thermal capacity)

### Exact QUBO Formulation

Linear thermal state variables are eliminated analytically, yielding:

$$H = \mathbf{b}^T(\mathbf{Q}\otimes\mathbf{B}_1^T\mathbf{B}_1 + \lambda(\mathbf{p}\mathbf{p}^T)\otimes\mathbf{I}_N)\mathbf{b} + \mathbf{h}(t)^T\mathbf{b}$$

with:
- **Static quadratic matrix** $\mathbf{Q}$ (rook-graph topology, reusable across time steps)
- **Time-varying linear term** $\mathbf{h}(t)$ (recomputed at each step, $O(N_L N)$ cost)
- **No explicit constraints** (no penalties)
- **Exact to machine precision** (relative error < $7 \times 10^{-15}$)

### Flexibility Request Signal

High SNSP (system non-synchronous penetration) indicates high renewable generation:

$$P_{ref}(t) = P_{base}(t) + \alpha \cdot \sigma(t) \cdot (P_{max} - P_{base}(t))$$

where:
- $P_{base}$ = uncontrolled thermostat baseline
- $\sigma(t)$ = normalized stress (0 at 60% SNSP, 1 at 75% SNSP)
- $\alpha$ = flexibility activation fraction

## Output Directories

| Directory | Contents |
|-----------|----------|
| `prepared_ireland_data/` | Cached EirGrid demand/wind/SNSP, Met Éireann temperature, event windows CSV |
| `publication_screening/` | Parameter sweep results: served flexibility vs comfort vs cycling |
| `publication_final_results/` | CPLEX & SA closed-loop: state/action traces, per-step diagnostics, BQM bank |
| `publication_final_results_retuned/` | Same structure, with retuned objective weights |
| `publication_dwave_hybrid_results/` | D-Wave Leap hybrid results: 216 jobs × 3 events, per-step timings & problem IDs |
| `publication_solver_benchmark/` | Identical-instance solver comparison: SA vs CPLEX scratch vs CPLEX+SA seed |
| `manuscript_figures_pdf/` | PDF figures for manuscript: fig1–fig11, figS1–figS6 |

## Configuration

Edit `ModelConfig` in the notebooks to adjust:

- **Fleet size**: `N_L` (default 50 dwellings)
- **MPC horizon**: `N` (default 12 steps = 60 minutes)
- **Objective weights**: `Q` (comfort), `lam` (tracking), `rho_switch` (cycling)
- **Solver time limits**: `cplex_time_limit_s` (30 s), `sa_num_sweeps` (5000)
- **Data source**: `eirgrid_mode` ("api" or "repo_csv" fallback)

## Reproducibility

All runs are seeded and fully deterministic:
- `seed_fleet=42` — dwelling parameters
- `seed_test=2026` — equivalence test random cases
- `seed_sa=42` — Ocean SA sampler

Output SHAs are recorded in per-event manifests (e.g., `final_run_manifest.json`) for reproducibility audit.

## Troubleshooting

**Issue**: `PermissionError` when writing figures
- **Solution**: `chmod u+w manuscript_figures_pdf/`

**Issue**: EirGrid API timeouts (HTTP 503)
- **Solution**: Automatic retry with exponential backoff (max 8 retries, up to 120 s wait)
- Fallback: Set `eirgrid_mode="repo_csv"` to use cached CSV data (included)

**Issue**: CPLEX time limit insufficient for large fleet
- **Solution**: Increase `cplex_time_limit_s` (note: Community Edition limited to 1000 variables)

**Issue**: D-Wave Leap: "API token not found"
- **Solution**: Run `dwave config set token [YOUR_TOKEN]`

## Data Sources

- **EirGrid**: Public smart grid dashboard (https://www.smartgriddashboard.com/)
- **Met Éireann**: Dublin Airport hourly observations (https://clidata.met.ie/)
- **SEAI**: Irish residential archetype calibration (SEAI National Heat Study, 2022)

## License

[To be specified — check original repository]

## Contributing

Contributions, bug reports, and feature requests are welcome. Please open an issue or pull request.

## Authors

- **Kumar Ghosh** (E.ON Digital Technology GmbH, Trinity College Dublin)
- **Biswajit Basu** (Trinity College Dublin)

## Contact

For questions or collaboration inquiries, contact jb.ghosh@outlook.com or BASUB@tcd.ie
