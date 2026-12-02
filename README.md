# Quantum-hybrid control of a heat-pump fleet in closed loop

Code, data and archived results for the paper

> **Comfort-Preserving Grid Flexibility from Residential Heat-Pump Fleets: Exact Binary Model Predictive Control with a Quantum-Hybrid Solver in the Loop**
> Kumar Ghosh (E.ON Digital Technology GmbH; Trinity College Dublin) and Biswajit Basu (Trinity College Dublin)

## What this repository shows

1. **Exact, penalty-free binary MPC.** The thermal states of a heterogeneous heat-pump fleet are eliminated in closed form. Model predictive control becomes a binary quadratic model in the on/off compressor decisions alone: no constraints, no penalty terms, no auxiliary variables.
2. **Proven structure.** The interaction graph is exactly the rook graph `K_{N_L} □ K_N` and the quadratic form is positive definite. For 50 homes and a 12-step horizon: 600 binaries, 18,000 edges, logical degree 60. Only the linear field changes online, at `O(N_L N)` cost.
3. **Real Irish grid data.** EirGrid demand, wind and SNSP plus Met Éireann temperature (February 2024) drive 50 archetype-calibrated homes.
4. **Quantum-hybrid solver in the loop.** The frozen model ran in 216 consecutive D-Wave Leap hybrid solves, one per five-minute step of three six-hour events.

## Headline results (all reproducible from the archive)

| Result | Value |
|---|---|
| Served upward flexibility, sustained high-SNSP event (D-Wave hybrid) | 15.12 kWh, zero comfort-band violations |
| Tracking-error reduction vs thermostats (high SNSP / wind ramp) | 20.4 % / 38.4 % |
| Realized-cost reduction vs 30-s CPLEX (three events) | 27.2 %, 46.5 %, 36.4 % |
| Realized-cost reduction vs high-effort simulated annealing | 1.00 %, 1.64 %, 0.16 % |
| Hybrid run time per decision | 29.993 s (std 0.004 s); client wall time 37.07 s |
| QPU access per decision | 1.019 s on average (3.40 % of run time) |
| Objective identity, condensed vs direct simulation | relative error ≤ 5.8e-15 |
| Physical flexibility ceiling (±1 °C, 6 h, 50 homes) | 84.63 kWh_el |
| Scale to Ireland's 2030 target (400,000 heat pumps) | about 18 MW sustained upward flexibility |

## Authoritative workflow

Run from the repository root. Each step reads the outputs of the previous one.

| Step | Notebook / script | Output folder | Needs |
|---|---|---|---|
| 1 | `01_prepare_ireland_data_PUBLICATION.ipynb` | `prepared_ireland_data/` | internet, or the cached raw data already included |
| 2 | `02B_publication_lambda_rho_retuning.ipynb` | `publication_retuning/` | Ocean SA |
| 3 | `03B_publication_final_closed_loop_RETUNED.ipynb` | `publication_final_results_retuned/` | CPLEX, Ocean SA |
| 4 | `05_dwave_leap_hybrid_closed_loop.ipynb` | `publication_dwave_hybrid_results/` | D-Wave Leap account (216 jobs, 108 min of hybrid run time) |
| 5 | `06_dwave_hybrid_manuscript_analysis_and_plots.ipynb` | analysis tables (also writes the figures of the earlier draft) | archive only |
| 6 | **`07_manuscript_figures.ipynb`** or `python make_manuscript_figures.py --root .` | `manuscript_figures_pdf/` | archive only |

Step 6 rebuilds **every manuscript figure, the graphical abstract and every derived number** (`manuscript_figures_pdf/manuscript_numbers.json`) from the archived results. It calls no solver. Steps 1 to 5 are already executed and their outputs are included, so the paper can be checked without any solver licence or D-Wave account.

### Final configuration

`N_L = 50`, `N = 12`, `Δt = 5 min`, `Q = 1e4`, `λ = 250`, `ρ = 6250`, `α = 0.10`, fleet seed 42.
CPLEX: 30-s limit, 1 % requested gap. SA: 1000 reads × 5000 sweeps. D-Wave: `LeapHybridSampler`, `time_limit = 30`, solver `hybrid_binary_quadratic_model_version2p` v2.4.

### First (pilot) publication chain

Notebooks `02_publication_parameter_screening`, `03_publication_final_closed_loop` and `04_publication_common_instance_solver_benchmark`, with outputs in `publication_screening/`, `publication_final_results/` and `publication_solver_benchmark/`, form the first chain with request fraction α = 0.25. They are kept for provenance. The paper uses the retuned chain above. See `docs/PILOT_PUBLICATION_RUN.md`.

## Repository layout

```
.
├── hp_qubo_publication_core.py        exact QUBO construction, fleet, baseline, CPLEX/SA solvers, metrics
├── hp_qubo_dwave_hybrid.py            Leap hybrid solver path, per-step metadata, checkpoint/resume
├── make_manuscript_figures.py         all manuscript figures and derived numbers from the archive
├── 01_ ... 07_*.ipynb                 workflow notebooks (see table above)
├── prepared_ireland_data/             processed 5-min data, event windows, raw cache, manifest with SHA-256
├── publication_retuning/              weight and request study (stages A and B)
├── publication_final_results_retuned/ thermostat, CPLEX and SA closed loops for the three events
├── publication_dwave_hybrid_results/  216-job hybrid campaign: plans, states, checkpoints, raw SampleSet.info
├── manuscript_figures_pdf/            figures and numbers used in the manuscript
├── eirgrid_downloader_reference/      reference EirGrid downloader
├── docs/                              run notes for the hybrid campaign and the pilot chain
└── legacy/                            figure exporters of earlier drafts
```

## Installation

```bash
pip install -r requirements.txt
```

* Python 3.9 or newer.
* CPLEX through `docplex` and `cplex` (only for notebook 03B). The 600-variable model fits the Community Edition limit of 1000 variables.
* `dwave-ocean-sdk` for simulated annealing and the Leap hybrid solver. A Leap API token is needed only for notebook 05:

```bash
dwave config create
```

## Reproducibility

* Fleet seed 42, equivalence-test seed 2026, SA seed 42 plus the MPC step index.
* SHA-256 hashes of the processed data, event windows and fleet parameters are stored in `prepared_ireland_data/data_manifest.json` and `publication_final_results_retuned/final_run_manifest.json`.
* Every hybrid job stores its problem identifier, solver identity, requested and minimum time limits, full 600-bit plan, applied action, resulting thermal state and raw `SampleSet.info`.
* Hybrid timing fields (`run_time`, `charge_time`, `qpu_access_time`) are in microseconds at the top level of `SampleSet.info`. The flattened timing columns in the archived step-diagnostic CSV files are empty; notebooks 06 and 07 recover the values from `sampleset_info_json`. `hp_qubo_dwave_hybrid.py` now reads them correctly for future runs.

## Interpretation notes

* The SNSP-derived signal is a modelled upward flexibility request, not measured curtailment or dispatch-down.
* Closed-loop trajectories compare controllers. Strict solver-quality comparison uses the identical `t = 0` model of each event.
* `realized_cost_total` is the non-overlapping closed-loop cost. `sum_horizon_objective` is a diagnostic only.
* The D-Wave result is a quantum-classical hybrid-service result. Direct QPU execution would need minor embedding of a degree-60 logical graph.

## Data sources

* EirGrid Smart Grid Dashboard: system demand, wind generation, SNSP.
* Met Éireann: Dublin Airport hourly observations (station 532).
* SEAI National Heat Study (2022): archetype motivation for the fleet.

## Contact

Kumar Ghosh (jb.ghosh@outlook.com), Biswajit Basu (BASUB@tcd.ie)
