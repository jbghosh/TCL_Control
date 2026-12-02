> **Historical note.** These notes describe an earlier manuscript package. The manuscript files they list are not part of this repository. Current figures and numbers come from `make_manuscript_figures.py` / `07_manuscript_figures.ipynb`.

# Final D-Wave-integrated manuscript package

This package uses the user's latest polished manuscript as the basepoint and integrates the completed D-Wave Leap hybrid BQM campaign.

## Main files
- `main_TCL_final.tex`: canonical revised LaTeX manuscript.
- `ref_tcl_final.bib`: updated bibliography including D-Wave hybrid/timing documentation.
- `main_TCL_DWave_final.pdf`: compiled preview with bibliography and all PDF figures.
- `06_dwave_hybrid_manuscript_analysis_and_plots.ipynb`: reproducible analysis/plot notebook. It reads archived results only and submits no new D-Wave jobs.
- `06_dwave_hybrid_manuscript_analysis_and_plots_EXECUTED.ipynb`: executed copy showing the recovered metrics.
- `export_new_figures_pdf.py`: the pre-existing script for the flexibility-frontier and spectral figures.
- `figures/`: only the PDF figures referenced by the final manuscript.

## D-Wave results emphasized in the manuscript
- 216 completed remote hybrid BQM optimizations: 3 events x 72 MPC steps.
- 600 logical binaries, 18,000 quadratic interactions per BQM.
- `time_limit=30 s` for every D-Wave hybrid submission.
- Mean D-Wave hybrid `run_time`: 29.993 s/job.
- Mean QPU access: 1.019 s/job, 3.40% of recorded hybrid `run_time`.
- Cumulative QPU access: 220.19 s across 216 jobs.
- D-Wave realized closed-loop cost below 30-s CPLEX by 27.2%, 46.5%, and 36.4% across the three events.
- D-Wave has zero comfort-band violations in all three events; the 30-s CPLEX trajectories have nonzero violations in all three.
- On the exactly common t=0 BQM of each event, D-Wave objective is 18.5%, 36.5%, and 27.2% below the CPLEX incumbent.

The manuscript deliberately calls the D-Wave result *quantum-classical hybrid optimization*, not direct QPU annealing or quantum advantage.
