# Minimal rerun after the completed publication experiment

You do **not** need to rerun `01_prepare_ireland_data_PUBLICATION.ipynb`.

Run, in order:

1. `02B_publication_lambda_rho_retuning.ipynb` — required. Reuses `prepared_ireland_data/` and performs only the targeted objective-weight calibration.
2. `03B_publication_final_closed_loop_RETUNED.ipynb` — required after notebook 02B finds a publication-admissible recommendation. Re-runs the three final closed-loop events with the selected lambda/rho/alpha and writes to a new output directory.
3. `04B_publication_common_instance_solver_benchmark_RETUNED.ipynb` — optional. Run only if the final paper will quote the common-instance SA/CPLEX benchmark. The old benchmark cannot be reused quantitatively because lambda/rho/alpha change the BQM coefficients.

Keep `hp_qubo_publication_core.py` beside the notebooks. The existing `prepared_ireland_data/` folder is used unchanged.

The retuning notebook uses a two-stage search rather than rerunning the old 20-case alpha/rho sweep. Q remains fixed at 1e4; Stage A scans lambda/Q and rho/lambda at alpha=0.10, then Stage B scans alpha only for the two best weight pairs.
