# Final publication experiment gameplan

## Scientific hierarchy

1. **Energy result:** quantify the physically achievable upward flexibility of heterogeneous residential heat pumps during sustained real Irish high-SNSP conditions, with explicit comfort and cycling trade-offs.
2. **Method result:** show that the heterogeneous fleet MPC remains an exact, penalty-free state-eliminated QUBO with fixed rook-graph structure and no explicit constraints.
3. **Computational result:** benchmark time-limited CPLEX and annealing on identical frozen BQMs using certified CPLEX lower bounds; treat Advantage2 as a later hardware layer on those same instances.

## Publication run

- Use the corrected sustained high-SNSP event as the principal case.
- Use wind-ramp and neutral windows as robustness/control contexts.
- Size every heat pump from the dwelling heat-loss coefficient at a declared design temperature rather than independently sampling capacity.
- Screen `alpha_flex` and `rho_switch` before the expensive final solvers.
- Report thermostat baseline comfort/cycling alongside controlled cases.
- Use realized one-step closed-loop cost as the primary optimization-performance metric.
- Export CPLEX status/bounds/gaps for every step.
- Keep common-instance solver benchmarking separate from closed-loop trajectories.

## Manuscript-facing primary outputs

- flexibility served [kWh] and delivery fraction versus requested headroom fraction;
- temperature RMSE, maximum deviation, fraction outside comfort band, degree-minutes outside band;
- compressor switches per home per hour relative to thermostat baseline;
- realized closed-loop cost and tracking RMSE;
- exact-QUBO identity error and dynamics/aggregation residuals;
- common-instance SA energy versus best observed incumbent and certified CPLEX lower-bound gap;
- QUBO dimension, edge count, logical degree, and scaling.

No manuscript number should be taken from the old pilot result directory after the corrected publication notebooks are run.
