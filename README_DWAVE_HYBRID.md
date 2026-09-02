
# D-Wave Leap Hybrid BQM publication run

Copy these two files into the **root of the final experiment repository**, alongside `hp_qubo_publication_core.py`:

- `hp_qubo_dwave_hybrid.py`
- `05_dwave_leap_hybrid_closed_loop.ipynb`

The repository must also contain:

- `prepared_ireland_data/`
- `publication_final_results_retuned/`
- `hp_qubo_publication_core.py`

## Default resource use

The notebook reads the final saved event windows and runs:

- high-SNSP: 72 BQMs x 30 s = 36 min requested hybrid runtime
- wind-ramp: 72 BQMs x 30 s = 36 min
- low-activation control: 72 BQMs x 30 s = 36 min
- total: **216 BQMs = 108 min requested hybrid runtime**

Actual client wall time can be longer due to submission, queue, transfer, and result-resolution overhead.

## Critical controls

In the first configuration cell:

```python
TIME_LIMIT = 30.0
EVENTS_TO_RUN = ("high_snsp", "wind_ramp", "neutral_control")
RESUME = True
PREFLIGHT_ONLY = False
```

Set `PREFLIGHT_ONLY=True` first if you want to test Leap authentication and the sampler-reported minimum time without intentionally submitting optimization jobs.

## Resume behavior

A checkpoint is written after **every successful MPC step**. If execution is interrupted, rerun the notebook with `RESUME=True`. Completed MPC steps are loaded from the checkpoint and are not resubmitted.

## Ocean compatibility

The requested project code uses `LeapHybridBQMSampler`. Recent Ocean versions document the BQM hybrid solver as `LeapHybridSampler`. The helper module automatically tries `LeapHybridBQMSampler` first and falls back to `LeapHybridSampler`, with the same `sample(bqm, time_limit=...)` workflow.
