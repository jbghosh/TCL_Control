"""D-Wave Leap hybrid-BQM utilities for the publication heat-pump QUBO MPC.

This module is intentionally separate from ``hp_qubo_publication_core.py``.  It reuses
that validated physical/QUBO model and adds only the remote Leap hybrid solver path,
per-step metadata capture, and robust closed-loop checkpoint/resume support.

The preferred legacy class name requested by the project is ``LeapHybridBQMSampler``.
Recent Ocean releases use ``LeapHybridSampler`` for the BQM hybrid solver, so this
module supports both names transparently.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Any, Iterable
import json
import time

import numpy as np
import pandas as pd

try:
    import dimod  # noqa: F401
except Exception:
    dimod = None

try:
    from dwave.system import LeapHybridBQMSampler as _LeapHybridBQMSampler
    LEAP_HYBRID_CLASS_NAME = "LeapHybridBQMSampler"
except Exception:
    try:
        # Current Ocean documentation names the BQM hybrid class LeapHybridSampler.
        from dwave.system import LeapHybridSampler as _LeapHybridBQMSampler
        LEAP_HYBRID_CLASS_NAME = "LeapHybridSampler"
    except Exception:
        _LeapHybridBQMSampler = None
        LEAP_HYBRID_CLASS_NAME = None


HAVE_DWAVE_HYBRID = _LeapHybridBQMSampler is not None


def _json_safe(value: Any):
    """Recursively convert Ocean/SAPI metadata to JSON-safe Python objects."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    try:
        return float(value)
    except Exception:
        return str(value)


def create_leap_hybrid_bqm_sampler(**kwargs):
    """Create the authenticated Leap hybrid BQM sampler.

    Authentication/profile/endpoint settings are left to the standard Ocean/SAPI
    configuration unless explicitly supplied in ``kwargs``.
    """
    if not HAVE_DWAVE_HYBRID:
        raise RuntimeError(
            "D-Wave Ocean hybrid sampler is unavailable. Install/activate dwave-ocean-sdk "
            "and configure Leap credentials before running the experiment."
        )
    return _LeapHybridBQMSampler(**kwargs)


def sampler_identity(sampler) -> dict:
    solver = getattr(sampler, "solver", None)
    props = getattr(sampler, "properties", {}) or {}
    return {
        "python_sampler_class": sampler.__class__.__name__,
        "imported_hybrid_class": LEAP_HYBRID_CLASS_NAME,
        "solver_name": getattr(solver, "name", None),
        "solver_id": getattr(solver, "id", None),
        "quota_conversion_rate": props.get("quota_conversion_rate", np.nan),
        "properties": _json_safe(props),
        "parameters": _json_safe(getattr(sampler, "parameters", {}) or {}),
    }


def min_time_limit_seconds(sampler, bqm) -> float:
    """Return the sampler-reported minimum accepted runtime for this BQM, if available."""
    try:
        return float(sampler.min_time_limit(bqm))
    except Exception:
        props = getattr(sampler, "properties", {}) or {}
        for key in ("minimum_time_limit_s", "minimum_time_limit"):
            if key in props:
                try:
                    return float(props[key])
                except Exception:
                    pass
    return float("nan")


def solve_dwave_hybrid(
    model,
    theta_state,
    u_prev,
    amb_window,
    pref_window,
    *,
    sampler,
    time_limit: float = 30.0,
    step_index: int = 0,
    event: str = "event",
    label_prefix: str = "Ireland-HP-QUBO",
):
    """Solve one exact condensed BQM with D-Wave Leap hybrid BQM solver.

    Notes
    -----
    ``sampler.sample`` can return a lazily resolved SampleSet.  Accessing ``ss.first``
    is deliberately kept inside the timed region, so ``wall_time_s`` measures the
    client-observed submit-to-result interval rather than merely submission latency.
    """
    if sampler is None:
        raise ValueError("A configured Leap hybrid sampler instance must be supplied")
    time_limit = float(time_limit)
    if time_limit <= 0:
        raise ValueError("time_limit must be positive")

    bqm = model.make_bqm(theta_state, u_prev, amb_window, pref_window)
    min_time = min_time_limit_seconds(sampler, bqm)
    if np.isfinite(min_time) and time_limit + 1e-12 < min_time:
        raise ValueError(
            f"Requested time_limit={time_limit:g}s is below sampler minimum "
            f"{min_time:g}s for this BQM"
        )

    problem_label = f"{label_prefix}-{event}-t{int(step_index):03d}"

    solve_start = time.perf_counter()
    sampleset = sampler.sample(bqm, time_limit=time_limit, label=problem_label)
    # ``first`` forces resolution if the returned SampleSet wraps a future.
    best = sampleset.first
    solve_time = time.perf_counter() - solve_start

    bvec = np.array([int(best.sample[v]) for v in range(model.DB)], dtype=np.int8)
    _, const = model.compute_h_and_constant(theta_state, u_prev, amb_window, pref_window)

    info = dict(getattr(sampleset, "info", {}) or {})
    timing = dict(info.get("timing", {}) or {}) if isinstance(info.get("timing", {}), dict) else {}
    if not timing:
        # Leap hybrid solvers report run_time, charge_time and qpu_access_time at the top
        # level of SampleSet.info, in microseconds. Earlier versions of this module looked
        # only under info["timing"], so the flattened timing columns of the archived
        # campaign are empty; the raw values are preserved in sampleset_info_json.
        timing = {k: info[k] for k in ("run_time", "charge_time", "qpu_access_time") if k in info}
    solver = getattr(sampler, "solver", None)

    meta = {
        "backend": "D-Wave Leap hybrid BQM",
        "sampler_class": sampler.__class__.__name__,
        "solver_name": getattr(solver, "name", None),
        "solver_id": getattr(solver, "id", None),
        "event": str(event),
        "step_index": int(step_index),
        "problem_label": problem_label,
        "problem_id": info.get("problem_id", info.get("id", None)),
        "requested_time_limit_s": time_limit,
        "minimum_time_limit_s": min_time,
        "wall_time_s": float(solve_time),
        "bqm_energy_no_constant": float(best.energy),
        "objective_full": float(best.energy + const),
        "constant": float(const),
        "num_occurrences_best": int(getattr(best, "num_occurrences", 1)),
        "sampleset_info": _json_safe(info),
        "timing": _json_safe(timing),
    }
    # Flatten timing fields as well for convenient CSV analysis.
    for key, value in timing.items():
        try:
            meta[f"timing_{key}"] = float(value)
        except Exception:
            meta[f"timing_{key}"] = _json_safe(value)

    return bvec, meta


def _checkpoint_paths(checkpoint_path: str | Path):
    p = Path(checkpoint_path)
    if p.suffix != ".npz":
        p = p.with_suffix(".npz")
    return p, p.with_suffix(".metadata.json")


def _save_checkpoint(path: Path, meta_path: Path, *, completed_steps: int, theta, u_prev,
                     theta_hist, Pagg, H, Hc, Hp, Hs, Jreal, Jrc, Jrp, Jrs,
                     rd, ra, wall, actions, plans, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        completed_steps=np.asarray([completed_steps], dtype=np.int32),
        theta=np.asarray(theta, float),
        u_prev=np.asarray(u_prev, np.int8),
        theta_hist=np.asarray(theta_hist, float),
        Pagg=np.asarray(Pagg, float), H=np.asarray(H, float),
        Hc=np.asarray(Hc, float), Hp=np.asarray(Hp, float), Hs=np.asarray(Hs, float),
        Jreal=np.asarray(Jreal, float), Jrc=np.asarray(Jrc, float),
        Jrp=np.asarray(Jrp, float), Jrs=np.asarray(Jrs, float),
        rd=np.asarray(rd, float), ra=np.asarray(ra, float), wall=np.asarray(wall, float),
        actions=np.asarray(actions, np.int8), plans=np.asarray(plans, np.int8),
    )
    tmp.replace(path)
    meta_tmp = meta_path.with_name(meta_path.stem + ".tmp.json")
    meta_tmp.write_text(json.dumps(_json_safe(metadata), indent=2))
    meta_tmp.replace(meta_path)


def _load_checkpoint(path: Path, meta_path: Path):
    z = np.load(path, allow_pickle=False)
    metadata = json.loads(meta_path.read_text()) if meta_path.exists() else []
    return {
        "completed_steps": int(z["completed_steps"][0]),
        "theta": z["theta"].copy(),
        "u_prev": z["u_prev"].copy(),
        "theta_hist": z["theta_hist"].copy(),
        "Pagg": z["Pagg"].copy(), "H": z["H"].copy(),
        "Hc": z["Hc"].copy(), "Hp": z["Hp"].copy(), "Hs": z["Hs"].copy(),
        "Jreal": z["Jreal"].copy(), "Jrc": z["Jrc"].copy(),
        "Jrp": z["Jrp"].copy(), "Jrs": z["Jrs"].copy(),
        "rd": z["rd"].copy(), "ra": z["ra"].copy(), "wall": z["wall"].copy(),
        "actions": z["actions"].copy(), "plans": z["plans"].copy(),
        "metadata": metadata,
    }


def run_dwave_hybrid_closed_loop(
    model,
    context: dict,
    pref: np.ndarray,
    flex_request: np.ndarray,
    *,
    sampler,
    time_limit: float = 30.0,
    label: str = "D-Wave Leap hybrid BQM",
    event: Optional[str] = None,
    checkpoint_path: Optional[str | Path] = None,
    resume: bool = True,
    checkpoint_every_step: bool = True,
    verbose: bool = True,
):
    """Run the sequential MPC closed loop with robust per-step checkpointing.

    The numerical definitions are intentionally identical to
    ``hp_qubo_publication_core.simulate_closed_loop``.  The only difference is that
    the solver backend is Leap hybrid BQM and the state is checkpointed after each
    successful remote solve.
    """
    T = int(context["T"])
    N = model.N
    event_name = str(event or context.get("event", "event"))
    cp_path = cp_meta_path = None
    if checkpoint_path is not None:
        cp_path, cp_meta_path = _checkpoint_paths(checkpoint_path)

    # Allocate complete arrays from the beginning so checkpoints are fixed-shape.
    theta_hist = np.full((T + 1, model.NL), np.nan, float)
    Pagg = np.full(T, np.nan, float)
    H = np.full(T, np.nan, float); Hc = np.full(T, np.nan, float)
    Hp = np.full(T, np.nan, float); Hs = np.full(T, np.nan, float)
    Jreal = np.full(T, np.nan, float); Jrc = np.full(T, np.nan, float)
    Jrp = np.full(T, np.nan, float); Jrs = np.full(T, np.nan, float)
    rd = np.full(T, np.nan, float); ra = np.full(T, np.nan, float)
    wall = np.full(T, np.nan, float)
    actions = np.full((T, model.NL), -1, np.int8)
    plans = np.full((T, model.DB), -1, np.int8)
    metadata = []

    theta = np.asarray(context["theta0"], float).copy()
    u_prev = np.asarray(context["u_prev0"], np.int8).copy()
    theta_hist[0] = theta
    start_t = 0

    if resume and cp_path is not None and cp_path.exists():
        saved = _load_checkpoint(cp_path, cp_meta_path)
        start_t = saved["completed_steps"]
        if not (0 <= start_t <= T):
            raise RuntimeError(f"Invalid checkpoint completed_steps={start_t}")
        theta = saved["theta"]
        u_prev = saved["u_prev"]
        theta_hist = saved["theta_hist"]
        Pagg, H, Hc, Hp, Hs = saved["Pagg"], saved["H"], saved["Hc"], saved["Hp"], saved["Hs"]
        Jreal, Jrc, Jrp, Jrs = saved["Jreal"], saved["Jrc"], saved["Jrp"], saved["Jrs"]
        rd, ra, wall = saved["rd"], saved["ra"], saved["wall"]
        actions, plans = saved["actions"], saved["plans"]
        metadata = list(saved["metadata"])
        if verbose:
            print(f"Resuming {event_name} from completed MPC step {start_t}/{T}")

    for t in range(start_t, T):
        aw = np.asarray(context["theta_amb"][t:t+N], float)
        pw = np.asarray(pref[t:t+N], float)
        if verbose:
            print(f"[{event_name}] step {t+1:02d}/{T} | submit hybrid BQM | time_limit={float(time_limit):g}s")

        bv, meta = solve_dwave_hybrid(
            model, theta.copy(), u_prev.copy(), aw, pw,
            sampler=sampler, time_limit=time_limit, step_index=t, event=event_name,
        )
        bv = np.asarray(bv, np.int8)
        if bv.shape != (model.DB,):
            raise ValueError(f"Solver returned {bv.shape}; expected {(model.DB,)}")

        # Same exactness and physical-residual checks as the publication closed loop.
        hd, _, _, hc, hp, hs = model.direct_horizon_objective(theta, u_prev, bv, aw, pw)
        h, c0 = model.compute_h_and_constant(theta, u_prev, aw, pw)
        hb = model.bqm_energy_without_constant(bv, h) + c0
        if not np.isclose(hd, hb, rtol=1e-9, atol=1e-5):
            raise AssertionError(f"Direct/BQM mismatch t={t}: {hd} vs {hb}")
        rdi, rai = model.residuals(theta, bv, aw)

        u0 = model.plan_matrix(bv)[:, 0]
        theta_next = model.A * theta + model.B * u0 + model.Ccoef * float(context["theta_amb"][t])
        jr, jrc, jrp, jrs, p0 = model.realized_step_cost(theta_next, u0, u_prev, pref[t])

        Pagg[t] = p0; H[t] = hd; Hc[t] = hc; Hp[t] = hp; Hs[t] = hs
        Jreal[t] = jr; Jrc[t] = jrc; Jrp[t] = jrp; Jrs[t] = jrs
        rd[t] = rdi; ra[t] = rai; wall[t] = float(meta.get("wall_time_s", np.nan))
        actions[t] = u0; plans[t] = bv
        if len(metadata) == t:
            metadata.append(meta)
        elif len(metadata) > t:
            metadata[t] = meta
        else:
            raise RuntimeError("Checkpoint metadata length is inconsistent with completed step")

        theta = theta_next
        theta_hist[t+1] = theta
        u_prev = u0

        if verbose:
            timing = meta.get("timing", {}) or {}
            run_us = timing.get("run_time", np.nan) if isinstance(timing, dict) else np.nan
            qpu_us = timing.get("qpu_access_time", np.nan) if isinstance(timing, dict) else np.nan
            print(f"    wall={wall[t]:.2f}s | P={p0:.3f}kW | H={hd:.6e} | "
                  f"run={float(run_us)/1e6:.3f}s | qpu={float(qpu_us)/1e6:.3f}s")

        if cp_path is not None and checkpoint_every_step:
            _save_checkpoint(
                cp_path, cp_meta_path, completed_steps=t+1, theta=theta, u_prev=u_prev,
                theta_hist=theta_hist, Pagg=Pagg, H=H, Hc=Hc, Hp=Hp, Hs=Hs,
                Jreal=Jreal, Jrc=Jrc, Jrp=Jrp, Jrs=Jrs,
                rd=rd, ra=ra, wall=wall, actions=actions, plans=plans, metadata=metadata,
            )

    if not np.all(np.isfinite(Pagg)):
        raise RuntimeError("Closed loop ended with incomplete steps")

    dev = theta_hist[1:] - model.TH_SET[None, :]
    outside = np.maximum(np.abs(dev) - model.cfg.comfort_half_band_C, 0.0)
    flex_del = np.maximum(Pagg - np.asarray(context["P_base"][:T], float), 0.0)
    flex_req = np.asarray(flex_request[:T], float)
    flex_served = np.minimum(flex_del, flex_req)
    requested_kwh = float(np.sum(flex_req) * model.cfg.dt_hours)
    served_kwh = float(np.sum(flex_served) * model.cfg.dt_hours)
    switches = np.sum(np.abs(np.diff(np.vstack([context["u_prev0"], actions]), axis=0)), axis=0)

    result = {
        "label": label,
        "theta_hist": theta_hist,
        "Pagg_seq": Pagg,
        "H_seq": H,
        "comfort_horizon_seq": Hc,
        "tracking_horizon_seq": Hp,
        "switch_horizon_seq": Hs,
        "realized_cost_seq": Jreal,
        "realized_comfort_seq": Jrc,
        "realized_tracking_seq": Jrp,
        "realized_switch_seq": Jrs,
        "r_dyn_seq": rd,
        "r_agg_seq": ra,
        "wall_seq": wall,
        "first_actions": actions,
        "plans": [plans[t].copy() for t in range(T)],
        "metadata": metadata,
        "sum_horizon_objective": float(H.sum()),
        "realized_cost_total": float(Jreal.sum()),
        "tracking_RMSE_kW": float(np.sqrt(np.mean((pref[:T] - Pagg) ** 2))),
        "temp_RMSE_C": float(np.sqrt(np.mean(dev ** 2))),
        "max_abs_temp_dev_C": float(np.max(np.abs(dev))),
        "fraction_outside_comfort_band": float(np.mean(np.abs(dev) > model.cfg.comfort_half_band_C)),
        "degree_minutes_outside_per_home": float(np.sum(outside) * model.cfg.dt_hours * 60.0 / model.NL),
        "requested_flex_kWh": requested_kwh,
        "served_flex_kWh": served_kwh,
        "flex_delivery_fraction": float(served_kwh / requested_kwh) if requested_kwh > 0 else np.nan,
        "extra_energy_above_baseline_kWh": float(np.sum(flex_del) * model.cfg.dt_hours),
        "under_delivery_kWh": float(np.sum(np.maximum(flex_req - flex_del, 0.0)) * model.cfg.dt_hours),
        "overshoot_above_request_kWh": float(np.sum(np.maximum(flex_del - flex_req, 0.0)) * model.cfg.dt_hours),
        "switches_per_home_hour": float(np.sum(switches) / (model.NL * T * model.cfg.dt_hours)),
    }

    if cp_path is not None and not checkpoint_every_step:
        _save_checkpoint(
            cp_path, cp_meta_path, completed_steps=T, theta=theta, u_prev=u_prev,
            theta_hist=theta_hist, Pagg=Pagg, H=H, Hc=Hc, Hp=Hp, Hs=Hs,
            Jreal=Jreal, Jrc=Jrc, Jrp=Jrp, Jrs=Jrs,
            rd=rd, ra=ra, wall=wall, actions=actions, plans=plans, metadata=metadata,
        )
    return result


def dwave_step_diagnostics(result: dict, timestamps: Iterable) -> pd.DataFrame:
    timestamps = list(timestamps)
    rows = []
    for t, meta in enumerate(result.get("metadata", [])):
        timing = meta.get("timing", {}) or {}
        if not isinstance(timing, dict):
            timing = {}
        row = {
            "step": t,
            "timestamp": timestamps[t] if t < len(timestamps) else None,
            "method": result.get("label", "D-Wave Leap hybrid BQM"),
            "problem_id": meta.get("problem_id", None),
            "problem_label": meta.get("problem_label", None),
            "solver_name": meta.get("solver_name", None),
            "solver_id": meta.get("solver_id", None),
            "requested_time_limit_s": meta.get("requested_time_limit_s", np.nan),
            "minimum_time_limit_s": meta.get("minimum_time_limit_s", np.nan),
            "wall_time_s": meta.get("wall_time_s", np.nan),
            "bqm_energy_no_constant": meta.get("bqm_energy_no_constant", np.nan),
            "objective_full_reported": meta.get("objective_full", np.nan),
            "timing_charge_time": timing.get("charge_time", np.nan),
            "timing_run_time": timing.get("run_time", np.nan),
            "timing_qpu_access_time": timing.get("qpu_access_time", np.nan),
            # Hybrid timing fields are in microseconds; seconds are added for convenience.
            "run_time_s": float(timing.get("run_time", np.nan)) / 1e6,
            "qpu_access_time_s": float(timing.get("qpu_access_time", np.nan)) / 1e6,
            "sampleset_info_json": json.dumps(_json_safe(meta.get("sampleset_info", {})), sort_keys=True),
        }
        # Preserve any additional returned timing keys without assuming units/availability.
        for key, value in timing.items():
            col = f"timing_{key}"
            if col not in row:
                row[col] = value
        rows.append(row)
    return pd.DataFrame(rows)
