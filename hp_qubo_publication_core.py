"""Publication-run core utilities for Ireland heat-pump flexibility QUBO MPC.

This module preserves the exact state-eliminated binary MPC/QUBO structure from the
pilot repository while adding publication-oriented physical and benchmarking safeguards:

* design-condition heat-pump sizing correlated with dwelling heat loss;
* thermostat-derived uncontrolled baseline;
* explicit realized closed-loop cost in addition to overlapping horizon objectives;
* complete CPLEX solve-status / bound / gap metadata;
* common-instance BQM export for apples-to-apples solver benchmarking.

The module deliberately treats the high-SNSP signal as a *modelled upward flexibility
request*, not as measured curtailment/dispatch-down energy.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple, Callable, Dict, Any, Iterable
import math
import time
import json
import hashlib

import numpy as np
import pandas as pd

try:
    from docplex.mp.model import Model
    HAVE_DOCPLEX = True
except Exception:
    Model = None
    HAVE_DOCPLEX = False

try:
    import dimod
    from dwave.samplers import SimulatedAnnealingSampler
    HAVE_OCEAN = True
except Exception:
    dimod = None
    SimulatedAnnealingSampler = None
    HAVE_OCEAN = False


ARCHETYPES = pd.DataFrame([
    # name, share, R range [K/kW], C range [kWh/K], nominal COP range.
    # R/C/COP intervals are model-calibration assumptions from the pilot gameplan;
    # they are not labelled as direct SEAI-published RC parameters.
    ("A_pre1990_semi",    0.36, 2.5, 3.5, 2.0, 3.0, 2.5, 3.2),
    ("B_retrofit_semi",   0.20, 3.5, 5.0, 2.5, 4.0, 3.0, 3.8),
    ("C_pre1990_detached",0.24, 1.8, 2.8, 3.0, 4.5, 2.2, 3.0),
    ("D_terraced",        0.14, 2.0, 3.0, 1.5, 2.5, 2.8, 3.5),
    ("E_apartment",       0.06, 3.0, 4.5, 1.0, 2.0, 3.0, 4.0),
], columns=["archetype","share","R_lo","R_hi","C_lo","C_hi","COP_lo","COP_hi"])


@dataclass
class ModelConfig:
    # Fleet / horizon
    N_L: int = 50
    N: int = 12
    dt_hours: float = 5.0 / 60.0
    warmup_hours: int = 24

    # Reproducibility
    seed_fleet: int = 42
    seed_test: int = 2026
    seed_sa: int = 42

    # Objective
    Q: float = 1.0e4
    lam: float = 1.0e2
    rho_switch: float = 1.0e3
    comfort_half_band_C: float = 1.0
    thermostat_half_band_C: float = 0.5

    # Heat-pump design sizing. Pth_i = sizing_factor_i * (Tset_i-Tdesign)/R_i.
    # This is a transparent modelling assumption and should be sensitivity-tested.
    theta_design_C: float = -3.0
    sizing_factor_lo: float = 1.05
    sizing_factor_hi: float = 1.20

    # High-SNSP upward flexibility activation
    snsp_activation_start_pct: float = 60.0
    snsp_activation_full_pct: float = 75.0
    request_fraction_of_headroom: float = 0.25

    # CPLEX
    cplex_time_limit_s: float = 30.0
    cplex_mip_gap: float = 1.0e-2
    cplex_threads: int = 0
    cplex_log_output: bool = False

    # Ocean SA
    sa_num_reads: int = 1000
    sa_num_sweeps: int = 5000
    sa_randomize_order: bool = True
    sa_beta_range: Optional[Tuple[float,float]] = None


def integer_counts_from_shares(n: int, shares: Iterable[float]) -> np.ndarray:
    raw = n * np.asarray(list(shares), float)
    counts = np.floor(raw).astype(int)
    rem = int(n - counts.sum())
    if rem > 0:
        for idx in np.argsort(raw - counts)[::-1][:rem]:
            counts[idx] += 1
    return counts


def generate_fleet(cfg: ModelConfig, archetypes: pd.DataFrame = ARCHETYPES) -> pd.DataFrame:
    """Generate a heterogeneous fleet with heat-pump size tied to design heat loss.

    This replaces independent Pth sampling from the pilot. By construction, at the
    declared design ambient temperature, the all-on equilibrium temperature exceeds
    the setpoint by the sampled sizing margin.
    """
    if cfg.theta_design_C >= 15:
        raise ValueError("theta_design_C should represent a cold heating-design condition")
    if cfg.sizing_factor_lo < 1.0 or cfg.sizing_factor_hi < cfg.sizing_factor_lo:
        raise ValueError("Sizing factors must satisfy 1 <= lo <= hi")

    rng = np.random.default_rng(cfg.seed_fleet)
    counts = integer_counts_from_shares(cfg.N_L, archetypes.share)
    rows = []
    for ar, count in zip(archetypes.itertuples(index=False), counts):
        for _ in range(int(count)):
            rows.append((
                ar.archetype,
                rng.uniform(ar.R_lo, ar.R_hi),
                rng.uniform(ar.C_lo, ar.C_hi),
                rng.uniform(ar.COP_lo, ar.COP_hi),
            ))
    rng.shuffle(rows)
    f = pd.DataFrame(rows, columns=["archetype","R_K_per_kW","C_kWh_per_K","COP_nominal"])
    f["theta_set_C"] = rng.uniform(19.0, 21.0, len(f))
    f["theta_init_seed_C"] = f.theta_set_C + rng.uniform(-0.25, 0.25, len(f))
    f["sizing_factor"] = rng.uniform(cfg.sizing_factor_lo, cfg.sizing_factor_hi, len(f))

    # Design-condition thermal capacity [kW_th]. R is K/kW, so heat loss = DeltaT/R.
    f["Pth_kW"] = f.sizing_factor * (f.theta_set_C - cfg.theta_design_C) / f.R_K_per_kW
    f["P_el_kW"] = f.Pth_kW / f.COP_nominal
    f["theta_ss_on_at_design_C"] = cfg.theta_design_C + f.Pth_kW * f.R_K_per_kW
    f["design_capacity_margin_C"] = f.theta_ss_on_at_design_C - f.theta_set_C

    f["a"] = np.exp(-cfg.dt_hours / (f.R_K_per_kW * f.C_kWh_per_K))
    f["b"] = f.Pth_kW * f.R_K_per_kW * (1.0 - f.a)  # heating gain > 0
    f["c"] = 1.0 - f.a

    if not np.all(f.b > 0):
        raise AssertionError("Heating gain b_i must be positive")
    if (f.design_capacity_margin_C < -1e-10).any():
        raise AssertionError("Design-condition sizing failed for at least one dwelling")
    return f


def thermostat_rollout(
    fleet: pd.DataFrame,
    theta0: np.ndarray,
    u_prev0: np.ndarray,
    amb_values: np.ndarray,
    half_band_C: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A = fleet.a.to_numpy(float)
    B = fleet.b.to_numpy(float)
    Ccoef = fleet.c.to_numpy(float)
    P = fleet.P_el_kW.to_numpy(float)
    TH_SET = fleet.theta_set_C.to_numpy(float)

    theta = np.asarray(theta0, float).copy()
    u_prev = np.asarray(u_prev0, np.int8).copy()
    theta_hist = [theta.copy()]
    u_hist, p_hist = [], []
    for amb in np.asarray(amb_values, float):
        u = u_prev.copy()
        u[theta <= TH_SET - half_band_C] = 1
        u[theta >= TH_SET + half_band_C] = 0
        theta = A * theta + B * u + Ccoef * float(amb)
        u_hist.append(u.copy())
        p_hist.append(float(P @ u))
        theta_hist.append(theta.copy())
        u_prev = u
    return np.asarray(theta_hist), np.asarray(u_hist, dtype=np.int8), np.asarray(p_hist, float)


def load_event_context(
    data_dir: str | Path,
    event: str,
    cfg: ModelConfig,
    fleet: Optional[pd.DataFrame] = None,
) -> dict:
    """Load selected event, warm up thermostat baseline, and return event arrays."""
    data_dir = Path(data_dir)
    grid = pd.read_csv(data_dir / "ireland_grid_weather_5min.csv", parse_dates=["timestamp"]).set_index("timestamp")
    events = pd.read_csv(data_dir / "event_windows.csv", parse_dates=["start","end"])
    row = events.loc[events.event == event]
    if row.empty:
        raise ValueError(f"Event {event!r} not found; available={events.event.tolist()}")
    ev = row.iloc[0]
    event_start, event_end = pd.Timestamp(ev.start), pd.Timestamp(ev.end)
    T = int(round((event_end - event_start).total_seconds() / (cfg.dt_hours * 3600)))
    N = int(cfg.N)
    warmup_start = event_start - pd.Timedelta(hours=cfg.warmup_hours)
    needed_end = event_end + pd.Timedelta(hours=cfg.N * cfg.dt_hours)
    segment = grid.loc[(grid.index >= warmup_start) & (grid.index < needed_end)].copy()
    expected = int(round((needed_end - warmup_start).total_seconds() / (cfg.dt_hours * 3600)))
    if len(segment) < expected:
        raise RuntimeError(f"Insufficient prepared data for warm-up + event + horizon: {len(segment)} < {expected}")

    if fleet is None:
        fleet = generate_fleet(cfg)
    if len(fleet) != cfg.N_L:
        raise ValueError("Fleet size does not match cfg.N_L")

    warm = segment.loc[(segment.index >= warmup_start) & (segment.index < needed_end)]
    amb_all = warm.theta_amb_C.to_numpy(float)
    theta_seed = fleet.theta_init_seed_C.to_numpy(float)
    u_seed = np.zeros(cfg.N_L, dtype=np.int8)
    base_theta_all, base_u_all, base_p_all = thermostat_rollout(
        fleet, theta_seed, u_seed, amb_all, cfg.thermostat_half_band_C
    )

    warm_steps = int(round(cfg.warmup_hours / cfg.dt_hours))
    theta0 = base_theta_all[warm_steps].copy()
    u_prev0 = base_u_all[warm_steps - 1].copy() if warm_steps > 0 else u_seed.copy()

    # T+N controls/exogenous samples, T+N+1 baseline temperature states.
    sl = slice(warm_steps, warm_steps + T + N)
    base_p = base_p_all[sl]
    base_u = base_u_all[sl]
    base_theta = base_theta_all[warm_steps : warm_steps + T + N + 1]
    event_index = warm.index[sl]
    amb = amb_all[sl]
    snsp = warm.loc[event_index, "snsp_pct"].to_numpy(float)
    wind = warm.loc[event_index, "wind_MW"].to_numpy(float)
    demand = warm.loc[event_index, "demand_MW"].to_numpy(float)

    P_MAX = float(fleet.P_el_kW.sum())
    return {
        "event": event,
        "event_row": ev,
        "event_start": event_start,
        "event_end": event_end,
        "T": T,
        "N": N,
        "timestamps": event_index,
        "theta_amb": amb,
        "snsp_pct": snsp,
        "wind_MW": wind,
        "demand_MW": demand,
        "theta0": theta0,
        "u_prev0": u_prev0,
        "baseline_theta": base_theta,
        "baseline_u": base_u,
        "P_base": base_p,
        "P_max_kW": P_MAX,
        "fleet": fleet,
        "grid": grid,
    }


def build_flexibility_reference(context: dict, cfg: ModelConfig, request_fraction: Optional[float] = None) -> dict:
    alpha = cfg.request_fraction_of_headroom if request_fraction is None else float(request_fraction)
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("request_fraction must be in [0,1]")
    snsp = np.asarray(context["snsp_pct"], float)
    base_p = np.asarray(context["P_base"], float)
    stress = np.clip(
        (snsp - cfg.snsp_activation_start_pct) /
        (cfg.snsp_activation_full_pct - cfg.snsp_activation_start_pct),
        0.0, 1.0,
    )
    headroom = np.maximum(float(context["P_max_kW"]) - base_p, 0.0)
    flex_request = alpha * stress * headroom
    pref = base_p + flex_request
    if np.any(pref > context["P_max_kW"] + 1e-9):
        raise AssertionError("P_ref exceeds rated fleet electrical power")
    return {
        "request_fraction": alpha,
        "stress": stress,
        "headroom": headroom,
        "flex_request": flex_request,
        "P_ref": pref,
    }


def lower_toeplitz(gain: float, a: float, n: int) -> np.ndarray:
    row = np.arange(n)[:, None]
    col = np.arange(n)[None, :]
    d = row - col
    return np.where(d >= 0, gain * (a ** np.maximum(d, 0)), 0.0)


class ExactQUBOModel:
    """Exact state-eliminated BQM for one fixed fleet/horizon/objective configuration."""
    def __init__(self, fleet: pd.DataFrame, cfg: ModelConfig):
        self.fleet = fleet.reset_index(drop=True).copy()
        self.cfg = cfg
        self.NL = int(cfg.N_L)
        self.N = int(cfg.N)
        self.DB = self.NL * self.N
        if len(fleet) != self.NL:
            raise ValueError("Fleet length must equal cfg.N_L")
        self.A = fleet.a.to_numpy(float)
        self.B = fleet.b.to_numpy(float)
        self.Ccoef = fleet.c.to_numpy(float)
        self.P = fleet.P_el_kW.to_numpy(float)
        self.TH_SET = fleet.theta_set_C.to_numpy(float)
        self.Q = np.full(self.NL, cfg.Q, float)
        self.B1_BLOCKS = [lower_toeplitz(self.B[i], self.A[i], self.N) for i in range(self.NL)]
        self.B2_BLOCKS = [lower_toeplitz(self.Ccoef[i], self.A[i], self.N) for i in range(self.NL)]
        self.LINEAR_STATIC, self.EDGE_U, self.EDGE_V, self.EDGE_BIAS = self._build_static_bqm()
        self.N_EDGES = len(self.EDGE_BIAS)
        self.expected_rook_edges = self.NL * math.comb(self.N, 2) + self.N * math.comb(self.NL, 2)
        if self.N_EDGES != self.expected_rook_edges:
            raise AssertionError(f"Unexpected graph edges {self.N_EDGES} != {self.expected_rook_edges}")

    @property
    def logical_degree(self) -> int:
        return self.NL + self.N - 2

    def _build_static_bqm(self):
        linear = np.zeros(self.DB, float)
        edges = defaultdict(float)

        def add_edge(u, v, q):
            if u == v:
                linear[int(u)] += float(q)
            else:
                if u > v:
                    u, v = v, u
                edges[(int(u), int(v))] += float(q)

        # Comfort and aggregate tracking.
        for i in range(self.NL):
            off = i * self.N
            Jc = self.Q[i] * (self.B1_BLOCKS[i].T @ self.B1_BLOCKS[i])
            linear[off:off+self.N] += np.diag(Jc)
            linear[off:off+self.N] += self.cfg.lam * self.P[i] ** 2
            for k in range(self.N):
                for ell in range(k + 1, self.N):
                    add_edge(off + k, off + ell, 2.0 * Jc[k, ell])

        for k in range(self.N):
            for i in range(self.NL):
                ui = i * self.N + k
                for j in range(i + 1, self.NL):
                    add_edge(ui, j * self.N + k, 2.0 * self.cfg.lam * self.P[i] * self.P[j])

        # Switching penalty. Dynamic k=0 previous-action term is added in h(t).
        rho = float(self.cfg.rho_switch)
        if rho != 0.0:
            for i in range(self.NL):
                off = i * self.N
                linear[off] += rho
                for k in range(1, self.N):
                    linear[off+k-1] += rho
                    linear[off+k] += rho
                    add_edge(off+k-1, off+k, -2.0 * rho)

        edge_items = [(u, v, q) for (u, v), q in edges.items() if abs(q) > 0.0]
        edge_items.sort()
        eu = np.asarray([x[0] for x in edge_items], np.int32)
        ev = np.asarray([x[1] for x in edge_items], np.int32)
        eq = np.asarray([x[2] for x in edge_items], float)
        return linear, eu, ev, eq

    def free_rollout(self, theta_state: np.ndarray, amb_window: np.ndarray) -> np.ndarray:
        out = np.empty((self.NL, self.N), float)
        x = np.asarray(theta_state, float).copy()
        for k in range(self.N):
            x = self.A * x + self.Ccoef * float(amb_window[k])
            out[:, k] = x
        return out

    def compute_h_and_constant(self, theta_state, u_prev, amb_window, pref_window):
        free = self.free_rollout(theta_state, amb_window)
        h = np.empty(self.DB, float)
        const = self.cfg.lam * float(np.dot(pref_window, pref_window))
        for i in range(self.NL):
            d = free[i] - self.TH_SET[i]
            const += self.Q[i] * float(np.dot(d, d))
            z = np.empty(self.N, float)
            z[-1] = self.B[i] * d[-1]
            for k in range(self.N - 2, -1, -1):
                z[k] = self.B[i] * d[k] + self.A[i] * z[k+1]
            h[i*self.N:(i+1)*self.N] = 2.0 * self.Q[i] * z - 2.0 * self.cfg.lam * self.P[i] * pref_window
            if self.cfg.rho_switch != 0.0:
                h[i*self.N] += -2.0 * self.cfg.rho_switch * float(u_prev[i])
                const += self.cfg.rho_switch * float(u_prev[i])
        return h, float(const)

    def plan_matrix(self, bvec):
        return np.asarray(bvec, np.int8).reshape(self.NL, self.N)

    def direct_horizon_objective(self, theta_state, u_prev, bvec, amb_window, pref_window):
        U = self.plan_matrix(bvec)
        theta = np.empty((self.NL, self.N + 1), float)
        theta[:, 0] = theta_state
        Pagg = np.empty(self.N, float)
        for k in range(self.N):
            theta[:, k+1] = self.A * theta[:, k] + self.B * U[:, k] + self.Ccoef * float(amb_window[k])
            Pagg[k] = float(self.P @ U[:, k])
        comfort = float(np.sum(self.Q[:, None] * (theta[:, 1:] - self.TH_SET[:, None]) ** 2))
        tracking = float(self.cfg.lam * np.sum((pref_window - Pagg) ** 2))
        switch = 0.0
        if self.cfg.rho_switch != 0.0:
            switch = self.cfg.rho_switch * float(np.sum((U[:, 0] - u_prev) ** 2))
            if self.N > 1:
                switch += self.cfg.rho_switch * float(np.sum((U[:, 1:] - U[:, :-1]) ** 2))
        return comfort + tracking + switch, theta, Pagg, comfort, tracking, switch

    def bqm_energy_without_constant(self, bvec, h):
        x = np.asarray(bvec, float)
        return float((self.LINEAR_STATIC + h) @ x + np.sum(self.EDGE_BIAS * x[self.EDGE_U] * x[self.EDGE_V]))

    def block_prediction(self, theta_state, bvec, amb_window):
        U = self.plan_matrix(bvec)
        pred = np.empty((self.NL, self.N), float)
        for i in range(self.NL):
            Ath = (self.A[i] ** np.arange(1, self.N + 1)) * theta_state[i]
            pred[i] = Ath + self.B1_BLOCKS[i] @ U[i] + self.B2_BLOCKS[i] @ amb_window
        return pred

    def residuals(self, theta_state, bvec, amb_window):
        zeros_prev = np.zeros(self.NL, dtype=np.int8)
        zeros_ref = np.zeros(self.N)
        _, theta_step, pagg_step, *_ = self.direct_horizon_objective(
            theta_state, zeros_prev, bvec, amb_window, zeros_ref
        )
        theta_blk = self.block_prediction(theta_state, bvec, amb_window)
        r_dyn = max(np.linalg.norm(theta_blk[i] - theta_step[i, 1:]) for i in range(self.NL))
        r_agg = np.linalg.norm(self.P @ self.plan_matrix(bvec) - pagg_step)
        return float(r_dyn), float(r_agg)

    def realized_step_cost(self, theta_next, u_now, u_prev, p_ref_t):
        p_now = float(self.P @ u_now)
        comfort = float(np.sum(self.Q * (theta_next - self.TH_SET) ** 2))
        tracking = float(self.cfg.lam * (float(p_ref_t) - p_now) ** 2)
        switching = float(self.cfg.rho_switch * np.sum((np.asarray(u_now) - np.asarray(u_prev)) ** 2))
        return comfort + tracking + switching, comfort, tracking, switching, p_now

    def random_equivalence_tests(self, theta_state, u_prev, amb_window, pref_window, n_tests=20, seed=2026):
        rng = np.random.default_rng(seed)
        h, c = self.compute_h_and_constant(theta_state, u_prev, amb_window, pref_window)
        rows = []
        for qid in range(n_tests):
            bv = rng.integers(0, 2, self.DB, dtype=np.int8)
            hd, *_ = self.direct_horizon_objective(theta_state, u_prev, bv, amb_window, pref_window)
            hb = self.bqm_energy_without_constant(bv, h) + c
            rd, ra = self.residuals(theta_state, bv, amb_window)
            rows.append((qid, hd, hb, abs(hd - hb), rd, ra))
        return pd.DataFrame(rows, columns=["test","H_direct","H_bqm_plus_c","abs_error","r_dyn","r_agg"])

    def make_bqm(self, theta_state, u_prev, amb_window, pref_window):
        if not HAVE_OCEAN:
            raise RuntimeError("Install dwave-ocean-sdk before creating an Ocean BQM")
        h, _ = self.compute_h_and_constant(theta_state, u_prev, amb_window, pref_window)
        linear = {v: float(self.LINEAR_STATIC[v] + h[v]) for v in range(self.DB)}
        quadratic = {(int(u), int(v)): float(q) for u, v, q in zip(self.EDGE_U, self.EDGE_V, self.EDGE_BIAS)}
        return dimod.BinaryQuadraticModel(linear, quadratic, 0.0, dimod.BINARY)


def _float_or_nan(value):
    try:
        return float(value) if value is not None else float("nan")
    except Exception:
        return float("nan")


def _configure_cplex(mdl, cfg: ModelConfig):
    mdl.parameters.timelimit = cfg.cplex_time_limit_s
    mdl.parameters.mip.tolerances.mipgap = cfg.cplex_mip_gap
    if cfg.cplex_threads and cfg.cplex_threads > 0:
        mdl.parameters.threads = cfg.cplex_threads


def solve_cplex(
    model: ExactQUBOModel,
    theta_state,
    u_prev,
    amb_window,
    pref_window,
    step_index=0,
    mip_start_bvec: Optional[np.ndarray] = None,
    label: str = "CPLEX condensed QUBO",
):
    if not HAVE_DOCPLEX:
        raise RuntimeError("Install docplex and cplex before running CPLEX")
    h, const = model.compute_h_and_constant(theta_state, u_prev, amb_window, pref_window)
    linear = model.LINEAR_STATIC + h
    mdl = Model(name=f"hp_qubo_t{step_index}")
    x = mdl.binary_var_list(model.DB, name="b")
    obj = mdl.sum(float(linear[v]) * x[v] for v in range(model.DB))
    obj += mdl.sum(float(q) * x[int(u)] * x[int(v)] for u, v, q in zip(model.EDGE_U, model.EDGE_V, model.EDGE_BIAS))
    mdl.minimize(obj)
    _configure_cplex(mdl, model.cfg)

    mip_start_used = False
    if mip_start_bvec is not None:
        bv0 = np.asarray(mip_start_bvec, np.int8)
        if bv0.shape != (model.DB,):
            raise ValueError("MIP start shape mismatch")
        start_sol = mdl.new_solution()
        for v in range(model.DB):
            start_sol.add_var_value(x[v], int(bv0[v]))
        mdl.add_mip_start(start_sol)
        mip_start_used = True

    tic = time.perf_counter()
    sol = mdl.solve(log_output=model.cfg.cplex_log_output)
    wall = time.perf_counter() - tic
    details = mdl.solve_details
    if sol is None:
        status = str(getattr(details, "status", "no solution"))
        mdl.end()
        raise RuntimeError(f"CPLEX returned no incumbent; status={status}")

    bvec = np.array([int(sol.get_value(x[v]) >= 0.5) for v in range(model.DB)], np.int8)
    obj_no_const = float(sol.objective_value)
    best_bound = _float_or_nan(getattr(details, "best_bound", np.nan))
    gap = _float_or_nan(getattr(details, "mip_relative_gap", np.nan))
    status = str(getattr(details, "status", ""))
    status_code = getattr(details, "status_code", None)
    meta = {
        "backend": label,
        "wall_time_s": float(wall),
        "solve_status": status,
        "solve_status_code": status_code,
        "best_bound_no_constant": best_bound,
        "best_bound_full": best_bound + const if np.isfinite(best_bound) else np.nan,
        "mip_relative_gap": gap,
        "objective_no_constant": obj_no_const,
        "objective_full": obj_no_const + const,
        "constant": const,
        "mip_start_used": mip_start_used,
    }
    mdl.end()
    return bvec, meta


def solve_sa(
    model: ExactQUBOModel,
    theta_state,
    u_prev,
    amb_window,
    pref_window,
    step_index=0,
    num_reads: Optional[int] = None,
    num_sweeps: Optional[int] = None,
    seed_offset: int = 0,
    label: Optional[str] = None,
):
    if not HAVE_OCEAN:
        raise RuntimeError("Install dwave-ocean-sdk before running Ocean SA")
    bqm = model.make_bqm(theta_state, u_prev, amb_window, pref_window)
    sampler = SimulatedAnnealingSampler()
    nr = model.cfg.sa_num_reads if num_reads is None else int(num_reads)
    ns = model.cfg.sa_num_sweeps if num_sweeps is None else int(num_sweeps)
    kwargs = {
        "num_reads": nr,
        "num_sweeps": ns,
        "seed": int(model.cfg.seed_sa + seed_offset + step_index),
        "randomize_order": model.cfg.sa_randomize_order,
    }
    if model.cfg.sa_beta_range is not None:
        kwargs["beta_range"] = tuple(model.cfg.sa_beta_range)
    tic = time.perf_counter()
    ss = sampler.sample(bqm, **kwargs)
    wall = time.perf_counter() - tic
    best = ss.first
    bvec = np.array([int(best.sample[v]) for v in range(model.DB)], np.int8)
    h, const = model.compute_h_and_constant(theta_state, u_prev, amb_window, pref_window)
    # best.energy is the no-constant BQM objective.
    meta = {
        "backend": label or f"Ocean SA ({nr} reads, {ns} sweeps)",
        "wall_time_s": float(wall),
        "bqm_energy_no_constant": float(best.energy),
        "objective_full": float(best.energy + const),
        "constant": float(const),
        "sampleset_info": dict(getattr(ss, "info", {})),
    }
    return bvec, meta


def baseline_metrics(model: ExactQUBOModel, context: dict, pref: np.ndarray, flex_request: np.ndarray) -> dict:
    T = int(context["T"])
    theta_hist = np.asarray(context["baseline_theta"][:T+1], float)
    actions = np.asarray(context["baseline_u"][:T], np.int8)
    p = np.asarray(context["P_base"][:T], float)
    dev = theta_hist[1:] - model.TH_SET[None, :]
    outside = np.maximum(np.abs(dev) - model.cfg.comfort_half_band_C, 0.0)
    prev = np.vstack([context["u_prev0"], actions])
    switches = np.sum(np.abs(np.diff(prev, axis=0)), axis=0)

    real_c, real_p, real_s = [], [], []
    for t in range(T):
        _, jc, jp, js, _ = model.realized_step_cost(theta_hist[t+1], actions[t], prev[t], pref[t])
        real_c.append(jc); real_p.append(jp); real_s.append(js)
    real_c = np.asarray(real_c); real_p = np.asarray(real_p); real_s = np.asarray(real_s)

    flex_del = np.maximum(p - context["P_base"][:T], 0.0)  # identically zero by definition
    flex_served = np.minimum(flex_del, flex_request[:T])
    req_kwh = float(np.sum(flex_request[:T]) * model.cfg.dt_hours)
    return {
        "label": "Thermostat baseline",
        "theta_hist": theta_hist,
        "first_actions": actions,
        "Pagg_seq": p,
        "realized_comfort_seq": real_c,
        "realized_tracking_seq": real_p,
        "realized_switch_seq": real_s,
        "realized_cost_seq": real_c + real_p + real_s,
        "realized_cost_total": float(np.sum(real_c + real_p + real_s)),
        "tracking_RMSE_kW": float(np.sqrt(np.mean((pref[:T] - p) ** 2))),
        "temp_RMSE_C": float(np.sqrt(np.mean(dev ** 2))),
        "max_abs_temp_dev_C": float(np.max(np.abs(dev))),
        "fraction_outside_comfort_band": float(np.mean(np.abs(dev) > model.cfg.comfort_half_band_C)),
        "degree_minutes_outside_per_home": float(np.sum(outside) * model.cfg.dt_hours * 60.0 / model.NL),
        "requested_flex_kWh": req_kwh,
        "served_flex_kWh": float(np.sum(flex_served) * model.cfg.dt_hours),
        "flex_delivery_fraction": 0.0 if req_kwh > 0 else np.nan,
        "extra_energy_above_baseline_kWh": 0.0,
        "under_delivery_kWh": req_kwh,
        "overshoot_above_request_kWh": 0.0,
        "switches_per_home_hour": float(np.sum(switches) / (model.NL * T * model.cfg.dt_hours)),
    }


def simulate_closed_loop(
    model: ExactQUBOModel,
    context: dict,
    pref: np.ndarray,
    flex_request: np.ndarray,
    solver_fn: Callable,
    label: str,
) -> dict:
    T = int(context["T"])
    N = model.N
    theta = np.asarray(context["theta0"], float).copy()
    u_prev = np.asarray(context["u_prev0"], np.int8).copy()
    theta_hist = np.empty((T+1, model.NL), float); theta_hist[0] = theta
    Pagg = np.empty(T); H = np.empty(T); Hc = np.empty(T); Hp = np.empty(T); Hs = np.empty(T)
    Jreal = np.empty(T); Jrc = np.empty(T); Jrp = np.empty(T); Jrs = np.empty(T)
    rd = np.empty(T); ra = np.empty(T); wall = np.empty(T)
    actions = np.empty((T, model.NL), np.int8)
    plans, metadata = [], []

    for t in range(T):
        aw = np.asarray(context["theta_amb"][t:t+N], float)
        pw = np.asarray(pref[t:t+N], float)
        bv, meta = solver_fn(theta.copy(), u_prev.copy(), aw, pw, step_index=t)
        bv = np.asarray(bv, np.int8)
        if bv.shape != (model.DB,):
            raise ValueError(f"Solver returned {bv.shape}; expected {(model.DB,)}")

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
        actions[t] = u0; plans.append(bv.copy()); metadata.append(meta)

        theta = theta_next
        theta_hist[t+1] = theta
        u_prev = u0

    dev = theta_hist[1:] - model.TH_SET[None, :]
    outside = np.maximum(np.abs(dev) - model.cfg.comfort_half_band_C, 0.0)
    flex_del = np.maximum(Pagg - np.asarray(context["P_base"][:T], float), 0.0)
    flex_req = np.asarray(flex_request[:T], float)
    flex_served = np.minimum(flex_del, flex_req)
    requested_kwh = float(np.sum(flex_req) * model.cfg.dt_hours)
    served_kwh = float(np.sum(flex_served) * model.cfg.dt_hours)
    switches = np.sum(np.abs(np.diff(np.vstack([context["u_prev0"], actions]), axis=0)), axis=0)

    return {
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
        "plans": plans,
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


def result_summary_row(result: dict, method: Optional[str] = None) -> dict:
    out = {
        "Method": method or result.get("label", ""),
        "sum_horizon_objective": result.get("sum_horizon_objective", np.nan),
        "realized_cost_total": result.get("realized_cost_total", np.nan),
        "tracking_RMSE_kW": result.get("tracking_RMSE_kW", np.nan),
        "temp_RMSE_C": result.get("temp_RMSE_C", np.nan),
        "max_abs_temp_dev_C": result.get("max_abs_temp_dev_C", np.nan),
        "fraction_outside_comfort_band": result.get("fraction_outside_comfort_band", np.nan),
        "degree_minutes_outside_per_home": result.get("degree_minutes_outside_per_home", np.nan),
        "requested_flex_kWh": result.get("requested_flex_kWh", np.nan),
        "served_flex_kWh": result.get("served_flex_kWh", np.nan),
        "flex_delivery_fraction": result.get("flex_delivery_fraction", np.nan),
        "extra_energy_above_baseline_kWh": result.get("extra_energy_above_baseline_kWh", np.nan),
        "under_delivery_kWh": result.get("under_delivery_kWh", np.nan),
        "overshoot_above_request_kWh": result.get("overshoot_above_request_kWh", np.nan),
        "switches_per_home_hour": result.get("switches_per_home_hour", np.nan),
    }
    wall = np.asarray(result.get("wall_seq", []), float)
    out["avg_wall_time_s"] = float(np.nanmean(wall)) if wall.size and np.isfinite(wall).any() else np.nan
    rd = np.asarray(result.get("r_dyn_seq", []), float)
    ra = np.asarray(result.get("r_agg_seq", []), float)
    out["max_r_dyn"] = float(np.nanmax(rd)) if rd.size else np.nan
    out["max_r_agg"] = float(np.nanmax(ra)) if ra.size else np.nan
    return out


def solver_step_diagnostics(result: dict, timestamps: Iterable) -> pd.DataFrame:
    rows = []
    for t, meta in enumerate(result.get("metadata", [])):
        row = {
            "step": t,
            "timestamp": list(timestamps)[t],
            "method": result.get("label", ""),
            "wall_time_s": meta.get("wall_time_s", np.nan),
            "solve_status": meta.get("solve_status", ""),
            "solve_status_code": meta.get("solve_status_code", np.nan),
            "best_bound_no_constant": meta.get("best_bound_no_constant", np.nan),
            "best_bound_full": meta.get("best_bound_full", np.nan),
            "mip_relative_gap": meta.get("mip_relative_gap", np.nan),
            "objective_full_reported": meta.get("objective_full", np.nan),
            "mip_start_used": meta.get("mip_start_used", False),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def export_common_instance_bank(
    model: ExactQUBOModel,
    context: dict,
    pref: np.ndarray,
    out_path: str | Path,
    n_snapshots: int = 12,
):
    """Export identical BQMs from the uncontrolled baseline state trajectory.

    Using the thermostat baseline rather than a CPLEX/SA trajectory prevents the benchmark
    instance set from being solver-dependent.
    """
    T = int(context["T"])
    if n_snapshots < 2:
        indices = np.array([int(np.argmax(pref[:T] - context["P_base"][:T]))], int)
    else:
        indices = np.unique(np.round(np.linspace(0, T-1, n_snapshots)).astype(int))
        peak = int(np.argmax(pref[:T] - context["P_base"][:T]))
        indices = np.unique(np.concatenate([indices, [peak]])).astype(int)
    linear_bank, const_bank = [], []
    for t in indices:
        theta_state = np.asarray(context["baseline_theta"][t], float)
        u_prev = np.asarray(context["u_prev0"] if t == 0 else context["baseline_u"][t-1], np.int8)
        h, c = model.compute_h_and_constant(theta_state, u_prev, context["theta_amb"][t:t+model.N], pref[t:t+model.N])
        linear_bank.append(model.LINEAR_STATIC + h)
        const_bank.append(c)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        snapshot_steps=indices,
        snapshot_timestamps=np.asarray([str(context["timestamps"][t]) for t in indices]),
        linear_bank=np.asarray(linear_bank, float),
        constant_bank=np.asarray(const_bank, float),
        edge_u=model.EDGE_U,
        edge_v=model.EDGE_V,
        edge_bias=model.EDGE_BIAS,
        N_L=model.NL,
        N=model.N,
        d_b=model.DB,
        logical_degree=model.logical_degree,
        source_state_trajectory="uncontrolled_thermostat_baseline",
    )
    return indices


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump_json(obj: dict, path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=2, default=str)


__all__ = [
    "ModelConfig", "ARCHETYPES", "HAVE_DOCPLEX", "HAVE_OCEAN",
    "generate_fleet", "thermostat_rollout", "load_event_context",
    "build_flexibility_reference", "ExactQUBOModel", "solve_cplex", "solve_sa",
    "baseline_metrics", "simulate_closed_loop", "result_summary_row",
    "solver_step_diagnostics", "export_common_instance_bank", "sha256_file", "dump_json",
    "asdict", "replace",
]
