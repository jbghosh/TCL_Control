"""Rebuild every manuscript figure from the archived results.

Run from anywhere:

    python make_manuscript_figures.py --root /path/to/TCL_Control

The script reads only archived files. It never calls CPLEX, simulated annealing or
D-Wave. It writes all PDF figures to ``manuscript_figures_pdf/`` and writes every
derived number quoted in the manuscript to ``manuscript_figures_pdf/manuscript_numbers.json``.

Inputs (all relative to the repository root)
    prepared_ireland_data/                 grid, weather and event windows
    publication_retuning/                  lambda, rho and alpha study (notebook 02B)
    publication_final_results_retuned/     thermostat, CPLEX and SA closed loops (notebook 03B)
    publication_dwave_hybrid_results/      216-job D-Wave Leap hybrid campaign (notebook 05)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
import matplotlib.dates as mdates

# ----------------------------------------------------------------------------
# Global style: large, consistent, colour-blind-safe (Okabe-Ito palette)
# ----------------------------------------------------------------------------
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.linewidth": 1.0,
    "xtick.labelsize": 11.5,
    "ytick.labelsize": 11.5,
    "legend.fontsize": 10.5,
    "legend.frameon": False,
    "lines.linewidth": 1.8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "figure.dpi": 150,
}
mpl.rcParams.update(STYLE)

C_BASE = "#6E6E6E"    # thermostat baseline
C_REF = "#111111"     # reference / request
C_CPLEX = "#E69F00"   # CPLEX
C_SA = "#0072B2"      # simulated annealing
C_DW = "#C1272D"      # D-Wave hybrid (crimson)
C_SNSP = "#7B5EA7"    # SNSP
C_GOOD = "#009E73"    # comfort-preserving / ceiling
METHOD_COLOR = {"Thermostat baseline": C_BASE, "CPLEX": C_CPLEX, "SA": C_SA,
                "D-Wave Leap hybrid BQM": C_DW}
METHOD_LABEL = {"Thermostat baseline": "Thermostat", "CPLEX": "CPLEX (30 s)",
                "SA": "Simulated annealing", "D-Wave Leap hybrid BQM": "D-Wave hybrid (30 s)"}
EVENTS = ["high_snsp", "wind_ramp", "neutral_control"]
EVENT_LABEL = {"high_snsp": "High SNSP", "wind_ramp": "Wind ramp", "neutral_control": "Low activation"}
ARCH_LABEL = {
    "A_pre1990_semi": "Pre-1990 semi-detached",
    "B_retrofit_semi": "Retrofitted semi-detached",
    "C_pre1990_detached": "Pre-1990 detached",
    "D_terraced": "Terraced",
    "E_apartment": "Apartment",
}
DT_H = 5.0 / 60.0
FULL_W = 7.2  # inches; matches a one-column journal text width after scaling


def panel_letter(ax, letter, title="", **_):
    """Left-aligned bold panel title such as '(a) Fleet power'."""
    ax.set_title(f"({letter})  {title}".rstrip(), loc="left", fontsize=12.5, fontweight="bold")


def two_line(groups):
    return [g.replace(" ", "\n", 1) for g in groups]


SHOW_INLINE = False  # set True in a notebook to display each figure after saving


def save(fig, out_dir: Path, name: str):
    path = out_dir / f"{name}.pdf"
    fig.savefig(path)
    print("wrote", path.name)
    if SHOW_INLINE:
        plt.show()
    else:
        plt.close(fig)


# ----------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------
class Archive:
    def __init__(self, root: Path):
        self.root = root
        self.prep = root / "prepared_ireland_data"
        self.final = root / "publication_final_results_retuned"
        self.dw = root / "publication_dwave_hybrid_results"
        self.retune = root / "publication_retuning"
        self.summary = pd.read_csv(self.dw / "all_events_solver_summary_with_dwave.csv")
        self.fleet = pd.read_csv(self.final / "fleet_parameters_publication.csv")
        self.manifest = json.loads((self.final / "final_run_manifest.json").read_text())
        self.events = pd.read_csv(self.prep / "event_windows.csv", parse_dates=["start", "end"])

    def s(self, event):
        return self.summary[self.summary.event == event].set_index("Method")

    def trace(self, event):
        tr = pd.read_csv(self.dw / event / "receding_horizon_trace_with_dwave.csv",
                         parse_dates=["timestamp"])
        return tr

    def traj(self, event):
        c = np.load(self.final / event / "closed_loop_trajectories.npz", allow_pickle=True)
        d = np.load(self.dw / event / "closed_loop_trajectories_dwave_hybrid.npz", allow_pickle=True)
        return c, d

    def timing(self):
        rows = []
        for ev in EVENTS:
            d = pd.read_csv(self.dw / ev / "solver_step_diagnostics_dwave_hybrid.csv")
            for _, r in d.iterrows():
                info = json.loads(r["sampleset_info_json"])
                rows.append({
                    "event": ev, "step": int(r["step"]), "wall_time_s": float(r["wall_time_s"]),
                    "run_time_s": float(info["run_time"]) / 1e6,
                    "charge_time_s": float(info["charge_time"]) / 1e6,
                    "qpu_access_time_s": float(info["qpu_access_time"]) / 1e6,
                    "objective_full": float(r["objective_full_reported"]),
                })
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Figure 1: framework overview (also usable as graphical abstract)
# ----------------------------------------------------------------------------
def fig_overview(A: Archive, out: Path, nums: dict):
    fig = plt.figure(figsize=(FULL_W, 3.15))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")
    boxes = [
        ("Grid data", "#56B4E9",
         ["EirGrid SNSP,", "wind, demand", "Met Éireann", "February 2024"]),
        ("Home physics", "#009E73",
         ["50 Irish homes", "5 archetypes", "RC thermal model", "On/off control"]),
        ("Exact MPC", "#0072B2",
         ["States removed", "in closed form", "600 bits", "0 penalties"]),
        ("Hybrid solver", C_DW,
         ["D-Wave Leap", "every 5 minutes", "216 live solves", "~1 s QPU each"]),
        ("Flexibility", "#7B5EA7",
         [f"{nums['high_dw_served_kWh']:.1f} kWh served", "0 band violations", "Lowest cost", "of all solvers"]),
    ]
    n = len(boxes)
    gap = 3.2
    margin = 0.8
    w = (100 - 2 * margin - (n - 1) * gap) / n
    y0, h = 10.0, 31.0
    centers = []
    for k, (title, col, lines) in enumerate(boxes):
        x0 = margin + k * (w + gap)
        centers.append(x0 + w / 2)
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.2,rounding_size=1.5",
                                    linewidth=1.5, edgecolor=col, facecolor="white"))
        ax.add_patch(FancyBboxPatch((x0, y0 + h - 7.0), w, 7.0,
                                    boxstyle="round,pad=0.2,rounding_size=1.5", linewidth=0, facecolor=col))
        ax.text(x0 + w / 2, y0 + h - 3.5, title, ha="center", va="center", fontsize=10.2,
                fontweight="bold", color="white")
        for j, line in enumerate(lines):
            ax.text(x0 + w / 2, y0 + h - 11.6 - j * 4.9, line, ha="center", va="center",
                    fontsize=9.3, color="#1a1a1a")
        ax.text(x0 + 1.3, y0 + 1.5, str(k + 1), fontsize=9.5, color=col, fontweight="bold")
        if k < n - 1:
            ax.add_patch(FancyArrowPatch((x0 + w + 0.4, y0 + h / 2), (x0 + w + gap - 0.4, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=14, linewidth=1.8, color="#333333"))
    xa, xb = centers[3], centers[2]
    ax.add_patch(FancyArrowPatch((xa, y0 - 0.5), (xb, y0 - 0.5), connectionstyle="arc3,rad=-0.45",
                                 arrowstyle="-|>", mutation_scale=14, linewidth=1.6, color="#333333"))
    ax.text((xa + xb) / 2, 1.3, "measure, apply first step, re-plan", ha="center", va="center",
            fontsize=9.6, style="italic", color="#333333")
    save(fig, out, "fig_overview")


# ----------------------------------------------------------------------------
# Graphical abstract (separate submission file, readable at 13 cm width)
# ----------------------------------------------------------------------------
def graphical_abstract(A: Archive, out: Path, nums: dict):
    W, H = 5.2, 2.95
    fig = plt.figure(figsize=(W, H))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 100); bg.set_ylim(0, 100); bg.axis("off")
    bg.text(50, 94, "Heat pumps as a comfort-safe grid battery", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#1a1a1a")
    cols = ["#56B4E9", "#0072B2", C_DW]
    titles = ["Real grid, real homes", "Exact binary MPC", "Flexibility delivered"]
    lines = [["EirGrid wind, demand", "and SNSP, Feb 2024", "50 Irish homes,", "5 archetypes"],
             ["States removed exactly", "600 bits, 0 penalties", "D-Wave hybrid solver", "every 5 minutes"],
             None]
    x0s, w, y0, h = [2, 35.5, 69], 29, 26, 58
    for k in range(3):
        x0 = x0s[k]
        bg.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.3,rounding_size=2",
                                    lw=1.4, edgecolor=cols[k], facecolor="white"))
        bg.add_patch(FancyBboxPatch((x0, y0 + h - 11), w, 11, boxstyle="round,pad=0.3,rounding_size=2",
                                    lw=0, facecolor=cols[k]))
        bg.text(x0 + w / 2, y0 + h - 5.5, titles[k], ha="center", va="center", fontsize=8.6,
                fontweight="bold", color="white")
        if lines[k]:
            for j, t in enumerate(lines[k]):
                bg.text(x0 + w / 2, y0 + h - 18 - j * 9.2, t, ha="center", va="center", fontsize=8.0)
        if k < 2:
            bg.add_patch(FancyArrowPatch((x0 + w + 0.6, y0 + h / 2), (x0s[k + 1] - 0.6, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=11, lw=1.5, color="#333333"))
    # mini plot of delivered flexibility in the high-SNSP event
    tr = A.trace("high_snsp")
    axm = fig.add_axes([(x0s[2] + 5.0) / 100, (y0 + 5) / 100, (w - 7.0) / 100, (h - 20) / 100])
    hrs = np.arange(len(tr)) * DT_H
    axm.fill_between(hrs, 0, tr.flex_request_kW, color="#BBBBBB", alpha=0.5, lw=0, label="request")
    axm.plot(hrs, np.maximum(tr.Pagg_DWave_hybrid_kW - tr.P_base_kW, 0), color=C_DW, lw=1.3, label="served")
    axm.set_xticks([0, 3, 6]); axm.set_xticklabels(["0 h", "3 h", "6 h"], fontsize=6.8)
    axm.set_yticks([0, 5, 10]); axm.tick_params(axis="y", labelsize=6.8, pad=1)
    axm.tick_params(axis="x", pad=1)
    axm.set_ylabel("kW", fontsize=7, labelpad=1)
    axm.legend(fontsize=6.5, loc="upper right", handlelength=1.2, borderaxespad=0.2)
    axm.grid(alpha=0.2)
    stats = [(f"{nums['high_dw_served_kWh']:.1f} kWh", "served in a 6-h event"),
             ("0", "comfort violations"),
             (f"~{nums['scale_mean_MW']:.0f} MW", "at Ireland's 2030 target")]
    for k, (big, small) in enumerate(stats):
        cx = 18 + k * 32
        bg.text(cx, 14, big, ha="center", va="center", fontsize=12, fontweight="bold", color=C_DW)
        bg.text(cx, 5.5, small, ha="center", va="center", fontsize=7.8, color="#333333")
    fig.savefig(out / "graphical_abstract.pdf")
    fig.savefig(out / "graphical_abstract.png", dpi=320)
    if SHOW_INLINE:
        plt.show()
    else:
        plt.close(fig)
    print("wrote graphical_abstract.pdf/.png")


# ----------------------------------------------------------------------------
# Figure 2: event selection from the full month
# ----------------------------------------------------------------------------
def fig_events(A: Archive, out: Path):
    grid = pd.read_csv(A.prep / "ireland_grid_weather_5min.csv", parse_dates=["timestamp"])
    ev_col = {"high_snsp": C_DW, "wind_ramp": C_SA, "neutral_control": C_GOOD}
    fig, axes = plt.subplots(3, 1, figsize=(FULL_W, 6.4), sharex=True, constrained_layout=True)
    axes[0].plot(grid.timestamp, grid.snsp_pct, color="#333333", lw=1.0)
    axes[0].axhline(60, ls="--", lw=1.1, color="#555555")
    axes[0].axhline(75, ls="--", lw=1.1, color="#555555")
    axes[0].axhline(70, ls=":", lw=1.6, color=C_DW)
    axes[0].set_ylabel("SNSP [%]")
    axes[0].set_ylim(10, 100)
    axes[1].plot(grid.timestamp, grid.demand_MW / 1e3, color="#333333", lw=1.0, label="Demand")
    axes[1].plot(grid.timestamp, grid.wind_MW / 1e3, color=C_SA, lw=1.0, label="Wind")
    axes[1].set_ylabel("Power [GW]")
    axes[1].set_ylim(0, 8.3)
    axes[2].plot(grid.timestamp, grid.theta_amb_C, color="#333333", lw=1.0)
    axes[2].set_ylabel("Outdoor [°C]")
    for _, r in A.events.iterrows():
        for ax in axes:
            ax.axvspan(r.start, r.end, color=ev_col[r.event], alpha=0.38, lw=0)
    panel_letter(axes[0], "a", "System non-synchronous penetration")
    panel_letter(axes[1], "b", "System demand and wind generation")
    panel_letter(axes[2], "c", "Dublin Airport air temperature")
    h_ev = [Patch(color=ev_col[e], alpha=0.55, label=EVENT_LABEL[e]) for e in EVENTS]
    h_ln = [Line2D([], [], ls="--", color="#555555", label=r"Activation bounds $S_0$, $S_1$"),
            Line2D([], [], ls=":", color=C_DW, lw=1.6, label="70 % selection threshold")]
    axes[0].legend(handles=h_ev + h_ln, ncol=3, loc="upper left", fontsize=9.6)
    axes[1].legend(loc="upper right", ncol=2)
    axes[2].set_xlim(grid.timestamp.min(), grid.timestamp.max())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[2].xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 5, 9, 13, 17, 21, 25, 29]))
    save(fig, out, "fig_events")


# ----------------------------------------------------------------------------
# Figure 3: analytical QUBO structure
# ----------------------------------------------------------------------------
def build_J(A: Archive):
    sys.path.insert(0, str(A.root))
    from hp_qubo_publication_core import ModelConfig, ExactQUBOModel
    cfg = ModelConfig(**A.manifest["model_config"])
    model = ExactQUBOModel(A.fleet, cfg)
    N, NL, DB = model.N, model.NL, model.DB
    D = np.eye(N) - np.eye(N, k=-1)
    J = np.zeros((DB, DB))
    for i in range(NL):
        J[i * N:(i + 1) * N, i * N:(i + 1) * N] = (
            cfg.Q * (model.B1_BLOCKS[i].T @ model.B1_BLOCKS[i]) + cfg.rho_switch * (D.T @ D))
    J += cfg.lam * np.kron(np.outer(model.P, model.P), np.eye(N))
    return 0.5 * (J + J.T), model, cfg, D


def fig_qubo_structure(A: Archive, out: Path, J, model):
    N, NL, DB = model.N, model.NL, model.DB
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 3.05), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1, 1.22, 1.35]))
    ax0, ax1, ax2 = axes
    pattern = (np.abs(J) > 0).astype(float)
    np.fill_diagonal(pattern, 0)
    ax0.imshow(pattern, cmap="Greys", interpolation="nearest", vmin=0, vmax=1.4)
    ax0.set_xticks([0, 300, 599]); ax0.set_yticks([0, 300, 599])
    ax0.grid(False)
    ax0.set_xlabel("Binary variable")
    panel_letter(ax0, "a", "All 600 bits")
    m = 3 * N
    sub = np.abs(J[:m, :m]).copy()
    sub[sub == 0] = np.nan
    np.fill_diagonal(sub, np.nan)
    im = ax1.imshow(np.log10(sub), cmap="viridis", interpolation="nearest")
    for b in range(1, 3):
        ax1.axhline(b * N - 0.5, color="#888888", lw=0.8)
        ax1.axvline(b * N - 0.5, color="#888888", lw=0.8)
    ax1.set_xticks([0, 12, 24, 35]); ax1.set_yticks([0, 12, 24, 35])
    ax1.grid(False)
    ax1.set_xlabel("Bit (3 homes)")
    cb = fig.colorbar(im, ax=ax1, fraction=0.05, pad=0.03)
    cb.set_label(r"$\log_{10}|J_{kl}|$", fontsize=11)
    cb.ax.tick_params(labelsize=10)
    panel_letter(ax1, "b", "Zoom")
    nls = np.arange(10, 201, 5)
    edges = nls * math.comb(N, 2) + N * nls * (nls - 1) / 2
    deg = nls + N - 2
    ax2.plot(nls, edges / 1e3, color=C_SA, lw=2.2)
    ax2.set_xlabel(r"Fleet size $N_{\rm L}$")
    ax2.set_ylabel(r"Edges $|E|$ [$10^3$]", color=C_SA)
    ax2.tick_params(axis="y", colors=C_SA)
    ax2b = ax2.twinx()
    ax2b.plot(nls, deg, color=C_DW, ls="--", lw=2.2)
    ax2b.set_ylabel("Logical degree $d$", color=C_DW)
    ax2b.tick_params(axis="y", colors=C_DW)
    ax2b.spines["right"].set_visible(True)
    ax2b.grid(False)
    e50 = NL * math.comb(N, 2) + N * math.comb(NL, 2)
    ax2.scatter([NL], [e50 / 1e3], s=70, color=C_SA, zorder=5, edgecolor="k")
    ax2b.scatter([NL], [NL + N - 2], s=70, color=C_DW, zorder=5, edgecolor="k")
    ax2.text(NL + 14, e50 / 1e3 + 2, "this study", fontsize=10)
    panel_letter(ax2, "c", r"Scaling, $N=12$")
    save(fig, out, "fig_qubo_structure")


# ----------------------------------------------------------------------------
# Figure 4 and S3: SNSP, fleet power and delivered flexibility
# ----------------------------------------------------------------------------
def _time_axis(ax):
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))


def _power_lines(ax, tr):
    t = tr.timestamp
    ax.plot(t, tr.P_base_kW, ls=":", lw=2.0, color=C_BASE, label="Thermostat baseline")
    ax.plot(t, tr.P_ref_kW, ls="-.", lw=1.8, color=C_REF, label="Flexibility reference")
    ax.plot(t, tr.Pagg_CPLEX_kW, lw=1.3, color=C_CPLEX, alpha=0.95, label="CPLEX (30 s)")
    ax.plot(t, tr.Pagg_SA_kW, lw=1.3, color=C_SA, alpha=0.95, label="Simulated annealing")
    ax.plot(t, tr.Pagg_DWave_hybrid_kW, lw=2.5, color=C_DW, label="D-Wave hybrid (30 s)")


def fig_power_flex(A: Archive, out: Path, event: str, name: str):
    tr = A.trace(event)
    t = tr.timestamp
    fig, axes = plt.subplots(3, 1, figsize=(FULL_W, 7.0), sharex=True, constrained_layout=True,
                             gridspec_kw=dict(height_ratios=[0.5, 1.3, 1.0]))
    ax = axes[0]
    ax.step(t, tr.snsp_pct, where="post", color=C_SNSP, lw=2.0)
    ax.axhline(60, ls="--", color="#555555", lw=1.0)
    ax.axhline(75, ls="--", color="#555555", lw=1.0)
    ax.set_ylabel("SNSP [%]")
    lo = min(58, tr.snsp_pct.min() - 2)
    ax.set_ylim(lo, 77)
    panel_letter(ax, "a", "Renewable share of the grid")
    ax = axes[1]
    _power_lines(ax, tr)
    ax.set_ylabel("Fleet power [kW]")
    ax.legend(ncol=3, loc="upper left", fontsize=9.8)
    yl = ax.get_ylim()
    ax.set_ylim(yl[0], yl[1] + 0.28 * (yl[1] - yl[0]))
    panel_letter(ax, "b", "Fleet power")
    ax = axes[2]
    ax.fill_between(t, 0, tr.flex_request_kW, color=C_REF, alpha=0.09)
    ax.plot(t, tr.flex_request_kW, ls="--", lw=1.8, color=C_REF, label="Requested uplift")
    base = tr.P_base_kW.to_numpy()
    for col, lab, c, lw in [("Pagg_CPLEX_kW", "CPLEX", C_CPLEX, 1.2), ("Pagg_SA_kW", "Simulated annealing", C_SA, 1.2),
                            ("Pagg_DWave_hybrid_kW", "D-Wave hybrid", C_DW, 2.4)]:
        ax.plot(t, np.maximum(tr[col].to_numpy() - base, 0.0), lw=lw, color=c, label=lab)
    ax.set_ylabel("Above baseline [kW]")
    ax.set_xlabel("Time of day")
    ax.legend(ncol=2, loc="upper left", fontsize=9.8)
    ax.set_ylim(0, max(tr.flex_request_kW.max(), 6) * 1.45)
    panel_letter(ax, "c", "Delivered upward flexibility")
    _time_axis(ax)
    save(fig, out, name)


def fig_power_only(A: Archive, out: Path, event: str, name: str):
    tr = A.trace(event)
    fig, ax = plt.subplots(figsize=(FULL_W, 3.4), constrained_layout=True)
    _power_lines(ax, tr)
    ax.set_ylabel("Fleet power [kW]")
    ax.set_xlabel("Time of day")
    ax.legend(ncol=3, loc="upper left", fontsize=9.8)
    yl = ax.get_ylim()
    ax.set_ylim(yl[0], yl[1] + 0.3 * (yl[1] - yl[0]))
    _time_axis(ax)
    save(fig, out, name)


# ----------------------------------------------------------------------------
# Figure 5: representative dwelling temperatures
# ----------------------------------------------------------------------------
def fig_temperatures(A: Archive, out: Path):
    c, d = A.traj("high_snsp")
    tr = A.trace("high_snsp")
    t0 = tr.timestamp.iloc[0]
    tt = pd.date_range(t0, periods=c["baseline_theta"].shape[0], freq="5min")
    sel = []
    for ar in A.fleet.archetype.drop_duplicates():
        ids = np.flatnonzero(A.fleet.archetype.to_numpy() == ar)
        sel.append(int(ids[len(ids) // 2]))
    fig, axes = plt.subplots(len(sel), 1, figsize=(FULL_W, 7.4), sharex=True, constrained_layout=True)
    for ax, i in zip(axes, sel):
        sp = float(c["theta_set_C"][i])
        ax.axhspan(sp - 1, sp + 1, color=C_GOOD, alpha=0.10, lw=0)
        ax.axhline(sp, color="#999999", lw=0.8)
        ax.plot(tt, c["baseline_theta"][:, i], ls=":", lw=1.6, color=C_BASE, label="Thermostat")
        ax.plot(tt, c["theta_CPLEX"][:, i], lw=1.1, color=C_CPLEX, alpha=0.95, label="CPLEX")
        ax.plot(tt, c["theta_SA"][:, i], lw=1.1, color=C_SA, alpha=0.95, label="Simulated annealing")
        ax.plot(tt, d["theta_DWave_hybrid"][:, i], lw=2.2, color=C_DW, label="D-Wave hybrid")
        ax.set_ylim(sp - 1.15, sp + 1.15)
        ax.set_yticks([round(sp - 1, 1), round(sp, 1), round(sp + 1, 1)])
        ax.text(0.005, 0.93, ARCH_LABEL.get(A.fleet.archetype.iloc[i], A.fleet.archetype.iloc[i]),
                transform=ax.transAxes, fontsize=10.5, va="top", fontweight="bold")
    axes[len(sel) // 2].set_ylabel("Indoor temperature [°C]")
    axes[0].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    _time_axis(axes[-1])
    axes[-1].set_xlabel("Time of day (2 February 2024)")
    save(fig, out, "fig_highsnsp_temperatures")


# ----------------------------------------------------------------------------
# Figure 6: cross-event summary
# ----------------------------------------------------------------------------
def _bars(ax, groups, series, colors, labels, width=0.2):
    x = np.arange(len(groups))
    k = len(series)
    for j, (vals, col, lab) in enumerate(zip(series, colors, labels)):
        pos = x + (j - (k - 1) / 2) * width
        ax.bar(pos, vals, width, color=col, label=lab, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(two_line(groups))
    ax.grid(axis="x", visible=False)
    return x


def fig_cross_event(A: Archive, out: Path):
    methods = ["CPLEX", "SA", "D-Wave Leap hybrid BQM"]
    groups = [EVENT_LABEL[e] for e in EVENTS]
    fig, axes = plt.subplots(2, 2, figsize=(FULL_W, 6.2), constrained_layout=True)
    req = [A.s(e).loc["SA", "requested_flex_kWh"] for e in EVENTS]
    ser = [[A.s(e).loc[m, "served_flex_kWh"] for e in EVENTS] for m in methods]
    _bars(axes[0, 0], groups, [req] + ser, ["#BBBBBB", C_CPLEX, C_SA, C_DW],
          ["Requested", "CPLEX", "SA", "D-Wave"])
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Energy [kWh]")
    axes[0, 0].legend(ncol=2, fontsize=9.6, loc="upper right")
    axes[0, 0].set_ylim(0.3, 600)
    panel_letter(axes[0, 0], "a", "Requested and served")
    allm = ["Thermostat baseline"] + methods
    cols = [C_BASE, C_CPLEX, C_SA, C_DW]
    labs = ["Thermostat", "CPLEX", "SA", "D-Wave"]
    cost = [[A.s(e).loc[m, "realized_cost_total"] / 1e6 for e in EVENTS] for m in allm]
    _bars(axes[0, 1], groups, cost, cols, labs)
    axes[0, 1].set_ylabel(r"Realized cost [$10^6$]")
    axes[0, 1].legend(ncol=2, fontsize=9.6, loc="upper right")
    axes[0, 1].set_ylim(0, 16.5)
    panel_letter(axes[0, 1], "b", "Closed-loop cost")
    mdev = [[A.s(e).loc[m, "max_abs_temp_dev_C"] for e in EVENTS] for m in allm]
    _bars(axes[1, 0], groups, mdev, cols, labs)
    axes[1, 0].axhline(1.0, ls="--", color="k", lw=1.3)
    axes[1, 0].text(-0.45, 1.03, "comfort-band edge", ha="left", va="bottom", fontsize=9.6)
    axes[1, 0].set_ylabel(r"Max $|\theta-\theta^{\rm set}|$ [°C]")
    axes[1, 0].set_ylim(0, 1.45)
    panel_letter(axes[1, 0], "c", "Worst comfort deviation")
    sw = [[A.s(e).loc[m, "switches_per_home_hour"] for e in EVENTS] for m in allm]
    _bars(axes[1, 1], groups, sw, cols, labs)
    axes[1, 1].set_ylabel(r"Switches home$^{-1}$ h$^{-1}$")
    axes[1, 1].set_ylim(0, 4.2)
    panel_letter(axes[1, 1], "d", "Compressor cycling")
    save(fig, out, "fig_cross_event")


# ----------------------------------------------------------------------------
# Figure 7: solver quality on identical models and in closed loop
# ----------------------------------------------------------------------------
def common_initial(A: Archive):
    rows = []
    for ev in EVENTS:
        tr = pd.read_csv(A.final / ev / "receding_horizon_trace.csv")
        dd = pd.read_csv(A.dw / ev / "solver_step_diagnostics_dwave_hybrid.csv")
        D0 = float(dd.loc[dd.step == 0, "objective_full_reported"].iloc[0])
        rows.append({"event": ev, "DWave": D0, "SA": float(tr.loc[0, "Hhorizon_SA"]),
                     "CPLEX": float(tr.loc[0, "Hhorizon_CPLEX"])})
    return pd.DataFrame(rows)


def fig_solver_quality(A: Archive, out: Path, ci: pd.DataFrame):
    groups = [EVENT_LABEL[e] for e in EVENTS]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.5), constrained_layout=True)
    vals = [[100 * r[m] / r["DWave"] for _, r in ci.iterrows()] for m in ["DWave", "SA", "CPLEX"]]
    x = _bars(axes[0], groups, vals, [C_DW, C_SA, C_CPLEX], ["D-Wave", "SA", "CPLEX"], width=0.26)
    axes[0].axhline(100, color="k", lw=1.0, ls=":")
    axes[0].set_ylim(90, 170)
    axes[0].set_ylabel("Objective / D-Wave [%]")
    axes[0].legend(fontsize=9.8, loc="upper left")
    for j, v in enumerate(vals[2]):
        axes[0].text(x[j] + 0.26, v + 1.2, f"+{v - 100:.0f}%", ha="center", fontsize=10)
    panel_letter(axes[0], "a", "Identical model at $t=0$")
    red = []
    for ev in EVENTS:
        s = A.s(ev)
        red.append([100 * (1 - s.loc[m, "realized_cost_total"] / s.loc["CPLEX", "realized_cost_total"])
                    for m in ["SA", "D-Wave Leap hybrid BQM"]])
    red = np.array(red)
    x = _bars(axes[1], groups, [red[:, 0], red[:, 1]], [C_SA, C_DW], ["SA", "D-Wave"], width=0.34)
    for j, v in enumerate(red[:, 1]):
        axes[1].text(x[j] + 0.17, v + 0.9, f"{v:.1f}%", ha="center", fontsize=10, color=C_DW,
                     fontweight="bold")
    axes[1].set_ylabel("Cost cut vs CPLEX [%]")
    axes[1].set_ylim(0, 58)
    axes[1].legend(fontsize=9.8, loc="upper left")
    panel_letter(axes[1], "b", "Closed-loop cost")
    save(fig, out, "fig_solver_quality")


# ----------------------------------------------------------------------------
# Figure 8: hybrid timing and QPU participation
# ----------------------------------------------------------------------------
def fig_hybrid_timing(A: Archive, out: Path, timing: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.35), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]
    off = 0
    for k, ev in enumerate(EVENTS):
        g = timing[timing.event == ev].sort_values("step")
        x = np.arange(len(g)) + off
        ax.plot(x, g.wall_time_s, color=C_BASE, lw=1.2, label="Client wall time" if k == 0 else None)
        ax.plot(x, g.run_time_s, color=C_SA, lw=2.2, label="Hybrid run time" if k == 0 else None)
        ax.plot(x, g.qpu_access_time_s, color=C_DW, lw=1.4, label="QPU access" if k == 0 else None)
        ax.text(off + 36, 0.33, EVENT_LABEL[ev], ha="center", fontsize=9.8, color="#333333")
        if k > 0:
            ax.axvline(off - 3, color="#AAAAAA", lw=0.8)
        off += len(g) + 6
    ax.set_yscale("log")
    ax.set_ylim(0.25, 900)
    ax.set_xlim(-2, off - 4)
    ax.set_xticks([])
    ax.set_xlabel("216 consecutive MPC steps")
    ax.set_ylabel("Time per decision [s]")
    ax.legend(loc="upper center", ncol=3, fontsize=9.4)
    panel_letter(ax, "a", "Every hybrid job")
    ax = axes[1]
    ax.hist(timing.qpu_access_time_s, bins=np.arange(0.45, 1.2001, 0.025), color=C_DW, alpha=0.9,
            edgecolor="white")
    m = timing.qpu_access_time_s.mean()
    ax.axvline(m, ls="--", color="k", lw=1.3)
    ax.text(m - 0.02, ax.get_ylim()[1] * 0.9, f"mean\n{m:.2f} s", ha="right", va="top", fontsize=10)
    ax.set_xlabel("QPU access per job [s]")
    ax.set_ylabel("Number of jobs")
    panel_letter(ax, "b", "QPU participation")
    save(fig, out, "fig_hybrid_timing")


# ----------------------------------------------------------------------------
# Figure 9: flexibility-comfort frontier
# ----------------------------------------------------------------------------
def fig_frontier(A: Archive, out: Path, E_max_per_C: float, E_req: float):
    r = pd.read_csv(A.retune / "retuning_results.csv")
    S = r[(r.stage.astype(str) == "A") & np.isclose(r.rho_over_lambda, 25.0)].sort_values("lambda_tracking")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.6), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.3, 1]))
    ax = axes[0]
    dgrid = np.linspace(0.7, 2.8, 100)
    ax.fill_between(dgrid, E_max_per_C * dgrid, 400, color="#E3E3E3", lw=0)
    ax.plot(dgrid, E_max_per_C * dgrid, ls=":", color=C_GOOD, lw=2.2, label=r"$E_{\max}(\delta)$")
    ax.axhline(E_req, ls="-.", color=C_REF, lw=1.5, label=r"$E_{\rm req}$")
    ax.axvline(1.0, ls="--", color="k", lw=1.1)
    ok = S.max_abs_temp_dev_C <= 1.0
    ax.plot(S.max_abs_temp_dev_C, S.served_flex_kWh, color="#444444", lw=1.3, zorder=2)
    ax.scatter(S.max_abs_temp_dev_C[~ok], S.served_flex_kWh[~ok], s=62, facecolor="white",
               edgecolor=C_DW, linewidth=1.8, zorder=3, label="Outside band")
    ax.scatter(S.max_abs_temp_dev_C[ok], S.served_flex_kWh[ok], s=80, color=C_SA, zorder=4,
               label="Inside band")
    for _, row in S.iterrows():
        off = (-14, -16) if row.lambda_tracking >= 10000 else (5, -13)
        ax.annotate(rf"{row.lambda_tracking:g}", (row.max_abs_temp_dev_C, row.served_flex_kWh),
                    textcoords="offset points", xytext=off, fontsize=9.4)
    ax.set_xlim(0.7, 2.8)
    ax.set_ylim(0, 130)
    ax.set_xlabel(r"Max $|\theta-\theta^{\rm set}|$ [°C]")
    ax.set_ylabel("Served uplift [kWh]")
    ax.legend(fontsize=9.2, loc="upper right")
    panel_letter(ax, "a", r"Frontier (labels: $\lambda$)")
    # Right axis: the same energy scaled to Ireland's 2030 target of 400,000 heat pumps.
    scale = 400_000 / 50 / 1000.0  # kWh for 50 homes -> MWh for 400,000 homes
    axn = ax.twinx()
    axn.set_ylim(ax.get_ylim()[0] * scale, ax.get_ylim()[1] * scale)
    axn.set_ylabel("Ireland 2030 [MWh/event]", color="#555555")
    axn.tick_params(axis="y", colors="#555555")
    axn.spines["right"].set_visible(True)
    axn.grid(False)
    ax = axes[1]
    ax.semilogx(S.lambda_over_Q, 100 * S.flex_delivery_fraction, marker="o", color=C_SA, lw=2.2, ms=7)
    ax.set_xlabel(r"Tracking-weight ratio $\lambda/Q$")
    ax.set_ylabel("Delivery [%]", color=C_SA)
    ax.tick_params(axis="y", colors=C_SA)
    ax.set_ylim(0, 100)
    axb = ax.twinx()
    axb.semilogx(S.lambda_over_Q, S.max_abs_temp_dev_C, marker="s", ls="--", color=C_DW, lw=2.0, ms=6)
    axb.axhline(1.0, ls=":", color="k", lw=1.2)
    axb.set_ylabel("Max deviation [°C]", color=C_DW)
    axb.tick_params(axis="y", colors=C_DW)
    axb.spines["right"].set_visible(True)
    axb.grid(False)
    axb.set_ylim(0, 3.0)
    panel_letter(ax, "b", "Trade-off")
    save(fig, out, "fig_frontier")
    return S


# ----------------------------------------------------------------------------
# Supplementary figures
# ----------------------------------------------------------------------------
def figS_cost_residuals(A: Archive, out: Path):
    tr = A.trace("high_snsp")
    t = tr.timestamp
    s = A.s("high_snsp")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.4), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.45, 1]))
    ax = axes[0]
    for col, lab, c, lw in [("Jreal_Thermostat_baseline", "Thermostat", C_BASE, 1.4), ("Jreal_CPLEX", "CPLEX", C_CPLEX, 1.2),
                            ("Jreal_SA", "SA", C_SA, 1.2), ("Jreal_DWave_hybrid", "D-Wave", C_DW, 2.1)]:
        ax.plot(t, tr[col] / 1e5, lw=lw, color=c, label=lab)
    ax.set_ylabel(r"One-step cost [$10^5$]")
    ax.set_xlabel("Time of day")
    ax.legend(ncol=4, fontsize=9.4, loc="upper left")
    ax.set_ylim(top=ax.get_ylim()[1] * 1.22)
    _time_axis(ax)
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    panel_letter(ax, "a", "Realized cost per step")
    ax = axes[1]
    methods = ["CPLEX", "SA", "D-Wave Leap hybrid BQM"]
    eq = pd.read_csv(A.final / "high_snsp" / "equivalence_tests.csv")
    rel = float((eq.abs_error / eq.H_direct.abs()).max())
    x = np.arange(3)
    w = 0.26
    ax.bar(x - w, [s.loc[m, "max_r_dyn"] for m in methods], w, color="#56B4E9", label=r"$r_{\rm dyn}$")
    ax.bar(x, [s.loc[m, "max_r_agg"] for m in methods], w, color="#0072B2", label=r"$r_{\rm agg}$")
    ax.bar(x + w, [rel] * 3, w, color="#7B5EA7", label="rel. objective")
    ax.axhline(1e-10, ls=":", color="k", lw=1.2)
    ax.text(-0.45, 1.6e-10, r"$10^{-10}$ threshold", ha="left", fontsize=9.6)
    ax.set_yscale("log")
    ax.set_ylim(1e-16, 1e-6)
    ax.set_xticks(x)
    ax.set_xticklabels(["CPLEX", "SA", "D-Wave"])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Max residual / error")
    ax.legend(fontsize=9.2, loc="upper right", ncol=1)
    panel_letter(ax, "b", "Exactness")
    save(fig, out, "figS_cost_residuals")
    return rel


def figS_spectrum(A: Archive, out: Path, J):
    w_exact = np.linalg.eigvalsh(J)
    Jf = J.copy()
    np.fill_diagonal(Jf, 0.0)
    w_fold = np.linalg.eigvalsh(Jf)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.3), constrained_layout=True)
    ax = axes[0]
    idx = np.arange(1, len(w_exact) + 1)
    ax.plot(idx, w_exact / 1e3, color=C_SA, lw=2.2, label=r"Exact $\mathbf{J}$")
    ax.plot(idx, w_fold / 1e3, color=C_DW, lw=2.0, ls="--", label="Diagonal folded")
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel(r"Eigenvalue [$10^3$]")
    ax.legend(fontsize=9.8, loc="upper left")
    panel_letter(ax, "a", "Ordered spectrum")
    ax = axes[1]
    nneg = int((w_fold < -1e-8).sum())
    bins = np.linspace(min(w_fold.min(), 0) / 1e3, w_exact.max() / 1e3, 70)
    ax.hist(w_fold / 1e3, bins=bins, color=C_DW, alpha=0.75, edgecolor="white", label="Diagonal folded")
    ax.hist(w_exact / 1e3, bins=bins, color=C_SA, alpha=0.6, edgecolor="white", label=r"Exact $\mathbf{J}$")
    ax.axvline(0, ls="--", color="k", lw=1.2)
    ax.set_xlabel(r"Eigenvalue [$10^3$]")
    ax.set_ylabel("Count")
    ax.text(0.97, 0.55, f"{nneg} of {len(w_fold)} negative\nafter folding", transform=ax.transAxes,
            ha="right", fontsize=10)
    ax.legend(fontsize=9.8, loc="upper right")
    panel_letter(ax, "b", "Histogram")
    save(fig, out, "figS_spectrum")
    return w_exact, w_fold


def figS_stageA(A: Archive, out: Path):
    r = pd.read_csv(A.retune / "retuning_results.csv")
    S = r[r.stage.astype(str) == "A"]
    fig, ax = plt.subplots(figsize=(FULL_W * 0.75, 3.4), constrained_layout=True)
    for kappa, c, mk in zip([25.0, 50.0, 100.0], [C_SA, C_CPLEX, C_GOOD], ["o", "s", "^"]):
        g = S[np.isclose(S.rho_over_lambda, kappa)].sort_values("lambda_over_Q")
        ax.semilogx(g.lambda_over_Q, 100 * g.flex_delivery_fraction, marker=mk, color=c, lw=1.8, ms=7,
                    label=rf"$\rho/\lambda={kappa:g}$")
    ax.set_xlabel(r"Tracking-weight ratio $\lambda/Q$")
    ax.set_ylabel("Delivery [%]")
    ax.legend(fontsize=10.5)
    save(fig, out, "figS_stageA")


def figS_stageB(A: Archive, out: Path):
    r = pd.read_csv(A.retune / "retuning_results.csv")
    B = r[r.stage.astype(str) == "B"].sort_values("alpha_flex")
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.3), constrained_layout=True)
    ax = axes[0]
    ax.plot(B.alpha_flex, B.max_abs_temp_dev_C, marker="o", color=C_DW, lw=2.0, ms=7, label="Max deviation")
    ax.plot(B.alpha_flex, B.temp_RMSE_C, marker="s", color=C_SA, lw=2.0, ms=6, label="Temperature RMSE")
    ax.axhline(1.0, ls="--", color="k", lw=1.2)
    ax.set_xlabel(r"Request fraction $\alpha$")
    ax.set_ylabel("Temperature [°C]")
    ax.legend(fontsize=9.8, loc="upper left")
    panel_letter(ax, "a", "Comfort")
    ax = axes[1]
    ax.plot(B.alpha_flex, B.switches_per_home_hour, marker="o", color=C_DW, lw=2.0, ms=7, label="MPC (SA)")
    ax.axhline(float(B.baseline_switches_per_home_hour.iloc[0]), ls=":", color=C_BASE, lw=1.8,
               label="Thermostat")
    ax.set_xlabel(r"Request fraction $\alpha$")
    ax.set_ylabel(r"Switches home$^{-1}$ h$^{-1}$")
    ax.set_ylim(1.0, 2.5)
    ax.legend(fontsize=9.8, loc="center right")
    panel_letter(ax, "b", "Compressor cycling")
    save(fig, out, "figS_stageB")


# ----------------------------------------------------------------------------
# Derived numbers quoted in the manuscript
# ----------------------------------------------------------------------------
def derived_numbers(A: Archive, J, model, cfg, D, timing, ci):
    f = A.fleet
    Cth, R, COP = f.C_kWh_per_K.to_numpy(), f.R_K_per_kW.to_numpy(), f.COP_nominal.to_numpy()
    n = {}
    n["fleet_R_range"] = [float(R.min()), float(R.max())]
    n["fleet_C_range"] = [float(Cth.min()), float(Cth.max())]
    n["fleet_COP_range"] = [float(COP.min()), float(COP.max())]
    n["fleet_Pth_range"] = [float(f.Pth_kW.min()), float(f.Pth_kW.max())]
    n["fleet_Pel_range"] = [float(f.P_el_kW.min()), float(f.P_el_kW.max())]
    n["fleet_Pel_total_kW"] = float(f.P_el_kW.sum())
    n["sum_C_kWh_per_K"] = float(Cth.sum())
    n["sum_invR_kW_per_K"] = float((1 / R).sum())
    E_store = float(np.sum(Cth / COP))
    E_loss = float(np.sum(6.0 / R / COP))
    n["E_max_storage_kWh"], n["E_max_loss_kWh"] = E_store, E_loss
    n["E_max_kWh_at_1C"] = E_store + E_loss
    n["E_max_per_0p1C_kWh"] = 0.1 * (E_store + E_loss)
    w = np.linalg.eigvalsh(J)
    n["J_lambda_min"], n["J_lambda_max"], n["J_condition"] = float(w[0]), float(w[-1]), float(w[-1] / w[0])
    n["J_weyl_bound"] = float(cfg.rho_switch * np.linalg.eigvalsh(D.T @ D)[0])
    n["edges"], n["degree"] = int(model.N_EDGES), int(model.logical_degree)
    for ev in EVENTS:
        s = A.s(ev)
        tr = A.trace(ev)
        base = tr.P_base_kW.to_numpy()
        req = tr.flex_request_kW.to_numpy()
        e = {}
        for col, key in [("Pagg_CPLEX_kW", "cplex"), ("Pagg_SA_kW", "sa"), ("Pagg_DWave_hybrid_kW", "dw")]:
            p = tr[col].to_numpy()
            d = p - base
            e[f"{key}_energy_kWh"] = float(p.sum() * DT_H)
            e[f"{key}_net_uplift_kWh"] = float(d.sum() * DT_H)
            e[f"{key}_mean_uplift_kW"] = float(d.mean())
            e[f"{key}_peak_uplift_kW"] = float(d.max())
            e[f"{key}_peak_power_kW"] = float(p.max())
            e[f"{key}_served_kWh"] = float(np.minimum(np.maximum(d, 0), req).sum() * DT_H)
        e["base_energy_kWh"] = float(base.sum() * DT_H)
        e["requested_kWh"] = float(req.sum() * DT_H)
        e["request_over_Emax"] = e["requested_kWh"] / n["E_max_kWh_at_1C"]
        c, dtj = A.traj(ev)
        tb = c["baseline_theta"]
        tset = c["theta_set_C"]
        th = dtj["theta_DWave_hybrid"]
        e["dw_mean_offset_C"] = float(np.mean(th[1:] - tset))
        e["base_mean_offset_C"] = float(np.mean(tb[1:] - tset))
        e["dw_stored_heat_end_kWh_el"] = float(np.sum(Cth * (th[-1] - tb[-1]) / COP))
        eqf = pd.read_csv(A.final / ev / "equivalence_tests.csv")
        e["max_rel_objective_error"] = float((eqf.abs_error / eqf.H_direct.abs()).max())
        e["max_r_dyn_all"] = float(s[["max_r_dyn"]].max().iloc[0])
        e["max_r_agg_all"] = float(s[["max_r_agg"]].max().iloc[0])
        for m, key in [("CPLEX", "cplex"), ("SA", "sa"), ("D-Wave Leap hybrid BQM", "dw")]:
            e[f"{key}_cost_vs_base_pct"] = float(100 * (s.loc[m, "realized_cost_total"] / s.loc["Thermostat baseline", "realized_cost_total"] - 1))
            e[f"{key}_wall_s"] = float(s.loc[m, "avg_wall_time_s"])
        e["dw_cost_red_vs_cplex_pct"] = float(100 * (1 - s.loc["D-Wave Leap hybrid BQM", "realized_cost_total"] / s.loc["CPLEX", "realized_cost_total"]))
        e["dw_cost_red_vs_sa_pct"] = float(100 * (1 - s.loc["D-Wave Leap hybrid BQM", "realized_cost_total"] / s.loc["SA", "realized_cost_total"]))
        e["dw_track_red_vs_base_pct"] = float(100 * (1 - s.loc["D-Wave Leap hybrid BQM", "tracking_RMSE_kW"] / s.loc["Thermostat baseline", "tracking_RMSE_kW"]))
        e["dw_cost_red_vs_base_pct"] = float(100 * (1 - s.loc["D-Wave Leap hybrid BQM", "realized_cost_total"] / s.loc["Thermostat baseline", "realized_cost_total"]))
        r0 = ci[ci.event == ev].iloc[0]
        e["t0_dw_vs_cplex_pct"] = float(100 * (1 - r0.DWave / r0.CPLEX))
        e["t0_dw_vs_sa_pct"] = float(100 * (1 - r0.DWave / r0.SA))
        cpx = pd.read_csv(A.final / ev / "solver_step_diagnostics.csv")
        e["cplex_median_gap"] = float(pd.to_numeric(cpx[cpx.method == "CPLEX"].mip_relative_gap, errors="coerce").median())
        n[ev] = e
    hs = n["high_snsp"]
    hs_s = A.s("high_snsp")
    n["high_dw_served_kWh"] = float(hs_s.loc["D-Wave Leap hybrid BQM", "served_flex_kWh"])
    n["stored_share_of_net"] = hs["dw_stored_heat_end_kWh_el"] / hs["dw_net_uplift_kWh"]
    homes_2030 = 400_000
    n["scale_mean_MW"] = hs["dw_mean_uplift_kW"] / 50 * homes_2030 / 1e3
    n["scale_peak_MW"] = hs["dw_peak_uplift_kW"] / 50 * homes_2030 / 1e3
    n["scale_served_MWh"] = hs["dw_served_kWh"] / 50 * homes_2030 / 1e3
    n["scale_net_MWh"] = hs["dw_net_uplift_kWh"] / 50 * homes_2030 / 1e3
    n["scale_Emax_MWh"] = n["E_max_kWh_at_1C"] / 50 * homes_2030 / 1e3
    n["timing"] = {
        "jobs": int(len(timing)),
        "run_time_mean_s": float(timing.run_time_s.mean()),
        "run_time_std_s": float(timing.run_time_s.std()),
        "qpu_mean_s": float(timing.qpu_access_time_s.mean()),
        "qpu_min_s": float(timing.qpu_access_time_s.min()),
        "qpu_max_s": float(timing.qpu_access_time_s.max()),
        "qpu_total_s": float(timing.qpu_access_time_s.sum()),
        "qpu_share_pct": float(100 * timing.qpu_access_time_s.sum() / timing.run_time_s.sum()),
        "run_time_total_min": float(timing.run_time_s.sum() / 60),
        "wall_mean_s": float(timing.wall_time_s.mean()),
        "wall_median_s": float(timing.wall_time_s.median()),
        "wall_max_s": float(timing.wall_time_s.max()),
        "sa_wall_mean_s": float(np.mean([n[e]["sa_wall_s"] for e in EVENTS])),
        "cplex_wall_mean_s": float(np.mean([n[e]["cplex_wall_s"] for e in EVENTS])),
    }
    n["timing"]["dw_over_sa_wall"] = n["timing"]["wall_mean_s"] / n["timing"]["sa_wall_mean_s"]
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    root = Path(args.root).resolve()
    out = Path(args.out).resolve() if args.out else root / "manuscript_figures_pdf"
    out.mkdir(parents=True, exist_ok=True)
    A = Archive(root)
    J, model, cfg, D = build_J(A)
    timing = A.timing()
    ci = common_initial(A)
    nums = derived_numbers(A, J, model, cfg, D, timing, ci)

    fig_overview(A, out, nums)
    graphical_abstract(A, out, nums)
    fig_events(A, out)
    fig_qubo_structure(A, out, J, model)
    fig_power_flex(A, out, "high_snsp", "fig_highsnsp_power_flex")
    fig_temperatures(A, out)
    fig_cross_event(A, out)
    fig_solver_quality(A, out, ci)
    fig_hybrid_timing(A, out, timing)
    fig_frontier(A, out, nums["E_max_kWh_at_1C"], nums["high_snsp"]["requested_kWh"])
    figS_cost_residuals(A, out)
    figS_spectrum(A, out, J)
    fig_power_flex(A, out, "wind_ramp", "figS_windramp")
    fig_power_only(A, out, "neutral_control", "figS_lowactivation")
    figS_stageA(A, out)
    figS_stageB(A, out)

    timing.to_csv(out / "dwave_hybrid_timing_parsed.csv", index=False)
    ci.to_csv(out / "common_initial_bqm_comparison.csv", index=False)
    (out / "manuscript_numbers.json").write_text(json.dumps(nums, indent=2))
    print(json.dumps(nums, indent=2))


if __name__ == "__main__":
    main()
