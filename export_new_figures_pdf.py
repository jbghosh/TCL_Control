"""Generate the two figures added in the restructured manuscript.

Run from the experiment repository root (the folder containing
publication_final_results_retuned/, publication_retuning/, prepared_ireland_data/
and hp_qubo_publication_core.py).

Writes into manuscript_figures_pdf/:
    fig8_flexibility_comfort_frontier.pdf
    fig9_spectral_structure.pdf

It also prints the numbers quoted in Table IV, Proposition 1 and Section IV so
they can be checked against the manuscript text.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from hp_qubo_publication_core import ModelConfig, ExactQUBOModel

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.bbox'] = 'tight'

ROOT = Path.cwd()
FINAL = ROOT / 'publication_final_results_retuned'
RETUNE = ROOT / 'publication_retuning'
OUT = ROOT / 'manuscript_figures_pdf'
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((FINAL / 'final_run_manifest.json').read_text())
CFG = ModelConfig(**manifest['model_config'])
fleet = pd.read_csv(FINAL / 'fleet_parameters_publication.csv')
model = ExactQUBOModel(fleet, CFG)
NL, N, DB = model.NL, model.N, model.DB

# ------------------------------------------------------------------
# Physical upward-flexibility ceiling (Section IV)
# ------------------------------------------------------------------
C = fleet.C_kWh_per_K.to_numpy(float)
R = fleet.R_K_per_kW.to_numpy(float)
COP = fleet.COP_nominal.to_numpy(float)
delta = CFG.comfort_half_band_C
T_event_h = 6.0

E_store = float(np.sum(C * delta / COP))
E_loss = float(np.sum((delta / R) * T_event_h / COP))
E_ceiling = E_store + E_loss

print('--- Section IV: physical upward-flexibility ceiling ---')
print(f'  sum C_i                 = {C.sum():.2f} kWh/K')
print(f'  sum 1/R_i               = {(1.0/R).sum():.3f} kW/K')
print(f'  storage term            = {E_store:.2f} kWh_el')
print(f'  sustained-loss term     = {E_loss:.2f} kWh_el')
print(f'  ceiling E_max           = {E_ceiling:.2f} kWh_el')
print(f'  high-SNSP request/E_max = {63.135887 / E_ceiling:.1%}')
print(f'  high-SNSP served/E_max  = {15.578797 / E_ceiling:.1%}')

# ------------------------------------------------------------------
# Spectral structure (Proposition 1)
# ------------------------------------------------------------------
D = np.eye(N) - np.eye(N, k=-1)
J = np.zeros((DB, DB))
for i in range(NL):
    blk = CFG.Q * (model.B1_BLOCKS[i].T @ model.B1_BLOCKS[i]) + CFG.rho_switch * (D.T @ D)
    J[i*N:(i+1)*N, i*N:(i+1)*N] = blk
J += CFG.lam * np.kron(np.outer(model.P, model.P), np.eye(N))
J = 0.5 * (J + J.T)

w_exact = np.linalg.eigvalsh(J)
J_folded = J.copy()
np.fill_diagonal(J_folded, 0.0)
w_folded = np.linalg.eigvalsh(J_folded)
rho_dtd_min = CFG.rho_switch * float(np.linalg.eigvalsh(D.T @ D)[0])

print('--- Proposition 1: spectral structure ---')
print(f'  lambda_min(J)           = {w_exact[0]:.6g}')
print(f'  lambda_max(J)           = {w_exact[-1]:.6g}')
print(f'  condition number        = {w_exact[-1]/w_exact[0]:.4g}')
print(f'  rho*lambda_min(D^T D)   = {rho_dtd_min:.4g}   (analytic lower bound)')
print(f'  folded lambda_min       = {w_folded[0]:.6g}')
print(f'  folded negative eigs    = {(w_folded < -1e-8).sum()} of {DB}')

# ------------------------------------------------------------------
# Figure 8: flexibility-comfort frontier
# ------------------------------------------------------------------
retune = pd.read_csv(RETUNE / 'retuning_results.csv')
A = retune[(retune.stage.astype(str) == 'A') &
           (np.isclose(retune.rho_over_lambda, 25.0))].sort_values('lambda_tracking')

fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), constrained_layout=True)

ax = axes[0]
adm = A.max_abs_temp_dev_C <= CFG.comfort_half_band_C
ax.plot(A.max_abs_temp_dev_C, A.served_flex_kWh, '-', color='0.4', linewidth=1.1, zorder=1)
ax.scatter(A.max_abs_temp_dev_C[~adm], A.served_flex_kWh[~adm], s=52,
           facecolors='none', edgecolors='C3', linewidths=1.4,
           label='outside comfort band', zorder=3)
ax.scatter(A.max_abs_temp_dev_C[adm], A.served_flex_kWh[adm], s=62, color='C0',
           label='comfort-preserving', zorder=4)
for _, row in A.iterrows():
    ax.annotate(rf'$\lambda={row.lambda_tracking:g}$',
                (row.max_abs_temp_dev_C, row.served_flex_kWh),
                textcoords='offset points', xytext=(7, -3), fontsize=7.5)
ax.axvline(CFG.comfort_half_band_C, linestyle='--', linewidth=1.1, color='C3')
ax.axhline(E_ceiling, linestyle=':', linewidth=1.2, color='C2')
ax.text(0.06, E_ceiling, r'physical ceiling $E_{\max}$', fontsize=7.5,
        va='bottom', color='C2')
ax.set_xlabel(r'Maximum $|\theta-\theta^{\mathrm{set}}|$ [$^{\circ}$C]')
ax.set_ylabel('Served upward flexibility [kWh]')
ax.set_title('Flexibility-comfort frontier (high-SNSP event)')
ax.legend(frameon=False, fontsize=8, loc='lower right')
ax.grid(alpha=0.2)

ax = axes[1]
ax.plot(A.lambda_over_Q, A.flex_delivery_fraction, marker='o', linewidth=1.3,
        label='delivery fraction')
ax.set_xscale('log')
ax.set_xlabel(r'Tracking-weight ratio $\lambda/Q$')
ax.set_ylabel('Served / requested')
ax2 = ax.twinx()
ax2.plot(A.lambda_over_Q, A.max_abs_temp_dev_C, marker='s', linestyle='--',
         color='C1', linewidth=1.2, label='max deviation')
ax2.axhline(CFG.comfort_half_band_C, linestyle=':', linewidth=1.0, color='C3')
ax2.set_ylabel(r'Max $|\theta-\theta^{\mathrm{set}}|$ [$^{\circ}$C]')
lines = ax.get_lines() + ax2.get_lines()[:1]
ax.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=8,
          loc='center right')
ax.set_title('Trade-off versus tracking weight')
ax.grid(alpha=0.2)

fig.savefig(OUT / 'fig8_flexibility_comfort_frontier.pdf')
plt.close(fig)
print('Wrote', OUT / 'fig8_flexibility_comfort_frontier.pdf')

# ------------------------------------------------------------------
# Figure 9: spectral structure of the exact versus folded matrix
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0), constrained_layout=True)

ax = axes[0]
ax.plot(np.arange(1, DB+1), w_exact, linewidth=1.4,
        label=r'exact $\mathbf{J}$ (Eq. 17)')
ax.plot(np.arange(1, DB+1), w_folded, linewidth=1.4, linestyle='--',
        label=r'diagonal-folded QUBO matrix')
ax.axhline(0.0, color='0.3', linewidth=0.8)
ax.set_xlabel('Eigenvalue index')
ax.set_ylabel('Eigenvalue')
ax.set_title('Spectrum of the quadratic form')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.2)

ax = axes[1]
ax.hist(w_folded, bins=60, alpha=0.75, label='diagonal-folded')
ax.axvline(0.0, color='C3', linestyle='--', linewidth=1.2)
ax.set_xlabel('Eigenvalue')
ax.set_ylabel('Count')
ax.set_title(f'{(w_folded < -1e-8).sum()} of {DB} eigenvalues negative after folding')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.2)

fig.savefig(OUT / 'fig9_spectral_structure.pdf')
plt.close(fig)
print('Wrote', OUT / 'fig9_spectral_structure.pdf')

# ------------------------------------------------------------------
# Table IV numbers
# ------------------------------------------------------------------
print('--- Table IV: Stage-A frontier at rho/lambda = 25 ---')
cols = ['lambda_tracking', 'served_flex_kWh', 'flex_delivery_fraction',
        'max_abs_temp_dev_C', 'fraction_outside_comfort_band',
        'switches_per_home_hour']
print(A[cols].to_string(index=False))
