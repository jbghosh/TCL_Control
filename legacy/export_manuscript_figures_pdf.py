
from pathlib import Path
import math
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter

plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['savefig.bbox'] = 'tight'

# --------------------------
# Path discovery
# --------------------------

def discover_root():
    candidates = [
        Path.cwd(),
        Path('/mnt/data/latest_results_unpacked'),
        Path('/mnt/data'),
    ]
    for c in candidates:
        if (c / 'publication_final_results_retuned' / 'all_events_solver_summary.csv').exists():
            return c
        if (c / 'latest_results_unpacked' / 'publication_final_results_retuned' / 'all_events_solver_summary.csv').exists():
            return c / 'latest_results_unpacked'
    raise FileNotFoundError('Could not locate the experiment repository root containing publication_final_results_retuned/.')

ROOT = discover_root()
PREP = ROOT / 'prepared_ireland_data'
FINAL = ROOT / 'publication_final_results_retuned'
RETUNE = ROOT / 'publication_retuning'
OUT = ROOT / 'manuscript_figures_pdf'
OUT.mkdir(parents=True, exist_ok=True)

print('Repository root :', ROOT)
print('PDF output dir  :', OUT)

# --------------------------
# Load data
# --------------------------

grid = pd.read_csv(PREP / 'ireland_grid_weather_5min.csv', parse_dates=['timestamp'])
events = pd.read_csv(PREP / 'event_windows.csv', parse_dates=['start', 'end'])
summary = pd.read_csv(FINAL / 'all_events_solver_summary.csv')
retuning = pd.read_csv(RETUNE / 'retuning_results.csv')
fleet = pd.read_csv(FINAL / 'fleet_parameters_publication.csv')
manifest = json.loads((FINAL / 'final_run_manifest.json').read_text())

label_map = {
    'high_snsp': 'High SNSP',
    'wind_ramp': 'Wind ramp',
    'neutral_control': 'Low activation',
}

# --------------------------
# Helpers
# --------------------------

def save_pdf(fig, name):
    path = OUT / f'{name}.pdf'
    fig.savefig(path)
    plt.close(fig)
    print('Wrote', path)


def load_event_assets(event):
    event_dir = FINAL / event
    trace = pd.read_csv(event_dir / 'receding_horizon_trace.csv', parse_dates=['timestamp'])
    diag = pd.read_csv(event_dir / 'solver_step_diagnostics.csv', parse_dates=['timestamp'])
    traj = np.load(event_dir / 'closed_loop_trajectories.npz', allow_pickle=True)
    eq = pd.read_csv(event_dir / 'equivalence_tests.csv')
    s = summary[summary['event'] == event].copy()
    return trace, diag, traj, eq, s


def select_representatives(fleet_df):
    selected = []
    for archetype in fleet_df['archetype'].drop_duplicates():
        ids = np.flatnonzero(fleet_df['archetype'].to_numpy() == archetype)
        if len(ids):
            selected.append(int(ids[len(ids)//2]))
    return selected


rep_ids = select_representatives(fleet)

# --------------------------
# Figure 1: event selection
# --------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 7.8), sharex=True, constrained_layout=True)

axes[0].plot(grid['timestamp'], grid['snsp_pct'], linewidth=1.0)
axes[0].axhline(60.0, linestyle='--', linewidth=0.9)
axes[0].axhline(70.0, linestyle=':', linewidth=0.9)
axes[0].axhline(75.0, linestyle='-.', linewidth=0.9)
axes[0].set_ylabel('SNSP [%]')
axes[0].set_title('February 2024 Irish grid conditions and selected six-hour windows')

axes[1].plot(grid['timestamp'], grid['wind_MW'], linewidth=1.0, label='Wind')
axes[1].plot(grid['timestamp'], grid['demand_MW'], linewidth=1.0, label='Demand')
axes[1].set_ylabel('Power [MW]')
axes[1].legend(frameon=False, ncol=2, fontsize=8)

axes[2].plot(grid['timestamp'], grid['theta_amb_C'], linewidth=1.0)
axes[2].set_ylabel('Ambient temp. [°C]')
axes[2].set_xlabel('Date in February 2024')
axes[2].xaxis.set_major_formatter(DateFormatter('%b %d'))

for _, row in events.iterrows():
    for ax in axes:
        ax.axvspan(row['start'], row['end'], alpha=0.12)
        ax.axvline(row['start'], linestyle='--', linewidth=0.7)
        ax.axvline(row['end'], linestyle='--', linewidth=0.7)
    mid = row['start'] + (row['end'] - row['start'])/2
    axes[0].text(mid, axes[0].get_ylim()[1]*0.96, label_map.get(row['event'], row['event']),
                 ha='center', va='top', fontsize=8)
for ax in axes:
    ax.grid(alpha=0.2)

save_pdf(fig, 'fig1_event_selection')

# --------------------------
# Event-level figures
# --------------------------

def plot_power(event, outname):
    trace, diag, traj, eq, s = load_event_assets(event)
    minutes = np.arange(len(trace))*5.0
    fig, ax = plt.subplots(figsize=(11.5, 5.0), constrained_layout=True)
    ax.plot(minutes, trace['P_base_kW'], linestyle=':', linewidth=1.5, label='Uncontrolled thermostat baseline')
    ax.plot(minutes, trace['P_ref_kW'], linestyle='-.', linewidth=1.6, label='Flexibility reference')
    if 'Pagg_CPLEX_kW' in trace.columns:
        ax.plot(minutes, trace['Pagg_CPLEX_kW'], linewidth=1.2, label='CPLEX')
    if 'Pagg_SA_kW' in trace.columns:
        ax.plot(minutes, trace['Pagg_SA_kW'], linewidth=1.4, label='SA')
    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Fleet electrical power [kW]')
    ax2 = ax.twinx()
    ax2.plot(minutes, trace['snsp_pct'], linewidth=0.9, alpha=0.45, label='SNSP')
    ax2.axhline(60.0, linestyle='--', linewidth=0.8, alpha=0.6)
    ax2.axhline(70.0, linestyle=':', linewidth=0.8, alpha=0.6)
    ax2.set_ylabel('SNSP [%]')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1+h2, l1+l2, ncol=2, fontsize=8, frameon=False, loc='best')
    ax.set_title(f"{label_map.get(event, event)}: baseline, flexibility request, and controlled power")
    save_pdf(fig, outname)


def plot_flex(event, outname):
    trace, diag, traj, eq, s = load_event_assets(event)
    minutes = np.arange(len(trace))*5.0
    fig, ax = plt.subplots(figsize=(10.8, 4.4), constrained_layout=True)
    ax.plot(minutes, trace['flex_request_kW'], linestyle='--', linewidth=1.5, label='Requested upward flexibility')
    if 'Pagg_CPLEX_kW' in trace.columns:
        delivered = np.maximum(trace['Pagg_CPLEX_kW'] - trace['P_base_kW'], 0.0)
        ax.plot(minutes, delivered, linewidth=1.2, label='Delivered: CPLEX')
    if 'Pagg_SA_kW' in trace.columns:
        delivered = np.maximum(trace['Pagg_SA_kW'] - trace['P_base_kW'], 0.0)
        ax.plot(minutes, delivered, linewidth=1.4, label='Delivered: SA')
    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Power above baseline [kW]')
    ax.set_title(f"{label_map.get(event, event)}: renewable-integration flexibility request and delivery")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.2)
    save_pdf(fig, outname)


def plot_temperatures(event, outname):
    trace, diag, traj, eq, s = load_event_assets(event)
    baseline_theta = traj['baseline_theta']
    theta_set = traj['theta_set_C']
    minutes = np.arange(baseline_theta.shape[0])*5.0
    fig, ax = plt.subplots(figsize=(11.2, 5.3), constrained_layout=True)
    for idx in rep_ids:
        sp = theta_set[idx]
        ax.fill_between(minutes, sp-1.0, sp+1.0, alpha=0.04)
        ax.plot(minutes, baseline_theta[:, idx], linewidth=0.9, linestyle=':')
        if 'theta_CPLEX' in traj.files:
            ax.plot(minutes, traj['theta_CPLEX'][:, idx], linewidth=1.0,
                    label=f'CPLEX, {fleet.archetype.iloc[idx]}' if idx == rep_ids[0] else None)
        if 'theta_SA' in traj.files:
            ax.plot(minutes, traj['theta_SA'][:, idx], linewidth=1.0,
                    label=f'SA, {fleet.archetype.iloc[idx]}' if idx == rep_ids[0] else None)
    ax.set_xlabel('Time [min]')
    ax.set_ylabel('Indoor temperature [°C]')
    ax.set_title('Representative dwelling temperatures (dotted: thermostat baseline)')
    ax.legend(fontsize=7, ncol=2, frameon=False)
    save_pdf(fig, outname)


def plot_cost_residuals(event, outname):
    trace, diag, traj, eq, s = load_event_assets(event)
    minutes = np.arange(len(trace))*5.0
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.3), constrained_layout=True)

    # Left: realized cost time series
    axes[0].semilogy(minutes, np.maximum(trace['Jreal_Thermostat_baseline'], 1e-12), label='Thermostat baseline')
    if 'Jreal_CPLEX' in trace.columns:
        axes[0].semilogy(minutes, np.maximum(trace['Jreal_CPLEX'], 1e-12), label='CPLEX')
    if 'Jreal_SA' in trace.columns:
        axes[0].semilogy(minutes, np.maximum(trace['Jreal_SA'], 1e-12), label='SA')
    axes[0].set_xlabel('Time [min]')
    axes[0].set_ylabel('Realized one-step cost')
    axes[0].set_title('Realized closed-loop cost')
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(alpha=0.2)

    # Right: summary residuals and equivalence accuracy
    methods = [m for m in ['CPLEX', 'SA'] if m in s['Method'].values]
    x = np.arange(len(methods))
    width = 0.24
    max_r_dyn = [float(s.loc[s['Method'] == m, 'max_r_dyn'].iloc[0]) for m in methods]
    max_r_agg = [float(s.loc[s['Method'] == m, 'max_r_agg'].iloc[0]) for m in methods]
    eq_err = [float(eq['abs_error'].max()) for _ in methods]
    axes[1].bar(x - width, np.maximum(max_r_dyn, 1e-18), width, label=r'max $r_{dyn}$')
    axes[1].bar(x, np.maximum(max_r_agg, 1e-18), width, label=r'max $r_{agg}$')
    axes[1].bar(x + width, np.maximum(eq_err, 1e-18), width, label='max |ΔH| (tests)')
    axes[1].axhline(1e-10, linestyle=':', linewidth=1.0, label='1e-10')
    axes[1].set_yscale('log')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(methods)
    axes[1].set_ylabel('Residual / error magnitude')
    axes[1].set_title('Exact-QUBO numerical validation')
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(axis='y', alpha=0.2)
    save_pdf(fig, outname)

plot_power('high_snsp', 'fig2_high_snsp_power')
plot_flex('high_snsp', 'fig3_high_snsp_flexibility')
plot_temperatures('high_snsp', 'fig4_high_snsp_temperatures')
plot_cost_residuals('high_snsp', 'fig5_high_snsp_cost_residuals')

plot_power('wind_ramp', 'figS1_wind_ramp_power')
plot_flex('wind_ramp', 'figS2_wind_ramp_flexibility')
plot_power('neutral_control', 'figS3_low_activation_power')

# --------------------------
# Figure 6: cross-event summary
# --------------------------
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), constrained_layout=True)
plot_events = ['high_snsp', 'wind_ramp', 'neutral_control']
x = np.arange(len(plot_events))
width = 0.34
req = []; served = []; base_sw = []; sa_sw = []; base_temp = []; sa_temp = []
for ev in plot_events:
    s = summary[summary.event == ev].set_index('Method')
    req.append(float(s.loc['SA', 'requested_flex_kWh']))
    served.append(float(s.loc['SA', 'served_flex_kWh']))
    base_sw.append(float(s.loc['Thermostat baseline', 'switches_per_home_hour']))
    sa_sw.append(float(s.loc['SA', 'switches_per_home_hour']))
    base_temp.append(float(s.loc['Thermostat baseline', 'max_abs_temp_dev_C']))
    sa_temp.append(float(s.loc['SA', 'max_abs_temp_dev_C']))

axes[0].bar(x-width/2, req, width, label='Requested')
axes[0].bar(x+width/2, served, width, label='SA delivered')
axes[0].set_ylabel('Energy [kWh]')
axes[0].set_title('Flexibility energy')
axes[0].legend(frameon=False, fontsize=8)

axes[1].bar(x-width/2, base_temp, width, label='Thermostat')
axes[1].bar(x+width/2, sa_temp, width, label='SA-MPC')
axes[1].axhline(1.0, linestyle='--', linewidth=1, label='Comfort-band edge')
axes[1].set_ylabel(r'Max. $|\theta-\theta^{set}|$ [°C]')
axes[1].set_title('Thermal comfort')
axes[1].legend(frameon=False, fontsize=8)

axes[2].bar(x-width/2, base_sw, width, label='Thermostat')
axes[2].bar(x+width/2, sa_sw, width, label='SA-MPC')
axes[2].set_ylabel(r'Switches home$^{-1}$ h$^{-1}$')
axes[2].set_title('Compressor cycling')
axes[2].legend(frameon=False, fontsize=8)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels([label_map[e] for e in plot_events], rotation=15, ha='right')
    ax.grid(axis='y', alpha=0.2)
save_pdf(fig, 'fig6_cross_event_summary')

# --------------------------
# Figure 7: topology and scaling
# --------------------------
NL = int(manifest.get('N_L', 50)) if isinstance(manifest, dict) else 50
N = int(manifest.get('N', 12)) if isinstance(manifest, dict) else 12
DB = NL * N
A = np.zeros((DB, DB), dtype=np.uint8)
for i in range(NL):
    idx = np.arange(i*N, (i+1)*N)
    A[np.ix_(idx, idx)] = 1
for k in range(N):
    idx = np.arange(k, DB, N)
    A[np.ix_(idx, idx)] = 1
np.fill_diagonal(A, 0)

fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
axes[0].spy(A, markersize=0.35)
axes[0].set_title('Logical QUBO pattern: rook graph')
axes[0].set_xlabel('Binary variable')
axes[0].set_ylabel('Binary variable')

nls = np.arange(10, 201, 10)
edges = nls*np.array([math.comb(N, 2)]*len(nls)) + N*nls*(nls-1)/2
degree = nls + N - 2
ax = axes[1]
ax.plot(nls, edges, marker='o', markersize=3, label='Quadratic edges')
ax.set_xlabel(r'Fleet size $N_L$')
ax.set_ylabel('Quadratic edges')
ax2 = ax.twinx()
ax2.plot(nls, degree, linestyle='--', label='Logical degree')
ax2.set_ylabel('Logical degree')
ax.scatter([NL], [NL*math.comb(N, 2)+N*math.comb(NL, 2)], s=45, zorder=4)
ax2.scatter([NL], [NL+N-2], s=45, zorder=4)
ax.set_title(f'Analytical scaling at $N={N}$')
lines = ax.get_lines() + ax2.get_lines()
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, frameon=False, fontsize=8, loc='upper left')
ax.grid(alpha=0.2)
save_pdf(fig, 'fig7_qubo_structure_scaling')

# --------------------------
# Supplementary retuning figures
# --------------------------
stageA = retuning[retuning['stage'].astype(str) == 'A'].copy().sort_values(['rho_over_lambda', 'lambda_tracking'])
stageB = retuning[retuning['stage'].astype(str) == 'B'].copy().sort_values(['alpha_flex'])

# S4: Stage-A delivery versus lambda/Q
fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
for kappa in sorted(stageA['rho_over_lambda'].unique()):
    sub = stageA[np.isclose(stageA['rho_over_lambda'], kappa)]
    ax.plot(sub['lambda_over_Q'], sub['flex_delivery_fraction'], marker='o', linewidth=1.2,
            label=fr'$\rho/\lambda={kappa:g}$')
ax.set_xlabel(r'Tracking-weight ratio $\lambda/Q$')
ax.set_ylabel('Delivered / requested flexibility')
ax.set_title('Stage-A tracking-weight sensitivity')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.2)
save_pdf(fig, 'figS4_retuning_lambda_delivery')

# Use recommended pair from Stage B (or only pair present)
common_lam = float(stageB['lambda_tracking'].mode().iloc[0])
common_rho = float(stageB['rho_switch'].mode().iloc[0])
stageB_pair = stageB[np.isclose(stageB['lambda_tracking'], common_lam) & np.isclose(stageB['rho_switch'], common_rho)]

# S5: Stage-B comfort versus alpha
fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
ax.plot(stageB_pair['alpha_flex'], stageB_pair['max_abs_temp_dev_C'], marker='o', linewidth=1.3, label='Max absolute temperature deviation')
ax.plot(stageB_pair['alpha_flex'], stageB_pair['temp_RMSE_C'], marker='s', linewidth=1.1, label='Temperature RMSE')
ax.axhline(1.0, linestyle='--', linewidth=1.0, label='Comfort-band edge')
ax.set_xlabel(r'Request fraction $\alpha_{flex}$')
ax.set_ylabel('Temperature metric [°C]')
ax.set_title('Stage-B comfort sensitivity')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.2)
save_pdf(fig, 'figS5_retuning_comfort')

# S6: Stage-B cycling versus alpha
fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
ax.plot(stageB_pair['alpha_flex'], stageB_pair['switches_per_home_hour'], marker='o', linewidth=1.3, label='SA-MPC')
ax.axhline(float(stageB_pair['baseline_switches_per_home_hour'].iloc[0]), linestyle='--', linewidth=1.0, label='Thermostat baseline')
ax.set_xlabel(r'Request fraction $\alpha_{flex}$')
ax.set_ylabel(r'Switches home$^{-1}$ h$^{-1}$')
ax.set_title('Stage-B compressor-cycling sensitivity')
ax.legend(frameon=False, fontsize=8)
ax.grid(alpha=0.2)
save_pdf(fig, 'figS6_retuning_cycling')

# --------------------------
# Summary manifest of figure files
# --------------------------
fig_manifest = {
    'output_dir': str(OUT),
    'figures': sorted([p.name for p in OUT.glob('*.pdf')]),
}
(OUT / 'figure_manifest.json').write_text(json.dumps(fig_manifest, indent=2))
print(json.dumps(fig_manifest, indent=2))
