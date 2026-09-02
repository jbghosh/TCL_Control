# PDF figure export notebook

Run `export_manuscript_figures_pdf.ipynb` from the experiment repository root (the folder that contains `publication_final_results_retuned`, `publication_retuning`, and `prepared_ireland_data`).

The notebook reads the saved CSV/NPZ results and exports all manuscript figures in **PDF** format to:

`manuscript_figures_pdf/`

Exported files:
- fig1_event_selection.pdf
- fig2_high_snsp_power.pdf
- fig3_high_snsp_flexibility.pdf
- fig4_high_snsp_temperatures.pdf
- fig5_high_snsp_cost_residuals.pdf
- fig6_cross_event_summary.pdf
- fig7_qubo_structure_scaling.pdf
- figS1_wind_ramp_power.pdf
- figS2_wind_ramp_flexibility.pdf
- figS3_low_activation_power.pdf
- figS4_retuning_lambda_delivery.pdf
- figS5_retuning_comfort.pdf
- figS6_retuning_cycling.pdf

## Overleaf tip
Your current `.tex` file references `.png` explicitly. For the new PDF figures either:
1. replace `.png` with `.pdf`, or
2. remove the extension from each `\includegraphics{...}` call so LaTeX chooses the PDF automatically.
