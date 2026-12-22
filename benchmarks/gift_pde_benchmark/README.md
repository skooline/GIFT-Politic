# GIFT Political Benchmark — Spatial PDE revision

This is a new revision; the previous homogeneous metric benchmark remains unchanged.
The program solves all three independent components of a symmetric spatial metric
g(x1,x2,t) on a real two-dimensional coordinate patch, computes intrinsic curvature
from the metric, and tests predictive utility on two historical US public-opinion datasets.
No individual targeting, party persuasion, or causal policy inference.

## Install and run

Retrieve the source data using the repository root fetch_data.py script, enter this directory, and run:

    python -m pip install -r requirements.txt
    python gift_political_pde.py

Optional:
    python gift_political_pde.py --verify-only
    python gift_political_pde.py --dataset cavari --grid 25 --out results_grid25
    python gift_political_pde.py --dataset wooldridge
    python gift_political_pde.py --threshold 3 --out threshold3
    python gift_political_pde.py --dataset custom --csv my_data.csv --out my_results

Custom CSV must be sorted chronologically with columns:
label,group,approval,economic_stress_1,economic_stress_2,information_signal.
Approval is a percentage; group is an uninterrupted administration/series.
A row is predicted before revealing its actual next-period approval event.
No release vintages are provided in the bundled retrospective data.

## Code

- gift_field.py: inverse metric, Christoffels, derivatives of Christoffels, Ricci
  tensor/scalar Gaussian curvature, Lie derivative, information tensor, Gibbs
  reinforcement covariance contrast, finite-difference PDE integrator.
- gift_political_pde.py: benchmark, train-only utility, identical validation
  hyperparameter search, ablations, curvature readout test, analytic verification,
  resolution tests, plots, exported fields.
- base_benchmark.py: original baseline implementations and data preprocessing.
  The main PDE program uses these unchanged; this file is also independently runnable
  but reproduces the *old* homogeneous metric experiment, not the spatial PDE.

## Model

Field equation: dg/dt = L_V g - 2 D* Ric(g) + kappa T_R + 2 D*(1-eta) Q,
with V^k=D* g^{ij}(Gamma^k_ij(g)-Gamma^k_ij(I)).
The flat reference connection vanishes in the fixed Cartesian chart. This is a specified
Ricci–DeTurck drift, not an arbitrary exogenous social vector field. Since the source
measure and observations are specified in this chart, no gauge-equivalence claim to a
different driven flow is made without transforming all of them.

M is a bounded coordinate patch [-5,5]^2, fixed boundary g=I, not a closed torus.
g11, g12, g22 all evolve (no diagonal or conformal restriction). Initial metric I.
Spatial first/second-order centered finite differences in the interior; one-sided stencils
at edges. Time: explicit Euler substeps selected from a step-size heuristic and rejected
if the trial metric violates numerical admissibility (eigenvalues >.08 and <12); no
projection or clipping to SPD. The admissible range is a computational guard, not a
term of the field equation. This is a numerical approximation, not a convergence proof.

Q is the Paper V fixed-measure information tensor:
f = -log(m_coordinate)+0.5 log det(g), Q = df tensor df + (Delta_g f - |df|_g^2)g.
The report updates log coordinate measure with discounted evidence, using a smooth
Gaussian-shaped likelihood centered at the lagged two-dimensional report; normalization
constant cancels. Coordinate measure is held fixed in each continuous substep interval.
This likelihood and credibility/forgetting proxy are modeling choices, not measured reports.

Reinforcement contrast from Paper II, T_R = Cov_after(dU_y)-Cov_before(dU_y)
with binary Gibbs choice and beta=1; difference in p(1-p) times full spatial gradient
of U1-U0 outer product, calculated at the pre-update metric, then held fixed during
the interval. Multiplied by a smooth taper near the fixed boundary (localization
choice). The scalar feedback is a prediction error, not measured personal reward.

D*=0.12; interval=0.45; kappa=6 gain; eta=1-0.35 gain;
these constants are prechosen and not physical measurements. All four models have
five common learned utility coefficients and two validation-tuned parameters
(rate/gain; 25 candidates). Latent-state capacities differ. PDE metric readout uses
the local inverse metric in a fixed standardized feature chart, matching the prior
utility family, not an invariant geodesic readout.

Curvature test: evaluate signed Gaussian K=(1/2) g^{ij} Ric_ij, using bilinear
interpolation at the current interaction point. Compare identical archived field
and feedback histories with three readouts: metric-only; add b_K tanh(K/0.1);
add b_V tanh(log(sqrt(det g))/0.1) as matched one-coefficient noncurvature control.
b_K and b_V fitted on training only with L2=0.03; no feedback from these readouts,
no test refitting, locked primary PDE-selected rate/gain. Local signed K is one
hypothesized feature, not a unique consequence of the field equation.

No-Ricci comparison removes both Ricci and its DeTurck drift, leaving both sources;
it may still have nonzero intrinsic K. No-source comparison gives the same fixed
model at matched parameters and g=I, K=0. R-only and Q-only are also evaluated.

## Outputs (results/<dataset>/)

heldout_metrics.csv — four primary models, equal tune budgets
homogeneous_reference.csv — previous homogeneous evolving metric as secondary control
selected_parameters.csv, validation_grid.csv — tuning, validation only
curvature_readout.csv — direct signed K vs metric-only and volume control
pde_ablation.csv — both tensors, source ablations, no Ricci–DeTurck block
simple_reference.csv — train prevalence and frozen utility
validation_threshold_metrics.csv — secondary decision thresholds selected on validation
paired_block_bootstrap.csv — exploratory conditional 95% block intervals
resolution_check.csv — same selected parameters; varying grid and time-step, and locked curvature coefficient
predictions.csv — row-by-row split, p, g/K summaries
heldout_spatial_fields.npz — g[test_time,grid_x,grid_y,2,2], K[test_time,grid_x,grid_y], axis, target.
pde_curvature_results.png — field snapshots/curvature time series and benchmark
metadata.json — settings, diagnostics, verification results

results/analytic_curvature_verification.csv: known conformal K, curved non-diagonal
coordinate pullback, flat non-diagonal metric. Q, stationary flat flow, forced
non-diagonal field, SPD, boundaries, chronological prefix and zero-source nesting
are tested by assertions. See REPORT_TH.md for the actual outcome and limitations.

## Sources

- Chewin Pinmook, GIFT Paper II and Paper V (Dec 2026; user's research manuscripts).
- Ricci–DeTurck formula: Chow et al., The Ricci Flow: Techniques and Applications,
  Part I, Clay Mathematics Monographs, Section 6.1, formulas (12.10–12.11):
  https://www.claymath.org/wp-content/uploads/2022/03/Ricci-pdf.pdf
- Cavari (2019), Evaluating the President on Your Priorities, 1981–2016,
  https://doi.org/10.1111/psq.12594; data from cran/tseffects data/approval.rda
  (blob SHA 63d7545b18bc4c83173b6741e0ac36c346148675); same CSV as earlier benchmark.
- Wooldridge/Harbridge/Krosnick, public Gallup approval and gas-price dataset,
  https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/approval.html,
  csv/wooldridge/approval.csv (blob SHA 71441ea9054a0121e5bb5b2da6ec608b3f764678).
  Same CSV as previous benchmark. Check redistribution rights before republication.

The historical aggregate datasets overlap in country and periods, so they are not
independent international replications. Forecasts are retrospective pseudo-out-of-sample,
not prospective real-time models; actual release dates and original smoothing are
not established. Not a demonstration that real human interaction spaces are curved.
