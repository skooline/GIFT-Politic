# GIFT Geodesic Trajectory Benchmark

Extension of the prior **GIFT Political PDE** benchmark. The previous package is not modified.
This package has the source of the spatial metric PDE, retrieval instructions for its historical data, archived metadata and
held-out field for verification, a new geodesic solver, completed results and reproducibility tests.

## Run

Python 3.10+; first retrieve source data with the repository root fetch_data.py script:

    python -m pip install -r requirements.txt
    python gift_geodesic_benchmark.py

Optional:

    python gift_geodesic_benchmark.py --dataset cavari
    python gift_geodesic_benchmark.py --dataset wooldridge --out another_results
    python gift_geodesic_benchmark.py --verify-only

The program is intentionally restricted to the same two datasets and target as the preceding experiment;
the selected PDE hyperparameters are read from the archived metadata. The benchmark does not select
models, horizon, speed cap or regularization using the new test scores. This is a **secondary/exploratory**
experiment because the same held-out dataset's earlier results have already been inspected.

## Mathematical specification

At prediction origin t (using only lagged observations and previously revealed targets), freeze
the SPD metric g_t(x) from the existing GIFT PDE. Compute the Levi-Civita connection of a smooth
cubic tensor-component interpolant of that field, not an interpolated curvature treated as force.

    d gamma^k/d tau = v^k
    d v^k/d tau = -Gamma^k_ij(g_t,gamma) v^i v^j
    gamma(0)=x_t; v(0)=clipped(x_t-x_(t-1))

v is an approximation to a tangent using fixed standardized coordinates and past displacement.
Reset on gaps/administration changes. Horizon=1 affine unit (not identified with calendar duration),
speed cap=.8 coordinate units, reduced near the chart boundary using sampled metric eigenvalue ratios.
The flat control uses EXACTLY the same starting point, velocity and affine horizon.
The actual bounding chart is [-5,5]^2 from earlier PDE. No periodic wrapping, coordinate clipping
of trajectories, reflection, future metric, or future data are used. Outside-chart or non-SPD queries
raise an error. Dense-grid SPD audit is not a global mathematical guarantee. DOP853 integrates the
second-order ODE; geodesic energy v^T g v must stay constant up to numerical tolerance on frozen g.
The solution is a local affine geodesic IVP, not a global shortest path or a solution with future g(t+tau).

The already trained utility U(q,h_t)=w^T design(q,h_t,g_t(q)) is evaluated at the origin and endpoint.
The signed integrated directional derivative along each path is:
    F_G = U(gamma(1),h_t)-U(gamma(0),h_t)
    F_S = U(x_t+v(0),h_t)-U(x_t,h_t)
    B = F_G-F_S.
This is a behavioral **readout hypothesis** linking motion to approval, not a theorem implied solely by GIFT.
Both paths use the same spatial metric when computing U; the straight control is not a second PDE.
B is the difference due to the trajectory rule in this particular coordinate chart;
it is NOT an intrinsic scalar curvature (a flat nonconstant metric can yield coordinate bending).

For the primary paired tests each augmented readout adds ONE train-only coefficient:
    logit(p_aug) = logit(p_PDE) + beta * tanh(F/s_train).
RMS scales fit only using training features; local K gets its own scale while straight/geodesic
share the straight train RMS scale. Bending-only uses its own RMS scale (may amplify small bending).
Two-coefficient diagnostic compares straight+K versus straight+bending, each same complexity.
All readouts are fit on Train using penalized log-loss (L2=.03, coefficients bounded [-4,4]).
Predictions DO NOT affect pre-existing PDE feedback; this tests predictive value conditional on
identical GIFT field histories, NOT a fully closed action-to-geometry feedback loop.
Legacy local-K readout is reproduced separately (tanh(K/.1), train-only coefficient).
Neither test labels nor future covariates enter a forecast. For held-out metrics, feedback advances only
after each current y is revealed (prequential one-step backtest). Fixed 0.5 classifications and optional
secondary alert thresholds selected using validation balanced accuracy, never on test.

## Validation and outputs

- geodesic_solver.py: spline metric + Levi-Civita, DOP853, energy check, analytic verification on identity,
  flat nonlinear shear pullback and curved unit sphere (analytic inverse stereographic great circle).
- gift_geodesic_benchmark.py: exact prior archive reproduction, matched readouts, paired bootstrap,
  next-coordinate diagnostic, prefix/flip causal check, locked-parameter PDE grid refinement.
- gift_field.py and gift_political_pde.py: original spatial PDE modules.
- base_benchmark.py: prior data processing, utility and baseline helpers.

results/analytic_geodesic_verification.csv — 17, 33, 65 point grid analytic path checks.
results/{cavari,wooldridge}/:
  heldout_metrics.csv — primary + diagnostic readouts, train/validation/test losses and Brier scores
  paired_block_bootstrap.csv — paired 95% conditional intervals, 4 observation blocks, 4000 draws
  validation_threshold_metrics.csv — held-out classification with threshold chosen on validation
  readout_parameters.json — train-only fitted coefficients and scales
  next_coordinate_diagnostic.csv — ex post next observed proxy coordinate forecast, including persistence
  predictions_and_trajectories.csv — per-row history, coordinates, velocity, K, utility features, probabilities
  heldout_geodesics.npz — arrays: tau, axis, path[test,33,2], straight, velocity, energy, g, K, target
  resolution_check.csv — same utility, rate, gain, scaler and fitted readout coefficients on 17/25/33 grids
  geodesic_results.png — largest-deflection example selected by geometry (not typical), deviation & Log Loss
  metadata.json — diagnostic summary and chronology checks.

## Provenance and limits

Data are the exact archived Cavari 1981–2016 and Wooldridge/Gallup 2001–2007 research datasets from
the previous GIFT PDE revision. See https://doi.org/10.1111/psq.12594 and
https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/approval.html.
These are US historical population-level approval series, not individual voting trajectories. The
interaction coordinates are lagged standardized economic stress/public signal proxies. The outcome is
a presidential approval fall of >=2 percentage points at the next observation. Release vintages,
source smoothing and real-world causal interpretation are not established. Data overlap by country/time;
samples small and already examined. Not policy welfare or targeting. Check original data licensing
before redistribution. Solver equations and geometry are standard Riemannian geodesic IVP; GIFT PDE
provenance is Chewin Pinmook Paper II/V, with modeling assumptions documented in the previous PDE revision.
