# Political GIFT benchmark

## Run

Python 3.10+; first retrieve source data with the repository root fetch_data.py script. Run from this directory (network is not needed after installation and data retrieval).

```bash
python -m pip install -r requirements.txt
python gift_political_benchmark.py
python gift_political_benchmark.py --dataset cavari
python gift_political_benchmark.py --dataset wooldridge
python gift_political_benchmark.py --threshold 3 --out alternative_results
```

Both public aggregate datasets are retrieved using the root fetch_data.py script; the original raw CSV copies are not committed. Code outputs CSV tables, per-observation predictions, PNG plots, parameters and metadata. The default target is a decline in approval of at least 2 percentage points in the next observation, not an individual vote or change of political affiliation.

Sensitivity runs at 1 and 3 percentage points are included separately and should not be used to select the primary result after the fact.

For a new aggregate dataset, provide a CSV in strictly chronological order with columns:
`label,group,approval,economic_stress_1,economic_stress_2,information_signal`.
Approval is in percentages (0–100), economic stress features should increase with adversity, and group denotes an uninterrupted series/administration. The program does not infer dates or missing intervals for custom files.

```bash
python gift_political_benchmark.py --dataset custom --csv my_data.csv --out my_results
```

Use only time-stamped data known at forecast origin; do not use revised or smoothed future-dependent series for a prospective evaluation. Raw historical data here do not include release vintages. See REPORT_TH.md for limitations.

## Outputs

- heldout_metrics.csv: 4 models at fixed probability threshold 0.5
- selected_parameters.csv, validation_grid.csv: identical parameter-search budgets, selected on validation only
- validation_threshold_metrics.csv: exploratory alert thresholds selected on validation only
- reference_metrics.csv: training prevalence and frozen common utility reference
- paired_block_bootstrap.csv: exploratory paired conditional 95% moving-block intervals (Evolving minus competitor)
- gift_ablation.csv: fixed selected Evolving parameters, disable R, Q or both; not additional model selection
- predictions.csv: chronology, split, y, probabilities, metric eigenvalues before forecast, post-feedback tensor norms; train predictions are in-sample warm-up only
- metadata.json: split sizes, coefficients, source scaling, best four-model log loss, invariant tests
- heldout_comparison.png: four-way comparison at threshold 0.5

## Source data and provenance

1. Amnon Cavari (2019), "Evaluating the President on Your Priorities: Issue Priorities, Policy Performance, and Presidential Approval, 1981–2016," Presidential Studies Quarterly 49(4), 798–826. https://doi.org/10.1111/psq.12594
   Package documentation: https://cran.r-project.org/web/packages/tseffects/refman/tseffects.html
   Source R data: https://github.com/cran/tseffects/blob/master/data/approval.rda (Git blob SHA: 63d7545b18bc4c83173b6741e0ac36c346148675). Converted to CSV with rdata.read_rda, retaining all rows and columns. 140 ordered quarterly records; no explicit dates in package data, so use row indices, not invented dates. Administrations differ in record count. No transitions between administrations in scored targets.
2. Harbridge, Krosnick and Wooldridge, "Presidential Approval and Gas Prices: Sociotropic or Pocketbook Influence?" dataset distributed with Wooldridge's Introductory Econometrics. Gallup approval rate, unemployment, real gas price and S&P500; 78 monthly records February 2001–July 2007.
   Documentation: https://vincentarelbundock.github.io/Rdatasets/doc/wooldridge/approval.html
   CSV: https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/wooldridge/approval.csv (Git blob SHA: 71441ea9054a0121e5bb5b2da6ec608b3f764678).
   No synthetic labels; event labels computed solely from observed approval changes.

Sources overlap in time and country; not independent international replications. Availability dates and the details of any original-source aggregation/smoothing were not established. Re-distribution rights should be checked before public republication of the underlying datasets.

GIFT formulation: Chewin Pinmook, GIFT Paper II (Gibbs representation of the reinforcement source) and Paper V, "The Variational Origin of an Information Tensor" (December 2026), particularly equations (2), (6), (8). Code is a reduced local SPD metric experiment, NOT the full spatial Ricci flow or a proof of intrinsic curvature. It contains numerical damping, bounded sources and SPD projection, additional assumptions explicitly chosen for this benchmark.

## Tests

The benchmark asserts prefix equivalence, invariance of the first held-out probability to changing held-out outcomes, zero-source nested equivalence to Fixed at the same hyperparameters, and SPD eigenvalue limits. These checks do not establish prospective validity.
