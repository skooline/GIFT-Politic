# GIFT-Politic

**Geometric Interaction Field Theory (GIFT): computational benchmarks of aggregate political approval transitions**

Three successive, reproducible experiments using the historical Cavari and Wooldridge/Gallup presidential-approval series. GIFT framework proposed by Chewin Pinmook. This repository is a research benchmark, not an individual-voter prediction or policy optimization system.

## Experiments

| Stage | Implementation and report | Main test |
|---|---|---|
| 1 | [Metric benchmark](benchmarks/political_benchmark/) · [Thai report](benchmarks/political_benchmark/REPORT_TH.md) | Bayesian, contextual RL, fixed metric, evolving homogeneous metric |
| 2 | [Spatial PDE benchmark](benchmarks/gift_pde_benchmark/) · [Thai report](benchmarks/gift_pde_benchmark/REPORT_TH.md) | Full symmetric spatial metric, Ricci–DeTurck flow, reinforcement and information tensors, intrinsic curvature |
| 3 | [Geodesic benchmark](benchmarks/gift_geodesic_benchmark/) · [Thai report](benchmarks/gift_geodesic_benchmark/REPORT_TH.md) | Matched pointwise curvature, straight trajectories, geodesic trajectories and bending |

Each stage has Python source, requirements, completed numerical results, plots, selected parameters and chronological diagnostics. Stage 1 also includes threshold sensitivity experiments (1 and 3 percentage points); Stages 2–3 contain metric-field and trajectory arrays in NPZ format. Original experiment code and archived results are preserved separately; documentation is adapted for this public repository.

**Comparative manuscript:** [GIFT_Political_Cavari_Wooldridge.tex](paper/GIFT_Political_Cavari_Wooldridge.tex). [Compiled PDF (7 pages)](paper/GIFT_Political_Cavari_Wooldridge.pdf). See [comparison diagnostics](paper/diagnostics.csv) and [reproduction script](paper/comparative_diagnostics.py).

## Reproduce

Python 3.10+:
```bash
git clone https://github.com/skooline/GIFT-Politic.git
cd GIFT-Politic
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r benchmarks/gift_geodesic_benchmark/requirements.txt rdata
python fetch_data.py

(cd benchmarks/political_benchmark && python gift_political_benchmark.py)
(cd benchmarks/gift_pde_benchmark && python gift_political_pde.py)
(cd benchmarks/gift_geodesic_benchmark && python gift_geodesic_benchmark.py)
python paper/comparative_diagnostics.py
```

The PDE and geodesic experiments are computationally more expensive than the first benchmark. See stage READMEs for selected datasets, verification-only flags, and alternative output paths. Re-running default commands writes to the stage's results directory; use a separate output directory to keep the archived artifacts unchanged. The manuscript can be compiled with `pdflatex` twice from `paper/`.

## Key findings

All figures below are held-out **log loss** (smaller is better). The target is an aggregate approval decline of at least 2 percentage points at the next observation.

| Model/readout | Cavari | Wooldridge |
|---|---:|---:|
| Bayesian learning | 0.607255 | 0.703324 |
| Contextual reinforcement learning | 0.597859 | 0.637708 |
| GIFT fixed metric | 0.600766 | 0.647377 |
| GIFT homogeneous evolving metric | 0.596093 | 0.654717 |
| GIFT spatial PDE | 0.600537 | 0.652316 |
| PDE + local curvature (matched scaling) | 0.620541 | 0.646515 |
| PDE + straight trajectory | 0.609332 | 0.651942 |
| PDE + geodesic trajectory | 0.609411 | 0.652005 |
| PDE + bending only (exploratory) | 0.589018 | 0.658021 |

Cavari's issue-priority framework is conceptually closer to the hypothesis that remembered experiences and information change how political stimuli are weighted. Its information proxy is also more persistent in these samples. The benchmark does **not** demonstrate that the public behaves on a curved manifold: the two datasets use different proxies and frequencies; matched geodesics do not beat straight trajectories; the simple train-prevalence baseline beats all listed models for Cavari (0.554638), and frozen utility beats them for Wooldridge (0.625116). At a fixed 0.5 cutoff, all listed models predict no declines. The exploratory bending-only advantage in Cavari is uncertain and not independently validated. No universal predictive superiority, causal policy benefit or individual behavior claim follows.

## Data provenance and access

The original public-source aggregate data are retrieved on demand rather than republishing their full raw CSVs. `fetch_data.py` uses exact upstream Git object IDs, checks blob integrity, and creates local CSVs in all three stages. No credentials are required for the public GitHub endpoints, subject to rate limits. Cavari conversion may produce version-dependent CSV formatting; the source blob is pinned and the expected archive CSV hash is recorded. Public availability does not itself establish all redistribution rights. The upstream package license notices are GPL (>= 2) for tseffects and GPL-3 for wooldridge; underlying study rights are not independently established. These notices do not assign a license to the original GIFT research code. Archived predictions and numerical outputs are aggregate research results.

- Amnon Cavari (2019), *Evaluating the President on Your Priorities: Issue Priorities, Policy Performance, and Presidential Approval, 1981–2016*, Presidential Studies Quarterly 49(4), 798–826. [DOI](https://doi.org/10.1111/psq.12594). [tseffects documentation](https://cran.r-project.org/web/packages/tseffects/refman/tseffects.html) and [R source data](https://github.com/cran/tseffects/blob/master/data/approval.rda).
- Laurel Harbridge, Jon A. Krosnick and Jeffrey M. Wooldridge, *Presidential Approval and Gas Prices: Sociotropic or Pocketbook Influence?* [Wooldridge dataset documentation](https://search.r-project.org/CRAN/refmans/wooldridge/html/approval.html); [Rdatasets distributed CSV](https://github.com/vincentarelbundock/Rdatasets/blob/master/csv/wooldridge/approval.csv).

These time series overlap in country and time, and original release vintages are not established. The target is a population-level approval transition, not an individual vote, ideological change, or welfare measure. This repository is a retrospective benchmark and exploratory methodological study, not a policy intervention evaluation.
