# A sparse-data Bayesian digital twin for glioblastoma-on-chip immunotherapy

Code accompanying the manuscript:

> **A sparse-data Bayesian digital twin for uncertainty-aware immunotherapy dose scheduling in glioblastoma-on-chip.**
> Prashant Dhakal, Jun Ma, Jian Tao, Shiren Wang. *Submitted to Computer Methods and Programs in Biomedicine* (2026).

The framework couples a three-compartment tumor–macrophage ordinary-differential-equation
(ODE) model with an R848-driven M2→M1 repolarization term, calibrates four case-specific
parameters from six sparse, chip-like measurements using gradient-free Bayesian MCMC,
reports which parameters the data can and cannot identify, propagates the posterior to a
clinically motivated endpoint (time to immune escape, TIE), and optimizes weekly dosing with
a risk-averse conditional-value-at-risk (CVaR) objective. It is validated with a three-tier
in-silico protocol (held-out cohort, forward-time prediction, prior sensitivity).

> **Scope.** This is a preclinical, *in-silico* methodology. It is intended to prioritize
> tumor-on-chip experiments, not to replace them, and is not a clinically validated planning tool.

## Repository layout

```
src/                         Python source
  model.py                   3-ODE tumor–macrophage model + TIE
  priors.py                  Prior specification for the four calibrated parameters
  synthetic_patients.py      Phase 1 — in-silico cohort + sparse observation model
  calibration.py             Phase 2 — DEMetropolisZ MCMC calibration
  run_phase2_parallel.py     Phase 2 — patient-parallel driver
  tie_prediction_check.py    Phase 2 — TIE posterior-predictive coverage
  optimize.py                Phase 3 — risk-aware (CVaR) dose optimization
  repolarization_analysis.py Phase 3b — macrophage-repolarization mechanism
  validation_study.py        Three-tier in-silico validation
  run_validation_pipeline.py Validation driver
  external_benchmarking.py   Transportability check vs. public datasets (reported as out-of-scope)
  *_figures.py, tier_A_figures.py, make_prior_table_and_fig.py, sanity_check.py
                             Figure/table generation and checks
outputs/                     Reference aggregate results (per-case .npz/figures are regenerated)
  phase2/calibration_summary.json
  phase3/optimization_summary.json
  phase3b/repolarization_summary.json
requirements.txt
LICENSE                      MIT
```

## Installation

Python 3.11 is recommended.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Random seeds are fixed for reproducibility (2025 for the training cohort; 2026 for the
held-out cohort and optimization). Scripts auto-resume from completed per-case files in
`outputs/`. Use each script's `--help` for available flags (e.g. `--full` runs all 100 cases).
Approximate wall-clock on a desktop workstation (Intel i9-13900HX):

| Step | Script | Produces | Cost |
|------|--------|----------|------|
| 1. Cohort (Phase 1) | `python src/synthetic_patients.py` | `outputs/cohort.npz`, baseline TIE stats | seconds |
| 2. Calibration (Phase 2) | `python src/run_phase2_parallel.py --full` | `outputs/phase2/patient_*.npz`, `calibration_summary.json` | ~110 s/case |
| 3. Endpoint coverage | `python src/tie_prediction_check.py` | `outputs/phase2/tie_prediction_check.json` | minutes |
| 4. Dose optimization (Phase 3) | `python src/optimize.py --full` | `outputs/phase3/patient_*.npz`, `optimization_summary.json` | ~7 min/case |
| 5. Repolarization (Phase 3b) | `python src/repolarization_analysis.py --full` | `outputs/phase3b/*.npz`, `repolarization_summary.json` | ~4 s/case |
| 6. Validation | `python src/run_validation_pipeline.py` | three-tier validation results | minutes–hours |
| Figures | `python src/phase2_figures.py`, `src/phase3_figures.py`, `src/repolarization_analysis.py --figures-only` | figures under `outputs/**/figs/` | minutes |

The committed `*_summary.json` files under `outputs/` are reference values to check a fresh
run against (e.g. 31% mean dose saving; +37% repolarization efficiency; per-parameter
interval coverage).

## Data availability

The in-house tumor-on-chip experiments that anchor the fixed parameters are endpoint-only and
are reported in the manuscript and its Supplementary Material. The public datasets used for the
transportability check are available from the Gene Expression Omnibus (accessions **GSE136001**,
**GSE296472**) and the original publications; they are referenced by accession and not
redistributed here.

## License

MIT — see [LICENSE](LICENSE).

## Citation

```bibtex
@unpublished{dhakal2026dt,
  title  = {A sparse-data Bayesian digital twin for uncertainty-aware immunotherapy dose scheduling in glioblastoma-on-chip},
  author = {Dhakal, Prashant and Ma, Jun and Tao, Jian and Wang, Shiren},
  note   = {Submitted to Computer Methods and Programs in Biomedicine},
  year   = {2026}
}
```
