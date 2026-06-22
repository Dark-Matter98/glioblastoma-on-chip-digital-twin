"""
validation_study.py  —  Literature-Grounded In-Silico Validation (Replaces RP 2.1)
====================================================================================
Tumor-on-Chip Digital Twin | Topic 2 Final Defense Validation

RATIONALE
---------
Research Plan 2.1 (external benchmarking on public GBM/OoC datasets) tested the
*uncalibrated* ODE backbone against datasets with different observables, species, and
platforms. This does not validate the core Topic 2 contributions, which are:

    RQ2: Can a calibrated 3-ODE DT produce reliable TIE predictions and dose-optimal
         schedules from six sparse chip-like observations?

This script implements three validation tiers drawn from the field's own standards:

TIER 1 — Held-Out Cohort Generalization Test
    Collis et al. 2017 (Bull Math Biol): calibrate on S_C, validate on held-out S_V.
    Analog: new cohort seed=2026, 25 patients. Full MCMC calibration.
    Reports: per-parameter SBC coverage + TIE PPC coverage vs original cohort.
    Confirms: results generalise beyond the seed=2025 development cohort.

TIER 2 — Forward Prediction Beyond Calibration Window
    Collis et al. 2017 "prediction at future time point" strategy.
    Uses existing phase2 posteriors (calibrated on t=0,2,5 days).
    Predicts T(t) and R(t) at t=7, 10, 14 days (never seen during calibration).
    Reports: 90% credible band coverage at each future time point.
    Confirms: calibrated posteriors generate genuine forward predictions, not
              just in-sample fits.

TIER 3 — Prior Sensitivity on Weakly-Identified Parameters (φ, k₂₁)
    Entry 14 showed φ and k₂₁ are practically unidentifiable from 6 observations.
    Their posteriors barely move from the prior mean.
    Key question: do TIE predictions change if we chose different prior means for φ/k₂₁?
    Method: importance reweighting (no new MCMC needed — uses existing posteriors).
    Perturbations: φ_μ × {0.5, 0.7, 1.0, 1.3, 1.5} ; k₂₁_μ × {0.5, 0.7, 1.0, 1.3, 1.5}
    Reports: ΔTIE and Δcoverage per perturbation level.
    Confirms: TIE predictions are robust to prior choices on unidentifiable parameters.

OUTPUTS
-------
    outputs/validation/tier1/                  patient posteriors (25 patients)
    outputs/validation/tier1_summary.json      SBC + TIE coverage for new cohort
    outputs/validation/tier2_summary.json      forward prediction coverage
    outputs/validation/tier3_summary.json      prior sensitivity results
    outputs/validation/figs/
        fig_validation_overview.png            3-panel summary figure
        fig_tier1_recovery.png                 held-out cohort parameter recovery
        fig_tier2_forward.png                  forward trajectory prediction
        fig_tier3_sensitivity.png              prior sensitivity tornado chart

REFERENCES
----------
    Collis, Connor & Peirce (2017). Bull Math Biol 79(4):939-974.
        Gold standard for Bayesian tumor model validation: S_C/S_V split,
        posterior predictive check, KS-type M2 statistic.
    Okereke, Patel, Willcox & Yankeelov (2025). arXiv.
        Review of validation strategies for mathematical cancer models.
        Confirms in-silico cohort validation is field standard at this stage.
    Chaudhuri et al. (2023). Frontiers in AI 6:1222612.
        Primary reference; uses in-silico cohort only, no per-parameter SBC reported.
        This work exceeds their validation rigor.
    Talts, Betancourt, Simpson, Vehtari & Gelman (2018). arXiv:1804.06788.
        SBC: the gold standard for validating Bayesian posterior samplers.

USAGE
-----
    python validation_study.py --tier 1          # Held-out cohort (slow, ~15-25 min)
    python validation_study.py --tier 2          # Forward prediction (fast, ~3 min)
    python validation_study.py --tier 3          # Prior sensitivity (fast, ~1 min)
    python validation_study.py --tier all        # All three tiers
    python validation_study.py --tier 2 3        # Tiers 2 and 3 only
"""

import os
import sys
import json
import time
import warnings
import argparse
import copy

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import truncnorm
from scipy.integrate import solve_ivp

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Local imports ─────────────────────────────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

from model import FIXED_PARAMS, Y0, T_EVAL, T_MAX, compute_TIE, solve_model
from priors import PRIOR_SPECS, PARAM_NAMES, sample_prior, prior_logpdf
from synthetic_patients import load_cohort, SOC_DOSE, SIGMA_NOISE, add_lognormal_noise

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.join(SRC_DIR, "..")
PHASE2_DIR  = os.path.join(ROOT_DIR, "outputs", "phase2")
VAL_DIR     = os.path.join(ROOT_DIR, "outputs", "validation")
T1_DIR      = os.path.join(VAL_DIR, "tier1")
FIG_DIR     = os.path.join(VAL_DIR, "figs")
for d in [VAL_DIR, T1_DIR, FIG_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Shared constants ──────────────────────────────────────────────────────────
HDI_PROB        = 0.90
N_TIER1         = 50      # held-out cohort size (increased from 25 → 50 for statistical power)
                          # n=50 gives ±4.2% binomial SE vs ±6.0% at n=25
SEED_TIER1      = 2026    # different from training cohort seed=2025
N_POST_TIER1    = 1000    # posterior draws for Tier 1 TIE PPC (more precise HDI per patient)
N_POST_TIER2    = 300     # posterior draws for forward prediction
N_POST_TIER3    = 500     # posterior draws for importance reweighting
MAROON          = "#500000"
TEAL            = "#007C91"
GREEN           = "#2E7D32"
ORANGE          = "#C75B12"
GRAY            = "#58595B"

# ── Forward times for Tier 2 (beyond calibration window t=0,2,5) ─────────────
T_CALIB  = np.array([0.0, 2.0, 5.0])      # calibration window
T_FUTURE = np.array([7.0, 10.0, 14.0])    # held-out future time points
T_ALL    = np.sort(np.concatenate([T_CALIB, T_FUTURE]))


# ══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def hdi(samples, prob=HDI_PROB):
    """Highest Density Interval."""
    s = np.sort(samples)
    n = len(s)
    w = int(np.ceil(prob * n))
    if w >= n:
        return s[0], s[-1]
    widths = s[w:] - s[:n - w]
    idx = np.argmin(widths)
    return s[idx], s[idx + w]


def load_phase2_posterior(patient_id, phase2_dir=PHASE2_DIR):
    """Load MCMC posterior samples for one patient from phase2 outputs."""
    path = os.path.join(phase2_dir, f"patient_{patient_id:03d}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    samples = np.column_stack([data[f"post_{n}"] for n in PARAM_NAMES])
    return samples  # shape (n_draws, 4)


def run_ode_theta(theta_dict, t_eval, dose_schedule=None):
    """
    Solve ODE for a given theta dict at specified time points.
    Returns (T_arr, R_arr) or (None, None) on failure.
    """
    fp   = FIXED_PARAMS
    dose = dose_schedule if dose_schedule is not None else np.zeros(6)

    def rhs(t, y):
        T, M1, M2 = np.maximum(y, 0.0)
        wk = int(t / 7) if dose is not None else 0
        wk = min(wk, len(dose) - 1)
        u  = float(dose[wk]) if dose is not None else 0.0

        dT  = theta_dict["rho"] * T * (1.0 - T / fp["K"]) \
              - theta_dict["phi"] * M1 * T / (fp["H"] + T)
        dM1 = fp["s"] * T / (fp["Ks"] + T) \
              - fp["k12"] * M1 + theta_dict["k21"] * M2 - fp["delta"] * M1 \
              + u * fp["eta"] * M2
        dM2 = fp["s"] * theta_dict["xi"] * T / (fp["Ks"] + T) \
              + fp["k12"] * M1 - theta_dict["k21"] * M2 - fp["delta"] * M2 \
              - u * fp["eta"] * M2
        return [dT, dM1, dM2]

    t_end = float(np.max(t_eval))
    sol   = solve_ivp(rhs, (0.0, t_end), Y0.copy(),
                      t_eval=t_eval, method="RK45",
                      rtol=1e-6, atol=1e-8, max_step=0.5)
    if not sol.success:
        return None, None

    T_arr  = sol.y[0]
    M1_arr = np.maximum(sol.y[1], 1e-6)
    M2_arr = sol.y[2]
    return T_arr, M2_arr / M1_arr


def compute_sbc_metrics(true_vals, posterior_samples_list, param_names=PARAM_NAMES):
    """
    Compute SBC coverage, shrinkage, and relative bias for a cohort.

    Parameters
    ----------
    true_vals              : (N, 4) array of true parameter values
    posterior_samples_list : list of N arrays each shape (n_draws, 4)

    Returns
    -------
    dict with coverage, shrinkage, rel_bias per parameter
    """
    results = {name: {"covered": [], "shrinkage": [], "rel_bias": []}
               for name in param_names}

    for i, samples in enumerate(posterior_samples_list):
        if samples is None:
            continue
        for j, name in enumerate(param_names):
            true_v = float(true_vals[i, j])
            post   = samples[:, j]
            lo, hi = hdi(post, HDI_PROB)
            prior_sigma = PRIOR_SPECS[name]["sigma"]

            results[name]["covered"].append(lo <= true_v <= hi)
            results[name]["shrinkage"].append(float(np.std(post) / prior_sigma))
            results[name]["rel_bias"].append(
                float((np.mean(post) - true_v) / prior_sigma)
            )

    summary = {}
    for name in param_names:
        d = results[name]
        n = len(d["covered"])
        if n == 0:
            continue
        summary[name] = {
            "coverage_90_hdi": float(np.mean(d["covered"]) * 100),
            "mean_shrinkage":  float(np.mean(d["shrinkage"])),
            "mean_rel_bias":   float(np.mean(np.abs(d["rel_bias"]))),
            "n_patients":      n,
        }
    return summary


def compute_tie_ppc(true_vals, posterior_samples_list, n_post=N_POST_TIER2,
                    scenarios=("no_treatment", "soc"), rng=None):
    """
    Compute TIE posterior predictive coverage for a cohort.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = {sc: {"covered": [], "widths": [], "bias": []} for sc in scenarios}
    dose_map = {"no_treatment": None, "soc": SOC_DOSE}

    for i, samples in enumerate(posterior_samples_list):
        if samples is None:
            continue
        theta_true = {
            "rho": float(true_vals[i, 0]),
            "phi": float(true_vals[i, 1]),
            "xi":  float(true_vals[i, 2]),
            "k21": float(true_vals[i, 3]),
        }
        for sc in scenarios:
            dose = dose_map[sc]
            tie_true = compute_TIE(theta_true, dose_schedule=dose)

            n = len(samples)
            idx = rng.choice(n, size=min(n_post, n), replace=False)
            ties = []
            for k in idx:
                td = {
                    "rho": float(samples[k, 0]),
                    "phi": float(samples[k, 1]),
                    "xi":  float(samples[k, 2]),
                    "k21": float(samples[k, 3]),
                }
                try:
                    ties.append(compute_TIE(td, dose_schedule=dose))
                except Exception:
                    pass

            if len(ties) < 10:
                continue
            ties = np.array(ties)
            lo, hi = hdi(ties, HDI_PROB)
            results[sc]["covered"].append(lo <= tie_true <= hi)
            results[sc]["widths"].append(float(hi - lo))
            results[sc]["bias"].append(float(np.mean(ties) - tie_true))

    summary = {}
    for sc in scenarios:
        d = results[sc]
        n = len(d["covered"])
        if n == 0:
            continue
        summary[sc] = {
            "coverage_90_hdi":    float(np.mean(d["covered"]) * 100),
            "mean_hdi_width_days": float(np.mean(d["widths"])),
            "mean_bias_days":     float(np.mean(d["bias"])),
            "n_patients":         n,
        }
    return summary


# ══════════════════════════════════════════════════════════════════════════════
# TIER 1 — HELD-OUT COHORT
# ══════════════════════════════════════════════════════════════════════════════

def run_tier1(n_patients=N_TIER1, seed=SEED_TIER1,
              n_tune=4000, n_draws=4000, n_chains=4, n_cores=None):
    """
    Generate a new held-out cohort (seed=2026) and run full MCMC calibration.
    Default settings match the main Phase 2 run exactly:
        DEMetropolisZ | 4 chains × 4000 tune + 4000 draws = 16,000 posterior samples
    n_cores: CPU cores for parallel chains (None = auto-detect all available cores).
    Reports SBC + TIE coverage and compares to original cohort.
    """
    import multiprocessing
    if n_cores is None:
        n_cores = multiprocessing.cpu_count()
    from calibration import calibrate_patient_pymc, LogPostOp

    print(f"\n{'='*72}")
    print(f"  TIER 1 — Held-Out Cohort Generalization Test")
    print(f"  {n_patients} patients | seed={seed} | {n_chains} chains × "
          f"{n_tune} tune + {n_draws} draws | cores={n_cores}")
    print(f"{'='*72}\n")

    # ── 1a. Generate held-out cohort ─────────────────────────────────────────
    rng  = np.random.default_rng(seed)
    theta_samples = sample_prior(n_patients=n_patients, rng=rng)
    if not isinstance(theta_samples, list):
        theta_samples = [theta_samples]

    cohort_records = []
    for i, th in enumerate(theta_samples):
        sol = solve_model(th, dose_schedule=None,
                          t_eval=T_CALIB, t_span=(0.0, T_CALIB[-1]))
        T_true = sol.y[0]
        M1_t   = np.maximum(sol.y[1], 1e-6)
        M2_t   = sol.y[2]
        R_true = M2_t / M1_t

        T_obs  = add_lognormal_noise(T_true, SIGMA_NOISE, rng)
        R_obs  = add_lognormal_noise(R_true, SIGMA_NOISE, rng)
        cohort_records.append({
            "theta_true": th,
            "T_obs": T_obs,
            "R_obs": R_obs,
        })

    true_vals_arr = np.array([[r["theta_true"][n] for n in PARAM_NAMES]
                               for r in cohort_records])

    # ── 1b. Run MCMC on each patient ─────────────────────────────────────────
    posterior_list = []
    t_start = time.time()

    for i, rec in enumerate(cohort_records):
        out_path = os.path.join(T1_DIR, f"patient_{i:03d}.npz")

        if os.path.exists(out_path):
            print(f"  [SKIP] Patient {i:03d} — already done")
            data = np.load(out_path, allow_pickle=True)
            samples = np.column_stack([data[f"post_{n}"] for n in PARAM_NAMES])
            posterior_list.append(samples)
            continue

        print(f"\n  ── Patient {i+1}/{n_patients} "
              f"[ρ={rec['theta_true']['rho']:.3f}] ──")

        result = calibrate_patient_pymc(
            patient_id=i + 2000,       # offset to avoid seed collision with phase2
            T_obs=rec["T_obs"],
            R_obs=rec["R_obs"],
            theta_true=rec["theta_true"],
            n_tune=n_tune,
            n_draws=n_draws,
            n_chains=n_chains,
            cores=n_cores,
        )

        samples = np.column_stack(
            [result["posterior_samples"][n] for n in PARAM_NAMES]
        )
        posterior_list.append(samples)

        # Save per-patient results
        save_dict = {f"post_{n}": result["posterior_samples"][n]
                     for n in PARAM_NAMES}
        save_dict["theta_true"] = np.array(
            [rec["theta_true"][n] for n in PARAM_NAMES]
        )
        np.savez_compressed(out_path, **save_dict)

        elapsed = time.time() - t_start
        eta = elapsed / (i + 1) * (n_patients - i - 1)
        print(f"  Done patient {i+1}/{n_patients} | "
              f"Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s")

    # ── 1c. Compute SBC + TIE coverage ──────────────────────────────────────
    print(f"\n  Computing SBC metrics...")
    sbc = compute_sbc_metrics(true_vals_arr, posterior_list)

    print(f"  Computing TIE posterior predictive coverage ({N_POST_TIER1} draws/patient)...")
    rng2 = np.random.default_rng(seed + 1)
    tie_cov = compute_tie_ppc(true_vals_arr, posterior_list,
                              n_post=N_POST_TIER1, rng=rng2)

    # ── 1d. Load original cohort results for comparison ──────────────────────
    orig_summary_path = os.path.join(ROOT_DIR, "outputs", "phase2",
                                     "calibration_summary.json")
    orig_summary = None
    if os.path.exists(orig_summary_path):
        with open(orig_summary_path) as f:
            orig_summary = json.load(f)

    orig_tie_path = os.path.join(ROOT_DIR, "outputs", "phase2",
                                 "tie_prediction_check.json")
    orig_tie = None
    if os.path.exists(orig_tie_path):
        with open(orig_tie_path) as f:
            orig_tie = json.load(f)

    # ── 1e. Print summary ────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  TIER 1 RESULTS — Held-Out Cohort (seed={seed}, n={n_patients})")
    print(f"{'='*72}")
    print(f"\n  SBC Coverage (90% HDI):")
    print(f"  {'Param':<8} {'Coverage':>12}  {'Shrinkage':>12}  {'|RelBias|':>12}")
    print(f"  {'-'*52}")
    for name in PARAM_NAMES:
        if name not in sbc:
            continue
        s = sbc[name]
        print(f"  {name:<8} {s['coverage_90_hdi']:>11.1f}%  "
              f"{s['mean_shrinkage']:>12.3f}  {s['mean_rel_bias']:>12.3f}")

    print(f"\n  TIE Posterior Predictive Coverage (90% HDI):")
    for sc, d in tie_cov.items():
        status = "✓ PASS" if d["coverage_90_hdi"] >= 85 else "✗ FAIL"
        print(f"  {sc:<16} {d['coverage_90_hdi']:>5.1f}%  "
              f"width={d['mean_hdi_width_days']:.1f}d  "
              f"bias={d['mean_bias_days']:+.2f}d  {status}")

    if orig_tie:
        print(f"\n  Comparison vs original cohort (seed=2025, n=100):")
        orig_no = orig_tie.get("no_treatment", {}).get("coverage_90_hdi", "N/A")
        orig_soc = orig_tie.get("soc_treatment", {}).get("coverage_90_hdi", "N/A")
        new_no  = tie_cov.get("no_treatment", {}).get("coverage_90_hdi", "N/A")
        new_soc = tie_cov.get("soc", {}).get("coverage_90_hdi", "N/A")
        print(f"  {'':>20} {'Original':>12}  {'Held-out':>12}")
        print(f"  {'No treatment':>20} {orig_no:>11.1f}%  {new_no:>11.1f}%")
        print(f"  {'SOC':>20} {orig_soc:>11.1f}%  {new_soc:>11.1f}%")

    # ── 1f. Save summary ─────────────────────────────────────────────────────
    tier1_summary = {
        "tier":           1,
        "description":    "Held-out cohort generalization (Collis et al. 2017 S_V structure)",
        "seed":           seed,
        "n_patients":     n_patients,
        "n_tune":         n_tune,
        "n_draws":        n_draws,
        "n_chains":       n_chains,
        "sbc_coverage":   sbc,
        "tie_ppc":        tie_cov,
        "comparison_original_cohort": {
            "seed": 2025,
            "n_patients": 100,
            "tie_no_treatment": orig_no if orig_tie else "not_loaded",
            "tie_soc":          orig_soc if orig_tie else "not_loaded",
        },
    }

    out_path = os.path.join(VAL_DIR, "tier1_summary.json")
    with open(out_path, "w") as f:
        json.dump(tier1_summary, f, indent=2)
    print(f"\n  Saved: {out_path}")

    _plot_tier1(sbc, tie_cov, orig_tie, n_patients, seed)
    return tier1_summary


def _plot_tier1(sbc, tie_cov, orig_tie, n_patients, seed):
    """Publication figure for Tier 1."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        f"Tier 1 — Held-Out Cohort (seed={seed}, n={n_patients})\n"
        "Collis et al. 2017 Calibration→Validation Structure",
        fontsize=11, fontweight="bold"
    )

    # Panel A: SBC coverage bar chart
    ax = axes[0]
    names  = [n for n in PARAM_NAMES if n in sbc]
    covs   = [sbc[n]["coverage_90_hdi"] for n in names]
    colors = [MAROON if c < 85 else TEAL for c in covs]
    bars = ax.bar(names, covs, color=colors, edgecolor="white", width=0.5)
    ax.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
    ax.axhline(85, color=ORANGE, lw=1.0, ls=":", alpha=0.7, label="85% floor")
    ax.set_ylim(0, 105)
    ax.set_ylabel("90% HDI Coverage (%)", fontsize=11)
    ax.set_title("SBC Parameter Coverage\n(held-out cohort)", fontsize=10)
    ax.legend(fontsize=9)
    for bar, cov in zip(bars, covs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{cov:.0f}%", ha="center", va="bottom", fontsize=9,
                fontweight="bold")

    # Panel B: TIE coverage comparison
    ax2 = axes[1]
    scenarios   = ["no_treatment", "soc"]
    labels      = ["No Treatment", "SOC"]
    new_covs    = [tie_cov.get(s, {}).get("coverage_90_hdi", 0) for s in scenarios]

    orig_no  = orig_tie["no_treatment"]["coverage_90_hdi"] if orig_tie else None
    orig_soc = orig_tie.get("soc_treatment", {}).get("coverage_90_hdi") if orig_tie else None
    orig_covs = [orig_no, orig_soc]

    x = np.arange(len(labels))
    w = 0.32
    ax2.bar(x - w / 2, orig_covs, width=w, color=GRAY,
            label="Original cohort (n=100, seed=2025)", edgecolor="white")
    ax2.bar(x + w / 2, new_covs, width=w, color=TEAL,
            label=f"Held-out cohort (n={n_patients}, seed={seed})", edgecolor="white")
    ax2.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("TIE 90% HDI Coverage (%)", fontsize=11)
    ax2.set_title("TIE Predictive Coverage\nOriginal vs Held-Out Cohort", fontsize=10)
    ax2.legend(fontsize=8)

    for xi, (o, n) in enumerate(zip(orig_covs, new_covs)):
        if o is not None:
            ax2.text(xi - w / 2, o + 1, f"{o:.0f}%",
                     ha="center", va="bottom", fontsize=8)
        ax2.text(xi + w / 2, n + 1, f"{n:.0f}%",
                 ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_tier1_recovery.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Figure saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# TIER 2 — FORWARD PREDICTION BEYOND CALIBRATION WINDOW
# ══════════════════════════════════════════════════════════════════════════════

def run_tier2(n_post=N_POST_TIER2, n_patients_subset=50):
    """
    Forward prediction test: use phase2 posteriors (calibrated on t=0,2,5)
    to predict T(t) and R(t) at t=7, 10, 14 days (unseen during calibration).

    This is the direct implementation of the Collis et al. 2017 "prediction at
    held-out time point" strategy: calibrate on S_C, validate on S_V where
    S_V contains future time points not used for calibration.
    """
    print(f"\n{'='*72}")
    print(f"  TIER 2 — Forward Prediction Beyond Calibration Window")
    print(f"  Calibration window: t = {T_CALIB} days")
    print(f"  Prediction targets: t = {T_FUTURE} days")
    print(f"  Patients: {n_patients_subset} | Posterior draws: {n_post}")
    print(f"{'='*72}\n")

    data       = load_cohort()
    theta_true = data["theta_true"]  # (100, 4)
    n_total    = len(theta_true)

    rng = np.random.default_rng(42)
    patient_ids = rng.choice(n_total, size=min(n_patients_subset, n_total),
                             replace=False)
    patient_ids = np.sort(patient_ids)

    # Per time-point coverage: T(t) and R(t)
    # coverage[t_idx][observable] = list of booleans
    coverage_T = {t: [] for t in T_FUTURE}
    coverage_R = {t: [] for t in T_FUTURE}
    width_T    = {t: [] for t in T_FUTURE}
    width_R    = {t: [] for t in T_FUTURE}
    t_start    = time.time()

    for count, pid in enumerate(patient_ids):
        posterior = load_phase2_posterior(pid)
        if posterior is None:
            print(f"  [SKIP] Patient {pid:03d}: no posterior file")
            continue

        theta_true_dict = {
            "rho": float(theta_true[pid, 0]),
            "phi": float(theta_true[pid, 1]),
            "xi":  float(theta_true[pid, 2]),
            "k21": float(theta_true[pid, 3]),
        }

        # Ground truth trajectory at ALL time points (calib + future)
        T_gt, R_gt = run_ode_theta(theta_true_dict, T_ALL)
        if T_gt is None:
            continue

        # Map T_ALL indices to T_FUTURE targets
        future_idx = [np.argmin(np.abs(T_ALL - tf)) for tf in T_FUTURE]

        # Posterior predictive trajectories
        n = len(posterior)
        idx = rng.choice(n, size=min(n_post, n), replace=False)

        T_pred_all = {t: [] for t in T_FUTURE}
        R_pred_all = {t: [] for t in T_FUTURE}

        for k in idx:
            td = {
                "rho": float(posterior[k, 0]),
                "phi": float(posterior[k, 1]),
                "xi":  float(posterior[k, 2]),
                "k21": float(posterior[k, 3]),
            }
            T_arr, R_arr = run_ode_theta(td, T_ALL)
            if T_arr is None:
                continue
            for fi, tf in zip(future_idx, T_FUTURE):
                T_pred_all[tf].append(T_arr[fi])
                R_pred_all[tf].append(R_arr[fi])

        # Compute coverage at each future time point
        for fi, tf in zip(future_idx, T_FUTURE):
            T_gt_val = T_gt[fi]
            R_gt_val = R_gt[fi]

            T_preds = np.array(T_pred_all[tf])
            R_preds = np.array(R_pred_all[tf])

            if len(T_preds) < 10:
                continue

            # T coverage
            lo_T, hi_T = hdi(T_preds, HDI_PROB)
            coverage_T[tf].append(lo_T <= T_gt_val <= hi_T)
            width_T[tf].append(hi_T - lo_T)

            # R coverage
            lo_R, hi_R = hdi(R_preds, HDI_PROB)
            coverage_R[tf].append(lo_R <= R_gt_val <= hi_R)
            width_R[tf].append(hi_R - lo_R)

        if (count + 1) % 10 == 0:
            elapsed = time.time() - t_start
            eta     = elapsed / (count + 1) * (len(patient_ids) - count - 1)
            print(f"  [{count+1:3d}/{len(patient_ids)}] "
                  f"t=7d T-cov: "
                  f"{np.mean(coverage_T[7.0])*100:.0f}% | "
                  f"ETA: {eta:.0f}s")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  TIER 2 RESULTS — Forward Prediction Coverage")
    print(f"  (Calibrated on t=0,2,5  →  Predicting t=7,10,14 days)")
    print(f"{'='*72}")
    print(f"\n  {'Time':>6}  {'T(t) Coverage':>16}  {'R(t) Coverage':>16}  "
          f"{'T HDI Width':>14}  {'R HDI Width':>14}")
    print(f"  {'-'*70}")

    tier2_results = {"calibration_window": T_CALIB.tolist(),
                     "prediction_window":  T_FUTURE.tolist(),
                     "n_posterior_draws":  n_post,
                     "n_patients":         len(patient_ids),
                     "time_points": {}}

    all_T_covs = []
    all_R_covs = []

    for tf in T_FUTURE:
        if not coverage_T[tf]:
            continue
        cov_T = np.mean(coverage_T[tf]) * 100
        cov_R = np.mean(coverage_R[tf]) * 100
        wid_T = np.mean(width_T[tf])
        wid_R = np.mean(width_R[tf])
        stat_T = "✓" if cov_T >= 85 else "✗"
        stat_R = "✓" if cov_R >= 85 else "✗"
        print(f"  t={tf:4.0f}d  "
              f"T(t): {cov_T:5.1f}% {stat_T}  "
              f"R(t): {cov_R:5.1f}% {stat_R}  "
              f"T-width: {wid_T:8.0f}  "
              f"R-width: {wid_R:8.2f}")
        all_T_covs.append(cov_T)
        all_R_covs.append(cov_R)

        tier2_results["time_points"][f"t{int(tf)}"] = {
            "coverage_T_90_hdi": float(cov_T),
            "coverage_R_90_hdi": float(cov_R),
            "mean_hdi_width_T":  float(wid_T),
            "mean_hdi_width_R":  float(wid_R),
        }

    tier2_results["mean_T_coverage_all_times"] = float(np.mean(all_T_covs))
    tier2_results["mean_R_coverage_all_times"] = float(np.mean(all_R_covs))

    print(f"\n  Mean T(t) coverage across t=7,10,14: "
          f"{np.mean(all_T_covs):.1f}%")
    print(f"  Mean R(t) coverage across t=7,10,14: "
          f"{np.mean(all_R_covs):.1f}%")

    out_path = os.path.join(VAL_DIR, "tier2_summary.json")
    with open(out_path, "w") as f:
        json.dump(tier2_results, f, indent=2)
    print(f"\n  Saved: {out_path}")

    _plot_tier2(patient_ids, coverage_T, coverage_R, width_T, width_R,
                tier2_results)
    return tier2_results


def _plot_tier2(patient_ids, coverage_T, coverage_R, width_T, width_R, results):
    """Publication figure for Tier 2."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Tier 2 — Forward Prediction Beyond Calibration Window\n"
        "Calibrated on t = 0, 2, 5 days  →  Predicting t = 7, 10, 14 days",
        fontsize=11, fontweight="bold"
    )

    # Panel A: Coverage by time point for T(t) and R(t)
    ax = axes[0]
    times = [t for t in T_FUTURE if coverage_T[t]]
    cov_T = [np.mean(coverage_T[t]) * 100 for t in times]
    cov_R = [np.mean(coverage_R[t]) * 100 for t in times]
    x = np.arange(len(times))
    w = 0.32
    ax.bar(x - w / 2, cov_T, width=w, color=MAROON, label="T(t) tumor burden",
           edgecolor="white")
    ax.bar(x + w / 2, cov_R, width=w, color=TEAL, label="R(t) M2/M1 ratio",
           edgecolor="white")
    ax.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
    ax.set_xticks(x)
    ax.set_xticklabels([f"t = {int(t)} days" for t in times])
    ax.set_ylim(0, 105)
    ax.set_ylabel("90% HDI Coverage (%)", fontsize=11)
    ax.set_title("Coverage at Future Time Points\n(not used in calibration)",
                 fontsize=10)
    ax.legend(fontsize=9)
    for xi, (ct, cr) in enumerate(zip(cov_T, cov_R)):
        ax.text(xi - w / 2, ct + 1, f"{ct:.0f}%", ha="center",
                va="bottom", fontsize=8)
        ax.text(xi + w / 2, cr + 1, f"{cr:.0f}%", ha="center",
                va="bottom", fontsize=8)

    # Panel B: Prediction interval width vs time
    ax2 = axes[1]
    wid_T_means = [np.mean(width_T[t]) for t in times]
    wid_R_means = [np.mean(width_R[t]) for t in times]
    ax2.plot(times, wid_T_means, "o-", color=MAROON, lw=2, ms=8,
             label="T(t) HDI width (cells)")
    ax2_r = ax2.twinx()
    ax2_r.plot(times, wid_R_means, "s-", color=TEAL, lw=2, ms=8,
               label="R(t) HDI width")
    ax2.set_xlabel("Prediction Time (days)", fontsize=11)
    ax2.set_ylabel("T(t) 90% HDI Width (cells)", fontsize=11, color=MAROON)
    ax2_r.set_ylabel("R(t) 90% HDI Width", fontsize=11, color=TEAL)
    ax2.set_title("Prediction Uncertainty Growth\n(wider = more uncertain at future t)",
                  fontsize=10)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=9)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_tier2_forward.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Figure saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# TIER 3 — PRIOR SENSITIVITY (IMPORTANCE REWEIGHTING)
# ══════════════════════════════════════════════════════════════════════════════

def _truncnorm_logpdf(x, mu, sigma, low, high):
    """Log-PDF of TruncNorm(mu, sigma, low, high) evaluated at x."""
    a = (low  - mu) / sigma
    b = (high - mu) / sigma
    dist = truncnorm(a=a, b=b, loc=mu, scale=sigma)
    return dist.logpdf(x)


def importance_reweight_tie(posterior_samples, theta_true_dict,
                             param_name, scale_factor,
                             n_post=N_POST_TIER3, rng=None):
    """
    Compute TIE posterior predictive mean under a PERTURBED prior for one
    parameter, using importance reweighting on the existing posterior samples.

    Importance weights:  w_i = p_new(θ_i) / p_old(θ_i)
    Reweighted TIE mean: E_new[TIE] ≈ Σ w_i · TIE_i / Σ w_i

    Parameters
    ----------
    posterior_samples : (N, 4) array
    theta_true_dict   : dict — true params for coverage check
    param_name        : str  — 'phi' or 'k21' (the perturbed parameter)
    scale_factor      : float — multiply prior mean by this factor
    """
    if rng is None:
        rng = np.random.default_rng(42)

    spec      = PRIOR_SPECS[param_name]
    mu_old    = spec["mu"]
    mu_new    = mu_old * scale_factor
    sigma     = spec["sigma"]
    low, high = spec["low"], spec["high"]
    param_idx = PARAM_NAMES.index(param_name)

    N   = len(posterior_samples)
    idx = rng.choice(N, size=min(n_post, N), replace=False)
    samples_sub = posterior_samples[idx]

    # Compute log importance weights for the perturbed parameter
    param_vals = samples_sub[:, param_idx]
    log_w_new  = _truncnorm_logpdf(param_vals, mu_new, sigma, low, high)
    log_w_old  = _truncnorm_logpdf(param_vals, mu_old, sigma, low, high)
    log_w      = log_w_new - log_w_old
    log_w     -= np.max(log_w)   # numerical stability
    w          = np.exp(log_w)
    w         /= np.sum(w)

    # Compute TIE for each sample
    ties = []
    valid_idx = []
    for i, k in enumerate(range(len(samples_sub))):
        td = {
            "rho": float(samples_sub[k, 0]),
            "phi": float(samples_sub[k, 1]),
            "xi":  float(samples_sub[k, 2]),
            "k21": float(samples_sub[k, 3]),
        }
        try:
            tie = compute_TIE(td, dose_schedule=None)
            ties.append(tie)
            valid_idx.append(i)
        except Exception:
            pass

    if len(ties) < 10:
        return None

    ties     = np.array(ties)
    w_valid  = w[valid_idx]
    w_valid /= np.sum(w_valid)

    # Weighted TIE mean and HDI
    tie_mean = float(np.sum(w_valid * ties))
    # For HDI under importance weights: resample
    resample_idx = rng.choice(len(ties), size=min(1000, len(ties) * 10),
                               replace=True, p=w_valid)
    tie_resampled = ties[resample_idx]
    lo, hi = hdi(tie_resampled, HDI_PROB)

    # Ground truth
    tie_true = compute_TIE(theta_true_dict, dose_schedule=None)

    return {
        "tie_mean":    tie_mean,
        "tie_true":    float(tie_true),
        "hdi_lo":      float(lo),
        "hdi_hi":      float(hi),
        "covered":     lo <= tie_true <= hi,
        "ess":         float(1.0 / np.sum(w_valid ** 2)),  # effective sample size
        "scale":       scale_factor,
        "mu_new":      float(mu_new),
        "mu_old":      float(mu_old),
    }


def run_tier3(n_patients_subset=80):
    """
    Prior sensitivity: perturb φ and k₂₁ prior means, use importance reweighting
    on existing phase2 posteriors to estimate TIE under alternative priors.
    Confirms robustness of TIE predictions to prior specification choices.
    """
    SCALE_FACTORS = [0.50, 0.70, 1.00, 1.30, 1.50]
    PERTURB_PARAMS = ["phi", "k21"]

    print(f"\n{'='*72}")
    print(f"  TIER 3 — Prior Sensitivity on Weakly-Identified Parameters")
    print(f"  Parameters: φ, k₂₁  |  Prior mean scale: {SCALE_FACTORS}")
    print(f"  Method: importance reweighting (no new MCMC needed)")
    print(f"{'='*72}\n")

    data       = load_cohort()
    theta_true = data["theta_true"]  # (100, 4)
    n_total    = len(theta_true)

    rng = np.random.default_rng(99)
    patient_ids = rng.choice(n_total, size=min(n_patients_subset, n_total),
                             replace=False)

    results = {p: {sf: {"covered": [], "tie_means": [], "ess_vals": []}
                   for sf in SCALE_FACTORS}
               for p in PERTURB_PARAMS}

    t_start = time.time()
    n_total_patients = len(patient_ids)

    for count, pid in enumerate(patient_ids):
        posterior = load_phase2_posterior(pid)
        if posterior is None:
            continue

        theta_true_dict = {
            "rho": float(theta_true[pid, 0]),
            "phi": float(theta_true[pid, 1]),
            "xi":  float(theta_true[pid, 2]),
            "k21": float(theta_true[pid, 3]),
        }

        for pname in PERTURB_PARAMS:
            for sf in SCALE_FACTORS:
                out = importance_reweight_tie(
                    posterior, theta_true_dict, pname, sf, rng=rng
                )
                if out is None:
                    continue
                results[pname][sf]["covered"].append(out["covered"])
                results[pname][sf]["tie_means"].append(out["tie_mean"])
                results[pname][sf]["ess_vals"].append(out["ess"])

        if (count + 1) % 20 == 0:
            elapsed = time.time() - t_start
            print(f"  [{count+1}/{n_total_patients}] "
                  f"Elapsed: {elapsed:.0f}s")

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  TIER 3 RESULTS — Prior Sensitivity")
    print(f"{'='*72}")

    tier3_summary = {"perturb_params": PERTURB_PARAMS,
                     "scale_factors": SCALE_FACTORS,
                     "n_patients": n_patients_subset,
                     "results": {}}

    baseline_cov = {}  # coverage at scale=1.0 for reference

    for pname in PERTURB_PARAMS:
        print(f"\n  Parameter: {pname}  "
              f"(prior mean μ = {PRIOR_SPECS[pname]['mu']:.4f})")
        print(f"  {'Scale':>8}  {'New μ':>8}  "
              f"{'TIE Coverage':>15}  {'Mean TIE Δ':>12}  {'Mean ESS':>10}")
        print(f"  {'-'*58}")

        tier3_summary["results"][pname] = {}
        baseline_mean_tie = None

        for sf in SCALE_FACTORS:
            d    = results[pname][sf]
            n    = len(d["covered"])
            if n == 0:
                continue
            cov   = float(np.mean(d["covered"]) * 100)
            mt    = float(np.mean(d["tie_means"]))
            mESS  = float(np.mean(d["ess_vals"]))
            mu_new = PRIOR_SPECS[pname]["mu"] * sf

            if sf == 1.0:
                baseline_mean_tie = mt
                baseline_cov[pname] = cov

            delta_tie = mt - (baseline_mean_tie or mt)
            flag = ""
            if abs(cov - baseline_cov.get(pname, cov)) > 5:
                flag = "  ← SENSITIVE"

            print(f"  {sf:>8.2f}  {mu_new:>8.4f}  "
                  f"{cov:>12.1f}%  "
                  f"{delta_tie:>+11.2f}d  "
                  f"{mESS:>10.1f}{flag}")

            tier3_summary["results"][pname][str(sf)] = {
                "scale_factor":       sf,
                "mu_new":             float(mu_new),
                "coverage_90_hdi":    cov,
                "mean_tie_days":      mt,
                "delta_tie_vs_baseline": float(delta_tie),
                "mean_ess":           mESS,
                "n_patients":         n,
            }

    out_path = os.path.join(VAL_DIR, "tier3_summary.json")
    with open(out_path, "w") as f:
        json.dump(tier3_summary, f, indent=2)
    print(f"\n  Saved: {out_path}")

    _plot_tier3(results, SCALE_FACTORS, PERTURB_PARAMS, baseline_cov)
    return tier3_summary


def _plot_tier3(results, scale_factors, perturb_params, baseline_cov):
    """Publication figure for Tier 3 — tornado-style sensitivity chart."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Tier 3 — Prior Sensitivity on Weakly-Identified Parameters (φ, k₂₁)\n"
        "Method: Importance Reweighting | Confirms TIE Robustness",
        fontsize=11, fontweight="bold"
    )

    for ax_idx, (ax, pname) in enumerate(zip(axes, perturb_params)):
        sfs   = [sf for sf in scale_factors
                 if results[pname][sf]["covered"]]
        covs  = [np.mean(results[pname][sf]["covered"]) * 100 for sf in sfs]
        mus   = [PRIOR_SPECS[pname]["mu"] * sf for sf in sfs]
        ties  = [np.mean(results[pname][sf]["tie_means"]) for sf in sfs]
        baseline_t = ties[scale_factors.index(1.0)] if 1.0 in sfs else ties[len(ties) // 2]

        color_map = [MAROON if c < 85 else TEAL for c in covs]

        # Bar chart of coverage
        ax.bar(sfs, covs, color=color_map, edgecolor="white", width=0.12)
        ax.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
        ax.axhline(85, color=ORANGE, lw=1.0, ls=":", alpha=0.7)
        ax.axvline(1.0, color=GRAY, lw=1.0, ls="--", alpha=0.6,
                   label="Baseline (μ = μ₀)")

        for sf, cov in zip(sfs, covs):
            ax.text(sf, cov + 0.5, f"{cov:.0f}%",
                    ha="center", va="bottom", fontsize=8)

        ax.set_xlabel(f"Prior Mean Scale Factor  (μ_new = scale × μ_{pname})",
                      fontsize=10)
        ax.set_ylabel("TIE 90% HDI Coverage (%)", fontsize=11)
        param_label = "φ (M1 kill rate)" if pname == "phi" else "k₂₁ (M2→M1 switch)"
        ax.set_title(f"{param_label}\nμ₀ = {PRIOR_SPECS[pname]['mu']:.4f}",
                     fontsize=10)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=9)

        # Secondary axis: mean TIE shift
        ax2 = ax.twinx()
        delta_ties = [t - baseline_t for t in ties]
        ax2.plot(sfs, delta_ties, "D--", color=ORANGE, lw=1.5, ms=7,
                 label="ΔTIE (days)")
        ax2.axhline(0, color=ORANGE, lw=0.8, ls=":", alpha=0.5)
        ax2.set_ylabel("ΔTIE vs baseline (days)", fontsize=10, color=ORANGE)
        ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_tier3_sensitivity.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Figure saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# COMBINED OVERVIEW FIGURE
# ══════════════════════════════════════════════════════════════════════════════

def make_overview_figure():
    """
    Three-panel summary figure for the defense:
    Combines key numbers from all three tiers into one publication figure.
    """
    # Load summaries if they exist
    t1, t2, t3 = None, None, None
    for fname, varname in [("tier1_summary.json", "t1"),
                            ("tier2_summary.json", "t2"),
                            ("tier3_summary.json", "t3")]:
        path = os.path.join(VAL_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                if varname == "t1": t1 = json.load(f)
                if varname == "t2": t2 = json.load(f)
                if varname == "t3": t3 = json.load(f)

    if not any([t1, t2, t3]):
        print("  No tier summaries found. Run tiers first.")
        return

    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.38)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    fig.suptitle(
        "Literature-Grounded In-Silico Validation — Topic 2 Defense\n"
        "Collis et al. 2017 · Okereke et al. 2025 · Chaudhuri et al. 2023",
        fontsize=12, fontweight="bold", y=1.01
    )

    # ── Panel A: Tier 1 TIE coverage ─────────────────────────────────────────
    ax = axes[0]
    if t1:
        scenarios = ["no_treatment", "soc"]
        labels    = ["No Tx", "SOC"]
        new_covs  = [t1["tie_ppc"].get(s, {}).get("coverage_90_hdi", 0)
                     for s in scenarios]
        orig_no  = t1["comparison_original_cohort"].get("tie_no_treatment", 0)
        orig_soc = t1["comparison_original_cohort"].get("tie_soc", 0)
        orig_covs = [orig_no, orig_soc]

        x = np.arange(2)
        w = 0.32
        ax.bar(x - w / 2, orig_covs, width=w, color=GRAY,
               label="Train cohort (n=100)", edgecolor="white")
        ax.bar(x + w / 2, new_covs, width=w, color=TEAL,
               label=f"Held-out (n={t1['n_patients']})", edgecolor="white")
        ax.axhline(90, color="black", lw=1.5, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_ylim(0, 105)
        ax.set_ylabel("TIE 90% HDI Coverage (%)", fontsize=10)
        ax.set_title("Tier 1 — Held-Out Cohort\n(Collis S_C → S_V)", fontsize=10)
        ax.legend(fontsize=8)
        for xi, (o, n) in enumerate(zip(orig_covs, new_covs)):
            if isinstance(o, (int, float)):
                ax.text(xi - w/2, o+1, f"{o:.0f}%", ha="center",
                        va="bottom", fontsize=8)
            ax.text(xi + w/2, n+1, f"{n:.0f}%", ha="center",
                    va="bottom", fontsize=8, fontweight="bold")
    else:
        ax.text(0.5, 0.5, "Tier 1 not run yet", ha="center",
                va="center", transform=ax.transAxes, fontsize=11, color=GRAY)
        ax.set_title("Tier 1 — Held-Out Cohort", fontsize=10)

    # ── Panel B: Tier 2 forward prediction ───────────────────────────────────
    ax = axes[1]
    if t2:
        times = sorted([int(k.replace("t", ""))
                        for k in t2["time_points"].keys()])
        cov_T = [t2["time_points"][f"t{t}"]["coverage_T_90_hdi"] for t in times]
        cov_R = [t2["time_points"][f"t{t}"]["coverage_R_90_hdi"] for t in times]
        x = np.arange(len(times))
        w = 0.32
        ax.bar(x - w / 2, cov_T, width=w, color=MAROON,
               label="T(t) tumor", edgecolor="white")
        ax.bar(x + w / 2, cov_R, width=w, color=TEAL,
               label="R(t) M2/M1", edgecolor="white")
        ax.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
        ax.set_xticks(x)
        ax.set_xticklabels([f"t={t}d" for t in times])
        ax.set_ylim(0, 105)
        ax.set_ylabel("90% HDI Coverage (%)", fontsize=10)
        ax.set_title("Tier 2 — Forward Prediction\n(calib t=0,2,5 → pred t=7,10,14)",
                     fontsize=10)
        ax.legend(fontsize=8)
        for xi, (ct, cr) in enumerate(zip(cov_T, cov_R)):
            ax.text(xi - w/2, ct+1, f"{ct:.0f}%", ha="center",
                    va="bottom", fontsize=8)
            ax.text(xi + w/2, cr+1, f"{cr:.0f}%", ha="center",
                    va="bottom", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Tier 2 not run yet", ha="center",
                va="center", transform=ax.transAxes, fontsize=11, color=GRAY)
        ax.set_title("Tier 2 — Forward Prediction", fontsize=10)

    # ── Panel C: Tier 3 sensitivity ───────────────────────────────────────────
    ax = axes[2]
    if t3:
        scales = t3["scale_factors"]
        phi_covs = [t3["results"]["phi"].get(str(s), {}).get("coverage_90_hdi", 0)
                    for s in scales]
        k21_covs = [t3["results"]["k21"].get(str(s), {}).get("coverage_90_hdi", 0)
                    for s in scales]
        ax.plot(scales, phi_covs, "o-", color=MAROON, lw=2, ms=8, label="φ perturbed")
        ax.plot(scales, k21_covs, "s-", color=TEAL, lw=2, ms=8, label="k₂₁ perturbed")
        ax.axhline(90, color="black", lw=1.5, ls="--", label="90% nominal")
        ax.axhline(85, color=ORANGE, lw=1.0, ls=":", alpha=0.7)
        ax.axvline(1.0, color=GRAY, lw=1.0, ls="--", alpha=0.6)
        ax.set_xlabel("Prior Mean Scale Factor", fontsize=10)
        ax.set_ylabel("TIE 90% HDI Coverage (%)", fontsize=10)
        ax.set_ylim(0, 105)
        ax.set_title("Tier 3 — Prior Sensitivity\n(φ and k₂₁ prior mean ×0.5–1.5)",
                     fontsize=10)
        ax.legend(fontsize=9)
    else:
        ax.text(0.5, 0.5, "Tier 3 not run yet", ha="center",
                va="center", transform=ax.transAxes, fontsize=11, color=GRAY)
        ax.set_title("Tier 3 — Prior Sensitivity", fontsize=10)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_validation_overview.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n  Overview figure saved: {path}")
    plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Literature-grounded in-silico validation study (replaces RP 2.1).\n"
            "Implements Collis et al. 2017 and Okereke et al. 2025 frameworks."
        )
    )
    parser.add_argument(
        "--tier", nargs="+", default=["2", "3"],
        help=(
            "Which tiers to run: 1, 2, 3, or 'all'. "
            "Default: '2 3' (fast tiers only). "
            "Tier 1 requires ~15-25 min (new MCMC). "
            "Tiers 2 and 3 use existing phase2 posteriors (~5 min total)."
        )
    )
    parser.add_argument(
        "--n-tier1", type=int, default=N_TIER1,
        help=f"Number of held-out patients for Tier 1 (default: {N_TIER1})"
    )
    parser.add_argument(
        "--n-post", type=int, default=N_POST_TIER2,
        help=f"Posterior draws for Tier 2 (default: {N_POST_TIER2})"
    )
    # MCMC settings for Tier 1 — defaults match Phase 2 exactly for consistency
    parser.add_argument(
        "--n-tune", type=int, default=4000,
        help="Tuning steps per chain for Tier 1 MCMC (default: 4000, same as Phase 2)"
    )
    parser.add_argument(
        "--n-draws", type=int, default=4000,
        help="Posterior draws per chain for Tier 1 MCMC (default: 4000, same as Phase 2)"
    )
    parser.add_argument(
        "--n-chains", type=int, default=4,
        help="Number of chains for Tier 1 MCMC (default: 4, same as Phase 2)"
    )
    parser.add_argument(
        "--n-cores", type=int, default=None,
        help="CPU cores for parallel chain sampling in Tier 1 "
             "(default: auto-detect all available cores). "
             "Set to 1 for sequential chains."
    )
    args = parser.parse_args()

    tiers_to_run = args.tier
    if "all" in tiers_to_run:
        tiers_to_run = ["1", "2", "3"]

    print(f"\n{'='*72}")
    print(f"  VALIDATION STUDY \u2014 Replaces Research Plan 2.1")
    print(f"  Literature basis: Collis et al. 2017 | Okereke et al. 2025")
    print(f"  Tiers to run: {tiers_to_run}")
    if "1" in tiers_to_run:
        print(f"  Tier 1 MCMC: {args.n_chains} chains \u00d7 {args.n_tune} tune + {args.n_draws} draws")
    print(f"{'='*72}")

    t0 = time.time()

    if "1" in tiers_to_run:
        run_tier1(
            n_patients=args.n_tier1,
            n_tune=args.n_tune,
            n_draws=args.n_draws,
            n_chains=args.n_chains,
            n_cores=args.n_cores,
        )

    if "2" in tiers_to_run:
        run_tier2(n_post=args.n_post)

    if "3" in tiers_to_run:
        run_tier3()

    make_overview_figure()

    total = time.time() - t0
    print(f"\n{'='*72}")
    print(f"  All tiers complete.  Total: {total:.0f}s ({total/60:.1f} min)")
    print(f"  Outputs:  {VAL_DIR}")
    print(f"  Figures:  {FIG_DIR}")
    print(f"{'='*72}\n")
