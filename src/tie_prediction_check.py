"""
tie_prediction_check.py — Posterior Predictive Check on TIE
=============================================================
Tumor-on-Chip Digital Twin | Phase 2 → Phase 3 Gate

PURPOSE:
    Test whether the φ/k₂₁ parameter-level under-coverage (72%, 75%) propagates
    to prediction-level under-coverage on the quantity of interest: TIE (Time to
    Immune Escape). If TIE coverage ≥ 85%, the framework is validated for Phase 3
    treatment optimization.

METHODOLOGY:
    For each of the 100 synthetic patients:
        1. Load the MCMC posterior samples (16,000 draws of [ρ, φ, ξ, k₂₁])
        2. Subsample N_POST posterior draws for computational tractability
        3. For each posterior draw, compute TIE (no treatment) via forward model
        4. Compute 90% HDI of the TIE posterior predictive distribution
        5. Check: does the TRUE TIE (from θ_true) fall within the 90% HDI?

    Also compute:
        - TIE posterior predictive coverage (fraction of patients where TIE_true ∈ 90% HDI)
        - TIE prediction interval width (measure of uncertainty)
        - Comparison: SOC TIE coverage (same check under standard-of-care dosing)

USAGE:
    python tie_prediction_check.py                # Quick: 200 posterior draws
    python tie_prediction_check.py --n-post 500   # More draws for tighter estimate
    python tie_prediction_check.py --full          # All 16,000 draws (slow but exact)
"""

import os
import sys
import json
import time
import warnings

import numpy as np
import matplotlib.pyplot as plt

# Local imports
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from model import compute_TIE, FIXED_PARAMS, T_MAX
from priors import PARAM_NAMES, PRIOR_SPECS
from synthetic_patients import load_cohort, SOC_DOSE

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Configuration ────────────────────────────────────────────────────────────
PHASE2_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase2")
FIG_DIR    = os.path.join(PHASE2_DIR, "figs")
N_POST_DEFAULT = 200   # posterior draws to subsample (200 is fast; 500+ for precision)
HDI_PROB   = 0.90      # credible interval level


def hdi(samples, prob=0.90):
    """Compute Highest Density Interval from samples."""
    sorted_samples = np.sort(samples)
    n = len(sorted_samples)
    interval_size = int(np.ceil(prob * n))

    if interval_size >= n:
        return sorted_samples[0], sorted_samples[-1]

    # Find narrowest interval
    widths = sorted_samples[interval_size:] - sorted_samples[:n - interval_size]
    best_idx = np.argmin(widths)
    return sorted_samples[best_idx], sorted_samples[best_idx + interval_size]


def load_posterior_samples(patient_id):
    """Load MCMC posterior samples for one patient."""
    path = os.path.join(PHASE2_DIR, f"patient_{patient_id:03d}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    samples = np.column_stack([data[f"post_{name}"] for name in PARAM_NAMES])
    return samples  # shape: (n_draws, 4)


def compute_tie_distribution(posterior_samples, dose_schedule=None, n_post=200, rng=None):
    """
    Compute TIE for a subsample of posterior draws.

    Parameters
    ----------
    posterior_samples : array (N, 4) — posterior [rho, phi, xi, k21]
    dose_schedule     : array (6,) or None — weekly doses (None = no treatment)
    n_post            : int — number of draws to use
    rng               : numpy Generator

    Returns
    -------
    tie_values : array (n_post,) — TIE for each posterior draw
    """
    if rng is None:
        rng = np.random.default_rng(42)

    N = len(posterior_samples)
    if n_post >= N:
        indices = np.arange(N)
    else:
        indices = rng.choice(N, size=n_post, replace=False)

    tie_values = []
    for idx in indices:
        theta_vec = posterior_samples[idx]
        theta_dict = {
            "rho": float(theta_vec[0]),
            "phi": float(theta_vec[1]),
            "xi":  float(theta_vec[2]),
            "k21": float(theta_vec[3]),
        }
        try:
            tie = compute_TIE(theta_dict, dose_schedule=dose_schedule)
            tie_values.append(tie)
        except Exception:
            pass  # skip failed ODE solves

    return np.array(tie_values)


def run_prediction_check(n_post=N_POST_DEFAULT, check_soc=True):
    """
    Run the TIE posterior predictive check for all patients.

    Returns
    -------
    results : dict with coverage, per-patient details, and summary stats
    """
    # Load cohort for ground truth
    data = load_cohort()
    theta_true_all = data["theta_true"]  # (100, 4)

    n_patients = len(theta_true_all)
    rng = np.random.default_rng(2026)

    print(f"\n{'='*70}")
    print(f"  TIE POSTERIOR PREDICTIVE CHECK")
    print(f"  Patients: {n_patients} | Posterior draws: {n_post} | HDI: {HDI_PROB*100:.0f}%")
    print(f"{'='*70}\n")

    results_no_treat = []
    results_soc = []
    t_start = time.time()

    for i in range(n_patients):
        posterior = load_posterior_samples(i)
        if posterior is None:
            print(f"  [SKIP] Patient {i:03d}: no posterior file")
            continue

        # Ground truth TIE
        theta_true_dict = {
            "rho": float(theta_true_all[i, 0]),
            "phi": float(theta_true_all[i, 1]),
            "xi":  float(theta_true_all[i, 2]),
            "k21": float(theta_true_all[i, 3]),
        }
        tie_true_no_treat = compute_TIE(theta_true_dict, dose_schedule=None)

        # Posterior predictive TIE (no treatment)
        tie_post = compute_tie_distribution(posterior, dose_schedule=None, n_post=n_post, rng=rng)

        if len(tie_post) < 10:
            print(f"  [SKIP] Patient {i:03d}: too few valid TIE draws")
            continue

        lo, hi = hdi(tie_post, prob=HDI_PROB)
        covered = lo <= tie_true_no_treat <= hi

        results_no_treat.append({
            "patient_id": i,
            "tie_true": tie_true_no_treat,
            "tie_post_mean": float(np.mean(tie_post)),
            "tie_post_median": float(np.median(tie_post)),
            "tie_post_std": float(np.std(tie_post)),
            "hdi_lo": float(lo),
            "hdi_hi": float(hi),
            "hdi_width": float(hi - lo),
            "covered": bool(covered),
        })

        # SOC check
        if check_soc:
            tie_true_soc = compute_TIE(theta_true_dict, dose_schedule=SOC_DOSE)
            tie_post_soc = compute_tie_distribution(posterior, dose_schedule=SOC_DOSE, n_post=n_post, rng=rng)

            if len(tie_post_soc) >= 10:
                lo_s, hi_s = hdi(tie_post_soc, prob=HDI_PROB)
                covered_s = lo_s <= tie_true_soc <= hi_s
                results_soc.append({
                    "patient_id": i,
                    "tie_true": tie_true_soc,
                    "tie_post_mean": float(np.mean(tie_post_soc)),
                    "hdi_lo": float(lo_s),
                    "hdi_hi": float(hi_s),
                    "hdi_width": float(hi_s - lo_s),
                    "covered": bool(covered_s),
                })

        # Progress
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t_start
            eta = elapsed / (i + 1) * (n_patients - i - 1)
            cov_so_far = sum(r["covered"] for r in results_no_treat) / len(results_no_treat) * 100
            print(f"  [{i+1:3d}/{n_patients}] "
                  f"Coverage so far: {cov_so_far:.0f}% | "
                  f"ETA: {eta:.0f}s")

    elapsed_total = time.time() - t_start

    # ── Summary ──────────────────────────────────────────────────────────────
    n = len(results_no_treat)
    coverage_no_treat = sum(r["covered"] for r in results_no_treat) / n * 100
    mean_width_no_treat = np.mean([r["hdi_width"] for r in results_no_treat])
    mean_bias = np.mean([r["tie_post_mean"] - r["tie_true"] for r in results_no_treat])

    print(f"\n{'='*70}")
    print(f"  RESULTS — No Treatment TIE")
    print(f"{'='*70}")
    print(f"  90% HDI Coverage:     {coverage_no_treat:.1f}%  (target: ≥85%)")
    print(f"  Mean HDI width:       {mean_width_no_treat:.1f} days")
    print(f"  Mean TIE bias:        {mean_bias:.2f} days (post mean - true)")
    print(f"  Patients checked:     {n}")

    status = "PASS" if coverage_no_treat >= 85 else "MARGINAL" if coverage_no_treat >= 80 else "FAIL"
    print(f"  Status:               {status}")

    if check_soc and results_soc:
        n_s = len(results_soc)
        coverage_soc = sum(r["covered"] for r in results_soc) / n_s * 100
        mean_width_soc = np.mean([r["hdi_width"] for r in results_soc])

        print(f"\n  RESULTS — SOC Treatment TIE")
        print(f"  90% HDI Coverage:     {coverage_soc:.1f}%")
        print(f"  Mean HDI width:       {mean_width_soc:.1f} days")
        print(f"  Patients checked:     {n_s}")

    print(f"\n  Total time: {elapsed_total:.0f}s ({elapsed_total/60:.1f} min)")
    print(f"{'='*70}")

    # ── Save results ─────────────────────────────────────────────────────────
    summary = {
        "no_treatment": {
            "coverage_90_hdi": coverage_no_treat,
            "mean_hdi_width_days": float(mean_width_no_treat),
            "mean_bias_days": float(mean_bias),
            "n_patients": n,
            "status": status,
        },
        "n_posterior_draws": n_post,
        "hdi_prob": HDI_PROB,
    }

    if check_soc and results_soc:
        summary["soc_treatment"] = {
            "coverage_90_hdi": coverage_soc,
            "mean_hdi_width_days": float(mean_width_soc),
            "n_patients": n_s,
        }

    summary_path = os.path.join(PHASE2_DIR, "tie_prediction_check.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved: {summary_path}")

    # ── Generate figure ──────────────────────────────────────────────────────
    _plot_tie_coverage(results_no_treat, results_soc if check_soc else None, coverage_no_treat)

    return summary


def _plot_tie_coverage(results_no_treat, results_soc, coverage_no_treat):
    """Generate TIE prediction coverage figure."""
    os.makedirs(FIG_DIR, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Panel 1: TIE recovery plot (no treatment)
    ax = axes[0]
    true_ties = [r["tie_true"] for r in results_no_treat]
    post_means = [r["tie_post_mean"] for r in results_no_treat]
    hdi_los = [r["hdi_lo"] for r in results_no_treat]
    hdi_his = [r["hdi_hi"] for r in results_no_treat]
    covered = [r["covered"] for r in results_no_treat]

    for i in range(len(results_no_treat)):
        c = "#2980B9" if covered[i] else "#C0392B"
        marker = "o" if covered[i] else "x"
        yerr_lo = max(0, post_means[i] - hdi_los[i])
        yerr_hi = max(0, hdi_his[i] - post_means[i])
        ax.errorbar(
            true_ties[i], post_means[i],
            yerr=[[yerr_lo], [yerr_hi]],
            fmt=marker, color=c, markersize=5, capsize=2, lw=1, alpha=0.7,
        )

    lims = [0, 44]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.5, label="Perfect prediction")
    ax.set_xlabel("True TIE (days)", fontsize=12)
    ax.set_ylabel("Posterior mean TIE (days)", fontsize=12)
    ax.set_title(f"No Treatment — TIE Recovery\n90% HDI Coverage: {coverage_no_treat:.0f}%",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    # Panel 2: HDI width distribution
    ax2 = axes[1]
    widths = [r["hdi_width"] for r in results_no_treat]
    ax2.hist(widths, bins=25, color="#27AE60", edgecolor="white", alpha=0.8)
    ax2.axvline(np.mean(widths), color="red", lw=2, ls="--",
                label=f"Mean width: {np.mean(widths):.1f} days")
    ax2.set_xlabel("90% HDI Width (days)", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("TIE Prediction Interval Widths\n(narrower = more precise)",
                  fontsize=12, fontweight="bold")
    ax2.legend(fontsize=10)

    plt.suptitle("Phase 2 → 3 Gate: TIE Posterior Predictive Check", fontsize=14, fontweight="bold")
    plt.tight_layout()

    path = os.path.join(FIG_DIR, "fig_tie_prediction_check.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Saved: {path}")
    plt.close()


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="TIE Posterior Predictive Check")
    parser.add_argument("--n-post", type=int, default=N_POST_DEFAULT,
                        help=f"Number of posterior draws to use (default: {N_POST_DEFAULT})")
    parser.add_argument("--full", action="store_true",
                        help="Use all posterior draws (~16,000)")
    parser.add_argument("--no-soc", action="store_true",
                        help="Skip SOC treatment check")
    args = parser.parse_args()

    n_post = 16000 if args.full else args.n_post

    summary = run_prediction_check(n_post=n_post, check_soc=not args.no_soc)

    print(f"\nTIE prediction check complete.")
    if summary["no_treatment"]["status"] == "PASS":
        print("  ✓ PASS — Framework validated for Phase 3 treatment optimization.")
    elif summary["no_treatment"]["status"] == "MARGINAL":
        print("  ~ MARGINAL — Proceed with caution; prediction intervals may be slightly narrow.")
    else:
        print("  ✗ FAIL — Investigate prediction miscalibration before Phase 3.")
