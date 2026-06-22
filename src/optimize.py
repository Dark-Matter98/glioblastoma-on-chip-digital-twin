"""
optimize.py — Phase 3: Risk-Aware Dose Optimization
=====================================================
Tumor-on-Chip Digital Twin | Per-Patient Optimal R848 Scheduling

GOAL:
    For each synthetic patient, find the 6-week R848 dose schedule that
    MAXIMIZES Time to Immune Escape (TIE) while accounting for parameter
    uncertainty from the Phase 2 posterior.

FORMULATION (follows Chaudhuri et al. 2023, Sec. 2.5):
    maximize   CVaR_α [ TIE(θ, u) ]
      u ∈ ℝ⁶
    subject to:
        0 ≤ uₖ ≤ 10 µg/mL     for k = 1, ..., 6   (per-week cap)
        Σₖ uₖ ≤ D_max = 60 µg/mL                    (total budget)

    where:
        θ ~ posterior from Phase 2 MCMC
        CVaR_α = mean TIE over the worst α-fraction of posterior scenarios
                 (α = 0.10 → average of the 10% worst outcomes)

    CVaR is a risk-averse objective: it optimizes for the WORST-CASE scenarios,
    not the average. This protects against patients whose true parameters lie
    in the dangerous tail of the posterior.

OPTIMIZER:
    scipy.optimize.differential_evolution (gradient-free, global optimizer)
    - Works well for 6D continuous problems with box constraints
    - No gradient required (our ODE-based TIE is not differentiable)
    - Budget constraint handled via penalty method

COMPARISONS:
    For each patient, we compute TIE distributions under three regimens:
    1. No treatment:  u = [0, 0, 0, 0, 0, 0]
    2. SOC:           u = [10, 10, 10, 10, 10, 10]  (equal dosing)
    3. Optimized:     u = [u₁*, u₂*, u₃*, u₄*, u₅*, u₆*]

USAGE:
    python optimize.py -n 3                  # Quick test: 3 patients
    python optimize.py --full                # All 100 patients
    python optimize.py --full --n-post 200   # More posterior draws (slower, more precise)

OUTPUT:
    Per-patient .npz with optimal dose + TIE distributions
    Aggregate JSON summary
    Figures (via phase3_figures.py)
"""

import os
import sys
import json
import time
import logging
import warnings
from datetime import timedelta

import numpy as np
from scipy.optimize import differential_evolution

# Local imports
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from model import compute_TIE, FIXED_PARAMS, T_MAX
from priors import PARAM_NAMES, PRIOR_SPECS
from synthetic_patients import load_cohort, SOC_DOSE

warnings.filterwarnings("ignore")

# ── Configuration ────────────────────────────────────────────────────────────
PHASE2_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase2")
DEFAULT_OUTPUT_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase3")

N_POST_DEFAULT = 150    # posterior draws for optimization (speed vs accuracy)
N_POST_EVAL    = 300    # posterior draws for final evaluation of all 3 regimens
CVAR_ALPHA     = 0.10   # CVaR level: optimize worst 10% of outcomes
D_MAX          = 60.0   # total dose budget (µg/mL)
U_MAX          = 10.0   # per-week dose cap (µg/mL)
PENALTY_COEFF  = 50.0   # penalty for exceeding budget in objective

# Differential evolution settings
DE_MAXITER     = 80     # max optimizer iterations
DE_POPSIZE     = 12     # population size multiplier (12 × 6 dim = 72 candidates)
DE_TOL         = 0.01   # convergence tolerance
DE_SEED        = 2026   # reproducibility


# ── Logging ──────────────────────────────────────────────────────────────────
def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "optimization.log")

    logger = logging.getLogger("phase3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    return logger


# ── Load posterior samples ───────────────────────────────────────────────────
def load_posterior_samples(patient_id, phase2_dir=PHASE2_DIR):
    """Load MCMC posterior samples for one patient from Phase 2."""
    path = os.path.join(phase2_dir, f"patient_{patient_id:03d}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    samples = np.column_stack([data[f"post_{name}"] for name in PARAM_NAMES])
    return samples  # (N, 4)


# ── TIE evaluation for a dose schedule across posterior draws ────────────────
def evaluate_dose(dose_schedule, posterior_subset):
    """
    Compute TIE for a dose schedule across a set of posterior parameter draws.

    Parameters
    ----------
    dose_schedule    : array (6,) — weekly doses
    posterior_subset : array (n, 4) — posterior [rho, phi, xi, k21]

    Returns
    -------
    tie_values : array (n,) — TIE for each posterior draw
    """
    ties = []
    for row in posterior_subset:
        theta = {
            "rho": float(row[0]),
            "phi": float(row[1]),
            "xi":  float(row[2]),
            "k21": float(row[3]),
        }
        try:
            tie = compute_TIE(theta, dose_schedule=dose_schedule)
            ties.append(tie)
        except Exception:
            ties.append(0.0)  # worst case if ODE fails
    return np.array(ties)


def cvar_objective(dose_schedule, posterior_subset, alpha=CVAR_ALPHA):
    """
    Compute NEGATIVE CVaR_α of TIE (negative because we minimize).

    CVaR_α = mean of the worst α-fraction of TIE outcomes.
    We MINIMIZE negative CVaR = MAXIMIZE CVaR.

    Also includes penalty for violating total dose budget.

    Parameters
    ----------
    dose_schedule    : array (6,)
    posterior_subset : array (n, 4)
    alpha            : float, CVaR level (0.10 = worst 10%)

    Returns
    -------
    neg_cvar : float (to be minimized)
    """
    doses = np.asarray(dose_schedule)

    # Budget penalty
    total_dose = np.sum(doses)
    penalty = 0.0
    if total_dose > D_MAX:
        penalty = PENALTY_COEFF * (total_dose - D_MAX)

    # Compute TIE distribution
    ties = evaluate_dose(doses, posterior_subset)

    # CVaR: sort ascending, take mean of worst alpha fraction
    n_worst = max(1, int(alpha * len(ties)))
    sorted_ties = np.sort(ties)
    cvar = np.mean(sorted_ties[:n_worst])

    return -cvar + penalty  # minimize negative CVaR


# ── Per-patient optimization ─────────────────────────────────────────────────
def optimize_patient(patient_id, posterior_all, n_post_opt=N_POST_DEFAULT,
                     n_post_eval=N_POST_EVAL, alpha=CVAR_ALPHA, seed=DE_SEED):
    """
    Find the optimal dose schedule for one patient.

    Parameters
    ----------
    patient_id    : int
    posterior_all : array (N, 4) — full posterior samples
    n_post_opt    : int — draws used during optimization
    n_post_eval   : int — draws used for final evaluation
    alpha         : float — CVaR level
    seed          : int — random seed

    Returns
    -------
    result : dict with optimal dose, TIE distributions, and comparisons
    """
    rng = np.random.default_rng(seed + patient_id)

    # Subsample posterior for optimization (fixed subset for consistency)
    N = len(posterior_all)
    opt_idx = rng.choice(N, size=min(n_post_opt, N), replace=False)
    posterior_opt = posterior_all[opt_idx]

    # Subsample for evaluation (larger, different subset)
    eval_idx = rng.choice(N, size=min(n_post_eval, N), replace=False)
    posterior_eval = posterior_all[eval_idx]

    # ── Optimize ─────────────────────────────────────────────────────────────
    bounds = [(0.0, U_MAX)] * 6  # per-week bounds

    de_result = differential_evolution(
        func=cvar_objective,
        bounds=bounds,
        args=(posterior_opt, alpha),
        maxiter=DE_MAXITER,
        popsize=DE_POPSIZE,
        tol=DE_TOL,
        seed=seed + patient_id,
        disp=False,
        workers=1,
    )

    optimal_dose = np.clip(de_result.x, 0.0, U_MAX)

    # Enforce budget constraint: if over budget, scale down proportionally
    total = np.sum(optimal_dose)
    if total > D_MAX:
        optimal_dose = optimal_dose * (D_MAX / total)

    # ── Evaluate all 3 regimens on the evaluation posterior ──────────────────
    dose_none = np.zeros(6)
    dose_soc  = SOC_DOSE.copy()

    ties_none = evaluate_dose(dose_none, posterior_eval)
    ties_soc  = evaluate_dose(dose_soc, posterior_eval)
    ties_opt  = evaluate_dose(optimal_dose, posterior_eval)

    # Summary statistics
    def summarize_ties(ties, label):
        n_worst = max(1, int(alpha * len(ties)))
        sorted_t = np.sort(ties)
        return {
            "label":    label,
            "mean":     float(np.mean(ties)),
            "median":   float(np.median(ties)),
            "std":      float(np.std(ties)),
            "cvar_10":  float(np.mean(sorted_t[:n_worst])),
            "q05":      float(np.percentile(ties, 5)),
            "q95":      float(np.percentile(ties, 95)),
            "frac_no_escape": float(np.mean(ties >= T_MAX - 0.5)),
        }

    result = {
        "patient_id":      patient_id,
        "optimal_dose":    optimal_dose.tolist(),
        "total_dose":      float(np.sum(optimal_dose)),
        "de_success":      bool(de_result.success),
        "de_nfev":         int(de_result.nfev),
        "de_message":      str(de_result.message),
        "n_post_opt":      n_post_opt,
        "n_post_eval":     n_post_eval,
        "alpha":           alpha,
        "no_treatment":    summarize_ties(ties_none, "No treatment"),
        "soc":             summarize_ties(ties_soc, "SOC (10/wk)"),
        "optimized":       summarize_ties(ties_opt, "Optimized"),
        "ties_none":       ties_none,
        "ties_soc":        ties_soc,
        "ties_opt":        ties_opt,
    }

    return result


# ── Resume support ───────────────────────────────────────────────────────────
def get_completed_patients(output_dir):
    completed = set()
    if not os.path.isdir(output_dir):
        return completed
    for fname in os.listdir(output_dir):
        if fname.startswith("patient_") and fname.endswith(".npz"):
            try:
                pid = int(fname.replace("patient_", "").replace(".npz", ""))
                data = np.load(os.path.join(output_dir, fname), allow_pickle=True)
                if "optimal_dose" in data:
                    completed.add(pid)
            except Exception:
                pass
    return completed


# ── Cohort optimization ──────────────────────────────────────────────────────
def optimize_cohort(n_patients=None, start_from=0, output_dir=None,
                    n_post_opt=N_POST_DEFAULT, n_post_eval=N_POST_EVAL,
                    alpha=CVAR_ALPHA, resume=True):
    """Run dose optimization for the cohort."""
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    logger = setup_logging(output_dir)
    logger.info("=" * 70)
    logger.info("  PHASE 3: RISK-AWARE DOSE OPTIMIZATION")
    logger.info(f"  Objective: CVaR_{alpha:.0%} of TIE (worst {alpha*100:.0f}% scenarios)")
    logger.info(f"  Budget: D_max = {D_MAX} µg/mL | Per-week cap: {U_MAX} µg/mL")
    logger.info(f"  Posterior draws: {n_post_opt} (opt) / {n_post_eval} (eval)")
    logger.info(f"  Optimizer: DE (maxiter={DE_MAXITER}, popsize={DE_POPSIZE})")
    logger.info(f"  Output: {output_dir}")
    logger.info("=" * 70)

    # Load cohort
    data = load_cohort()
    theta_true_all = data["theta_true"]

    total_available = len(theta_true_all)
    if n_patients is None:
        n_patients = total_available
    end_idx = min(start_from + n_patients, total_available)
    patient_indices = list(range(start_from, end_idx))

    # Resume
    if resume:
        completed = get_completed_patients(output_dir)
        if completed:
            logger.info(f"  Resume: found {len(completed)} completed, skipping")
        patient_indices = [i for i in patient_indices if i not in completed]

    if not patient_indices:
        logger.info("  All patients already optimized!")
        return []

    logger.info(f"  Patients to optimize: {len(patient_indices)}")
    logger.info("")

    all_results = []
    timings = []
    session_start = time.time()

    for count, i in enumerate(patient_indices):
        posterior = load_posterior_samples(i)
        if posterior is None:
            logger.warning(f"  [SKIP] Patient {i:03d}: no posterior file")
            continue

        logger.info(f"[{count+1}/{len(patient_indices)}] Patient {i:03d}")

        t0 = time.time()
        try:
            result = optimize_patient(
                patient_id=i,
                posterior_all=posterior,
                n_post_opt=n_post_opt,
                n_post_eval=n_post_eval,
                alpha=alpha,
            )
            elapsed = time.time() - t0
            timings.append(elapsed)

            dose_str = "[" + ", ".join(f"{d:.1f}" for d in result["optimal_dose"]) + "]"
            logger.info(f"  Dose: {dose_str}  (total: {result['total_dose']:.1f} µg/mL)")
            logger.info(f"  TIE mean:  none={result['no_treatment']['mean']:.1f}d  "
                       f"SOC={result['soc']['mean']:.1f}d  "
                       f"opt={result['optimized']['mean']:.1f}d")
            logger.info(f"  TIE CVaR₁₀: none={result['no_treatment']['cvar_10']:.1f}d  "
                       f"SOC={result['soc']['cvar_10']:.1f}d  "
                       f"opt={result['optimized']['cvar_10']:.1f}d")

            # Improvement metrics
            soc_mean = result["soc"]["mean"]
            opt_mean = result["optimized"]["mean"]
            improvement = opt_mean - soc_mean
            logger.info(f"  Δ TIE (opt vs SOC): {improvement:+.1f} days")

            all_results.append(result)

            # Save individual result
            patient_file = os.path.join(output_dir, f"patient_{i:03d}.npz")
            np.savez_compressed(
                patient_file,
                optimal_dose=np.array(result["optimal_dose"]),
                total_dose=np.array(result["total_dose"]),
                ties_none=result["ties_none"],
                ties_soc=result["ties_soc"],
                ties_opt=result["ties_opt"],
                summary=json.dumps({
                    k: v for k, v in result.items()
                    if k not in ("ties_none", "ties_soc", "ties_opt")
                }),
            )

            # ETA
            avg_time = np.mean(timings)
            remaining = len(patient_indices) - (count + 1)
            eta_str = str(timedelta(seconds=int(avg_time * remaining)))
            logger.info(f"  → {elapsed:.0f}s | Avg: {avg_time:.0f}s | ETA: {eta_str}")

        except Exception as e:
            elapsed = time.time() - t0
            timings.append(elapsed)
            logger.error(f"  [ERROR] Patient {i}: {e}")
            import traceback
            traceback.print_exc()

        logger.info("")

    # ── Aggregate summary ────────────────────────────────────────────────────
    total_elapsed = time.time() - session_start
    _write_aggregate_summary(output_dir, logger, all_results, timings, total_elapsed, alpha)

    return all_results


def _write_aggregate_summary(output_dir, logger, results, timings, total_elapsed, alpha):
    """Compute and save aggregate optimization summary."""
    # Load ALL completed patients from disk
    all_summaries = []
    completed_files = sorted([
        f for f in os.listdir(output_dir)
        if f.startswith("patient_") and f.endswith(".npz")
    ])

    for fname in completed_files:
        try:
            data = np.load(os.path.join(output_dir, fname), allow_pickle=True)
            if "summary" in data:
                s = json.loads(str(data["summary"]))
                all_summaries.append(s)
        except Exception:
            pass

    n = len(all_summaries)
    if n == 0:
        return

    logger.info("=" * 70)
    logger.info(f"  AGGREGATE OPTIMIZATION SUMMARY — {n} patients")
    logger.info("=" * 70)

    # TIE improvements
    improvements_mean = [s["optimized"]["mean"] - s["soc"]["mean"] for s in all_summaries]
    improvements_cvar = [s["optimized"]["cvar_10"] - s["soc"]["cvar_10"] for s in all_summaries]
    total_doses = [s["total_dose"] for s in all_summaries]

    # Dose savings: patients using less than 60 µg/mL
    dose_savings = [D_MAX - d for d in total_doses]
    patients_saved_dose = sum(1 for d in total_doses if d < D_MAX - 1.0)

    # No-escape fractions
    frac_no_escape_none = np.mean([s["no_treatment"]["frac_no_escape"] for s in all_summaries])
    frac_no_escape_soc  = np.mean([s["soc"]["frac_no_escape"] for s in all_summaries])
    frac_no_escape_opt  = np.mean([s["optimized"]["frac_no_escape"] for s in all_summaries])

    logger.info(f"\n  Mean TIE (days):")
    logger.info(f"    No treatment:  {np.mean([s['no_treatment']['mean'] for s in all_summaries]):.1f}")
    logger.info(f"    SOC:           {np.mean([s['soc']['mean'] for s in all_summaries]):.1f}")
    logger.info(f"    Optimized:     {np.mean([s['optimized']['mean'] for s in all_summaries]):.1f}")
    logger.info(f"    Δ (opt-SOC):   {np.mean(improvements_mean):+.1f} ± {np.std(improvements_mean):.1f}")

    logger.info(f"\n  CVaR₁₀ TIE (worst 10%, days):")
    logger.info(f"    No treatment:  {np.mean([s['no_treatment']['cvar_10'] for s in all_summaries]):.1f}")
    logger.info(f"    SOC:           {np.mean([s['soc']['cvar_10'] for s in all_summaries]):.1f}")
    logger.info(f"    Optimized:     {np.mean([s['optimized']['cvar_10'] for s in all_summaries]):.1f}")
    logger.info(f"    Δ (opt-SOC):   {np.mean(improvements_cvar):+.1f} ± {np.std(improvements_cvar):.1f}")

    logger.info(f"\n  Dose usage:")
    logger.info(f"    Mean total dose: {np.mean(total_doses):.1f} / {D_MAX} µg/mL")
    logger.info(f"    Patients using < 59 µg/mL: {patients_saved_dose}/{n} "
               f"({100*patients_saved_dose/n:.0f}%)")
    logger.info(f"    Mean dose savings: {np.mean(dose_savings):.1f} µg/mL")

    logger.info(f"\n  No-escape fraction (posterior mean):")
    logger.info(f"    No treatment:  {frac_no_escape_none:.1%}")
    logger.info(f"    SOC:           {frac_no_escape_soc:.1%}")
    logger.info(f"    Optimized:     {frac_no_escape_opt:.1%}")

    if timings:
        logger.info(f"\n  Session: {len(timings)} patients in "
                   f"{total_elapsed/60:.1f} min (avg {np.mean(timings):.0f}s/patient)")

    # Save JSON
    agg = {
        "n_patients": n,
        "alpha": alpha,
        "tie_mean": {
            "no_treatment": float(np.mean([s["no_treatment"]["mean"] for s in all_summaries])),
            "soc": float(np.mean([s["soc"]["mean"] for s in all_summaries])),
            "optimized": float(np.mean([s["optimized"]["mean"] for s in all_summaries])),
            "delta_opt_vs_soc": float(np.mean(improvements_mean)),
            "delta_std": float(np.std(improvements_mean)),
        },
        "tie_cvar10": {
            "no_treatment": float(np.mean([s["no_treatment"]["cvar_10"] for s in all_summaries])),
            "soc": float(np.mean([s["soc"]["cvar_10"] for s in all_summaries])),
            "optimized": float(np.mean([s["optimized"]["cvar_10"] for s in all_summaries])),
            "delta_opt_vs_soc": float(np.mean(improvements_cvar)),
        },
        "dose_usage": {
            "mean_total": float(np.mean(total_doses)),
            "std_total": float(np.std(total_doses)),
            "patients_under_budget": patients_saved_dose,
            "mean_savings": float(np.mean(dose_savings)),
        },
        "no_escape_fraction": {
            "no_treatment": float(frac_no_escape_none),
            "soc": float(frac_no_escape_soc),
            "optimized": float(frac_no_escape_opt),
        },
    }

    if timings:
        agg["mean_time_sec"] = float(np.mean(timings))
        agg["total_time_min"] = float(total_elapsed / 60)

    agg_path = os.path.join(output_dir, "optimization_summary.json")
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)
    logger.info(f"\n  Saved: {agg_path}")
    logger.info("=" * 70)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 3: Risk-Aware Dose Optimization",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python optimize.py -n 3                    # Quick test: 3 patients
  python optimize.py --full                  # All 100 patients
  python optimize.py --full --n-post-opt 200 # More draws (slower, more precise)
  python optimize.py --full                  # Resume: auto-skips completed
        """
    )
    parser.add_argument("-n", "--n-patients", type=int, default=3,
                        help="Number of patients (default: 3)")
    parser.add_argument("--start", type=int, default=0,
                        help="Patient index to start from")
    parser.add_argument("--full", action="store_true",
                        help="Run all 100 patients")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--n-post-opt", type=int, default=N_POST_DEFAULT,
                        help=f"Posterior draws for optimization (default: {N_POST_DEFAULT})")
    parser.add_argument("--n-post-eval", type=int, default=N_POST_EVAL,
                        help=f"Posterior draws for evaluation (default: {N_POST_EVAL})")
    parser.add_argument("--alpha", type=float, default=CVAR_ALPHA,
                        help=f"CVaR level (default: {CVAR_ALPHA})")
    parser.add_argument("--no-resume", action="store_true",
                        help="Disable resume")
    args = parser.parse_args()

    n = 100 if args.full else args.n_patients

    print(f"\n{'='*70}")
    print(f"  Phase 3: Risk-Aware Dose Optimization — Digital Twin")
    print(f"  CVaR_{args.alpha:.0%} | Budget: {D_MAX} µg/mL | {n} patients")
    print(f"{'='*70}\n")

    results = optimize_cohort(
        n_patients=n,
        start_from=args.start,
        output_dir=args.outdir,
        n_post_opt=args.n_post_opt,
        n_post_eval=args.n_post_eval,
        alpha=args.alpha,
        resume=not args.no_resume,
    )

    print(f"\nPhase 3 optimization complete. {len(results)} patients processed.")
