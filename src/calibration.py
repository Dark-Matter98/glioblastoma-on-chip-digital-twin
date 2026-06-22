"""
calibration.py — Phase 2: Bayesian MCMC Calibration (v2)
=========================================================
Tumor-on-Chip Digital Twin | Per-Patient Posterior Recovery

v2 Changes (March 2026):
    - Switched from Metropolis → DEMetropolisZ (better mixing for correlated posteriors)
    - Increased tuning: 2000 → 4000 steps
    - Added resume capability (skips already-completed patients)
    - Added real-time progress logging with timestamps and ETA
    - Made paths relative for Windows/Linux portability
    - Added multicore support (cores=1 default, safe for all platforms)

Workflow (mirrors Chaudhuri et al. 2023, Sec. 2.3–2.4):
    For each synthetic patient i:
        1. Load noisy observations y_obs = [T_obs(0,2,5), R_obs(0,2,5)]  (6 data points)
        2. Define log-likelihood:
               ln L = Σ_t [ -½ (ln y_obs - ln y_model)² / σ² ]
           where y_model = f(θ, t) solves the 3-ODE system
        3. Define log-prior from truncated normal priors (priors.py)
        4. Run DEMetropolisZ via PyMC:
               4 chains × 4000 tuning + 4000 draws = 16,000 posterior samples
        5. Diagnostics: R-hat < 1.05, ESS > 400
        6. Validate: does posterior center near θ_true?

Usage (from the src/ directory):
    Quick test (3 patients):   python calibration.py -n 3
    Full cohort:               python calibration.py --full
    Resume interrupted run:    python calibration.py --full   (auto-skips completed)
    Custom output dir:         python calibration.py --full --outdir ../outputs/phase2

References:
    Chaudhuri et al. (2023), Frontiers in AI, 6, 1222612
    ter Braak & Vrugt (2008), Stat Comput 18, 435–446  [DEMetropolisZ]
"""

import os
import sys
import time
import json
import logging
import warnings
from datetime import datetime, timedelta

import numpy as np
import pymc as pm
import arviz as az
import pytensor.tensor as pt
from pytensor.graph.op import Op
from scipy.integrate import solve_ivp

# ── Local imports (resolve relative to this file) ────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from model import FIXED_PARAMS, Y0, T_EVAL, T_MAX, ESCAPE_THRESHOLD
from priors import PRIOR_SPECS, PARAM_NAMES
from synthetic_patients import load_cohort, SIGMA_NOISE

# ── Configuration ────────────────────────────────────────────────────────────
N_TUNE       = 4000     # DEMetropolisZ tuning (warm-up) steps per chain
N_DRAWS      = 4000     # posterior draws per chain
N_CHAINS     = 4        # independent chains
CORES        = 1        # CPU cores for sampling (1 = sequential, safe default)

# Default output dir: ../outputs/phase2 relative to this file
DEFAULT_OUTPUT_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase2")

# Suppress noisy warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="pymc")

# ── Logging setup ────────────────────────────────────────────────────────────
def setup_logging(output_dir):
    """Configure logging to both console and file."""
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "calibration.log")

    logger = logging.getLogger("phase2")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(ch)

    # File handler (append mode for resume)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
    logger.addHandler(fh)

    return logger


# ── ODE Forward Model ────────────────────────────────────────────────────────
def ode_forward(theta_vec, t_eval=T_EVAL, fp=FIXED_PARAMS, y0=Y0):
    """
    Solve the 3-ODE system for a single parameter vector.
    Returns [T(t), R(t)] at observation times.

    Parameters
    ----------
    theta_vec : array [rho, phi, xi, k21]
    t_eval    : array of observation times
    fp        : dict of fixed parameters
    y0        : array [T0, M1_0, M2_0]

    Returns
    -------
    observables : array (2, n_t) — row 0 = T(t), row 1 = R(t) = M2/M1
                  None if solver fails
    """
    rho, phi, xi, k21 = theta_vec

    K    = fp["K"]
    H    = fp["H"]
    s    = fp["s"]
    Ks   = fp["Ks"]
    k12  = fp["k12"]
    d    = fp["delta"]
    eta  = fp["eta"]

    def rhs(t, y):
        T, M1, M2 = np.maximum(y, 0.0)
        u = 0.0  # no treatment during observation window (t ∈ [0, 5])

        dT  = rho * T * (1.0 - T / K) - phi * M1 * T / (H + T)
        dM1 = s * T / (Ks + T) - k12 * M1 + k21 * M2 - d * M1 + u * eta * M2
        dM2 = s * xi * T / (Ks + T) + k12 * M1 - k21 * M2 - d * M2 - u * eta * M2
        return [dT, dM1, dM2]

    sol = solve_ivp(
        rhs, (0.0, float(t_eval[-1])), y0.copy(),
        t_eval=t_eval, method="RK45",
        rtol=1e-6, atol=1e-8, max_step=0.5
    )

    if not sol.success:
        return None

    T_traj  = sol.y[0]
    M1_traj = np.maximum(sol.y[1], 1e-6)
    M2_traj = sol.y[2]
    R_traj  = M2_traj / M1_traj

    return np.vstack([T_traj, R_traj])


# ── Likelihood / Prior / Posterior ───────────────────────────────────────────
def log_likelihood(theta_vec, T_obs, R_obs, sigma=SIGMA_NOISE):
    """
    Log-normal likelihood in log-space.
    ln L = Σ_t [ -½ (ln y_obs - ln y_model)² / σ² ] - n·ln(σ) - n·ln(2π)/2
    """
    obs = ode_forward(theta_vec)
    if obs is None:
        return -np.inf

    T_model = np.maximum(obs[0], 1e-6)
    R_model = np.maximum(obs[1], 1e-6)

    log_resid_T = np.log(T_obs) - np.log(T_model)
    log_resid_R = np.log(R_obs) - np.log(R_model)

    n = len(T_obs) + len(R_obs)
    ss = np.sum(log_resid_T**2) + np.sum(log_resid_R**2)

    ll = -0.5 * ss / sigma**2 - n * np.log(sigma) - 0.5 * n * np.log(2 * np.pi)
    return ll


def log_prior(theta_vec):
    """Log-prior from truncated normal specifications."""
    from priors import prior_logpdf
    theta_dict = dict(zip(PARAM_NAMES, theta_vec))
    return prior_logpdf(theta_dict)


def log_posterior(theta_vec, T_obs, R_obs, sigma=SIGMA_NOISE):
    """Log posterior = log prior + log likelihood."""
    lp = log_prior(theta_vec)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta_vec, T_obs, R_obs, sigma)
    return lp + ll


# ── PyTensor Op for blackbox log-posterior ───────────────────────────────────
class LogPostOp(Op):
    """Custom PyTensor Op wrapping our ODE-based log-posterior."""
    itypes = [pt.dscalar, pt.dscalar, pt.dscalar, pt.dscalar]
    otypes = [pt.dscalar]

    def __init__(self, T_obs, R_obs, sigma):
        self.T_obs = T_obs
        self.R_obs = R_obs
        self.sigma = sigma

    def perform(self, node, inputs, outputs):
        rho, phi, xi, k21 = inputs
        theta = np.array([rho, phi, xi, k21])
        lp = log_posterior(theta, self.T_obs, self.R_obs, self.sigma)
        outputs[0][0] = np.array(lp, dtype=np.float64)


# ── Per-Patient Calibration ──────────────────────────────────────────────────
def calibrate_patient_pymc(patient_id, T_obs, R_obs, theta_true=None,
                            n_tune=N_TUNE, n_draws=N_DRAWS, n_chains=N_CHAINS,
                            cores=CORES, sigma=SIGMA_NOISE):
    """
    Run DEMetropolisZ MCMC for a single patient using PyMC.

    Parameters
    ----------
    patient_id    : int
    T_obs         : array (3,) noisy tumor observations at t=0,2,5
    R_obs         : array (3,) noisy M2/M1 ratio observations at t=0,2,5
    theta_true    : dict or None — true parameters for validation
    n_tune        : int tuning steps per chain
    n_draws       : int posterior draws per chain
    n_chains      : int independent chains
    cores         : int CPU cores for parallel chains (1 = sequential)
    sigma         : float observation noise std

    Returns
    -------
    result : dict with posterior samples, diagnostics, and validation metrics
    """
    logp_op = LogPostOp(T_obs, R_obs, sigma)

    with pm.Model() as model:
        specs = PRIOR_SPECS

        rho = pm.TruncatedNormal(
            "rho", mu=specs["rho"]["mu"], sigma=specs["rho"]["sigma"],
            lower=specs["rho"]["low"], upper=specs["rho"]["high"]
        )
        phi = pm.TruncatedNormal(
            "phi", mu=specs["phi"]["mu"], sigma=specs["phi"]["sigma"],
            lower=specs["phi"]["low"], upper=specs["phi"]["high"]
        )
        xi = pm.TruncatedNormal(
            "xi", mu=specs["xi"]["mu"], sigma=specs["xi"]["sigma"],
            lower=specs["xi"]["low"], upper=specs["xi"]["high"]
        )
        k21 = pm.TruncatedNormal(
            "k21", mu=specs["k21"]["mu"], sigma=specs["k21"]["sigma"],
            lower=specs["k21"]["low"], upper=specs["k21"]["high"]
        )

        # Add ODE-based log-likelihood as a Potential
        pm.Potential("loglik", logp_op(rho, phi, xi, k21))

        # DEMetropolisZ: differential evolution sampler
        # - Maintains a history of past states for generating proposals
        # - Much better at exploring correlated posteriors than vanilla Metropolis
        # - Does not require gradients (works with our blackbox ODE likelihood)
        step = pm.DEMetropolisZ(
            vars=[rho, phi, xi, k21],
            tune_drop_fraction=0.1,   # drop first 10% of history during tuning
        )

        trace = pm.sample(
            draws=n_draws,
            tune=n_tune,
            chains=n_chains,
            step=step,
            cores=cores,
            return_inferencedata=True,
            progressbar=True,
            random_seed=list(range(42 + patient_id * n_chains,
                                   42 + (patient_id + 1) * n_chains)),
        )

    # ── Extract results ──────────────────────────────────────────────────────
    idata = trace
    summary = az.summary(idata, var_names=PARAM_NAMES, hdi_prob=0.90)

    posterior_samples = {}
    for name in PARAM_NAMES:
        posterior_samples[name] = idata.posterior[name].values.flatten()

    diagnostics = {}
    for name in PARAM_NAMES:
        diagnostics[name] = {
            "mean":     float(summary.loc[name, "mean"]),
            "sd":       float(summary.loc[name, "sd"]),
            "hdi_5%":   float(summary.loc[name, "hdi_5%"]),
            "hdi_95%":  float(summary.loc[name, "hdi_95%"]),
            "r_hat":    float(summary.loc[name, "r_hat"]),
            "ess_bulk": float(summary.loc[name, "ess_bulk"]),
            "ess_tail": float(summary.loc[name, "ess_tail"]),
        }

    # Validation metrics
    validation = {}
    if theta_true is not None:
        for name in PARAM_NAMES:
            true_val = theta_true[name] if isinstance(theta_true, dict) else theta_true[PARAM_NAMES.index(name)]
            post_mean = diagnostics[name]["mean"]
            post_sd   = diagnostics[name]["sd"]
            prior_sd  = PRIOR_SPECS[name]["sigma"]
            hdi_low   = diagnostics[name]["hdi_5%"]
            hdi_high  = diagnostics[name]["hdi_95%"]

            validation[name] = {
                "theta_true":   float(true_val),
                "post_mean":    post_mean,
                "bias":         post_mean - float(true_val),
                "rel_bias":     (post_mean - float(true_val)) / prior_sd,
                "shrinkage":    post_sd / prior_sd,
                "in_90_hdi":    bool(hdi_low <= float(true_val) <= hdi_high),
            }

    result = {
        "patient_id":       patient_id,
        "posterior_samples": posterior_samples,
        "diagnostics":      diagnostics,
        "validation":       validation,
        "summary_table":    summary.to_dict(),
    }

    return result


# ── Resume Support ───────────────────────────────────────────────────────────
def get_completed_patients(output_dir):
    """Scan output directory for already-completed patient files."""
    completed = set()
    if not os.path.isdir(output_dir):
        return completed
    for fname in os.listdir(output_dir):
        if fname.startswith("patient_") and fname.endswith(".npz"):
            try:
                pid = int(fname.replace("patient_", "").replace(".npz", ""))
                # Verify file is not corrupt
                data = np.load(os.path.join(output_dir, fname), allow_pickle=True)
                if "post_rho" in data:
                    completed.add(pid)
            except Exception:
                pass
    return completed


# ── Cohort Calibration ───────────────────────────────────────────────────────
def calibrate_cohort(n_patients=None, start_from=0, output_dir=None,
                     n_tune=N_TUNE, n_draws=N_DRAWS, n_chains=N_CHAINS,
                     cores=CORES, resume=True):
    """
    Run MCMC calibration for the cohort.

    Parameters
    ----------
    n_patients : int or None — number to calibrate (None = all)
    start_from : int — patient index to start from
    output_dir : str — where to save results
    n_tune     : int — tuning steps per chain
    n_draws    : int — posterior draws per chain
    n_chains   : int — number of chains
    cores      : int — CPU cores for parallel chains
    resume     : bool — skip already-completed patients (default True)

    Returns
    -------
    all_results : list of dicts
    """
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    logger = setup_logging(output_dir)
    logger.info("=" * 70)
    logger.info("  PHASE 2 MCMC CALIBRATION — Session Start")
    logger.info(f"  Sampler: DEMetropolisZ | Chains: {n_chains} × {n_draws} draws + {n_tune} tuning")
    logger.info(f"  Cores: {cores} | Noise σ: {SIGMA_NOISE}")
    logger.info(f"  Output: {output_dir}")
    logger.info("=" * 70)

    # Load cohort
    data = load_cohort()
    T_obs_all    = data["T_obs"]
    R_obs_all    = data["R_obs"]
    theta_true   = data["theta_true"]

    total_available = len(T_obs_all)
    if n_patients is None:
        n_patients = total_available
    end_idx = min(start_from + n_patients, total_available)
    patient_indices = list(range(start_from, end_idx))

    # Resume: skip completed patients
    if resume:
        completed = get_completed_patients(output_dir)
        if completed:
            logger.info(f"  Resume mode: found {len(completed)} completed patients, skipping them")
        patient_indices = [i for i in patient_indices if i not in completed]

    if not patient_indices:
        logger.info("  All patients already completed! Nothing to do.")
        return []

    logger.info(f"  Patients to calibrate: {len(patient_indices)} "
                f"(indices {patient_indices[0]}..{patient_indices[-1]})")
    logger.info("")

    all_results = []
    timings = []
    session_start = time.time()

    for count, i in enumerate(patient_indices):
        theta_true_dict = {
            "rho": float(theta_true[i, 0]),
            "phi": float(theta_true[i, 1]),
            "xi":  float(theta_true[i, 2]),
            "k21": float(theta_true[i, 3]),
        }

        logger.info(f"[{count+1}/{len(patient_indices)}] Patient {i:03d} | "
                     f"θ_true: ρ={theta_true_dict['rho']:.4f}, "
                     f"φ={theta_true_dict['phi']:.4f}, "
                     f"ξ={theta_true_dict['xi']:.3f}, "
                     f"k₂₁={theta_true_dict['k21']:.4f}")

        t0 = time.time()

        try:
            result = calibrate_patient_pymc(
                patient_id=i,
                T_obs=T_obs_all[i],
                R_obs=R_obs_all[i],
                theta_true=theta_true_dict,
                n_tune=n_tune,
                n_draws=n_draws,
                n_chains=n_chains,
                cores=cores,
            )
            elapsed = time.time() - t0
            timings.append(elapsed)

            # Print summary
            for name in PARAM_NAMES:
                d = result["diagnostics"][name]
                v = result["validation"][name]
                covered = "✓" if v["in_90_hdi"] else "✗"
                logger.info(f"  {name:>4}: true={v['theta_true']:.4f}  "
                           f"post={d['mean']:.4f}±{d['sd']:.4f}  "
                           f"R̂={d['r_hat']:.3f}  "
                           f"ESS={d['ess_bulk']:.0f}  "
                           f"90%HDI=[{d['hdi_5%']:.4f},{d['hdi_95%']:.4f}]  {covered}")

            all_results.append(result)

            # Save individual result immediately
            patient_file = os.path.join(output_dir, f"patient_{i:03d}.npz")
            np.savez_compressed(
                patient_file,
                **{f"post_{name}": result["posterior_samples"][name] for name in PARAM_NAMES},
                diagnostics=json.dumps(result["diagnostics"]),
                validation=json.dumps(result["validation"]),
            )

            # ETA estimate
            avg_time = np.mean(timings)
            remaining = len(patient_indices) - (count + 1)
            eta_sec = avg_time * remaining
            eta_str = str(timedelta(seconds=int(eta_sec)))
            logger.info(f"  → {elapsed:.1f}s | Avg: {avg_time:.1f}s/patient | "
                       f"ETA: {eta_str} ({remaining} remaining)")

        except Exception as e:
            elapsed = time.time() - t0
            timings.append(elapsed)
            logger.error(f"  [ERROR] Patient {i} failed after {elapsed:.1f}s: {e}")
            import traceback
            traceback.print_exc()

        logger.info("")

    # ── Aggregate Summary ────────────────────────────────────────────────────
    total_elapsed = time.time() - session_start
    _write_aggregate_summary(output_dir, logger, all_results, timings, total_elapsed)

    return all_results


def _write_aggregate_summary(output_dir, logger, session_results, timings, total_elapsed):
    """
    Compute and save aggregate summary from ALL completed patients on disk
    (not just this session's results).
    """
    # Load all patient results from disk for the definitive summary
    all_validations = {}
    all_diagnostics = {}
    completed_files = sorted([
        f for f in os.listdir(output_dir)
        if f.startswith("patient_") and f.endswith(".npz")
    ])

    for fname in completed_files:
        try:
            data = np.load(os.path.join(output_dir, fname), allow_pickle=True)
            if "validation" in data:
                val = json.loads(str(data["validation"]))
                diag = json.loads(str(data["diagnostics"]))
                pid = int(fname.replace("patient_", "").replace(".npz", ""))
                all_validations[pid] = val
                all_diagnostics[pid] = diag
        except Exception:
            pass

    n_total = len(all_validations)
    if n_total == 0:
        logger.info("No completed patients found for summary.")
        return

    logger.info("=" * 70)
    logger.info(f"  AGGREGATE SUMMARY — {n_total} patients total")
    logger.info("=" * 70)

    agg = {}
    for name in PARAM_NAMES:
        coverages  = [v[name]["in_90_hdi"]  for v in all_validations.values()]
        shrinkages = [v[name]["shrinkage"]   for v in all_validations.values()]
        biases     = [v[name]["rel_bias"]    for v in all_validations.values()]
        rhats      = [d[name]["r_hat"]       for d in all_diagnostics.values()]
        ess_bulks  = [d[name]["ess_bulk"]    for d in all_diagnostics.values()]

        coverage_pct = 100 * sum(coverages) / len(coverages)
        mean_shrink  = float(np.mean(shrinkages))
        mean_bias    = float(np.mean(np.abs(biases)))
        max_rhat     = float(np.max(rhats))
        min_ess      = float(np.min(ess_bulks))
        mean_ess     = float(np.mean(ess_bulks))

        logger.info(f"\n  {name}:")
        logger.info(f"    Coverage:  {sum(coverages)}/{len(coverages)} ({coverage_pct:.0f}%)")
        logger.info(f"    Shrinkage: {mean_shrink:.3f}")
        logger.info(f"    |RelBias|: {mean_bias:.3f}")
        logger.info(f"    R̂ max:     {max_rhat:.4f} ({'PASS' if max_rhat < 1.05 else 'FAIL'})")
        logger.info(f"    ESS bulk:  min={min_ess:.0f}, mean={mean_ess:.0f}")

        agg[name] = {
            "coverage_90": float(coverage_pct / 100),
            "mean_shrinkage": mean_shrink,
            "mean_abs_rel_bias": mean_bias,
            "max_rhat": max_rhat,
            "min_ess_bulk": min_ess,
            "mean_ess_bulk": mean_ess,
        }

    agg["n_patients"] = n_total
    if timings:
        agg["mean_time_sec"] = float(np.mean(timings))
        agg["total_time_min"] = float(total_elapsed / 60)
    agg["timestamp"] = datetime.now().isoformat()

    # Save aggregate JSON
    agg_path = os.path.join(output_dir, "calibration_summary.json")
    with open(agg_path, "w") as f:
        json.dump(agg, f, indent=2)

    if timings:
        logger.info(f"\n  Session: {len(session_results)} patients in "
                   f"{total_elapsed/60:.1f} min (avg {np.mean(timings):.1f}s/patient)")
    logger.info(f"  Summary saved: {agg_path}")
    logger.info("=" * 70)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 2: Bayesian MCMC Calibration (DEMetropolisZ)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python calibration.py -n 3                 # Quick test: 3 patients
  python calibration.py --full               # Full cohort: 100 patients
  python calibration.py --full --cores 4     # Parallel chains (4 cores)
  python calibration.py --start 50 -n 25     # Patients 50-74 only
  python calibration.py --full               # Resume: auto-skips completed
  python calibration.py --full --no-resume   # Force re-run all patients
        """
    )
    parser.add_argument("-n", "--n-patients", type=int, default=3,
                        help="Number of patients to calibrate (default: 3)")
    parser.add_argument("--start", type=int, default=0,
                        help="Patient index to start from (default: 0)")
    parser.add_argument("--full", action="store_true",
                        help="Run all 100 patients")
    parser.add_argument("--outdir", type=str, default=None,
                        help="Output directory (default: ../outputs/phase2)")
    parser.add_argument("--cores", type=int, default=CORES,
                        help=f"CPU cores for parallel chains (default: {CORES})")
    parser.add_argument("--tune", type=int, default=N_TUNE,
                        help=f"Tuning steps per chain (default: {N_TUNE})")
    parser.add_argument("--draws", type=int, default=N_DRAWS,
                        help=f"Posterior draws per chain (default: {N_DRAWS})")
    parser.add_argument("--chains", type=int, default=N_CHAINS,
                        help=f"Number of chains (default: {N_CHAINS})")
    parser.add_argument("--no-resume", action="store_true",
                        help="Disable resume (re-run all patients)")
    args = parser.parse_args()

    n = 100 if args.full else args.n_patients

    print(f"\n{'='*70}")
    print(f"  Phase 2 MCMC Calibration — Tumor-on-Chip Digital Twin")
    print(f"  Sampler: DEMetropolisZ | {args.chains} chains × {args.draws} draws + {args.tune} tune")
    print(f"  Patients: {n} (starting from {args.start})")
    print(f"  Cores: {args.cores} | Resume: {not args.no_resume}")
    print(f"{'='*70}\n")

    results = calibrate_cohort(
        n_patients=n,
        start_from=args.start,
        output_dir=args.outdir,
        n_tune=args.tune,
        n_draws=args.draws,
        n_chains=args.chains,
        cores=args.cores,
        resume=not args.no_resume,
    )

    print(f"\nPhase 2 calibration complete. {len(results)} patients processed.")
