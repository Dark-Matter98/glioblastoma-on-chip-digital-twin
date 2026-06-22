"""
run_phase2_parallel.py — Patient-Level Parallel Phase 2 MCMC
=============================================================
Tumor-on-Chip Digital Twin | Phase 2 Accelerated Runner

PURPOSE:
    Runs multiple patients simultaneously using Python multiprocessing.
    Designed for Intel i9-13900HX (24 cores / 32 logical processors).

STRATEGY:
    Each patient's MCMC is fully independent. Instead of running one at
    a time (calibration.py --cores 4 does 4 chains in parallel per patient),
    this script runs N_WORKERS patients simultaneously, each using
    CHAINS_PER_PATIENT chains sequentially.

    Recommended for i9-13900HX (32 logical processors):
        N_WORKERS = 8, CHAINS_PER_PATIENT = 4   →  8×4 = 32 processes
        Expected time: ~35-50 min for 100 patients (vs 3-6 hrs sequential)

    vs calibration.py --full --cores 4:
        4 chains in parallel per patient, one patient at a time
        Expected time: ~90-120 min for 100 patients

OUTPUT:
    Same format as calibration.py — outputs/phase2/patient_XXX.npz
    Fully compatible with validation_study.py and tie_prediction_check.py

USAGE:
    # Recommended (auto-configured for i9-13900HX):
    python src/run_phase2_parallel.py

    # Custom worker/chain count:
    python src/run_phase2_parallel.py --workers 8 --chains 4

    # Resume interrupted run (auto-skips completed patients):
    python src/run_phase2_parallel.py

    # Full settings with custom output dir:
    python src/run_phase2_parallel.py --workers 8 --chains 4 --tune 4000 --draws 4000

    # Test with 5 patients first:
    python src/run_phase2_parallel.py --n-patients 5
"""

import os
import sys
import json
import time
import argparse
import warnings
import multiprocessing
from datetime import timedelta

import numpy as np

# ── Resolve paths ─────────────────────────────────────────────────────────────
SRC_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(SRC_DIR, "..")
sys.path.insert(0, SRC_DIR)

# ── Hardware config for i9-13900HX ───────────────────────────────────────────
# 24 physical cores, 32 logical processors
# Optimal split: 8 patients × 4 chains = 32 simultaneous processes
CPU_LOGICAL   = multiprocessing.cpu_count()   # should be 32 on this machine
N_CHAINS_DEF  = 4     # chains per patient (same as calibration.py default)
N_WORKERS_DEF = max(1, CPU_LOGICAL // N_CHAINS_DEF)  # = 8 on i9-13900HX

# MCMC settings — IDENTICAL to calibration.py defaults for consistency
N_TUNE_DEF  = 4000
N_DRAWS_DEF = 4000

OUTPUT_DIR_DEF = os.path.join(ROOT_DIR, "outputs", "phase2")


# ── Worker function (runs in a child process) ─────────────────────────────────
def _calibrate_one(args_dict):
    """
    Worker function: calibrate a single patient and save result to disk.
    Runs in a separate process — imports are local to avoid pickling issues.
    Returns (patient_id, elapsed_seconds, status_str)
    """
    import warnings
    warnings.filterwarnings("ignore")
    os.environ.setdefault("PYTENSOR_FLAGS", "optimizer_excluding=inplace")

    import sys
    sys.path.insert(0, args_dict["src_dir"])

    from calibration import calibrate_patient_pymc
    from priors import PARAM_NAMES

    pid        = args_dict["patient_id"]
    T_obs      = args_dict["T_obs"]
    R_obs      = args_dict["R_obs"]
    theta_true = args_dict["theta_true"]
    n_tune     = args_dict["n_tune"]
    n_draws    = args_dict["n_draws"]
    n_chains   = args_dict["n_chains"]
    out_dir    = args_dict["output_dir"]

    out_path = os.path.join(out_dir, f"patient_{pid:03d}.npz")
    if os.path.exists(out_path):
        return pid, 0.0, "SKIP"

    t0 = time.time()
    try:
        result = calibrate_patient_pymc(
            patient_id=pid,
            T_obs=T_obs,
            R_obs=R_obs,
            theta_true=theta_true,
            n_tune=n_tune,
            n_draws=n_draws,
            n_chains=n_chains,
            cores=1,           # chains run sequentially within each worker
                               # parallelism comes from running N_WORKERS patients simultaneously
        )

        np.savez_compressed(
            out_path,
            **{f"post_{name}": result["posterior_samples"][name] for name in PARAM_NAMES},
            diagnostics=json.dumps(result["diagnostics"]),
            validation=json.dumps(result["validation"]),
        )

        # Build a quick status string
        cov = {n: result["validation"][n]["in_90_hdi"] for n in PARAM_NAMES}
        status = (
            f"rho={'✓' if cov['rho'] else '✗'} "
            f"phi={'✓' if cov['phi'] else '✗'} "
            f"xi={'✓' if cov['xi'] else '✗'} "
            f"k21={'✓' if cov['k21'] else '✗'} "
            f"rhat_max={max(result['diagnostics'][n]['r_hat'] for n in PARAM_NAMES):.3f}"
        )
        return pid, time.time() - t0, status

    except Exception as e:
        return pid, time.time() - t0, f"ERROR: {e}"


# ── Main ──────────────────────────────────────────────────────────────────────
def run_parallel(
    n_patients=None,
    n_workers=N_WORKERS_DEF,
    n_chains=N_CHAINS_DEF,
    n_tune=N_TUNE_DEF,
    n_draws=N_DRAWS_DEF,
    output_dir=OUTPUT_DIR_DEF,
    start_from=0,
):
    """
    Run Phase 2 MCMC for all patients in parallel.

    Parameters
    ----------
    n_patients : int or None — number of patients to process (None = all 100)
    n_workers  : int — number of patients to run simultaneously
    n_chains   : int — MCMC chains per patient (run sequentially within worker)
    n_tune     : int — tuning steps per chain
    n_draws    : int — draw steps per chain
    output_dir : str — where to save patient_XXX.npz files
    start_from : int — start patient index (for partial runs)
    """
    warnings.filterwarnings("ignore")
    import sys
    sys.path.insert(0, SRC_DIR)
    from synthetic_patients import load_cohort
    from priors import PARAM_NAMES

    os.makedirs(output_dir, exist_ok=True)

    # ── Load cohort ───────────────────────────────────────────────────────────
    data          = load_cohort()
    T_obs_all     = data["T_obs"]
    R_obs_all     = data["R_obs"]
    theta_true_all = data["theta_true"]
    total         = len(T_obs_all)

    if n_patients is None:
        n_patients = total - start_from
    end_idx = min(start_from + n_patients, total)
    all_pids = list(range(start_from, end_idx))

    # ── Skip already-completed patients ───────────────────────────────────────
    todo = []
    skip_count = 0
    for pid in all_pids:
        out_path = os.path.join(output_dir, f"patient_{pid:03d}.npz")
        if os.path.exists(out_path):
            skip_count += 1
        else:
            todo.append(pid)

    print(f"\n{'='*72}")
    print(f"  PHASE 2 — PARALLEL MCMC (i9-13900HX optimized)")
    print(f"{'='*72}")
    print(f"  CPU logical processors : {CPU_LOGICAL}")
    print(f"  Workers (patients in parallel): {n_workers}")
    print(f"  Chains per patient     : {n_chains}  (sequential within worker)")
    print(f"  Effective parallelism  : {n_workers} × {n_chains} = {n_workers * n_chains} processes")
    print(f"  MCMC settings          : {n_chains} chains × {n_tune} tune + {n_draws} draws")
    print(f"  Posterior samples/pt   : {n_chains * n_draws:,}")
    print(f"  Patients to run        : {len(todo)}  ({skip_count} already done, skipping)")
    print(f"  Output dir             : {output_dir}")
    print(f"{'='*72}\n")

    if not todo:
        print("  All patients already completed. Nothing to do.")
        return

    # ── Build job list ────────────────────────────────────────────────────────
    jobs = []
    for pid in todo:
        theta_true = {
            "rho": float(theta_true_all[pid, 0]),
            "phi": float(theta_true_all[pid, 1]),
            "xi":  float(theta_true_all[pid, 2]),
            "k21": float(theta_true_all[pid, 3]),
        }
        jobs.append({
            "patient_id": pid,
            "T_obs":      T_obs_all[pid],
            "R_obs":      R_obs_all[pid],
            "theta_true": theta_true,
            "n_tune":     n_tune,
            "n_draws":    n_draws,
            "n_chains":   n_chains,
            "output_dir": output_dir,
            "src_dir":    SRC_DIR,
        })

    # ── Run with multiprocessing pool ─────────────────────────────────────────
    # Use 'spawn' context — required on Windows and safer on macOS/Linux for PyMC
    ctx = multiprocessing.get_context("spawn")

    t_start   = time.time()
    completed = 0
    errors    = 0
    timings   = []

    print(f"  Starting {n_workers} parallel workers...\n")

    with ctx.Pool(processes=n_workers) as pool:
        for pid, elapsed, status in pool.imap_unordered(_calibrate_one, jobs):
            if status == "SKIP":
                completed += 1
                print(f"  [SKIP] patient_{pid:03d}")
                continue

            if status.startswith("ERROR"):
                errors += 1
                print(f"  [FAIL] patient_{pid:03d}: {status}")
                continue

            completed += 1
            timings.append(elapsed)
            avg     = np.mean(timings)
            remain  = len(todo) - completed
            eta_sec = avg * remain / n_workers   # parallel workers reduce wall time
            eta_str = str(timedelta(seconds=int(eta_sec)))

            wall    = time.time() - t_start
            rate    = completed / (wall / 60) if wall > 0 else 0

            print(f"  ✓ patient_{pid:03d}  {elapsed:.0f}s/patient | "
                  f"{status} | "
                  f"done={completed}/{len(todo)} | "
                  f"ETA={eta_str} | "
                  f"rate={rate:.1f} pt/min")

    # ── Final summary ─────────────────────────────────────────────────────────
    wall_total = time.time() - t_start
    n_done = len([f for f in os.listdir(output_dir)
                  if f.startswith("patient_") and f.endswith(".npz")])

    print(f"\n{'='*72}")
    print(f"  PHASE 2 PARALLEL COMPLETE")
    print(f"  Wall time       : {wall_total:.0f}s ({wall_total/60:.1f} min)")
    if timings:
        print(f"  Avg per patient : {np.mean(timings):.1f}s")
        print(f"  Effective rate  : {len(timings) / (wall_total/60):.1f} patients/min")
    print(f"  Completed       : {completed}/{len(todo)}")
    print(f"  Errors          : {errors}")
    print(f"  Total .npz files: {n_done}/100")
    print(f"  Output          : {output_dir}")
    print(f"{'='*72}\n")

    if errors > 0:
        print(f"  ⚠  {errors} patients failed. Re-run to retry (auto-resume enabled).")
    if n_done == 100:
        print("  ✓ All 100 patients complete — ready for tie_prediction_check.py")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Required for 'spawn' context on all platforms
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser(
        description="Patient-parallel Phase 2 MCMC — optimized for i9-13900HX (32 logical cores)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-configured for i9-13900HX (8 workers × 4 chains = 32 processes):
  python src/run_phase2_parallel.py

  # Test run — 5 patients only:
  python src/run_phase2_parallel.py --n-patients 5

  # Custom: 6 workers × 4 chains = 24 processes (leave 8 logical free):
  python src/run_phase2_parallel.py --workers 6 --chains 4

  # Full settings explicitly:
  python src/run_phase2_parallel.py --workers 8 --chains 4 --tune 4000 --draws 4000
        """
    )
    parser.add_argument(
        "--workers", type=int, default=N_WORKERS_DEF,
        help=f"Patients to run simultaneously (default: {N_WORKERS_DEF}, auto-detected from CPU cores)"
    )
    parser.add_argument(
        "--chains", type=int, default=N_CHAINS_DEF,
        help=f"MCMC chains per patient — same as Phase 2 default (default: {N_CHAINS_DEF})"
    )
    parser.add_argument(
        "--tune", type=int, default=N_TUNE_DEF,
        help=f"Tuning steps per chain (default: {N_TUNE_DEF})"
    )
    parser.add_argument(
        "--draws", type=int, default=N_DRAWS_DEF,
        help=f"Posterior draw steps per chain (default: {N_DRAWS_DEF})"
    )
    parser.add_argument(
        "--n-patients", type=int, default=None,
        help="Number of patients to process (default: all 100)"
    )
    parser.add_argument(
        "--start", type=int, default=0,
        help="Start from patient index (default: 0)"
    )
    parser.add_argument(
        "--outdir", type=str, default=OUTPUT_DIR_DEF,
        help=f"Output directory (default: {OUTPUT_DIR_DEF})"
    )

    args = parser.parse_args()

    run_parallel(
        n_patients=args.n_patients,
        n_workers=args.workers,
        n_chains=args.chains,
        n_tune=args.tune,
        n_draws=args.draws,
        output_dir=os.path.abspath(args.outdir),
        start_from=args.start,
    )
