"""
synthetic_patients.py — Generate Synthetic Patient Cohort
==========================================================
Phase 1 | Tumor-on-Chip Digital Twin

Workflow (mirrors Chaudhuri et al. 2023, Section 2.4 & 3.1):
    1. Sample true parameters θ_true from prior for each patient
    2. Simulate forward model (no treatment) to get "true" trajectories
    3. Extract observables at t = 0, 2, 5 days:
           T_obs(t)   — tumor cell count
           R_obs(t)   — M2/M1 ratio
    4. Add log-normal noise (σ = 0.15, i.e. ~15% CV) to each observable
    5. Save cohort to disk as NPZ + JSON

Noise model (per Decision Log D5):
    y_obs = y_true · exp(ε),   ε ~ N(0, σ_noise²)
    σ_noise = 0.15   (slightly noisier than Chaudhuri's 0.10, chip-like data)

    In log-space: ln(y_obs) ~ N(ln(y_true), 0.15²)
    This is the same likelihood used in Phase 2 MCMC calibration.

Outputs
-------
    cohort.npz  — compressed numpy archive with all patient data
    cohort.json — human-readable summary (true params + observations)
"""

import json
import os

import numpy as np

from model import (
    FIXED_PARAMS,
    T_EVAL,
    T_MAX,
    Y0,
    compute_TIE,
    get_observables,
    solve_model,
)
from priors import sample_prior

# ── Configuration ─────────────────────────────────────────────────────────────
N_PATIENTS     = 100         # virtual patients
SIGMA_NOISE    = 0.15        # log-normal noise std (15% CV per Decision D5)
SEED           = 2025        # reproducibility
_SRC_DIR       = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR     = os.path.join(_SRC_DIR, "..", "outputs")
SOC_DOSE       = np.full(6, 10.0)   # SOC: 10 µg/mL/week × 6 weeks = 60 µg/mL total


def add_lognormal_noise(y_true, sigma, rng):
    """
    Add multiplicative log-normal noise.

        y_obs = y_true · exp(ε),   ε ~ N(0, sigma²)

    Parameters
    ----------
    y_true : array-like  true observable values (must be > 0)
    sigma  : float       noise standard deviation in log-space
    rng    : np.random.Generator

    Returns
    -------
    y_obs : np.ndarray   noisy observations (always positive)
    """
    y_true = np.asarray(y_true, dtype=float)
    eps    = rng.normal(0.0, sigma, size=y_true.shape)
    return y_true * np.exp(eps)


def generate_cohort(
    n_patients=N_PATIENTS,
    sigma_noise=SIGMA_NOISE,
    seed=SEED,
    t_eval=T_EVAL,
    dose_schedule=None,       # None = no treatment (free-running immune escape)
):
    """
    Generate a synthetic patient cohort.

    Parameters
    ----------
    n_patients    : int    number of virtual patients
    sigma_noise   : float  log-normal noise σ
    seed          : int    random seed for reproducibility
    t_eval        : array  observation time points (days)
    dose_schedule : array (6,) or None. None = no treatment during data generation.
                   Patients are observed under no treatment; SOC/optimized doses
                   are applied only in Phase 3 optimization.

    Returns
    -------
    cohort : list of dicts, one per patient, each containing:
        {
            'patient_id'    : int
            'theta_true'    : dict {rho, phi, xi, k21}
            'T_true'        : array (n_t,)  noiseless tumor trajectory
            'M1_true'       : array (n_t,)
            'M2_true'       : array (n_t,)
            'R_true'        : array (n_t,)  M2/M1 ratio
            'T_obs'         : array (n_t,)  noisy observations
            'R_obs'         : array (n_t,)  noisy observations
            'TIE_true'      : float  true time to immune escape (no treatment)
            'TIE_soc'       : float  TIE under SOC dosing
            't_eval'        : array  observation time points
            'solver_success': bool
        }
    """
    rng        = np.random.default_rng(seed)
    true_thetas = sample_prior(n_patients=n_patients, rng=rng)

    if dose_schedule is None:
        dose_schedule = np.zeros(6)   # no treatment during observation

    cohort       = []
    n_failed     = 0

    for pid, theta in enumerate(true_thetas):
        try:
            # Solve forward model at observation time points
            sol = solve_model(
                theta,
                dose_schedule=dose_schedule,
                t_eval=t_eval,
                method="RK45",
            )

            T_true, R_true = get_observables(sol)
            M1_true = sol.y[1]
            M2_true = sol.y[2]

            # Add log-normal noise to observables
            # R = M2/M1 is a ratio — treat as a positive quantity, noise applies equally
            T_obs = add_lognormal_noise(np.maximum(T_true, 1.0), sigma_noise, rng)
            R_obs = add_lognormal_noise(np.maximum(R_true, 1e-3), sigma_noise, rng)

            # Compute TIE under no treatment and under SOC
            TIE_true = compute_TIE(theta, dose_schedule=np.zeros(6))
            TIE_soc  = compute_TIE(theta, dose_schedule=SOC_DOSE)

            cohort.append({
                "patient_id":     pid,
                "theta_true":     theta,
                "T_true":         T_true,
                "M1_true":        M1_true,
                "M2_true":        M2_true,
                "R_true":         R_true,
                "T_obs":          T_obs,
                "R_obs":          R_obs,
                "TIE_true":       TIE_true,
                "TIE_soc":        TIE_soc,
                "t_eval":         np.array(t_eval),
                "solver_success": True,
            })

        except Exception as e:
            n_failed += 1
            print(f"  [WARNING] Patient {pid} solver failed: {e}")
            cohort.append({
                "patient_id":     pid,
                "theta_true":     theta,
                "solver_success": False,
            })

    n_ok = sum(p["solver_success"] for p in cohort)
    print(f"Cohort generated: {n_ok}/{n_patients} patients solved successfully "
          f"({n_failed} failed)")

    return cohort


def save_cohort(cohort, output_dir=OUTPUT_DIR):
    """
    Save cohort to disk.
        cohort.npz  — numpy archive (fast loading for Phase 2 MCMC)
        cohort.json — human-readable (true params + observations)
    """
    os.makedirs(output_dir, exist_ok=True)

    ok_patients = [p for p in cohort if p.get("solver_success", False)]
    n = len(ok_patients)

    # ── Build arrays ──────────────────────────────────────────────────────────
    n_t = len(ok_patients[0]["t_eval"])

    patient_ids = np.array([p["patient_id"] for p in ok_patients])
    t_eval_arr  = ok_patients[0]["t_eval"]

    # True parameters (n × 4)
    theta_true_arr = np.array([
        [p["theta_true"]["rho"], p["theta_true"]["phi"],
         p["theta_true"]["xi"],  p["theta_true"]["k21"]]
        for p in ok_patients
    ])

    # Trajectories (n × n_t)
    T_true_arr  = np.array([p["T_true"]  for p in ok_patients])
    M1_true_arr = np.array([p["M1_true"] for p in ok_patients])
    M2_true_arr = np.array([p["M2_true"] for p in ok_patients])
    R_true_arr  = np.array([p["R_true"]  for p in ok_patients])

    # Observations (n × n_t) — these are inputs to MCMC in Phase 2
    T_obs_arr   = np.array([p["T_obs"]   for p in ok_patients])
    R_obs_arr   = np.array([p["R_obs"]   for p in ok_patients])

    # TIE values (n,)
    TIE_true_arr = np.array([p["TIE_true"] for p in ok_patients])
    TIE_soc_arr  = np.array([p["TIE_soc"]  for p in ok_patients])

    # ── Save NPZ ──────────────────────────────────────────────────────────────
    npz_path = os.path.join(output_dir, "cohort.npz")
    np.savez_compressed(
        npz_path,
        patient_ids    = patient_ids,
        t_eval         = t_eval_arr,
        theta_true     = theta_true_arr,   # columns: rho, phi, xi, k21
        T_true         = T_true_arr,
        M1_true        = M1_true_arr,
        M2_true        = M2_true_arr,
        R_true         = R_true_arr,
        T_obs          = T_obs_arr,
        R_obs          = R_obs_arr,
        TIE_true       = TIE_true_arr,
        TIE_soc        = TIE_soc_arr,
        sigma_noise    = np.array([SIGMA_NOISE]),
        param_order    = np.array(["rho", "phi", "xi", "k21"]),
    )
    print(f"Saved: {npz_path}")

    # ── Save JSON (first 10 patients for readability) ─────────────────────────
    json_records = []
    for p in ok_patients[:10]:
        json_records.append({
            "patient_id":  p["patient_id"],
            "theta_true":  {k: round(float(v), 6) for k, v in p["theta_true"].items()},
            "T_obs":       [round(float(x), 2) for x in p["T_obs"]],
            "R_obs":       [round(float(x), 4) for x in p["R_obs"]],
            "TIE_true_days": round(float(p["TIE_true"]), 2),
            "TIE_soc_days":  round(float(p["TIE_soc"]),  2),
        })
    json_path = os.path.join(output_dir, "cohort_preview.json")
    with open(json_path, "w") as f:
        json.dump({"n_patients": n, "sigma_noise": SIGMA_NOISE,
                   "preview_10": json_records}, f, indent=2)
    print(f"Saved: {json_path}")

    return npz_path, json_path


def load_cohort(output_dir=OUTPUT_DIR):
    """
    Load the cohort NPZ back into a convenient dict.
    Used by Phase 2 calibration.py to access observations.

    Returns
    -------
    data : dict with keys matching the NPZ arrays
    """
    npz_path = os.path.join(output_dir, "cohort.npz")
    raw = np.load(npz_path, allow_pickle=True)
    return dict(raw)


def print_cohort_summary(cohort):
    """Print summary statistics of the generated cohort."""
    ok = [p for p in cohort if p.get("solver_success", False)]
    thetas = np.array([
        [p["theta_true"]["rho"], p["theta_true"]["phi"],
         p["theta_true"]["xi"],  p["theta_true"]["k21"]]
        for p in ok
    ])
    TIEs_true = np.array([p["TIE_true"] for p in ok])
    TIEs_soc  = np.array([p["TIE_soc"]  for p in ok])

    names = ["rho", "phi", "xi", "k21"]
    print("\n── True Parameter Summary ──────────────────────────────────────────────")
    print(f"{'Param':<8} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    for i, name in enumerate(names):
        col = thetas[:, i]
        print(f"{name:<8} {col.mean():>10.5f} {col.std():>10.5f} "
              f"{col.min():>10.5f} {col.max():>10.5f}")

    print("\n── Time to Immune Escape (TIE) Summary ─────────────────────────────────")
    n_escape_free  = np.sum(TIEs_true == T_MAX)
    n_escape_soc   = np.sum(TIEs_soc  == T_MAX)
    print(f"  No treatment:  mean={TIEs_true.mean():.1f}d, "
          f"median={np.median(TIEs_true):.1f}d, "
          f"no-escape={n_escape_free}/{len(ok)}")
    print(f"  SOC (10/wk):   mean={TIEs_soc.mean():.1f}d,  "
          f"median={np.median(TIEs_soc):.1f}d,  "
          f"no-escape={n_escape_soc}/{len(ok)}")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating synthetic patient cohort...")
    cohort = generate_cohort(n_patients=N_PATIENTS, sigma_noise=SIGMA_NOISE, seed=SEED)
    print_cohort_summary(cohort)
    npz_path, json_path = save_cohort(cohort)
    print(f"\nPhase 1 cohort generation complete.")
    print(f"  NPZ  → {npz_path}")
    print(f"  JSON → {json_path}")
