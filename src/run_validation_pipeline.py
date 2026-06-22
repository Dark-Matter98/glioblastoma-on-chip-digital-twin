"""
run_validation_pipeline.py
==========================
End-to-end validation pipeline runner:
  Step 1. Run lightweight Phase 2 calibration for 30 patients (seed=2025 cohort)
          → outputs/phase2/patient_000.npz … patient_029.npz
  Step 2. Run validation_study.py Tier 2 (forward prediction)
  Step 3. Run validation_study.py Tier 3 (prior sensitivity)
  Step 4. Run validation_study.py Tier 1 (held-out cohort, seed=2026)

All output goes to stdout (redirect to log file when running).
"""

import os, sys, time, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC  = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)

import warnings
warnings.filterwarnings("ignore")

from synthetic_patients import load_cohort
from calibration import calibrate_patient_pymc
from priors import PARAM_NAMES

# ── Config ────────────────────────────────────────────────────────────────────
N_PHASE2     = 30     # patients to calibrate for Tier 2/3
N_TUNE_LITE  = 400    # light tuning (full run uses 4000)
N_DRAWS_LITE = 600    # light draws  (full run uses 4000)
N_CHAINS_LITE= 2      # chains        (full run uses 4)

PHASE2_DIR   = os.path.join(ROOT, "outputs", "phase2")
os.makedirs(PHASE2_DIR, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Phase 2 lightweight calibration (30 patients)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 1: Phase 2 calibration (30 patients, light settings)")
print("="*70)

data = load_cohort()
T_obs_all     = data["T_obs"]
R_obs_all     = data["R_obs"]
theta_true_all = data["theta_true"]

t_step1 = time.time()
for i in range(N_PHASE2):
    out_path = os.path.join(PHASE2_DIR, f"patient_{i:03d}.npz")
    if os.path.exists(out_path):
        print(f"  [SKIP] patient_{i:03d} already done")
        continue

    t0 = time.time()
    theta_true = {
        "rho": float(theta_true_all[i, 0]),
        "phi": float(theta_true_all[i, 1]),
        "xi":  float(theta_true_all[i, 2]),
        "k21": float(theta_true_all[i, 3]),
    }
    result = calibrate_patient_pymc(
        patient_id=i,
        T_obs=T_obs_all[i],
        R_obs=R_obs_all[i],
        theta_true=theta_true,
        n_tune=N_TUNE_LITE,
        n_draws=N_DRAWS_LITE,
        n_chains=N_CHAINS_LITE,
        cores=1,
    )
    np.savez_compressed(
        out_path,
        **{f"post_{name}": result["posterior_samples"][name] for name in PARAM_NAMES},
        diagnostics=json.dumps(result["diagnostics"]),
        validation=json.dumps(result["validation"]),
    )
    elapsed = time.time() - t0
    cov = {n: result["validation"][n]["in_90_hdi"] for n in PARAM_NAMES}
    print(f"  patient_{i:03d}: {elapsed:.1f}s | "
          f"rho={'✓' if cov['rho'] else '✗'} "
          f"phi={'✓' if cov['phi'] else '✗'} "
          f"xi={'✓' if cov['xi'] else '✗'} "
          f"k21={'✓' if cov['k21'] else '✗'}")
    sys.stdout.flush()

print(f"\nStep 1 done: {time.time()-t_step1:.0f}s total")
sys.stdout.flush()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Validation Tiers 2 & 3
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 2: Running Tier 2 (forward prediction) + Tier 3 (sensitivity)")
print("="*70)
sys.stdout.flush()

import subprocess
result2 = subprocess.run(
    [sys.executable, os.path.join(SRC, "validation_study.py"), "--tier", "2", "3"],
    capture_output=True, text=True, cwd=ROOT
)
print(result2.stdout[-3000:] if len(result2.stdout) > 3000 else result2.stdout)
if result2.returncode != 0:
    print("STDERR:", result2.stderr[-1000:])
sys.stdout.flush()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Validation Tier 1 (held-out cohort, seed=2026)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("STEP 3: Running Tier 1 (held-out cohort, seed=2026, 25 patients)")
print("="*70)
sys.stdout.flush()

result1 = subprocess.run(
    [sys.executable, os.path.join(SRC, "validation_study.py"), "--tier", "1"],
    capture_output=True, text=True, cwd=ROOT
)
print(result1.stdout[-4000:] if len(result1.stdout) > 4000 else result1.stdout)
if result1.returncode != 0:
    print("STDERR:", result1.stderr[-1000:])
sys.stdout.flush()

print("\n" + "="*70)
print("PIPELINE COMPLETE")
print("="*70)
