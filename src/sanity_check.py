"""
sanity_check.py — Phase 1 Validation & Biological Plausibility Checks
======================================================================
Phase 1 | Tumor-on-Chip Digital Twin

Runs all Phase 1 gate criteria checks and generates publication-ready
sanity figures. Must pass before advancing to Phase 2 (Bayesian calibration).

Phase 1 → Phase 2 Gate Criteria (from PROJECT_LEDGER.md):
    ✓ model.py solves 3-ODE system without numerical errors for all patients
    ✓ Trajectories are biologically plausible:
        - T grows logistically toward K
        - M2 dominates over time (no drug)
        - R848 shifts M2 → M1 (drug effect visible)
    ✓ At least 50 synthetic patients generated with noise
    ✓ Sanity plots reviewed and approved

Figures generated:
    Fig 1: 5-patient trajectory grid (T, M1, M2, R=M2/M1) — no treatment
    Fig 2: Drug effect panel — median patient, 3 dose levels
    Fig 3: TIE distribution — no treatment vs SOC (all 100 patients)
    Fig 4: Prior vs observable scatter (true params vs TIE_true)
    Fig 5: Noise demonstration — true vs noisy observations for 1 patient
"""

import os
import sys

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# ── Ensure src is on path ─────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import (
    ESCAPE_THRESHOLD,
    FIXED_PARAMS,
    T_EVAL,
    T_MAX,
    Y0,
    compute_TIE,
    get_observables,
    solve_model,
)
from priors import PRIOR_SPECS, sample_prior
from synthetic_patients import (
    N_PATIENTS,
    SEED,
    SIGMA_NOISE,
    generate_cohort,
    print_cohort_summary,
    save_cohort,
)

OUTPUT_DIR = "/sessions/busy-inspiring-hawking/mnt/DT/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PALETTE = {
    "tumor":    "#c0392b",
    "M1":       "#2980b9",
    "M2":       "#e67e22",
    "ratio":    "#8e44ad",
    "no_rx":    "#7f8c8d",
    "soc":      "#27ae60",
    "low_dose": "#f39c12",
    "obs":      "#2c3e50",
}

T_DENSE = np.linspace(0, T_MAX, 421)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1: 5-patient trajectory grid (no treatment)
# ══════════════════════════════════════════════════════════════════════════════
def fig1_trajectory_grid(cohort, n_show=10):
    """Show T, M1, M2, R=M2/M1 trajectories for n_show patients, no treatment."""
    rng_idx = np.random.default_rng(99)
    indices = rng_idx.choice(
        [i for i, p in enumerate(cohort) if p.get("solver_success", False)],
        size=min(n_show, 10), replace=False
    )

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    var_labels = ["Tumor T (cells)", "M1 — anti-tumor (cells)", "M2 — pro-tumor (cells)", "R = M2/M1"]
    var_colors = [PALETTE["tumor"], PALETTE["M1"], PALETTE["M2"], PALETTE["ratio"]]

    for idx in indices:
        p = cohort[idx]
        theta = p["theta_true"]
        sol   = solve_model(theta, dose_schedule=np.zeros(6), t_eval=T_DENSE)
        T_true, R_true = get_observables(sol)
        M1 = sol.y[1]
        M2 = sol.y[2]
        trajectories = [T_true, M1, M2, R_true]

        for ax, traj, color in zip(axes, trajectories, var_colors):
            ax.plot(T_DENSE, traj, color=color, alpha=0.55, lw=1.2)

    # Escape threshold
    axes[0].axhline(ESCAPE_THRESHOLD, color="red", lw=1.5, linestyle="--",
                    label=f"Escape threshold (0.8K = {ESCAPE_THRESHOLD:,.0f})")
    axes[0].legend(fontsize=9)
    axes[3].axhline(1.0, color="gray", lw=1.0, linestyle=":", label="R=1 (M1=M2)")
    axes[3].legend(fontsize=9)

    for ax, lbl in zip(axes, var_labels):
        ax.set_ylabel(lbl, fontsize=9)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (days)", fontsize=10)
    fig.suptitle("Fig 1: No-treatment trajectories — 10 sampled patients\n"
                 "T grows logistically; M2 dominates; R > 1 indicates pro-tumor environment",
                 fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig1_trajectories_no_treatment.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2: Drug effect — median patient, 3 dose levels
# ══════════════════════════════════════════════════════════════════════════════
def fig2_drug_effect(cohort):
    """Show effect of R848 dose on a representative (median-TIE) patient."""
    ok = [p for p in cohort if p.get("solver_success", False)]
    ties = np.array([p["TIE_true"] for p in ok])
    median_idx = np.argmin(np.abs(ties - np.median(ties)))
    theta = ok[median_idx]["theta_true"]

    dose_configs = {
        "No treatment (0 µg/mL)":    np.zeros(6),
        "Low dose (5 µg/mL/wk)":    np.full(6, 5.0),
        "SOC (10 µg/mL/wk)":        np.full(6, 10.0),
    }
    dose_colors = [PALETTE["no_rx"], PALETTE["low_dose"], PALETTE["soc"]]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    var_labels = ["Tumor T (cells)", "M1 — anti-tumor (cells)",
                  "M2 — pro-tumor (cells)", "R = M2/M1"]
    var_rows   = [0, 1, 2, None]   # index into sol.y; None = derived

    for (label, doses), color in zip(dose_configs.items(), dose_colors):
        sol = solve_model(theta, dose_schedule=doses, t_eval=T_DENSE)
        T_traj, R_traj = get_observables(sol)
        trajs = [sol.y[0], sol.y[1], sol.y[2], R_traj]

        for ax, traj, var_lbl in zip(axes, trajs, var_labels):
            ax.plot(T_DENSE, traj, color=color, lw=2, label=label)

    # Escape threshold on tumor panel
    axes[0].axhline(ESCAPE_THRESHOLD, color="red", lw=1.5, linestyle="--",
                    label=f"Escape threshold ({ESCAPE_THRESHOLD:,.0f})")
    axes[3].axhline(1.0, color="gray", lw=1.0, linestyle=":", label="R=1")

    # Weekly dose markers on M1 and M2
    for wk in range(7):
        for ax in axes[1:3]:
            ax.axvline(wk * 7, color="gray", lw=0.5, linestyle=":", alpha=0.5)

    for ax, lbl in zip(axes, var_labels):
        ax.set_xlabel("Time (days)")
        ax.set_ylabel(lbl, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    rho_v, phi_v, xi_v, k21_v = (theta["rho"], theta["phi"],
                                   theta["xi"],  theta["k21"])
    fig.suptitle(
        f"Fig 2: Drug effect on median patient\n"
        f"θ = (ρ={rho_v:.3f}, φ={phi_v:.3f}, ξ={xi_v:.2f}, k₂₁={k21_v:.3f})",
        fontsize=11
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig2_drug_effect.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3: TIE distribution — no treatment vs SOC
# ══════════════════════════════════════════════════════════════════════════════
def fig3_TIE_distribution(cohort):
    ok = [p for p in cohort if p.get("solver_success", False)]
    ties_free = np.array([p["TIE_true"] for p in ok])
    ties_soc  = np.array([p["TIE_soc"]  for p in ok])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Histogram
    bins = np.linspace(0, T_MAX + 1, 25)
    axes[0].hist(ties_free, bins=bins, color=PALETTE["no_rx"], alpha=0.7,
                 edgecolor="white", label=f"No treatment\nmedian={np.median(ties_free):.1f}d")
    axes[0].hist(ties_soc,  bins=bins, color=PALETTE["soc"],   alpha=0.7,
                 edgecolor="white", label=f"SOC (10/wk)\nmedian={np.median(ties_soc):.1f}d")
    axes[0].axvline(T_MAX, color="black", lw=1.5, linestyle="--",
                    label=f"No escape = {T_MAX}d")
    axes[0].set_xlabel("TIE (days)")
    axes[0].set_ylabel("Number of patients")
    axes[0].set_title("TIE histogram")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Scatter: TIE_free vs TIE_soc
    axes[1].scatter(ties_free, ties_soc, alpha=0.5, s=20,
                    color=PALETTE["tumor"], edgecolors="white", lw=0.3)
    lim = [0, T_MAX + 2]
    axes[1].plot(lim, lim, "k--", lw=1, label="TIE_SOC = TIE_free")
    axes[1].set_xlim(lim)
    axes[1].set_ylim(lim)
    axes[1].set_xlabel("TIE — No treatment (days)")
    axes[1].set_ylabel("TIE — SOC (days)")
    axes[1].set_title("SOC effect: points above diagonal = SOC helps")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    # Gate check
    n_escape_free = np.sum(ties_free < T_MAX)
    n_escape_soc  = np.sum(ties_soc  < T_MAX)
    n_soc_better  = np.sum(ties_soc > ties_free)
    fig.suptitle(
        f"Fig 3: TIE distribution across {len(ok)} patients\n"
        f"No-treatment escapes: {n_escape_free}  |  SOC escapes: {n_escape_soc}  |  "
        f"SOC delays escape: {n_soc_better} patients",
        fontsize=11
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig3_TIE_distribution.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4: Parameter vs TIE scatter (all patients)
# ══════════════════════════════════════════════════════════════════════════════
def fig4_param_vs_TIE(cohort):
    ok = [p for p in cohort if p.get("solver_success", False)]
    param_names = ["rho", "phi", "xi", "k21"]
    param_units = ["day⁻¹", "day⁻¹", "—", "day⁻¹"]
    ties_free   = np.array([p["TIE_true"] for p in ok])

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, name, unit in zip(axes, param_names, param_units):
        vals = np.array([p["theta_true"][name] for p in ok])
        ax.scatter(vals, ties_free, alpha=0.5, s=15,
                   color=PALETTE["tumor"], edgecolors="white", lw=0.3)
        # Simple correlation
        r = float(np.corrcoef(vals, ties_free)[0, 1])
        ax.set_xlabel(f"{name}  [{unit}]")
        ax.set_ylabel("TIE_true (days)")
        ax.set_title(f"r = {r:+.3f}")
        ax.axhline(T_MAX, color="gray", lw=0.8, linestyle="--", alpha=0.7)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Fig 4: True parameter vs TIE_true (no treatment)\n"
                 "ρ↑ → earlier escape (shorter TIE)  |  φ↑ → later escape (longer TIE)",
                 fontsize=11)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig4_param_vs_TIE.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5: Noise demonstration for 1 patient
# ══════════════════════════════════════════════════════════════════════════════
def fig5_noise_demo(cohort):
    """Show true vs noisy observations for patient 0."""
    p = next(p for p in cohort if p.get("solver_success", False))

    theta = p["theta_true"]
    sol   = solve_model(theta, dose_schedule=np.zeros(6), t_eval=T_DENSE)
    T_true, R_true = get_observables(sol)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Tumor
    ax1.plot(T_DENSE, T_true, color=PALETTE["tumor"], lw=2, label="True T(t)")
    ax1.scatter(p["t_eval"], p["T_obs"], color=PALETTE["obs"], s=80, zorder=5,
                label=f"Noisy obs (σ={SIGMA_NOISE})", edgecolors="white")
    ax1.set_xlabel("Time (days)")
    ax1.set_ylabel("Tumor count (cells)")
    ax1.set_title(f"Patient {p['patient_id']} — Tumor trajectory")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # M2/M1 ratio
    ax2.plot(T_DENSE, R_true, color=PALETTE["ratio"], lw=2, label="True R(t) = M2/M1")
    ax2.scatter(p["t_eval"], p["R_obs"], color=PALETTE["obs"], s=80, zorder=5,
                label=f"Noisy obs (σ={SIGMA_NOISE})", edgecolors="white")
    ax2.axhline(1.0, color="gray", lw=1.0, linestyle=":", label="R=1")
    ax2.set_xlabel("Time (days)")
    ax2.set_ylabel("M2/M1 ratio")
    ax2.set_title(f"Patient {p['patient_id']} — M2/M1 ratio trajectory")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    theta_str = ", ".join([f"{k}={v:.4f}" for k, v in p["theta_true"].items()])
    fig.suptitle(
        f"Fig 5: Noise model demonstration | σ_noise={SIGMA_NOISE} (15% CV)\n"
        f"θ_true = ({theta_str})",
        fontsize=10
    )
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "fig5_noise_demo.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Gate Checks
# ══════════════════════════════════════════════════════════════════════════════
def run_gate_checks(cohort):
    """
    Run Phase 1 → Phase 2 gate criteria and print pass/fail report.
    Returns True if all critical checks pass.
    """
    ok = [p for p in cohort if p.get("solver_success", False)]
    n_ok = len(ok)

    checks = {}

    # ── Check 1: Solver success ───────────────────────────────────────────────
    checks["1. Solver success ≥ 50 patients"] = n_ok >= 50
    print(f"  [{'PASS' if checks['1. Solver success ≥ 50 patients'] else 'FAIL'}] "
          f"Solver success: {n_ok}/{len(cohort)} patients")

    # ── Check 2: T stays non-negative ─────────────────────────────────────────
    T_min_vals = []
    for p in ok[:20]:  # check subset
        sol = solve_model(p["theta_true"], dose_schedule=np.zeros(6), t_eval=T_DENSE)
        T_min_vals.append(sol.y[0].min())
    checks["2. T(t) ≥ 0 always"] = min(T_min_vals) >= -1e-6
    print(f"  [{'PASS' if checks['2. T(t) ≥ 0 always'] else 'FAIL'}] "
          f"T(t) min across 20 patients: {min(T_min_vals):.4f}")

    # ── Check 3: T stays ≤ K (logistic bound) ─────────────────────────────────
    K = FIXED_PARAMS["K"]
    T_max_no_rx = []
    for p in ok[:20]:
        sol = solve_model(p["theta_true"], dose_schedule=np.zeros(6), t_eval=T_DENSE)
        T_max_no_rx.append(sol.y[0].max())
    checks["3. T(t) ≤ K (carrying capacity)"] = max(T_max_no_rx) <= K * 1.05  # 5% tolerance
    print(f"  [{'PASS' if checks['3. T(t) ≤ K (carrying capacity)'] else 'FAIL'}] "
          f"T(t) max = {max(T_max_no_rx):.0f} vs K={K:.0f}")

    # ── Check 4: M2 > M1 at t=42 (no treatment, TME-driven M2 dominance) ─────
    m2_dom_count = 0
    for p in ok[:20]:
        sol = solve_model(p["theta_true"], dose_schedule=np.zeros(6), t_eval=np.array([T_MAX]))
        if sol.y[2, 0] > sol.y[1, 0]:
            m2_dom_count += 1
    frac_m2_dom = m2_dom_count / 20
    checks["4. M2 > M1 at t=42 (majority of patients)"] = frac_m2_dom >= 0.5
    print(f"  [{'PASS' if checks['4. M2 > M1 at t=42 (majority of patients)'] else 'FAIL'}] "
          f"M2 > M1 at t=42: {m2_dom_count}/20 patients ({100*frac_m2_dom:.0f}%)")

    # ── Check 5: Drug shifts M2→M1 (SOC reduces M2) ───────────────────────────
    theta_median = ok[len(ok) // 2]["theta_true"]
    sol_free = solve_model(theta_median, dose_schedule=np.zeros(6),  t_eval=np.array([T_MAX]))
    sol_soc  = solve_model(theta_median, dose_schedule=SOC_DOSE_CHECK, t_eval=np.array([T_MAX]))
    M2_free = sol_free.y[2, 0]
    M2_soc  = sol_soc.y[2, 0]
    M1_free = sol_free.y[1, 0]
    M1_soc  = sol_soc.y[1, 0]
    checks["5. SOC reduces M2 (drug repolarizes correctly)"] = M2_soc < M2_free
    print(f"  [{'PASS' if checks['5. SOC reduces M2 (drug repolarizes correctly)'] else 'FAIL'}] "
          f"M2 at t=42: no-rx={M2_free:.0f}  SOC={M2_soc:.0f}")
    checks["6. SOC increases M1 (conservation check)"] = M1_soc > M1_free
    print(f"  [{'PASS' if checks['6. SOC increases M1 (conservation check)'] else 'FAIL'}] "
          f"M1 at t=42: no-rx={M1_free:.0f}  SOC={M1_soc:.0f}")

    # ── Check 6: SOC delays immune escape ─────────────────────────────────────
    ties_free = np.array([p["TIE_true"] for p in ok])
    ties_soc  = np.array([p["TIE_soc"]  for p in ok])
    soc_better_frac = np.mean(ties_soc >= ties_free)
    checks["7. SOC ≥ TIE_free for majority of patients"] = soc_better_frac >= 0.5
    print(f"  [{'PASS' if checks['7. SOC ≥ TIE_free for majority of patients'] else 'FAIL'}] "
          f"SOC ≥ TIE_free: {100*soc_better_frac:.0f}% of patients")

    # ── Summary ───────────────────────────────────────────────────────────────
    all_pass = all(checks.values())
    n_pass = sum(checks.values())
    print(f"\n{'='*60}")
    print(f"  Gate result: {n_pass}/{len(checks)} checks passed")
    if all_pass:
        print("  ✓ PHASE 1 COMPLETE — ready for Phase 2 (Bayesian Calibration)")
    else:
        failed = [k for k, v in checks.items() if not v]
        print("  ✗ GATE BLOCKED — fix these checks before Phase 2:")
        for f in failed:
            print(f"    • {f}")
    print(f"{'='*60}\n")

    return all_pass


SOC_DOSE_CHECK = np.full(6, 10.0)  # used in gate checks


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  PHASE 1 SANITY CHECK")
    print("=" * 60)

    # ── Step 1: Generate cohort ───────────────────────────────────────────────
    print("\n[1/3] Generating synthetic cohort...")
    cohort = generate_cohort(n_patients=N_PATIENTS, sigma_noise=SIGMA_NOISE, seed=SEED)
    print_cohort_summary(cohort)

    # ── Step 2: Save cohort ───────────────────────────────────────────────────
    print("[2/3] Saving cohort to disk...")
    save_cohort(cohort)

    # ── Step 3: Generate figures ──────────────────────────────────────────────
    print("[3/3] Generating sanity figures...")
    fig1_trajectory_grid(cohort)
    fig2_drug_effect(cohort)
    fig3_TIE_distribution(cohort)
    fig4_param_vs_TIE(cohort)
    fig5_noise_demo(cohort)

    # ── Gate checks ───────────────────────────────────────────────────────────
    print("\nRunning Phase 1 → Phase 2 gate checks...")
    gate_passed = run_gate_checks(cohort)

    if gate_passed:
        print("All figures saved to:", OUTPUT_DIR)
        print("Next step: Phase 2 — calibration.py (Bayesian MCMC with PyMC + NUTS)")
    else:
        print("Fix gate failures before proceeding to Phase 2.")
        sys.exit(1)
