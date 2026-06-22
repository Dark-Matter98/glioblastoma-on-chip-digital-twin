"""
repolarization_analysis.py — Phase 3b: Macrophage Repolarization Analysis
==========================================================================
Tumor-on-Chip Digital Twin | Mechanistic Immune Insight

PURPOSE:
    Extract macrophage repolarization dynamics from the calibrated posteriors
    under each treatment regimen (no treatment, SOC, optimized).

    For each patient × posterior draw × regimen, we solve the full ODE and compute:
    1. M2/M1 ratio trajectory R(t) over 42 days
    2. Instantaneous repolarization flux F(t) = u(t)·η·M₂(t) [cells/day]
    3. Cumulative repolarization C(t) = ∫₀ᵗ u(s)·η·M₂(s) ds [cells]
    4. Repolarization efficiency E = C(42) / Σuₖ [cells per µg/mL]

OUTPUTS:
    - Per-patient .npz with trajectories and summary stats
    - Aggregate JSON summary
    - Figures (via this script):
        fig_repolarization_heatmap.png — cumulative repolarization by patient
        fig_m2m1_trajectory_bands.png — M2/M1 ratio trajectory with 90% CI bands
        fig_repol_distribution.png — posterior distribution of total M2→M1 cells

USAGE:
    python repolarization_analysis.py -n 3         # Quick test: 3 patients
    python repolarization_analysis.py --full       # All 100 patients
    python repolarization_analysis.py --figures-only  # Just regenerate figures
"""

import os
import sys
import json
import time
import logging
import warnings
import argparse
from datetime import timedelta

import numpy as np
from scipy.integrate import solve_ivp

# Local imports
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from model import (
    FIXED_PARAMS, Y0, T_MAX, T_SPAN,
    _build_dose_fn, odes, solve_model
)
from priors import PARAM_NAMES

warnings.filterwarnings("ignore")

# ── Configuration ────────────────────────────────────────────────────────────
PHASE2_DIR   = os.path.join(SRC_DIR, "..", "outputs", "phase2")
PHASE3_DIR   = os.path.join(SRC_DIR, "..", "outputs", "phase3")
OUTPUT_DIR   = os.path.join(SRC_DIR, "..", "outputs", "phase3b")
COHORT_PATH  = os.path.join(SRC_DIR, "..", "outputs", "cohort.npz")

N_POST       = 200       # posterior draws to use (subsample from 16k)
DT_TRAJ      = 0.25      # time resolution for trajectories (days)
SOC_DOSE     = np.array([10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
ETA          = FIXED_PARAMS["eta"]  # 0.28 day⁻¹·(µg/mL)⁻¹


# ── Logging ──────────────────────────────────────────────────────────────────
def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "repolarization.log")

    logger = logging.getLogger("phase3b")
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


# ── Load data ────────────────────────────────────────────────────────────────
def load_posterior(patient_id, phase2_dir=PHASE2_DIR):
    """Load Phase 2 posterior samples for one patient."""
    path = os.path.join(phase2_dir, f"patient_{patient_id:03d}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    return np.column_stack([data[f"post_{name}"] for name in PARAM_NAMES])


def load_optimal_dose(patient_id, phase3_dir=PHASE3_DIR):
    """Load Phase 3 optimal dose schedule for one patient."""
    path = os.path.join(phase3_dir, f"patient_{patient_id:03d}.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)
    return data["optimal_dose"]


def load_cohort(cohort_path=COHORT_PATH):
    """Load synthetic cohort ground truth."""
    data = np.load(cohort_path, allow_pickle=True)
    return data["theta_true"]  # (100, 4)


# ── Core trajectory computation ─────────────────────────────────────────────
def compute_trajectories(theta_dict, dose_schedule, t_dense):
    """
    Solve ODE and extract full trajectories + repolarization metrics.

    Returns dict with:
        T, M1, M2: arrays of shape (len(t_dense),)
        ratio: M2/M1 ratio
        flux: instantaneous repolarization flux u(t)·η·M₂(t)
        cumulative: cumulative repolarization ∫₀ᵗ flux ds
    """
    sol = solve_model(
        theta_dict,
        dose_schedule=dose_schedule,
        t_eval=t_dense,
        t_span=(0.0, T_MAX),
        method="RK45",
    )

    T_traj  = sol.y[0]
    M1_traj = sol.y[1]
    M2_traj = sol.y[2]

    # M2/M1 ratio (guard near-zero)
    M1_safe = np.where(M1_traj > 1e-6, M1_traj, 1e-6)
    ratio = M2_traj / M1_safe

    # Repolarization flux: u(t) · η · M₂(t)
    u_fn = _build_dose_fn(dose_schedule)
    u_vals = np.array([u_fn(t) for t in t_dense])
    flux = u_vals * ETA * M2_traj  # cells/day

    # Cumulative repolarization (trapezoidal integration)
    cumulative = np.zeros_like(flux)
    for i in range(1, len(t_dense)):
        dt = t_dense[i] - t_dense[i - 1]
        cumulative[i] = cumulative[i - 1] + 0.5 * (flux[i - 1] + flux[i]) * dt

    return {
        "T": T_traj, "M1": M1_traj, "M2": M2_traj,
        "ratio": ratio, "flux": flux, "cumulative": cumulative,
    }


# ── Per-patient analysis ────────────────────────────────────────────────────
def analyze_patient(patient_id, posterior_all, opt_dose, n_post=N_POST, logger=None):
    """
    Run repolarization analysis for one patient across posterior draws.

    Returns dict with arrays for 3 regimens.
    """
    t_dense = np.arange(0.0, T_MAX + DT_TRAJ, DT_TRAJ)
    n_time = len(t_dense)

    # Subsample posterior
    rng = np.random.default_rng(seed=patient_id + 7000)
    idx = rng.choice(len(posterior_all), size=min(n_post, len(posterior_all)), replace=False)
    posterior = posterior_all[idx]

    regimens = {
        "none":      np.zeros(6),
        "soc":       SOC_DOSE.copy(),
        "optimized": opt_dose.copy(),
    }

    results = {}
    for reg_name, dose_sched in regimens.items():
        # Arrays: (n_post, n_time)
        all_ratio  = np.zeros((len(posterior), n_time))
        all_flux   = np.zeros((len(posterior), n_time))
        all_cumul  = np.zeros((len(posterior), n_time))
        all_M1     = np.zeros((len(posterior), n_time))
        all_M2     = np.zeros((len(posterior), n_time))

        for j, row in enumerate(posterior):
            theta = {
                "rho": float(row[0]),
                "phi": float(row[1]),
                "xi":  float(row[2]),
                "k21": float(row[3]),
            }
            try:
                traj = compute_trajectories(theta, dose_sched, t_dense)
                all_ratio[j] = traj["ratio"]
                all_flux[j]  = traj["flux"]
                all_cumul[j] = traj["cumulative"]
                all_M1[j]    = traj["M1"]
                all_M2[j]    = traj["M2"]
            except Exception:
                # ODE failure → leave as zeros
                pass

        results[reg_name] = {
            "ratio":      all_ratio,
            "flux":       all_flux,
            "cumulative": all_cumul,
            "M1":         all_M1,
            "M2":         all_M2,
        }

    # Summary stats: total cumulative repolarization at t=42 for each regimen
    summary = {}
    for reg_name in regimens:
        final_cumul = results[reg_name]["cumulative"][:, -1]  # (n_post,)
        total_dose = regimens[reg_name].sum()
        efficiency = final_cumul / total_dose if total_dose > 0 else np.full_like(final_cumul, 0.0)

        summary[reg_name] = {
            "cumul_mean": float(np.mean(final_cumul)),
            "cumul_median": float(np.median(final_cumul)),
            "cumul_std": float(np.std(final_cumul)),
            "cumul_q05": float(np.percentile(final_cumul, 5)),
            "cumul_q95": float(np.percentile(final_cumul, 95)),
            "efficiency_mean": float(np.mean(efficiency)),
            "efficiency_std": float(np.std(efficiency)),
            "total_dose": float(total_dose),
        }

    return {
        "t_dense": t_dense,
        "results": results,
        "summary": summary,
        "opt_dose": opt_dose,
    }


# ── Save per-patient results (compact) ──────────────────────────────────────
def save_patient_results(patient_id, analysis, output_dir):
    """Save compact per-patient .npz with summary trajectories (median + CI)."""
    t_dense = analysis["t_dense"]
    out = {"t_dense": t_dense}

    for reg_name, data in analysis["results"].items():
        ratio = data["ratio"]
        cumul = data["cumulative"]
        flux  = data["flux"]

        # Store median + 5th/95th percentile bands
        out[f"{reg_name}_ratio_median"] = np.median(ratio, axis=0)
        out[f"{reg_name}_ratio_q05"]    = np.percentile(ratio, 5, axis=0)
        out[f"{reg_name}_ratio_q95"]    = np.percentile(ratio, 95, axis=0)
        out[f"{reg_name}_cumul_median"] = np.median(cumul, axis=0)
        out[f"{reg_name}_cumul_q05"]    = np.percentile(cumul, 5, axis=0)
        out[f"{reg_name}_cumul_q95"]    = np.percentile(cumul, 95, axis=0)
        out[f"{reg_name}_flux_median"]  = np.median(flux, axis=0)
        out[f"{reg_name}_flux_q05"]     = np.percentile(flux, 5, axis=0)
        out[f"{reg_name}_flux_q95"]     = np.percentile(flux, 95, axis=0)

        # Also store the full distribution of final cumulative (for histogram)
        out[f"{reg_name}_total_repol"]  = cumul[:, -1]

    out["summary_json"] = json.dumps(analysis["summary"])
    out["opt_dose"]     = analysis["opt_dose"]

    path = os.path.join(output_dir, f"patient_{patient_id:03d}.npz")
    np.savez_compressed(path, **out)


# ── Figures ──────────────────────────────────────────────────────────────────
def generate_figures(output_dir, n_patients=100):
    """Generate all Phase 3b figures from saved per-patient .npz files."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fig_dir = os.path.join(output_dir, "figs")
    os.makedirs(fig_dir, exist_ok=True)

    # Collect per-patient data
    all_total_soc  = []
    all_total_opt  = []
    all_total_none = []
    all_eff_soc    = []
    all_eff_opt    = []
    patient_ids    = []

    # For trajectory bands: pick 4 representative patients (by aggressiveness quartile)
    # We'll find them after loading all summaries

    patient_summaries = {}
    for pid in range(n_patients):
        path = os.path.join(output_dir, f"patient_{pid:03d}.npz")
        if not os.path.exists(path):
            continue
        d = np.load(path, allow_pickle=True)
        patient_ids.append(pid)

        summ = json.loads(str(d["summary_json"]))
        patient_summaries[pid] = summ

        all_total_none.append(d["none_total_repol"])
        all_total_soc.append(d["soc_total_repol"])
        all_total_opt.append(d["optimized_total_repol"])

        if summ["soc"]["total_dose"] > 0:
            all_eff_soc.append(summ["soc"]["efficiency_mean"])
        else:
            all_eff_soc.append(0)
        if summ["optimized"]["total_dose"] > 0:
            all_eff_opt.append(summ["optimized"]["efficiency_mean"])
        else:
            all_eff_opt.append(0)

    n = len(patient_ids)
    if n == 0:
        print("No patient results found!")
        return

    # Load cohort to get rho_true for sorting
    cohort = np.load(COHORT_PATH, allow_pickle=True)
    theta_true = cohort["theta_true"]  # (100, 4)
    rho_true = theta_true[:n, 0]

    # ── FIGURE 1: Posterior distribution of total M2→M1 cells converted ──────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: violin/box comparison SOC vs Optimized
    soc_medians  = [np.median(x) for x in all_total_soc]
    opt_medians  = [np.median(x) for x in all_total_opt]

    ax = axes[0]
    positions = [1, 2]
    bp = ax.boxplot(
        [soc_medians, opt_medians],
        positions=positions, widths=0.6, patch_artist=True,
        boxprops=dict(facecolor="white"),
        medianprops=dict(color="black", linewidth=2),
    )
    bp["boxes"][0].set_facecolor("#5DADE2")
    bp["boxes"][1].set_facecolor("#58D68D")
    ax.set_xticks(positions)
    ax.set_xticklabels(["SOC\n(10/wk)", "Optimized"])
    ax.set_ylabel("Total M2→M1 cells repolarized")
    ax.set_title("Per-Patient Median Cumulative Repolarization")
    ax.grid(axis="y", alpha=0.3)

    # Right: full posterior distribution for 4 representative patients
    ax = axes[1]
    # Sort by rho_true, pick Q1/Q2/Q3/Q4 representatives
    sort_idx = np.argsort(rho_true)
    quartile_pids = [
        patient_ids[sort_idx[7 * n // 8]],        # Q1: aggressive (high ρ)
        patient_ids[sort_idx[5 * n // 8]],         # Q2: mod-aggressive
        patient_ids[sort_idx[3 * n // 8]],         # Q3: moderate
        patient_ids[sort_idx[n // 8]],              # Q4: slow (low ρ)
    ]
    colors_q = ["#E74C3C", "#F39C12", "#3498DB", "#2ECC71"]
    labels_q = ["Aggressive", "Mod-aggressive", "Moderate", "Slow"]

    for qi, (pid, col, lbl) in enumerate(zip(quartile_pids, colors_q, labels_q)):
        idx_in_list = patient_ids.index(pid)
        opt_dist = all_total_opt[idx_in_list]
        soc_dist = all_total_soc[idx_in_list]
        ax.hist(opt_dist, bins=25, alpha=0.5, color=col, label=f"{lbl} (P{pid:03d}, Opt)",
                density=True, histtype="stepfilled")
        ax.axvline(np.median(soc_dist), color=col, linestyle="--", linewidth=1.5,
                   label=f"{lbl} SOC median")

    ax.set_xlabel("Total M2→M1 cells repolarized (42 days)")
    ax.set_ylabel("Density")
    ax.set_title("Posterior Distribution of Cumulative Repolarization")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.grid(alpha=0.3)

    plt.suptitle("Phase 3b: Macrophage Repolarization — Posterior Distributions", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig_repol_distribution.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── FIGURE 2: M2/M1 ratio trajectory bands for 4 representative patients ─
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for qi, (pid, col, lbl) in enumerate(zip(quartile_pids, colors_q, labels_q)):
        ax = axes[qi // 2][qi % 2]
        d = np.load(os.path.join(output_dir, f"patient_{pid:03d}.npz"), allow_pickle=True)
        t = d["t_dense"]

        # Plot each regimen
        regimen_info = [
            ("none",      "No Treatment", "#95A5A6", "-"),
            ("soc",       "SOC (10/wk)",  "#5DADE2", "-"),
            ("optimized", "Optimized",    "#58D68D", "-"),
        ]
        for reg_key, reg_label, reg_col, ls in regimen_info:
            median = d[f"{reg_key}_ratio_median"]
            q05    = d[f"{reg_key}_ratio_q05"]
            q95    = d[f"{reg_key}_ratio_q95"]
            ax.plot(t, median, color=reg_col, linewidth=2, linestyle=ls, label=reg_label)
            ax.fill_between(t, q05, q95, color=reg_col, alpha=0.15)

        ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("M2/M1 ratio")
        ax.set_title(f"{lbl} — Patient {pid:03d} (ρ={rho_true[pid]:.3f})")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)
        ax.set_xlim(0, 42)

        # Shade week boundaries
        for w in range(6):
            if w % 2 == 0:
                ax.axvspan(w * 7, (w + 1) * 7, alpha=0.03, color="gray")

    plt.suptitle("Phase 3b: M2/M1 Ratio Trajectory with 90% Credible Bands", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig_m2m1_trajectory_bands.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── FIGURE 3: Repolarization heatmap ─────────────────────────────────────
    # Sort patients by rho_true (aggressiveness)
    sort_order = np.argsort(rho_true)[::-1]  # most aggressive at top

    # Build matrix: median cumulative repolarization at t=42 for Optimized
    fig, axes = plt.subplots(1, 3, figsize=(16, 8),
                             gridspec_kw={"width_ratios": [1, 1, 0.4]})

    for ax_idx, (reg_key, reg_label) in enumerate([("soc", "SOC (10/wk)"), ("optimized", "Optimized")]):
        # Build (n_patients, n_time) matrix of median cumulative repolarization
        ax = axes[ax_idx]
        first_d = np.load(os.path.join(output_dir, f"patient_{patient_ids[0]:03d}.npz"), allow_pickle=True)
        t_dense = first_d["t_dense"]
        n_time = len(t_dense)
        heatmap_data = np.zeros((n, n_time))

        for row_idx, pid in enumerate(sort_order):
            if pid >= n:
                continue
            d = np.load(os.path.join(output_dir, f"patient_{pid:03d}.npz"), allow_pickle=True)
            heatmap_data[row_idx] = d[f"{reg_key}_cumul_median"]

        im = ax.imshow(
            heatmap_data, aspect="auto",
            extent=[0, T_MAX, n - 0.5, -0.5],
            cmap="YlOrRd", interpolation="nearest",
        )
        ax.set_xlabel("Time (days)")
        ax.set_ylabel("Patient (sorted by ρ, most aggressive at top)")
        ax.set_title(f"Cumulative Repolarization — {reg_label}")
        plt.colorbar(im, ax=ax, label="Cumul. M2→M1 (cells)", shrink=0.8)

        # Week markers
        for w in range(1, 7):
            ax.axvline(w * 7, color="white", linewidth=0.5, alpha=0.5)

    # Right panel: efficiency comparison bar chart
    ax = axes[2]
    eff_data = []
    for pid in sort_order:
        if pid >= n:
            continue
        idx_in_list = patient_ids.index(pid)
        eff_data.append(all_eff_opt[idx_in_list] - all_eff_soc[idx_in_list])

    y_pos = np.arange(len(eff_data))
    colors_bar = ["#58D68D" if v >= 0 else "#E74C3C" for v in eff_data]
    ax.barh(y_pos, eff_data, color=colors_bar, height=0.8, alpha=0.7)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Δ Efficiency\n(Opt − SOC)\n[cells/µg·mL]")
    ax.set_ylabel("")
    ax.set_yticks([])
    ax.set_title("Repol. Efficiency\nGain")
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    plt.suptitle("Phase 3b: Cumulative M2→M1 Repolarization Heatmap", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "fig_repolarization_heatmap.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ── Print summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 3b: MACROPHAGE REPOLARIZATION SUMMARY")
    print("=" * 70)

    soc_total  = [patient_summaries[pid]["soc"]["cumul_mean"] for pid in patient_ids]
    opt_total  = [patient_summaries[pid]["optimized"]["cumul_mean"] for pid in patient_ids]
    none_total = [patient_summaries[pid]["none"]["cumul_mean"] for pid in patient_ids]

    print(f"\nCumulative M2→M1 repolarization at day 42 (mean across posterior):")
    print(f"  No treatment : {np.mean(none_total):,.0f} ± {np.std(none_total):,.0f} cells")
    print(f"  SOC (10/wk)  : {np.mean(soc_total):,.0f} ± {np.std(soc_total):,.0f} cells")
    print(f"  Optimized    : {np.mean(opt_total):,.0f} ± {np.std(opt_total):,.0f} cells")

    print(f"\nRepolarization efficiency (cells per µg/mL):")
    print(f"  SOC       : {np.mean(all_eff_soc):,.1f} ± {np.std(all_eff_soc):,.1f}")
    print(f"  Optimized : {np.mean(all_eff_opt):,.1f} ± {np.std(all_eff_opt):,.1f}")
    gain = (np.mean(all_eff_opt) - np.mean(all_eff_soc)) / np.mean(all_eff_soc) * 100
    print(f"  Δ Efficiency: {gain:+.1f}%")

    # By quartile
    print(f"\nBy tumor aggressiveness quartile:")
    quartiles = np.percentile(rho_true[:n], [25, 50, 75])
    q_labels = ["Q1 Aggressive", "Q2 Mod-aggressive", "Q3 Moderate", "Q4 Slow"]
    for q, qlabel in enumerate(q_labels):
        if q == 0:
            mask = rho_true[:n] >= quartiles[2]
        elif q == 1:
            mask = (rho_true[:n] >= quartiles[1]) & (rho_true[:n] < quartiles[2])
        elif q == 2:
            mask = (rho_true[:n] >= quartiles[0]) & (rho_true[:n] < quartiles[1])
        else:
            mask = rho_true[:n] < quartiles[0]
        pids_q = [patient_ids[i] for i in range(n) if mask[i]]
        soc_q = [patient_summaries[pid]["soc"]["cumul_mean"] for pid in pids_q]
        opt_q = [patient_summaries[pid]["optimized"]["cumul_mean"] for pid in pids_q]
        eff_soc_q = [all_eff_soc[patient_ids.index(pid)] for pid in pids_q]
        eff_opt_q = [all_eff_opt[patient_ids.index(pid)] for pid in pids_q]
        print(f"  {qlabel} (n={len(pids_q)}):")
        print(f"    Cumul SOC: {np.mean(soc_q):,.0f} | Opt: {np.mean(opt_q):,.0f} cells")
        print(f"    Eff  SOC: {np.mean(eff_soc_q):,.1f} | Opt: {np.mean(eff_opt_q):,.1f} cells/µg·mL")

    # Save aggregate summary
    agg = {
        "n_patients": n,
        "n_posterior_draws": N_POST,
        "cumulative_repol": {
            "none": {"mean": float(np.mean(none_total)), "std": float(np.std(none_total))},
            "soc":  {"mean": float(np.mean(soc_total)),  "std": float(np.std(soc_total))},
            "optimized": {"mean": float(np.mean(opt_total)), "std": float(np.std(opt_total))},
        },
        "efficiency": {
            "soc":  {"mean": float(np.mean(all_eff_soc)),  "std": float(np.std(all_eff_soc))},
            "optimized": {"mean": float(np.mean(all_eff_opt)), "std": float(np.std(all_eff_opt))},
            "gain_pct": float(gain),
        },
    }
    with open(os.path.join(output_dir, "repolarization_summary.json"), "w") as f:
        json.dump(agg, f, indent=2)

    print(f"\nFigures saved to: {fig_dir}")
    print(f"Summary saved to: {os.path.join(output_dir, 'repolarization_summary.json')}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Phase 3b: Macrophage Repolarization Analysis")
    parser.add_argument("-n", type=int, default=3, help="Number of patients (default: 3)")
    parser.add_argument("--full", action="store_true", help="Run all 100 patients")
    parser.add_argument("--figures-only", action="store_true", help="Only regenerate figures")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing results")
    parser.add_argument("--n-post", type=int, default=N_POST, help="Posterior draws per patient")
    args = parser.parse_args()

    n_patients = 100 if args.full else args.n
    logger = setup_logging(OUTPUT_DIR)

    if args.figures_only:
        logger.info("Generating figures from existing results...")
        generate_figures(OUTPUT_DIR, n_patients)
        return

    logger.info(f"Phase 3b: Macrophage Repolarization Analysis")
    logger.info(f"Patients: {n_patients} | Posterior draws: {args.n_post} | Resume: {not args.no_resume}")

    # Load cohort ground truth
    theta_true = load_cohort()

    completed = 0
    skipped = 0
    times = []

    for pid in range(n_patients):
        out_path = os.path.join(OUTPUT_DIR, f"patient_{pid:03d}.npz")

        # Resume check
        if not args.no_resume and os.path.exists(out_path):
            skipped += 1
            continue

        # Load posterior and optimal dose
        posterior = load_posterior(pid)
        if posterior is None:
            logger.warning(f"Patient {pid:03d}: no Phase 2 posterior found, skipping")
            continue

        opt_dose = load_optimal_dose(pid)
        if opt_dose is None:
            logger.warning(f"Patient {pid:03d}: no Phase 3 optimization found, skipping")
            continue

        t0 = time.time()
        analysis = analyze_patient(pid, posterior, opt_dose, n_post=args.n_post, logger=logger)
        save_patient_results(pid, analysis, OUTPUT_DIR)
        elapsed = time.time() - t0
        times.append(elapsed)

        completed += 1
        eta_remaining = np.mean(times) * (n_patients - completed - skipped) if times else 0
        logger.info(
            f"Patient {pid:03d} done | {elapsed:.1f}s | "
            f"SOC repol: {analysis['summary']['soc']['cumul_mean']:,.0f} cells | "
            f"Opt repol: {analysis['summary']['optimized']['cumul_mean']:,.0f} cells | "
            f"ETA: {timedelta(seconds=int(eta_remaining))}"
        )

    logger.info(f"Completed: {completed} | Skipped (resumed): {skipped} | Total: {completed + skipped}")

    if completed + skipped > 0:
        logger.info("Generating figures...")
        generate_figures(OUTPUT_DIR, n_patients)
        logger.info("Done!")


if __name__ == "__main__":
    main()
