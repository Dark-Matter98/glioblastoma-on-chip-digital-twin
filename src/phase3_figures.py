"""
phase3_figures.py — Generate Phase 3 Optimization Figures
==========================================================
Reads per-patient optimization results and produces:
  1. TIE comparison: boxplots of no-treatment vs SOC vs optimized
  2. Dose heatmap: optimal dose schedules across patients
  3. Improvement scatter: Δ TIE (opt-SOC) vs patient risk profile
  4. Sample patient trajectories (3 patients: low/mid/high risk)
"""

import os
import sys
import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from priors import PARAM_NAMES
from model import T_MAX

PHASE3_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase3")
FIG_DIR    = os.path.join(PHASE3_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)


def load_all_results():
    """Load all patient optimization results."""
    files = sorted([
        f for f in os.listdir(PHASE3_DIR)
        if f.startswith("patient_") and f.endswith(".npz")
    ])
    results = []
    for f in files:
        path = os.path.join(PHASE3_DIR, f)
        data = np.load(path, allow_pickle=True)
        summary = json.loads(str(data["summary"]))
        summary["ties_none"] = data["ties_none"]
        summary["ties_soc"]  = data["ties_soc"]
        summary["ties_opt"]  = data["ties_opt"]
        results.append(summary)
    return results


def fig_tie_comparison(results):
    """Boxplot comparing TIE distributions across 3 regimens."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    n = len(results)

    # Panel 1: Mean TIE per patient
    ax = axes[0]
    means_none = [r["no_treatment"]["mean"] for r in results]
    means_soc  = [r["soc"]["mean"] for r in results]
    means_opt  = [r["optimized"]["mean"] for r in results]

    positions = [1, 2, 3]
    bp = ax.boxplot(
        [means_none, means_soc, means_opt],
        positions=positions,
        widths=0.6,
        patch_artist=True,
        labels=["No Treatment", "SOC\n(10/wk)", "Optimized"],
    )
    colors_box = ["#E74C3C", "#3498DB", "#2ECC71"]
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_ylabel("Mean TIE (days)", fontsize=12)
    ax.set_title(f"Mean TIE by Regimen ({n} patients)", fontsize=13, fontweight="bold")
    ax.axhline(T_MAX, color="gray", ls=":", lw=1, label=f"No escape ({T_MAX}d)")
    ax.legend(fontsize=9)

    # Panel 2: CVaR₁₀ comparison
    ax2 = axes[1]
    cvar_none = [r["no_treatment"]["cvar_10"] for r in results]
    cvar_soc  = [r["soc"]["cvar_10"] for r in results]
    cvar_opt  = [r["optimized"]["cvar_10"] for r in results]

    bp2 = ax2.boxplot(
        [cvar_none, cvar_soc, cvar_opt],
        positions=positions,
        widths=0.6,
        patch_artist=True,
        labels=["No Treatment", "SOC\n(10/wk)", "Optimized"],
    )
    for patch, color in zip(bp2["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.set_ylabel("CVaR₁₀ TIE (days) — worst 10%", fontsize=12)
    ax2.set_title(f"Risk-Aware TIE (worst 10%) by Regimen", fontsize=13, fontweight="bold")
    ax2.axhline(T_MAX, color="gray", ls=":", lw=1, label=f"No escape ({T_MAX}d)")
    ax2.legend(fontsize=9)

    plt.suptitle("Phase 3: Treatment Optimization Results", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_tie_comparison.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def fig_dose_heatmap(results):
    """Heatmap of optimal dose schedules sorted by patient risk."""
    fig, ax = plt.subplots(figsize=(10, 8))

    n = len(results)
    doses = np.array([r["optimal_dose"] for r in results])

    # Sort by no-treatment TIE (ascending = most aggressive tumor first)
    sort_idx = np.argsort([r["no_treatment"]["mean"] for r in results])
    doses_sorted = doses[sort_idx]

    im = ax.imshow(doses_sorted, aspect="auto", cmap="YlOrRd",
                   vmin=0, vmax=10, interpolation="nearest")
    ax.set_xlabel("Week", fontsize=12)
    ax.set_ylabel("Patient (sorted by tumor aggressiveness →)", fontsize=12)
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"Wk {k+1}" for k in range(6)])
    ax.set_title(f"Optimal Dose Schedules ({n} patients)\nSorted by no-treatment TIE (most aggressive at top)",
                 fontsize=13, fontweight="bold")

    cbar = plt.colorbar(im, ax=ax, label="R848 dose (µg/mL)")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_dose_heatmap.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def fig_improvement_scatter(results):
    """Scatter: Δ TIE (opt - SOC) vs SOC TIE, colored by dose savings."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    soc_means = np.array([r["soc"]["mean"] for r in results])
    opt_means = np.array([r["optimized"]["mean"] for r in results])
    delta_tie = opt_means - soc_means
    total_doses = np.array([r["total_dose"] for r in results])
    dose_savings = 60.0 - total_doses

    # Panel 1: Δ TIE vs SOC baseline
    ax = axes[0]
    sc = ax.scatter(soc_means, delta_tie, c=total_doses, cmap="RdYlGn_r",
                    vmin=30, vmax=60, s=50, alpha=0.8, edgecolors="black", lw=0.5)
    ax.axhline(0, color="black", lw=1, ls="--", alpha=0.5)
    ax.set_xlabel("SOC mean TIE (days)", fontsize=12)
    ax.set_ylabel("Δ TIE: Optimized − SOC (days)", fontsize=12)
    ax.set_title("TIE Improvement vs Baseline Risk", fontsize=13, fontweight="bold")
    cbar = plt.colorbar(sc, ax=ax, label="Total dose (µg/mL)")

    # Annotate
    n_improved = np.sum(delta_tie > 0.5)
    n_same = np.sum(np.abs(delta_tie) <= 0.5)
    n_worse = np.sum(delta_tie < -0.5)
    ax.text(0.05, 0.95, f"Improved: {n_improved}\nSame: {n_same}\nWorse: {n_worse}",
            transform=ax.transAxes, fontsize=10, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    # Panel 2: Dose savings histogram
    ax2 = axes[1]
    ax2.hist(total_doses, bins=20, color="#8E44AD", edgecolor="white", alpha=0.8)
    ax2.axvline(60, color="red", lw=2, ls="--", label="SOC budget (60 µg/mL)")
    ax2.axvline(np.mean(total_doses), color="blue", lw=2, ls="--",
                label=f"Opt mean: {np.mean(total_doses):.1f} µg/mL")
    ax2.set_xlabel("Total optimized dose (µg/mL)", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Dose Budget Usage", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)

    plt.suptitle("Phase 3: Optimization vs Standard of Care", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_improvement_scatter.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def print_summary(results):
    """Print aggregate optimization summary."""
    n = len(results)
    print(f"\n{'='*70}")
    print(f"  PHASE 3 OPTIMIZATION SUMMARY — {n} patients")
    print(f"{'='*70}")

    for label, key in [("No Treatment", "no_treatment"), ("SOC", "soc"), ("Optimized", "optimized")]:
        means = [r[key]["mean"] for r in results]
        cvars = [r[key]["cvar_10"] for r in results]
        fracs = [r[key]["frac_no_escape"] for r in results]
        print(f"\n  {label}:")
        print(f"    Mean TIE:       {np.mean(means):.1f} ± {np.std(means):.1f} days")
        print(f"    CVaR₁₀ TIE:     {np.mean(cvars):.1f} ± {np.std(cvars):.1f} days")
        print(f"    No-escape frac: {np.mean(fracs):.1%}")

    # Improvements
    delta_means = [r["optimized"]["mean"] - r["soc"]["mean"] for r in results]
    delta_cvars = [r["optimized"]["cvar_10"] - r["soc"]["cvar_10"] for r in results]
    total_doses = [r["total_dose"] for r in results]

    print(f"\n  Optimization improvement (vs SOC):")
    print(f"    Δ Mean TIE:  {np.mean(delta_means):+.1f} ± {np.std(delta_means):.1f} days")
    print(f"    Δ CVaR₁₀:   {np.mean(delta_cvars):+.1f} ± {np.std(delta_cvars):.1f} days")
    print(f"    Mean dose:   {np.mean(total_doses):.1f} / 60.0 µg/mL "
          f"({100*(60-np.mean(total_doses))/60:.0f}% savings)")
    print(f"{'='*70}")


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = load_all_results()
    print(f"Loaded {len(results)} patient results")

    print_summary(results)
    fig_tie_comparison(results)
    fig_dose_heatmap(results)
    fig_improvement_scatter(results)

    print(f"\nAll figures saved to: {FIG_DIR}")
