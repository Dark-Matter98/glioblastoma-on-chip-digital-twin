"""
phase2_figures.py — Generate Phase 2 diagnostic figures
========================================================
Reads per-patient MCMC results and produces:
  1. Prior vs Posterior panels (4 params × prior hist + posterior hist)
  2. Recovery plot: θ_true vs posterior mean with 90% HDI error bars
  3. Summary table printed to console
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# Local
from priors import PRIOR_SPECS, PARAM_NAMES, sample_prior
from synthetic_patients import load_cohort

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE2_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase2")
FIG_DIR = os.path.join(PHASE2_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

# ── Load results ──────────────────────────────────────────────────────────────
def load_all_results():
    """Load all patient .npz results from Phase 2 output directory."""
    files = sorted([f for f in os.listdir(PHASE2_DIR) if f.startswith("patient_") and f.endswith(".npz")])
    results = []
    for f in files:
        path = os.path.join(PHASE2_DIR, f)
        data = np.load(path, allow_pickle=True)
        pid = int(f.split("_")[1].split(".")[0])
        diag = json.loads(str(data["diagnostics"]))
        val = json.loads(str(data["validation"]))
        posterior = {name: data[f"post_{name}"] for name in PARAM_NAMES}
        results.append({
            "patient_id": pid,
            "posterior": posterior,
            "diagnostics": diag,
            "validation": val,
        })
    return results

# ── Figure 1: Prior vs Posterior (aggregated) ─────────────────────────────────
def fig_prior_vs_posterior(results):
    """4-panel figure: prior histogram + aggregated posterior for each parameter."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    # Generate prior samples for comparison
    rng = np.random.default_rng(999)
    prior_samples = sample_prior(n_patients=10000, rng=rng)

    colors = {"rho": "#C0392B", "phi": "#2980B9", "xi": "#27AE60", "k21": "#8E44AD"}
    labels = {"rho": r"$\rho$ (proliferation rate, day$^{-1}$)",
              "phi": r"$\phi$ (M1 kill rate, day$^{-1}$)",
              "xi": r"$\xi$ (M2/M1 recruitment bias)",
              "k21": r"$k_{21}$ (M2→M1 switch, day$^{-1}$)"}

    for ax, name in zip(axes, PARAM_NAMES):
        spec = PRIOR_SPECS[name]
        color = colors[name]

        # Prior histogram
        prior_vals = np.array([s[name] for s in prior_samples])
        ax.hist(prior_vals, bins=60, density=True, alpha=0.3, color="gray",
                label="Prior (10,000 samples)", edgecolor="none")

        # Aggregated posterior (pool all patients)
        all_post = np.concatenate([r["posterior"][name] for r in results])
        ax.hist(all_post, bins=60, density=True, alpha=0.6, color=color,
                label=f"Posterior (pooled, {len(results)} patients)", edgecolor="none")

        # True values as ticks
        for r in results:
            true_val = r["validation"][name]["theta_true"]
            ax.axvline(true_val, color="black", alpha=0.15, lw=0.8)

        # Prior mean
        ax.axvline(spec["mu"], color="gray", lw=2, ls="--", label=f"Prior μ={spec['mu']}")

        ax.set_xlabel(labels[name], fontsize=11)
        ax.set_ylabel("Density", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(f"{name}", fontsize=13, fontweight="bold")

    fig.suptitle("Phase 2: Prior vs Posterior Distributions (Pooled)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_prior_vs_posterior.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()

# ── Figure 2: Recovery plot (θ_true vs posterior mean) ────────────────────────
def fig_recovery_plot(results):
    """4-panel scatter: posterior mean ± 90% HDI vs θ_true for each parameter."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    axes = axes.flatten()

    colors = {"rho": "#C0392B", "phi": "#2980B9", "xi": "#27AE60", "k21": "#8E44AD"}
    labels = {"rho": r"$\rho$ (day$^{-1}$)", "phi": r"$\phi$ (day$^{-1}$)",
              "xi": r"$\xi$", "k21": r"$k_{21}$ (day$^{-1}$)"}

    for ax, name in zip(axes, PARAM_NAMES):
        true_vals = [r["validation"][name]["theta_true"] for r in results]
        post_means = [r["diagnostics"][name]["mean"] for r in results]
        hdi_lows = [r["diagnostics"][name]["hdi_5%"] for r in results]
        hdi_highs = [r["diagnostics"][name]["hdi_95%"] for r in results]
        covered = [r["validation"][name]["in_90_hdi"] for r in results]

        true_vals = np.array(true_vals)
        post_means = np.array(post_means)
        hdi_lows = np.array(hdi_lows)
        hdi_highs = np.array(hdi_highs)

        # Error bars
        yerr_low = post_means - hdi_lows
        yerr_high = hdi_highs - post_means

        for i in range(len(results)):
            c = colors[name] if covered[i] else "red"
            marker = "o" if covered[i] else "x"
            ax.errorbar(true_vals[i], post_means[i],
                       yerr=[[yerr_low[i]], [yerr_high[i]]],
                       fmt=marker, color=c, markersize=7, capsize=3, lw=1.5,
                       alpha=0.8)

        # Diagonal (perfect recovery)
        lims = [min(true_vals.min(), post_means.min()) * 0.8,
                max(true_vals.max(), post_means.max()) * 1.2]
        ax.plot(lims, lims, "k--", lw=1, alpha=0.5, label="Perfect recovery")

        # Coverage stat
        cov = sum(covered) / len(covered) * 100
        ax.text(0.05, 0.92, f"90% HDI coverage: {cov:.0f}%",
               transform=ax.transAxes, fontsize=10,
               bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

        ax.set_xlabel(f"True {labels[name]}", fontsize=11)
        ax.set_ylabel(f"Posterior mean {labels[name]}", fontsize=11)
        ax.set_title(f"{name}", fontsize=13, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle(f"Phase 2: Parameter Recovery ({len(results)} patients)\n"
                 f"Points on diagonal = perfect recovery; Red X = true value outside 90% HDI",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_recovery_plot.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()

# ── Figure 3: Shrinkage plot ─────────────────────────────────────────────────
def fig_shrinkage(results):
    """Bar chart: posterior σ / prior σ for each parameter (mean across patients)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    colors = {"rho": "#C0392B", "phi": "#2980B9", "xi": "#27AE60", "k21": "#8E44AD"}

    means = []
    stds = []
    for name in PARAM_NAMES:
        shrinks = [r["validation"][name]["shrinkage"] for r in results]
        means.append(np.mean(shrinks))
        stds.append(np.std(shrinks))

    x = np.arange(len(PARAM_NAMES))
    bars = ax.bar(x, means, yerr=stds, capsize=5,
                  color=[colors[n] for n in PARAM_NAMES], alpha=0.8, edgecolor="black")

    ax.axhline(1.0, color="red", lw=2, ls="--", label="No learning (shrinkage=1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([r"$\rho$", r"$\phi$", r"$\xi$", r"$k_{21}$"], fontsize=13)
    ax.set_ylabel("Shrinkage (posterior σ / prior σ)", fontsize=12)
    ax.set_title(f"Phase 2: Prior-to-Posterior Shrinkage ({len(results)} patients)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.2)

    # Annotate values
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.03, f"{m:.2f}", ha="center", fontsize=11, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_shrinkage.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()

# ── Summary table ────────────────────────────────────────────────────────────
def print_summary(results):
    """Print aggregate calibration metrics."""
    print(f"\n{'='*70}")
    print(f"  PHASE 2 CALIBRATION SUMMARY — {len(results)} patients")
    print(f"{'='*70}")

    print(f"\n{'Param':>6} {'Coverage':>10} {'Shrinkage':>10} {'|RelBias|':>10} {'MaxR-hat':>10}")
    print("-" * 50)
    for name in PARAM_NAMES:
        cov = sum(r["validation"][name]["in_90_hdi"] for r in results) / len(results)
        shrink = np.mean([r["validation"][name]["shrinkage"] for r in results])
        bias = np.mean([abs(r["validation"][name]["rel_bias"]) for r in results])
        rhat = max(r["diagnostics"][name]["r_hat"] for r in results)
        status = "PASS" if rhat < 1.05 else "FAIL"
        print(f"{name:>6} {cov:>9.0%} {shrink:>10.3f} {bias:>10.3f} {rhat:>9.4f} {status}")

    print()

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = load_all_results()
    print(f"Loaded {len(results)} patient results")

    print_summary(results)
    fig_prior_vs_posterior(results)
    fig_recovery_plot(results)
    fig_shrinkage(results)

    print(f"\nAll figures saved to: {FIG_DIR}")
