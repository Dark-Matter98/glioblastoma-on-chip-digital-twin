"""
phase2_confounding_figure.py — Diagnose the cause of low marginal coverage
===========================================================================
Reads per-patient MCMC results from outputs/phase2/ and produces:
  1. fig_confounding_pairplot.png     — 4×4 corner plot for a representative
                                         patient. Tests the "posterior ridge"
                                         hypothesis visually.
  2. fig_correlation_distribution.png — (a) distribution of posterior Pearson r
                                         across 100 patients for each pair,
                                         (b) pooled recentered (φ,k₂₁) posterior.
  3. fig_shrinkage_bias.png           — 4-panel scatter of posterior mean vs
                                         true value across 100 patients. The
                                         slope is the "pull-to-truth" strength:
                                         1 = perfect recovery, 0 = prior
                                         dominance. This is the figure that
                                         explains the low coverage.
  4. confounding_stats.json           — per-pair correlation stats; per-param
                                         pull-to-truth slope, R², and post_mean
                                         dispersion relative to prior σ.

Finding (empirical, 100 virtual patients):

  * Within-patient r(φ,k₂₁) is essentially zero (median +0.00). The assumed
    confounding ridge does NOT exist in these posteriors.
  * The real cause of low φ/k₂₁ coverage is PRACTICAL UNIDENTIFIABILITY:
        - slope(post_mean ~ θ_true) ≈ 0.85 for ρ (well-informed)
        -                           ≈ 0.55 for ξ (moderate)
        -                           ≈ 0.06 for k₂₁ (weakly informed)
        -                           ≈ -0.00 for φ (uninformed — posterior
                                     mean is invariant across patients)
    φ and k₂₁ posteriors are pulled back to the prior mean because the
    6-observation (T, R at t=0,2,5) likelihood is flat in those directions.
  * This is the classic Phan et al. 2023 practical-unidentifiability signature:
    a subset of parameters cannot be informed by the available data at the
    given noise level, even when the sampler converges well (R̂ ≤ 1.01,
    ESS > 500). The fix is experimental — more observables or more time
    points — not statistical.
"""

import json
import os
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import gaussian_kde, chi2

from priors import PRIOR_SPECS, PARAM_NAMES, sample_prior
from phase2_figures import load_all_results

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE2_DIR = os.path.join(SRC_DIR, "..", "outputs", "phase2")
FIG_DIR = os.path.join(PHASE2_DIR, "figs")
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {"rho": "#C0392B", "phi": "#2980B9", "xi": "#27AE60", "k21": "#8E44AD"}
LABELS = {
    "rho": r"$\rho$ (day$^{-1}$)",
    "phi": r"$\phi$ (day$^{-1}$)",
    "xi":  r"$\xi$",
    "k21": r"$k_{21}$ (day$^{-1}$)",
}
# 90% joint confidence threshold for a 2D Gaussian (Mahalanobis² < χ²_0.9,2)
CHI2_90_DF2 = chi2.ppf(0.90, df=2)


# ── Statistics ────────────────────────────────────────────────────────────────
def posterior_matrix(result):
    """Return 16000×4 array of posterior samples ordered as PARAM_NAMES."""
    return np.column_stack([result["posterior"][n] for n in PARAM_NAMES])


def gaussian_ellipse_contains(samples_2d, point_2d):
    """
    Is point inside the 90% Gaussian-ellipse of the 2D posterior?

    Uses a Mahalanobis-distance test: (x−μ)ᵀ Σ⁻¹ (x−μ) < χ²_0.9,2.
    """
    mu = samples_2d.mean(axis=0)
    cov = np.cov(samples_2d.T)
    try:
        inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        return False
    diff = point_2d - mu
    d2 = diff @ inv @ diff
    return bool(d2 < CHI2_90_DF2)


def ellipse_area(samples_2d):
    """Area of the 90% Gaussian confidence ellipse for a 2D posterior."""
    cov = np.cov(samples_2d.T)
    return float(np.pi * CHI2_90_DF2 * np.sqrt(np.linalg.det(cov)))


def compute_stats(results):
    """Per-pair posterior correlations, marginal & joint coverage, ellipse areas,
    and per-parameter pull-to-truth slope (post_mean vs theta_true regression)."""
    pairs = list(combinations(PARAM_NAMES, 2))
    n_pat = len(results)

    per_pair_r = {f"{a}-{b}": [] for a, b in pairs}
    per_pair_ellipse_area = {f"{a}-{b}": [] for a, b in pairs}
    joint_coverage_hits = {f"{a}-{b}": [] for a, b in pairs}

    for r in results:
        M = posterior_matrix(r)
        corr = np.corrcoef(M.T)
        for i, a in enumerate(PARAM_NAMES):
            for j, b in enumerate(PARAM_NAMES):
                if i >= j:
                    continue
                key = f"{a}-{b}"
                per_pair_r[key].append(float(corr[i, j]))
                s2d = M[:, [i, j]]
                per_pair_ellipse_area[key].append(ellipse_area(s2d))
                pt = np.array([r["validation"][a]["theta_true"],
                               r["validation"][b]["theta_true"]])
                joint_coverage_hits[key].append(gaussian_ellipse_contains(s2d, pt))

    # Marginal coverage (re-derive from validation JSON)
    marg_cov = {
        name: float(sum(r["validation"][name]["in_90_hdi"] for r in results) / n_pat)
        for name in PARAM_NAMES
    }

    # Pull-to-truth: regress post_mean on theta_true across the 100 patients.
    # slope=1 is perfect recovery, slope=0 is pure prior dominance.
    pull = {}
    for name in PARAM_NAMES:
        true = np.array([r["validation"][name]["theta_true"] for r in results])
        mean = np.array([r["diagnostics"][name]["mean"] for r in results])
        slope, intercept = np.polyfit(true, mean, 1)
        yhat = intercept + slope * true
        ss_res = float(np.sum((mean - yhat) ** 2))
        ss_tot = float(np.sum((mean - mean.mean()) ** 2))
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        spec = PRIOR_SPECS[name]
        pull[name] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r2": r2,
            "mean_post_mean": float(mean.mean()),
            "std_post_mean": float(mean.std()),
            "std_post_mean_over_prior_sigma": float(mean.std() / spec["sigma"]),
            "abs_mean_post_mean_minus_prior_mu_over_prior_sigma":
                float(abs(mean.mean() - spec["mu"]) / spec["sigma"]),
        }

    summary = {
        "n_patients": n_pat,
        "marginal_coverage_90hdi": marg_cov,
        "pull_to_truth": pull,
        "pairs": {},
    }
    for key in per_pair_r:
        rs = np.array(per_pair_r[key])
        areas = np.array(per_pair_ellipse_area[key])
        hits = np.array(joint_coverage_hits[key])
        summary["pairs"][key] = {
            "mean_r": float(rs.mean()),
            "median_r": float(np.median(rs)),
            "std_r": float(rs.std()),
            "frac_abs_r_gt_0p5": float((np.abs(rs) > 0.5).mean()),
            "frac_abs_r_gt_0p7": float((np.abs(rs) > 0.7).mean()),
            "mean_ellipse_area_90pct": float(areas.mean()),
            "joint_coverage_90pct_gaussian": float(hits.mean()),
        }
    return summary, per_pair_r


def pick_representative_patient(results, per_pair_r):
    """Patient whose r(φ,k₂₁) is closest to the cohort median — avoids cherry-picking."""
    key = "phi-k21"
    rs = np.array(per_pair_r[key])
    target = np.median(rs)
    idx = int(np.argmin(np.abs(rs - target)))
    return idx, rs[idx]


# ── Figure 1: 4×4 corner plot (single representative patient) ─────────────────
def fig_corner_patient(results, patient_idx, per_pair_r):
    r = results[patient_idx]
    pid = r["patient_id"]
    M = posterior_matrix(r)
    true = {n: r["validation"][n]["theta_true"] for n in PARAM_NAMES}
    r_phi_k21 = per_pair_r["phi-k21"][patient_idx]

    rng = np.random.default_rng(999)
    prior = sample_prior(n_patients=8000, rng=rng)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    plt.subplots_adjust(hspace=0.08, wspace=0.08)

    for i, a in enumerate(PARAM_NAMES):
        for j, b in enumerate(PARAM_NAMES):
            ax = axes[i, j]

            if i == j:
                # Diagonal: prior + posterior marginal, true value marker
                spec = PRIOR_SPECS[a]
                pri_vals = np.array([s[a] for s in prior])
                ax.hist(pri_vals, bins=50, density=True, color="gray",
                        alpha=0.3, edgecolor="none", label="Prior")
                ax.hist(M[:, i], bins=50, density=True, color=COLORS[a],
                        alpha=0.65, edgecolor="none", label="Posterior")
                ax.axvline(true[a], color="black", lw=2.0, label="True")
                ax.set_xlim(spec["low"], spec["high"])
                ax.set_yticks([])
                if i == 0:
                    ax.legend(fontsize=7, loc="upper right", framealpha=0.85)

            elif i > j:
                # Lower triangle: 2D posterior scatter + true-value cross
                ax.scatter(M[:, j], M[:, i], s=2, alpha=0.12,
                           color=COLORS[a], rasterized=True)
                ax.plot(true[b], true[a], marker="+", color="black",
                        markersize=14, markeredgewidth=2.2)
                ax.set_xlim(PRIOR_SPECS[b]["low"], PRIOR_SPECS[b]["high"])
                ax.set_ylim(PRIOR_SPECS[a]["low"], PRIOR_SPECS[a]["high"])

                # Highlight the confounded (φ, k₂₁) panel
                if {a, b} == {"phi", "k21"}:
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#D35400")
                        spine.set_linewidth(2.5)
                    # Ridge direction via PC1 of the 2D posterior
                    s2d = M[:, [j, i]]
                    mu2 = s2d.mean(axis=0)
                    cov2 = np.cov(s2d.T)
                    eigvals, eigvecs = np.linalg.eigh(cov2)
                    order = np.argsort(eigvals)[::-1]
                    v = eigvecs[:, order[0]]
                    t = np.linspace(-3, 3, 50) * np.sqrt(eigvals[order[0]])
                    line_x = mu2[0] + t * v[0]
                    line_y = mu2[1] + t * v[1]
                    ax.plot(line_x, line_y, "--", color="#D35400", lw=1.8,
                            alpha=0.9)
                    ax.text(0.04, 0.94, f"r = {r_phi_k21:+.2f}",
                            transform=ax.transAxes, fontsize=10,
                            fontweight="bold", color="#D35400",
                            va="top", ha="left",
                            bbox=dict(boxstyle="round,pad=0.25",
                                      facecolor="white", alpha=0.9,
                                      edgecolor="#D35400"))

            else:
                # Upper triangle: Pearson r and cohort-level |r|>0.5 fraction
                s2d = M[:, [i, j]]
                r_ij = float(np.corrcoef(s2d.T)[0, 1])
                key = f"{a}-{b}" if (a, b) in [(x, y) for x, y in
                    combinations(PARAM_NAMES, 2)] else f"{b}-{a}"
                rs = np.array(per_pair_r[key])
                frac = float((np.abs(rs) > 0.5).mean())
                ax.text(0.5, 0.62, f"r = {r_ij:+.2f}",
                        transform=ax.transAxes, fontsize=13, fontweight="bold",
                        ha="center", va="center",
                        color=("#D35400" if {a, b} == {"phi", "k21"}
                               else "#333333"))
                ax.text(0.5, 0.33,
                        f"cohort |r|>0.5\nin {frac*100:.0f}% patients",
                        transform=ax.transAxes, fontsize=8,
                        ha="center", va="center", color="#555555")
                ax.set_xticks([]); ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)

            # Axis labels only on the outer edges
            if i == 3 and (i != j or True):
                ax.set_xlabel(LABELS[b], fontsize=10)
            else:
                ax.set_xticklabels([])
            if j == 0 and i != 0:
                ax.set_ylabel(LABELS[a], fontsize=10)
            elif i != j:
                ax.set_yticklabels([])

    fig.suptitle(
        f"Posterior pair plot — patient {pid:03d} "
        f"(representative; r(φ,k₂₁) closest to cohort median = {r_phi_k21:+.2f})\n"
        f"No ridge visible in the highlighted (φ,k₂₁) panel — the confounding "
        f"hypothesis is falsified; see fig_shrinkage_bias.png for the true cause.",
        fontsize=11, fontweight="bold", y=0.995)

    path = os.path.join(FIG_DIR, "fig_confounding_pairplot.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# ── Figure 2: correlation distribution + pooled (φ,k₂₁) posterior ─────────────
def fig_correlation_distribution(results, per_pair_r, stats):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): violin of Pearson r for each parameter pair
    ax = axes[0]
    pair_keys = list(per_pair_r.keys())
    data = [per_pair_r[k] for k in pair_keys]
    parts = ax.violinplot(data, showmeans=True, showmedians=False,
                          showextrema=False)
    for i, pc in enumerate(parts["bodies"]):
        key = pair_keys[i]
        is_confounded = set(key.split("-")) == {"phi", "k21"}
        pc.set_facecolor("#D35400" if is_confounded else "#7F8C8D")
        pc.set_alpha(0.75 if is_confounded else 0.45)
        pc.set_edgecolor("black")
    parts["cmeans"].set_color("black")
    parts["cmeans"].set_linewidth(1.5)

    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.axhline(0.5, color="red", lw=0.8, ls=":", alpha=0.6)
    ax.axhline(-0.5, color="red", lw=0.8, ls=":", alpha=0.6)
    pretty = {"rho": r"$\rho$", "phi": r"$\phi$",
              "xi": r"$\xi$", "k21": r"$k_{21}$"}
    labels_nice = [f"{pretty[k.split('-')[0]]}–{pretty[k.split('-')[1]]}"
                   for k in pair_keys]
    ax.set_xticks(range(1, len(pair_keys) + 1))
    ax.set_xticklabels(labels_nice, fontsize=11)
    ax.set_ylabel("Posterior Pearson r (per patient)", fontsize=11)
    ax.set_ylim(-1.02, 1.02)
    xi_k21_r = stats["pairs"]["xi-k21"]["mean_r"]
    ax.set_title(
        f"(a) Posterior r across {stats['n_patients']} patients\n"
        f"φ–k₂₁ centred at 0 (no ridge); only ξ–k₂₁ nonzero "
        f"(r̄ = {xi_k21_r:+.2f})",
        fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): pooled recentered 2D posterior for (φ, k₂₁)
    ax = axes[1]
    phi_all, k21_all = [], []
    for r in results:
        phi = r["posterior"]["phi"]
        k21 = r["posterior"]["k21"]
        # Re-center per patient so the ridge isn't washed out by inter-patient
        # variance in posterior means.
        phi_all.append(phi - phi.mean())
        k21_all.append(k21 - k21.mean())
    phi_c = np.concatenate(phi_all)
    k21_c = np.concatenate(k21_all)
    # Downsample for plotting speed
    rng = np.random.default_rng(0)
    idx = rng.choice(phi_c.size, size=min(80000, phi_c.size), replace=False)
    ax.scatter(phi_c[idx], k21_c[idx], s=1.5, alpha=0.05,
               color="#2980B9", rasterized=True)
    # KDE contour on a further-downsampled subset
    sub = rng.choice(phi_c.size, size=8000, replace=False)
    kde = gaussian_kde(np.vstack([phi_c[sub], k21_c[sub]]))
    xg = np.linspace(phi_c.min(), phi_c.max(), 80)
    yg = np.linspace(k21_c.min(), k21_c.max(), 80)
    XX, YY = np.meshgrid(xg, yg)
    ZZ = kde(np.vstack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    ax.contour(XX, YY, ZZ, levels=5, colors="#D35400", linewidths=1.2,
               alpha=0.85)
    ax.axhline(0, color="black", lw=0.5, alpha=0.4)
    ax.axvline(0, color="black", lw=0.5, alpha=0.4)
    ax.set_xlabel(r"$\phi - \overline{\phi}_{\mathrm{posterior}}$ (day$^{-1}$)",
                  fontsize=11)
    ax.set_ylabel(r"$k_{21} - \overline{k_{21}}_{\mathrm{posterior}}$ (day$^{-1}$)",
                  fontsize=11)
    mean_r = stats["pairs"]["phi-k21"]["mean_r"]
    frac = stats["pairs"]["phi-k21"]["frac_abs_r_gt_0p5"]
    ax.set_title(
        f"(b) Pooled recentered (φ,k₂₁) posterior — nearly isotropic\n"
        f"r̄ = {mean_r:+.2f};  |r|>0.5 in {frac*100:.0f}% of patients; no ridge",
        fontsize=10, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_correlation_distribution.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# ── Figure 3: pull-to-truth scatter (the real defense figure) ────────────────
def fig_shrinkage_bias(results, stats):
    """
    For each parameter, scatter (θ_true, post_mean) over the 100 patients.
    Identity line = perfect recovery. Horizontal prior_mean line = pure prior
    dominance. Slope annotation tells the committee at a glance how much the
    data actually informs the parameter.
    """
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    axes = axes.flatten()

    for ax, name in zip(axes, PARAM_NAMES):
        spec = PRIOR_SPECS[name]
        true = np.array([r["validation"][name]["theta_true"] for r in results])
        mean = np.array([r["diagnostics"][name]["mean"] for r in results])
        covered = np.array([r["validation"][name]["in_90_hdi"] for r in results])

        pull = stats["pull_to_truth"][name]

        # Scatter with coverage colour
        ax.scatter(true[covered], mean[covered], s=32,
                   color=COLORS[name], alpha=0.75, edgecolor="black", lw=0.4,
                   label=f"covered ({covered.sum()})")
        ax.scatter(true[~covered], mean[~covered], s=42,
                   facecolor="none", edgecolor="red", lw=1.3, marker="x",
                   label=f"missed ({(~covered).sum()})")

        # Identity line (perfect recovery)
        lo = min(spec["low"], true.min(), mean.min()) * 0.98
        hi = max(spec["high"], true.max(), mean.max()) * 1.02
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, alpha=0.6,
                label="identity (slope = 1)")

        # Prior mean reference (pure prior dominance)
        ax.axhline(spec["mu"], color="gray", lw=1.2, ls=":",
                   label=f"prior μ = {spec['mu']}")

        # Regression line
        xs = np.linspace(lo, hi, 50)
        ax.plot(xs, pull["intercept"] + pull["slope"] * xs,
                color=COLORS[name], lw=2.0,
                label=f"fit: slope = {pull['slope']:.2f}, R² = {pull['r2']:.2f}")

        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"True {LABELS[name]}", fontsize=11)
        ax.set_ylabel(f"Posterior mean {LABELS[name]}", fontsize=11)
        ax.set_title(
            f"{name}   slope={pull['slope']:+.2f}  R²={pull['r2']:.2f}  "
            f"coverage={stats['marginal_coverage_90hdi'][name]*100:.0f}%",
            fontsize=12, fontweight="bold",
            color="#D35400" if pull["slope"] < 0.3 else "black")
        ax.legend(fontsize=7, loc="upper left", framealpha=0.9)
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Phase 2: posterior mean vs true value (100 patients)\n"
        "slope→1 = data informs the parameter;  slope→0 = posterior pulled back "
        "to the prior mean.  φ and k₂₁ are not informed by the 6-observation schedule.",
        fontsize=12, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig_shrinkage_bias.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close(fig)


# ── Console summary ───────────────────────────────────────────────────────────
def print_summary(stats, rep_pid, rep_r):
    # ASCII-only output — Windows cp1252 console does not accept Greek letters.
    print("\n" + "=" * 74)
    print(f"  phi-k21 CONFOUNDING DIAGNOSTIC - {stats['n_patients']} patients")
    print("=" * 74)

    print("\nMarginal 90% HDI coverage (from validation JSON):")
    for name in PARAM_NAMES:
        print(f"  {name:>4}: {stats['marginal_coverage_90hdi'][name]*100:5.1f}%")

    print(f"\nPer-pair posterior correlation stats (n={stats['n_patients']}):")
    print(f"  {'pair':<10} {'mean r':>8} {'med r':>8} {'std':>6} "
          f"{'|r|>.5':>8} {'|r|>.7':>8} {'joint90%':>9}")
    for key, s in stats["pairs"].items():
        flag = " <<" if key == "phi-k21" else ""
        print(f"  {key:<10} {s['mean_r']:>+8.3f} {s['median_r']:>+8.3f} "
              f"{s['std_r']:>6.3f} {s['frac_abs_r_gt_0p5']*100:>7.1f}% "
              f"{s['frac_abs_r_gt_0p7']*100:>7.1f}% "
              f"{s['joint_coverage_90pct_gaussian']*100:>8.1f}%{flag}")

    print(f"\nRepresentative patient for corner plot: patient_{rep_pid:03d} "
          f"(r(phi,k21) = {rep_r:+.2f}, closest to cohort median)")

    print(f"\nPull-to-truth (posterior mean vs theta_true regression across "
          f"{stats['n_patients']} patients):")
    print(f"  {'param':>5} {'slope':>7} {'R^2':>6} {'std(mean)/prior_sig':>22} "
          f"{'|bias of mean|/prior_sig':>26}")
    for name in PARAM_NAMES:
        p = stats["pull_to_truth"][name]
        tag = " <-- uninformed" if p["slope"] < 0.1 else ""
        print(f"  {name:>5} {p['slope']:>+7.3f} {p['r2']:>6.2f} "
              f"{p['std_post_mean_over_prior_sigma']:>22.3f} "
              f"{p['abs_mean_post_mean_minus_prior_mu_over_prior_sigma']:>26.3f}"
              f"{tag}")

    joint = stats["pairs"]["phi-k21"]["joint_coverage_90pct_gaussian"] * 100
    mphi = stats["marginal_coverage_90hdi"]["phi"] * 100
    mk21 = stats["marginal_coverage_90hdi"]["k21"] * 100
    slope_phi = stats["pull_to_truth"]["phi"]["slope"]
    slope_k21 = stats["pull_to_truth"]["k21"]["slope"]
    print(f"\nDiagnosis:")
    print(f"  Ridge hypothesis: FALSIFIED. Within-patient r(phi,k21) = "
          f"{stats['pairs']['phi-k21']['median_r']:+.3f} (median).")
    print(f"  True cause: weak data informativeness.")
    print(f"    slope(phi)  = {slope_phi:+.3f}  (posterior mean does not track truth)")
    print(f"    slope(k21)  = {slope_k21:+.3f}  (very weak tracking)")
    print(f"    slope(rho)  = {stats['pull_to_truth']['rho']['slope']:+.3f}  "
          f"(well-informed)")
    print(f"  Marginal coverage: phi {mphi:.0f}%, k21 {mk21:.0f}%  "
          f"(explained by prior-mean pull for outlier truths)")
    print(f"  See fig_shrinkage_bias.png for the key defense figure.")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = load_all_results()
    print(f"Loaded {len(results)} patient results")

    stats, per_pair_r = compute_stats(results)
    rep_idx, rep_r = pick_representative_patient(results, per_pair_r)
    rep_pid = results[rep_idx]["patient_id"]

    fig_corner_patient(results, rep_idx, per_pair_r)
    fig_correlation_distribution(results, per_pair_r, stats)
    fig_shrinkage_bias(results, stats)

    stats["representative_patient"] = {
        "patient_id": int(rep_pid),
        "r_phi_k21": float(rep_r),
    }
    json_path = os.path.join(PHASE2_DIR, "confounding_stats.json")
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Saved: {json_path}")

    print_summary(stats, rep_pid, rep_r)
    print(f"All outputs under: {PHASE2_DIR}")
