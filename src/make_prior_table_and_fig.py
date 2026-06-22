"""
make_prior_table_and_fig.py
===========================
Generates Chaudhuri-style Table 2 (prior distributions) and
Fig 3 prior panels (prior histograms) for the 4 uncertain parameters.

Chaudhuri Table 2 format:
    Parameter | Distribution | Mean | SD | Range | Biological meaning | Source

Our 4 uncertain params: rho, phi, xi, k21

Fig 3 prior panels: histogram of 10,000 prior samples + theoretical PDF overlay,
one panel per parameter.  Posterior panels will be added in Phase 2.
"""

import os, sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import truncnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from priors import PRIOR_SPECS, _make_truncnorm, PARAM_NAMES

OUTPUT_DIR = "/sessions/busy-inspiring-hawking/mnt/DT/outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Biological descriptions for table ────────────────────────────────────────
TABLE_META = {
    "rho": {
        "symbol":    r"$\rho$",
        "name":      "Tumor proliferation rate",
        "dist":      "Truncated Normal",
        "source":    "ATCC HTB-14; Oraiopoulou et al. 2017\n(PMC5684616); Lv et al. 2016\n(PMC5302961) [Decision D7]",
        "bio":       "Intrinsic U87 growth rate in fibrin 1.5 mg/mL;\n"
                     "2D: 0.54 day⁻¹; 3D collagen Ki-67 estimate: 0.089 day⁻¹;\n"
                     "fibrin (softer) expected higher → μ=0.20 (center of bracket)",
    },
    "phi": {
        "symbol":    r"$\varphi$",
        "name":      "M1-mediated tumor kill rate",
        "dist":      "Truncated Normal",
        "source":    "Paper E (Bayesian Immunotherapy DT)\neffector kill rate analogue",
        "bio":       "Rate at which M1 macrophages eliminate tumor cells\n"
                     "via cytotoxic mechanisms (TNF-α, ROS, phagocytosis)",
    },
    "xi": {
        "symbol":    r"$\xi$",
        "name":      "M2/M1 recruitment bias",
        "dist":      "Truncated Normal",
        "source":    "In-house Expt 2 (macrophage content\nvs vascular density); Shu et al. 2020",
        "bio":       "Ratio of M2 to M1 macrophage recruitment by tumor;\n"
                     "ξ>1 reflects pro-tumor TME bias (M2 dominance)\n"
                     "confirmed by vascular density data (Expt 2)",
    },
    "k21": {
        "symbol":    r"$k_{21}$",
        "name":      "M2→M1 spontaneous switch rate",
        "dist":      "Truncated Normal",
        "source":    "In-house Expt 4 (R848 repolarization\nkinetics); literature",
        "bio":       "Spontaneous M2→M1 back-switching rate (without drug);\n"
                     "distinct from drug-driven η·u(t) repolarization",
    },
}

# ══════════════════════════════════════════════════════════════════════════════
# TABLE 2  (printed to console + saved as text)
# ══════════════════════════════════════════════════════════════════════════════
def make_table2():
    lines = []
    lines.append("Table 2: Prior Distributions for Uncertain Parameters")
    lines.append("=" * 90)
    header = f"{'Param':<6} {'Name':<30} {'Dist':<20} {'μ':>7} {'σ':>7} {'Low':>7} {'High':>7}  Units"
    lines.append(header)
    lines.append("-" * 90)
    for name in PARAM_NAMES:
        s = PRIOR_SPECS[name]
        m = TABLE_META[name]
        lines.append(
            f"{m['symbol']:<6} {m['name']:<30} {m['dist']:<20} "
            f"{s['mu']:>7.4f} {s['sigma']:>7.4f} {s['low']:>7.4f} {s['high']:>7.4f}  {s['units']}"
        )
    lines.append("=" * 90)
    lines.append("")
    lines.append("Sources and biological rationale:")
    lines.append("-" * 90)
    for name in PARAM_NAMES:
        m = TABLE_META[name]
        lines.append(f"  {m['symbol']} ({name}):  {m['bio']}")
        lines.append(f"       Source: {m['source']}")
        lines.append("")

    table_str = "\n".join(lines)
    print(table_str)

    path = os.path.join(OUTPUT_DIR, "table2_prior_distributions.txt")
    with open(path, "w") as f:
        f.write(table_str)
    print(f"\nSaved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# FIG 3 PRIOR PANELS
# ══════════════════════════════════════════════════════════════════════════════
DISPLAY_NAMES = {
    "rho":  (r"$\rho$ — Tumor proliferation rate  (day$^{-1}$)",    "#c0392b"),
    "phi":  (r"$\varphi$ — M1 tumor kill rate  (day$^{-1}$)",        "#2980b9"),
    "xi":   (r"$\xi$ — M2/M1 recruitment bias  (dimensionless)",     "#e67e22"),
    "k21":  (r"$k_{21}$ — M2→M1 switch rate  (day$^{-1}$)",          "#8e44ad"),
}

def make_fig3_prior_panels():
    rng = np.random.default_rng(42)
    N_SAMPLES = 10_000

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    fig.patch.set_facecolor("white")

    for ax, name in zip(axes, PARAM_NAMES):
        spec   = PRIOR_SPECS[name]
        dist   = _make_truncnorm(spec)
        label, color = DISPLAY_NAMES[name]

        # Sample
        samples = dist.rvs(size=N_SAMPLES, random_state=rng)

        # Histogram (density=True so PDF overlay matches scale)
        ax.hist(samples, bins=50, density=True,
                color=color, alpha=0.55, edgecolor="white", lw=0.4,
                label="Prior samples (n=10,000)")

        # Theoretical PDF
        x = np.linspace(spec["low"], spec["high"], 500)
        ax.plot(x, dist.pdf(x), color=color, lw=2.5, label="Truncated Normal PDF")

        # Mean ± 1σ lines
        mu, sigma = spec["mu"], spec["sigma"]
        ax.axvline(mu,           color="black", lw=1.8, linestyle="-",
                   label=f"μ = {mu:.4f}")
        ax.axvline(mu - sigma,   color="black", lw=1.0, linestyle="--", alpha=0.6,
                   label=f"μ±σ = [{mu-sigma:.4f}, {mu+sigma:.4f}]")
        ax.axvline(mu + sigma,   color="black", lw=1.0, linestyle="--", alpha=0.6)

        # Bounds
        ax.axvline(spec["low"],  color="gray",  lw=0.8, linestyle=":",  alpha=0.7)
        ax.axvline(spec["high"], color="gray",  lw=0.8, linestyle=":",  alpha=0.7,
                   label=f"Bounds [{spec['low']}, {spec['high']}]")

        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("Probability density" if name == "rho" else "", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"Prior: {name}", fontsize=10, fontweight="bold")

        # Annotation box
        stats_str = (f"μ = {mu:.4f}\n"
                     f"σ = {sigma:.4f}\n"
                     f"[{spec['low']:.3f}, {spec['high']:.3f}]")
        ax.text(0.03, 0.97, stats_str, transform=ax.transAxes,
                fontsize=7.5, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                          edgecolor=color, alpha=0.85))

    fig.suptitle(
        "Fig 3 (Phase 1): Prior Distributions — 4 Uncertain Parameters\n"
        "Posterior panels will be added after Phase 2 Bayesian calibration",
        fontsize=11, fontweight="bold", y=1.02
    )
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "fig3_prior_panels.png")
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating Table 2 and Fig 3 prior panels...\n")
    t2_path  = make_table2()
    f3_path  = make_fig3_prior_panels()
    print("\nDone.")
    print(f"  Table 2: {t2_path}")
    print(f"  Fig 3:   {f3_path}")
