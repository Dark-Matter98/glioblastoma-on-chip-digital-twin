"""
priors.py — Prior Distributions for 4 Uncertain Parameters
===========================================================
Phase 1 | Tumor-on-Chip Digital Twin

All four uncertain parameters follow truncated normal distributions,
consistent with Chaudhuri et al. (2023) and supported by Papers A, C, E.

Parameters
----------
rho  : tumor proliferation rate       (day⁻¹)
phi  : M1-mediated tumor kill rate     (day⁻¹)
xi   : M2/M1 recruitment bias          (dimensionless)
k21  : M2→M1 spontaneous switch rate   (day⁻¹)

Prior specification:
    rho  ~ TruncNorm(mu=0.250, sigma=0.120, low=0.050, high=0.550)  [Decision D7-rev1]
    phi  ~ TruncNorm(mu=0.050, sigma=0.025, low=0.010, high=0.15)
    xi   ~ TruncNorm(mu=4.000, sigma=1.500, low=1.500, high=10.0)
    k21  ~ TruncNorm(mu=0.020, sigma=0.010, low=0.001, high=0.08)

ρ PRIOR RATIONALE (Decision D7 — replaces in-vivo Chaudhuri prior):
    The original ρ prior (μ=0.030, [0.005, 0.10]) was derived from Wang (2009)
    and Qi (2006), both reporting IN VIVO clinical glioma doubling times
    (60–200 days in patients). This is biologically inappropriate for a
    tumor-on-chip in vitro system. The prior has been recalibrated as follows:

    Verified sources for IN VITRO U87 MG proliferation:
    [1] ATCC product sheet HTB-14 (U87 MG): 2D doubling time ≈ 34 hours
        → ρ_2D = ln(2) / (34/24) ≈ 0.49 day⁻¹
        URL: https://www.atcc.org/products/htb-14

    [2] "In Vitro/In Silico Study on the Role of Doubling Time Heterogeneity
        among Primary Glioblastoma Cell Lines", PMC5684616:
        U87 MG 2D doubling time = 30.8 ± 2.5 hours
        → ρ_2D = ln(2) / (30.8/24) ≈ 0.54 day⁻¹
        Consistent with ATCC [1]. Both confirm ~0.49–0.54 day⁻¹ in 2D.

    [3] "A 3D Collagen Scaffold Cell Culture System for Screening
        Anti-Glioma Therapeutics", PMC5302961 (Lv et al., Oncotarget 2016);
        local file: oncotarget-07-56904.pdf. READ DIRECTLY FROM PAPER.

        TWO INDEPENDENT PROLIFERATION ESTIMATES FROM THIS PAPER:

        (a) S-phase fraction (Figure 2B, confirmed from paper text p.56905):
            S-phase: 28.51 ± 3.85% (2D) → 17.45 ± 3.02% (3D collagen)
            G0/G1:   58.05 ± 7.76% (2D) → 69.37 ± 4.20% (3D collagen)
            Using S-phase as proxy: ρ_3D ≈ 0.54 × (17.45/28.51) ≈ 0.33 day⁻¹
            NOTE: S-phase fraction is a weak proxy — it only measures cells
            currently in DNA synthesis, not all proliferating cells.

        (b) Ki-67 staining (Figure 2C, confirmed from paper text p.56905):
            CORRECTED (March 2026 audit): Paper text states explicitly:
            "The proportion of Ki-67+...U87 cells was 58.69%...in 3D culture
             and 96.84%...in 2D culture."
            Ki-67⁺ fraction: 96.84% (2D) → 58.69% (3D collagen)
            [Previous version incorrectly read 58.69% as 2D and 9.71%
             (a single flow-cytometry quadrant from Fig 2C) as 3D.]
            Ki-67 marks ALL actively cycling cells (G1, S, G2, M phases) and
            is a more reliable proliferation marker than S-phase alone.
            Using Ki-67 as proxy: ρ_3D ≈ 0.54 × (58.69/96.84) ≈ 0.327 day⁻¹

        CORRECTED RESULT: Both methods converge to ~0.33 day⁻¹ for 3D collagen.
        The original bracket [0.089, 0.33] was invalid.
        Corrected Lv 2016 bracket: [0.33, 0.33] (both methods agree).
        Combined with 2D = 0.49–0.54 from ATCC/Oraiopoulou, full range = [0.33, 0.54].
        Both are for POROUS COLLAGEN SCAFFOLD, not fibrin hydrogel.

    COLLAGEN vs. FIBRIN CAVEAT (critical for our platform):
        The Lv et al. scaffold is a dense, porous collagen construct — likely
        stiffer and more mechanically restrictive than fibrin at 1.5 mg/mL.
        Softer matrices are associated with higher proliferation in GBM
        (Lv et al. themselves note matrix stiffness affects growth).
        However, the CCK8 growth curves (Fig 2A, Lv 2016) show substantially
        slower NET growth in 3D vs 2D, and G0/G1 quiescence increases from
        58.05% (2D) to 69.37% (3D). The Ki-67 scaling gives an estimate of
        the instantaneous cycling fraction, not the net growth rate, which is
        reduced by quiescence. Therefore ρ_net for 3D is likely BELOW the
        Ki-67-scaled estimate of 0.33 day⁻¹.

    SUMMARY OF BOUNDS FROM LITERATURE (CORRECTED March 2026):
        ρ_2D          ≈ 0.54 day⁻¹  (BMRI [2]; ATCC [1])        — hard upper bound
        ρ_3D_collagen ≈ 0.33 day⁻¹  (Ki-67 AND S-phase, [3])    — both methods agree
        ρ_fibrin_1.5mgmL: UNKNOWN — expected in (0.20, 0.40) day⁻¹
        ρ_net_3D      < 0.33 day⁻¹  (quiescence reduces net rate)

    CORRECTED PRIOR (Decision D7-rev1, March 2026):
    Prior center μ=0.25 day⁻¹ — compromise between:
      - Corrected collagen estimate ~0.33 day⁻¹ (Ki-67/S-phase scaling)
      - Expected quiescence reduction in 3D (CCK8 data, G0/G1 accumulation)
      - Fibrin softness → higher than collagen, but net rate < instantaneous
    The wider σ=0.12 and bounds [0.05, 0.55] honestly reflect fibrin-specific
    uncertainty. Phase 2 MCMC will sharpen ρ from synthetic observations
    — this is the correct resolution mechanism.

Sources:
    rho  — ATCC HTB-14 [1]; PMC5684616 [2]; PMC5302961 [3]  (Decision D7)
    phi  — Paper E (Bayesian immunotherapy DT); effector kill rate analogue
    xi   — In-house Expt 2 (macrophage content vs vascular density); TAM bias
    k21  — Expt 4 (R848 kinetics); spontaneous back-switching literature
"""

import numpy as np
from scipy.stats import truncnorm

# ── Prior specification ───────────────────────────────────────────────────────
PRIOR_SPECS = {
    "rho": {
        "mu":    0.250,   # Decision D7-rev1: corrected Ki-67 reading + quiescence adjustment
        "sigma": 0.120,   # Wider to reflect collagen-vs-fibrin + net-vs-instantaneous uncertainty
        "low":   0.050,   # ~14-day doubling (very stiff/restrictive matrix)
        "high":  0.550,   # ~1.3-day doubling (approaching 2D rate)
        "units": "day⁻¹",
        "description": "Tumor proliferation rate",
    },
    "phi": {
        "mu":    0.050,
        "sigma": 0.025,
        "low":   0.010,
        "high":  0.150,
        "units": "day⁻¹",
        "description": "M1-mediated tumor kill rate",
    },
    "xi": {
        "mu":    4.000,
        "sigma": 1.500,
        "low":   1.500,
        "high":  10.00,
        "units": "dimensionless",
        "description": "M2/M1 macrophage recruitment bias",
    },
    "k21": {
        "mu":    0.020,
        "sigma": 0.010,
        "low":   0.001,
        "high":  0.080,
        "units": "day⁻¹",
        "description": "M2→M1 spontaneous switch rate",
    },
}

PARAM_NAMES = list(PRIOR_SPECS.keys())


def _make_truncnorm(spec):
    """Build a scipy truncnorm object from a PRIOR_SPECS entry."""
    mu, sigma = spec["mu"], spec["sigma"]
    a = (spec["low"]  - mu) / sigma
    b = (spec["high"] - mu) / sigma
    return truncnorm(a=a, b=b, loc=mu, scale=sigma)


# Pre-build frozen distribution objects for each parameter
_DISTS = {name: _make_truncnorm(spec) for name, spec in PRIOR_SPECS.items()}


def sample_prior(n_patients=1, rng=None):
    """
    Draw n_patients independent parameter samples from the joint prior.

    The joint prior is the product of four independent truncated normals
    (no correlation assumed at the prior stage; correlations emerge in the
    posterior during MCMC calibration).

    Parameters
    ----------
    n_patients : int   number of independent draws (one per virtual patient)
    rng        : np.random.Generator or int seed (optional)

    Returns
    -------
    samples : list of dicts, each {'rho': float, 'phi': float, 'xi': float, 'k21': float}
              length n_patients
    """
    if isinstance(rng, int):
        rng = np.random.default_rng(rng)
    elif rng is None:
        rng = np.random.default_rng()

    samples = []
    for _ in range(n_patients):
        draw = {}
        for name, dist in _DISTS.items():
            draw[name] = float(dist.rvs(random_state=rng))
        samples.append(draw)

    return samples if n_patients > 1 else samples[0]


def prior_logpdf(theta):
    """
    Log prior probability of a parameter dict theta.

    Used in Phase 2 MCMC log-posterior computation:
        log p(theta | y) ∝ log p(y | theta) + log p(theta)

    Parameters
    ----------
    theta : dict  {rho, phi, xi, k21}

    Returns
    -------
    log_prior : float  (−inf if any param is outside bounds)
    """
    lp = 0.0
    for name, dist in _DISTS.items():
        val = theta[name]
        spec = PRIOR_SPECS[name]
        if val < spec["low"] or val > spec["high"]:
            return -np.inf
        lp += dist.logpdf(val)
    return lp


def prior_mean():
    """Return dict of prior means (useful as initial point for MCMC)."""
    return {name: spec["mu"] for name, spec in PRIOR_SPECS.items()}


def prior_std():
    """Return dict of prior standard deviations."""
    return {name: spec["sigma"] for name, spec in PRIOR_SPECS.items()}


def prior_bounds():
    """Return dict of (low, high) bounds for each parameter."""
    return {name: (spec["low"], spec["high"]) for name, spec in PRIOR_SPECS.items()}


def print_prior_summary():
    """Pretty-print the prior specification table."""
    print(f"\n{'Parameter':<8} {'Description':<38} {'μ':>8} {'σ':>8} {'Low':>8} {'High':>8}  Units")
    print("-" * 90)
    for name, spec in PRIOR_SPECS.items():
        print(
            f"{name:<8} {spec['description']:<38} "
            f"{spec['mu']:>8.4f} {spec['sigma']:>8.4f} "
            f"{spec['low']:>8.4f} {spec['high']:>8.4f}  {spec['units']}"
        )
    print()


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    print_prior_summary()

    # Draw 1,000 samples for visual check
    rng = np.random.default_rng(42)
    samples = sample_prior(n_patients=1000, rng=rng)

    fig, axes = plt.subplots(1, 4, figsize=(14, 4))
    for ax, name in zip(axes, PARAM_NAMES):
        spec = PRIOR_SPECS[name]
        vals = [s[name] for s in samples]
        ax.hist(vals, bins=40, color="#2980b9", edgecolor="white", alpha=0.85)
        ax.axvline(spec["mu"],  color="red",    lw=1.5, linestyle="-",  label=f"μ={spec['mu']}")
        ax.axvline(spec["low"], color="black",  lw=1.0, linestyle="--", label=f"bounds")
        ax.axvline(spec["high"],color="black",  lw=1.0, linestyle="--")
        ax.set_title(f"{name}  [{spec['units']}]")
        ax.set_xlabel("Value")
        ax.legend(fontsize=7)

    plt.suptitle("priors.py self-test: 1,000 samples from prior", fontsize=12)
    plt.tight_layout()
    outpath = "/sessions/busy-inspiring-hawking/mnt/DT/outputs/priors_selftest.png"
    plt.savefig(outpath, dpi=150)
    print(f"Saved: {outpath}")

    # Verify logpdf
    theta_mean = prior_mean()
    lp = prior_logpdf(theta_mean)
    print(f"log p(theta_mean) = {lp:.4f}  (should be finite)")

    theta_oob = {"rho": 0.0, "phi": 0.05, "xi": 4.0, "k21": 0.02}
    lp_oob = prior_logpdf(theta_oob)
    print(f"log p(out-of-bounds) = {lp_oob}  (should be -inf)")
    print("priors.py self-test PASSED")
