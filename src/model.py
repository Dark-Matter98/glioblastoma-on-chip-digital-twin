"""
model.py — Tumor-on-Chip Digital Twin: 3-ODE Forward Model
===========================================================
Phase 1 | Tumor–Macrophage interaction with R848 repolarization therapy

ODE System:
    dT/dt  = ρ·T·(1 − T/K) − φ·M₁·T/(H + T)
    dM₁/dt = s·T/(Ks + T) − k₁₂·M₁ + k₂₁·M₂ − δ·M₁ + u(t)·η·M₂
    dM₂/dt = s·ξ·T/(Ks + T) + k₁₂·M₁ − k₂₁·M₂ − δ·M₂ − u(t)·η·M₂

State variables:
    T   — tumor cell count (cells)
    M1  — M1 (anti-tumor) macrophage count (cells)
    M2  — M2 (pro-tumor) macrophage count (cells)

Fixed parameters (7):
    K    = 50,000  cells          carrying capacity        (Expt 1–2 + literature)
    H    =  5,000  cells          half-saturation, tumor kill (K/10)
    s    =    500  cells/day      macrophage recruitment rate  (Expt 2 + Shu et al.)
    Ks   = 10,000  cells          half-saturation, recruitment (K/5)
    k12  =   0.10  day⁻¹         M1→M2 spontaneous switch    (Expt 4 + literature)
    δ    =   0.02  day⁻¹         macrophage death rate        (literature)
    η    =   0.28  day⁻¹·(µg/mL)⁻¹  R848 repolarization rate (Expt 4, direct)

Uncertain parameters (4 — Bayesian MCMC in Phase 2):
    ρ    ~ TruncNorm(0.25, 0.120, [0.050, 0.55])   day⁻¹   tumor proliferation
    φ    ~ TruncNorm(0.05, 0.025, [0.01,  0.15])   day⁻¹   M1-mediated tumor kill
    ξ    ~ TruncNorm(4.0,  1.5,   [1.5,   10.0])   —       M2/M1 recruitment bias
    k21  ~ TruncNorm(0.02, 0.01,  [0.001, 0.08])   day⁻¹   M2→M1 spontaneous switch

Initial conditions:
    T(0)  = 2,500  cells   (seeding protocol)
    M1(0) =   938  cells   (M_total / 2)
    M2(0) =   938  cells   (M_total / 2, TME drives M2 dominance over time)

Therapy:
    u(t) = weekly R848 dose in µg/mL, held piecewise-constant over each 7-day week
    Dose schedule: [u1, u2, u3, u4, u5, u6] for weeks 1–6
    u_max = 10 µg/mL per dose, D_max = 60 µg/mL total
    Conservation: u(t)·η·M₂ moves M2→M1, total macrophage count conserved

Quantity of Interest (Phase 3):
    TIE = Time to Immune Escape = min{t : T(t) > 0.8·K = 40,000 cells}
    If no escape: TIE = t_max = 42 days
"""

import numpy as np
from scipy.integrate import solve_ivp

# ── Fixed parameters ──────────────────────────────────────────────────────────
FIXED_PARAMS = {
    "K":   50_000,   # carrying capacity (cells)
    "H":    5_000,   # half-saturation for M1 tumor kill (cells)
    "s":      500,   # macrophage recruitment rate (cells/day)
    "Ks":  10_000,   # half-saturation for recruitment (cells)
    "k12":    0.10,  # M1→M2 spontaneous switch (day⁻¹)
    "delta":  0.02,  # macrophage death rate (day⁻¹)
    "eta":    0.28,  # R848 repolarization efficacy (day⁻¹ per µg/mL)
}

# ── Initial conditions ────────────────────────────────────────────────────────
Y0 = np.array([2_500.0, 938.0, 938.0])   # [T, M1, M2]

# ── Simulation horizon ────────────────────────────────────────────────────────
T_MAX   = 42.0    # days
T_EVAL  = np.array([0.0, 2.0, 5.0])      # observation time points (days)
T_SPAN  = (0.0, T_MAX)

# ── QoI threshold ─────────────────────────────────────────────────────────────
ESCAPE_THRESHOLD = 0.8 * FIXED_PARAMS["K"]   # 40,000 cells


def _build_dose_fn(dose_schedule, t_max=T_MAX):
    """
    Convert weekly dose vector → continuous step function u(t).

    dose_schedule : array-like of length 6, dose in µg/mL per week
                    week k spans [7k, 7(k+1)) days, k = 0, …, 5
    Returns:
        u_fn : callable, u_fn(t) → scalar dose at time t
    """
    doses = np.asarray(dose_schedule, dtype=float)
    assert len(doses) == 6, "dose_schedule must have exactly 6 entries (one per week)"

    def u_fn(t):
        week = int(t // 7)
        if 0 <= week < 6:
            return doses[week]
        return 0.0

    return u_fn


def odes(t, y, theta, fp, u_fn):
    """
    Right-hand side of the 3-ODE system.

    Parameters
    ----------
    t     : float           current time (days)
    y     : array (3,)      [T, M1, M2]
    theta : dict            uncertain params {rho, phi, xi, k21}
    fp    : dict            fixed params (use FIXED_PARAMS by default)
    u_fn  : callable        u_fn(t) → R848 dose at time t (µg/mL)

    Returns
    -------
    dydt  : array (3,)
    """
    T, M1, M2 = y

    # Clip to non-negative (prevents solver drift below zero)
    T  = max(T,  0.0)
    M1 = max(M1, 0.0)
    M2 = max(M2, 0.0)

    rho = theta["rho"]
    phi = theta["phi"]
    xi  = theta["xi"]
    k21 = theta["k21"]

    K    = fp["K"]
    H    = fp["H"]
    s    = fp["s"]
    Ks   = fp["Ks"]
    k12  = fp["k12"]
    d    = fp["delta"]
    eta  = fp["eta"]
    u    = u_fn(t)

    dT  = rho * T * (1.0 - T / K) - phi * M1 * T / (H + T)
    dM1 = s * T / (Ks + T) - k12 * M1 + k21 * M2 - d * M1 + u * eta * M2
    dM2 = s * xi * T / (Ks + T) + k12 * M1 - k21 * M2 - d * M2 - u * eta * M2

    return np.array([dT, dM1, dM2])


def solve_model(
    theta,
    dose_schedule=None,
    t_eval=None,
    t_span=None,
    y0=None,
    fp=None,
    method="RK45",
    dense_output=False,
):
    """
    Solve the 3-ODE system for given parameters and dose schedule.

    Parameters
    ----------
    theta         : dict  {rho, phi, xi, k21}
    dose_schedule : array-like (6,)  weekly R848 doses in µg/mL
                    Default: no treatment [0, 0, 0, 0, 0, 0]
    t_eval        : array  time points to record; default = T_EVAL
    t_span        : tuple  (t_start, t_end); default = T_SPAN
    y0            : array (3,); default = Y0
    fp            : dict  fixed params; default = FIXED_PARAMS
    method        : str   ODE solver ('RK45' or 'Radau' for stiff); default 'RK45'
    dense_output  : bool  return continuous solution object

    Returns
    -------
    sol : OdeResult from scipy.integrate.solve_ivp
          sol.y shape = (3, len(t_eval)) → rows are T, M1, M2
    """
    if dose_schedule is None:
        dose_schedule = np.zeros(6)
    if t_eval is None:
        t_eval = T_EVAL
    if t_span is None:
        t_span = T_SPAN
    if y0 is None:
        y0 = Y0.copy()
    if fp is None:
        fp = FIXED_PARAMS

    u_fn = _build_dose_fn(dose_schedule)

    sol = solve_ivp(
        fun=lambda t, y: odes(t, y, theta, fp, u_fn),
        t_span=t_span,
        y0=y0,
        method=method,
        t_eval=t_eval,
        dense_output=dense_output,
        rtol=1e-6,
        atol=1e-8,
        max_step=0.5,          # 0.5-day max step to resolve weekly pulses
    )

    if not sol.success:
        raise RuntimeError(f"ODE solver failed: {sol.message}")

    return sol


def compute_TIE(theta, dose_schedule=None, fp=None, t_max=T_MAX, dt=0.1):
    """
    Compute Time to Immune Escape (TIE).

    TIE = first t such that T(t) > 0.8 * K
    If no escape within t_max, return t_max.

    Parameters
    ----------
    theta         : dict  {rho, phi, xi, k21}
    dose_schedule : array-like (6,) weekly doses; default no treatment
    fp            : dict  fixed params
    t_max         : float simulation horizon (days); default 42
    dt            : float time resolution for TIE search (days)

    Returns
    -------
    TIE : float (days)
    """
    if dose_schedule is None:
        dose_schedule = np.zeros(6)
    if fp is None:
        fp = FIXED_PARAMS

    threshold = 0.8 * fp["K"]
    t_dense   = np.arange(0.0, t_max + dt, dt)

    sol = solve_model(
        theta,
        dose_schedule=dose_schedule,
        t_eval=t_dense,
        t_span=(0.0, t_max),
        fp=fp,
        method="RK45",
    )

    T_traj = sol.y[0]
    escape_idx = np.where(T_traj > threshold)[0]

    if len(escape_idx) == 0:
        return t_max
    return float(t_dense[escape_idx[0]])


def get_observables(sol):
    """
    Extract observable quantities from a solved trajectory.

    Observables (per Active Constraints):
        T(t)            — tumor count at observation times
        R(t) = M2/M1   — M2/M1 ratio at observation times (with guard for M1→0)

    Returns
    -------
    T_obs : array (n_timepoints,)
    R_obs : array (n_timepoints,)
    """
    T_traj  = sol.y[0]
    M1_traj = sol.y[1]
    M2_traj = sol.y[2]

    # Guard against near-zero M1
    M1_safe = np.where(M1_traj > 1e-6, M1_traj, 1e-6)
    R_traj  = M2_traj / M1_safe

    return T_traj, R_traj


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Representative "median" patient
    theta_test = {"rho": 0.03, "phi": 0.05, "xi": 4.0, "k21": 0.02}

    # Test 1: No treatment
    t_dense = np.linspace(0, T_MAX, 421)
    sol_no_rx = solve_model(theta_test, t_eval=t_dense)

    # Test 2: SOC (equal dosing, 60 µg/mL total → 10/week)
    dose_soc = np.full(6, 10.0)
    sol_soc = solve_model(theta_test, dose_schedule=dose_soc, t_eval=t_dense)

    # Test 3: stiff solver comparison
    sol_radau = solve_model(theta_test, dose_schedule=dose_soc, t_eval=t_dense, method="Radau")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    labels = ["Tumor T", "M1 (anti-tumor)", "M2 (pro-tumor)"]
    colors = ["#c0392b", "#2980b9", "#e67e22"]

    for i, (lbl, col) in enumerate(zip(labels, colors)):
        axes[i].plot(t_dense, sol_no_rx.y[i], color=col, linestyle="--", label="No treatment", alpha=0.8)
        axes[i].plot(t_dense, sol_soc.y[i],   color=col, linestyle="-",  label="SOC (10/wk)", lw=2)
        axes[i].plot(t_dense, sol_radau.y[i], color="black", linestyle=":", lw=1, label="Radau (stiff)")
        axes[i].set_xlabel("Time (days)")
        axes[i].set_ylabel("Cell count")
        axes[i].set_title(lbl)
        axes[i].legend(fontsize=8)
        axes[i].axhline(ESCAPE_THRESHOLD if i == 0 else None, color="red", lw=0.8, linestyle="--", alpha=0.5)

    plt.suptitle("model.py self-test: median patient | no treatment vs SOC", fontsize=12)
    plt.tight_layout()
    outpath = "model_selftest.png"
    plt.savefig(outpath, dpi=150)
    print(f"Saved: {outpath}")

    tie_no_rx = compute_TIE(theta_test)
    tie_soc   = compute_TIE(theta_test, dose_soc)
    print(f"TIE (no treatment): {tie_no_rx:.1f} days")
    print(f"TIE (SOC):          {tie_soc:.1f} days")
    print("model.py self-test PASSED")
