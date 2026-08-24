"""
dt_backend.py — FastAPI Backend for Digital Twin Portal
========================================================
Serves the portal and provides API endpoints for:
  - Running calibration + optimization for NEW patients
  - Querying results for existing patients
  - Polling job status (MCMC takes ~2 min per patient)

Usage:
    pip install fastapi uvicorn
    cd DT
    python dt_backend.py

    Then open http://localhost:8000 in your browser.
"""

import os
import sys
import json
import time
import uuid
import threading
import traceback
from pathlib import Path

import numpy as np
import requests as _requests

# ── Resolve paths ──
BACKEND_DIR = Path(__file__).resolve().parent
SRC_DIR = BACKEND_DIR / "src"
OUTPUT_DIR = BACKEND_DIR / "outputs"
PHASE2_DIR = OUTPUT_DIR / "phase2"
PHASE3_DIR = OUTPUT_DIR / "phase3"
PHASE3B_DIR = OUTPUT_DIR / "phase3b"

sys.path.insert(0, str(SRC_DIR))

# ── FastAPI imports ──
try:
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
    import uvicorn
except ImportError:
    print("ERROR: FastAPI and uvicorn are required.")
    print("Install with:  pip install fastapi uvicorn")
    sys.exit(1)

# ── Local imports from DT pipeline ──
from model import FIXED_PARAMS, Y0, T_EVAL, T_MAX, ESCAPE_THRESHOLD, compute_TIE, solve_model
from priors import PRIOR_SPECS, PARAM_NAMES

# Import calibration components
from calibration import (
    ode_forward, log_likelihood, log_prior, log_posterior,
    LogPostOp, calibrate_patient_pymc, SIGMA_NOISE,
)

# Import optimization components
from optimize import (
    evaluate_dose, cvar_objective, optimize_patient,
    D_MAX, U_MAX, CVAR_ALPHA, N_POST_DEFAULT, N_POST_EVAL,
)

# ── App ──
app = FastAPI(title="Digital Twin Backend", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store ──
jobs = {}   # job_id -> { status, progress, result, error, ... }


# ── Pydantic Models ──
class NewPatientRequest(BaseModel):
    """Observations for a new patient."""
    T_obs: list[float] = Field(..., min_length=3, max_length=3,
                                description="Tumor count at days 0, 2, 5")
    R_obs: list[float] = Field(..., min_length=3, max_length=3,
                                description="M2/M1 ratio at days 0, 2, 5")
    patient_label: str = Field(default="New Patient",
                                description="Optional label for this patient")
    # Lighter MCMC settings for interactive use (faster, still reliable)
    n_tune: int = Field(default=1000, description="MCMC tuning steps (default 1000 for speed)")
    n_draws: int = Field(default=1000, description="MCMC posterior draws (default 1000 for speed)")
    n_chains: int = Field(default=2, description="MCMC chains (default 2 for speed)")


class PatientResultSummary(BaseModel):
    """Summary of calibration + optimization results for one patient."""
    job_id: str
    patient_label: str
    status: str
    progress: float
    # Calibration
    posterior_mean: dict | None = None
    posterior_std: dict | None = None
    posterior_hdi_90: dict | None = None
    # TIE predictions
    tie_no_treatment: dict | None = None
    tie_soc: dict | None = None
    tie_optimized: dict | None = None
    # Optimal dose
    optimal_dose: list[float] | None = None
    total_dose: float | None = None
    dose_savings_pct: float | None = None
    # Risk tier
    risk_tier: str | None = None
    # Repolarization
    repol_efficiency_soc: float | None = None
    repol_efficiency_opt: float | None = None
    repol_gain_pct: float | None = None
    # Timing
    elapsed_sec: float | None = None
    error: str | None = None


# ── Helper: run repolarization analysis for a single patient ──
def compute_repolarization(posterior_samples, optimal_dose, soc_dose, n_draws=100):
    """Compute repolarization metrics for a patient."""
    from model import _build_dose_fn, odes
    from scipy.integrate import solve_ivp

    eta = FIXED_PARAMS["eta"]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(posterior_samples), size=min(n_draws, len(posterior_samples)), replace=False)
    subset = posterior_samples[idx]

    results = {"soc": [], "optimized": []}

    for label, dose_schedule in [("soc", soc_dose), ("optimized", optimal_dose)]:
        for row in subset:
            theta = {"rho": float(row[0]), "phi": float(row[1]),
                     "xi": float(row[2]), "k21": float(row[3])}
            try:
                t_dense = np.arange(0, T_MAX + 0.25, 0.25)
                sol = solve_model(theta, dose_schedule=dose_schedule, t_eval=t_dense)
                M2_traj = sol.y[2]
                u_fn = _build_dose_fn(dose_schedule)
                u_vals = np.array([u_fn(t) for t in t_dense])
                repol_flux = u_vals * eta * M2_traj
                cumulative = np.trapz(repol_flux, t_dense)
                total_drug = np.sum(dose_schedule)
                efficiency = cumulative / max(total_drug, 1e-6)
                results[label].append({"cumulative": cumulative, "efficiency": efficiency})
            except Exception:
                pass

    summary = {}
    for label in ["soc", "optimized"]:
        if results[label]:
            effs = [r["efficiency"] for r in results[label]]
            cums = [r["cumulative"] for r in results[label]]
            summary[label] = {
                "mean_efficiency": float(np.mean(effs)),
                "std_efficiency": float(np.std(effs)),
                "mean_cumulative": float(np.mean(cums)),
            }
        else:
            summary[label] = {"mean_efficiency": 0, "std_efficiency": 0, "mean_cumulative": 0}

    if summary["soc"]["mean_efficiency"] > 0:
        summary["gain_pct"] = float(
            (summary["optimized"]["mean_efficiency"] - summary["soc"]["mean_efficiency"])
            / summary["soc"]["mean_efficiency"] * 100
        )
    else:
        summary["gain_pct"] = 0.0

    return summary


# ── Background worker: full pipeline for one patient ──
def run_patient_pipeline(job_id: str, T_obs, R_obs, patient_label, n_tune, n_draws, n_chains):
    """Run calibration → optimization → repolarization in a background thread."""
    job = jobs[job_id]
    t0 = time.time()

    try:
        # ── Step 1: Calibration ──
        job["status"] = "calibrating"
        job["progress"] = 0.1
        job["step"] = "Running Bayesian MCMC calibration..."

        T_obs_arr = np.array(T_obs, dtype=float)
        R_obs_arr = np.array(R_obs, dtype=float)

        # Use a high patient_id to avoid seed collisions with existing cohort
        pseudo_id = 9000 + hash(job_id) % 1000

        cal_result = calibrate_patient_pymc(
            patient_id=pseudo_id,
            T_obs=T_obs_arr,
            R_obs=R_obs_arr,
            theta_true=None,      # no ground truth for real patients
            n_tune=n_tune,
            n_draws=n_draws,
            n_chains=n_chains,
            cores=1,
            sigma=SIGMA_NOISE,
        )

        job["progress"] = 0.5
        job["step"] = "Calibration complete. Running dose optimization..."

        # Extract posterior samples as (N, 4) array
        # calibrate_patient_pymc returns {"posterior_samples": {"rho": arr, ...}, "diagnostics": {...}}
        post_dict = cal_result["posterior_samples"]
        posterior_samples = np.column_stack([
            post_dict[name] for name in PARAM_NAMES
        ])

        # Posterior summary
        posterior_mean = {name: float(np.mean(post_dict[name])) for name in PARAM_NAMES}
        posterior_std = {name: float(np.std(post_dict[name])) for name in PARAM_NAMES}
        posterior_hdi = {}
        for name in PARAM_NAMES:
            samples = post_dict[name]
            lo, hi = np.percentile(samples, [5, 95])
            posterior_hdi[name] = {"low": float(lo), "high": float(hi)}

        # Extract MCMC diagnostics (R-hat, ESS)
        diag = cal_result.get("diagnostics", {})
        rhat_dict = {name: diag.get(name, {}).get("r_hat", None) for name in PARAM_NAMES}
        ess_dict = {name: diag.get(name, {}).get("ess_bulk", None) for name in PARAM_NAMES}

        job["result_partial"] = {
            "posterior_mean": posterior_mean,
            "posterior_std": posterior_std,
            "posterior_hdi_90": posterior_hdi,
        }

        # ── Step 2: Optimization ──
        job["status"] = "optimizing"
        job["progress"] = 0.55
        job["step"] = "Running CVaR dose optimization (differential evolution, ~1 min)..."

        # Use lighter settings for interactive use (full cohort uses 150/300)
        # 30 posterior draws for optimization keeps DE tractable (~1-2 min)
        # 60 draws for evaluation gives decent uncertainty quantification
        opt_result = optimize_patient(
            patient_id=pseudo_id,
            posterior_all=posterior_samples,
            n_post_opt=min(30, len(posterior_samples)),
            n_post_eval=min(60, len(posterior_samples)),
            alpha=CVAR_ALPHA,
            seed=pseudo_id,
        )

        job["progress"] = 0.85
        job["step"] = "Optimization complete. Computing repolarization..."

        optimal_dose = np.array(opt_result["optimal_dose"])
        soc_dose = np.full(6, 10.0)

        # ── Step 3: Repolarization ──
        job["status"] = "analyzing"
        repol = compute_repolarization(posterior_samples, optimal_dose, soc_dose, n_draws=40)

        job["progress"] = 0.95
        job["step"] = "Compiling results..."

        # ── Risk tier classification ──
        mean_tie_no_rx = opt_result["no_treatment"]["mean"]
        if mean_tie_no_rx < 14:
            risk_tier = "Aggressive"
        elif mean_tie_no_rx < 25:
            risk_tier = "Moderate"
        else:
            risk_tier = "Indolent"

        # ── Compile final result ──
        total_dose = float(np.sum(optimal_dose))
        dose_savings = (D_MAX - total_dose) / D_MAX * 100

        job["result"] = {
            "job_id": job_id,
            "patient_label": patient_label,
            "observations": {
                "T_obs": T_obs,
                "R_obs": R_obs,
                "times": [0, 2, 5],
            },
            "posterior_mean": posterior_mean,
            "posterior_std": posterior_std,
            "posterior_hdi_90": posterior_hdi,
            "tie_no_treatment": {
                "mean": opt_result["no_treatment"]["mean"],
                "median": opt_result["no_treatment"]["median"],
                "cvar_10": opt_result["no_treatment"]["cvar_10"],
                "q05": opt_result["no_treatment"]["q05"],
                "q95": opt_result["no_treatment"]["q95"],
                "frac_no_escape": opt_result["no_treatment"]["frac_no_escape"],
            },
            "tie_soc": {
                "mean": opt_result["soc"]["mean"],
                "median": opt_result["soc"]["median"],
                "cvar_10": opt_result["soc"]["cvar_10"],
                "q05": opt_result["soc"]["q05"],
                "q95": opt_result["soc"]["q95"],
                "frac_no_escape": opt_result["soc"]["frac_no_escape"],
            },
            "tie_optimized": {
                "mean": opt_result["optimized"]["mean"],
                "median": opt_result["optimized"]["median"],
                "cvar_10": opt_result["optimized"]["cvar_10"],
                "q05": opt_result["optimized"]["q05"],
                "q95": opt_result["optimized"]["q95"],
                "frac_no_escape": opt_result["optimized"]["frac_no_escape"],
            },
            "optimal_dose": optimal_dose.tolist(),
            "total_dose": total_dose,
            "dose_savings_pct": round(dose_savings, 1),
            "risk_tier": risk_tier,
            "repolarization": repol,
            "mcmc_diagnostics": {
                "n_tune": n_tune,
                "n_draws": n_draws,
                "n_chains": n_chains,
                "rhat": rhat_dict,
                "ess": ess_dict,
            },
            "elapsed_sec": round(time.time() - t0, 1),
        }

        job["status"] = "completed"
        job["progress"] = 1.0
        job["step"] = "Done"

    except Exception as e:
        job["status"] = "failed"
        job["error"] = f"{type(e).__name__}: {str(e)}"
        job["traceback"] = traceback.format_exc()
        job["elapsed_sec"] = round(time.time() - t0, 1)
        print(f"[JOB {job_id}] FAILED: {e}")
        traceback.print_exc()


# ═══════════════════════ API ENDPOINTS ═══════════════════════

@app.get("/")
async def serve_portal():
    """Serve the main portal HTML."""
    portal_path = BACKEND_DIR / "dt_portal.html"
    if not portal_path.exists():
        raise HTTPException(404, "dt_portal.html not found")
    return FileResponse(str(portal_path), media_type="text/html")


@app.post("/api/patient/new")
async def start_new_patient(req: NewPatientRequest):
    """
    Submit a new patient for calibration + optimization.
    Returns a job_id to poll for status.
    """
    # Validate observations are positive
    for val in req.T_obs + req.R_obs:
        if val <= 0:
            raise HTTPException(400, "All observations must be positive")

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "job_id": job_id,
        "patient_label": req.patient_label,
        "status": "queued",
        "progress": 0.0,
        "step": "Queued...",
        "result": None,
        "result_partial": None,
        "error": None,
        "created": time.time(),
    }

    # Launch background thread
    thread = threading.Thread(
        target=run_patient_pipeline,
        args=(job_id, req.T_obs, req.R_obs, req.patient_label,
              req.n_tune, req.n_draws, req.n_chains),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "status": "queued", "message": "Pipeline started. Poll /api/patient/{job_id}/status"}


@app.get("/api/patient/{job_id}/status")
async def get_job_status(job_id: str):
    """Poll the status of a running job."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job {job_id} not found")
    job = jobs[job_id]
    return {
        "job_id": job_id,
        "status": job["status"],
        "progress": job["progress"],
        "step": job.get("step", ""),
        "error": job.get("error"),
        "has_partial": job.get("result_partial") is not None,
    }


@app.get("/api/patient/{job_id}/results")
async def get_job_results(job_id: str):
    """Get the full results for a completed job."""
    if job_id not in jobs:
        raise HTTPException(404, f"Job {job_id} not found")
    job = jobs[job_id]
    if job["status"] == "failed":
        return JSONResponse(status_code=500, content={
            "error": job["error"],
            "traceback": job.get("traceback", ""),
        })
    if job["status"] != "completed":
        return JSONResponse(status_code=202, content={
            "status": job["status"],
            "progress": job["progress"],
            "message": "Job still running. Poll /status endpoint.",
        })
    return job["result"]


@app.get("/api/patients/cohort/summary")
async def get_cohort_summary():
    """Return precomputed cohort summary data."""
    summaries = {}
    for fname, key in [
        ("phase2/calibration_summary.json", "calibration"),
        ("phase2/tie_prediction_check.json", "tie_prediction"),
        ("phase3/optimization_summary.json", "optimization"),
        ("phase3b/repolarization_summary.json", "repolarization"),
    ]:
        fpath = OUTPUT_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                summaries[key] = json.load(f)
    return summaries


@app.get("/api/patients/cohort/preview")
async def get_cohort_preview():
    """Return the 10-patient preview data."""
    fpath = OUTPUT_DIR / "cohort_preview.json"
    if not fpath.exists():
        raise HTTPException(404, "cohort_preview.json not found")
    with open(fpath) as f:
        return json.load(f)


@app.get("/api/jobs")
async def list_jobs():
    """List all submitted jobs."""
    return [
        {
            "job_id": j["job_id"],
            "patient_label": j["patient_label"],
            "status": j["status"],
            "progress": j["progress"],
        }
        for j in jobs.values()
    ]


# ═══════════════════════ LLM PROXY ═══════════════════════

# Keep secrets out of source control
llm_config = {
    "api_url": os.getenv("TAMUS_AI_CHAT_API_URL", "https://chat-api.tamu.ai/api/chat/completions"),
    "api_key": os.getenv("TAMUS_AI_CHAT_API_KEY", ""),
    "model": os.getenv("TAMUS_AI_CHAT_MODEL", "protected.gemini-2.0-flash-lite"),
    "provider": "tamu",
}


class LLMChatRequest(BaseModel):
    messages: list[dict]
    temperature: float = 0.4
    max_tokens: int = 3000


class LLMConfigUpdate(BaseModel):
    api_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    provider: str | None = None


@app.get("/api/llm/config")
async def get_llm_config():
    return {
        "api_url": llm_config["api_url"],
        "api_key": llm_config["api_key"][:8] + "..." if llm_config["api_key"] else "",
        "model": llm_config["model"],
        "provider": llm_config["provider"],
    }


@app.post("/api/llm/config")
async def update_llm_config(cfg: LLMConfigUpdate):
    if cfg.api_url is not None:
        llm_config["api_url"] = cfg.api_url.strip()
    if cfg.api_key is not None and cfg.api_key.strip():
        llm_config["api_key"] = cfg.api_key.strip()
    if cfg.model is not None:
        llm_config["model"] = cfg.model.strip()
    if cfg.provider is not None:
        llm_config["provider"] = cfg.provider.strip()
    return {"status": "updated", "config": await get_llm_config()}


def _extract_content(data: dict) -> str:
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return ""


def _build_headers(api_key: str) -> dict:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


@app.post("/api/llm/chat")
async def llm_chat_proxy(req: LLMChatRequest):
    if llm_config["provider"] == "ollama":
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        r = _requests.post(
            llm_config["api_url"],
            headers=headers,
            json={
                "model": llm_config["model"],
                "messages": req.messages,
                "stream": False,
            },
            timeout=120,
        )

        if not r.ok:
            raise HTTPException(status_code=r.status_code, detail=r.text)

        data = r.json()
        content = data.get("message", {}).get("content", "")
        if not content:
            raise HTTPException(status_code=502, detail=f"Empty Ollama response: {data}")

        return {"content": content}

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    if llm_config["api_key"]:
        headers["Authorization"] = f"Bearer {llm_config['api_key']}"

    r = _requests.post(
        llm_config["api_url"],
        headers=headers,
        json={
            "model": llm_config["model"],
            "stream": False,
            "messages": req.messages,
        },
        timeout=120,
    )

    if not r.ok:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    data = r.json()
    content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
    if not content:
        raise HTTPException(status_code=502, detail=f"Empty response: {data}")

    return {"content": content}

@app.get("/api/llm/test")
async def test_llm():
    try:
        result = await llm_chat_proxy(
            LLMChatRequest(messages=[{"role": "user", "content": "Say hello"}])
        )
        return {"status": "ok", "response": result}
    except HTTPException as e:
        return {"status": "error", "detail": e.detail}

@app.get("/api/llm/models")
async def list_llm_models():
    key = llm_config["api_key"]
    if not key:
        raise HTTPException(status_code=400, detail="No LLM API key configured.")

    # For TAMUS, derive models endpoint from chat endpoint
    models_url = llm_config["api_url"].replace("/chat/completions", "/models")

    try:
        r = _requests.get(models_url, headers=_build_headers(key), timeout=60)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Model list request failed: {e}")

    if not r.ok:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    return r.json()

# ═══════════════════════ MAIN ═══════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  Tumor-on-Chip Digital Twin — Backend Server")
    print("=" * 60)
    print(f"  Portal:  http://localhost:8000")
    print(f"  API:     http://localhost:8000/api/...")
    print(f"  Source:  {SRC_DIR}")
    print(f"  Outputs: {OUTPUT_DIR}")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
