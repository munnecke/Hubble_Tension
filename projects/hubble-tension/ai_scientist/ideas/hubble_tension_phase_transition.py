"""
experiment.py — Hubble Tension Phase Transition (v4 — fixed metric sign + real data path)

Key fixes from v3:
  - ΔBIC metric is NEGATED for the agent: higher score = better (beats ΛCDM more)
  - Absolute data path hardcoded so agent always finds real data
  - Clear metric naming to avoid confusion with synthetic data runs

Uses REAL astronomical data:
  - Pantheon+ Type Ia supernovae (1701 SNe)
  - DESI DR1 BAO measurements
  - Planck 2018 compressed CMB likelihood
  - Cosmic Chronometer H(z) data

Metric reported: neg_delta_bic = -(BIC_transition - BIC_ΛCDM)
  - POSITIVE = transition model beats ΛCDM
  - neg_delta_bic > 2  = weak evidence for transition
  - neg_delta_bic > 6  = strong evidence for transition
  - neg_delta_bic > 10 = decisive evidence — major discovery

The AI Scientist should MAXIMIZE neg_delta_bic by finding better transition models.
"""

import os
import sys
import json
import time
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad
from multiprocessing import Pool, set_start_method

warnings.filterwarnings('ignore')

try:
    set_start_method('spawn', force=False)
except RuntimeError:
    pass

# ── Working directory ─────────────────────────────────────────────────────────
working_dir = os.path.join(os.getcwd(), "working")
os.makedirs(working_dir, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
C_KM_S = 299792.458
N_WORKERS = int(os.environ.get("EMCEE_NUM_WORKERS", 8))

start_time = time.time()

# ── Experiment results container ──────────────────────────────────────────────
# neg_delta_bic = -(BIC_transition - BIC_ΛCDM)
# POSITIVE means transition beats ΛCDM — agent should MAXIMIZE this
experiment_data = {
    "pantheon_plus": {
        "metrics": {
            "neg_delta_bic": [],        # PRIMARY: higher = better, >6 = strong evidence
            "neg_delta_chi2": [],       # secondary
            "transition_redshift": [],  # z* where H0 shifts
            "tension_reduction_pct": [], # % reduction in H0 tension
        },
        "losses": {
            "chi2_lcdm": [],
            "chi2_model": [],
        },
        "predictions": [],
        "ground_truth": [],
    }
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def find_data_dir():
    """Find the project data directory containing real astronomical datasets.

    When run inside the AI Scientist agent, the data is copied to the
    workspace 'input/' subdirectory by prep_agent_workspace().  Check
    there first.

    CRITICAL: This experiment MUST use real observational data.
    Synthetic or placeholder data is FORBIDDEN — raise an error if not found.
    """
    candidates = [
        # AI Scientist workspace standard location (data_dir is copied here)
        os.path.join(os.getcwd(), "input"),
        # Hardcoded absolute path — always works outside the agent
        "/Users/munnecke/AI-Scientist-v2/projects/hubble-tension/data",
        os.path.expanduser("~/AI-Scientist-v2/projects/hubble-tension/data"),
        # Relative paths for portability
        os.path.join(os.getcwd(), "data"),
        os.path.join(os.getcwd(), "..", "data"),
        os.path.join(os.getcwd(), "..", "..", "data"),
        os.path.join(os.getcwd(), "..", "..", "..", "data"),
        os.path.join(os.getcwd(), "..", "..", "..", "..", "data"),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "desi_dr1_bao.json")):
            return os.path.abspath(c)
    raise RuntimeError(
        "FATAL: Real astronomical data not found — DO NOT use synthetic data.\n"
        "Expected files: desi_dr1_bao.json, planck2018_compressed.json,\n"
        "  cosmic_chronometers.npz, pantheon_plus/Pantheon+SH0ES.dat\n"
        "These should be in the 'input/' subdirectory (AI Scientist workspace).\n"
        f"Searched: {candidates}"
    )

DATA_DIR = find_data_dir()
print(f"Using data directory: {DATA_DIR}")

def load_pantheon_plus():
    """Load Pantheon+ SN Ia catalog (1701 supernovae)."""
    dat_path = os.path.join(DATA_DIR, "pantheon_plus", "Pantheon+SH0ES.dat")
    if not os.path.exists(dat_path):
        raise FileNotFoundError(f"Pantheon+ data not found at {dat_path}")

    with open(dat_path) as f:
        lines = f.readlines()

    header = None
    data_lines = []
    for i, line in enumerate(lines):
        if "zHD" in line and "MU_SH0ES" in line:
            header = line.split()
            data_lines = lines[i+1:]
            break

    if header is None:
        raise ValueError("Cannot parse Pantheon+ header")

    iz  = header.index("zHD")
    imu = header.index("MU_SH0ES")
    ier = header.index("MU_SH0ES_ERR_DIAG")

    rows = []
    for line in data_lines:
        parts = line.split()
        if len(parts) > max(iz, imu, ier):
            try:
                z, mu, err = float(parts[iz]), float(parts[imu]), float(parts[ier])
                if z > 0.023 and 0 < err < 10:
                    rows.append((z, mu, err))
            except ValueError:
                continue

    data = np.array(rows)
    print(f"  Pantheon+: {len(data)} SNe Ia loaded (REAL DATA)")
    return data[:, 0], data[:, 1], data[:, 2]

def load_desi_bao():
    with open(os.path.join(DATA_DIR, "desi_dr1_bao.json")) as f:
        return json.load(f)

def load_planck():
    with open(os.path.join(DATA_DIR, "planck2018_compressed.json")) as f:
        return json.load(f)

def load_cc_hz():
    d = np.load(os.path.join(DATA_DIR, "cosmic_chronometers.npz"))
    return d['z'], d['H'], d['sigma_H']

# ─────────────────────────────────────────────────────────────────────────────
# COSMOLOGY
# ─────────────────────────────────────────────────────────────────────────────

def sound_horizon(Ob_h2=0.02237, Om_h2=0.1432):
    return 147.60 * (Om_h2/0.1431)**(-0.2041) * (Ob_h2/0.02226)**(-0.1315)

def w_of_z(z, w0, winf, zstar, dz):
    """
    Dark energy EOS with smooth tanh transition.
    w=-1 everywhere = ΛCDM.
    AI Scientist: try other functional forms here!
    e.g. Gaussian bump, double step, oscillating, power law...
    """
    return winf + (w0 - winf) / (1.0 + np.exp((z - zstar) / max(dz, 0.01)))

def de_density_ratio(z, w0, winf, zstar, dz, n=100):
    """ρ_DE(z)/ρ_DE(0)."""
    if abs(w0 + 1) < 1e-4 and abs(winf + 1) < 1e-4:
        return 1.0
    zz = np.linspace(0, z, n)
    ww = w_of_z(zz, w0, winf, zstar, dz)
    return np.exp(np.trapz(3.0*(1+ww)/(1+zz), zz))

def Ez(z, Om, w0=-1.0, winf=-1.0, zstar=0.5, dz=0.3):
    OL = 1.0 - Om
    rho_de = de_density_ratio(z, w0, winf, zstar, dz)
    return np.sqrt(max(Om*(1+z)**3 + OL*rho_de, 1e-10))

def comoving_dist(z_arr, H0, Om, w0=-1, winf=-1, zstar=0.5, dz=0.3):
    out = np.zeros(len(z_arr))
    for i, z in enumerate(z_arr):
        val, _ = quad(lambda zp: 1.0/Ez(zp, Om, w0, winf, zstar, dz),
                      0, z, limit=60)
        out[i] = (C_KM_S/H0) * val
    return out

def dist_modulus(z_arr, H0, Om, w0=-1, winf=-1, zstar=0.5, dz=0.3):
    dc = comoving_dist(z_arr, H0, Om, w0, winf, zstar, dz)
    dL = (1+z_arr) * dc
    return 5.0*np.log10(np.maximum(dL, 1e-10)) + 25.0

def H_z(z, H0, Om, w0=-1, winf=-1, zstar=0.5, dz=0.3):
    return H0 * Ez(z, Om, w0, winf, zstar, dz)

# ─────────────────────────────────────────────────────────────────────────────
# CHI-SQUARED
# ─────────────────────────────────────────────────────────────────────────────

_Z_SN = _MU_OBS = _SIGMA_MU = None
_DESI = _PLANCK = None
_Z_CC = _H_CC = _SIGMA_H = None

def chi2_sn(H0, Om, M, w0, winf, zstar, dz):
    mu_th = dist_modulus(_Z_SN, H0, Om, w0, winf, zstar, dz) + M
    return np.sum(((_MU_OBS - mu_th)/_SIGMA_MU)**2)

def chi2_bao(H0, Om, w0, winf, zstar, dz):
    h = H0/100.0
    rd = sound_horizon(0.02237, Om*h**2)
    chi2 = 0.0
    for m in _DESI['measurements']:
        z = m['z_eff']
        dc = comoving_dist(np.array([z]), H0, Om, w0, winf, zstar, dz)[0]
        hz = H_z(z, H0, Om, w0, winf, zstar, dz)
        DM_rd = dc/rd
        DH_rd = (C_KM_S/hz)/rd
        if m['type'] == 'anisotropic':
            chi2 += ((DM_rd - m['DM_over_rd'])/m['DM_err'])**2
            chi2 += ((DH_rd - m['DH_over_rd'])/m['DH_err'])**2
        else:
            DV = (dc**2 * C_KM_S * z / hz)**(1/3)
            chi2 += ((DV/rd - m['DV_over_rd'])/m['DV_err'])**2
    return chi2

def chi2_planck(H0, Om):
    z_star_cmb = _PLANCK['z_star']
    dc_star = comoving_dist(np.array([z_star_cmb]), H0, Om)[0]
    DA_star = dc_star/(1+z_star_cmb)
    R_th = np.sqrt(Om)*H0*DA_star/C_KM_S
    R_obs = _PLANCK['params']['R']['value']
    R_err = _PLANCK['params']['R']['sigma']
    return ((R_th - R_obs)/R_err)**2

def chi2_cc(H0, Om):
    H_th = np.array([H_z(z, H0, Om) for z in _Z_CC])
    return np.sum(((_H_CC - H_th)/_SIGMA_H)**2)

def chi2_total(H0, Om, M, w0, winf, zstar, dz):
    try:
        c2 = (chi2_sn(H0, Om, M, w0, winf, zstar, dz) +
              chi2_bao(H0, Om, w0, winf, zstar, dz) +
              chi2_planck(H0, Om) +
              chi2_cc(H0, Om))
        return c2 if np.isfinite(c2) else 1e10
    except Exception:
        return 1e10

def bic(chi2_val, n_params, n_data):
    return chi2_val + n_params * np.log(n_data)

# ─────────────────────────────────────────────────────────────────────────────
# FITTING
# ─────────────────────────────────────────────────────────────────────────────

def fit_at_zstar(z_star):
    """Fit transition model at fixed z_star. Runs in parallel."""
    def obj(p):
        H0, Om, M, w0, winf, dz = p
        if (H0<55 or H0>85 or Om<0.1 or Om>0.6 or
                dz<0.01 or dz>2 or w0<-3 or w0>0.5 or winf<-3 or winf>0.5):
            return 1e10
        return chi2_total(H0, Om, M, w0, winf, z_star, dz)

    result = minimize(obj, [68.0, 0.30, -19.4, -0.9, -1.1, 0.3],
                      method='Nelder-Mead',
                      options={'maxiter': 2000, 'xatol':1e-3, 'fatol':1e-2})
    return z_star, result.fun, result.x


def _init_worker(z_sn, mu_obs, sigma_mu, desi, planck, z_cc, h_cc, sigma_h):
    """Initialize worker process with data for multiprocessing."""
    global _Z_SN, _MU_OBS, _SIGMA_MU, _DESI, _PLANCK, _Z_CC, _H_CC, _SIGMA_H
    _Z_SN, _MU_OBS, _SIGMA_MU = z_sn, mu_obs, sigma_mu
    _DESI, _PLANCK = desi, planck
    _Z_CC, _H_CC, _SIGMA_H = z_cc, h_cc, sigma_h

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 65)
print("Hubble Tension Phase Transition — v4 (Real Data + Fixed Metric)")
print(f"N_WORKERS={N_WORKERS} | Data: {DATA_DIR}")
print("=" * 65)

# Load real data
print("\n[0] Loading real astronomical data...")
_Z_SN, _MU_OBS, _SIGMA_MU = load_pantheon_plus()
_DESI   = load_desi_bao()
_PLANCK = load_planck()
_Z_CC, _H_CC, _SIGMA_H = load_cc_hz()

n_data = (len(_Z_SN) +
          sum(2 if m['type']=='anisotropic' else 1 for m in _DESI['measurements']) +
          len(_Z_CC) + 1)
print(f"  Total data points: {n_data}")

# ── Step 1: ΛCDM baseline ─────────────────────────────────────────────────────
print("\n[1] Fitting ΛCDM baseline...")
def obj_lcdm(p):
    H0, Om, M = p
    if H0<55 or H0>85 or Om<0.1 or Om>0.6:
        return 1e10
    return chi2_total(H0, Om, M, -1, -1, 0.5, 0.3)

res = minimize(obj_lcdm, [68.0, 0.30, -19.4], method='Nelder-Mead',
               options={'maxiter':5000, 'xatol':1e-4, 'fatol':1e-3})
H0_lcdm, Om_lcdm, M_lcdm = res.x
chi2_lcdm = res.fun
bic_lcdm  = bic(chi2_lcdm, 3, n_data)
H0_tension_before = 73.04 - H0_lcdm

print(f"  H0   = {H0_lcdm:.2f} km/s/Mpc")
print(f"  Om   = {Om_lcdm:.4f}")
print(f"  chi2 = {chi2_lcdm:.2f}  BIC = {bic_lcdm:.2f}")
print(f"  H0 tension vs SH0ES: {H0_tension_before:.2f} km/s/Mpc")
experiment_data["pantheon_plus"]["losses"]["chi2_lcdm"].append(float(chi2_lcdm))

# ── Step 2: Parallel z* grid scan ────────────────────────────────────────────
print(f"\n[2] Scanning z* grid ({N_WORKERS} parallel workers)...")
z_star_grid = np.linspace(0.1, 2.0, 80)

with Pool(N_WORKERS,
          initializer=_init_worker,
          initargs=(_Z_SN, _MU_OBS, _SIGMA_MU, _DESI, _PLANCK, _Z_CC, _H_CC, _SIGMA_H)) as pool:
    scan_results = pool.map(fit_at_zstar, z_star_grid)

scan_results.sort(key=lambda x: x[1])
best_zstar, best_chi2, best_p = scan_results[0]
H0_tr, Om_tr, M_tr, w0_tr, winf_tr, dz_tr = best_p

n_params_tr = 6
bic_tr    = bic(best_chi2, n_params_tr, n_data)
delta_bic = bic_tr - bic_lcdm          # negative = transition wins
neg_delta_bic = -delta_bic             # POSITIVE = transition wins (for maximization)
delta_chi2 = best_chi2 - chi2_lcdm
H0_tension_after = 73.04 - H0_tr
tension_reduction = 100.0 * (H0_tension_before - H0_tension_after) / max(abs(H0_tension_before), 0.01)

print(f"\n  Best z* = {best_zstar:.3f}")
print(f"  w0={w0_tr:.3f}  winf={winf_tr:.3f}  dz={dz_tr:.3f}")
print(f"  H0_transition = {H0_tr:.2f} km/s/Mpc")
print(f"  chi2 = {best_chi2:.2f}  BIC = {bic_tr:.2f}")
print(f"  ΔBIC = {delta_bic:.3f}  (negative = transition beats ΛCDM)")
print(f"  neg_ΔBIC = {neg_delta_bic:.3f}  (THIS IS THE METRIC — higher = better)")
print(f"  H0 tension reduced by {tension_reduction:.1f}%")

# Verdict
if neg_delta_bic > 10:
    verdict = "DECISIVE evidence for phase transition — major discovery!"
elif neg_delta_bic > 6:
    verdict = "STRONG evidence for phase transition"
elif neg_delta_bic > 2:
    verdict = "WEAK evidence for phase transition"
else:
    verdict = "No significant evidence — ΛCDM preferred"
print(f"  Verdict: {verdict}")

# Top 5 z* candidates
print("\n  Top 5 transition redshifts:")
for zs, c2, _ in scan_results[:5]:
    db = bic(c2, n_params_tr, n_data) - bic_lcdm
    print(f"    z*={zs:.3f}  ΔBIC={db:.3f}  neg_ΔBIC={-db:.3f}")

# ── Step 3: Save results ──────────────────────────────────────────────────────
print("\n[3] Saving results...")
z_plot = np.linspace(0.01, 2.3, 200)
mu_lcdm_pred = dist_modulus(z_plot, H0_lcdm, Om_lcdm) + M_lcdm
mu_tr_pred   = dist_modulus(z_plot, H0_tr, Om_tr, w0_tr, winf_tr, best_zstar, dz_tr) + M_tr
w_z_pred     = w_of_z(z_plot, w0_tr, winf_tr, best_zstar, dz_tr)

all_zs   = np.array([r[0] for r in scan_results])
all_dbic = np.array([bic(r[1], n_params_tr, n_data) - bic_lcdm for r in scan_results])

np.savez(os.path.join(working_dir, "experiment_data.npz"),
         H0_lcdm=H0_lcdm, Om_lcdm=Om_lcdm, chi2_lcdm=chi2_lcdm, bic_lcdm=bic_lcdm,
         z_star=best_zstar, w0=w0_tr, w_inf=winf_tr, delta_z=dz_tr,
         H0_tr=H0_tr, Om_tr=Om_tr, chi2_tr=best_chi2, bic_tr=bic_tr,
         delta_bic=delta_bic, neg_delta_bic=neg_delta_bic,
         delta_chi2=delta_chi2, tension_reduction=tension_reduction,
         z_star_grid=all_zs, delta_bic_grid=all_dbic,
         z_plot=z_plot, mu_lcdm=mu_lcdm_pred, mu_tr=mu_tr_pred, w_z=w_z_pred,
         z_sn=_Z_SN, mu_obs=_MU_OBS, sigma_mu=_SIGMA_MU)

# Update metrics for AI Scientist
experiment_data["pantheon_plus"]["metrics"]["neg_delta_bic"].append(float(neg_delta_bic))
experiment_data["pantheon_plus"]["metrics"]["neg_delta_chi2"].append(float(-delta_chi2))
experiment_data["pantheon_plus"]["metrics"]["transition_redshift"].append(float(best_zstar))
experiment_data["pantheon_plus"]["metrics"]["tension_reduction_pct"].append(float(tension_reduction))
experiment_data["pantheon_plus"]["losses"]["chi2_model"].append(float(best_chi2))
experiment_data["pantheon_plus"]["predictions"] = mu_tr_pred.tolist()
experiment_data["pantheon_plus"]["ground_truth"] = mu_lcdm_pred.tolist()
np.save(os.path.join(working_dir, "experiment_data.npy"), experiment_data)

elapsed = time.time() - start_time
print(f"\nExecution time: {elapsed:.1f} seconds (time limit is 2 hours).")
print("\n" + "=" * 65)
print("FINAL RESULTS — Dataset: pantheon_plus")
print("=" * 65)
print(f"neg_delta_bic: {neg_delta_bic:.4f}   (MAXIMIZE THIS — >6 beats ΛCDM strongly)")
print(f"neg_delta_chi2: {-delta_chi2:.4f}")
print(f"transition_redshift: {best_zstar:.4f}")
print(f"tension_reduction_pct: {tension_reduction:.2f}")
print(f"Verdict: {verdict}")
print("=" * 65)