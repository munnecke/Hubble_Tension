#!/usr/bin/env python3
"""
baseline_lcdm.py — Establish ΛCDM baseline fit and chi² reference.

This script must run successfully before AI Scientist agents begin exploring
transition models. It validates the data pipeline and sets the reference BIC.

Usage:
    python scripts/baseline_lcdm.py [--plot]
"""

import os
import sys
import json
import argparse
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import quad

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "baseline_lcdm")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "figures", "baseline_lcdm")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

C_KM_S = 299792.458  # speed of light in km/s


# ─────────────────────────────────────────────────────────────────────────────
# ΛCDM Cosmology
# ─────────────────────────────────────────────────────────────────────────────
def E_lcdm(z, Om, OL):
    """Dimensionless Hubble parameter E(z) = H(z)/H0 for flat ΛCDM."""
    Or = 0.0  # negligible at low z
    return np.sqrt(Om * (1 + z)**3 + Or * (1 + z)**4 + OL)


def comoving_distance(z, H0, Om):
    """Comoving distance in Mpc."""
    OL = 1.0 - Om  # flat universe
    integrand = lambda zp: C_KM_S / (H0 * E_lcdm(zp, Om, OL))
    if np.isscalar(z):
        result, _ = quad(integrand, 0, z)
        return result
    return np.array([quad(integrand, 0, zi)[0] for zi in z])


def distance_modulus(z, H0, Om):
    """Distance modulus mu = 5 log10(dL / 10pc)."""
    dc = comoving_distance(z, H0, Om)
    dL = (1 + z) * dc  # luminosity distance in Mpc
    return 5.0 * np.log10(dL) + 25.0  # 25 = 5*log10(Mpc/10pc)


def H_z(z, H0, Om):
    """Hubble parameter H(z) in km/s/Mpc."""
    OL = 1.0 - Om
    return H0 * E_lcdm(z, Om, OL)


# ─────────────────────────────────────────────────────────────────────────────
# Sound Horizon (for BAO)
# ─────────────────────────────────────────────────────────────────────────────
def sound_horizon_rd(Ob_h2, Om_h2):
    """
    Approximate sound horizon r_d in Mpc.
    Fitting formula from Eisenstein & Hu 1998, valid to ~1%.
    """
    h = np.sqrt(Om_h2 / 0.3121)  # approximate
    Ob = Ob_h2 / h**2
    Om = Om_h2 / h**2
    # Simplified fitting formula (Aubourg et al. 2015 eq. 21)
    rd = 147.60 * (Om_h2 / 0.1431)**(-0.2041) * (Ob_h2 / 0.02226)**(-0.1315)
    return rd


# ─────────────────────────────────────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────────────────────────────────────
def load_pantheon_plus():
    """Load Pantheon+ SN Ia data."""
    dat_path = os.path.join(DATA_DIR, "pantheon_plus", "Pantheon+SH0ES.dat")
    cov_path = os.path.join(DATA_DIR, "pantheon_plus", "Pantheon+SH0ES_STAT+SYS.cov")
    
    if not os.path.exists(dat_path):
        raise FileNotFoundError(
            f"Pantheon+ data not found at {dat_path}\n"
            "Run: python scripts/fetch_data.py"
        )
    
    # Parse the data file (space-separated, header line)
    data = []
    with open(dat_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or not line:
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                # Columns vary by version; typical: name, z_CMB, mu_corr, mu_err, ...
                # We parse z and mu carefully
                if parts[0] == 'CID':  # header
                    header = parts
                    continue
                z_cmb = float(parts[header.index('zHD')] if 'header' in dir() else parts[2])
                mu = float(parts[header.index('MU_SH0ES')] if 'header' in dir() else parts[4])
                mu_err = float(parts[header.index('MU_SH0ES_ERR_DIAG')] if 'header' in dir() else parts[5])
                data.append((z_cmb, mu, mu_err))
            except (ValueError, IndexError):
                continue
    
    if not data:
        # Fallback: try simpler parse
        import re
        data = []
        with open(dat_path) as f:
            lines = f.readlines()
        # Find header
        header = None
        for i, line in enumerate(lines):
            if 'zHD' in line:
                header = line.split()
                data_lines = lines[i+1:]
                break
        if header and data_lines:
            iz = header.index('zHD')
            imu = header.index('MU_SH0ES') if 'MU_SH0ES' in header else header.index('MU')
            ierr = header.index('MU_SH0ES_ERR_DIAG') if 'MU_SH0ES_ERR_DIAG' in header else imu+1
            for line in data_lines:
                parts = line.split()
                if len(parts) > max(iz, imu, ierr):
                    try:
                        z = float(parts[iz])
                        mu = float(parts[imu])
                        err = float(parts[ierr])
                        if z > 0.01:  # exclude very low-z where peculiar velocities dominate
                            data.append((z, mu, err))
                    except ValueError:
                        continue
    
    if not data:
        raise ValueError("Could not parse Pantheon+ data file. Check format.")
    
    data = np.array(data)
    print(f"  Loaded {len(data)} SN Ia from Pantheon+")
    return data[:, 0], data[:, 1], data[:, 2]  # z, mu, sigma_mu


def load_desi_bao():
    """Load DESI BAO data."""
    path = os.path.join(DATA_DIR, "desi_dr1_bao.json")
    with open(path) as f:
        return json.load(f)


def load_planck_compressed():
    """Load Planck compressed likelihood."""
    path = os.path.join(DATA_DIR, "planck2018_compressed.json")
    with open(path) as f:
        return json.load(f)


def load_cc_hz():
    """Load Cosmic Chronometer H(z)."""
    path = os.path.join(DATA_DIR, "cosmic_chronometers.npz")
    d = np.load(path)
    return d['z'], d['H'], d['sigma_H']


# ─────────────────────────────────────────────────────────────────────────────
# Chi-squared Functions
# ─────────────────────────────────────────────────────────────────────────────
def chi2_sn(params, z_sn, mu_obs, sigma_mu):
    """Chi-squared from SN Ia distance moduli (diagonal covariance)."""
    H0, Om, M = params[0], params[1], params[2]  # M is SN absolute magnitude nuisance
    mu_th = distance_modulus(z_sn, H0, Om) + M
    residuals = mu_obs - mu_th
    return np.sum((residuals / sigma_mu)**2)


def chi2_bao(params, desi_data):
    """Chi-squared from DESI BAO measurements."""
    H0, Om = params[0], params[1]
    Ob_h2 = 0.02237  # Fixed from Planck (or could be free)
    h = H0 / 100.0
    Om_h2 = Om * h**2
    rd = sound_horizon_rd(Ob_h2, Om_h2)
    
    chi2 = 0.0
    for m in desi_data['measurements']:
        z = m['z_eff']
        dc = comoving_distance(z, H0, Om)
        hz = H_z(z, H0, Om)
        DM_over_rd_th = dc / rd
        DH_over_rd_th = (C_KM_S / hz) / rd
        
        if m['type'] == 'anisotropic':
            chi2 += ((DM_over_rd_th - m['DM_over_rd']) / m['DM_err'])**2
            chi2 += ((DH_over_rd_th - m['DH_over_rd']) / m['DH_err'])**2
        else:  # isotropic DV
            DV = (dc**2 * C_KM_S * z / hz)**(1/3)
            DV_over_rd_th = DV / rd
            chi2 += ((DV_over_rd_th - m['DV_over_rd']) / m['DV_err'])**2
    
    return chi2


def chi2_cc(params, z_cc, H_obs, sigma_H):
    """Chi-squared from Cosmic Chronometer H(z)."""
    H0, Om = params[0], params[1]
    H_th = np.array([H_z(z, H0, Om) for z in z_cc])
    return np.sum(((H_obs - H_th) / sigma_H)**2)


def chi2_planck(params, planck_data):
    """
    Simplified Planck chi-squared using shift parameter R.
    R = sqrt(Omega_m) * H0 * D_A(z*) / c
    """
    H0, Om = params[0], params[1]
    z_star = planck_data['z_star']
    
    # Compute D_A to last scattering
    dc_star = comoving_distance(z_star, H0, Om)
    DA_star = dc_star / (1 + z_star)
    
    # Shift parameter
    R_th = np.sqrt(Om) * H0 * DA_star / C_KM_S
    R_obs = planck_data['params']['R']['value']
    R_err = planck_data['params']['R']['sigma']
    
    return ((R_th - R_obs) / R_err)**2


def chi2_total(params, z_sn, mu_obs, sigma_mu, desi_data, z_cc, H_cc, sigma_Hcc, planck_data,
               weights=(1.0, 1.0, 1.0, 1.0)):
    """Total chi-squared from all probes."""
    w_sn, w_bao, w_cc, w_cmb = weights
    c2 = 0.0
    if w_sn > 0:
        c2 += w_sn * chi2_sn(params, z_sn, mu_obs, sigma_mu)
    if w_bao > 0:
        c2 += w_bao * chi2_bao(params, desi_data)
    if w_cc > 0:
        c2 += w_cc * chi2_cc(params, z_cc, H_cc, sigma_Hcc)
    if w_cmb > 0:
        c2 += w_cmb * chi2_planck(params, planck_data)
    return c2


# ─────────────────────────────────────────────────────────────────────────────
# Main Fitting Routine
# ─────────────────────────────────────────────────────────────────────────────
def fit_lcdm(z_sn, mu_obs, sigma_mu, desi_data, z_cc, H_cc, sigma_Hcc, planck_data):
    """Fit flat ΛCDM to all probes."""
    
    # Parameters: [H0, Om, M_SN_nuisance]
    x0 = [70.0, 0.30, -19.3]
    bounds = [(55, 85), (0.1, 0.6), (-20.5, -18.0)]
    
    def objective(params):
        return chi2_total(params, z_sn, mu_obs, sigma_mu,
                          desi_data, z_cc, H_cc, sigma_Hcc, planck_data)
    
    result = minimize(objective, x0, method='Nelder-Mead',
                      options={'maxiter': 10000, 'xatol': 1e-4, 'fatol': 1e-4})
    
    return result


def compute_bic(chi2, n_params, n_data):
    """Bayesian Information Criterion."""
    return chi2 + n_params * np.log(n_data)


# ─────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Baseline ΛCDM fit")
    parser.add_argument("--plot", action="store_true", help="Generate diagnostic plots")
    args = parser.parse_args()
    
    print("\n🌌 ΛCDM Baseline Fit")
    print("=" * 50)
    
    # Load data
    print("\nLoading datasets...")
    z_sn, mu_obs, sigma_mu = load_pantheon_plus()
    desi_data = load_desi_bao()
    planck_data = load_planck_compressed()
    z_cc, H_cc, sigma_Hcc = load_cc_hz()
    
    n_sn = len(z_sn)
    n_bao = sum(2 if m['type'] == 'anisotropic' else 1 for m in desi_data['measurements'])
    n_cc = len(z_cc)
    n_cmb = 1  # just R
    n_data_total = n_sn + n_bao + n_cc + n_cmb
    
    print(f"  SN Ia:   {n_sn} data points")
    print(f"  BAO:     {n_bao} data points")
    print(f"  CC H(z): {n_cc} data points")
    print(f"  CMB:     {n_cmb} data points (shift parameter)")
    print(f"  Total:   {n_data_total} data points")
    
    # Fit
    print("\nFitting ΛCDM (H₀, Ωm, M_SN)...")
    result = fit_lcdm(z_sn, mu_obs, sigma_mu, desi_data, z_cc, H_cc, sigma_Hcc, planck_data)
    
    H0_best, Om_best, M_best = result.x
    chi2_best = result.fun
    n_params_lcdm = 3  # H0, Om, M
    bic_lcdm = compute_bic(chi2_best, n_params_lcdm, n_data_total)
    dof = n_data_total - n_params_lcdm
    
    print(f"\n{'─'*50}")
    print(f"  ΛCDM Best-fit Results:")
    print(f"  H₀      = {H0_best:.2f} km/s/Mpc")
    print(f"  Ωm      = {Om_best:.4f}")
    print(f"  M_SN    = {M_best:.4f}")
    print(f"  χ²      = {chi2_best:.2f}")
    print(f"  DOF     = {dof}")
    print(f"  χ²/DOF  = {chi2_best/dof:.3f}")
    print(f"  BIC     = {bic_lcdm:.2f}")
    print(f"{'─'*50}")
    
    # Save results
    results = {
        "model": "flat_ΛCDM",
        "params": {
            "H0": float(H0_best),
            "Om": float(Om_best),
            "M_SN": float(M_best),
            "OL": float(1.0 - Om_best),
        },
        "statistics": {
            "chi2": float(chi2_best),
            "dof": int(dof),
            "chi2_per_dof": float(chi2_best / dof),
            "bic": float(bic_lcdm),
            "n_params": n_params_lcdm,
            "n_data": n_data_total,
        },
        "optimizer": {
            "success": bool(result.success),
            "message": result.message if hasattr(result, 'message') else "Nelder-Mead",
        },
        "note": (
            "This is the ΛCDM reference. All transition models are compared against "
            "this baseline using ΔBIC = BIC_model - BIC_ΛCDM. "
            "ΔBIC < -6 = strong evidence for transition model."
        )
    }
    
    out_path = os.path.join(RESULTS_DIR, "lcdm_baseline.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Baseline saved → {out_path}")
    
    # Also save as npz for fast loading by subsequent scripts
    np.savez(os.path.join(RESULTS_DIR, "lcdm_baseline.npz"),
             H0=H0_best, Om=Om_best, M_SN=M_best,
             chi2=chi2_best, bic=bic_lcdm, dof=dof)
    
    if args.plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Hubble diagram
            ax = axes[0]
            z_theory = np.linspace(0.01, 2.5, 500)
            mu_theory = distance_modulus(z_theory, H0_best, Om_best) + M_best
            ax.errorbar(z_sn, mu_obs, yerr=sigma_mu, fmt='.', alpha=0.3, color='gray',
                        label='Pantheon+ SN Ia', markersize=2)
            ax.plot(z_theory, mu_theory, 'r-', lw=2, label=f'ΛCDM (H₀={H0_best:.1f}, Ωm={Om_best:.3f})')
            ax.set_xlabel('Redshift z', fontsize=12)
            ax.set_ylabel('Distance Modulus μ', fontsize=12)
            ax.set_title('Hubble Diagram — ΛCDM Baseline', fontsize=13)
            ax.legend(fontsize=10)
            ax.set_xlim(0, 2.5)
            
            # H(z) from CC
            ax = axes[1]
            z_cc_theory = np.linspace(0.05, 2.1, 300)
            H_theory = [H_z(z, H0_best, Om_best) for z in z_cc_theory]
            ax.errorbar(z_cc, H_cc, yerr=sigma_Hcc, fmt='o', color='steelblue',
                        label='Cosmic Chronometers', capsize=3)
            ax.plot(z_cc_theory, H_theory, 'r-', lw=2, label=f'ΛCDM')
            ax.set_xlabel('Redshift z', fontsize=12)
            ax.set_ylabel('H(z) [km/s/Mpc]', fontsize=12)
            ax.set_title('H(z) — ΛCDM Baseline', fontsize=13)
            ax.legend(fontsize=10)
            
            plt.tight_layout()
            fig_path = os.path.join(FIGURES_DIR, "lcdm_baseline.png")
            plt.savefig(fig_path, dpi=150)
            print(f"  Figure saved → {fig_path}")
        except ImportError:
            print("  (matplotlib not available, skipping plots)")
    
    print(f"\n  Reference BIC for comparison: {bic_lcdm:.2f}")
    print(f"  Any transition model with ΔBIC < -6 beats this baseline.")
    return results


if __name__ == "__main__":
    main()
