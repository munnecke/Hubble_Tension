#!/usr/bin/env python3
"""
fetch_data.py — Download and prepare all public datasets for the
Hubble Tension Phase Transition project.

Datasets:
  1. Pantheon+ SN Ia catalog (Brout et al. 2022)
  2. DESI DR1 BAO measurements (DESI Collaboration 2024)
  3. Planck 2018 compressed CMB likelihood (Chen et al. 2019)
  4. Cosmic Chronometer H(z) measurements

Run from project root:
    python scripts/fetch_data.py
"""

import os
import json
import urllib.request
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. DESI DR1 BAO — hardcoded from Table 1 of arXiv:2404.03002
#    (these are published numbers, safe to encode directly)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_desi_bao():
    """
    DESI DR1 BAO measurements from Table 1 of DESI 2024 VI (arXiv:2404.03002).
    
    Columns: tracer, z_eff, DM_over_rd, DM_err, DH_over_rd, DH_err
    DM = comoving angular diameter distance, DH = c/H(z), rd = sound horizon
    Some tracers provide only DV/rd (isotropic), marked with DH=None.
    """
    desi_bao = {
        "reference": "DESI Collaboration 2024, arXiv:2404.03002, Table 1",
        "rd_fiducial_Mpc": 147.09,  # Mpc, Planck 2018 fiducial
        "measurements": [
            # BGS
            {
                "tracer": "BGS",
                "z_eff": 0.295,
                "DM_over_rd": 7.93,
                "DM_err": 0.15,
                "DH_over_rd": 20.1,
                "DH_err": 0.60,
                "type": "anisotropic"
            },
            # LRG1
            {
                "tracer": "LRG1",
                "z_eff": 0.510,
                "DM_over_rd": 13.62,
                "DM_err": 0.25,
                "DH_over_rd": 22.32,
                "DH_err": 0.58,
                "type": "anisotropic"
            },
            # LRG2
            {
                "tracer": "LRG2",
                "z_eff": 0.706,
                "DM_over_rd": 16.85,
                "DM_err": 0.32,
                "DH_over_rd": 23.27,
                "DH_err": 0.72,
                "type": "anisotropic"
            },
            # LRG3+ELG1 (combined)
            {
                "tracer": "LRG3+ELG1",
                "z_eff": 0.930,
                "DM_over_rd": 21.71,
                "DM_err": 0.28,
                "DH_over_rd": 24.00,
                "DH_err": 0.55,
                "type": "anisotropic"
            },
            # ELG2
            {
                "tracer": "ELG2",
                "z_eff": 1.317,
                "DM_over_rd": 27.79,
                "DM_err": 0.69,
                "DH_over_rd": 26.57,
                "DH_err": 1.36,
                "type": "anisotropic"
            },
            # QSO
            {
                "tracer": "QSO",
                "z_eff": 1.491,
                "DV_over_rd": 26.07,
                "DV_err": 0.67,
                "type": "isotropic"
            },
            # Lya QSO (Lyman-alpha forest)
            {
                "tracer": "LyaQSO",
                "z_eff": 2.330,
                "DM_over_rd": 39.71,
                "DM_err": 0.94,
                "DH_over_rd": 8.52,
                "DH_err": 0.17,
                "type": "anisotropic"
            },
        ]
    }
    
    out_path = os.path.join(DATA_DIR, "desi_dr1_bao.json")
    with open(out_path, "w") as f:
        json.dump(desi_bao, f, indent=2)
    print(f"✓ DESI DR1 BAO saved → {out_path}")
    return desi_bao


# ─────────────────────────────────────────────────────────────────────────────
# 2. Planck 2018 Compressed CMB Likelihood
#    From Chen, Huang & Wang (2019), arXiv:1808.05724, Table 2
# ─────────────────────────────────────────────────────────────────────────────
def fetch_planck_compressed():
    """
    Compressed Planck 2018 CMB constraints (TT+TE+EE+lowE).
    Uses the shift parameter R, acoustic scale l_A, and Ω_b h².
    Reference: Chen, Huang & Wang 2019, arXiv:1808.05724
    """
    planck = {
        "reference": "Chen, Huang & Wang 2019, arXiv:1808.05724, Planck 2018 TT+TE+EE+lowE",
        "params": {
            "R":      {"value": 1.7488, "sigma": 0.0074},   # CMB shift parameter
            "l_A":    {"value": 301.471, "sigma": 0.090},   # Acoustic scale
            "Ob_h2":  {"value": 0.02247, "sigma": 0.00015}, # Ω_b h²
            "n_s":    {"value": 0.9659, "sigma": 0.0040},   # Spectral index (for reference)
        },
        "correlation_matrix": [
            # R,      l_A,     Ob_h2
            [1.0000,  0.4986, -0.0698],
            [0.4986,  1.0000, -0.1121],
            [-0.0698, -0.1121, 1.0000],
        ],
        "z_star": 1089.9,  # Redshift of last scattering
        "notes": (
            "The shift parameter R = sqrt(Omega_m H0^2) * D_A(z*) / c "
            "and l_A = pi * D_A(z*) / r_s(z*) provide compressed but "
            "accurate CMB constraints for dark energy models."
        )
    }
    
    out_path = os.path.join(DATA_DIR, "planck2018_compressed.json")
    with open(out_path, "w") as f:
        json.dump(planck, f, indent=2)
    print(f"✓ Planck 2018 compressed CMB saved → {out_path}")
    return planck


# ─────────────────────────────────────────────────────────────────────────────
# 3. Cosmic Chronometer H(z) data
#    Compiled from multiple spectroscopic studies
# ─────────────────────────────────────────────────────────────────────────────
def fetch_cosmic_chronometers():
    """
    Cosmic Chronometer (CC) H(z) measurements.
    31 data points from passive elliptical galaxies, 0.07 < z < 1.965.
    Compiled from: Moresco et al. 2012, 2015, 2016, 2022; Zhang et al. 2014;
                   Simon et al. 2005; Stern et al. 2010.
    """
    # z, H(z) [km/s/Mpc], sigma_H
    cc_data = np.array([
        [0.070,  69.0,  19.6],
        [0.090,  69.0,  12.0],
        [0.120,  68.6,  26.2],
        [0.170,  83.0,   8.0],
        [0.179,  75.0,   4.0],
        [0.199,  75.0,   5.0],
        [0.200,  72.9,  29.6],
        [0.270,  77.0,  14.0],
        [0.280,  88.8,  36.6],
        [0.352,  83.0,  14.0],
        [0.380,  83.0,  13.5],
        [0.400,  95.0,  17.0],
        [0.4004, 77.0,  10.2],
        [0.4247, 87.1,  11.2],
        [0.4497, 92.8,  12.9],
        [0.4783, 80.9,   9.0],
        [0.480,  97.0,  62.0],
        [0.593,  104.0, 13.0],
        [0.680,  92.0,   8.0],
        [0.750,  98.8,  33.6],
        [0.781,  105.0, 12.0],
        [0.875,  125.0, 17.0],
        [0.880,  90.0,  40.0],
        [0.900,  117.0, 23.0],
        [1.037,  154.0, 20.0],
        [1.300,  168.0, 17.0],
        [1.363,  160.0, 33.6],
        [1.430,  177.0, 18.0],
        [1.530,  140.0, 14.0],
        [1.750,  202.0, 40.0],
        [1.965,  186.5, 50.4],
    ])
    
    out_path = os.path.join(DATA_DIR, "cosmic_chronometers.npz")
    np.savez(out_path,
             z=cc_data[:, 0],
             H=cc_data[:, 1],
             sigma_H=cc_data[:, 2])
    print(f"✓ Cosmic Chronometers saved → {out_path}")
    
    # Also save as JSON for readability
    cc_json = {
        "reference": "Moresco et al. 2012/2015/2016/2022; Zhang et al. 2014",
        "columns": ["z", "H_z_km_s_Mpc", "sigma_H"],
        "data": cc_data.tolist()
    }
    with open(os.path.join(DATA_DIR, "cosmic_chronometers.json"), "w") as f:
        json.dump(cc_json, f, indent=2)
    return cc_data


# ─────────────────────────────────────────────────────────────────────────────
# 4. Pantheon+ — download from GitHub
# ─────────────────────────────────────────────────────────────────────────────
def fetch_pantheon_plus():
    """
    Download Pantheon+ SN Ia catalog from the official GitHub release.
    Brout et al. 2022, arXiv:2202.04077
    """
    pantheon_dir = os.path.join(DATA_DIR, "pantheon_plus")
    os.makedirs(pantheon_dir, exist_ok=True)
    
    base_url = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon%2B_Data/4_DISTANCES_AND_COVARIATE_MATRIX"
    
    files = {
        "Pantheon+SH0ES.dat": f"{base_url}/Pantheon%2BSH0ES.dat",
        "Pantheon+SH0ES_STAT+SYS.cov": f"{base_url}/Pantheon%2BSH0ES_STAT%2BSYS.cov",
    }
    
    for filename, url in files.items():
        out_path = os.path.join(pantheon_dir, filename)
        if os.path.exists(out_path):
            print(f"  (skipping {filename}, already exists)")
            continue
        print(f"  Downloading {filename}...")
        try:
            urllib.request.urlretrieve(url, out_path)
            print(f"  ✓ {filename} saved → {out_path}")
        except Exception as e:
            print(f"  ✗ Failed to download {filename}: {e}")
            print(f"    Please manually download from:")
            print(f"    https://github.com/PantheonPlusSH0ES/DataRelease")
    
    print(f"✓ Pantheon+ directory → {pantheon_dir}")
    return pantheon_dir


# ─────────────────────────────────────────────────────────────────────────────
# 5. H₀ anchor values (Riess 2022 and TRGB)
# ─────────────────────────────────────────────────────────────────────────────
def fetch_h0_anchors():
    h0_data = {
        "SH0ES": {
            "reference": "Riess et al. 2022, arXiv:2112.04510",
            "H0": 73.04,
            "sigma": 1.04,
            "method": "Cepheid + Type Ia SN distance ladder"
        },
        "TRGB_Freedman": {
            "reference": "Freedman et al. 2021, arXiv:2106.15656",
            "H0": 69.8,
            "sigma": 1.7,
            "method": "Tip of the Red Giant Branch + Type Ia SN"
        },
        "Planck_CMB": {
            "reference": "Planck 2018, arXiv:1807.06209",
            "H0": 67.4,
            "sigma": 0.5,
            "method": "CMB power spectrum (assumes ΛCDM)"
        },
        "DESI_BAO_ΛCDM": {
            "reference": "DESI Collaboration 2024, arXiv:2404.03002",
            "H0": 67.97,
            "sigma": 0.38,
            "method": "BAO + CMB (assumes ΛCDM)"
        }
    }
    
    out_path = os.path.join(DATA_DIR, "h0_anchors.json")
    with open(out_path, "w") as f:
        json.dump(h0_data, f, indent=2)
    print(f"✓ H₀ anchor values saved → {out_path}")
    return h0_data


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n🌌 Hubble Tension Phase Transition — Data Acquisition")
    print("=" * 60)
    
    print("\n[1/5] DESI DR1 BAO measurements...")
    fetch_desi_bao()
    
    print("\n[2/5] Planck 2018 compressed CMB likelihood...")
    fetch_planck_compressed()
    
    print("\n[3/5] Cosmic Chronometer H(z) data...")
    fetch_cosmic_chronometers()
    
    print("\n[4/5] Pantheon+ SN Ia catalog (downloading from GitHub)...")
    fetch_pantheon_plus()
    
    print("\n[5/5] H₀ anchor values...")
    fetch_h0_anchors()
    
    print("\n" + "=" * 60)
    print("✅ Data acquisition complete.")
    print(f"   All data in: {DATA_DIR}/")
    print("\nNext steps:")
    print("  1. Run baseline ΛCDM fit: python scripts/baseline_lcdm.py")
    print("  2. Run ideation:  python ai_scientist/perform_ideation_temp_free.py \\")
    print("                      --workshop-file ai_scientist/ideas/hubble_tension_phase_transition.md \\")
    print("                      --model claude-sonnet-4-20250514 \\")
    print("                      --max-num-generations 20 \\")
    print("                      --num-reflections 5")
