# Hubble Tension as a Cosmological Phase Transition Signal

## Title
Detecting a Transition Redshift in the Hubble Parameter: An Agentic Search for New Physics Beyond ΛCDM

## Keywords
Hubble tension, H₀ tension, cosmological phase transition, dark energy, transition redshift,
Pantheon+ supernovae, DESI BAO, Planck CMB, w(z) dark energy equation of state,
symbolic regression, Bayesian model comparison, late-time cosmology

## TL;DR
We treat the 5σ Hubble tension not as a systematic error but as a physical signal, and use
AI-driven agentic search to discover whether a transition redshift z* exists where H₀ (or
the dark energy equation of state) undergoes a smooth phase-transition-like shift — using
Pantheon+ SN Ia, DESI DR1 BAO, and Planck 2018 CMB data without assuming CPL parametrization.

## Abstract

The Hubble tension — the ~5σ discrepancy between early-universe measurements of H₀ ≈ 67.4
km/s/Mpc (Planck CMB) and late-universe measurements of H₀ ≈ 73.0 km/s/Mpc (SH0ES/Cepheid
distance ladder) — is the most statistically significant unresolved anomaly in modern cosmology.
The standard response has been to attribute this discrepancy to unidentified systematic errors
in one or both measurement pipelines.

This project takes the opposite stance: the tension is a real physical signal indicating a
transition in the expansion history of the universe, occurring at some characteristic redshift
z*. We hypothesize that the universe undergoes a smooth cosmological phase transition —
analogous to the QCD transition or recombination — in which the effective equation of state of
dark energy w(z) departs significantly from w = -1 (ΛCDM) in a localized redshift interval.

Prior work has explored dark energy evolution using the Chevallier-Polarski-Linder (CPL)
parametrization w(z) = w₀ + w_a(z/(1+z)), which is a monotonic functional form incapable of
capturing phase-transition-like behavior. DESI DR1 (2024) has already provided 2.5–3.5σ hints
that w ≠ -1, making this a live and urgent question.

The AI Scientist is ideally positioned to explore this problem because:

1. The hypothesis space (functional forms for w(z), transition profiles, coupling constants) is
   too large for human researchers to exhaustively survey manually.
2. The evaluation metric (Bayesian evidence ratio vs. ΛCDM, χ² improvement, AIC/BIC) is clear
   and computable.
3. The datasets are public and API-accessible (Pantheon+, DESI DR1, Planck 2018).
4. The problem requires iterative model comparison — exactly what agentic tree search excels at.

## Research Questions

1. Does there exist a preferred transition redshift z* at which H₀(z) undergoes a statistically
   significant shift, detectable in combined Pantheon+ + DESI BAO data?

2. What functional class of w(z) — tanh step, sigmoid, polynomial, free spline, or discovered
   via symbolic regression — best fits the combined dataset while providing strong Bayesian
   evidence over ΛCDM?

3. Is the transition redshift z* consistent across independent probes (SN Ia luminosity distance,
   BAO angular diameter distance, CMB distance to last scattering)? Consistency would strongly
   suggest new physics rather than systematics.

4. Can we detect a preferred angular direction (Hubble dipole) in the SN Ia residuals that
   correlates with the transition, as suggested by some dark energy anisotropy models?

## Datasets and Access

### Primary Datasets (all public)

1. **Pantheon+ SN Ia Catalog**
   - 1701 Type Ia supernovae, 0.001 < z < 2.26
   - URL: https://github.com/PantheonPlusSH0ES/DataRelease
   - Files: Pantheon+SH0ES.dat, Pantheon+SH0ES_STAT+SYS.cov
   - Python: `pip install pantheonplus` or direct download

2. **DESI DR1 BAO Data**
   - Baryon Acoustic Oscillation measurements across 6 galaxy tracers
   - URL: https://data.desi.lbl.gov/public/edr/
   - DESI Collaboration (2024), arXiv:2404.03000
   - Key measurements: D_M/r_d, D_H/r_d at z_eff = 0.295, 0.51, 0.706, 0.93, 1.317, 2.33

3. **Planck 2018 CMB**
   - Compressed likelihood: R (shift parameter), l_A (acoustic scale), Ω_b h²
   - URL: https://pla.esac.esa.int/
   - Chen, Huang & Wang (2019) compressed Planck likelihood: arXiv:1808.05724

4. **Hubble Constant Anchors**
   - SH0ES H₀ = 73.04 ± 1.04 (Riess et al. 2022, arXiv:2112.04510)
   - TRGB H₀ = 69.8 ± 1.7 (Freedman et al. 2021)

### Supplementary Datasets

5. **CC (Cosmic Chronometer) H(z) measurements**
   - 31 direct H(z) measurements, 0.07 < z < 1.965
   - Provides model-independent H(z) constraints

6. **Union3 SN Ia compilation** (alternative to Pantheon+)
   - Rubin et al. 2023, arXiv:2311.12098

## Baseline Model

The ΛCDM baseline uses:
- Friedmann equation: H(z)² = H₀² [Ω_m(1+z)³ + Ω_r(1+z)⁴ + Ω_Λ]
- Flat universe: Ω_m + Ω_Λ = 1 (with Ω_r negligible at low z)
- Free parameters: H₀, Ω_m
- Fit to Pantheon+ distance moduli + DESI BAO ratios + Planck shift parameter

The baseline χ²_ΛCDM and BIC_ΛCDM must be computed first as the reference against which all
transition models are compared.

## Hypothesis Space for Agents to Explore

### Family 1: Smooth Transition in w(z)
w(z) = w_∞ + (w_0 - w_∞) / (1 + exp((z - z*)/Δz))

Parameters: w_0 (present EOS), w_∞ (high-z EOS), z* (transition redshift), Δz (width)
ΛCDM recovery: w_0 = w_∞ = -1

### Family 2: Running Hubble Parameter
H₀_eff(z) = H_early + (H_late - H_early) * 0.5 * (1 - tanh((z - z*)/Δz))

Tests whether the "tension" is literally a z-dependent H₀.

### Family 3: Dark Energy Perturbation
ρ_DE(z) = ρ_Λ * (1 + A * exp(-(z - z*)²/(2σ²)))

A Gaussian "bump" in dark energy density at transition redshift z*.

### Family 4: Interacting Dark Energy
ρ_DE evolution with dark matter coupling Q = ξ H ρ_DM.

### Family 5: Free Functional Form (Symbolic Regression)
Use PySR or gplearn to discover the optimal functional form for w(z) from data
without assuming a parametric family.

## Evaluation Metrics

For each model variant, compute:

1. **χ²_total** = χ²_SN + χ²_BAO + χ²_CMB
2. **Δχ²** vs. ΛCDM baseline
3. **ΔBIC** = ΔBIC_model - ΔBIC_ΛCDM (penalizes extra parameters)
4. **Bayes factor** log(K) via nested sampling (ultranest or dynesty)
5. **Tension metric** Q_DMAP between Planck and SH0ES with best-fit model
6. **Transition significance**: Is z* > 3σ from ΛCDM null (z* → ∞ or w* → -1)?

## Success Criteria

- **Tier 1 (Interesting)**: Any w(z) model with ΔBIC < -6 vs. ΛCDM (strong evidence)
- **Tier 2 (Significant)**: Transition redshift z* detected at >3σ significance with consistent
  value across Pantheon+ and DESI subsets independently
- **Tier 3 (Paradigm-shifting)**: Bayes factor log(K) > 5 (decisive evidence) for transition
  model, with z* consistent with theoretical predictions from any new physics model

## Suggested Experiment Progression

### Stage 1: Baseline Fitting
- Implement ΛCDM fitter using scipy.optimize or emcee
- Reproduce published χ² for Pantheon+ alone
- Compute H₀, Ω_m posterior with Planck prior

### Stage 2: CPL Comparison (Literature Reproduction)
- Implement w₀-w_a CPL model
- Reproduce DESI DR1 paper results (ΔBIC ≈ -5 to -8 over ΛCDM)
- Establishes credibility of pipeline

### Stage 3: Transition Model Search
- Grid search over z* ∈ [0.1, 2.0] in steps of 0.05
- For each z*, fit tanh w(z) model, record Δχ², ΔBIC
- Find z* that minimizes χ² — this is the primary discovery target

### Stage 4: Multi-probe Consistency
- Repeat Stage 3 with Pantheon+ only, DESI only, CC H(z) only
- Check if best-fit z* is consistent across probes (key robustness test)

### Stage 5: Symbolic Regression
- Use PySR on residuals from ΛCDM fit
- Allow symbolic discovery of functional form of H(z) departure from ΛCDM
- This is the most open-ended and potentially surprising step

### Stage 6: Hubble Dipole Search (Bonus)
- Use RA/Dec coordinates in Pantheon+ catalog
- Fit dipole component to Hubble residuals
- Test for preferred anisotropy direction

## Related Work

Key papers for literature context (for citation phase):

1. Riess et al. 2022, "A Comprehensive Measurement of the Local Value of H₀", arXiv:2112.04510
2. Planck 2018 VI, "Cosmological parameters", arXiv:1807.06209
3. DESI Collaboration 2024, "DESI 2024 VI: Cosmological Constraints", arXiv:2404.03002
4. Brout et al. 2022, "Pantheon+ Analysis", arXiv:2202.04077
5. Di Valentino et al. 2021, "In the Realm of the Hubble tension", arXiv:2103.01183
6. Poulin et al. 2018, "Early Dark Energy", arXiv:1811.04083
7. Dainotti et al. 2021, "The Hubble Constant Tension with Next Generation Galaxy Surveys", arXiv:2110.02centrales
8. Krishnan et al. 2020, "Is there an early Universe solution to Hubble tension?", arXiv:2002.06044

## Novelty Statement

This work is novel in three ways:

1. **Unconstrained functional search**: Unlike prior work constrained to CPL, we use symbolic
   regression and agentic exploration to discover the functional form of w(z), not just its
   parameters.

2. **Multi-probe consistency test as primary metric**: We treat consistency of z* across
   independent probes as the key discriminant between new physics and systematics — a test
   not systematically performed in prior transition redshift papers.

3. **Agentic hypothesis exploration**: AI Scientist's tree search explores the hypothesis space
   more exhaustively than any human-curated parameter study, potentially discovering models
   that human researchers would not consider.

## Computational Requirements

- Python 3.11+, numpy, scipy, matplotlib, emcee, corner, astropy
- Optional: dynesty (nested sampling), PySR (symbolic regression), ultranest
- RAM: ~8GB sufficient; 64GB available on Mac Mini M4 allows large MCMC chains
- No GPU required (CPU-based MCMC/nested sampling)
- Estimated runtime per model variant: 5–30 minutes on M4
- Full tree search (50 variants): ~24–48 hours

## Output Format

Each experimental run should save:
- `results/run_N/params.npz`: Best-fit parameters and uncertainties
- `results/run_N/chi2.npz`: χ² breakdown by probe
- `results/run_N/bic_comparison.npz`: BIC/AIC vs. ΛCDM
- `results/run_N/posterior.npz`: Full MCMC chain if applicable
- `figures/run_N/`: Hubble diagram, w(z) plot, posterior triangle plot, transition significance plot

## Philosophical Framing

This project embodies a Popperian approach to cosmology: we are not trying to fit the Hubble
tension away with flexible parametrizations. We are asking whether the data *requires* a
transition, and whether that transition has a consistent location across probes. A positive
detection would be the first direct evidence that dark energy is dynamical on cosmological
timescales — and would reopen every question about the ultimate fate of the universe.

The spirit of the project is Einstein's: take the anomaly seriously. The perihelion of Mercury
was 43 arcseconds. The Hubble tension is 5σ. Both are "small" numbers that changed everything.
## Compute Environment (Apple M4 Pro — read this carefully)

This project runs on an Apple Mac Mini M4 Pro with 64GB unified memory.
The hardware differs significantly from a Linux/NVIDIA server. Agents must
write code that exploits this architecture explicitly. The following
instructions are mandatory for all generated experiment code.

### CPU: 8 performance cores

Use Python `multiprocessing` or `joblib` with exactly `n_jobs=8` (or
`n_jobs=-1` which resolves to 12 total; prefer `n_jobs=8` to target P-cores
only). Do NOT use `n_jobs=1` or sequential loops for any operation that can
be parallelized.

For MCMC (emcee), always use a multiprocessing pool:

```python
from multiprocessing import Pool
import os

N_WORKERS = int(os.environ.get("EMCEE_NUM_WORKERS", 8))

with Pool(N_WORKERS) as pool:
    sampler = emcee.EnsembleSampler(
        nwalkers, ndim, log_prob_fn,
        pool=pool
    )
    sampler.run_mcmc(p0, nsteps, progress=True)
```

For nested sampling (dynesty), always use:

```python
import dynesty
from multiprocessing import Pool

N_WORKERS = int(os.environ.get("DYNESTY_NUM_WORKERS", 8))

with Pool(N_WORKERS) as pool:
    sampler = dynesty.DynamicNestedSampler(
        log_likelihood, prior_transform, ndim,
        pool=pool, queue_size=N_WORKERS
    )
    sampler.run_nested(print_progress=True)
```

For parameter grid scans (e.g. scanning z* in [0.1, 2.0]):

```python
from joblib import Parallel, delayed
import numpy as np

z_star_grid = np.linspace(0.1, 2.0, 80)

results = Parallel(n_jobs=8, backend="loky")(
    delayed(fit_transition_model)(z_star, data)
    for z_star in z_star_grid
)
```

### GPU: 16-core Metal GPU via PyTorch MPS

PyTorch operations can run on the M4 GPU using the MPS backend. Use it for:
matrix operations, symbolic regression (PySR), and any neural network
components. Always check availability and fall back gracefully:

```python
import torch

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

# Move tensors to MPS
tensor = torch.tensor(data, dtype=torch.float32).to(device)
```

### PySR (symbolic regression) — GPU via MPS

When using PySR for discovering the functional form of w(z), enable
multithreading and Julia parallelism:

```python
from pysr import PySRRegressor

model = PySRRegressor(
    niterations=200,
    populations=24,          # 3× num P-cores: Julia distributes across threads
    procs=8,                 # one process per P-core
    multithreading=True,
    model_selection="best",
    elementwise_loss="L2DistLoss()",
    binary_operators=["+", "-", "*", "/", "^"],
    unary_operators=["exp", "log", "tanh", "sqrt", "cos"],
    extra_sympy_mappings={},
    verbosity=1,
)
model.fit(z_values.reshape(-1, 1), w_values)
```

### numpy / scipy: Accelerate BLAS

On macOS with Apple Silicon, numpy links to Apple's Accelerate framework
(vecLib), which is already multi-threaded. Do NOT wrap numpy operations in
manual thread pools — Accelerate handles this internally. The environment
variable `VECLIB_MAXIMUM_THREADS=8` (set in m4pro_env.sh) is sufficient.

### Memory: 64GB unified pool

All data (Pantheon+ covariance matrix: 1701×1701 float64 ≈ 22MB, MCMC
chains of 10M steps × 3 params × 8 walkers ≈ 2GB) fits comfortably in
RAM. Do NOT use memory-mapped files or chunked loading — load everything
into RAM at startup and keep it resident for the full run. This eliminates
I/O bottlenecks during MCMC.

```python
# Load full covariance matrix into RAM at startup
import numpy as np

COV = np.load("data/pantheon_plus/covariance.npz")["cov"]  # keep in RAM
SN_DATA = np.load("data/pantheon_plus/sn_data.npz")        # keep in RAM
# Do not reload inside the likelihood function loop
```

### Timeout awareness

Each experimental node has a 7200-second (2 hour) timeout. Structure your
experiment.py so that:
1. Data loading and baseline fit complete in < 5 minutes.
2. The grid scan (z* search) completes in < 30 minutes using n_jobs=8.
3. Full MCMC for the best model completes in < 60 minutes with Pool(8).
4. Nested sampling (Bayes factors) completes in < 45 minutes with Pool(8).
5. Plotting and results saving complete in < 10 minutes.

Always checkpoint intermediate results with `np.savez()` so a timeout does
not lose all progress.

### Do NOT use

- `torch.cuda` or `CUDA_VISIBLE_DEVICES` — there is no NVIDIA GPU
- `multiprocessing.set_start_method("fork")` — use "spawn" on macOS
- Threading with Python's GIL-bound threads for CPU-bound work — use
  `multiprocessing` or `joblib` instead
- `concurrent.futures.ThreadPoolExecutor` for numerical computation
