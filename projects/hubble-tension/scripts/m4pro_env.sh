#!/bin/bash
# m4pro_env.sh — Source this before running AI-Scientist-v2 on the M4 Pro
#
#   source scripts/m4pro_env.sh
#
# This sets CPU threading, enables Metal/MPS for GPU work, and
# configures Python multiprocessing to use all 8 P-cores.

echo "🔧 Configuring M4 Pro compute environment..."

# ── CPU: direct all BLAS/LAPACK to 8 P-cores ──────────────────────────────
# numpy, scipy, emcee, dynesty all route through Accelerate (Apple's BLAS)
# These vars tell it to use 8 threads, one per P-core.
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8           # if any MKL-linked lib sneaks in
export OPENBLAS_NUM_THREADS=8
export VECLIB_MAXIMUM_THREADS=8    # Apple Accelerate framework (numpy on macOS)
export NUMEXPR_NUM_THREADS=8

# ── Python multiprocessing ────────────────────────────────────────────────
# joblib, multiprocessing, concurrent.futures default to os.cpu_count()
# which returns 12 (all cores). But P-cores are ~3× faster; keep at 8
# to avoid thrashing with E-cores during heavy MCMC.
export JOBLIB_NUM_THREADS=8

# ── GPU: enable PyTorch Metal Performance Shaders ─────────────────────────
# PyTorch uses MPS (Metal) on Apple Silicon for GPU acceleration.
# PySR (symbolic regression) and JAX-metal use this path too.
export PYTORCH_ENABLE_MPS_FALLBACK=1   # fall back to CPU for unsupported ops
# No CUDA_VISIBLE_DEVICES — that's for NVIDIA only.

# ── JAX: route to Metal backend ───────────────────────────────────────────
# If you install jax-metal: pip install jax-metal
export JAX_PLATFORMS=metal         # or "cpu" to force CPU-only

# ── emcee: tell it the pool size explicitly ───────────────────────────────
# emcee uses multiprocessing.Pool; this is picked up by our experiment code.
export EMCEE_NUM_WORKERS=8

# ── dynesty: nested sampling parallelism ──────────────────────────────────
export DYNESTY_NUM_WORKERS=8

# ── AI-Scientist-v2: copy config into place ───────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
AI_SCIENTIST_ROOT="${AI_SCIENTIST_ROOT:-$HOME/AI-Scientist-v2}"

if [ -f "$PROJECT_ROOT/bfts_config_m4pro.yaml" ]; then
    cp "$PROJECT_ROOT/bfts_config_m4pro.yaml" "$AI_SCIENTIST_ROOT/bfts_config.yaml"
    echo "  ✓ Copied bfts_config_m4pro.yaml → $AI_SCIENTIST_ROOT/bfts_config.yaml"
fi

# ── Verify ────────────────────────────────────────────────────────────────
echo ""
echo "  CPU threads : OMP=$OMP_NUM_THREADS  VECLIB=$VECLIB_MAXIMUM_THREADS"
echo "  GPU backend : PYTORCH_ENABLE_MPS_FALLBACK=$PYTORCH_ENABLE_MPS_FALLBACK"
echo "  JAX         : JAX_PLATFORMS=$JAX_PLATFORMS"
echo "  emcee pool  : EMCEE_NUM_WORKERS=$EMCEE_NUM_WORKERS"
echo ""

# Quick sanity check
python3 -c "
import multiprocessing, os
print(f'  Python sees  : {multiprocessing.cpu_count()} logical CPUs')
try:
    import torch
    print(f'  PyTorch MPS  : {torch.backends.mps.is_available()}')
except ImportError:
    print('  PyTorch      : not installed')
try:
    import numpy as np
    a = np.random.randn(1000, 1000)
    _ = a @ a.T
    print('  numpy BLAS   : OK (Accelerate)')
except Exception as e:
    print(f'  numpy error  : {e}')
" 2>/dev/null || true

echo ""
echo "✅ Environment ready. Now run:"
echo ""
echo "   cd $AI_SCIENTIST_ROOT"
echo "   python launch_scientist_bfts.py \\"
echo "     --load_ideas \"ai_scientist/ideas/hubble_tension_phase_transition.json\" \\"
echo "     --load_code \\"
echo "     --add_dataset_ref \\"
echo "     --model_writeup claude-sonnet-4-20250514 \\"
echo "     --model_citation gpt-4o-2024-11-20 \\"
echo "     --model_review gpt-4o-2024-11-20 \\"
echo "     --model_agg_plots o3-mini-2025-01-31 \\"
echo "     --num_cite_rounds 20"
echo ""
