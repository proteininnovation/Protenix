#!/usr/bin/env bash
# =============================================================================
# Protenix on NVIDIA Blackwell (sm_120) — reproducible build
# =============================================================================
# Sets up a conda env in which Protenix v2.0.0 runs on RTX PRO 6000 (sm_120).
# Adapted from IPI gnode2's validated install recipe. See BLACKWELL.md.
#
# What this does (see BLACKWELL.md for the "why"):
#   1. cu128 PyTorch (2.7.1) FIRST so pip can't pull a non-Blackwell wheel.
#   2. Protenix 2.0.0 (this fork if run from a checkout, else PyPI).
#   3. CUDA 12.8 toolkit + math-lib dev headers + gcc/g++ 14 (conda-forge).
#   4. A "classic" single-root CUDA_HOME (symlinks) that cpp_extension expects.
#   5. The sm_120 source patch (add ("120","120") to torch_ext_compile.py)
#      — applied idempotently in the *installed* package, in case Protenix was
#        installed from PyPI rather than this patched fork.
#
# Usage:
#   conda activate <your-env>      # or let ENV below create/activate one
#   bash build_blackwell.sh
#
# Env knobs (all optional):
#   ENV        conda env name to create/use   (default: protenix)
#   PYVER      python version                  (default: 3.11)
#   DATAROOT   PROTENIX_ROOT_DIR weights dir   (default: $PWD/.protenix-data)
#   USE_PYPI   1 = force `pip install -U protenix` instead of this checkout
# =============================================================================
set -euo pipefail

ENV="${ENV:-protenix}"
PYVER="${PYVER:-3.11}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATAROOT="${DATAROOT:-$REPO_DIR/.protenix-data}"
USE_PYPI="${USE_PYPI:-0}"

# --- locate a conda/mamba ----------------------------------------------------
if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found on PATH. Install miniforge/mamba first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
CONDA_INSTALL="mamba"; command -v mamba >/dev/null 2>&1 || CONDA_INSTALL="conda"

# --- env ---------------------------------------------------------------------
if ! conda env list | grep -qE "/envs/${ENV}$"; then
  echo ">>> creating conda env '${ENV}' (python ${PYVER})"
  $CONDA_INSTALL create -y -n "$ENV" "python=${PYVER}"
fi
conda activate "$ENV"
ENVP="$(conda info --base)/envs/${ENV}"
python -m pip install --upgrade pip

# --- (1) cu128 torch FIRST (Blackwell-clean) ---------------------------------
echo ">>> installing cu128 PyTorch 2.7.1"
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 \
  --index-url https://download.pytorch.org/whl/cu128

# --- (2) Protenix 2.0.0 ------------------------------------------------------
if [[ "$USE_PYPI" == "1" ]]; then
  echo ">>> installing protenix from PyPI"
  pip install -U protenix
elif [[ -f "$REPO_DIR/setup.py" || -f "$REPO_DIR/pyproject.toml" ]]; then
  echo ">>> installing protenix (editable) from this fork checkout"
  pip install -e "$REPO_DIR"
else
  echo ">>> installing protenix from PyPI (no setup.py in checkout)"
  pip install -U protenix
fi

mkdir -p "$DATAROOT"

# --- (3) CUDA 12.8 toolkit + math-lib dev headers + gcc/g++ 14 ---------------
echo ">>> installing CUDA 12.8 toolchain + gcc/g++ 14 (conda-forge)"
$CONDA_INSTALL install -y -p "$ENVP" -c conda-forge \
  cuda-nvcc=12.8 cuda-cudart-dev=12.8 cuda-cccl=12.8 cuda-libraries-dev=12.8 \
  gcc_linux-64=14 gxx_linux-64=14

# --- (4) classic single-root CUDA_HOME (symlinks) ----------------------------
# conda splits bin vs targets/{include,lib}; torch's cpp_extension wants them
# all under ONE root (bin, include, lib64, nvvm).
CUDAROOT="$ENVP/cudaroot"
echo ">>> building classic CUDA root at $CUDAROOT"
mkdir -p "$CUDAROOT"
ln -sfn "$ENVP/bin"                            "$CUDAROOT/bin"
ln -sfn "$ENVP/nvvm"                           "$CUDAROOT/nvvm"
ln -sfn "$ENVP/targets/x86_64-linux/include"   "$CUDAROOT/include"
ln -sfn "$ENVP/targets/x86_64-linux/lib"       "$CUDAROOT/lib64"

# --- (5) sm_120 source patch (idempotent, applied in installed package) ------
# If you installed from THIS fork, the patch is already in the source tree and
# this is a no-op. If you installed from PyPI, this adds ("120","120") to the
# installed torch_ext_compile.py. Re-run after any `pip -U protenix`.
TEC="$(python - <<'PY'
import os, protenix.model.layer_norm.torch_ext_compile as m
print(os.path.abspath(m.__file__))
PY
)"
echo ">>> ensuring sm_120 in gencode list: $TEC"
if grep -q '("120", "120")' "$TEC"; then
  echo "    already present — no change."
else
  sed -i 's/\(\s*\)("100", "100"),/\1("100", "100"),\n\1("120", "120"),/' "$TEC"
  grep -q '("120", "120")' "$TEC" && echo "    patched." \
    || { echo "ERROR: failed to patch $TEC" >&2; exit 1; }
fi

# --- done: print the runtime env vars ----------------------------------------
GXX="$ENVP/bin/x86_64-conda-linux-gnu-g++"
cat <<EOF

============================================================================
OK: Protenix env '${ENV}' + sm_120 (Blackwell) port ready.

Export these before every run (see BLACKWELL.md):

    export PROTENIX_ROOT_DIR=$DATAROOT
    export CUDA_HOME=$CUDAROOT
    export CUDAHOSTCXX=$GXX

First GPU run JIT-compiles + caches the fast_layer_norm kernel (~2 min).
Then, e.g.:

    protenix predict -i input.json -o out -n protenix_base_default_v1.0.0

Checkpoints download from a Beijing server (tos-cn-beijing.volces.com) into
PROTENIX_ROOT_DIR (~1.4 GB). A killed/partial download yields a corrupt .pt
("failed finding central directory") — delete it and re-download clean.
============================================================================
EOF
