# Protenix on NVIDIA Blackwell (sm_120) — IPI internal fork

This branch (`blackwell`) makes **Protenix** run on NVIDIA Blackwell / RTX PRO 6000 (`sm_120`).
It is based on upstream **`bytedance/Protenix` tag `v2.0.0`** (commit `2475421`, `protenix/version.py`
== `2.0.0`), i.e. the exact release that PyPI `protenix==2.0.0` is built from.

**Validated end-to-end 2026-07-03 on IPI gnode2**: a real fold of a protein complex produced 5 ranked
`.cif` structures; model forward ~2.4 s on a single RTX PRO 6000.

Unlike Proteina, this port needs only **one source-code change**. Everything else is *environmental*
(the CUDA toolchain and a few runtime env vars) and is captured in
[`build_blackwell.sh`](build_blackwell.sh) — nothing else in the tree is touched.

## The source patch (vs upstream v2.0.0)

**`protenix/model/layer_norm/torch_ext_compile.py`** — add `("120", "120")` to the hardcoded
`_wanted` gencode list, immediately after `("100", "100")`:

```python
    _wanted = [
        ("70", "70"),
        ("80", "80"),
        ("86", "86"),
        ("89", "89"),
        ("90", "90"),
        ("100", "100"),
        ("120", "120"),   # <-- added: sm_120 (Blackwell / RTX PRO 6000)
    ]
```

**Why it's mandatory.** Protenix's `fast_layer_norm` CUDA kernel is JIT-compiled at **import time**
via `torch.utils.cpp_extension.load`, with **no PyTorch fallback** — `import protenix` fails outright
if the kernel doesn't build for the current card. Upstream's `_wanted` list tops out at
`compute_100`, so on an `sm_120` card no `sm_120` cubin **and** no `compute_120` PTX is emitted, and
the loaded module raises **`no kernel image is available for execution on the device`**. Adding
`("120", "120")` is enough: the entry flows through both the `-gencode arch=compute_120,code=sm_120`
flags and the dynamically-built `TORCH_CUDA_ARCH_LIST`, so the kernel is compiled natively for these
cards. (Verified in a dev env: the kernel compiles for `sm_120` and matches `torch.nn.LayerNorm` to
~1e-7, and the full `protenix` CLI imports.)

> Note: the v2.0.0 file first queries `nvcc --list-gpu-arch` and only keeps `_wanted` entries that
> nvcc reports as supported. That gate is *necessary but not sufficient* — the arch must also be in
> `_wanted`. This is why a modern CUDA toolkit alone does **not** fix it; the source list is the wall.

When installing from PyPI (`pip install -U protenix`) instead of this fork, re-apply the same one-line
change after every upgrade — `build_blackwell.sh` does this idempotently.

## Environment (why a stock install doesn't run on these cards)

The `fast_layer_norm` kernel compiles at import, so a working **CUDA build toolchain** must be present
*before* you ever import Protenix — and it must be new enough to know about `sm_120`:

1. **cu128 PyTorch** — `torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1` from the
   `download.pytorch.org/whl/cu128` index. Install this **first** so pip cannot pull a non-Blackwell
   wheel. Protenix's own `cuequivariance` kernels ship prebuilt for cu12x (no compile needed).
2. **CUDA 12.8 toolkit + math-lib dev headers** — `cuda-nvcc`, `cuda-cudart-dev`, `cuda-cccl`,
   `cuda-libraries-dev`, all pinned to `12.8` (conda-forge). Torch's extension headers pull in
   `cublas.h` / `cusparse.h` / …, so the math-lib **dev** package is required, not just nvcc.
3. **gcc/g++ 14 as the nvcc host compiler** — `gcc_linux-64=14 gxx_linux-64=14`. nvcc 12.8 **rejects**
   gnode2's system gcc 15 (`unsupported GNU version`), so the conda g++14 must be passed as the host
   compiler at compile time via `CUDAHOSTCXX`.
4. **A "classic" CUDA_HOME root** — conda-forge splits the toolkit across `$PREFIX/bin` (nvcc) and
   `$PREFIX/targets/x86_64-linux/{include,lib}`, but `cpp_extension` expects the old single-root
   layout (`$ROOT/bin`, `$ROOT/include`, `$ROOT/lib64`, `$ROOT/nvvm`). `build_blackwell.sh` builds a
   `cudaroot/` of symlinks and points `CUDA_HOME` at it.

### Runtime env vars (export before every run)

```bash
export CUDA_HOME=<classic cudaroot>                       # single-root toolkit so the kernel builds for sm_120
export CUDAHOSTCXX=<conda>/bin/x86_64-conda-linux-gnu-g++  # gcc-14 host compiler (nvcc 12.8 rejects gcc 15)
export PROTENIX_ROOT_DIR=<weights dir>                    # where checkpoints + CCD cache live
```

The **first** GPU run compiles and caches the kernel (~2 min); subsequent runs reuse the cache and are
fast. MSA is ON by default in server mode; a typical prediction call:

```bash
protenix predict -i input.json -o out -n protenix_base_default_v1.0.0
```

## Checkpoints — gotcha

Protenix downloads model weights on first use from a **Beijing server** (`tos-cn-beijing.volces.com`)
into `PROTENIX_ROOT_DIR`. A **killed or partial download leaves a corrupt `.pt`** that later fails at
load with **`PytorchStreamReader failed reading zip archive: failed finding central directory`**. If
you see that, delete the truncated checkpoint and re-download clean (~1.4 GB, ~88 s on gnode2). Let the
first download finish before Ctrl-C'ing.

## Verified

- Upstream base: `bytedance/Protenix` **`v2.0.0`** (commit `2475421`), `__version__ == "2.0.0"`.
- `torch 2.7.1+cu128` on `sm_120`; `fast_layer_norm` compiles natively for `sm_120` (≈1e-7 vs
  `torch.nn.LayerNorm`); full `protenix` CLI imports.
- Real fold → **5 ranked `.cif` structures**; model forward ≈ **2.4 s** on one RTX PRO 6000
  (gnode2, 2026-07-03).

## Scope

Internal fork for IPI hardware, version-controlled alongside the other IPI Blackwell forks. **Not**
submitted upstream (by choice). Adds only the single source patch above, this `BLACKWELL.md`, and
`build_blackwell.sh`; the rest of the tree is stock upstream v2.0.0.
