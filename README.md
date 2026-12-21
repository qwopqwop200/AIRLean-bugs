# AIRLean-bugs

[![CI](https://github.com/qwopqwop200/AIRLean-bugs/actions/workflows/ci.yml/badge.svg)](https://github.com/qwopqwop200/AIRLean-bugs/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Standalone reproduction scripts, patches, and triage notes for public upstream Metal GPU kernel bugs and archived investigations from [AIRLean](https://github.com/qwopqwop200/AIRLean).

See [AIRLean `BUGS.md`](https://github.com/qwopqwop200/AIRLean/blob/main/BUGS.md) for the full table of public upstream bugs (with AIRLean tiers, status, and upstream issue/PR links).

## Contents

This repository holds only **public upstream bugs** (never unreleased or private bugs; see [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md) and [AIRLean `.github/CONTRIBUTING.md`](https://github.com/qwopqwop200/AIRLean/blob/main/.github/CONTRIBUTING.md)) and archived non-bug investigations kept as regression evidence.

### Public upstream bugs (21)

| Folder | Target | Repro | Summary |
|---|---|---|---|
| [`ggml-metal-diag-dst-stride-wrong-output/`](ggml-metal-diag-dst-stride-wrong-output/NOTES.md) | llama.cpp / ggml | `run.sh` + `repro_diag.c` + `fix.patch` (no `repro.py`) | Metal `DIAG` writes rows with source stride `nb01` instead of `nb1`, giving wrong output and OOB writes. |
| [`ggml-metal-solve-tri-threadgroup-memory-over-64k/`](ggml-metal-solve-tri-threadgroup-memory-over-64k/NOTES.md) | llama.cpp / ggml | `run.sh` + `repro_solve_tri.c` (no `repro.py`) | Metal `SOLVE_TRI` with `n > 2048` exceeds 64 KiB threadgroup memory and returns `inf`/`NaN`. |
| [`mlx-depthwise-conv1d-high-padding/`](mlx-depthwise-conv1d-high-padding/NOTES.md) | MLX | `repro.py` | Depthwise `conv1d` with high-only padding reads past the sequence and input buffer. |
| [`mlx-fp-gather-qmm-loader-column-oob/`](mlx-fp-gather-qmm-loader-column-oob/NOTES.md) | MLX | `repro.py` | `nvfp4` `gather_qmm` over-reads `w` and `scales` columns in partial 32-wide tiles. |
| [`mlx-fp-quantized-loader-column-oob/`](mlx-fp-quantized-loader-column-oob/NOTES.md) | MLX | `repro.py` | `nvfp4` `quantized_matmul` over-reads `w` and `scales` columns in partial 32-wide tiles. |
| [`mlx-gather-qmm-sorted-broadcast-x/`](mlx-gather-qmm-sorted-broadcast-x/NOTES.md) | MLX | `repro.py` | `gather_qmm(..., sorted_indices=True)` ignores broadcasting of `x` against `rhs_indices`. |
| [`mlx-irfft-bluestein-dc-imag/`](mlx-irfft-bluestein-dc-imag/NOTES.md) | MLX | `repro.py` | Bluestein `irfft` keeps `Im(X[0])`, giving wrong `irfft` and `rfft` gradients. |
| [`mlx-matmul-negative-batch-stride/`](mlx-matmul-negative-batch-stride/NOTES.md) | MLX | `repro.py` | `matmul` / `addmm` / `gather_mm` wrap negative batch strides in 32-bit unsigned indexing. |
| [`mlx-norm-weight-negative-stride/`](mlx-norm-weight-negative-stride/NOTES.md) | MLX | `repro.py` | `rms_norm` / `layer_norm` with negative-stride weight or bias read past the buffer. |
| [`mlx-scan-exclusive-inplace/`](mlx-scan-exclusive-inplace/NOTES.md) | MLX | `repro.py` | Exclusive scans on non-contiguous views overwrite the next block in place. |
| [`mlxlm-kl-js-loss-threadgroup-race/`](mlxlm-kl-js-loss-threadgroup-race/NOTES.md) | mlx-lm | `repro.py` | Fused KL / JS divergence kernels have a threadgroup-memory race. |
| [`mlxlm-ssm-kernel-state-size-not-multiple-of-32/`](mlxlm-ssm-kernel-state-size-not-multiple-of-32/NOTES.md) | mlx-lm | `repro.py` | Mamba2 decode kernel drops state elements when state size is not a multiple of 32. |
| [`tinygrad-assign-shift-inplace-race/`](tinygrad-assign-shift-inplace-race/NOTES.md) | tinygrad | `repro.py` | In-place assign from a shifted view of the same tensor races on Metal. |
| [`tinygrad-metal-bf16-floor-compile-error/`](tinygrad-metal-bf16-floor-compile-error/NOTES.md) | tinygrad | `repro.py` | Metal bfloat16 `floor` / `ceil` / `round` / `%` / `//` fail to compile. |
| [`torch-ctc_loss-half-mean-reduction/`](torch-ctc_loss-half-mean-reduction/NOTES.md) | PyTorch MPS | `repro.py` | `F.ctc_loss` with `float16`/`bfloat16` `log_probs` fails for `reduction='mean'`. |
| [`torch-embedding-bag-off-by-one/`](torch-embedding-bag-off-by-one/NOTES.md) | PyTorch MPS | `repro.py` | `embedding_bag` off-by-one index bounds check reads past the weight tensor. |
| [`torch-float-cas-signed-zero/`](torch-float-cas-signed-zero/NOTES.md) | PyTorch MPS | `repro.py` | `float32` `scatter_reduce` / `index_reduce` lose updates at signed zeros (`-0.0`/`+0.0`). |
| [`torch-hardtanh-backward-boundary/`](torch-hardtanh-backward-boundary/NOTES.md) | PyTorch MPS | `repro.py` | `hardtanh` / `relu6` backward passes gradients at the clamp boundaries. |
| [`torch-inductor-mps-argmax-ties-dynamic/`](torch-inductor-mps-argmax-ties-dynamic/NOTES.md) | PyTorch MPS | `repro.py` | `torch.compile` dynamic-shape `argmax`/`argmin` returns a later index on ties. |
| [`torch-max_pool2d-backward-restrides-saved-indices/`](torch-max_pool2d-backward-restrides-saved-indices/NOTES.md) | PyTorch MPS | `repro.py` | `max_pool2d` backward restrides the caller's saved `indices` tensor in place. |
| [`torch-remainder-floor-formula/`](torch-remainder-floor-formula/NOTES.md) | PyTorch MPS | `repro.py` | Floating-point `torch.remainder` uses `x - y * floor(x / y)`, failing on large quotients and `inf`. |

### Archived non-bug / convention / false-positive investigations (7)

Kept as regression evidence for why AIRLean does not report these cases as Metal kernel bugs:

| Folder | Classification | Repro | Summary |
|---|---|---|---|
| [`ggml-tbo-get-set-rows-recorded-failures/`](ggml-tbo-get-set-rows-recorded-failures/NOTES.md) | Not reproduced | `rerun.py` (requires AIRLean) | Transient GPU command-buffer error; did not reproduce on rerun. |
| [`mlx-logsumexp-f16-multiaxis/`](mlx-logsumexp-f16-multiaxis/NOTES.md) | Not a Metal bug | Notes only | Library numerics on both CPU and GPU for multi-axis `float16` `logsumexp` (> 65504 elements). |
| [`mlx-logsumexp-nan-with-inf/`](mlx-logsumexp-nan-with-inf/NOTES.md) | Convention | `repro.py` | Backend-independent MLX NaN/±inf algorithm choice (shared by CPU). |
| [`mlx-nvfp4-cpu-quantize-odd-word-count/`](mlx-nvfp4-cpu-quantize-odd-word-count/NOTES.md) | CPU-stream limit | `repro.py` | MLX CPU `quantize` requires `rows * K % 32 == 0`. |
| [`torch-argmax-subnormal-ftz/`](torch-argmax-subnormal-ftz/NOTES.md) | Fuzzer FP (MPS FTZ) | `repro.py` | Subnormal flush-to-zero (`pytorch/pytorch#125051`), not tie-breaking. |
| [`torch-conv2d-extremal-winograd-overflow/`](torch-conv2d-extremal-winograd-overflow/NOTES.md) | Convention | `repro.py` | Extremal near-overflow inputs in Winograd `conv2d`. |
| [`torch-layer_norm-constant-row-eps0/`](torch-layer_norm-constant-row-eps0/NOTES.md) | Fuzzer FP | `repro.py` | Constant rows with `eps=0` (`0/0` ill-posed reference). |

## Running repros

### Standalone Python repros (`*/repro.py`)

Every `*/repro.py` is standalone and uses the repository's root [`repro_contract.py`](repro_contract.py) (no `AIRLean` install required). Run from an Apple Silicon Mac with the target library (`mlx`, `mlx-lm`, `torch`, or `tinygrad`) installed in your Python environment:

```bash
python mlx-depthwise-conv1d-high-padding/repro.py
```

Exit codes defined by [`repro_contract.py`](repro_contract.py):
- `1`: **reproduced** — the repro observed the bug's symptom
- `0`: **not reproduced** — the repro ran to completion and saw the expected result
- `2`: **cannot run** — missing dependency, no Metal GPU, unsupported version, or uncaught exception

To verify contract imports without importing ML libraries or touching a GPU:

```bash
AIRLEAN_REPRO_DRY=1 python mlx-depthwise-conv1d-high-padding/repro.py  # exits 2
```

### C repros (`ggml-*`)

The two ggml bug folders provide shell runners against a local `llama.cpp` checkout with a Metal build:

```bash
ggml-metal-diag-dst-stride-wrong-output/run.sh /path/to/llama.cpp
ggml-metal-solve-tri-threadgroup-memory-over-64k/run.sh /path/to/llama.cpp
```

Exit codes differ from `repro_contract.py`: `ggml-metal-diag-dst-stride-wrong-output/run.sh` exits `0` and reports the failure via printed guard-tensor overwrite counts and max abs diff, while `ggml-metal-solve-tri-threadgroup-memory-over-64k/run.sh` prints `BUG REPRODUCED` and exits `1` when a trigger fails while controls and CPU match.

### Helper scripts requiring an `AIRLean` checkout

A few supplementary analysis/replay scripts import `airlean` internals (`mlx-depthwise-conv1d-high-padding/head_replay.py`, `mlx-scan-exclusive-inplace/head_replay.py`, `torch-float-cas-signed-zero/cas_probe.py`, `ggml-tbo-get-set-rows-recorded-failures/rerun.py`). Run them with `PYTHONPATH` pointing to an [AIRLean](https://github.com/qwopqwop200/AIRLean) checkout:

```bash
PYTHONPATH=/path/to/AIRLean python torch-float-cas-signed-zero/cas_probe.py
PYTHONPATH=/path/to/AIRLean python mlx-depthwise-conv1d-high-padding/head_replay.py \
  --mlx-python /path/to/mlx-venv/bin/python \
  --mlx-air-dir /path/to/mlx-head-air
```

## Contributing

See [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md) and [`.github/SECURITY.md`](.github/SECURITY.md). Never submit or reference unreleased upstream bugs here.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for third-party attributions.
