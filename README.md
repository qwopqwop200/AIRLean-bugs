# AIRLean-bugs

Standalone reproduction scripts, patches, and triage notes for public upstream Metal GPU kernel bugs and archived investigations from [AIRLean](https://github.com/qwopqwop200/AIRLean).

See [AIRLean `BUGS.md`](https://github.com/qwopqwop200/AIRLean/blob/main/BUGS.md) for the full table of confirmed upstream bugs, status, and upstream issue/PR links.

## Contents

1. **Public upstream bugs** (never unreleased or private bugs; see [AIRLean `CONTRIBUTING.md`](https://github.com/qwopqwop200/AIRLean/blob/main/CONTRIBUTING.md)).
2. **Archived non-bug / convention / false-positive investigations** kept as regression evidence for why AIRLean does not report those cases as bugs:

| Folder | Classification | Summary |
|---|---|---|
| `ggml-tbo-get-set-rows-recorded-failures/` | Not reproduced | Transient GPU command-buffer error; did not reproduce on rerun. |
| `mlx-logsumexp-nan-with-inf/` | Convention | Backend-independent MLX NaN/±inf algorithm choice (shared by CPU). |
| `mlx-nvfp4-cpu-quantize-odd-word-count/` | CPU-stream limit | MLX CPU `quantize` requires `rows * K % 32 == 0`. |
| `torch-argmax-subnormal-ftz/` | Fuzzer FP (MPS FTZ) | Subnormal flush-to-zero (`pytorch/pytorch#125051`), not tie-breaking. |
| `torch-conv2d-extremal-winograd-overflow/` | Convention | Extremal near-overflow inputs in Winograd conv2d. |
| `torch-layer_norm-constant-row-eps0/` | Fuzzer FP | Constant rows with `eps=0` (`0/0` ill-posed reference). |

## Repro exit contract

Every `*/repro.py` follows `airlean.repro.contract`:
- exit `1`: reproduced
- exit `0`: not reproduced
- exit `2`: cannot run (missing dependency or unsupported environment)
