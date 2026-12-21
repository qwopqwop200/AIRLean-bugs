# embedding_bag off-by-one bounds check

Classification: KNOWN, UNFIXED (PyTorch 2.15.0 and upstream `main` as of 2026-12). Fix PR pytorch/pytorch#189973 (also duplicate #190183) was closed as stale, not merged. Machine: Apple M4 Pro, macOS 27.2.

Found by: manual reading of `EmbeddingBag.metal` while triaging a SUSPECT same-value race (benign) from the spatial-op sweep; not detected by the tool at the time (the row past the tensor is inside the `MTLBuffer`, so neither shader validation nor the buffer-level interpreter flagged it).

Evidence: `repro.py` (`out_2.15.0.txt` on PyTorch 2.15.0) — index 37 for a 37-row weight returns the row after the tensor (`1000.0`) with no error; index 38 raises; CPU raises for 37. PyTorch 2.9.1 has no MPS `embedding_bag` (not archived separately).

Tool follow-up (implemented): logical tensor extents from host-side shapes are now modelled, and
stage B catches K1 automatically as `sem oob-tensor` (`DEFINITE`, see
[AIRLean `BUGS.md`](https://github.com/qwopqwop200/AIRLean/blob/main/BUGS.md) / `airlean/dev/bench.py`).
