# torch layer_norm float32: finite output where the reference is NaN (constant rows, eps = 0)

**Classification: FALSE POSITIVE** (fuzzer: it requires NaN for an ill-posed 0/0).

Finding: `torch-layer_norm-float32-special-78bfb2f9` (torch 2.15.0, CONFIRMED). x is (2, 4097),
w is (4097,), no bias, **eps = 0**.

## Facts

- The inputs contain **no inf or NaN**. In the original fuzz finding, each row is constant: 4097
  copies of `-299.6935` and of `-300.1759`. The exact result is `(x - mean)/sqrt(0 + 0) = 0/0 = NaN`.
- MPS 2.15 computes the row mean in float32. For many constants the rounded mean is one ulp off
  the constant (for 4097 copies of `-300.1759`, float32 `sum/n` has `mean - v = +3.05e-5`). So
  `x - mean = ±ulp`, `var = ulp²`, and the output is `±w`. In the original fuzz finding, row 0
  (`-299.6935`) rounded exactly and gave `NaN`, while row 1 gave `±w` (`w[0] = 0.536`). In the
  seeded standalone `repro.py` (`output_torch215.txt`), printing `-300.1759033203125` and `0.1`,
  `n = 4097` gives `+0.7859` (`w[0] = 0.7859`).
- On 2.9.1 (`output_torch291.txt`), the MPS kernel computes the variance differently. For the same
  rows it returns `±inf` (`ulp/0`) or small finite values. That is also a valid float32 evaluation
  of `0/0`.
- The well-posed case, `eps = 1e-5`, is correct everywhere: `max|y| <= 0.0723` against a
  mean-rounding limit of `0.226` at `n = 100000` (and `max|y| = 0.0224` against `0.211` at
  `n = 7`), across all tested constants and lengths 7 to 100000, on both versions.
  `repro.py` exits 0 on both.

## Fuzzer fix (implemented)

Implemented in `airlean/fuzz/ops_nn.py` (`norm_loose`, lines 282-301): `ln_bound` already sets the
bound to `inf` when `var + eps == 0`, but `tolerance._ratios` treats NaN-vs-number as a *special*
mismatch regardless of the bound, so only the `loose` mask suppresses specials. `norm_loose` now
marks fully finite (`np.all(np.isfinite(a))`) ill-posed rows when `eps <= 0` using exact checks
(`np.max == np.min` for `layer_norm`, `np.all(a == 0)` for `rms_norm`, avoiding float64 `np.var`
rounding and keeping rows containing `inf`/`NaN` strict).

Upstream search (2026-12): no issue found (`mps layer_norm eps=0`), as this reflects ordinary
float32 rounding of an ill-posed `0/0` computation.

## Files

- `repro.py`: standalone check for `eps = 0` and `eps = 1e-5` (exits 0).
- `output_torch215.txt`, `output_torch291.txt`: captured outputs on PyTorch 2.15.0 and 2.9.1.
