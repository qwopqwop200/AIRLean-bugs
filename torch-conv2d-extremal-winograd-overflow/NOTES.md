# torch conv2d float32: NaN/inf at finite-result elements with near-overflow inputs

**Classification: CONVENTION / OUT-OF-CONTRACT** (documented extremal-value behaviour). Not reported
as a bug.

Finding: `torch-conv2d-float32-special-1cd55478` (torch 2.15.0, CONFIRMED by the fuzzer). x is
(1,33,7,1), w is (64,33,3,3), with bias, padding (1,2), no dilation, groups 1. The recorded inputs
are in `inputs.npz`.

## Facts (`repro.py`, identical on 2.15.0 and 2.9.1)

- Inputs are at the edge of the range. max|x| = 3.25e32 (the generator clips each value to
  FLT_MAX*2^-20) and max|w| = 1.55e6, so single products x*w reach **4.85e38 > FLT_MAX**, and 23
  exact outputs exceed FLT_MAX.
- MPS returns ±inf/NaN at 20/1344 elements whose exact value is finite. CPU does so at 1. Some
  of these elements cannot overflow in any direct summation order: min sum|x*w| over them is
  5.3e-4 * FLT_MAX (an unprinted element has exact -4.46e35; among printed elements in
  `output_torch215.txt`, `[c62,h0,w1]` has exact `-3.461e+37`). So the overflow happens in an
  internal intermediate of MPS's convolution algorithm that combines several inputs and taps before
  multiplying (for example Winograd-style transforms; MPSGraph internals are not visible). That
  intermediate can then spread to neighbouring outputs.
- The same element through a 1-output-channel conv on MPS (a different internal algorithm) is
  correct, e.g. [c62,h0,w1] gives -3.461e37 instead of -inf.
- Halving x, which simply halves the exact result, removes every wrong element.

## Why out of contract

PyTorch's numerical accuracy notes (`docs/source/notes/numerical_accuracy.md`, "Extremal values")
say: "When inputs contain large values such that intermediate results may overflow the range of
the used datatype, the end result may overflow too, even though it is representable in the
original datatype." These inputs already contain products beyond FLT_MAX. The umbrella
pytorch/pytorch#203520 (open) collects such cases and asks for comments there instead of new
issues. A comment there is the most this could become; it is not a standalone bug.

## Fuzzer fix (implemented)

Implemented in `airlean/fuzz/ops_linalg.py`:
1. `conv_loose` (lines 329-338): uses a **tensor-wide** loose mask (`np.ones(A.shape, bool)`) once
   `np.max(A) >= D.max_finite(c.dtype) * 2.0**-10`, because transform-based algorithms can spread
   an intermediate overflow to tile-mates whose own `sum|x*w|` is small.
2. `conv_gen` (lines 251-257): bounds the *products* `x*w` and their sums over the `K` taps by
   clipping `w` to `min(lim, lim / (mx_x * K))` (where `K = (Cin // groups) * math.prod(k)`),
   rather than clipping each factor independently to `max_finite * 2^-20`.
