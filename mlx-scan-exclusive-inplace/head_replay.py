"""Replay the recorded dispatches of head_replay_snippet.py (MLX 0.32.5) on the GPU with exact inputs,
once with the shipped 0.32.5 metallib and once with MLX main's AIR (under --mlx-air-dir), and compare
each scan's output buffer with the numpy reference.
Kernel signatures of contig_scan / strided_scan are identical in 0.32.5 and main (scan.cpp is
byte-identical), so the host-side launches are valid for both.

Requires an AIRLean checkout on PYTHONPATH:
  PYTHONPATH=/path/to/AIRLean python mlx-scan-exclusive-inplace/head_replay.py \
    --mlx-python /path/to/mlx-venv/bin/python --mlx-air-dir /path/to/mlx-head-air
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from airlean.engine.pipeline import AirIndex
from airlean.gpu.check import check_dispatches
from airlean.record.recorder import record

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from head_replay_snippet import CASES, make  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Replay exclusive scan dispatches with shipped vs MLX main AIR.")
    p.add_argument(
        "--mlx-python",
        default=os.environ.get("MLX_PYTHON"),
        help="Path to target Python with MLX installed (or set MLX_PYTHON).",
    )
    p.add_argument(
        "--mlx-air-dir",
        default=os.environ.get("MLX_AIR_DIR"),
        help="Directory containing ll/ (compiled MLX main AIR) and optional COMMIT file (or set MLX_AIR_DIR).",
    )
    args = p.parse_args()
    if not args.mlx_python:
        p.error("missing --mlx-python (or MLX_PYTHON env var)")
    if not args.mlx_air_dir:
        p.error("missing --mlx-air-dir (or MLX_AIR_DIR env var)")
    mlx_python = Path(args.mlx_python)
    mlx_air_dir = Path(args.mlx_air_dir)
    if not mlx_python.is_file():
        p.error(f"--mlx-python not found: {mlx_python}")
    if not (mlx_air_dir / "ll").is_dir():
        p.error(f"--mlx-air-dir missing ll/ directory: {mlx_air_dir / 'll'}")
    return mlx_python, mlx_air_dir


def expected(op, dt, shape, axis, rev, i):
    """numpy reference of the exclusive scan of make(dt, shape, i)[:, ::2]."""
    x = make(dt, shape, i, op)[:, ::2]
    if rev:
        x = np.flip(x, axis)
    n = x.shape[axis]
    init = {"cumsum": 0, "cumprod": 1, "cummax": np.iinfo(dt).min}[op]
    f = {"cumsum": np.cumsum, "cumprod": np.cumprod, "cummax": np.maximum.accumulate}[op]
    with np.errstate(over="ignore"):
        inc = f(x, axis=axis).astype(dt)
    ex = np.concatenate([np.full_like(np.take(inc, [0], axis), init), np.take(inc, range(n - 1), axis)], axis)
    return np.flip(ex, axis) if rev else ex


def main():
    mlx_python, mlx_air_dir = parse_args()
    commit_file = mlx_air_dir / "COMMIT"
    commit = commit_file.read_text(encoding="utf-8").strip() if commit_file.is_file() else "head"
    with tempfile.TemporaryDirectory() as td:
        ds = record([str(mlx_python), str(HERE / "head_replay_snippet.py")],
                    Path(td) / "rec.jsonl", snapshot=True, check=False)
        ds = [d for d in ds if d.library_path and "mlx.metallib" in str(d.library_path)]
        head = AirIndex([mlx_air_dir / "ll"])
        scans = [d for d in sorted(ds, key=lambda d: d.seq) if "scan" in d.kernel]
        assert len(scans) == len(CASES), [d.kernel for d in scans]
        for tag, cf in (("shipped 0.32.5", None),
                        (f"main {commit}", lambda d: (str(head.find(d.kernel)) if head.find(d.kernel) else None))):
            res = {r.dispatch.seq: r for r in check_dispatches(ds, validate=False, dedupe=False,
                                                             code_for=cf, keep_outputs=True)}
            for i, (d, case) in enumerate(zip(scans, CASES)):
                op, dt, shape, axis, rev = case
                shape = (shape[0], shape[1] // 2)
                r = res[d.seq]
                got = np.frombuffer(r.outputs[1], dtype=dt)[:np.prod(shape)].reshape(shape)
                exp = expected(op, dt, case[2], axis, rev, i)
                nbad = int((got != exp).sum())
                print(f"{tag:22s} {d.kernel:45s} status={r.status} exact_inputs={r.inputs_exact} "
                      f"wrong={nbad}/{exp.size}")


if __name__ == "__main__":
    main()
