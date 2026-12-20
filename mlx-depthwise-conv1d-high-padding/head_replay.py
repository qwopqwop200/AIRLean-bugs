"""Replay repro.py's depthwise_conv_1d dispatch (recorded with MLX 0.32.5, exact snapshot inputs)
with the shipped 0.32.5 kernel and with MLX main's kernel (compiled AIR under --mlx-air-dir).
Main's kernel (PR #4962) takes three more setBytes arguments, so main's launch is emulated as
main's host code (conv.cpp depthwise_conv_1D_gpu) issues it: buffer(5) in_size = L,
buffer(6) padding = padding_lo = 0, buffer(7) flip = false. Grid/threadgroup are unchanged on main.

Requires an AIRLean checkout on PYTHONPATH:
  PYTHONPATH=/path/to/AIRLean python mlx-depthwise-conv1d-high-padding/head_replay.py \
    --mlx-python /path/to/mlx-venv/bin/python --mlx-air-dir /path/to/mlx-head-air
"""
import argparse
import copy
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from airlean.dispatch import BytesBinding
from airlean.engine.pipeline import AirIndex
from airlean.gpu.check import check_dispatches
from airlean.record.recorder import record

HERE = Path(__file__).resolve().parent
L = 8
EXP_B0 = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 2.0, 1.0]


def parse_args():
    p = argparse.ArgumentParser(description="Replay depthwise_conv_1d with shipped vs MLX main AIR.")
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


def main():
    mlx_python, mlx_air_dir = parse_args()
    commit_file = mlx_air_dir / "COMMIT"
    commit = commit_file.read_text(encoding="utf-8").strip() if commit_file.is_file() else "head"
    with tempfile.TemporaryDirectory() as td:
        ds = record([str(mlx_python), str(HERE / "repro.py")], Path(td) / "r.jsonl",
                    snapshot=True, check=False)
        ds = [d for d in ds if d.kernel.startswith("depthwise_conv_1d")][:1]   # the GPU stream call
        if not ds:
            raise SystemExit("no depthwise_conv_1d dispatch recorded")
        head = AirIndex([mlx_air_dir / "ll"])
        head_ll = head.find(ds[0].kernel)
        if head_ll is None:
            raise SystemExit(f"kernel {ds[0].kernel} not found in {mlx_air_dir / 'll'}")
        dm = copy.deepcopy(ds[0])
        dm.bytes_args = list(dm.bytes_args) + [BytesBinding(5, struct.pack("<i", L)),
                                               BytesBinding(6, struct.pack("<i", 0)),
                                               BytesBinding(7, struct.pack("<?", False))]
        for tag, d, cf in (("shipped 0.32.5", ds[0], None),
                           (f"main {commit}", dm, lambda _d: str(head_ll))):
            for validate in (False, True):
                r = check_dispatches([d], validate=validate, dedupe=False, code_for=cf, keep_outputs=not validate)[0]
                if not validate:
                    out = np.frombuffer(r.outputs[2], np.float32).reshape(2, L, 4)
                    print(f"{tag:16s} {d.kernel}: status={r.status} exact_inputs={r.inputs_exact} "
                          f"batch0 ch0 = {out[0, :, 0].tolist()} (expected {EXP_B0})")
                else:
                    msgs = [getattr(f, "message", str(f)) for f in r.findings] or r.messages
                    print(f"{tag:16s} shader validation: status={r.status} {msgs[:1]}")


if __name__ == "__main__":
    main()
