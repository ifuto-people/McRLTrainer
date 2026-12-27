"""Trainer CLI. M0 scope: `--benchmark` runs a stub calibration loop.

M2 adds `train start/resume/--forever` wired to PPO + the engine via IPC.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time


def cmd_benchmark(args: argparse.Namespace) -> int:
    """Stub vertical slice: verifies the training-side toolchain (numpy/torch import,
    RNG determinism) and writes a metrics line. Real latency calibration comes with M2 IPC."""
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    start = time.perf_counter()
    x = torch.randn(args.size, args.size)
    w = torch.randn(args.size, args.size)
    y = (x @ w).sum().item()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    record = {
        "type": "trainer_benchmark",
        "seed": args.seed,
        "matrix_size": args.size,
        "elapsed_ms": round(elapsed_ms, 3),
        "checksum": round(y, 6),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "ts": time.time(),
    }
    out = pathlib.Path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "bench_metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps(record, indent=2))
    if torch.cuda.is_available():
        print("GPU detected — spec forbids GPU; aborting.")
        return 2
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="train", description="McRLTrainer")
    sub = parser.add_subparsers(dest="command", required=True)

    bench = sub.add_parser("benchmark", help="toolchain self-check (M0 stub)")
    bench.add_argument("--seed", type=int, default=12345)
    bench.add_argument("--size", type=int, default=512)
    bench.add_argument("--run-dir", default="runs/m0")
    bench.set_defaults(func=cmd_benchmark)

    args = parser.parse_args()
    raise SystemExit(args.func(args))
