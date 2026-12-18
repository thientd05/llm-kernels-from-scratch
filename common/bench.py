"""Shared utilities: compile kernels, check correctness, time them, write results.csv.

Used by the run.py of every part:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from bench import load_cuda, check, bench, gbps, gpu_peak, append_result
"""
import csv
import os
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch

COMMON_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- GPU peaks


@dataclass
class Peak:
    name: str
    bw_gbps: float        # theoretical memory bandwidth
    fp32_tflops: float    # FP32 without tensor cores
    fp16_tc_tflops: float  # FP16 tensor/matrix core, FP32 accumulate, dense (0 = none)


# Matched by substring of the GPU name. Values from vendor specifications (boost clock).
PEAKS = [
    # GDDR6 12 Gbps × bus 128 bit; 14 SM × 64 FP32 × 2 × 1.785 GHz
    Peak("GTX 1650", 192.0, 3.2, 0.0),
    Peak("RTX 3090", 936.0, 35.6, 71.0),
    Peak("RTX 4090", 1008.0, 82.6, 165.2),
    Peak("MI300X", 5300.0, 163.4, 1307.4),
]


def gpu_name() -> str:
    return torch.cuda.get_device_name(0)


def gpu_peak() -> Peak:
    name = gpu_name()
    for p in PEAKS:
        if p.name in name:
            return p
    raise KeyError(f"No peak entry for GPU '{name}'; add one to PEAKS in common/bench.py")


# ---------------------------------------------------------------- compilation


def load_cuda(name: str, src_path, decls: list[str], extra_cuda_cflags=()):
    """Compile kernel.cu with load_inline.

    decls: C++ declarations of the host functions to expose to Python, e.g.
        "torch::Tensor vec_add_v0(torch::Tensor a, torch::Tensor b)".
    Set VERBOSE=1 to see the nvcc log and -Xptxas -v (registers, spills, shared memory).
    """
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")  # -arch=sm_75 on a GTX 1650
    verbose = bool(os.environ.get("VERBOSE"))
    flags = ["-O3", "-lineinfo", *extra_cuda_cflags]
    if verbose:
        flags.append("-Xptxas=-v")
    functions = [re.search(r"(\w+)\s*\(", d).group(1) for d in decls]
    return load_inline(
        name=name,
        cpp_sources="#include <torch/extension.h>\n" + "".join(d + ";\n" for d in decls),
        cuda_sources=Path(src_path).read_text(),
        functions=functions,
        extra_include_paths=[str(COMMON_DIR)],
        extra_cuda_cflags=flags,
        verbose=verbose,
    )


# ---------------------------------------------------------------- correctness

TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-5),
    torch.float16: dict(rtol=1e-2, atol=1e-2),
    torch.bfloat16: dict(rtol=1e-2, atol=1e-2),
}


def check(out: torch.Tensor, ref: torch.Tensor, **tol) -> tuple[bool, float]:
    """Compare out with ref using the dtype's standard tolerance. Returns (ok, max absolute error)."""
    tol = {**TOL.get(ref.dtype, {}), **tol}
    if out.shape != ref.shape:
        return False, float("inf")
    max_err = (out.float() - ref.float()).abs().max().item() if out.numel() else 0.0
    return torch.allclose(out, ref, **tol), max_err


# ---------------------------------------------------------------- timing


def bench(fn, warmup: int = 10, iters: int = 100) -> float:
    """Run fn() `warmup` times, then time it `iters` times with CUDA events. Returns the median (ms)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return statistics.median(s.elapsed_time(e) for s, e in zip(starts, ends))


def gbps(nbytes: float, ms: float) -> float:
    return nbytes / ms / 1e6


def tflops(flops: float, ms: float) -> float:
    return flops / ms / 1e9


def measured_copy_bw(nbytes: int = 256 << 20) -> float:
    """Achievable copy bandwidth (GB/s), measured with a device-to-device cudaMemcpy: the practical ceiling."""
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ms = bench(lambda: dst.copy_(src))
    return gbps(2 * nbytes, ms)


# ---------------------------------------------------------------- results.csv

FIELDS = ["gpu", "version", "shape", "time_ms", "gbps_or_tflops", "pct_peak"]


def append_result(csv_path, version: str, shape: str, time_ms: float, perf: float, pct_peak: float):
    """Append one row; a row with the same (gpu, version, shape) is replaced."""
    csv_path = Path(csv_path)
    row = dict(gpu=gpu_name(), version=version, shape=shape, time_ms=f"{time_ms:.4f}",
               gbps_or_tflops=f"{perf:.2f}", pct_peak=f"{pct_peak:.1f}")
    rows = []
    if csv_path.exists():
        with csv_path.open() as f:
            rows = [r for r in csv.DictReader(f)
                    if (r["gpu"], r["version"], r["shape"]) != (row["gpu"], version, shape)]
    rows.append(row)
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
