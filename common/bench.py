"""Tiện ích dùng chung: biên dịch kernel, kiểm tra đúng/sai, đo thời gian, ghi results.csv.

Dùng trong run.py của mỗi project:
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

# ---------------------------------------------------------------- peak GPU


@dataclass
class Peak:
    name: str
    bw_gbps: float        # băng thông bộ nhớ lý thuyết
    fp32_tflops: float    # FP32 không dùng tensor core
    fp16_tc_tflops: float  # FP16 tensor/matrix core, cộng dồn FP32, dense (0 = không có)


# Khớp theo chuỗi con của tên GPU. Số liệu lấy từ thông số hãng (boost clock).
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
    raise KeyError(f"Chưa có peak cho GPU '{name}', thêm vào PEAKS trong common/bench.py")


# ---------------------------------------------------------------- biên dịch


def load_cuda(name: str, src_path, decls: list[str], extra_cuda_cflags=()):
    """Biên dịch kernel.cu bằng load_inline.

    decls: khai báo C++ của các hàm host cần gọi từ Python, ví dụ
        "torch::Tensor vec_add_v0(torch::Tensor a, torch::Tensor b)".
    Đặt VERBOSE=1 để xem log nvcc và -Xptxas -v (thanh ghi, spill, shared memory).
    """
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")  # -arch=sm_75 trên GTX 1650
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


# ---------------------------------------------------------------- đúng/sai

TOL = {
    torch.float32: dict(rtol=1e-4, atol=1e-5),
    torch.float16: dict(rtol=1e-2, atol=1e-2),
    torch.bfloat16: dict(rtol=1e-2, atol=1e-2),
}


def check(out: torch.Tensor, ref: torch.Tensor, **tol) -> tuple[bool, float]:
    """So out với ref theo dung sai chuẩn của dtype. Trả về (đúng?, sai số tuyệt đối lớn nhất)."""
    tol = {**TOL.get(ref.dtype, {}), **tol}
    if out.shape != ref.shape:
        return False, float("inf")
    max_err = (out.float() - ref.float()).abs().max().item() if out.numel() else 0.0
    return torch.allclose(out, ref, **tol), max_err


# ---------------------------------------------------------------- đo


def bench(fn, warmup: int = 10, iters: int = 100) -> float:
    """Chạy fn() warmup lần, rồi đo iters lần bằng CUDA event. Trả về trung vị (ms)."""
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
    """Băng thông copy thực tế (GB/s) đo bằng cudaMemcpy device→device: mốc 'thực tế đạt được'."""
    src = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    dst = torch.empty_like(src)
    ms = bench(lambda: dst.copy_(src))
    return gbps(2 * nbytes, ms)


# ---------------------------------------------------------------- results.csv

FIELDS = ["gpu", "version", "shape", "time_ms", "gbps_or_tflops", "pct_peak"]


def append_result(csv_path, version: str, shape: str, time_ms: float, perf: float, pct_peak: float):
    """Ghi một dòng; nếu đã có dòng cùng (gpu, version, shape) thì thay thế."""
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
