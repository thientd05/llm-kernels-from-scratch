"""P01 — test đúng/sai + benchmark vector add và copy theo bước nhảy.

    .venv/bin/python p01-vector-add/run.py                 # mọi phiên bản
    .venv/bin/python p01-vector-add/run.py -v v0 v1         # chỉ v0, v1
    .venv/bin/python p01-vector-add/run.py --no-save       # không ghi results.csv
    VERBOSE=1 .venv/bin/python p01-vector-add/run.py       # xem -Xptxas -v
    .venv/bin/python p01-vector-add/run.py -v v2 --src rewrite/<ngày>_p01_v2.cu   # chấm bài viết lại
"""
import argparse
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
from bench import (append_result, bench, check, gbps, gpu_name, gpu_peak,  # noqa: E402
                   load_cuda, measured_copy_bw)

DECLS = {
    "v0": "torch::Tensor vec_add_v0(torch::Tensor a, torch::Tensor b)",
    "v1": "torch::Tensor vec_add_v1(torch::Tensor a, torch::Tensor b)",
    "v2": "torch::Tensor vec_add_v2(torch::Tensor a, torch::Tensor b)",
    "strided": "torch::Tensor copy_strided(torch::Tensor in, int64_t stride)",
}
ADD_VERSIONS = ["v0", "v1", "v2"]
# 1 phần tử, ít hơn 1 block, không chia hết cho 4 (đuôi của float4), số nguyên tố lớn
TEST_SIZES = [1, 7, 1000, 4097, (1 << 20) + 3, 1_000_003]
STRIDES = [1, 2, 4, 8, 16, 32]


def strided_ref(x: torch.Tensor, stride: int) -> torch.Tensor:
    n = x.numel()
    m = n // stride
    i = torch.arange(n, device=x.device)
    return x[(i % m) * stride + i // m]


def try_run(fn):
    """Chạy fn; trả về (kết quả, thông báo lỗi)."""
    try:
        out = fn()
        torch.cuda.synchronize()
        return out, None
    except RuntimeError as e:
        return None, str(e).strip().splitlines()[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--versions", nargs="*", default=ADD_VERSIONS + ["strided"],
                    choices=ADD_VERSIONS + ["strided"])
    ap.add_argument("-n", type=int, default=1 << 26, help="số phần tử khi benchmark (mặc định 2^26)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--src", type=Path, help="file .cu khác kernel.cu (bài viết lại); chỉ khai báo các "
                    "phiên bản chọn bằng -v, không ghi results.csv")
    args = ap.parse_args()

    if args.src:
        # File viết lại chỉ chứa một phần (ví dụ vec_add_v2) nên chỉ khai báo đúng các hàm được chọn.
        args.no_save = True
        name = "p01_" + re.sub(r"\W", "_", args.src.stem)
        mod = load_cuda(name, args.src, [DECLS[v] for v in args.versions])
        print(f"Chấm bài viết lại: {args.src} (không ghi results.csv)")
    else:
        mod = load_cuda("p01_vector_add", HERE / "kernel.cu", list(DECLS.values()))
    peak = gpu_peak()
    copy_bw = measured_copy_bw()
    n = args.n
    shape = f"n={n}"
    csv_path = HERE / "results.csv"

    print(f"GPU: {gpu_name()} | peak lý thuyết {peak.bw_gbps:.0f} GB/s | "
          f"copy đo được (cudaMemcpy) {copy_bw:.1f} GB/s")
    print(f"Benchmark n = {n} FP32 ({n * 4 / 2**20:.0f} MiB mỗi tensor), 10 warm-up + 100 lần đo, trung vị\n")
    print(f"{'version':<12}{'đúng?':<8}{'time (ms)':>10}{'GB/s':>9}{'% peak':>9}{'% copy':>9}")

    def row(version, ms, nbytes, save=True):
        bw = gbps(nbytes, ms)
        pct = 100 * bw / peak.bw_gbps
        print(f"{version:<12}{'OK':<8}{ms:>10.3f}{bw:>9.1f}{pct:>8.1f}%{100 * bw / copy_bw:>8.1f}%")
        if save and not args.no_save:
            append_result(csv_path, version, shape, ms, bw, pct)

    # ---------------- vector add: đọc a, b, ghi c => 12 byte mỗi phần tử
    add_bytes = 3 * 4 * n
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    row("torch", bench(lambda: a + b), add_bytes)

    for v in ADD_VERSIONS:
        if v not in args.versions:
            continue
        fn = getattr(mod, f"vec_add_{v}")
        err = None
        for size in TEST_SIZES:
            x, y = torch.randn(size, device="cuda"), torch.randn(size, device="cuda")
            out, err = try_run(lambda: fn(x, y))
            if err:
                break
            ok, max_err = check(out, x + y)
            if not ok:
                err = f"SAI ở n={size}, max |err| = {max_err:.3g}"
                break
        if err:
            print(f"{v:<12}{'--':<8}  {err}")
            continue
        row(v, bench(lambda: fn(a, b)), add_bytes)
    del a, b

    # ---------------- copy theo bước nhảy: đọc in, ghi out => 8 byte mỗi phần tử
    if "strided" in args.versions:
        print()
        x = torch.randn(n, device="cuda")
        for s in STRIDES:
            t = torch.randn(1 << 20, device="cuda")
            out, err = try_run(lambda: mod.copy_strided(t, s))
            if not err and not check(out, strided_ref(t, s))[0]:
                err = "SAI"
            if err:
                print(f"{'stride=' + str(s):<12}{'--':<8}  {err}")
                break
            row(f"strided_s{s}", bench(lambda: mod.copy_strided(x, s)), 2 * 4 * n)


if __name__ == "__main__":
    main()
