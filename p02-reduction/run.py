"""P02 — correctness test + benchmark for reduction (sum of a FP32 array).

    .venv/bin/python p02-reduction/run.py                  # every version
    .venv/bin/python p02-reduction/run.py -v v0 v1          # only v0, v1
    .venv/bin/python p02-reduction/run.py -n 4096           # benchmark a small array (one RMSNorm row)
    .venv/bin/python p02-reduction/run.py --no-save        # do not write results.csv
    VERBOSE=1 .venv/bin/python p02-reduction/run.py        # show -Xptxas -v
    ncu -k regex:reduce_v0 -c 1 .venv/bin/python p02-reduction/run.py -v v0 --profile   # profile pass 1
    .venv/bin/python p02-reduction/run.py -v v1 --src rewrite/<date>_p02_v1.cu   # test a from-memory rewrite

Correctness, two tests per size:
  1. exact: integers 0..3 stored as float. Every partial sum is an integer below 2^24, which FP32
     represents exactly, so the result must be EXACTLY right whatever the order of additions.
     A single missed or double-counted element shows up.
  2. float: uniform [0, 1) values, compared with a FP64 sum (rtol=1e-4, atol=1e-5). All values are
     positive, like the sums inside RMSNorm (x^2) and softmax (exp), so there is no cancellation and
     the relative error stays small; the result differs from torch.sum only by rounding order.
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

VERSIONS = ["v0", "v1", "v2", "v3", "v4"]
DECLS = {v: f"torch::Tensor reduce_{v}(torch::Tensor x)" for v in VERSIONS}
# 1 element, less than a warp, exactly one block, one block + 1, 3 passes for 256-thread blocks
# (> 256^2), a large prime, and the largest size that keeps the exact test below 2^24.
TEST_SIZES = [1, 2, 7, 32, 256, 257, 1000, (1 << 16) + 3, 1_000_003, 1 << 22]


def try_run(fn):
    """Run fn; return (result, error message)."""
    try:
        out = fn()
        torch.cuda.synchronize()
        return out, None
    except RuntimeError as e:
        return None, str(e).strip().splitlines()[0]


def test(fn) -> str | None:
    """Return None if fn is correct on every size, else a message describing the first failure."""
    for size in TEST_SIZES:
        # 1. exact
        x = torch.randint(0, 4, (size,), device="cuda").float()
        out, err = try_run(lambda: fn(x))
        if err:
            return f"n={size}: {err}"
        if out.shape != (1,):
            return f"n={size}: output shape {tuple(out.shape)}, expected (1,)"
        ref = x.double().sum().item()
        if out.item() != ref:
            return f"WRONG (exact test) at n={size}: got {out.item():.0f}, expected {ref:.0f}"
        # 2. float
        x = torch.rand(size, device="cuda")
        out, err = try_run(lambda: fn(x))
        if err:
            return f"n={size}: {err}"
        ok, max_err = check(out, x.double().sum().float().reshape(1))
        if not ok:
            return f"WRONG (float test) at n={size}, |err| = {max_err:.3g}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--versions", nargs="*", default=VERSIONS, choices=VERSIONS)
    ap.add_argument("-n", type=int, default=1 << 26, help="number of elements to benchmark (default 2^26)")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--profile", action="store_true", help="for ncu/nsys: no tests, no timing, call each "
                    "version once on n elements, so the first launch of each kernel is pass 1")
    ap.add_argument("--src", type=Path, help="a .cu file other than kernel.cu (a rewrite); only the "
                    "versions selected with -v are declared, results.csv is not written")
    args = ap.parse_args()

    if args.src:
        args.no_save = True
        name = "p02_" + re.sub(r"\W", "_", args.src.stem)
        mod = load_cuda(name, args.src, [DECLS[v] for v in args.versions])
        print(f"Testing rewrite: {args.src} (results.csv not written)")
    else:
        mod = load_cuda("p02_reduction", HERE / "kernel.cu", list(DECLS.values()))
    if args.profile:
        x = torch.rand(args.n, device="cuda")
        for v in args.versions:
            getattr(mod, f"reduce_{v}")(x)
        torch.cuda.synchronize()
        return
    peak = gpu_peak()
    copy_bw = measured_copy_bw()
    n = args.n
    shape = f"n={n}"
    csv_path = HERE / "results.csv"
    nbytes = 4 * n  # each element is read once; writing the 4-byte result is negligible

    print(f"GPU: {gpu_name()} | theoretical peak {peak.bw_gbps:.0f} GB/s | "
          f"measured copy (cudaMemcpy) {copy_bw:.1f} GB/s")
    print(f"Benchmark n = {n} FP32 ({nbytes / 2**20:.2f} MiB read), "
          f"10 warm-up + 100 timed runs, median\n")
    print(f"{'version':<12}{'ok?':<8}{'time (ms)':>10}{'GB/s':>9}{'% peak':>9}{'% copy':>9}")

    def row(version, ms):
        bw = gbps(nbytes, ms)
        pct = 100 * bw / peak.bw_gbps
        print(f"{version:<12}{'OK':<8}{ms:>10.3f}{bw:>9.1f}{pct:>8.1f}%{100 * bw / copy_bw:>8.1f}%")
        if not args.no_save:
            append_result(csv_path, version, shape, ms, bw, pct)

    x = torch.rand(n, device="cuda")
    row("torch", bench(lambda: x.sum()))

    for v in args.versions:
        fn = getattr(mod, f"reduce_{v}")
        err = test(fn)
        if err:
            print(f"{v:<12}{'--':<8}  {err}")
            continue
        row(v, bench(lambda: fn(x)))


if __name__ == "__main__":
    main()
