"""Roofline: given the FLOPs and bytes of an op, compute its arithmetic intensity, what bounds it,
and its minimum run time on the current GPU.

    python common/roofline.py --flops 6.7e7 --bytes 8.05e8           # FP32
    python common/roofline.py --flops 2.7e11 --bytes 1e8 --fp16-tc   # use the tensor-core peak
"""
import argparse

from bench import Peak, gpu_peak


def roofline(flops: float, nbytes: float, peak: Peak | None = None, fp16_tc: bool = False) -> dict:
    peak = peak or gpu_peak()
    compute = peak.fp16_tc_tflops if fp16_tc else peak.fp32_tflops
    ai = flops / nbytes                        # FLOP / byte
    ridge = compute * 1e12 / (peak.bw_gbps * 1e9)  # AI at the roofline "ridge"
    t_mem = nbytes / (peak.bw_gbps * 1e9) * 1e3    # ms
    t_comp = flops / (compute * 1e12) * 1e3        # ms
    return dict(ai=ai, ridge=ridge, bound="memory" if ai < ridge else "compute",
                t_mem_ms=t_mem, t_comp_ms=t_comp, t_min_ms=max(t_mem, t_comp))


def report(name: str, flops: float, nbytes: float, **kw) -> dict:
    r = roofline(flops, nbytes, **kw)
    print(f"[{name}] AI = {r['ai']:.3f} FLOP/B (ridge {r['ridge']:.1f}) -> {r['bound']}-bound | "
          f"t_mem {r['t_mem_ms']:.3f} ms, t_comp {r['t_comp_ms']:.3f} ms, t_min {r['t_min_ms']:.3f} ms")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flops", type=float, required=True)
    ap.add_argument("--bytes", type=float, required=True)
    ap.add_argument("--fp16-tc", action="store_true")
    a = ap.parse_args()
    report("op", a.flops, a.bytes, fp16_tc=a.fp16_tc)
