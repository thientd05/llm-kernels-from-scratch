# P01: Vector add / copy

`c = a + b` over FP32 vectors, plus a strided copy that deliberately breaks coalescing. All numbers are from a GTX 1650 laptop GPU (Turing `sm_75`, 14 SMs, 192 GB/s theoretical DRAM bandwidth, ~3.2 TFLOPS FP32), with n = 2²⁶ elements (256 MiB per tensor).

## Problem

Vector add has no place of its own in a decoder layer, but it has the same memory traffic pattern as every elementwise op that does: residual add, bias add, activation functions, dequantize-and-scale. Each of these reads a few bytes per element, does almost no math, and writes a few bytes. Getting this one to the bandwidth ceiling is the baseline for all of them.

| | per element | whole kernel (n = 2²⁶) |
|---|---|---|
| bytes | 12 (read `a` 4, read `b` 4, write `c` 4) | 805 MB |
| FLOPs | 1 | 67 M |
| arithmetic intensity | 1 / 12 ≈ 0.083 FLOP/byte | |

The GTX 1650's ridge point is 3200 GFLOP/s / 192 GB/s ≈ 16.7 FLOP/byte, about 200× higher than this kernel's 0.083 FLOP/byte. The kernel is memory-bound, and at full bandwidth the CUDA cores sit ~0.5% busy (`ncu` agrees).

Lower bound on time:

- at the theoretical 192 GB/s: 805 MB / 192 GB/s = **4.19 ms**
- at the bandwidth `cudaMemcpy` actually reaches (175.6 GB/s): **4.58 ms**. This is the practical ceiling.

## Versions

| Version | Technique | Why |
|---|---|---|
| v0 | one element per thread, `blocks = ceil(n / 256)` | baseline; already coalesced |
| v1 | grid-stride loop, grid = `num_sms × (max_threads_per_sm / 256) × K`, K = 32 | decouples the grid from n; the usual "production" shape of an elementwise kernel |
| v2 | v1 + `float4` (128-bit loads/stores) + scalar tail for n % 4, rejects pointers that are not 16-byte aligned | 4× fewer memory instructions, 4× more bytes in flight per warp |
| copy_strided | `out[i] = in[(i % m) * stride + i / m]`, m = n / stride | neighbouring threads read `stride` floats apart; every element is still read exactly once, so only the access pattern changes |

## Results

| Version | Time (ms) | GB/s | % of 192 GB/s | vs. PyTorch |
|---|---|---|---|---|
| PyTorch `a + b` | 4.553 | 176.9 | 92.1 | 1.00× |
| v0 | 4.543 | 177.3 | 92.3 | 1.00× |
| v1 (K = 32) | 4.857 | 165.8 | 86.4 | 0.94× |
| v2 | 4.585 | 175.6 | 91.5 | 0.99× |

Strided copy (8 useful bytes per element; GB/s counts useful bytes only):

| stride | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| time (ms) | 3.67 | 4.53 | 7.46 | 13.80 | 26.04 | 26.14 |
| GB/s | 146.3 | 118.4 | 72.0 | 38.9 | 20.6 | 20.5 |
| slowdown vs. stride 1 | 1.0× | 1.2× | 2.0× | 3.8× | 7.1× | 7.1× |

![Strided copy bandwidth vs. stride](strided.png)

Raw data: [`results.csv`](results.csv). Chart: `python p01-vector-add/plot.py`.

## Explanation

### v0 is already at the ceiling

`ncu` on v0: DRAM throughput 93.66%, SM throughput 19.26%. DRAM traffic is 536.96 MB read and 268.07 MB written, which matches `a + b` and `c` to within 0.1%. Nothing is read twice and nothing is wasted. (The 0.37 MB missing from the writes is still dirty in the 1 MB write-back L2 when the kernel ends.)

Two other checks confirm that DRAM sets the speed:

- **Unplugging the charger** drops the DRAM clock from 6.0 to 5.0 GHz while the SM clock stays the same. v0 slows from 4.48 to 5.40 ms, a factor of 1.205, the same as the clock ratio (1.2).
- **The compute side is idle.** v0 compiles to 15 SASS instructions per warp and only one of them is the `FADD`. The rest compute indices and addresses. The busiest SM pipeline is the LSU, and only because it has 4 lanes per SM partition against 16 for FMA.

### Occupancy only needs to be "enough"

Little's law: bytes in flight = bandwidth × latency. At ~177 GB/s and ~500 ns of latency, each of the 14 SMs needs ~6.3 KB in flight.

- **v0:** one warp has 2 loads × 32 threads × 4 B = 256 B in flight, so an SM needs ~25 warps, which is ~77% occupancy. This is where the rule of thumb "70–80% occupancy is enough" for streaming kernels comes from.
- **v2:** one warp has 1024 B in flight, so ~19% occupancy is enough.

Measured on v0:

| threads per block | occupancy | GB/s |
|---|---|---|
| 256 | 100% | 177.6 |
| 384 | 75% | 177.7 |
| 32 | 50% (16-block-per-SM limit) | 113.6 |

At 384 threads, 75% occupancy is right at the ~77% estimate (which rests on a rough 500 ns latency), and bandwidth does not drop. At 32 threads, the SM hits its 16-block limit, occupancy falls to 50%, and bandwidth drops by more than a third.

### v1: grid-stride is not faster for streaming

A grid-stride loop does not reduce memory traffic. It only changes which thread handles which element. The grid size matters, though:

| K (waves of blocks) | 1 | 8 | 32 | v0 (reference) |
|---|---|---|---|---|
| GB/s (on battery) | 125.8 | 133.6 | 140.3 | 149.6 |

Plugged in, K = 1 loses ~15% to v0 at the same 100% occupancy. The loop overhead is identical for every K (one compare and one add per element), so the loop itself is not the cause. My working hypothesis, which these numbers support but which I have not proven with a profiler: with K = 1, 448 warps each loop ~4700 times and slowly drift apart. Their reads then spread across many DRAM rows instead of one compact window. With K = 32, each warp loops only ~146 times and fresh blocks are launched in order, so the reads stay close together.

### v2: `float4` matches PyTorch

A warp's `float4` load is 512 contiguous bytes, which is 16 sectors at 100% efficiency, exactly like v0. Coalescing does not get any better. What changes:

- 4× fewer load, store and address instructions;
- 4× more bytes in flight per warp, so v2 has a ~5× margin over the occupancy it needs, where v1 only has a small one;
- each thread loops ~37 times instead of ~146, so there is less room for warps to drift apart.

PyTorch's elementwise kernel also uses 128-bit accesses for contiguous, aligned float tensors. v2 is within 1% of it.

Two traps come with 128-bit accesses:

- **Alignment.** A view such as `a[1:]` is contiguous but starts 4 bytes into the allocation. A `float4` load from it raises `misaligned address`, a sticky error that kills the CUDA context and is reported at the *next* CUDA call. v2 checks alignment before launching. Libraries usually fall back to a scalar kernel instead.
- **The tail.** When n % 4 ≠ 0, the last 1–3 elements must be handled separately, at offset `n4 * 4`. Also, n < 4 makes `n4 = 0`, so the block count has to be clamped to at least 1.

### Strided copy: losing coalescing costs up to 16× in DRAM traffic

With stride s, the 32 threads of a warp read 32 addresses s × 4 bytes apart. At s = 8, each thread sits in its own 32-byte sector, so a warp moves 1024 B to use 128 B (12.5%).

Since every element is read exactly once, why isn't the rest of each sector reused later? The neighbouring float `in[src + 1]` belongs to the next column, i.e. to thread `i + m`. At s = 8 that thread runs ~1.7 ms later, after ~256 MiB has streamed through a 1 MB L2. So **each of the s columns pulls the whole input from DRAM again**.

This gives a model that uses nothing but the measured copy bandwidth:

```
DRAM bytes = 268 MB × min(s, 16)   (reads)   +   268 MB   (writes, coalesced)
time       = DRAM bytes / 175.6 GB/s
```

| stride | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| model (ms) | 4.58 | 7.64 | 13.76 | 25.98 |
| measured (ms) | 4.53 | 7.46 | 13.80 | 26.04 |

The model agrees within ~2%. `ncu` measures 2.15 GB of DRAM reads at s = 8 and 4.30 GB at s = 16, i.e. 8× and 16× the 268 MB input.

**Why it stops at 16×:** L2 fetches from DRAM in 64-byte blocks (two sectors). From s = 16 on (threads 64 B apart), each thread already drags in a whole 64-byte block for its 4 bytes. A thread cannot cause less than one block to be moved, so s = 32 costs the same as s = 16.

**Why stride 1 misses the model (3.67 ms measured vs. 3.05 ms predicted):** the two integer divisions `i % m` and `i / m` by a runtime value compile to ~20 instructions each, taking a warp from 15 to ~65 instructions. All of them have to finish before the load can be issued, which reduces the bytes in flight. Under `ncu` the SM clock is locked lower (1.785 → 1.39 GHz). Stride 1 slows down accordingly (3.675 → 4.47 ms), while strides 8 and 16 barely change. Stride 1 is limited by the SM; larger strides are limited by DRAM, and the extra instructions hide behind it.

## Lessons learned

1. **Count bytes first, then measure.** The roofline estimate (805 MB → 4.58 ms at the practical ceiling) says v0 is already done, and a byte-counting model predicts the strided copy to within ~2%. When a measurement disagrees with the byte count (stride 1), something other than memory is the limit.
2. **For memory-bound kernels, the access pattern decides everything; occupancy and instruction count only need to be good enough.** One element per thread with contiguous indices is already at 92% of peak. Breaking coalescing costs up to 7× in time because DRAM moves whole 64-byte blocks. Occupancy above ~77% (v0) or ~19% (v2) buys nothing.
3. **Vectorized loads are about instructions and bytes in flight, not coalescing.** `float4` is worth it in real kernels (fewer instructions, more latency tolerance) but brings alignment and tail-handling obligations. Integer division by a runtime value is expensive, while division by a power-of-two constant is nearly free.

Directions that did not pay off: a grid-stride loop with exactly one wave of blocks (K = 1) is ~15% slower than v0, and v1 at K = 32 is still 6% behind v0.

## Reproduce

```
python p01-vector-add/run.py                 # test + benchmark every version, writes results.csv
python p01-vector-add/run.py -v strided      # strided copy only
python p01-vector-add/plot.py                # redraw strided.png from results.csv
ncu --section SpeedOfLight --section MemoryWorkloadAnalysis python p01-vector-add/run.py -v v0 --no-save
```

Plug in the charger: on battery, the GTX 1650 laptop drops its DRAM clock and every number above falls by ~17%.
