# llm-kernels-from-scratch

A self-study and knowledge-sharing project on CUDA and GPU kernels for LLM inference. I rewrite, from scratch, the kernels an LLM needs at inference time, from the basics (vector add, reduction, softmax) to advanced ones (tensor-core GEMM, FlashAttention, paged decode attention), and explain the results I measure.

After each part, I package what I learned (knowledge, practical experience, and the attempts that did not pay off) into documentation, so that the next person can understand it without retracing every step. The repo is updated continuously and serves as a knowledge base.

## How each part is built, and why

| Step | What | Why |
|---|---|---|
| 1. Theoretical limit | Compute bytes read/written, FLOPs and the minimum run time on the GPU in use (roofline) | Knowing the ceiling tells you whether a kernel is fast enough and when to stop |
| 2. Version ladder v0 → vN | Start from a naive kernel; each version adds exactly **one** technique | The effect of every technique can be isolated, including the ones that make things slower |
| 3. Predict before measuring | Write down the expectation (how much faster, which profiler metrics should change) | Wrong predictions are where most of the learning happens |
| 4. Correctness | Compare against PyTorch over many sizes, including odd ones (FP32 `rtol=1e-4, atol=1e-5`; FP16 `1e-2`) | A fast kernel that is wrong is worthless |
| 5. Benchmark | 10 warm-up runs, 100 timed runs with CUDA events, median; report GB/s or TFLOPS and % of peak; compare with PyTorch / cuBLAS | A single run is not trustworthy, especially on a laptop that throttles |
| 6. Explain with profiling | Use Nsight Compute (`ncu`), SASS (`cuobjdump`) and `-Xptxas -v` to answer *why* a kernel is fast or slow | Numbers alone teach nothing reusable for the next kernel |
| 7. Package | Write the part's `README.md` in my own words | Being able to explain it to someone else is the test of having understood it |

Each part's documentation (`pXX-<op>/README.md`) covers:

- **Problem:** the formula, where the op sits in a decoder layer, whether it is memory-bound or compute-bound, and its theoretical limit.
- **Versions:** which technique each version adds, and why.
- **Results:** time, bandwidth/TFLOPS and % of peak, compared with PyTorch / cuBLAS.
- **Explanation:** what the profiler shows, and which simple model matches the measurements.
- **Lessons learned:** what is worth remembering and reusing in later kernels, including directions that did not work.

## Index and results

| Part | Op | Class | Status | Best version | % peak | GPU |
|---|---|---|---|---|---|---|
| [P01](p01-vector-add/) | Vector add / copy | memory-bound | done | v0: 177.3 GB/s (PyTorch: 176.9) | 92.3 | GTX 1650 |
| [P02](p02-reduction/) | Reduction | memory-bound | not started | — | — | — |
| [P03](p03-softmax/) | Row-wise softmax | memory-bound | not started | — | — | — |
| [P04](p04-rmsnorm/) | RMSNorm + residual | memory-bound | not started | — | — | — |
| [P05](p05-swiglu-rope/) | SwiGLU, RoPE | memory-bound | not started | — | — | — |
| [P06](p06-sgemm/) | SGEMM FP32 | compute-bound | not started | — | — | — |
| [P07](p07-hgemm-tensorcore/) | HGEMM FP16 tensor core | compute-bound | not started | — | — | — |
| [P08](p08-autotuner/) | GEMM auto-tuner | compute-bound | not started | — | — | — |
| [P09](p09-gemv-decode/) | GEMV decode | memory-bound | not started | — | — | — |
| [P10](p10-flash-attention/) | Prefill attention (FlashAttention) | compute-bound | not started | — | — | — |
| [P11](p11-paged-decode-attention/) | Paged decode attention | memory-bound | not started | — | — | — |
| [P12](p12-gemv-int8/) | GEMV W8A16 | memory-bound | not started | — | — | — |
| [P13](p13-triton/) | Triton softmax, GEMM | — | not started | — | — | — |
| [P14](p14-hip-port/) | Port to HIP | — | not started | — | — | MI300X |
| [P15](p15-mfma-gemm/) | Matrix-core GEMM (MFMA) | compute-bound | not started | — | — | MI300X |
| [Capstone](capstone-decode-layer/) | One decode step of a decoder layer | — | not started | — | — | MI300X |

% peak is relative to the GPU's theoretical DRAM bandwidth (GTX 1650: 192 GB/s). Detailed measurements for each part are in `pXX-<op>/results.csv`.

## GPUs

| GPU | Architecture | Notes |
|---|---|---|
| GTX 1650 laptop | Turing `sm_75`, 4 GB, 14 SMs | No tensor cores; main machine, full `ncu` access |
| RTX 3090 / 4090 | `sm_86` / `sm_89` | Tensor cores (rented) |
| AMD MI300X | CDNA3 `gfx942` | Wavefront 64, matrix cores |

## Layout

```
common/       bench.py (CUDA events, median, GB/s, TFLOPS, % peak), roofline.py, common.cuh
pXX-<op>/     kernel.cu (<op>_v0, <op>_v1, ...), run.py (test + benchmark), results.csv, README.md (write-up)
```

Re-running a part (requires PyTorch with CUDA and `nvcc`):

```
python p01-vector-add/run.py              # correctness test + benchmark of every version, writes results.csv
python p01-vector-add/run.py -v v0 v2     # selected versions only
python p01-vector-add/run.py --no-save    # do not write results.csv
```

## How I learn

I learn with Claude Code acting as a tutor: it gives hints, reviews my code and asks questions, while I write the kernels myself. At the end of each part comes an oral review: short questions on every version, and every kernel is deleted and rewritten from memory, without looking at the original code, before moving on to the next part.

## Changelog

- 2026-12-24: P01 done: write-up, strided-copy chart and a byte-counting model that predicts it within ~2%; every kernel rewritten from memory.
- 2026-12-10: P01 strided copy (stride 1 → 32): losing coalescing makes the copy up to 7× slower.
- 2026-12-08: P01 v1 (grid-stride), v2 (`float4`), comparison with PyTorch.
- 2026-12-02: P01 v0: 177.3 GB/s, 92.3 % of peak.
- 2026-12-01: repo created.
