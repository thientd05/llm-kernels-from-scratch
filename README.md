# llm-kernels-from-scratch

Tự viết GPU kernel cho LLM inference từ đầu: CUDA → GEMM → kernel cho LLM → port sang AMD (HIP/ROCm). Mỗi op đi qua nhiều phiên bản (v0 → vN), mỗi phiên bản thêm một kỹ thuật tối ưu và được đo, so sánh với PyTorch / cuBLAS / hipBLASLt.

## GPU

| GPU | Kiến trúc | Ghi chú |
|---|---|---|
| GTX 1650 laptop | Turing `sm_75`, 4 GB | Không có tensor core |
| RTX 3090 / 4090 | `sm_86` / `sm_89` | Tensor core (máy thuê) |
| AMD MI300X | CDNA3 `gfx942` | Wavefront 64, matrix core |

## Mục lục và kết quả

| Project | Op | Nhóm | Phiên bản tốt nhất | % peak | GPU |
|---|---|---|---|---|---|
| [P01](p01-vector-add/) | Vector add / copy | memory-bound | — | — | — |
| [P02](p02-reduction/) | Reduction | memory-bound | — | — | — |
| [P03](p03-softmax/) | Softmax theo hàng | memory-bound | — | — | — |
| [P04](p04-rmsnorm/) | RMSNorm + residual | memory-bound | — | — | — |
| [P05](p05-swiglu-rope/) | SwiGLU, RoPE | memory-bound | — | — | — |
| [P06](p06-sgemm/) | SGEMM FP32 | compute-bound | — | — | — |
| [P07](p07-hgemm-tensorcore/) | HGEMM FP16 tensor core | compute-bound | — | — | — |
| [P08](p08-autotuner/) | Auto-tuner GEMM | compute-bound | — | — | — |
| [P09](p09-gemv-decode/) | GEMV decode | memory-bound | — | — | — |
| [P10](p10-flash-attention/) | Attention prefill (FlashAttention) | compute-bound | — | — | — |
| [P11](p11-paged-decode-attention/) | Paged decode attention | memory-bound | — | — | — |
| [P12](p12-gemv-int8/) | GEMV W8A16 | memory-bound | — | — | — |
| [P13](p13-triton/) | Triton softmax, GEMM | — | — | — | — |
| [P14](p14-hip-port/) | Port sang HIP | — | — | — | MI300X |
| [P15](p15-mfma-gemm/) | GEMM matrix core (MFMA) | compute-bound | — | — | MI300X |
| [Capstone](capstone-decode-layer/) | Một bước decode của decoder layer | — | — | — | MI300X |

## Cấu trúc

```
common/       bench.py (CUDA event, trung vị, GB/s, TFLOPS), roofline.py
pXX-<op>/     kernel.cu (<op>_v0, <op>_v1, ...), run.py, results.csv, README.md
```
