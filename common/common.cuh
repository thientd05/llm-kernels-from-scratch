// Shared header for every kernel.cu (added to the include path by bench.load_cuda).
#pragma once

#include <torch/types.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

// Never hard-code 32: porting to AMD (wavefront 64) only needs a change here.
constexpr int WARP_SIZE = 32;

// Check for launch errors (cudaGetLastError) right after <<<...>>>.
#define CHECK_LAUNCH() C10_CUDA_KERNEL_LAUNCH_CHECK()

#define CHECK_CUDA_TENSOR(x, dtype)                                         \
    TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor");                \
    TORCH_CHECK((x).is_contiguous(), #x " must be contiguous");             \
    TORCH_CHECK((x).scalar_type() == (dtype), #x " has the wrong dtype")

// Fail with a clear message when the launch configuration has not been set.
inline void check_launch_config(int blocks, int threads, const char* fn) {
    TORCH_CHECK(blocks > 0 && threads > 0, fn,
                ": blocks/threads not set (currently ", blocks, "/", threads, ")");
}
