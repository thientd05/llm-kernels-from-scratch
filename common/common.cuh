// Header dùng chung cho mọi kernel.cu (được thêm vào include path bởi bench.load_cuda).
#pragma once

#include <torch/types.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAException.h>

// Không gõ cứng 32: khi port sang AMD (wavefront 64) chỉ cần đổi ở đây.
constexpr int WARP_SIZE = 32;

// Kiểm tra lỗi launch (cudaGetLastError) ngay sau <<<...>>>.
#define CHECK_LAUNCH() C10_CUDA_KERNEL_LAUNCH_CHECK()

#define CHECK_CUDA_TENSOR(x, dtype)                                         \
    TORCH_CHECK((x).is_cuda(), #x " phải nằm trên GPU");                    \
    TORCH_CHECK((x).is_contiguous(), #x " phải contiguous");                \
    TORCH_CHECK((x).scalar_type() == (dtype), #x " sai dtype")

// Báo lỗi rõ ràng khi chưa điền cấu hình launch.
inline void check_launch_config(int blocks, int threads, const char* fn) {
    TORCH_CHECK(blocks > 0 && threads > 0, fn,
                ": chưa đặt blocks/threads (đang là ", blocks, "/", threads, ")");
}
