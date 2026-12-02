// P01 — vector add / copy (FP32)
//
// Cậu viết: thân kernel và cấu hình launch (các chỗ TODO).
// Tớ viết sẵn: kiểm tra input, cấp phát output, kiểm tra lỗi launch.
// Xong một phiên bản thì gõ `check`.

#include "common.cuh"

static void check_add_inputs(const torch::Tensor& a, const torch::Tensor& b) {
    CHECK_CUDA_TENSOR(a, torch::kFloat32);
    CHECK_CUDA_TENSOR(b, torch::kFloat32);
    TORCH_CHECK(a.numel() == b.numel(), "a và b phải cùng số phần tử");
}

// ============================================================ v0: mỗi thread một phần tử
__global__ void vec_add_v0_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    // TODO(v0)
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        c[id] = a[id] + b[id];
    }
}

torch::Tensor vec_add_v0(torch::Tensor a, torch::Tensor b) {
    check_add_inputs(a, b);
    auto c = torch::empty_like(a);
    int n = a.numel();
    if (n == 0) return c;

    int threads = 256;  // TODO(v0)
    int blocks = (n + threads - 1) / threads;   // TODO(v0)

    check_launch_config(blocks, threads, "vec_add_v0");
    vec_add_v0_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ v1: grid-stride loop
__global__ void vec_add_v1_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    // TODO(v1)
}

torch::Tensor vec_add_v1(torch::Tensor a, torch::Tensor b) {
    check_add_inputs(a, b);
    auto c = torch::empty_like(a);
    int n = a.numel();
    if (n == 0) return c;

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());

    int threads = 0;  // TODO(v1)
    int blocks = 0;   // TODO(v1)

    check_launch_config(blocks, threads, "vec_add_v1");
    vec_add_v1_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ v2: float4 (nạp/ghi 128-bit)
__global__ void vec_add_v2_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    // TODO(v2)
}

torch::Tensor vec_add_v2(torch::Tensor a, torch::Tensor b) {
    check_add_inputs(a, b);
    auto c = torch::empty_like(a);
    int n = a.numel();
    if (n == 0) return c;

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());

    int threads = 0;  // TODO(v2)
    int blocks = 0;   // TODO(v2)

    check_launch_config(blocks, threads, "vec_add_v2");
    vec_add_v2_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ copy theo bước nhảy (mất coalescing)
// out[i] = in[src(i)], với m = n / stride và src(i) = (i % m) * stride + i / m.
// stride = 1 là copy thường; stride lớn thì 32 thread liền nhau trong một warp đọc 32 địa chỉ
// cách nhau stride * 4 byte. Mỗi phần tử vẫn được đọc đúng một lần (src là một hoán vị).
__global__ void copy_strided_kernel(const float* __restrict__ in, float* __restrict__ out,
                                    int n, int stride) {
    // TODO(strided)
}

torch::Tensor copy_strided(torch::Tensor in, int64_t stride) {
    CHECK_CUDA_TENSOR(in, torch::kFloat32);
    TORCH_CHECK(stride > 0 && in.numel() % stride == 0, "n phải chia hết cho stride");
    auto out = torch::empty_like(in);
    int n = in.numel();
    if (n == 0) return out;

    int threads = 0;  // TODO(strided)
    int blocks = 0;   // TODO(strided)

    check_launch_config(blocks, threads, "copy_strided");
    copy_strided_kernel<<<blocks, threads>>>(in.data_ptr<float>(), out.data_ptr<float>(), n,
                                             (int)stride);
    CHECK_LAUNCH();
    return out;
}
