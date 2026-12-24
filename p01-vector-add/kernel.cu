// P01 — vector add / copy (FP32)
//
// Each version is a separate kernel + host wrapper (vec_add_v0, v1, v2, copy_strided).
// Tested and benchmarked by run.py.

#include "common.cuh"

static void check_add_inputs(const torch::Tensor& a, const torch::Tensor& b) {
    CHECK_CUDA_TENSOR(a, torch::kFloat32);
    CHECK_CUDA_TENSOR(b, torch::kFloat32);
    TORCH_CHECK(a.numel() == b.numel(), "a and b must have the same number of elements");
}

// ============================================================ v0: one element per thread
__global__ void vec_add_v0_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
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

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    check_launch_config(blocks, threads, "vec_add_v0");
    vec_add_v0_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ v1: grid-stride loop
__global__ void vec_add_v1_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = id; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vec_add_v1(torch::Tensor a, torch::Tensor b) {
    check_add_inputs(a, b);
    auto c = torch::empty_like(a);
    int n = a.numel();
    if (n == 0) return c;

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());

    int max_threads_per_sm = 0;
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor,
                           a.get_device());

    int threads = 256;
    int block_needed = (n + threads -1) / threads;
    int k = 32;
    int blocks = std::min(num_sms * max_threads_per_sm / threads * k, block_needed);

    check_launch_config(blocks, threads, "vec_add_v1");
    vec_add_v1_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ v2: float4 (128-bit loads/stores)
__global__ void vec_add_v2_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    int n4 = n / 4;
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
    float4* __restrict__ c4 = reinterpret_cast<float4*>(c);
    for(int i = id; i < n4; i += stride) {
        const float4 av = a4[i];
        const float4 bv = b4[i];
        float4 cv;
        cv.x = av.x + bv.x;
        cv.y = av.y + bv.y;
        cv.z = av.z + bv.z;
        cv.w = av.w + bv.w;
        c4[i] = cv;
    }
    // Tail: the 0..3 leftover elements when n is not a multiple of 4
    int tail = n - n4 * 4;
    if (id < tail) {
        int i = n4 * 4 + id;
        c[i] = a[i] + b[i];
    }
}

torch::Tensor vec_add_v2(torch::Tensor a, torch::Tensor b) {
    check_add_inputs(a, b);
    auto c = torch::empty_like(a);
    int n = a.numel();
    if (n == 0) return c;

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, a.get_device());

    int max_threads_per_sm = 0;
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor,
                           a.get_device());

    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(c.data_ptr()) % 16 == 0,
                "vec_add_v2: a, b, c must be 16-byte aligned");

    int n4 = n / 4;
    int threads = 256;
    int block_needed = std::max(1, (n4 + threads - 1) / threads);
    int k = 32;
    int blocks = std::min(num_sms * max_threads_per_sm / threads * k, block_needed);

    check_launch_config(blocks, threads, "vec_add_v2");
    vec_add_v2_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ strided copy (loses coalescing)
__global__ void copy_strided_kernel(const float* __restrict__ in, float* __restrict__ out,
                                    int n, int stride) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < n) {
        int rows = n / stride;
        int src = (id % rows) * stride + (id / rows);
        out[id] = in[src];
    }
}

torch::Tensor copy_strided(torch::Tensor in, int64_t stride) {
    CHECK_CUDA_TENSOR(in, torch::kFloat32);
    TORCH_CHECK(stride > 0 && in.numel() % stride == 0, "n must be divisible by stride");
    auto out = torch::empty_like(in);
    int n = in.numel();
    if (n == 0) return out;

    int threads =  256;
    int blocks = (n + threads - 1) / threads;
    check_launch_config(blocks, threads, "copy_strided");
    copy_strided_kernel<<<blocks, threads>>>(in.data_ptr<float>(), out.data_ptr<float>(), n,
                                             (int)stride);
    CHECK_LAUNCH();
    return out;
}
