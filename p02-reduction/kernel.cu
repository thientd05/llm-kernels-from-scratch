// P02 — reduction: sum of a FP32 array
//
// Each version is a separate kernel + host wrapper (reduce_v0 ... reduce_v4).
// Every wrapper returns a tensor of shape [1] holding the sum. Tested and benchmarked by run.py.
//
// You write: the kernel bodies and the launch configuration (the TODOs).
// Already written: input checks, output allocation, the pass-by-pass loop, launch error checks.

#include "common.cuh"

static void check_input(const torch::Tensor& x) {
    CHECK_CUDA_TENSOR(x, torch::kFloat32);
}

// n == 0 or n == 1: nothing to reduce.
static torch::Tensor small_sum(const torch::Tensor& x) {
    return x.numel() == 0 ? torch::zeros({1}, x.options()) : x.reshape({1}).clone();
}

// The tree in shared memory halves the active threads every round, so blockDim.x must be a power of two.
static void check_reduce_launch(int blocks, int threads, int n, const char* fn) {
    check_launch_config(blocks, threads, fn);
    TORCH_CHECK((threads & (threads - 1)) == 0, fn, ": threads must be a power of two (got ", threads, ")");
    TORCH_CHECK(blocks < n, fn, ": blocks (", blocks, ") must be < n (", n,
                ") so that each pass shrinks the array");
}

// ============================================================ v0: interleaved addressing
// One element per thread. Each block writes the sum of its elements to out[blockIdx.x].
__global__ void reduce_v0_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];  // blockDim.x floats, size set by the 3rd launch parameter
    // TODO(v0)
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    sdata[threadIdx.x] = (i < n) ? in[i] : 0;
    __syncthreads();
    for (int s = 1; s < blockDim.x; s *= 2) {
        if (threadIdx.x % (2*s) == 0) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

torch::Tensor reduce_v0(torch::Tensor x) {
    check_input(x);
    int n = x.numel();
    if (n <= 1) return small_sum(x);

    int threads = 256;  // TODO(v0)
    size_t smem_bytes = threads * sizeof(float);

    // Pass after pass: n values -> one partial sum per block, until one value is left.
    torch::Tensor cur = x;
    while (n > 1) {
        int blocks = (n + threads - 1) / threads;  // TODO(v0)
        check_reduce_launch(blocks, threads, n, "reduce_v0");
        auto partial = torch::empty({blocks}, x.options());
        reduce_v0_kernel<<<blocks, threads, smem_bytes>>>(cur.data_ptr<float>(),
                                                          partial.data_ptr<float>(), n);
        CHECK_LAUNCH();
        cur = partial;
        n = blocks;
    }
    return cur;
}

// ============================================================ v1: sequential addressing
__global__ void reduce_v1_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    // TODO(v1)
}

torch::Tensor reduce_v1(torch::Tensor x) {
    check_input(x);
    int n = x.numel();
    if (n <= 1) return small_sum(x);

    int threads = 0;  // TODO(v1)
    size_t smem_bytes = threads * sizeof(float);

    torch::Tensor cur = x;
    while (n > 1) {
        int blocks = 0;  // TODO(v1)
        check_reduce_launch(blocks, threads, n, "reduce_v1");
        auto partial = torch::empty({blocks}, x.options());
        reduce_v1_kernel<<<blocks, threads, smem_bytes>>>(cur.data_ptr<float>(),
                                                          partial.data_ptr<float>(), n);
        CHECK_LAUNCH();
        cur = partial;
        n = blocks;
    }
    return cur;
}

// ============================================================ v2: add many elements while loading
// Each thread first sums many elements in a register (grid-stride loop), then the block tree runs once.
__global__ void reduce_v2_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    // TODO(v2)
}

torch::Tensor reduce_v2(torch::Tensor x) {
    check_input(x);
    int n = x.numel();
    if (n <= 1) return small_sum(x);

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, x.get_device());
    int max_threads_per_sm = 0;
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor,
                           x.get_device());

    int threads = 0;  // TODO(v2)
    size_t smem_bytes = threads * sizeof(float);

    torch::Tensor cur = x;
    while (n > 1) {
        int blocks = 0;  // TODO(v2)
        check_reduce_launch(blocks, threads, n, "reduce_v2");
        auto partial = torch::empty({blocks}, x.options());
        reduce_v2_kernel<<<blocks, threads, smem_bytes>>>(cur.data_ptr<float>(),
                                                          partial.data_ptr<float>(), n);
        CHECK_LAUNCH();
        cur = partial;
        n = blocks;
    }
    return cur;
}

// ============================================================ v3: warp shuffle (__shfl_down_sync)
// Write the warp-level sum as a __device__ helper; v4 reuses it.
__global__ void reduce_v3_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    // TODO(v3)
}

torch::Tensor reduce_v3(torch::Tensor x) {
    check_input(x);
    int n = x.numel();
    if (n <= 1) return small_sum(x);

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, x.get_device());
    int max_threads_per_sm = 0;
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor,
                           x.get_device());

    int threads = 0;        // TODO(v3)
    size_t smem_bytes = 0;  // TODO(v3): how many floats does the block still need in shared memory?

    torch::Tensor cur = x;
    while (n > 1) {
        int blocks = 0;  // TODO(v3)
        check_reduce_launch(blocks, threads, n, "reduce_v3");
        auto partial = torch::empty({blocks}, x.options());
        reduce_v3_kernel<<<blocks, threads, smem_bytes>>>(cur.data_ptr<float>(),
                                                          partial.data_ptr<float>(), n);
        CHECK_LAUNCH();
        cur = partial;
        n = blocks;
    }
    return cur;
}

// ============================================================ v4: combine blocks with atomicAdd (one kernel)
// Each block adds its sum straight into out[0]; no partial array, no second pass.
__global__ void reduce_v4_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    extern __shared__ float sdata[];
    // TODO(v4)
}

torch::Tensor reduce_v4(torch::Tensor x) {
    check_input(x);
    int n = x.numel();
    if (n <= 1) return small_sum(x);

    int num_sms = 0;
    cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, x.get_device());
    int max_threads_per_sm = 0;
    cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor,
                           x.get_device());

    int threads = 0;        // TODO(v4)
    int blocks = 0;         // TODO(v4)
    size_t smem_bytes = 0;  // TODO(v4)

    auto out = torch::zeros({1}, x.options());  // atomicAdd accumulates into this, so it must start at 0
    check_reduce_launch(blocks, threads, n, "reduce_v4");
    reduce_v4_kernel<<<blocks, threads, smem_bytes>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return out;
}
