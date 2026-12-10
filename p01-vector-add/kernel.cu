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

    int threads = 256;  // TODO(v1)
    int blocks = num_sms * (max_threads_per_sm / threads) * 32;   // TODO(v1)

    check_launch_config(blocks, threads, "vec_add_v1");
    vec_add_v1_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                           c.data_ptr<float>(), n);
    CHECK_LAUNCH();
    return c;
}

// ============================================================ v2: float4 (nạp/ghi 128-bit)
__global__ void vec_add_v2_kernel(const float* __restrict__ a, const float* __restrict__ b,
                                  float* __restrict__ c, int n) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int n4 = n / 4;  // số khối float4 trọn vẹn

    // Nhìn cùng một vùng nhớ như mảng float4: phần tử a4[i] = a[4i .. 4i+3]
    const float4* __restrict__ a4 = reinterpret_cast<const float4*>(a);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(b);
    float4* __restrict__ c4 = reinterpret_cast<float4*>(c);

    // Thân: grid-stride như v1, nhưng mỗi vòng xử lý 4 phần tử bằng 1 lệnh load/store 128-bit
    for (int i = id; i < n4; i += stride) {
        float4 va = a4[i];
        float4 vb = b4[i];
        float4 vc;
        vc.x = va.x + vb.x;
        vc.y = va.y + vb.y;
        vc.z = va.z + vb.z;
        vc.w = va.w + vb.w;
        c4[i] = vc;
    }

    // Đuôi: 0..3 phần tử lẻ khi n không chia hết cho 4, vài thread đầu tiên làm bằng float thường
    int tail = n - n4 * 4;
    if (id < tail) {
        int j = n4 * 4 + id;
        c[j] = a[j] + b[j];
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

    // Lệnh 128-bit đòi địa chỉ chia hết cho 16 byte. Tensor torch mới cấp phát luôn thỏa,
    // nhưng view/slice (ví dụ a[1:]) thì không, nên chặn lại thay vì để kernel crash.
    TORCH_CHECK(reinterpret_cast<uintptr_t>(a.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(b.data_ptr()) % 16 == 0 &&
                reinterpret_cast<uintptr_t>(c.data_ptr()) % 16 == 0,
                "vec_add_v2: a, b, c phải căn lề 16 byte");

    int threads = 256;
    // Giữ cùng công thức với v1 (K = 32) để chỉ có một thay đổi là float4.
    // Không cần nhiều block hơn số khối float4 (n nhỏ); tối thiểu 1 block để xử lý đuôi.
    int n4 = n / 4;
    int blocks_needed = std::max(1, (n4 + threads - 1) / threads);
    int blocks = std::min(num_sms * (max_threads_per_sm / threads) * 32, blocks_needed);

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
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int m = n / stride;                  // số phần tử mỗi "cột" khi xếp in thành m hàng × stride cột
        int src = (i % m) * stride + i / m;  // thread i đọc hàng (i % m), cột (i / m)
        out[i] = in[src];                    // ghi liền nhau (coalesced), đọc cách nhau stride phần tử
    }
}

torch::Tensor copy_strided(torch::Tensor in, int64_t stride) {
    CHECK_CUDA_TENSOR(in, torch::kFloat32);
    TORCH_CHECK(stride > 0 && in.numel() % stride == 0, "n phải chia hết cho stride");
    auto out = torch::empty_like(in);
    int n = in.numel();
    if (n == 0) return out;

    // Cấu hình như v0 (mỗi thread một phần tử) để chỉ có stride là thay đổi giữa các lần đo.
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    check_launch_config(blocks, threads, "copy_strided");
    copy_strided_kernel<<<blocks, threads>>>(in.data_ptr<float>(), out.data_ptr<float>(), n,
                                             (int)stride);
    CHECK_LAUNCH();
    return out;
}
