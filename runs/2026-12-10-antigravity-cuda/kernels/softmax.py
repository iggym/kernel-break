import torch
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
void softmax_cuda(torch::Tensor x, torch::Tensor out);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kWarpSize = 32;

template <typename T>
struct alignas(16) Vec128 {
    static constexpr int kElems = 16 / sizeof(T);
    T val[kElems];
};

struct OnlineSoftmax {
    float m;
    float d;
};

__device__ __forceinline__ OnlineSoftmax online_update(OnlineSoftmax s, float val) {
    // Single-exp online update; guards against (-inf) - (-inf) -> NaN.
    if (val > s.m) {
        float d = (s.d == 0.0f) ? 1.0f : (s.d * expf(s.m - val) + 1.0f);
        return {val, d};
    } else if (val == s.m) {
        return {s.m, s.d + ((s.m == -CUDART_INF_F) ? 0.0f : 1.0f)};
    } else {
        return {s.m, s.d + expf(val - s.m)};
    }
}

__device__ __forceinline__ OnlineSoftmax online_combine(OnlineSoftmax a, OnlineSoftmax b) {
    if (a.d == 0.0f && a.m == -CUDART_INF_F) return b;
    if (b.d == 0.0f && b.m == -CUDART_INF_F) return a;
    float new_m = (a.m >= b.m) ? a.m : b.m;
    // Propagate NaN explicitly (IEEE fmaxf would swallow NaN).
    if (isnan(a.m) || isnan(b.m)) {
        return {CUDART_NAN_F, CUDART_NAN_F};
    }
    if (new_m == -CUDART_INF_F) {
        return {-CUDART_INF_F, 0.0f};
    }
    float d = a.d * expf(a.m - new_m) + b.d * expf(b.m - new_m);
    return {new_m, d};
}

__device__ __forceinline__ OnlineSoftmax warp_reduce_online(OnlineSoftmax s) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        OnlineSoftmax other;
        other.m = __shfl_xor_sync(0xffffffffu, s.m, offset);
        other.d = __shfl_xor_sync(0xffffffffu, s.d, offset);
        s = online_combine(s, other);
    }
    return s;
}

// Fast path for small rows (N <= 256): one warp per row, register-cached
// so global memory is read only once and no __syncthreads() is needed.
template <typename T, int kWarpsPerBlock>
__global__ void softmax_warp_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t out_s0
) {
    constexpr int kMaxRegs = 8; // 8 * 32 = 256 elements per warp
    int warp_id = threadIdx.x / kWarpSize;
    int lane = threadIdx.x % kWarpSize;
    int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
         row < M;
         row += total_warps) {
        const T* x_row = x + row * x_s0;
        T* out_row = out + row * out_s0;

        float reg[kMaxRegs];
        float max_val = -CUDART_INF_F;
        int count = 0;

        #pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            int col = lane + i * kWarpSize;
            if (col < N) {
                float v = static_cast<float>(x_row[col]);
                reg[i] = v;
                if (isnan(v) || v > max_val) {
                    max_val = v;
                }
                count = i + 1;
            }
        }

        // Warp-level max reduction with NaN propagation.
        #pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            float other = __shfl_xor_sync(0xffffffffu, max_val, offset);
            if (isnan(other) || (!isnan(max_val) && other > max_val)) {
                max_val = other;
            }
        }

        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            if (i < count) {
                float e = expf(reg[i] - max_val);
                reg[i] = e;
                sum += e;
            }
        }

        #pragma unroll
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }

        float inv_sum = 1.0f / sum;
        #pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            if (i < count) {
                int col = lane + i * kWarpSize;
                out_row[col] = static_cast<T>(reg[i] * inv_sum);
            }
        }
    }
}

// Medium rows (256 < N <= 4096, contiguous inner dim): one block per row,
// caches the row in FP32 shared memory (<= 16 KB) to avoid a second global read.
template <typename T, int kBlockSize>
__global__ void softmax_smem_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t out_s0
) {
    static_assert(kBlockSize % kWarpSize == 0, "kBlockSize must be a multiple of 32");
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    using Vec = Vec128<T>;
    static_assert(sizeof(Vec) == 16, "Vec128 must be 16 bytes");

    extern __shared__ float smem_row[];
    __shared__ OnlineSoftmax warp_stats[kNumWarps];

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize;
    int lane = tid % kWarpSize;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = x + row * x_s0;
        T* out_row = out + row * out_s0;

        OnlineSoftmax local = {-CUDART_INF_F, 0.0f};
        bool x_aligned = (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0;

        if (x_aligned) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec v = x_vec[i];
                int64_t base = i * Vec::kElems;
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    float f = static_cast<float>(v.val[k]);
                    smem_row[base + k] = f;
                    local = online_update(local, f);
                }
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                float f = static_cast<float>(x_row[col]);
                smem_row[col] = f;
                local = online_update(local, f);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                float f = static_cast<float>(x_row[col]);
                smem_row[col] = f;
                local = online_update(local, f);
            }
        }

        local = warp_reduce_online(local);
        if (lane == 0) {
            warp_stats[warp_id] = local;
        }
        __syncthreads();

        if (warp_id == 0) {
            OnlineSoftmax s = (lane < kNumWarps) ? warp_stats[lane] : OnlineSoftmax{-CUDART_INF_F, 0.0f};
            s = warp_reduce_online(s);
            if (lane == 0) {
                warp_stats[0] = s;
            }
        }
        __syncthreads();

        float row_max = warp_stats[0].m;
        float inv_sum = 1.0f / warp_stats[0].d;
        bool out_aligned = (reinterpret_cast<uintptr_t>(out_row) & 15u) == 0;

        if (out_aligned) {
            int64_t vec_n = N / Vec::kElems;
            Vec* out_vec = reinterpret_cast<Vec*>(out_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec v;
                int64_t base = i * Vec::kElems;
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    v.val[k] = static_cast<T>(expf(smem_row[base + k] - row_max) * inv_sum);
                }
                out_vec[i] = v;
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                out_row[col] = static_cast<T>(expf(smem_row[col] - row_max) * inv_sum);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                out_row[col] = static_cast<T>(expf(smem_row[col] - row_max) * inv_sum);
            }
        }
        // Ensure all reads of smem_row finish before next grid-stride row overwrites it.
        __syncthreads();
    }
}

// General streaming online-softmax kernel: handles arbitrarily large N and
// arbitrary 2D strides, using 128-bit vectorized loads/stores when contiguous & aligned.
template <typename T, int kBlockSize>
__global__ void softmax_streaming_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t x_s1,
    int64_t out_s0,
    int64_t out_s1
) {
    static_assert(kBlockSize % kWarpSize == 0, "kBlockSize must be a multiple of 32");
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    using Vec = Vec128<T>;

    __shared__ OnlineSoftmax warp_stats[kNumWarps];

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize;
    int lane = tid % kWarpSize;
    bool inner_contig = (x_s1 == 1 && out_s1 == 1);

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = x + row * x_s0;
        T* out_row = out + row * out_s0;

        OnlineSoftmax local = {-CUDART_INF_F, 0.0f};
        bool x_vec_ok = (x_s1 == 1) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);

        if (x_vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec v = x_vec[i];
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    local = online_update(local, static_cast<float>(v.val[k]));
                }
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                local = online_update(local, static_cast<float>(x_row[col]));
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                local = online_update(local, static_cast<float>(x_row[col * x_s1]));
            }
        }

        local = warp_reduce_online(local);
        if (lane == 0) {
            warp_stats[warp_id] = local;
        }
        __syncthreads();

        if (warp_id == 0) {
            OnlineSoftmax s = (lane < kNumWarps) ? warp_stats[lane] : OnlineSoftmax{-CUDART_INF_F, 0.0f};
            s = warp_reduce_online(s);
            if (lane == 0) {
                warp_stats[0] = s;
            }
        }
        __syncthreads();

        float row_max = warp_stats[0].m;
        float inv_sum = 1.0f / warp_stats[0].d;
        bool both_vec_ok = inner_contig
            && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0)
            && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0);

        if (both_vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            Vec* out_vec = reinterpret_cast<Vec*>(out_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec in_v = x_vec[i];
                Vec out_v;
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    out_v.val[k] = static_cast<T>(expf(static_cast<float>(in_v.val[k]) - row_max) * inv_sum);
                }
                out_vec[i] = out_v;
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                out_row[col] = static_cast<T>(expf(static_cast<float>(x_row[col]) - row_max) * inv_sum);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                float f = static_cast<float>(x_row[col * x_s1]);
                out_row[col * out_s1] = static_cast<T>(expf(f - row_max) * inv_sum);
            }
        }
        __syncthreads();
    }
}

template <typename T>
void launch_softmax(const torch::Tensor& x, torch::Tensor& out, cudaStream_t stream) {
    int64_t M = x.size(0);
    int64_t N = x.size(1);
    int64_t x_s0 = x.stride(0), x_s1 = x.stride(1);
    int64_t out_s0 = out.stride(0), out_s1 = out.stride(1);
    bool inner_contig = (x_s1 == 1 && out_s1 == 1);

    constexpr int64_t kMaxGrid = 65535;
    if (inner_contig && N <= 256) {
        constexpr int kWarpsPerBlock = 8;
        int64_t blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        int grid = static_cast<int>(blocks < kMaxGrid ? blocks : kMaxGrid);
        softmax_warp_kernel<T, kWarpsPerBlock><<<grid, kWarpsPerBlock * kWarpSize, 0, stream>>>(
            x.data_ptr<T>(), out.data_ptr<T>(), M, N, x_s0, out_s0);
    } else if (inner_contig && N <= 4096) {
        constexpr int kBlockSize = 256;
        int grid = static_cast<int>(M < kMaxGrid ? M : kMaxGrid);
        size_t smem_bytes = static_cast<size_t>(N) * sizeof(float);
        softmax_smem_kernel<T, kBlockSize><<<grid, kBlockSize, smem_bytes, stream>>>(
            x.data_ptr<T>(), out.data_ptr<T>(), M, N, x_s0, out_s0);
    } else {
        constexpr int kBlockSize = 256;
        int grid = static_cast<int>(M < kMaxGrid ? M : kMaxGrid);
        softmax_streaming_kernel<T, kBlockSize><<<grid, kBlockSize, 0, stream>>>(
            x.data_ptr<T>(), out.data_ptr<T>(), M, N, x_s0, x_s1, out_s0, out_s1);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void softmax_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && out.is_cuda(), "softmax: x and out must be CUDA tensors");
    TORCH_CHECK(x.device() == out.device(), "softmax: x and out must be on the same device");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "softmax: x and out must be 2D tensors [M, N]");
    TORCH_CHECK(x.sizes() == out.sizes(), "softmax: x and out must have the same shape");
    TORCH_CHECK(x.scalar_type() == out.scalar_type(), "softmax: x and out must have the same dtype");

    if (x.size(0) == 0 || x.size(1) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (x.scalar_type()) {
        case at::ScalarType::Float:
            launch_softmax<float>(x, out, stream);
            break;
        case at::ScalarType::Half:
            launch_softmax<at::Half>(x, out, stream);
            break;
        case at::ScalarType::BFloat16:
            launch_softmax<at::BFloat16>(x, out, stream);
            break;
        default:
            TORCH_CHECK(false, "softmax: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}
"""

_ext = load_inline(
    name="kernels_softmax_cuda",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["softmax_cuda"],
    extra_cuda_cflags=["-O3"],
)


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    _ext.softmax_cuda(x, out)
