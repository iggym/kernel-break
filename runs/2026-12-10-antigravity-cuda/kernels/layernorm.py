from typing import Optional
import torch
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
void layernorm_cuda(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight,
    c10::optional<torch::Tensor> bias,
    double eps,
    torch::Tensor out
);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kWarpSize = 32;

template <typename T>
struct alignas(16) Vec128 {
    static constexpr int kElems = 16 / sizeof(T);
    T val[kElems];
};

// Welford's online algorithm state for numerically stable single-pass mean/variance.
struct WelfordData {
    float mean;
    float m2;
    int64_t count;
};

__device__ __forceinline__ WelfordData welford_update(WelfordData s, float val) {
    int64_t new_count = s.count + 1;
    float delta = val - s.mean;
    float new_mean = s.mean + delta / static_cast<float>(new_count);
    float delta2 = val - new_mean;
    return {new_mean, s.m2 + delta * delta2, new_count};
}

// Chan's parallel Welford merge formula.
__device__ __forceinline__ WelfordData welford_combine(WelfordData a, WelfordData b) {
    if (a.count == 0) return b;
    if (b.count == 0) return a;
    int64_t total = a.count + b.count;
    float delta = b.mean - a.mean;
    float ratio = static_cast<float>(b.count) / static_cast<float>(total);
    float new_mean = a.mean + delta * ratio;
    float new_m2 = a.m2 + b.m2 + delta * delta * (static_cast<float>(a.count) * ratio);
    return {new_mean, new_m2, total};
}

__device__ __forceinline__ WelfordData warp_reduce_welford(WelfordData s) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        WelfordData other;
        other.mean = __shfl_xor_sync(0xffffffffu, s.mean, offset);
        other.m2 = __shfl_xor_sync(0xffffffffu, s.m2, offset);
        other.count = static_cast<int64_t>(
            __shfl_xor_sync(0xffffffffu, static_cast<long long>(s.count), offset));
        s = welford_combine(s, other);
    }
    return s;
}

// Fast path for small hidden sizes (N <= 256, contiguous inner dim):
// one warp per row, register-cached so x is read from global memory only once.
template <typename T, int kWarpsPerBlock>
__global__ void layernorm_warp_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t out_s0,
    float eps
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
        WelfordData local = {0.0f, 0.0f, 0};
        int count = 0;

        #pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            int col = lane + i * kWarpSize;
            if (col < N) {
                float v = static_cast<float>(x_row[col]);
                reg[i] = v;
                local = welford_update(local, v);
                count = i + 1;
            }
        }

        WelfordData stats = warp_reduce_welford(local);
        float mean = stats.mean;
        float rstd = rsqrtf(stats.m2 / static_cast<float>(N) + eps);

        #pragma unroll
        for (int i = 0; i < kMaxRegs; ++i) {
            if (i < count) {
                int col = lane + i * kWarpSize;
                float norm = (reg[i] - mean) * rstd;
                if (weight != nullptr) {
                    norm *= static_cast<float>(weight[col]);
                }
                if (bias != nullptr) {
                    norm += static_cast<float>(bias[col]);
                }
                out_row[col] = static_cast<T>(norm);
            }
        }
    }
}

// Medium hidden sizes (256 < N <= 4096, contiguous inner dim):
// one block per row, caches x in FP32 shared memory (<= 16 KB) for a single global read of x.
template <typename T, int kBlockSize>
__global__ void layernorm_smem_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t out_s0,
    float eps
) {
    static_assert(kBlockSize % kWarpSize == 0, "kBlockSize must be a multiple of 32");
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    using Vec = Vec128<T>;
    static_assert(sizeof(Vec) == 16, "Vec128 must be 16 bytes");

    extern __shared__ float smem_row[];
    __shared__ WelfordData warp_stats[kNumWarps];

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize;
    int lane = tid % kWarpSize;

    bool w_aligned = (weight == nullptr) || ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0);
    bool b_aligned = (bias == nullptr) || ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0);

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = x + row * x_s0;
        T* out_row = out + row * out_s0;

        WelfordData local = {0.0f, 0.0f, 0};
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
                    local = welford_update(local, f);
                }
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                float f = static_cast<float>(x_row[col]);
                smem_row[col] = f;
                local = welford_update(local, f);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                float f = static_cast<float>(x_row[col]);
                smem_row[col] = f;
                local = welford_update(local, f);
            }
        }

        local = warp_reduce_welford(local);
        if (lane == 0) {
            warp_stats[warp_id] = local;
        }
        __syncthreads();

        if (warp_id == 0) {
            WelfordData s = (lane < kNumWarps) ? warp_stats[lane] : WelfordData{0.0f, 0.0f, 0};
            s = warp_reduce_welford(s);
            if (lane == 0) {
                warp_stats[0] = s;
            }
        }
        __syncthreads();

        float mean = warp_stats[0].mean;
        float rstd = rsqrtf(warp_stats[0].m2 / static_cast<float>(N) + eps);
        bool out_vec_ok = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0) && w_aligned && b_aligned;

        if (out_vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* w_vec = reinterpret_cast<const Vec*>(weight);
            const Vec* b_vec = reinterpret_cast<const Vec*>(bias);
            Vec* out_vec = reinterpret_cast<Vec*>(out_row);

            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec w_v, b_v, out_v;
                if (weight != nullptr) w_v = w_vec[i];
                if (bias != nullptr) b_v = b_vec[i];
                int64_t base = i * Vec::kElems;
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    float norm = (smem_row[base + k] - mean) * rstd;
                    if (weight != nullptr) norm *= static_cast<float>(w_v.val[k]);
                    if (bias != nullptr) norm += static_cast<float>(b_v.val[k]);
                    out_v.val[k] = static_cast<T>(norm);
                }
                out_vec[i] = out_v;
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                float norm = (smem_row[col] - mean) * rstd;
                if (weight != nullptr) norm *= static_cast<float>(weight[col]);
                if (bias != nullptr) norm += static_cast<float>(bias[col]);
                out_row[col] = static_cast<T>(norm);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                float norm = (smem_row[col] - mean) * rstd;
                if (weight != nullptr) norm *= static_cast<float>(weight[col]);
                if (bias != nullptr) norm += static_cast<float>(bias[col]);
                out_row[col] = static_cast<T>(norm);
            }
        }
        __syncthreads();
    }
}

// General streaming Welford LayerNorm: supports arbitrarily large N and arbitrary strides.
template <typename T, int kBlockSize>
__global__ void layernorm_streaming_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t x_s1,
    int64_t w_s0,
    int64_t b_s0,
    int64_t out_s0,
    int64_t out_s1,
    float eps
) {
    static_assert(kBlockSize % kWarpSize == 0, "kBlockSize must be a multiple of 32");
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    using Vec = Vec128<T>;

    __shared__ WelfordData warp_stats[kNumWarps];

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize;
    int lane = tid % kWarpSize;

    bool wb_vec_ok = ((weight == nullptr) || (w_s0 == 1 && ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0)))
                  && ((bias == nullptr) || (b_s0 == 1 && ((reinterpret_cast<uintptr_t>(bias) & 15u) == 0)));

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = x + row * x_s0;
        T* out_row = out + row * out_s0;

        WelfordData local = {0.0f, 0.0f, 0};
        bool x_vec_ok = (x_s1 == 1) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);

        if (x_vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec v = x_vec[i];
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    local = welford_update(local, static_cast<float>(v.val[k]));
                }
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                local = welford_update(local, static_cast<float>(x_row[col]));
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                local = welford_update(local, static_cast<float>(x_row[col * x_s1]));
            }
        }

        local = warp_reduce_welford(local);
        if (lane == 0) {
            warp_stats[warp_id] = local;
        }
        __syncthreads();

        if (warp_id == 0) {
            WelfordData s = (lane < kNumWarps) ? warp_stats[lane] : WelfordData{0.0f, 0.0f, 0};
            s = warp_reduce_welford(s);
            if (lane == 0) {
                warp_stats[0] = s;
            }
        }
        __syncthreads();

        float mean = warp_stats[0].mean;
        float rstd = rsqrtf(warp_stats[0].m2 / static_cast<float>(N) + eps);
        bool all_vec_ok = x_vec_ok && (out_s1 == 1)
            && ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0) && wb_vec_ok;

        if (all_vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            const Vec* w_vec = reinterpret_cast<const Vec*>(weight);
            const Vec* b_vec = reinterpret_cast<const Vec*>(bias);
            Vec* out_vec = reinterpret_cast<Vec*>(out_row);

            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec in_v = x_vec[i];
                Vec w_v, b_v, out_v;
                if (weight != nullptr) w_v = w_vec[i];
                if (bias != nullptr) b_v = b_vec[i];
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    float norm = (static_cast<float>(in_v.val[k]) - mean) * rstd;
                    if (weight != nullptr) norm *= static_cast<float>(w_v.val[k]);
                    if (bias != nullptr) norm += static_cast<float>(b_v.val[k]);
                    out_v.val[k] = static_cast<T>(norm);
                }
                out_vec[i] = out_v;
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                float norm = (static_cast<float>(x_row[col]) - mean) * rstd;
                if (weight != nullptr) norm *= static_cast<float>(weight[col]);
                if (bias != nullptr) norm += static_cast<float>(bias[col]);
                out_row[col] = static_cast<T>(norm);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                float norm = (static_cast<float>(x_row[col * x_s1]) - mean) * rstd;
                if (weight != nullptr) norm *= static_cast<float>(weight[col * w_s0]);
                if (bias != nullptr) norm += static_cast<float>(bias[col * b_s0]);
                out_row[col * out_s1] = static_cast<T>(norm);
            }
        }
        __syncthreads();
    }
}

template <typename T>
void launch_layernorm(
    const torch::Tensor& x,
    const c10::optional<torch::Tensor>& weight,
    const c10::optional<torch::Tensor>& bias,
    float eps,
    torch::Tensor& out,
    cudaStream_t stream
) {
    int64_t M = x.size(0);
    int64_t N = x.size(1);
    int64_t x_s0 = x.stride(0), x_s1 = x.stride(1);
    int64_t out_s0 = out.stride(0), out_s1 = out.stride(1);
    const T* w_ptr = weight.has_value() ? weight->data_ptr<T>() : nullptr;
    const T* b_ptr = bias.has_value() ? bias->data_ptr<T>() : nullptr;
    int64_t w_s0 = weight.has_value() ? weight->stride(0) : 1;
    int64_t b_s0 = bias.has_value() ? bias->stride(0) : 1;

    bool inner_contig = (x_s1 == 1 && out_s1 == 1 && w_s0 == 1 && b_s0 == 1);
    constexpr int64_t kMaxGrid = 65535;

    if (inner_contig && N <= 256) {
        constexpr int kWarpsPerBlock = 8;
        int64_t blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        int grid = static_cast<int>(blocks < kMaxGrid ? blocks : kMaxGrid);
        layernorm_warp_kernel<T, kWarpsPerBlock><<<grid, kWarpsPerBlock * kWarpSize, 0, stream>>>(
            x.data_ptr<T>(), w_ptr, b_ptr, out.data_ptr<T>(), M, N, x_s0, out_s0, eps);
    } else if (inner_contig && N <= 4096) {
        constexpr int kBlockSize = 256;
        int grid = static_cast<int>(M < kMaxGrid ? M : kMaxGrid);
        size_t smem_bytes = static_cast<size_t>(N) * sizeof(float);
        layernorm_smem_kernel<T, kBlockSize><<<grid, kBlockSize, smem_bytes, stream>>>(
            x.data_ptr<T>(), w_ptr, b_ptr, out.data_ptr<T>(), M, N, x_s0, out_s0, eps);
    } else {
        constexpr int kBlockSize = 256;
        int grid = static_cast<int>(M < kMaxGrid ? M : kMaxGrid);
        layernorm_streaming_kernel<T, kBlockSize><<<grid, kBlockSize, 0, stream>>>(
            x.data_ptr<T>(), w_ptr, b_ptr, out.data_ptr<T>(),
            M, N, x_s0, x_s1, w_s0, b_s0, out_s0, out_s1, eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void layernorm_cuda(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight,
    c10::optional<torch::Tensor> bias,
    double eps,
    torch::Tensor out
) {
    TORCH_CHECK(x.is_cuda() && out.is_cuda(), "layernorm: x and out must be CUDA tensors");
    TORCH_CHECK(x.device() == out.device(), "layernorm: x and out must be on the same device");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "layernorm: x and out must be 2D tensors [M, N]");
    TORCH_CHECK(x.sizes() == out.sizes(), "layernorm: x and out must have the same shape");
    TORCH_CHECK(x.scalar_type() == out.scalar_type(), "layernorm: x and out must have the same dtype");

    if (weight.has_value()) {
        TORCH_CHECK(weight->is_cuda() && weight->device() == x.device(),
                    "layernorm: weight must be on the same CUDA device as x");
        TORCH_CHECK(weight->dim() == 1 && weight->size(0) == x.size(1),
                    "layernorm: weight must have shape [N]");
        TORCH_CHECK(weight->scalar_type() == x.scalar_type(),
                    "layernorm: weight must have the same dtype as x");
    }
    if (bias.has_value()) {
        TORCH_CHECK(bias->is_cuda() && bias->device() == x.device(),
                    "layernorm: bias must be on the same CUDA device as x");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == x.size(1),
                    "layernorm: bias must have shape [N]");
        TORCH_CHECK(bias->scalar_type() == x.scalar_type(),
                    "layernorm: bias must have the same dtype as x");
    }

    if (x.size(0) == 0 || x.size(1) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    float eps_f = static_cast<float>(eps);

    switch (x.scalar_type()) {
        case at::ScalarType::Float:
            launch_layernorm<float>(x, weight, bias, eps_f, out, stream);
            break;
        case at::ScalarType::Half:
            launch_layernorm<at::Half>(x, weight, bias, eps_f, out, stream);
            break;
        case at::ScalarType::BFloat16:
            launch_layernorm<at::BFloat16>(x, weight, bias, eps_f, out, stream);
            break;
        default:
            TORCH_CHECK(false, "layernorm: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}
"""

_ext = load_inline(
    name="kernels_layernorm_cuda",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["layernorm_cuda"],
    extra_cuda_cflags=["-O3"],
)


def run(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    out: torch.Tensor,
) -> None:
    _ext.layernorm_cuda(x, weight, bias, float(eps), out)
