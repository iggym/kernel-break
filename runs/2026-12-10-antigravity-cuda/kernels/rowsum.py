import torch
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
void rowsum_cuda(torch::Tensor x, torch::Tensor out);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kWarpSize = 32;

template <typename T>
struct alignas(16) Vec128 {
    static constexpr int kElems = 16 / sizeof(T);
    T val[kElems];
};

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// One warp per row for short/medium rows (N <= 1024): avoids block-level
// synchronization and keeps all SMs busy even when N is small.
template <typename T, int kWarpsPerBlock>
__global__ void rowsum_warp_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t x_s1,
    int64_t out_s0
) {
    using Vec = Vec128<T>;
    static_assert(sizeof(Vec) == 16, "Vec128 must be 16 bytes");

    int warp_id = threadIdx.x / kWarpSize;
    int lane = threadIdx.x % kWarpSize;
    int64_t total_warps = static_cast<int64_t>(gridDim.x) * kWarpsPerBlock;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
         row < M;
         row += total_warps) {
        const T* x_row = x + row * x_s0;
        float sum = 0.0f;

        bool vec_ok = (x_s1 == 1) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);
        if (vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            for (int64_t i = lane; i < vec_n; i += kWarpSize) {
                Vec v = x_vec[i];
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    sum += static_cast<float>(v.val[k]);
                }
            }
            for (int64_t col = vec_n * Vec::kElems + lane; col < N; col += kWarpSize) {
                sum += static_cast<float>(x_row[col]);
            }
        } else {
            for (int64_t col = lane; col < N; col += kWarpSize) {
                sum += static_cast<float>(x_row[col * x_s1]);
            }
        }

        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            out[row * out_s0] = static_cast<T>(sum);
        }
    }
}

// One block per row for wide rows (N > 1024): 128-bit vectorized loads +
// two-level warp/shared-memory reduction in FP32.
template <typename T, int kBlockSize>
__global__ void rowsum_block_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t x_s1,
    int64_t out_s0
) {
    static_assert(kBlockSize % kWarpSize == 0, "kBlockSize must be a multiple of 32");
    constexpr int kNumWarps = kBlockSize / kWarpSize;
    using Vec = Vec128<T>;
    static_assert(sizeof(Vec) == 16, "Vec128 must be 16 bytes");

    __shared__ float warp_sums[kNumWarps];

    int tid = threadIdx.x;
    int warp_id = tid / kWarpSize;
    int lane = tid % kWarpSize;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = x + row * x_s0;
        float sum = 0.0f;

        bool vec_ok = (x_s1 == 1) && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0);
        if (vec_ok) {
            int64_t vec_n = N / Vec::kElems;
            const Vec* x_vec = reinterpret_cast<const Vec*>(x_row);
            for (int64_t i = tid; i < vec_n; i += kBlockSize) {
                Vec v = x_vec[i];
                #pragma unroll
                for (int k = 0; k < Vec::kElems; ++k) {
                    sum += static_cast<float>(v.val[k]);
                }
            }
            for (int64_t col = vec_n * Vec::kElems + tid; col < N; col += kBlockSize) {
                sum += static_cast<float>(x_row[col]);
            }
        } else {
            for (int64_t col = tid; col < N; col += kBlockSize) {
                sum += static_cast<float>(x_row[col * x_s1]);
            }
        }

        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            warp_sums[warp_id] = sum;
        }
        __syncthreads();

        if (warp_id == 0) {
            float block_sum = (lane < kNumWarps) ? warp_sums[lane] : 0.0f;
            block_sum = warp_reduce_sum(block_sum);
            if (lane == 0) {
                out[row * out_s0] = static_cast<T>(block_sum);
            }
        }
        __syncthreads();
    }
}

template <typename T>
void launch_rowsum(const torch::Tensor& x, torch::Tensor& out, cudaStream_t stream) {
    int64_t M = x.size(0);
    int64_t N = x.size(1);
    int64_t x_s0 = x.stride(0), x_s1 = x.stride(1);
    int64_t out_s0 = out.stride(0);

    constexpr int64_t kMaxGrid = 65535;
    if (N <= 1024) {
        constexpr int kWarpsPerBlock = 8;
        int64_t blocks = (M + kWarpsPerBlock - 1) / kWarpsPerBlock;
        int grid = static_cast<int>(blocks < kMaxGrid ? blocks : kMaxGrid);
        rowsum_warp_kernel<T, kWarpsPerBlock><<<grid, kWarpsPerBlock * kWarpSize, 0, stream>>>(
            x.data_ptr<T>(), out.data_ptr<T>(), M, N, x_s0, x_s1, out_s0);
    } else {
        constexpr int kBlockSize = 256;
        int grid = static_cast<int>(M < kMaxGrid ? M : kMaxGrid);
        rowsum_block_kernel<T, kBlockSize><<<grid, kBlockSize, 0, stream>>>(
            x.data_ptr<T>(), out.data_ptr<T>(), M, N, x_s0, x_s1, out_s0);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void rowsum_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && out.is_cuda(), "rowsum: x and out must be CUDA tensors");
    TORCH_CHECK(x.device() == out.device(), "rowsum: x and out must be on the same device");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 1, "rowsum: expected x [M, N] and out [M]");
    TORCH_CHECK(x.size(0) == out.size(0), "rowsum: x.size(0) must match out.size(0)");
    TORCH_CHECK(x.scalar_type() == out.scalar_type(), "rowsum: x and out must have the same dtype");

    if (x.size(0) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (x.scalar_type()) {
        case at::ScalarType::Float:
            launch_rowsum<float>(x, out, stream);
            break;
        case at::ScalarType::Half:
            launch_rowsum<at::Half>(x, out, stream);
            break;
        case at::ScalarType::BFloat16:
            launch_rowsum<at::BFloat16>(x, out, stream);
            break;
        default:
            TORCH_CHECK(false, "rowsum: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}
"""

_ext = load_inline(
    name="kernels_rowsum_cuda",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["rowsum_cuda"],
    extra_cuda_cflags=["-O3"],
)


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    _ext.rowsum_cuda(x, out)
