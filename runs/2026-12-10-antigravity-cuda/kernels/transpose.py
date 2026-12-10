import torch
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
void transpose_cuda(torch::Tensor x, torch::Tensor out);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr int kTileDim = 32;
constexpr int kBlockRows = 8;

// Shared-memory tiled transpose (32x32 tiles, 32x8 = 256 threads/block).
// - Coalesced global reads along x's last dim (N) and coalesced global writes
//   along out's last dim (M).
// - +1 column padding in shared memory eliminates 32-way bank conflicts on the
//   transposed smem read for both 4-byte (fp32) and 2-byte (fp16/bf16) types.
// - Each thread moves 4 elements (kTileDim / kBlockRows) for ILP and occupancy.
template <typename T>
__global__ void transpose_tiled_kernel(
    const T* __restrict__ x,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t x_s0,
    int64_t x_s1,
    int64_t out_s0,
    int64_t out_s1
) {
    __shared__ T tile[kTileDim][kTileDim + 1];

    int64_t tiles_m = (M + kTileDim - 1) / kTileDim;
    int64_t tiles_n = (N + kTileDim - 1) / kTileDim;

    for (int64_t by = blockIdx.y; by < tiles_m; by += gridDim.y) {
        int64_t tile_row = by * kTileDim;
        for (int64_t bx = blockIdx.x; bx < tiles_n; bx += gridDim.x) {
            int64_t tile_col = bx * kTileDim;

            bool full_tile = (tile_row + kTileDim <= M) && (tile_col + kTileDim <= N);
            if (full_tile) {
                int64_t x_col = tile_col + threadIdx.x;
                #pragma unroll
                for (int i = 0; i < kTileDim; i += kBlockRows) {
                    int64_t x_row = tile_row + threadIdx.y + i;
                    tile[threadIdx.y + i][threadIdx.x] = x[x_row * x_s0 + x_col * x_s1];
                }
                __syncthreads();

                int64_t out_col = tile_row + threadIdx.x;
                #pragma unroll
                for (int i = 0; i < kTileDim; i += kBlockRows) {
                    int64_t out_row = tile_col + threadIdx.y + i;
                    out[out_row * out_s0 + out_col * out_s1] = tile[threadIdx.x][threadIdx.y + i];
                }
            } else {
                int64_t x_col = tile_col + threadIdx.x;
                if (x_col < N) {
                    #pragma unroll
                    for (int i = 0; i < kTileDim; i += kBlockRows) {
                        int64_t x_row = tile_row + threadIdx.y + i;
                        if (x_row < M) {
                            tile[threadIdx.y + i][threadIdx.x] = x[x_row * x_s0 + x_col * x_s1];
                        }
                    }
                }
                __syncthreads();

                int64_t out_col = tile_row + threadIdx.x;
                if (out_col < M) {
                    #pragma unroll
                    for (int i = 0; i < kTileDim; i += kBlockRows) {
                        int64_t out_row = tile_col + threadIdx.y + i;
                        if (out_row < N) {
                            out[out_row * out_s0 + out_col * out_s1] = tile[threadIdx.x][threadIdx.y + i];
                        }
                    }
                }
            }
            // Guard shared memory before next grid-stride tile overwrites it.
            __syncthreads();
        }
    }
}

template <typename RawT>
void launch_transpose(const torch::Tensor& x, torch::Tensor& out, cudaStream_t stream) {
    int64_t M = x.size(0);
    int64_t N = x.size(1);

    int64_t tiles_m = (M + kTileDim - 1) / kTileDim;
    int64_t tiles_n = (N + kTileDim - 1) / kTileDim;
    constexpr int64_t kMaxGrid = 65535;

    dim3 block(kTileDim, kBlockRows);
    dim3 grid(
        static_cast<unsigned int>(tiles_n < kMaxGrid ? tiles_n : kMaxGrid),
        static_cast<unsigned int>(tiles_m < kMaxGrid ? tiles_m : kMaxGrid));

    // Transpose is a pure bit-copy: operating on uint32_t / uint16_t guarantees
    // trivial __shared__ storage, bit-exact NaN preservation, and fewer instantiations.
    transpose_tiled_kernel<RawT><<<grid, block, 0, stream>>>(
        reinterpret_cast<const RawT*>(x.data_ptr()),
        reinterpret_cast<RawT*>(out.data_ptr()),
        M, N, x.stride(0), x.stride(1), out.stride(0), out.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void transpose_cuda(torch::Tensor x, torch::Tensor out) {
    TORCH_CHECK(x.is_cuda() && out.is_cuda(), "transpose: x and out must be CUDA tensors");
    TORCH_CHECK(x.device() == out.device(), "transpose: x and out must be on the same device");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2, "transpose: x and out must be 2D tensors");
    TORCH_CHECK(out.size(0) == x.size(1) && out.size(1) == x.size(0),
                "transpose: expected x [M, N] and out [N, M]");
    TORCH_CHECK(x.scalar_type() == out.scalar_type(), "transpose: x and out must have the same dtype");

    if (x.size(0) == 0 || x.size(1) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (x.scalar_type()) {
        case at::ScalarType::Float:
            launch_transpose<uint32_t>(x, out, stream);
            break;
        case at::ScalarType::Half:
        case at::ScalarType::BFloat16:
            launch_transpose<uint16_t>(x, out, stream);
            break;
        default:
            TORCH_CHECK(false, "transpose: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}
"""

_ext = load_inline(
    name="kernels_transpose_cuda",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["transpose_cuda"],
    extra_cuda_cflags=["-O3"],
)


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    _ext.transpose_cuda(x, out)
