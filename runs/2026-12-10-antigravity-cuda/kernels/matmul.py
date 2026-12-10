import torch
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
void matmul_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor out);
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

// Double-buffered shared-memory tiled GEMM with FP32 accumulation and register
// outer-product blocking. Uses a 16x16 thread block (256 threads) where each
// thread computes a (BM/16) x (BN/16) strided micro-tile of C.
//
// Shared-memory layout & bank-conflict avoidance:
// - As[2][BK][BM + 4] stores A transposed with +4 float padding (132 or 68 = 4 mod 32),
//   so both the 8-wide global-to-smem transpose write and the broadcast smem reads
//   are completely free of shared-memory bank conflicts.
// - Bs[2][BK][BN] stores B row-major so global loads are coalesced along N and
//   strided smem reads (tx + j * 16) broadcast cleanly across the two half-warps.
// - Software pipelining prefetches K-tile (t + 1) into registers before running
//   the FMAs for K-tile t, hiding global load latency with a single __syncthreads()
//   per K-tile.
template <typename T, int BM, int BN, int BK>
__global__ void matmul_tiled_kernel(
    const T* __restrict__ a,
    const T* __restrict__ b,
    T* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t a_s0,
    int64_t a_s1,
    int64_t b_s0,
    int64_t b_s1,
    int64_t out_s0,
    int64_t out_s1
) {
    constexpr int kBlockX = 16;
    constexpr int kBlockY = 16;
    constexpr int kThreads = kBlockX * kBlockY; // 256
    constexpr int TM = BM / kBlockY;
    constexpr int TN = BN / kBlockX;
    constexpr int kALoads = (BM * BK) / kThreads;
    constexpr int kBLoads = (BK * BN) / kThreads;
    constexpr int kARowStride = kThreads / BK;
    constexpr int kBRowStride = kThreads / BN;

    static_assert(BM % kBlockY == 0 && BN % kBlockX == 0, "Tile dims must be multiples of 16");
    static_assert((BM * BK) % kThreads == 0 && (BK * BN) % kThreads == 0, "Loads must divide threads");
    static_assert(BK == 8, "Padding formula assumes BK == 8");

    __shared__ float As[2][BK][BM + 4];
    __shared__ float Bs[2][BK][BN];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * kBlockX + tx;

    int a_col = tid % BK;
    int a_row_base = tid / BK;
    int b_col = tid % BN;
    int b_row_base = tid / BN;

    int64_t tiles_m = (M + BM - 1) / BM;
    int64_t tiles_n = (N + BN - 1) / BN;
    int64_t num_k_tiles = (K + BK - 1) / BK;

    for (int64_t by = blockIdx.y; by < tiles_m; by += gridDim.y) {
        int64_t block_row = by * BM;
        for (int64_t bx = blockIdx.x; bx < tiles_n; bx += gridDim.x) {
            int64_t block_col = bx * BN;

            float acc[TM][TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] = 0.0f;
                }
            }

            if (num_k_tiles > 0) {
                // Prologue: load K-tile 0 into stage 0.
                #pragma unroll
                for (int s = 0; s < kALoads; ++s) {
                    int r = a_row_base + s * kARowStride;
                    int64_t gm = block_row + r;
                    int64_t gk = a_col;
                    float val = (gm < M && gk < K)
                        ? static_cast<float>(a[gm * a_s0 + gk * a_s1])
                        : 0.0f;
                    As[0][a_col][r] = val;
                }
                #pragma unroll
                for (int s = 0; s < kBLoads; ++s) {
                    int r = b_row_base + s * kBRowStride;
                    int64_t gk = r;
                    int64_t gn = block_col + b_col;
                    float val = (gk < K && gn < N)
                        ? static_cast<float>(b[gk * b_s0 + gn * b_s1])
                        : 0.0f;
                    Bs[0][r][b_col] = val;
                }
                __syncthreads();

                int curr = 0;
                float a_prefetch[kALoads];
                float b_prefetch[kBLoads];

                for (int64_t t = 0; t < num_k_tiles - 1; ++t) {
                    int next = curr ^ 1;
                    int64_t next_k = (t + 1) * BK;

                    // Issue global loads for tile (t + 1) into registers before FMA loop.
                    #pragma unroll
                    for (int s = 0; s < kALoads; ++s) {
                        int r = a_row_base + s * kARowStride;
                        int64_t gm = block_row + r;
                        int64_t gk = next_k + a_col;
                        a_prefetch[s] = (gm < M && gk < K)
                            ? static_cast<float>(a[gm * a_s0 + gk * a_s1])
                            : 0.0f;
                    }
                    #pragma unroll
                    for (int s = 0; s < kBLoads; ++s) {
                        int r = b_row_base + s * kBRowStride;
                        int64_t gk = next_k + r;
                        int64_t gn = block_col + b_col;
                        b_prefetch[s] = (gk < K && gn < N)
                            ? static_cast<float>(b[gk * b_s0 + gn * b_s1])
                            : 0.0f;
                    }

                    // Compute outer-product FMAs for tile t from stage curr.
                    #pragma unroll
                    for (int k = 0; k < BK; ++k) {
                        float reg_a[TM];
                        float reg_b[TN];
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            reg_a[i] = As[curr][k][ty + i * kBlockY];
                        }
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            reg_b[j] = Bs[curr][k][tx + j * kBlockX];
                        }
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) {
                                acc[i][j] = fmaf(reg_a[i], reg_b[j], acc[i][j]);
                            }
                        }
                    }

                    // Store prefetched tile (t + 1) into stage next.
                    #pragma unroll
                    for (int s = 0; s < kALoads; ++s) {
                        int r = a_row_base + s * kARowStride;
                        As[next][a_col][r] = a_prefetch[s];
                    }
                    #pragma unroll
                    for (int s = 0; s < kBLoads; ++s) {
                        int r = b_row_base + s * kBRowStride;
                        Bs[next][r][b_col] = b_prefetch[s];
                    }
                    __syncthreads();
                    curr = next;
                }

                // Epilogue K-tile: compute final tile from stage curr.
                #pragma unroll
                for (int k = 0; k < BK; ++k) {
                    float reg_a[TM];
                    float reg_b[TN];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        reg_a[i] = As[curr][k][ty + i * kBlockY];
                    }
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        reg_b[j] = Bs[curr][k][tx + j * kBlockX];
                    }
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            acc[i][j] = fmaf(reg_a[i], reg_b[j], acc[i][j]);
                        }
                    }
                }
                // Guard shared memory before next grid-stride output tile.
                __syncthreads();
            }

            // Write accumulated micro-tile to out (coalesced across tx = 0..15).
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int64_t gm = block_row + ty + i * kBlockY;
                if (gm < M) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        int64_t gn = block_col + tx + j * kBlockX;
                        if (gn < N) {
                            out[gm * out_s0 + gn * out_s1] = static_cast<T>(acc[i][j]);
                        }
                    }
                }
            }
        }
    }
}

template <typename T>
void launch_matmul(
    const torch::Tensor& a,
    const torch::Tensor& b,
    torch::Tensor& out,
    cudaStream_t stream
) {
    int64_t M = a.size(0);
    int64_t K = a.size(1);
    int64_t N = b.size(1);

    int64_t a_s0 = a.stride(0), a_s1 = a.stride(1);
    int64_t b_s0 = b.stride(0), b_s1 = b.stride(1);
    int64_t out_s0 = out.stride(0), out_s1 = out.stride(1);

    dim3 block(16, 16);
    constexpr int64_t kMaxGrid = 65535;

    // Use 128x128 tiles for large matrices (higher arithmetic intensity) and
    // 64x64 tiles for smaller/skinny matrices (higher SM occupancy).
    if (M >= 128 && N >= 128) {
        constexpr int BM = 128, BN = 128, BK = 8;
        int64_t tiles_m = (M + BM - 1) / BM;
        int64_t tiles_n = (N + BN - 1) / BN;
        dim3 grid(
            static_cast<unsigned int>(tiles_n < kMaxGrid ? tiles_n : kMaxGrid),
            static_cast<unsigned int>(tiles_m < kMaxGrid ? tiles_m : kMaxGrid));
        matmul_tiled_kernel<T, BM, BN, BK><<<grid, block, 0, stream>>>(
            a.data_ptr<T>(), b.data_ptr<T>(), out.data_ptr<T>(),
            M, N, K, a_s0, a_s1, b_s0, b_s1, out_s0, out_s1);
    } else {
        constexpr int BM = 64, BN = 64, BK = 8;
        int64_t tiles_m = (M + BM - 1) / BM;
        int64_t tiles_n = (N + BN - 1) / BN;
        dim3 grid(
            static_cast<unsigned int>(tiles_n < kMaxGrid ? tiles_n : kMaxGrid),
            static_cast<unsigned int>(tiles_m < kMaxGrid ? tiles_m : kMaxGrid));
        matmul_tiled_kernel<T, BM, BN, BK><<<grid, block, 0, stream>>>(
            a.data_ptr<T>(), b.data_ptr<T>(), out.data_ptr<T>(),
            M, N, K, a_s0, a_s1, b_s0, b_s1, out_s0, out_s1);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

void matmul_cuda(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && out.is_cuda(),
                "matmul: a, b, and out must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device() && a.device() == out.device(),
                "matmul: a, b, and out must be on the same device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && out.dim() == 2,
                "matmul: a, b, and out must be 2D tensors");
    TORCH_CHECK(a.size(1) == b.size(0),
                "matmul: inner dimensions of a [M, K] and b [K, N] must match");
    TORCH_CHECK(out.size(0) == a.size(0) && out.size(1) == b.size(1),
                "matmul: out must have shape [M, N]");
    TORCH_CHECK(a.scalar_type() == b.scalar_type() && a.scalar_type() == out.scalar_type(),
                "matmul: a, b, and out must have the same dtype");

    if (a.size(0) == 0 || b.size(1) == 0) {
        return;
    }

    const c10::cuda::CUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    switch (a.scalar_type()) {
        case at::ScalarType::Float:
            launch_matmul<float>(a, b, out, stream);
            break;
        case at::ScalarType::Half:
            launch_matmul<at::Half>(a, b, out, stream);
            break;
        case at::ScalarType::BFloat16:
            launch_matmul<at::BFloat16>(a, b, out, stream);
            break;
        default:
            TORCH_CHECK(false, "matmul: unsupported dtype (expected float32, float16, or bfloat16)");
    }
}
"""

_ext = load_inline(
    name="kernels_matmul_cuda",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["matmul_cuda"],
    extra_cuda_cflags=["-O3"],
)


def run(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    _ext.matmul_cuda(a, b, out)
