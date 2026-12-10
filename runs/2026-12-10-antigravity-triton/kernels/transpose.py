import torch
import triton
import triton.language as tl


@triton.jit
def _transpose_kernel(
    x_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_xn,
    stride_on,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    x_ptrs = x_ptr + (offs_m[:, None].to(tl.int64) * stride_xm + offs_n[None, :].to(tl.int64) * stride_xn)
    x_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tile = tl.load(x_ptrs, mask=x_mask, other=0.0)

    # Transpose in registers/shared memory so both reads and writes are 2D-coalesced.
    tile_t = tl.trans(tile)

    out_ptrs = out_ptr + (offs_n[:, None].to(tl.int64) * stride_on + offs_m[None, :].to(tl.int64) * stride_om)
    out_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
    tl.store(out_ptrs, tile_t.to(out_ptr.dtype.element_ty), mask=out_mask)


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    assert x.ndim == 2 and out.ndim == 2
    M, N = x.shape
    assert out.shape == (N, M)
    if M == 0 or N == 0:
        return

    BLOCK_M = 32
    BLOCK_N = 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))

    _transpose_kernel[grid](
        x,
        out,
        M,
        N,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        num_warps=4,
    )
