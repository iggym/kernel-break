import torch
import triton
import triton.language as tl


@triton.jit
def _rowsum_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_xn,
    stride_om,
    N,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    x_row_ptr = x_ptr + row_idx * stride_xm

    # Accumulate in fp32 across chunks of BLOCK_N to support arbitrary N without precision loss.
    acc = tl.full([], 0.0, dtype=tl.float32)
    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sum(x, axis=0)

    tl.store(out_ptr + row_idx * stride_om, acc.to(out_ptr.dtype.element_ty))


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    assert x.ndim == 2 and out.ndim == 1
    M, N = x.shape
    assert out.shape == (M,)
    if M == 0:
        return
    if N == 0:
        out.zero_()
        return

    BLOCK_N = min(max(triton.next_power_of_2(N), 16), 4096)
    num_warps = 4 if BLOCK_N <= 1024 else 8
    grid = (M,)

    _rowsum_kernel[grid](
        x,
        out,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        N,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
