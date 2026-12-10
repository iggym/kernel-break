import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(
    x_ptr,
    out_ptr,
    stride_xm,
    stride_xn,
    stride_om,
    stride_on,
    N,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    x_row_ptr = x_ptr + row_idx * stride_xm
    out_row_ptr = out_ptr + row_idx * stride_om

    # Online two-pass softmax in fp32 so arbitrarily large N does not exceed SRAM.
    m = tl.full([], -float("inf"), dtype=tl.float32)
    d = tl.full([], 0.0, dtype=tl.float32)

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=-float("inf")).to(tl.float32)

        m_curr = tl.max(x, axis=0)
        m_new = tl.maximum(m, m_curr)

        # Guard against exp(-inf - (-inf)) = NaN when previous or current max is -inf.
        alpha = tl.where(m == -float("inf"), 0.0, tl.exp(m - m_new))
        exp_x = tl.where(mask & (m_new != -float("inf")), tl.exp(x - m_new), 0.0)
        d = d * alpha + tl.sum(exp_x, axis=0)
        m = m_new

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=-float("inf")).to(tl.float32)
        probs = tl.where(m == -float("inf"), 0.0, tl.exp(x - m) / d)
        tl.store(out_row_ptr + cols * stride_on, probs.to(out_ptr.dtype.element_ty), mask=mask)


def run(x: torch.Tensor, out: torch.Tensor) -> None:
    assert x.ndim == 2 and out.ndim == 2
    assert x.shape == out.shape
    M, N = x.shape
    if M == 0 or N == 0:
        return

    BLOCK_N = min(max(triton.next_power_of_2(N), 16), 4096)
    num_warps = 4 if BLOCK_N <= 1024 else 8
    grid = (M,)

    _softmax_kernel[grid](
        x,
        out,
        x.stride(0),
        x.stride(1),
        out.stride(0),
        out.stride(1),
        N,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
