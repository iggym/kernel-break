import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_kernel(
    x_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    stride_xm,
    stride_xn,
    stride_w,
    stride_b,
    stride_om,
    stride_on,
    N,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_idx = tl.program_id(0).to(tl.int64)
    x_row_ptr = x_ptr + row_idx * stride_xm
    out_row_ptr = out_ptr + row_idx * stride_om

    # Two-pass Chan's parallel Welford in fp32 for numerical stability and arbitrary N.
    count = tl.full([], 0.0, dtype=tl.float32)
    mean = tl.full([], 0.0, dtype=tl.float32)
    m2 = tl.full([], 0.0, dtype=tl.float32)

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)

        chunk_count = tl.sum(mask.to(tl.float32), axis=0)
        chunk_mean = tl.sum(x, axis=0) / chunk_count
        diff = tl.where(mask, x - chunk_mean, 0.0)
        chunk_m2 = tl.sum(diff * diff, axis=0)

        new_count = count + chunk_count
        delta = chunk_mean - mean
        mean = mean + delta * (chunk_count / new_count)
        m2 = m2 + chunk_m2 + delta * delta * (count * chunk_count / new_count)
        count = new_count

    var = m2 / N
    rstd = tl.rsqrt(var + eps)

    for col_start in range(0, N, BLOCK_N):
        cols = col_start + tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_row_ptr + cols * stride_xn, mask=mask, other=0.0).to(tl.float32)
        y = (x - mean) * rstd

        if HAS_WEIGHT:
            w = tl.load(weight_ptr + cols * stride_w, mask=mask, other=1.0).to(tl.float32)
            y = y * w
        if HAS_BIAS:
            b = tl.load(bias_ptr + cols * stride_b, mask=mask, other=0.0).to(tl.float32)
            y = y + b

        tl.store(out_row_ptr + cols * stride_on, y.to(out_ptr.dtype.element_ty), mask=mask)


def run(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    out: torch.Tensor,
) -> None:
    assert x.ndim == 2 and out.ndim == 2
    assert x.shape == out.shape
    M, N = x.shape
    if M == 0 or N == 0:
        return

    has_weight = weight is not None
    has_bias = bias is not None
    if has_weight:
        assert weight.shape == (N,)
    if has_bias:
        assert bias.shape == (N,)

    BLOCK_N = min(max(triton.next_power_of_2(N), 16), 4096)
    num_warps = 4 if BLOCK_N <= 1024 else 8
    grid = (M,)

    _layernorm_kernel[grid](
        x,
        weight if has_weight else x,
        bias if has_bias else x,
        out,
        x.stride(0),
        x.stride(1),
        weight.stride(0) if has_weight else 0,
        bias.stride(0) if has_bias else 0,
        out.stride(0),
        out.stride(1),
        N,
        float(eps),
        HAS_WEIGHT=has_weight,
        HAS_BIAS=has_bias,
        BLOCK_N=BLOCK_N,
        num_warps=num_warps,
    )
