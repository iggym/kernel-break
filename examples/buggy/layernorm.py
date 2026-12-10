"""Plausible first-pass layernorm. Bugs: one-pass variance E[x^2]-E[x]^2
(catastrophic cancellation), and a fixed 1024-wide block that silently
ignores columns past 1024."""
import torch, triton, triton.language as tl

@triton.jit
def _ln(x_ptr, w_ptr, b_ptr, y_ptr, n_cols, stride_r, stride_c, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_r + cols * stride_c, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=0) / n_cols
    var = tl.sum(x * x, axis=0) / n_cols - mean * mean
    w = tl.load(w_ptr + cols, mask=mask)
    b = tl.load(b_ptr + cols, mask=mask)
    y = (x - mean) / tl.sqrt(var + eps) * w + b
    tl.store(y_ptr + row * n_cols + cols, y, mask=mask)

def run(x, weight, bias, eps, out):
    m, n = x.shape
    _ln[(m,)](x, weight, bias, out, n, x.stride(0), x.stride(1), eps, BLOCK=1024)
