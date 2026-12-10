"""Fixed layernorm: two-pass mean/variance in fp32, chunked over any width, strides honored."""
import torch, triton, triton.language as tl

@triton.jit
def _ln(x_ptr, w_ptr, b_ptr, y_ptr, n_cols, sxr, sxc, syr, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for s in range(0, n_cols, BLOCK):
        c = s + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + row * sxr + c * sxc, mask=c < n_cols, other=0.0).to(tl.float32)
    mean = tl.sum(acc, axis=0) / n_cols
    acc = tl.zeros([BLOCK], tl.float32)
    for s in range(0, n_cols, BLOCK):
        c = s + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * sxr + c * sxc, mask=c < n_cols, other=0.0).to(tl.float32)
        d = tl.where(c < n_cols, x - mean, 0.0)
        acc += d * d
    rstd = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / n_cols + eps)
    for s in range(0, n_cols, BLOCK):
        c = s + tl.arange(0, BLOCK)
        mask = c < n_cols
        x = tl.load(x_ptr + row * sxr + c * sxc, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32)
        tl.store(y_ptr + row * syr + c, (x - mean) * rstd * w + b, mask=mask)

def run(x, weight, bias, eps, out):
    m, n = x.shape
    _ln[(m,)](x, weight, bias, out, n, x.stride(0), x.stride(1), out.stride(0), eps,
              BLOCK=min(triton.next_power_of_2(n), 1024))
