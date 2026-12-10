"""Plausible first-pass softmax. Bugs: masked lanes load 0.0 (exp(0)=1 joins the
denominator), no max-subtraction, and assumes row stride == n_cols."""
import torch, triton, triton.language as tl

@triton.jit
def _softmax(x_ptr, y_ptr, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * n_cols + cols, y, mask=mask)

def run(x, out):
    m, n = x.shape
    _softmax[(m,)](x, out, n, BLOCK=triton.next_power_of_2(n))
