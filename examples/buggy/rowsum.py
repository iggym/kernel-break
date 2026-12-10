"""Plausible first-pass row sum. Bug: accumulator uses the input dtype, so fp16
inputs are summed in fp16."""
import torch, triton, triton.language as tl

@triton.jit
def _rowsum(x_ptr, y_ptr, n_cols, stride_r, stride_c, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=y_ptr.dtype.element_ty)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride_r + cols * stride_c, mask=cols < n_cols, other=0.0)
        acc += x
    tl.store(y_ptr + row, tl.sum(acc, axis=0))

def run(x, out):
    m, n = x.shape
    _rowsum[(m,)](x, out, n, x.stride(0), x.stride(1), BLOCK=128)
