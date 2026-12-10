"""Fixed row sum: fp32 accumulator, cast once on store."""
import torch, triton, triton.language as tl

@triton.jit
def _rowsum(x_ptr, y_ptr, n_cols, stride_r, stride_c, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        acc += tl.load(x_ptr + row * stride_r + cols * stride_c, mask=cols < n_cols, other=0.0).to(tl.float32)
    tl.store(y_ptr + row, tl.sum(acc, axis=0).to(y_ptr.dtype.element_ty))

def run(x, out):
    m, n = x.shape
    _rowsum[(m,)](x, out, n, x.stride(0), x.stride(1), BLOCK=128)
