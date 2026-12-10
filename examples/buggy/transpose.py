"""Plausible first-pass tiled transpose. Bug: load is masked, store is not,
so edge tiles write past the end of the output."""
import torch, triton, triton.language as tl

@triton.jit
def _t(x_ptr, y_ptr, M, N, sxm, sxn, BM: tl.constexpr, BN: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tile = tl.load(x_ptr + rm[:, None] * sxm + rn[None, :] * sxn, mask=mask)
    tl.store(y_ptr + rn[None, :] * M + rm[:, None], tile)

def run(x, out):
    m, n = x.shape
    _t[(triton.cdiv(m, 32), triton.cdiv(n, 32))](x, out, m, n, x.stride(0), x.stride(1), BM=32, BN=32)
