"""Plausible first-pass tiled matmul. Bugs: K-loop loads are not masked on the
K tail, and B is indexed as if row-major contiguous (ignores strides)."""
import torch, triton, triton.language as tl

@triton.jit
def _mm(a_ptr, b_ptr, c_ptr, M, N, K, sam, sak,
        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pm, pn = tl.program_id(0), tl.program_id(1)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr + rm[:, None] * sam + (k + rk)[None, :] * sak, mask=rm[:, None] < M, other=0.0)
        b = tl.load(b_ptr + (k + rk)[:, None] * N + rn[None, :], mask=rn[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * N + rn[None, :], acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

def run(a, b, out):
    M, K = a.shape
    _, N = b.shape
    _mm[(triton.cdiv(M, 32), triton.cdiv(N, 32))](a, b, out, M, N, K, a.stride(0), a.stride(1), BM=32, BN=32, BK=32)
