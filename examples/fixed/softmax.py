"""Fixed softmax: masked lanes load -inf, subtract the row max, honor strides,
and loop over column chunks (online softmax) so any width works."""
import torch, triton, triton.language as tl

@triton.jit
def _softmax(x_ptr, y_ptr, n_cols, sxr, sxc, syr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    m_i = tl.full([BLOCK], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK], tl.float32)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * sxr + cols * sxc, mask=cols < n_cols, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m_i, x)
        alpha = tl.where(m_new == float("-inf"), 0.0, tl.exp(m_i - m_new))
        l_i = l_i * alpha + tl.where(x == float("-inf"), 0.0, tl.exp(x - m_new))
        m_i = m_new
    m = tl.max(m_i, axis=0)
    l = tl.sum(l_i * tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m)), axis=0)
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(x_ptr + row * sxr + cols * sxc, mask=mask, other=float("-inf")).to(tl.float32)
        tl.store(y_ptr + row * syr + cols, tl.exp(x - m) / l, mask=mask)

def run(x, out):
    m, n = x.shape
    block = min(triton.next_power_of_2(n), 1024)
    _softmax[(m,)](x, out, n, x.stride(0), x.stride(1), out.stride(0), BLOCK=block)
