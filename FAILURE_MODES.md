# GPU kernel failure modes: cheat sheet

The bug classes KERNEL/BREAK labels, with what to look for in the code and the usual fix. Learn these well enough to explain each one out loud in under 30 seconds, because that's the screen.

| Class | Smell in the code | Why it breaks | Fix |
|---|---|---|---|
| **boundary** | `BLOCK = next_power_of_2(N)` with a mask whose `other=` isn't the reduction identity; grid via `M // BLOCK` | Padded lanes pollute reductions (`exp(0)=1` in softmax); floor-div grids skip the tail tile | `other=-inf` for max/softmax, `0` for sum; grids via `triton.cdiv` |
| **reads-outside-tensor** | `tl.load` with no mask, or mask on M/N but not the K tail | Reads the neighbor row or past the allocation: garbage or NaN in, silently wrong out | Mask every dimension that can be ragged, including the reduction (K) loop |
| **memory-safety** | Masked `tl.load` but unmasked `tl.store` | Edge tiles write past `out`: corrupts other tensors, may segfault later somewhere unrelated | The same mask on store as on load |
| **coverage** | Fixed `BLOCK=1024` with no loop over columns; 1-D grid over rows only | Columns past the block are never computed (output keeps old memory) | Loop over column chunks, or size BLOCK from N |
| **stride** | Pointer math `row * n_cols + col` | Breaks on transposed views, slices, padded rows (`x[:, 2:]`) | Pass `x.stride(0)`, `x.stride(1)` and use them, or `.contiguous()` in `run` |
| **precision** | `acc = tl.zeros(..., dtype=x.dtype)`; fp16 `tl.dot` out_dtype; no `.to(tl.float32)` | Half-precision accumulation loses ~3 digits over long reductions; sums stall (2048 + 1 = 2048 in fp16) | Accumulate in fp32, cast once on store |
| **instability** | `exp(x)` without subtracting the row max; `var = E[x²] − E[x]²` | exp overflows to inf → NaN; one-pass variance cancels catastrophically when \|mean\| ≫ std | Subtract the max (or use online softmax); two-pass or Welford variance |
| **tf32-downcast** | fp32 `tl.dot` with default precision | Triton uses TF32 on Ampere+ by default: ~1e-3 relative error on "fp32" matmul | `input_precision="ieee"` when fp32 accuracy matters |
| **nondeterminism** | `tl.atomic_add` for reductions; split-K | Float addition isn't associative, so results change run-to-run | Deterministic tree reduction, or document it |

## Related things a screen might probe

- **Missing barrier / race**: in CUDA, a shared-memory read before every thread's write finishes (`__syncthreads()` missing between the store-to-smem and load-from-smem phases). Triton manages shared memory for you, so this shows up in hand-written CUDA, not Triton.
- **int32 overflow in offsets**: `pid * stride` overflows when `M*N > 2^31`. Cast with `tl.program_id(0).to(tl.int64)`.
- **Grid limits**: the y/z grid dims max out at 65535, so a kernel that puts rows on axis 1 dies at M = 70000. (`--full` mode tests this.)
- **Bank conflicts / coalescing**: performance, not correctness, but expect "why is this transpose slow?" Answer: uncoalesced stores. Fix with a shared-memory tile with a +1 pad (CUDA) or let Triton's layout conversion handle it.
- **Denormals and `-0.0`**: rare in practice. Know they exist.
