# Run 2: Antigravity agent, CUDA C++, 2026-12-10

**Generator:** Google Antigravity (web), single agent. **Gemini 4 Neon, Medium thinking level** (the default).
**Prompt:** `ANTIGRAVITY_PROMPT_CUDA.md`, run blind.
**Agent's own testing:** `py_compile` only. It reported no GPU, `nvcc` or `torch` in its VM.

## Results: 822 / 822 on GPU

`python kernel_break.py --kernels-dir runs/2026-12-10-antigravity-cuda/kernels --full` (after `pip install ninja`). Tesla T4 (Colab). All five extensions compiled for sm_75 on the first try.

| Kernel | Cases | Pass |
|---|---|---|
| softmax | 240 | 240 |
| layernorm | 240 | 240 |
| rowsum | 240 | 240 |
| matmul | 54 | 54 |
| transpose | 48 | 48 |

No out-of-bounds writes, unwritten outputs, crashes or numeric mismatches. Every case ran twice to check for run-to-run nondeterminism, and none showed up.

## Execution checks: compute-sanitizer racecheck, synccheck, memcheck, all clean

`python sanitize.py --kernels-dir runs/2026-12-10-antigravity-cuda/kernels --tools racecheck,synccheck,memcheck` on a Tesla T4. It ran 25 cases, picked to cover every code path (warp-per-row, shared-memory and streaming paths; full and partial tiles; contiguous, padded and transposed layouts):

| Kernel | racecheck | synccheck | memcheck | Cases run (output check) |
|---|---|---|---|---|
| softmax | 0 hazards | 0 errors | 0 errors | 6/6 |
| layernorm | 0 hazards | 0 errors | 0 errors | 6/6 |
| rowsum | 0 hazards | 0 errors | 0 errors | 5/5 |
| matmul | 0 hazards | 0 errors | 0 errors | 4/4 |
| transpose | 0 hazards | 0 errors | 0 errors | 4/4 |

So there are no shared-memory races, no barriers that only some threads reach, and no out-of-bounds or misaligned accesses, including in the double-buffered matmul pipeline that relies on a single `__syncthreads()` per K-tile. The output checks show the right answers, and racecheck shows the kernels got them without racing.

## Code review (static, written before the GPU run)

1,587 lines of CUDA across 5 kernels. Each kernel picks between a warp-per-row path, a shared-memory path and a streaming path, and uses vectorized 128-bit loads when the data is aligned.

| Risk area | Kernel | What the code does |
|---|---|---|
| Barrier placement | matmul | Double-buffered smem tiles with a single `__syncthreads()` per K-tile. Correct here, because each stage is overwritten only after the barrier that ends the iteration that read it. |
| Barrier inside branch | transpose | `__syncthreads()` sits inside `if (full_tile) ... else ...`, but `full_tile` is uniform across the block, so there's no divergent-barrier deadlock. |
| Grid-stride smem reuse | softmax, layernorm, rowsum, transpose, matmul | Trailing `__syncthreads()` before the next grid-stride iteration reuses shared memory. |
| Tile boundaries | all | Every global load and store is bounds-checked. Partial tiles only read smem cells that were written. |
| Vectorized loads | softmax, layernorm, rowsum | Takes the 128-bit path only when stride == 1 and the row pointer is 16-byte aligned; scalar tail after. |
| Precision | all | fp32 accumulation; Welford/Chan variance; online softmax with explicit -inf/NaN handling. |
| bf16 on sm_75 | all | Uses c10 `at::BFloat16` software conversions, not sm_80+ intrinsics. |
| Shared memory of non-trivial types | transpose | Moves raw `uint16_t`/`uint32_t` bits through smem instead of `at::Half`, which avoids the constructor-in-`__shared__` compile error. |
