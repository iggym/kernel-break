# Run 1: Antigravity agent, Triton, 2026-12-10

**Generator:** Google Antigravity (web), single agent: **Gemini 4 Hydrogen, Medium thinking level** (the default).
**Prompt:** `ANTIGRAVITY_PROMPT.md`, run blind: no access to the harness.
**Agent's own testing:** `py_compile` only. It reported that torch, triton and a GPU were not available in its VM.

## Results: 822 / 822 on GPU

`python kernel_break.py --kernels-dir runs/2026-12-10-antigravity-triton/kernels --full`. Tesla T4 (Colab), torch 2.14.1, triton 3.8.0.

| Kernel | Cases | Pass |
|---|---|---|
| softmax | 240 | 240 |
| layernorm | 240 | 240 |
| rowsum | 240 | 240* |
| matmul | 54 | 54 |
| transpose | 48 | 48 |

\* The first run reported 239/240 for rowsum (821/822 overall). The one failure, `2x65537 float16 large`, was a **harness false positive**: the true row sum (~524,000) exceeds fp16's maximum (65,504), so every correct kernel must return `inf`. The harness now compares overflowing outputs against the reference rounded to the output dtype. That fix is in `kernel_break.py`, and the buggy and fixed example suites were re-run without regressions.

## What the model got right

All of the classic failure modes were avoided:
- masked lanes padded with `-inf` (softmax) or `0` (sums)
- column loops for any width
- explicit strides everywhere
- int64 offsets
- fp32 accumulation
- online softmax
- Chan/Welford variance
- K-tail masking on both matmul operands
- `input_precision="ieee"` to avoid silent TF32

## Notes

- **CPU-interpreter incompatibility (not a model bug):** `softmax.py` combines a block mask with a scalar predicate (`mask & (m_new != -inf)`). That compiles on GPU but fails in Triton's CPU interpreter (`TRITON_INTERPRET=1`). The GPU run confirms the kernel as written is correct.
- **Not covered by this run:** shared-memory races and missing barriers. Triton manages shared memory itself, so these bugs can't appear in Triton code. That's the target of run 2, in CUDA C++.
