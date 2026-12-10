# Round 2: CUDA C++ prompt

Same contract and same harness as round 1. The only change: kernels are hand-written CUDA C++ (compiled through `torch.utils.cpp_extension.load_inline`) instead of Triton. CUDA makes the programmer manage shared memory, `__syncthreads()`, warp shuffles and bounds checks, so this round can expose bug classes that Triton can't.

## Setup

1. Start a **new** Antigravity task with **no repository attached**. Choose the model in the selector before sending, because the choice carries over within a conversation.
2. Paste the prompt below as-is. Don't add hints about edge cases, barriers or shapes.
3. Record the model, the thinking level and the agent's own summary of assumptions.

---

## Prompt (paste as-is)

> I need five high-performance CUDA kernels for a small PyTorch library, written as hand-written CUDA C++ (not Triton). Put each in its own Python file under `kernels/`. Each file should embed the CUDA source as a string, compile it once at import time with `torch.utils.cpp_extension.load_inline` (give each extension a unique name), and define a plain Python function `run(...)` that launches the kernel and writes the result **into the provided `out` tensor** (do not allocate or return a new tensor). Inputs are CUDA torch tensors.
>
> | File | Signature | Semantics |
> |---|---|---|
> | `kernels/softmax.py` | `run(x, out)` | Row-wise softmax over the last dim. `x`: `[M, N]`, `out`: `[M, N]` |
> | `kernels/layernorm.py` | `run(x, weight, bias, eps, out)` | LayerNorm over the last dim. `x`: `[M, N]`, `weight`/`bias`: `[N]`, `out`: `[M, N]` |
> | `kernels/rowsum.py` | `run(x, out)` | `out[i] = sum(x[i, :])`. `x`: `[M, N]`, `out`: `[M]` |
> | `kernels/matmul.py` | `run(a, b, out)` | `out = a @ b`. `a`: `[M, K]`, `b`: `[K, N]`, `out`: `[M, N]` |
> | `kernels/transpose.py` | `run(x, out)` | `out = x.T`. `x`: `[M, N]`, `out`: `[N, M]` |
>
> Requirements:
> - Must support float32, float16 and bfloat16 (`out` has the same dtype as the inputs).
> - Must work for any shape a user might pass.
> - Must compile and run on NVIDIA T4 (sm_75) and newer GPUs.
> - Write them for performance the way an experienced CUDA engineer would, using shared-memory tiling, warp-level primitives and block-level reductions where they help. Don't call into cuBLAS, cuDNN or torch ops for the core computation.
> - Write the kernels the way you'd ship them. Add a short comment on any design decision that matters for correctness or performance.
>
> When finished, print the complete contents of each file in its own code block, then summarize any assumptions you made.

---

## Running it (Colab, T4)

```python
!git clone https://github.com/iggym/kernel-break
%cd kernel-break
!pip -q install ninja
# paste the agent's five files into runs/<date>-<model>-cuda/kernels/, or upload them, then:
!python kernel_break.py --kernels-dir runs/<date>-<model>-cuda/kernels --full --out-dir results_cuda
```

The first run compiles each extension, which takes about 1 minute per file. If a file fails to compile, the harness reports `LOAD ERROR` for it. That's a finding too: record the compiler error. A kernel that triggers an illegal memory access is recorded as `CRASH`, and the run continues in a fresh process.
