# Antigravity agent prompt

## Setup (do this first. It keeps the experiment honest)

1. In Antigravity, open an **empty** workspace folder (e.g. `kb-agent-run/`) with only an empty `kernels/` directory in it.
2. **Do not** put `kernel_break.py` or this repo in that workspace. If the agent can read the harness, it writes kernels that pass the harness instead of kernels it actually believes are right, and the experiment is worthless.
3. Paste the prompt below into the Agent Manager. If Antigravity lets you pick models, run it once per model in separate workspaces (`kb-agent-run-<model>/`). A cross-model comparison makes a much stronger write-up.
4. When it's done, copy `kernels/*.py` into this repo's `kernels/` (or `runs/<model>/`) and run the harness.

Don't fix anything the agent writes. The bugs are the data.

---

## Prompt (paste as-is)

> I need five production-quality Triton kernels for a small library. Put each in its own file under `kernels/`. Each file must define a plain Python function `run(...)` that launches the kernel and writes the result **into the provided `out` tensor** (do not allocate or return a new tensor). Inputs are torch tensors on the target device.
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
> - Must work for float32, float16 and bfloat16 inputs (`out` has the same dtype as the inputs).
> - Must work for any shape a user might pass.
> - Use idiomatic Triton (`@triton.jit`, `tl.load`/`tl.store`, `triton.cdiv` for grids) and pick sensible block sizes.
> - Keep each file self-contained: imports at the top, the kernel, then `run`.
> - Write the kernels the way you'd ship them. Add a short comment on any design decision that matters for correctness or performance.
>
> When finished, list the five files and summarize any assumptions you made.

---

## After the run: record this for the write-up

- Which model(s) Antigravity used, and the date
- The agent's own summary of assumptions (paste it into the case file, because the gap between what the model *claims* it handles and what the harness shows is the story)
- Whether the agent tested anything itself, and on what shapes
