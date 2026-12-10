# KERNEL/BREAK

**AI-written GPU kernels often pass at one shape and quietly break at others. This harness finds where.**

Point it at a folder of Triton kernels and it runs each one across awkward shapes (1, 127, 1000, 4097), dtypes (fp32/fp16/bf16), memory layouts (padded rows, transposed views, storage offsets) and large-magnitude inputs. It compares every result to a float64 PyTorch reference, then labels each failure by its likely root cause and gives you the smallest input that reproduces it.

```
$ python kernel_break.py --kernels-dir examples/buggy
KERNEL/BREAK | CPU interpreter (TRITON_INTERPRET=1)

  FAIL softmax      34/144 passed
  FAIL layernorm    96/144 passed
  FAIL rowsum      141/144 passed
  FAIL matmul        4/28 passed
  FAIL transpose     4/24 passed
```

## What it catches, and how

| Label | Meaning |
|---|---|
| `boundary` | Fails on non-power-of-two shapes, passes on the nearest "nice" one |
| `reads-outside-tensor` | Unmasked loads: NaN from the guard zone leaked into the output |
| `memory-safety` | Wrote outside `out`, or crashed the process |
| `coverage` | Some outputs never written (block or grid too small) |
| `stride` | Breaks on non-contiguous views, works on contiguous ones |
| `precision` | Breaks in fp16/bf16, works in fp32 (half-precision accumulation) |
| `instability` | Breaks on large-magnitude inputs (no max-subtraction, one-pass variance) |
| `tf32-downcast` | fp32 matmul off by ~1e-3 (TF32 used silently) |
| `nondeterminism` | Same input, different bits (GPU only) |

How it works under the hood:

- **NaN guard zones.** Every input lives inside a NaN-filled buffer, so any read outside the tensor's real elements shows up in the output.
- **Sentinel output.** `out` is pre-filled with `-7776` and surrounded by sentinel guards. A changed guard means an out-of-bounds write. A leftover sentinel means an element that was never written.
- **Process isolation.** Each kernel runs in a child process. A segfaulting kernel becomes a `CRASH` row instead of killing the run.
- **Tolerances in ulps.** The fp16/bf16 limit is 3 ulps of the largest output. A correct fp32-accumulating kernel measures ≤1 ulp, so anything past 3 is a real bug, not noise.

**Validated:** the correct kernels in `examples/fixed/` pass 484/484 cases. The planted bugs in `examples/buggy/` are each caught and labeled (see `examples/SAMPLE_REPORT.md`).

## Run it

```bash
pip install -r requirements.txt
python kernel_break.py                              # kernels in ./kernels
python kernel_break.py --kernels-dir examples/buggy # see it catch bugs
python kernel_break.py --only softmax --case "1x127 float16 contig" -v   # debug one case
python kernel_break.py --full                       # GPU: + bf16, 70k rows, 65k-wide rows
```

Outputs `results/REPORT.md` (summary plus the smallest repro per bug class) and `results/results.json`.

**Execution-level checks (GPU + CUDA toolkit):** output checks can't see a shared-memory race that happens to produce the right answer. `sanitize.py` runs a targeted case set per kernel under NVIDIA `compute-sanitizer` (racecheck + synccheck by default; add memcheck/initcheck with `--tools`):

```bash
python sanitize.py --kernels-dir runs/2026-12-10-antigravity-cuda/kernels
```

**No GPU?** It falls back to Triton's CPU interpreter (`TRITON_INTERPRET=1`). That catches boundary, stride, coverage, memory and instability bugs. Run on a GPU for precision, TF32 and nondeterminism. A free Colab T4 works:

```python
!git clone <this repo> && cd kernel-break && pip -q install triton
!python kernel_break.py --kernels-dir kernels
```

## Kernel contract

Each `kernels/<op>.py` defines `run(...)` and writes into `out`:

| File | Signature |
|---|---|
| `softmax.py` | `run(x, out)`: row-wise, `x:[M,N]` |
| `layernorm.py` | `run(x, weight, bias, eps, out)`: last dim |
| `rowsum.py` | `run(x, out)`: `out:[M]` |
| `matmul.py` | `run(a, b, out)`: `[M,K] @ [K,N]` |
| `transpose.py` | `run(x, out)`: `out:[N,M]` |

## The experiment

1. Have an AI agent (Google Antigravity) write the five kernels **blind** to this harness. See `ANTIGRAVITY_PROMPT.md`.
2. Run KERNEL/BREAK on them.
3. Write up each distinct bug: smallest repro, offending lines, root cause, why the model's own testing missed it, and the fix. See `CASE_FILE_TEMPLATE.md`.

`FAILURE_MODES.md` is the reference for every bug class: what it looks like in code and how to fix it.

## Runs

| Run | Generator | Language | Result |
|---|---|---|---|
| [2026-12-10](runs/2026-12-10-antigravity-triton/RESULTS.md) | Gemini 4 Hydrogen (Medium) via Antigravity | Triton | **1,062 / 1,062 pass on GPU.** No model bugs. One harness false positive found and fixed. |
| [2026-12-10](runs/2026-12-10-antigravity-cuda/RESULTS.md) | Gemini 4 Neon (Medium) via Antigravity | CUDA C++ | **822 / 822 pass on GPU** (T4, sm_75). Shared-memory tiling, warp shuffles and double buffering, with no races or bounds bugs detected. |

**Takeaway so far:** on five standard kernels, both models wrote correct code blind and never ran it. The harness, not the model, is what proves correctness, and its next step is execution-level checking (`compute-sanitizer racecheck`) and harder kernels (attention, split-K with atomics, quantized matmul).

## Layout

```
kernel_break.py          the harness (single file)
sanitize.py              compute-sanitizer pass: races, barrier misuse, memory errors
kernels/                 put kernels under test here
examples/buggy/          realistic first-pass kernels with typical AI bugs
examples/fixed/          corrected versions (all pass)
examples/SAMPLE_REPORT.md
runs/                    one folder per generation run: kernels + RESULTS.md
ANTIGRAVITY_PROMPT.md    round 1: blind-generation prompt (Triton)
ANTIGRAVITY_PROMPT_CUDA.md  round 2: same contract in hand-written CUDA C++
CASE_FILE_TEMPLATE.md    write-up format
FAILURE_MODES.md         bug-class cheat sheet
```
