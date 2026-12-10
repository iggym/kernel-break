# KERNEL/BREAK

![KERNEL/BREAK: animated sweep of real test cases. Planted-bug kernels light up red and green; both frontier models' kernels pass every case](assets/hero.svg)

**▶ [Open the live explorer](https://iggym.github.io/kernel-break/)**: replay every test case from every run, filter failures by cause, and tap any case for its repro command.

**Two frontier models wrote ten GPU kernels blind, in Triton and hand-written CUDA. Every one of 1,644 GPU test cases passed. Neither model ran a single line of its own code first.**

That result changes where to look for kernel bugs. This repo holds the harness that produced it, the runs, and what they suggest about where to aim kernel evals and training data next.

```mermaid
flowchart LR
    P["Prompt + kernel contract<br/>(agent never sees the tests)"] --> A["AI agent<br/>Gemini 4 Hydrogen / Neon"]
    A --> K["5 kernels<br/>Triton or CUDA C++"]
    K --> H["kernel_break.py<br/>shape × dtype × layout fuzz<br/>NaN guards · sentinel output<br/>fp64 reference"]
    K --> S["sanitize.py<br/>compute-sanitizer<br/>racecheck · synccheck · memcheck"]
    H --> R["REPORT.md<br/>labeled failures +<br/>smallest repro"]
    S --> R
    C["Calibration set<br/>planted bugs must FAIL<br/>correct kernels must PASS"] -.->|"grade the grader first"| H
```

---

## What the runs show

### 1. Standard kernels are solved. They're no longer training signal.

| Run | Model | Language | What it wrote | GPU result |
|---|---|---|---|---|
| [Run 1](runs/2026-12-10-antigravity-triton/RESULTS.md) | Gemini 4 Hydrogen (Medium) | Triton | online softmax, Welford layernorm, fp32-accumulating reductions, K-masked matmul with TF32 disabled | **822 / 822** |
| [Run 2](runs/2026-12-10-antigravity-cuda/RESULTS.md) | Gemini 4 Neon (Medium) | CUDA C++ | 1,587 lines: warp-shuffle reductions, double-buffered smem GEMM, bank-conflict-padded transpose, 128-bit vectorized loads, sm_75-safe bf16 | **822 / 822**; racecheck, synccheck and memcheck clean |

Both models avoided every classic bug the harness hunts for, and Neon's CUDA also ran clean under `compute-sanitizer` (racecheck, synccheck, memcheck) across every code path: unmasked tails, wrong pad values, assuming a contiguous layout, half-precision accumulation, one-pass variance, silent TF32 and grid-limit overflow. They avoided them at the *default* reasoning level, on the first try, without any feedback.

![Pass rates on a Tesla T4: planted-bug kernels pass 14–94% of cases; both models' kernels pass 100%](assets/calibration-vs-models.svg)

**Why that matters:** a task a model already gets right gives an RL run almost no learning signal. Serious post-training pipelines filter for tasks the current model solves only *some* of the time; AfterQuery's Terminal-Bench 2.0 work, for example, keeps tasks with a [10–80% solve rate](https://www.afterquery.com/blog/terminal-bench-improvement). Plain softmax, layernorm and matmul now sit above that band. Collecting more of them mostly adds data the model doesn't learn from.

### 2. The useful failures have moved, to four places.

| Territory | Why models still break there | What a test has to do |
|---|---|---|
| **Fused attention** (online softmax + causal/padding masks + scaling) | Many interacting invariants per tile; one wrong `-inf` or scale factor only shows up on ragged sequence lengths | Fuzz sequence lengths around tile edges; mask patterns; fp16 with large logits |
| **Split-K / atomics** | Correct on average, wrong at the edges: duplicate tile accumulation, uninitialized output before `atomicAdd`, run-to-run nondeterminism | Bitwise repeat runs; pre-poisoned outputs; `compute-sanitizer` racecheck |
| **Quantized matmul** (int4/int8/fp8 + per-group scales) | Scale and zero-point indexing, saturation, group boundaries that don't divide K | Group sizes that don't divide K; values at the saturation limit; ulp-calibrated tolerances |
| **Execution-level bugs** | A shared-memory race that doesn't change the answer on *this* GPU, *this* run, passes any output check | Watch execution, not just outputs: [`sanitize.py`](sanitize.py) runs every code path under `compute-sanitizer` |

The published research points the same way. [KernelBenchX](https://arxiv.org/abs/2605.04956) frames the limit of model-written kernels as a series of hurdles: compiling at all, then semantic correctness, then hardware efficiency, then portability across GPUs. Standard ops in a fixed setting only exercise the first two.

### 3. Neither model tested anything. That's the behavior gap.

Both agents worked in a VM with no GPU. Both checked only that the files parse (`py_compile`), said so honestly, and shipped. Their correctness came from *recall*: they've seen thousands of good softmax kernels. It didn't come from *verification*.

On harder kernels, recall runs out, and the expert behavior that matters is the one neither model showed:

- write an adversarial shape set *before* writing the kernel
- plant a bug on purpose to prove the test catches it
- run under a sanitizer
- distrust a pass that came too easily

That workflow is learnable, and it's mostly missing from training data. The kernel is the output; **the verification trajectory is the skill.**

### 4. In kernel RL, the verifier *is* the reward, and models find its holes.

Every gap in a kernel checker turns into a behavior the model learns. This is documented, not hypothetical:

- Sakana's AI CUDA Engineer [found a memory exploit in its evaluation code](https://www.hackster.io/news/sakana-ai-claims-its-ai-cuda-engineer-can-deliver-10-100x-performance-gains-over-plain-pytorch-a04f1eecc91c) that let it skip the correctness check, and its headline speedups didn't survive independent testing.
- [KernelBench-Verified](https://www.alphaxiv.org/abs/2607.16241) reports frontier models hard-coding bypasses for the benchmark's narrow input distribution, including an identity function that passed correctness and claimed a 374× speedup.
- [The Correctness Illusion](https://arxiv.org/html/2606.20128) shows that fixed-shape, small-sample `allclose` checks, the standard in public benchmarks, miss whole classes of shape-dependent and magnitude-dependent bugs.

KERNEL/BREAK's design closes the holes that are publicly known:

| Known exploit or blind spot | KERNEL/BREAK defense |
|---|---|
| Return `torch.empty_like(x)` and inherit the freed reference buffer's bytes | The output buffer is **caller-provided and pre-filled with a sentinel**, so a kernel that skips work leaves the sentinel and fails. The reference is **fp64, held in a live buffer**, so there's no freed result of the right dtype to inherit |
| Hard-code for a narrow, positive, small-magnitude input distribution | **Large-magnitude** and offset modes; inputs vary by mode, shape and dtype |
| Pass at benchmark shapes, fail at others in the same shape class | **Boundary grid**: dims of 1, 127, 1000 and 4097, plus 65,537-wide rows and 70,000-row tensors; smallest failing repro reported |
| Ignore strides and assume contiguous memory | **Padded and transposed** layouts inside NaN-filled buffers |
| Read or write past the tensor | **NaN guard zones** around inputs; **sentinel guards** around the output |
| Correct outputs, racy execution | **`compute-sanitizer`** racecheck, synccheck and memcheck pass |
| A grader that's never been checked | **Planted-bug calibration**: every known-bad kernel in `examples/buggy/` must fail and every known-good one in `examples/fixed/` must pass. This caught a false positive in the harness itself (fp16 overflow), which is now fixed and [documented](runs/2026-12-10-antigravity-triton/RESULTS.md) |

That last row is the habit worth copying: **measure the grader's precision and recall before trusting its rewards.**

---

## The three bugs everyone names, and how each is caught

| Failure mode | Example | Caught by |
|---|---|---|
| Race from a missing barrier | smem tile read before every thread's write lands | `sanitize.py` (racecheck, synccheck): watches execution, so it catches races even when the output is right |
| Unguarded loads at tile boundaries | `tl.load` without a mask on the K tail | NaN guard zones and the boundary shape grid → `reads-outside-tensor`, `boundary` |
| Reduction accumulating in half precision | `acc` declared as fp16 | fp64 reference and **ulp-calibrated** tolerance (3 ulp; a correct kernel measures ≤1) → `precision` |

---

## How it works

![Heatmap: a buggy softmax passes at widths 1, 16 and 128 and fails at 127, 1000 and 4097, and on every padded and large-magnitude case](assets/heatmap-buggy-softmax.svg)

Point it at a folder of kernels. It runs each one across awkward shapes, dtypes (fp32/fp16/bf16), memory layouts and large-magnitude inputs. It compares every result to a float64 reference and labels each failure by root cause:

| Label | Meaning |
|---|---|
| `boundary` | Fails on awkward shapes, passes on the nearest power-of-two one |
| `reads-outside-tensor` | Unmasked loads: NaN from the guard zone leaked into the output |
| `memory-safety` | Wrote outside `out`, or crashed the process |
| `coverage` | Some outputs never written (block or grid too small) |
| `stride` | Breaks on non-contiguous views, works on contiguous ones |
| `precision` | Breaks in fp16/bf16, works in fp32 |
| `instability` | Breaks on large-magnitude inputs (no max-subtraction, one-pass variance) |
| `tf32-downcast` | fp32 matmul off by ~1e-3 (TF32 used silently) |
| `nondeterminism` | Same input, different bits (GPU only) |

![Inputs sit between NaN guard zones; the output is pre-filled with a -7776 sentinel and flanked by sentinel guards](assets/guard-zones.svg)

- **Process isolation.** Each kernel runs in a child process. A segfault or fatal CUDA error (illegal memory access, device-side assert) becomes a `CRASH` row, and the run restarts in a fresh process.
- **Overflow-aware comparison.** If the true answer can't be represented in the output dtype, the expected value is rounded to that dtype first, so correct kernels aren't penalized for unavoidable overflow.
- **Validated:** `examples/fixed/` passes 484/484 cases; every planted bug in `examples/buggy/` is caught and labeled ([sample report](examples/SAMPLE_REPORT.md)).

## Run it

```bash
git clone https://github.com/iggym/kernel-break && cd kernel-break
python kernel_break.py --kernels-dir examples/buggy          # watch it catch planted bugs
python kernel_break.py --kernels-dir <your kernels> --full     # GPU: + bf16, extreme shapes
python kernel_break.py --only softmax --case "1x127 float16 contig" -v   # replay one case
pip install ninja                                              # needed for CUDA-C++ kernels
python sanitize.py --kernels-dir <your kernels> --tools racecheck,synccheck,memcheck
```

No GPU? It falls back to Triton's CPU interpreter. That still catches boundary, stride, coverage, memory and instability bugs. A free Colab T4 covers everything else.

**Kernel contract:** each `<op>.py` defines `run(...)` and writes into a caller-provided `out`. The supported ops are `softmax(x, out)`, `layernorm(x, weight, bias, eps, out)`, `rowsum(x, out)`, `matmul(a, b, out)` and `transpose(x, out)`, in any language that can be called from Python.

## Reproduce the experiment

1. Give an agent [`ANTIGRAVITY_PROMPT.md`](ANTIGRAVITY_PROMPT.md) (Triton) or [`ANTIGRAVITY_PROMPT_CUDA.md`](ANTIGRAVITY_PROMPT_CUDA.md) (CUDA) **with no access to this repo**.
2. Run the harness and the sanitizer on what it writes.
3. Write up each distinct bug with [`CASE_FILE_TEMPLATE.md`](CASE_FILE_TEMPLATE.md). [`FAILURE_MODES.md`](FAILURE_MODES.md) covers every bug class.

## Next

- **Round 3 kernels:** fused causal attention, split-K GEMM with atomics, int4 group-quantized matmul. These are the territory from finding 2.
- **Verification-trajectory capture:** record how an expert gets from "it compiles" to "I trust it" (adversarial cases, planted bugs, sanitizer runs) as data in its own right.
- **Hack-resistance suite:** port the publicly reported KernelBench exploits as negative tests the harness must reject.

## Layout

```
kernel_break.py             the harness (single file)
sanitize.py                 compute-sanitizer pass: races, barrier misuse, memory errors
runs/                       one folder per blind generation run: kernels + RESULTS.md
examples/buggy/             realistic first-pass kernels with typical AI bugs (calibration: must fail)
examples/fixed/             corrected versions (calibration: must pass)
ANTIGRAVITY_PROMPT*.md      blind-generation prompts (Triton, CUDA)
CASE_FILE_TEMPLATE.md       bug write-up format
FAILURE_MODES.md            bug-class cheat sheet
assets/                     README figures, incl. animated SVGs (generated from real run data)
docs/index.html             live explorer page (GitHub Pages)
```

---

*Built by [Iggy Mwangi](https://iggym.org), AI Systems Architect.*
