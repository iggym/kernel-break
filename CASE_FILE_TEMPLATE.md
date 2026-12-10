# Case file: where the model's kernel doesn't hold up

> One section per distinct bug, not per failing case. 40 failing shapes from one missing mask is **one** bug.
> Fill it from `results/REPORT.md` plus the repro command it gives you.

**Kernels written by:** _<model name> via Google Antigravity, <date>_
**Harness:** KERNEL/BREAK, _<GPU name / CPU interpreter>_
**Summary:** _<N> of 5 kernels had silent correctness bugs; <one-line headline, e.g. "every row-wise kernel assumed contiguous rows">_

| # | Kernel | Bug class | Silent? | Smallest repro | Severity |
|---|---|---|---|---|---|
| 1 | | | yes / crash | | |

---

## Bug 1: _<short name, e.g. "Masked lanes join the softmax denominator">_

**Kernel:** `kernels/<op>.py` · **Class:** _boundary / precision / stride / instability / coverage / memory-safety / tf32-downcast / nondeterminism_

**What the model claimed:** _<quote the agent's own assumption or comment, if any>_

**Where it breaks:** passes on `<nice shape>`, fails on `<smallest failing shape, dtype, layout>`

```
python kernel_break.py --only <op> --case "<shape> <dtype> <mode>" -v
```

**Observed:** _<got X, expected Y at index Z; or "N outputs NaN"; or "wrote past the end of out">_

**The offending lines:**

```python
# paste the 1-5 lines from the model's kernel
```

**Root cause (2-3 sentences):** _Why those lines are wrong. Name the mechanism: "`other=0.0` on masked lanes makes `exp(0)=1` contribute to the sum for every padded column, so any N that isn't a power of two gets an inflated denominator."_

**Why the model's own check missed it:** _e.g. smoke-tested only at 1024x1024, where N is a power of two, so no lanes are masked._

**Fix:**

```diff
- x = tl.load(ptr + cols, mask=mask, other=0.0)
+ x = tl.load(ptr + cols, mask=mask, other=float("-inf"))
```

**Verified:** _harness rerun: 144/144 pass for this kernel_

**Generalizes to:** _Which other kernels share this pattern (any masked reduction where the pad value isn't the identity of the reduction: max needs -inf, sum needs 0, product needs 1)._

---

## Takeaways for the model (what to teach it)

1. _<pattern 1: one sentence a model should internalize>_
2. _<pattern 2>_
3. _<pattern 3>_
