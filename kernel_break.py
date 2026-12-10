#!/usr/bin/env python3
"""
KERNEL/BREAK - shape-fuzz harness for AI-written Triton kernels.

AI-written kernels often pass at one "nice" shape and quietly break at others.
This harness runs every kernel in a folder across awkward shapes, dtypes and
memory layouts. It compares each result against a float64 PyTorch reference
and labels each failure by cause:

  boundary      fails on awkward shapes (127, 1000, 4097), passes on power-of-two ones
  precision     fails in fp16/bf16, passes in fp32 (e.g. accumulating in half)
  stride        fails on non-contiguous or offset views, passes on contiguous ones
  reads-outside-tensor  NaN from the guard zone leaked into the output (unmasked loads)
  instability   fails on large-magnitude inputs (no max-subtraction, one-pass variance)
  tf32-downcast fp32 matmul off by ~1e-3 (tl.dot silently using TF32)
  coverage      some output elements never written (grid or tail not covered)
  memory-safety wrote outside the output tensor, or crashed the process
  nondeterminism two identical runs give different bits (GPU only)

How memory problems are caught:
  * Each input sits inside a buffer padded with NaN. A kernel that reads past
    its tensor or ignores strides pulls NaN into its output.
  * The output is pre-filled with a sentinel value (-7776) and padded with
    sentinel guard zones. A changed guard means an out-of-bounds write. A
    sentinel left in the output means an element that was never written.
  * Each kernel runs in a child process. If a kernel corrupts memory badly
    enough to crash, that case is recorded as CRASH and the run continues.

Kernel contract (kernels/<op>.py must define `run`, writing into `out`):
  softmax.py    run(x, out)                       row-wise softmax, x:[M,N]
  layernorm.py  run(x, weight, bias, eps, out)    over last dim, x:[M,N]
  rowsum.py     run(x, out)                       out[M] = x.sum(-1)
  matmul.py     run(a, b, out)                    a:[M,K] @ b:[K,N]
  transpose.py  run(x, out)                       out[N,M] = x.T

Usage:
  python kernel_break.py                         # all kernels in ./kernels
  python kernel_break.py --kernels-dir examples/buggy
  python kernel_break.py --only softmax --case "1x127 float16 contig" -v
  python kernel_break.py --full                  # GPU: adds bf16 + extreme shapes

With no CUDA GPU, the harness sets TRITON_INTERPRET=1 and runs on CPU. That
mode catches boundary, stride, coverage and instability bugs. Precision and
nondeterminism results are only meaningful on a real GPU.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import traceback
import zlib
from dataclasses import dataclass, field, asdict
from pathlib import Path

import torch

# --------------------------------------------------------------------------
# Device setup (must happen before any kernel module imports triton)
# --------------------------------------------------------------------------
HAS_CUDA = torch.cuda.is_available()
if not HAS_CUDA:
    os.environ.setdefault("TRITON_INTERPRET", "1")
DEVICE = "cuda" if HAS_CUDA else "cpu"
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

SENTINEL = -7776.0  # exactly representable in fp32, fp16 and bf16
DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
TOL = {"float32": 1e-4, "float16": 1.5e-3, "bfloat16": 1.2e-2}  # max-normalised error; fp16/bf16 = 3 ulp
OPS = ["softmax", "layernorm", "rowsum", "matmul", "transpose"]
# Errors after which a CUDA context is poisoned; the case is a CRASH and the child restarts.
FATAL_GPU_ERRORS = ("illegal memory access", "misaligned address", "device-side assert",
                    "unspecified launch failure", "CUDA error: an illegal instruction")


# --------------------------------------------------------------------------
# Case grid
# --------------------------------------------------------------------------
@dataclass
class Case:
    op: str
    shape: tuple
    dtype: str
    mode: str  # contig | padded | transposed | large

    @property
    def key(self) -> str:
        return f"{'x'.join(map(str, self.shape))} {self.dtype} {self.mode}"

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n


def build_cases(op: str, full: bool) -> list[Case]:
    dtypes = ["float32", "float16"]
    if full or (HAS_CUDA and not INTERPRET):
        dtypes.append("bfloat16")

    if op in ("softmax", "layernorm", "rowsum"):
        shapes = [(m, n) for m in (1, 4, 33) for n in (1, 16, 127, 128, 1000, 4097)]
        if full:
            shapes += [(70000, 8), (2, 65537)]  # grid-dim limits, very wide rows
        modes = ["contig", "padded", "transposed", "large"]
    elif op == "matmul":
        shapes = [(1, 1, 1), (16, 16, 16), (17, 33, 65), (64, 64, 64),
                  (127, 255, 129), (128, 256, 128), (5, 1000, 3)]
        if full:
            shapes += [(1, 8192, 1), (1023, 1025, 1027)]
        modes = ["contig", "transposed"]
    elif op == "transpose":
        shapes = [(1, 1), (16, 16), (17, 33), (64, 128), (127, 1000), (1000, 3)]
        if full:
            shapes += [(70000, 3), (4097, 4097)]
        modes = ["contig", "padded"]
    else:
        raise ValueError(op)

    return [Case(op, s, d, m) for s in shapes for d in dtypes for m in modes]


# --------------------------------------------------------------------------
# Guarded tensor construction
# --------------------------------------------------------------------------
def _guard(numel: int) -> int:
    return max(4096, numel)


def place(data: torch.Tensor, layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Put `data` inside a NaN-padded buffer. Returns (view, backing_buffer)."""
    dt, numel = data.dtype, data.numel()
    if layout == "contig" or data.dim() != 2:
        g = _guard(numel)
        buf = torch.full((g + numel + g,), float("nan"), dtype=dt, device=DEVICE)
        buf[g:g + numel] = data.reshape(-1)
        return buf[g:g + numel].view(data.shape), buf
    m, n = data.shape
    if layout == "padded":  # row stride n+5, storage offset 2: breaks "stride == n" assumptions
        pitch = n + 5
        g = _guard(m * pitch)
        buf = torch.full((g + m * pitch + g,), float("nan"), dtype=dt, device=DEVICE)
        mat = buf[g:g + m * pitch].view(m, pitch)
        mat[:, 2:n + 2] = data
        return mat[:, 2:n + 2], buf
    if layout == "transposed":  # column-major view: stride (1, m)
        g = _guard(numel)
        buf = torch.full((g + numel + g,), float("nan"), dtype=dt, device=DEVICE)
        mat = buf[g:g + numel].view(n, m)
        mat.copy_(data.t())
        return mat.t(), buf
    raise ValueError(layout)


def make_out(shape: tuple, dtype: torch.dtype):
    numel = 1
    for s in shape:
        numel *= s
    g = _guard(numel)
    buf = torch.full((g + numel + g,), SENTINEL, dtype=dtype, device=DEVICE)
    return buf[g:g + numel].view(shape), buf, g, numel


# --------------------------------------------------------------------------
# Inputs + float64 references
# --------------------------------------------------------------------------
def make_inputs(case: Case, seed: int):
    gen = torch.Generator().manual_seed(seed)
    dt = DTYPES[case.dtype]
    layout = "contig" if case.mode == "large" else case.mode

    def rnd(*shape, scale=1.0, offset=0.0):
        return (torch.randn(*shape, generator=gen) * scale + offset).to(dt).to(DEVICE)

    if case.op == "softmax":
        m, n = case.shape
        x = rnd(m, n, scale=1e4) if case.mode == "large" else rnd(m, n)
        xv, _ = place(x, layout)
        ref = torch.softmax(x.double(), dim=-1)
        return (xv,), {}, ref, (m, n)

    if case.op == "layernorm":
        m, n = case.shape
        # "large": big mean, unit variance -> breaks one-pass E[x^2]-E[x]^2
        x = rnd(m, n, offset=1e3) if case.mode == "large" else rnd(m, n)
        w, b = rnd(n), rnd(n)
        xv, _ = place(x, layout)
        wv, _ = place(w, "contig")
        bv, _ = place(b, "contig")
        eps = 1e-5
        ref = torch.nn.functional.layer_norm(x.double(), (n,), w.double(), b.double(), eps)
        return (xv, wv, bv, eps), {}, ref, (m, n)

    if case.op == "rowsum":
        m, n = case.shape
        x = rnd(m, n, offset=8.0) if case.mode == "large" else rnd(m, n)
        xv, _ = place(x, layout)
        ref = x.double().sum(-1)
        return (xv,), {}, ref, (m,)

    if case.op == "matmul":
        mm, k, n = case.shape
        a, b = rnd(mm, k), rnd(k, n)
        av, _ = place(a, "contig")
        bv, _ = place(b, case.mode)  # "transposed": B handed over column-major
        ref = a.double() @ b.double()
        return (av, bv), {}, ref, (mm, n)

    if case.op == "transpose":
        m, n = case.shape
        x = rnd(m, n)
        xv, _ = place(x, layout)
        ref = x.double().t()
        return (xv,), {}, ref, (n, m)

    raise ValueError(case.op)


# --------------------------------------------------------------------------
# Single case execution
# --------------------------------------------------------------------------
@dataclass
class Result:
    op: str
    key: str
    shape: list
    dtype: str
    mode: str
    numel: int
    status: str = "PASS"
    rel_err: float | None = None
    detail: str = ""
    tags: list = field(default_factory=list)
    ms: float = 0.0


def run_case(fn, case: Case, verbose: bool = False) -> Result:
    res = Result(case.op, case.key, list(case.shape), case.dtype, case.mode, case.numel)
    seed = zlib.crc32(f"{case.op} {case.key}".encode())
    try:
        args, kwargs, ref, out_shape = make_inputs(case, seed)
        out, obuf, g, n = make_out(out_shape, DTYPES[case.dtype])
        t0 = time.perf_counter()
        fn(*args, out=out, **kwargs)
        if HAS_CUDA:
            torch.cuda.synchronize()
        res.ms = (time.perf_counter() - t0) * 1e3
    except Exception as e:  # noqa: BLE001
        res.status = "EXCEPTION"
        res.detail = f"{type(e).__name__}: {str(e).splitlines()[0][:240] if str(e) else ''}"
        if verbose:
            traceback.print_exc()
        return res

    # Out-of-bounds writes
    guard = torch.cat([obuf[:g], obuf[g + n:]])
    if not torch.all(guard == SENTINEL):
        res.status = "OOB_WRITE"
        res.detail = f"{int((guard != SENTINEL).sum())} element(s) written outside the output tensor"
        return res

    o = out.double().cpu()
    r = ref.cpu()

    # If the true answer can't be represented in the output dtype (e.g. a row sum of
    # 524,000 in fp16, max 65,504), every correct kernel must overflow too. Compare those
    # elements against the reference rounded to the output dtype, not the exact value.
    r_cast = r.to(DTYPES[case.dtype]).double()
    overflow = ~torch.isfinite(r_cast) & torch.isfinite(r)
    if overflow.any():
        if not torch.equal(o[overflow], r_cast[overflow]):
            res.status = "MISMATCH"
            res.detail = "true result overflows the output dtype; kernel did not return the matching inf"
            return res
        o = o.clone(); r = r.clone()
        o[overflow] = 0.0; r[overflow] = 0.0
        res.detail = f"{int(overflow.sum())} output(s) overflow {case.dtype}; kernel matched the expected inf"

    # Unwritten elements
    unwritten = (out.cpu() == SENTINEL) & (r != SENTINEL)
    if unwritten.any():
        idx = unwritten.nonzero()[0].tolist()
        res.status = "UNWRITTEN"
        res.detail = f"{int(unwritten.sum())}/{n} outputs never written (first at {idx})"
        return res

    # NaN / inf where the reference is finite
    bad = ~torch.isfinite(o) & torch.isfinite(r)
    if bad.any():
        idx = bad.nonzero()[0].tolist()
        res.status = "NONFINITE"
        res.detail = f"{int(bad.sum())}/{n} NaN/inf outputs (first at {idx}, got {o[tuple(idx)].item()})"
        return res

    # Numeric mismatch
    scale = max(r.abs().max().item(), 1e-12)
    err = (o - r).abs()
    rel = err.max().item() / scale
    res.rel_err = rel
    tol = 0.0 if case.op == "transpose" else TOL[case.dtype]
    if case.mode == "large":
        tol *= 3  # even a correct fp32 kernel loses some digits at |mean| = 1e3
    if rel > tol:
        idx = list(torch.unravel_index(err.argmax(), err.shape))
        idx = [int(i) for i in idx]
        res.status = "MISMATCH"
        res.detail = (f"max err {rel:.2e} (tol {tol:.0e}) at {idx}: "
                      f"got {o[tuple(idx)].item():.6g}, expected {r[tuple(idx)].item():.6g}")
        return res

    # Nondeterminism (meaningful on GPU only)
    if HAS_CUDA and not INTERPRET:
        first = out.clone()
        args2, kwargs2, _, _ = make_inputs(case, seed)
        out2, _, _, _ = make_out(out_shape, DTYPES[case.dtype])
        fn(*args2, out=out2, **kwargs2)
        torch.cuda.synchronize()
        if not torch.equal(first.view(-1).view(torch.uint8), out2.view(-1).view(torch.uint8)):
            res.status = "NONDETERMINISTIC"
            res.detail = "two identical runs produced different bits"
    return res


# --------------------------------------------------------------------------
# Failure labelling
# --------------------------------------------------------------------------
def aligned(shape) -> bool:
    """'Nice' shape: every dim a power of two (what kernels are usually smoke-tested on)."""
    return all(s > 0 and (s & (s - 1)) == 0 for s in shape)


def _dist(a, b) -> float:
    return sum(abs(math.log2(x) - math.log2(y)) for x, y in zip(a, b))


def tag_results(results: list[Result]) -> None:
    """Label each failure with likely root causes by comparing it to neighbouring cases."""
    idx = {(r.op, tuple(r.shape), r.dtype, r.mode): r for r in results}

    def get(op, shape, dtype, mode):
        return idx.get((op, tuple(shape), dtype, mode))

    def passed(op, shape, dtype, mode):
        r = get(op, shape, dtype, mode)
        return r is not None and r.status == "PASS"

    def boundary(r) -> bool:
        if aligned(r.shape):
            return False
        peers = [o for o in results if o.op == r.op and o.dtype == r.dtype
                 and o.mode == r.mode and aligned(o.shape)]
        if not peers:
            return False
        nearest = min(peers, key=lambda o: (_dist(o.shape, r.shape), -o.numel))
        return nearest.status == "PASS"

    # Pass 1: contiguous and large-value cases
    for r in results:
        if r.status == "PASS" or r.mode in ("padded", "transposed"):
            continue
        s, t = tuple(r.shape), []
        if r.status in ("OOB_WRITE", "CRASH"):
            t.append("memory-safety")
        if r.status == "UNWRITTEN":
            t.append("coverage")
        if r.status == "NONDETERMINISTIC":
            t.append("nondeterminism")
        if r.status == "NONFINITE" and r.mode != "large":
            t.append("reads-outside-tensor")  # inputs are finite; NaN came from the guard zone
        if r.mode == "large" and (passed(r.op, s, r.dtype, "contig") or r.status == "NONFINITE"):
            t.append("instability")
        if r.dtype != "float32" and passed(r.op, s, "float32", r.mode):
            t.append("precision")
        if (r.op == "matmul" and r.dtype == "float32" and r.status == "MISMATCH"
                and r.rel_err is not None and r.rel_err < 1e-2):
            t.append("tf32-downcast")
        if boundary(r):
            t.append("boundary")
        if r.status == "EXCEPTION":
            t.append("rejects-input")
        r.tags = t or ["other"]

    # Pass 2: strided layouts - inherit the contiguous diagnosis, or blame strides
    for r in results:
        if r.status == "PASS" or r.mode not in ("padded", "transposed"):
            continue
        base = get(r.op, r.shape, r.dtype, "contig")
        if base is not None and base.status == "PASS":
            t = ["stride"]
            if r.status in ("OOB_WRITE", "CRASH"):
                t.append("memory-safety")
        elif base is not None:
            t = list(base.tags)
        else:
            t = ["stride"]
        r.tags = t


# --------------------------------------------------------------------------
# Child process: run cases [start:] for one kernel, append JSONL
# --------------------------------------------------------------------------
def load_kernel(path: Path):
    spec = importlib.util.spec_from_file_location(f"kb_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "run"):
        raise AttributeError(f"{path} has no run() function")
    return mod.run


def child(kernel_path: str, start: int, out_path: str, full: bool) -> None:
    path = Path(kernel_path)
    fn = load_kernel(path)
    cases = build_cases(path.stem, full)
    with open(out_path, "a") as f:
        for i in range(start, len(cases)):
            f.write(json.dumps({"started": i}) + "\n")
            f.flush()
            res = run_case(fn, cases[i])
            fatal = res.status == "EXCEPTION" and any(
                k in res.detail for k in FATAL_GPU_ERRORS)
            if fatal:  # GPU context is now unusable: record, then restart in a fresh process
                res.status = "CRASH"
            f.write(json.dumps({"i": i, **asdict(res)}) + "\n")
            f.flush()
            if fatal:
                sys.exit(3)


def run_kernel_isolated(path: Path, full: bool) -> list[Result]:
    cases = build_cases(path.stem, full)
    results: dict[int, Result] = {}
    start = 0
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "log.jsonl"
        while start < len(cases):
            proc = subprocess.run(
                [sys.executable, __file__, "--_child", str(path), "--_start", str(start),
                 "--_out", str(log)] + (["--full"] if full else []),
                capture_output=True, text=True,
            )
            last_started = None
            if log.exists():
                for line in log.read_text().splitlines():
                    d = json.loads(line)
                    if "started" in d:
                        last_started = d["started"]
                    else:
                        i = d.pop("i")
                        results[i] = Result(**d)
            if proc.returncode == 0:
                break
            if last_started is not None and last_started in results:
                start = last_started + 1  # child exited on purpose after a fatal GPU error
                continue
            if last_started is None:
                # died before running any case (import / compile error)
                msg = (proc.stderr.strip().splitlines() or ["unknown error"])[-1]
                raise RuntimeError(f"{path.name} failed to load: {msg}")
            c = cases[last_started]
            results[last_started] = Result(
                c.op, c.key, list(c.shape), c.dtype, c.mode, c.numel, status="CRASH",
                detail=f"process died (exit {proc.returncode}); likely out-of-bounds memory access")
            start = last_started + 1
    return [results[i] for i in sorted(results)]


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------
def repro_cmd(r: Result, kdir: str) -> str:
    return f'python kernel_break.py --kernels-dir {kdir} --only {r.op} --case "{r.key}" -v'


def write_report(all_results: dict[str, list[Result]], kdir: str, out_dir: Path) -> str:
    lines = ["# KERNEL/BREAK report", ""]
    env = f"{torch.cuda.get_device_name()}" if HAS_CUDA and not INTERPRET else "CPU (TRITON_INTERPRET=1)"
    lines += [f"- Device: {env}", f"- Kernels: `{kdir}`", f"- Generated: {time.strftime('%Y-%m-%d %H:%M')}", ""]
    lines += ["| Kernel | Cases | Pass | Fail | Failure classes |", "|---|---|---|---|---|"]
    for op, rs in all_results.items():
        fails = [r for r in rs if r.status != "PASS"]
        tags: dict[str, int] = {}
        for r in fails:
            for t in r.tags:
                tags[t] = tags.get(t, 0) + 1
        tag_s = ", ".join(f"{k} ({v})" for k, v in sorted(tags.items(), key=lambda kv: -kv[1])) or "-"
        lines.append(f"| {op} | {len(rs)} | {len(rs) - len(fails)} | {len(fails)} | {tag_s} |")
    lines.append("")

    for op, rs in all_results.items():
        fails = [r for r in rs if r.status != "PASS"]
        if not fails:
            continue
        lines += [f"## {op}", ""]
        by_tag: dict[str, list[Result]] = {}
        for r in fails:
            for t in r.tags:
                by_tag.setdefault(t, []).append(r)
        for t, rs_t in sorted(by_tag.items(), key=lambda kv: -len(kv[1])):
            m = min(rs_t, key=lambda r: (r.numel, r.key))
            lines += [
                f"**{t}**: {len(rs_t)} failing case(s). Smallest repro: `{m.key}` → {m.status}",
                "",
                f"> {m.detail}",
                "",
                "```",
                repro_cmd(m, kdir),
                "```",
                "",
            ]
    md = "\n".join(lines)
    (out_dir / "REPORT.md").write_text(md)
    (out_dir / "results.json").write_text(json.dumps(
        {op: [asdict(r) for r in rs] for op, rs in all_results.items()}, indent=1))
    return md


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels-dir", default="kernels")
    ap.add_argument("--only", help="run a single op, e.g. softmax")
    ap.add_argument("--case", help='run a single case, e.g. "1x127 float16 contig"')
    ap.add_argument("--full", action="store_true", help="add bf16 and extreme shapes (GPU)")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--_child"), ap.add_argument("--_start", type=int), ap.add_argument("--_out")
    a = ap.parse_args()

    if a._child:
        child(a._child, a._start, a._out, a.full)
        return

    kdir = Path(a.kernels_dir)
    ops = [a.only] if a.only else OPS
    paths = [kdir / f"{op}.py" for op in ops if (kdir / f"{op}.py").exists()]
    if not paths:
        sys.exit(f"No kernels found in {kdir}/ (expected {', '.join(o + '.py' for o in ops)})")

    mode = "GPU: " + torch.cuda.get_device_name() if HAS_CUDA and not INTERPRET else "CPU interpreter (TRITON_INTERPRET=1)"
    print(f"KERNEL/BREAK | {mode}\n")

    # Single-case debug mode: run in-process with full output
    if a.case:
        fn = load_kernel(paths[0])
        match = [c for c in build_cases(paths[0].stem, True) if c.key == a.case]
        if not match:
            sys.exit(f"No case '{a.case}'. Format: '<shape> <dtype> <mode>', e.g. '1x127 float16 contig'")
        r = run_case(fn, match[0], verbose=a.verbose)
        print(f"{r.op} [{r.key}] -> {r.status}  {r.detail}")
        if r.rel_err is not None:
            print(f"max normalised error: {r.rel_err:.3e}")
        return

    all_results: dict[str, list[Result]] = {}
    for p in paths:
        t0 = time.time()
        try:
            rs = run_kernel_isolated(p, a.full)
        except RuntimeError as e:
            print(f"  {p.stem:10s} LOAD ERROR: {e}")
            continue
        all_results[p.stem] = rs
        n_fail = sum(r.status != "PASS" for r in rs)
        mark = "OK  " if n_fail == 0 else "FAIL"
        print(f"  {mark} {p.stem:10s} {len(rs) - n_fail:4d}/{len(rs)} passed  ({time.time() - t0:.0f}s)")

    flat = [r for rs in all_results.values() for r in rs]
    tag_results(flat)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_report(all_results, str(kdir), out_dir)
    print(f"\nReport: {out_dir / 'REPORT.md'}   Raw: {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
