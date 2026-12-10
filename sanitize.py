#!/usr/bin/env python3
"""
KERNEL/BREAK sanitize: run kernels under NVIDIA compute-sanitizer.

kernel_break.py checks *outputs*. A shared-memory race that happens to produce
the right answer on this GPU, on this run, passes. compute-sanitizer watches
*execution* instead:

  racecheck   shared-memory data races (e.g. a missing __syncthreads())
  synccheck   illegal barrier use (e.g. __syncthreads() inside divergent code)
  memcheck    out-of-bounds / misaligned global and shared memory accesses
  initcheck   reads of uninitialised global memory

For each kernel it runs a small set of cases that exercises every code path
(warp-per-row, shared-memory and streaming paths; full and partial tiles;
contiguous and strided layouts). Sanitized runs are 10-100x slower, so this
is a targeted pass, not the full grid.

Usage (needs a CUDA GPU and the CUDA toolkit, e.g. Colab):
  python sanitize.py --kernels-dir runs/2026-12-10-antigravity-cuda/kernels
  python sanitize.py --kernels-dir kernels --tools racecheck,synccheck,memcheck
  python sanitize.py --kernels-dir examples/buggy --no-sanitizer   # dry run of the case list

Writes <out-dir>/SANITIZE.md and exits non-zero if any tool reports an error.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Cases chosen to hit each code path a typical hand-written kernel has.
SAN_CASES = {
    "softmax":   ["4x127 float32 contig", "33x128 float16 contig", "4x1000 float16 contig",
                  "4x1000 float32 padded", "33x4097 float32 contig", "4x127 float16 transposed"],
    "layernorm": ["4x127 float32 contig", "33x128 float16 contig", "4x1000 float16 contig",
                  "4x1000 float32 padded", "33x4097 float32 contig", "4x127 float16 transposed"],
    "rowsum":    ["4x127 float32 contig", "33x1000 float16 contig", "4x4097 float32 contig",
                  "4x4097 float16 padded", "4x127 float32 transposed"],
    "matmul":    ["17x33x65 float32 contig", "127x255x129 float16 contig",
                  "128x256x128 float32 contig", "64x64x64 float16 transposed"],
    "transpose": ["17x33 float32 contig", "64x128 float32 contig",
                  "127x1000 float16 padded", "1000x3 float16 contig"],
}
DEFAULT_TOOLS = ["racecheck", "synccheck"]


def find_sanitizer() -> str | None:
    for cand in (shutil.which("compute-sanitizer"),
                 "/usr/local/cuda/bin/compute-sanitizer",
                 *sorted(Path("/usr/local").glob("cuda*/bin/compute-sanitizer"), reverse=True)):
        if cand and Path(cand).exists():
            return str(cand)
    return None


def parse_key(op: str, key: str):
    from kernel_break import Case
    shape_s, dtype, mode = key.split()
    return Case(op, tuple(int(v) for v in shape_s.split("x")), dtype, mode)


def child(kernel_path: str) -> None:
    """Runs inside compute-sanitizer: execute the selected cases once each."""
    sys.path.insert(0, str(HERE))
    from kernel_break import load_kernel, run_case
    path = Path(kernel_path)
    fn = load_kernel(path)
    for key in SAN_CASES[path.stem]:
        r = run_case(fn, parse_key(path.stem, key))
        print(f"KB_CASE {key} -> {r.status} {r.detail}", flush=True)


SUMMARY_RE = re.compile(r"=+\s*(?:ERROR|RACECHECK) SUMMARY:\s*(.*)")
ISSUE_RE = re.compile(r"=+\s*(Error|Warning|Invalid|Race|Barrier|Uninitialized|Divergent)", re.I)


def parse_output(text: str) -> dict:
    summaries = [m.group(1).strip() for m in SUMMARY_RE.finditer(text)]
    issues = [l.strip() for l in text.splitlines() if ISSUE_RE.search(l)]
    cases = [l[len("KB_CASE "):] for l in text.splitlines() if l.startswith("KB_CASE ")]
    n_err = 0
    for s in summaries:
        m = re.search(r"(\d+)\s+error", s)
        if m:
            n_err += int(m.group(1))
    return {"summaries": summaries, "issues": issues, "cases": cases, "errors": n_err}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kernels-dir", default="kernels")
    ap.add_argument("--only")
    ap.add_argument("--tools", default=",".join(DEFAULT_TOOLS))
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per kernel per tool")
    ap.add_argument("--no-sanitizer", action="store_true", help="run the case list without the sanitizer")
    ap.add_argument("--_child")
    a = ap.parse_args()

    if a._child:
        child(a._child)
        return

    kdir = Path(a.kernels_dir)
    ops = [a.only] if a.only else list(SAN_CASES)
    paths = [kdir / f"{op}.py" for op in ops if (kdir / f"{op}.py").exists()]
    if not paths:
        sys.exit(f"No kernels found in {kdir}/")

    tools = [t.strip() for t in a.tools.split(",") if t.strip()]
    san = None if a.no_sanitizer else find_sanitizer()
    if not a.no_sanitizer and not san:
        sys.exit("compute-sanitizer not found. It ships with the CUDA toolkit "
                 "(on Colab: /usr/local/cuda/bin/compute-sanitizer).")
    if a.no_sanitizer:
        tools = ["none"]

    print(f"KERNEL/BREAK sanitize | {san or 'dry run (no sanitizer)'} | tools: {', '.join(tools)}\n")
    rows, details = [], []
    worst = 0
    for p in paths:
        for tool in tools:
            cmd = [sys.executable, str(HERE / "sanitize.py"), "--_child", str(p)]
            if tool != "none":
                cmd = [san, "--tool", tool, "--print-limit", "25", "--error-exitcode", "99"] + cmd
            t0 = time.time()
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout,
                                      env={**os.environ, "PYTHONUNBUFFERED": "1"})
                out = proc.stdout + "\n" + proc.stderr
                rc = proc.returncode
            except subprocess.TimeoutExpired as e:
                out = f"{e.stdout or ''}\n{e.stderr or ''}"
                rc = -1
            res = parse_output(out)
            secs = time.time() - t0
            if rc == -1:
                verdict = "TIMEOUT"
            elif res["errors"] > 0 or rc == 99:
                verdict = "HAZARDS"
            elif rc != 0:
                verdict = "RUN ERROR"
            else:
                verdict = "CLEAN"
            worst = max(worst, 0 if verdict == "CLEAN" else 1)
            mark = "OK  " if verdict == "CLEAN" else "FAIL"
            print(f"  {mark} {p.stem:10s} {tool:10s} {verdict:9s} ({secs:.0f}s)  "
                  f"{'; '.join(res['summaries']) or ''}")
            n_pass = sum(c.split(" -> ")[1].startswith("PASS") for c in res["cases"] if " -> " in c)
            rows.append((p.stem, tool, verdict, "; ".join(res["summaries"]) or "-",
                         f"{n_pass}/{len(res['cases'])}"))
            if verdict != "CLEAN":
                tail = "\n".join(out.strip().splitlines()[-15:]) if verdict in ("RUN ERROR", "TIMEOUT") else ""
                details.append((p.stem, tool, verdict, res, tail))

    md = ["# KERNEL/BREAK sanitizer report", "",
          f"- Kernels: `{kdir}`", f"- Tools: {', '.join(tools)}",
          f"- Generated: {time.strftime('%Y-%m-%d %H:%M')}", "",
          "| Kernel | Tool | Verdict | Sanitizer summary | Output check (pass/run) |", "|---|---|---|---|---|"]
    md += [f"| {k} | {t} | {v} | {s} | {n} |" for k, t, v, s, n in rows]
    for k, t, v, res, tail in details:
        md += ["", f"## {k} / {t}: {v}", ""]
        if res["issues"]:
            md += ["```", *res["issues"][:25], "```"]
        if tail:
            md += ["Last lines of output:", "```", tail, "```"]
        if res["cases"]:
            md += ["", "Cases:", *[f"- {c}" for c in res["cases"]]]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SANITIZE.md").write_text("\n".join(md) + "\n")
    print(f"\nReport: {out_dir / 'SANITIZE.md'}")
    sys.exit(worst)


if __name__ == "__main__":
    main()
