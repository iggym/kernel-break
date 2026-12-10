# KERNEL/BREAK report

- Device: CPU (TRITON_INTERPRET=1)
- Kernels: `examples/buggy`
- Generated: 2026-12-09 17:51

| Kernel | Cases | Pass | Fail | Failure classes |
|---|---|---|---|---|
| softmax | 144 | 34 | 110 | boundary (54), instability (36), stride (20) |
| layernorm | 144 | 96 | 48 | instability (24), coverage (24), boundary (18) |
| rowsum | 144 | 141 | 3 | precision (2), boundary (2), stride (1) |
| matmul | 28 | 4 | 24 | reads-outside-tensor (20), boundary (8), stride (4) |
| transpose | 24 | 4 | 20 | memory-safety (20), boundary (4) |

## softmax

**boundary**: 54 failing case(s). Smallest repro: `1x127 float16 contig` → MISMATCH

> max err 4.45e-03 (tol 2e-03) at [0, 68]: got 0.106262, expected 0.106737

```
python kernel_break.py --kernels-dir examples/buggy --only softmax --case "1x127 float16 contig" -v
```

**instability**: 36 failing case(s). Smallest repro: `1x1 float16 large` → NONFINITE

> 1/1 NaN/inf outputs (first at [0, 0], got nan)

```
python kernel_break.py --kernels-dir examples/buggy --only softmax --case "1x1 float16 large" -v
```

**stride**: 20 failing case(s). Smallest repro: `4x1 float16 padded` → NONFINITE

> 3/4 NaN/inf outputs (first at [1, 0], got nan)

```
python kernel_break.py --kernels-dir examples/buggy --only softmax --case "4x1 float16 padded" -v
```

## layernorm

**instability**: 24 failing case(s). Smallest repro: `1x16 float16 large` → MISMATCH

> max err 5.32e-02 (tol 5e-03) at [0, 12]: got -1.29883, expected -1.40034

```
python kernel_break.py --kernels-dir examples/buggy --only layernorm --case "1x16 float16 large" -v
```

**coverage**: 24 failing case(s). Smallest repro: `1x4097 float16 contig` → UNWRITTEN

> 3073/4097 outputs never written (first at [0, 1024])

```
python kernel_break.py --kernels-dir examples/buggy --only layernorm --case "1x4097 float16 contig" -v
```

**boundary**: 18 failing case(s). Smallest repro: `1x4097 float16 contig` → UNWRITTEN

> 3073/4097 outputs never written (first at [0, 1024])

```
python kernel_break.py --kernels-dir examples/buggy --only layernorm --case "1x4097 float16 contig" -v
```

## rowsum

**precision**: 2 failing case(s). Smallest repro: `1x1000 float16 contig` → MISMATCH

> max err 1.95e-03 (tol 2e-03) at [0]: got 8.99219, expected 9.00974

```
python kernel_break.py --kernels-dir examples/buggy --only rowsum --case "1x1000 float16 contig" -v
```

**boundary**: 2 failing case(s). Smallest repro: `1x1000 float16 contig` → MISMATCH

> max err 1.95e-03 (tol 2e-03) at [0]: got 8.99219, expected 9.00974

```
python kernel_break.py --kernels-dir examples/buggy --only rowsum --case "1x1000 float16 contig" -v
```

**stride**: 1 failing case(s). Smallest repro: `4x4097 float16 transposed` → MISMATCH

> max err 3.98e-03 (tol 2e-03) at [3]: got 19.1562, expected 19.0804

```
python kernel_break.py --kernels-dir examples/buggy --only rowsum --case "4x4097 float16 transposed" -v
```

## matmul

**reads-outside-tensor**: 20 failing case(s). Smallest repro: `1x1x1 float16 contig` → NONFINITE

> 1/1 NaN/inf outputs (first at [0, 0], got nan)

```
python kernel_break.py --kernels-dir examples/buggy --only matmul --case "1x1x1 float16 contig" -v
```

**boundary**: 8 failing case(s). Smallest repro: `17x33x65 float16 contig` → NONFINITE

> 1105/1105 NaN/inf outputs (first at [0, 0], got nan)

```
python kernel_break.py --kernels-dir examples/buggy --only matmul --case "17x33x65 float16 contig" -v
```

**stride**: 4 failing case(s). Smallest repro: `64x64x64 float16 transposed` → MISMATCH

> max err 1.36e+00 (tol 2e-03) at [7, 47]: got 18.4375, expected -19.7495

```
python kernel_break.py --kernels-dir examples/buggy --only matmul --case "64x64x64 float16 transposed" -v
```

## transpose

**memory-safety**: 20 failing case(s). Smallest repro: `1x1 float16 contig` → OOB_WRITE

> 62 element(s) written outside the output tensor

```
python kernel_break.py --kernels-dir examples/buggy --only transpose --case "1x1 float16 contig" -v
```

**boundary**: 4 failing case(s). Smallest repro: `127x1000 float16 contig` → OOB_WRITE

> 3049 element(s) written outside the output tensor

```
python kernel_break.py --kernels-dir examples/buggy --only transpose --case "127x1000 float16 contig" -v
```
