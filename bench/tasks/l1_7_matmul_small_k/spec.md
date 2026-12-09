# Task `l1_7_matmul_small_k`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/7_Matmul_with_small_K_dimension_.py`
- **Operation:** `torch.matmul(A, B)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(M, N, K)` | `(32768, 32768, 64)` | `(128, 128, 64)` (exact upstream `K = 64`) |
| `A` dtype | `float32` | `fp16` row-major `(128, 64)` (`16 KiB`) |
| `B` dtype | `float32` | `fp16` row-major `(64, 128)` (`16 KiB`) |
| `C` dtype | `float32` | `fp32` row-major `(128, 128)` (`64 KiB`) |
| Footprint | `~4 GiB` | `96 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

`A` and `B` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc ADESC
.param desc BDESC
.param ptr  C
```

- `ADESC` (opaque TMA descriptor): `A` row-major `(128, 64)` `fp16`, `dimensions = [64, 128]`, `tile = [32, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false`. Each `tma.load.2d` loads 64 rows of 32 `k` (`4 KiB`, stored `row_bytes = 64`) at coordinates `(k_start, m_start)`.
- `BDESC` (opaque TMA descriptor): `B` row-major `(64, 128)` `fp16`, `dimensions = [128, 64]`, `tile = [64, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true`. Each `tma.load.2d` loads 64 columns of 32 `k` transposed to 64 stored rows of 32 `k` (`4 KiB`, stored `row_bytes = 64`) at coordinates `(n_start, k_start)`.
- `C`: `128 x 128` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `ADESC` and `BDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Reference computes exact `float64` matrix multiplication `A_fp16 @ B_fp16` using the exact decoded `fp16` values written to GMEM.
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 2e-4`, `rtol = 5e-4` (verified empirically against `baseline.qtx` under `fp16_raw_window25_rz_v1`; worst measured error vs FP64 across all 5 cases is `maxAbsErr = 1.015e-5`, giving ~20x margin across K-accumulation orders while `drop_last_k8` fails by >40,000x).

## Test Cases

- **Case 0 (public / Playground):** `A, B ~ Uniform[0, 1]` quantized to `fp16`.
- **Case 1:** Signed `A, B ~ Uniform[-1, 1]` quantized to `fp16`, shifted GMEM addresses.
- **Case 2:** Impulse at the last `K` slice (`k = 0..55` small `[-0.1, 0.1]`, `k = 56..63` large `[-2, 2]`), catches any dropped K-slice loudly.
- **Case 3:** Checkerboard / structured sparse rows and columns plus mixed signs `[-2, 2]`, shifted GMEM addresses.
- **Case 4:** Non-uniform row scales (`0.1` to `2.0`) with shifted GMEM addresses.
