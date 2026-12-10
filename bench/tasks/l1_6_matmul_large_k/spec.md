# Task `l1_6_matmul_large_k`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/6_Matmul_with_large_K_dimension_.py`
- **Operation:** `torch.matmul(A, B)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(M, N, K)` | `(256, 256, 524288)` | `(128, 128, 1024)` (16x larger `K` than `l1_7`) |
| `A` dtype | `float32` | `fp16` row-major `(128, 1024)` (`256 KiB`) |
| `B` dtype | `float32` | `fp16` row-major `(1024, 128)` (`256 KiB`) |
| `C` dtype | `float32` | `fp32` row-major `(128, 128)` (`64 KiB`) |
| Footprint | `~1 GiB` | `576 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts; operands are 8x larger than `64 KiB` SMEM) |

`A` and `B` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc ADESC
.param desc BDESC
.param ptr  C
```

- `ADESC` (opaque TMA descriptor): `A` row-major `(128, 1024)` `fp16`, `dimensions = [1024, 128]`, `tile = [32, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false`. Each `tma.load.2d` loads 64 rows of 32 `k` (`4 KiB`, stored `row_bytes = 64`) at coordinates `(k_start, m_start)`.
- `BDESC` (opaque TMA descriptor): `B` row-major `(1024, 128)` `fp16`, `dimensions = [128, 1024]`, `tile = [64, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true`. Each `tma.load.2d` loads 64 columns of 32 `k` transposed to 64 stored rows of 32 `k` (`4 KiB`, stored `row_bytes = 64`) at coordinates `(n_start, k_start)`.
- `C`: `128 x 128` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `ADESC` and `BDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Reference computes exact `float64` matrix multiplication `A_fp16 @ B_fp16` using the exact decoded `fp16` values written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 1e-3`, `rtol = 1e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases:
  - Case 0 (`Uniform[0, 0.5]`): `maxAbsErr = 5.141e-4`, `maxRelErr = 7.465e-6` (128 sequential round-toward-zero `k=8` accumulations around magnitude `~64`, ~14.4x below `atol + rtol * |expected|`).
  - Case 1 (signed `[-0.5, 0.5]`): `maxAbsErr = 3.461e-5`, `maxRelErr = 8.138e-3` (near-zero entry; `absErr` is ~29x below `atol`).
  - Case 2 (last K-slice impulse): `maxAbsErr = 9.953e-7`, `maxRelErr = 2.667e-5`.
  - Case 3 (middle K-slice impulse): `maxAbsErr = 3.526e-5`, `maxRelErr = 3.066e-5`.
  - Case 4 (non-uniform scales): `maxAbsErr = 6.646e-5`, `maxRelErr = 2.063e-3` (~15x below `atol`).
  - `drop_last_k8` fails with `maxAbsErr = 1.087` (>118x above tolerance) and `stop_early_k` fails with `maxAbsErr = 3.532` (>350x above tolerance).

## Test Cases

- **Case 0 (public / Playground):** `A, B ~ Uniform[0, 0.5]` quantized to `fp16`.
- **Case 1:** Signed `A, B ~ Uniform[-0.5, 0.5]` quantized to `fp16`, shifted GMEM addresses.
- **Case 2:** Impulse in the last `K` slice (`k = 1016..1023` in `[-2, 2]`, earlier `k` in `[-0.02, 0.02]`), catches any dropped tail slice.
- **Case 3:** Impulse in the middle `K` slice (`k = 512..519` in `[-2, 2]`, rest in `[-0.02, 0.02]`), catches incorrect K-loop indexing or split-K merging bugs.
- **Case 4:** Non-uniform row and column scales (`0.05` to `0.8`) with mixed signs and shifted GMEM addresses.
