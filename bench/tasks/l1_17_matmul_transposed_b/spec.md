# Task `l1_17_matmul_transposed_b`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/17_Matmul_with_transposed_B.py`
- **Operation:** `torch.matmul(A, B.T)` with `A` shaped `(M, K)` and `B` stored physically as `(N, K)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(M, N, K)` | `(2048, 4096, 8192)` | `(128, 128, 256)` (medium `K` between `l1_7` `K=64` and `l1_6` `K=1024`; `N != K`) |
| `A` dtype & layout | `float32` `(2048, 8192)` | `fp16` row-major `(128, 256)` (`64 KiB`) |
| `B` dtype & layout | `float32` `(4096, 8192)` (`[N, K]`) | `fp16` row-major `(128, 256)` (`[N, K]`, `64 KiB`) |
| `C` dtype & layout | `float32` `(2048, 4096)` | `fp32` row-major `(128, 128)` (`64 KiB`) |
| Footprint | `~224 MiB` | `192 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

`A` and `B` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). Unlike `l1_7` and `l1_6`, `B` is already stored in physical `[N, K]` row-major order in GMEM, matching `mma.async`'s stored-row operand convention (`acc[m][n] += sum_k A_row_m[k] * B_row_n[k]`) without a TMA transpose.

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc ADESC
.param desc BDESC
.param ptr  C
```

- `ADESC` (opaque 2D TMA descriptor): `A` row-major `(128, 256)` `fp16`, `dimensions = [256, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false`. Each `tma.load.2d` loads 64 rows of 64 `k` (`8 KiB`, stored `row_bytes = 128`) at coordinates `(k_start, m_start)`.
- `BDESC` (opaque 2D TMA descriptor): `B` row-major `(128, 256)` `fp16` (physical `[N, K]`), `dimensions = [256, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false`. Each `tma.load.2d` loads 64 rows of `N` by 64 `k` (`8 KiB`, stored `row_bytes = 128`) directly at coordinates `(k_start, n_start)`.
- `C`: `128 x 128` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `ADESC` and `BDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized output-stationary loop over the `2 x 2` grid of `64 x 64` output tiles, re-reading every `A` tile twice and every `B` tile twice (`256 KiB` TMA reads instead of `128 KiB` unique input bytes) and serializing TMA loads, MMA groups, and `acc.ld.v8` / `stg.v8` drains. Real optimization headroom comes from:

- Multi-warp specialization overlapping TMA prefetch, tensor-core MMA, and `acc.ld.v8` / `stg.v8` epilogue drain across double-buffered SMEM tiles (`64 KiB` SMEM fits up to eight `8 KiB` tiles).
- Dual-accumulator TMEM scheduling (`8,192`-word TMEM holds two `64 x 64` accumulators simultaneously), allowing a loaded `A` tile (or `B` tile) to feed two output tiles at once and cutting redundant GMEM input traffic.
- Overlapping accumulator drain of a completed `64 x 64` output tile with MMA and TMA work for the next tile.

## Reference and Tolerance

- Reference computes exact `float64` matrix product `C[m, n] = sum_k A[m, k] * B[n, k]` from the exact decoded `fp16` values written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 5e-4`, `rtol = 1e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases:
  - Case 0 (`Uniform[0, 1]`): `maxAbsErr = 1.405e-4`, `maxRelErr = 1.884e-6` (~49x below `atol + rtol * |expected|`).
  - Case 1 (signed `[-1, 1]`): `maxAbsErr = 1.411e-5`, `maxRelErr = 2.474e-3` (near-zero entry; `absErr` is ~35x below `atol`).
  - Case 2 (last K-slice impulse): `maxAbsErr = 1.048e-6`, `maxRelErr = 4.895e-5`.
  - Case 3 (middle K-chunk impulse + N bias): `maxAbsErr = 8.951e-6`, `maxRelErr = 9.839e-4`.
  - Case 4 (non-uniform scales): `maxAbsErr = 2.852e-5`, `maxRelErr = 8.629e-4`.
  - Broken kernels fail decisively: `wrong_b_coords` (`maxAbsErr = 44.47`), `drop_last_k_chunk` (`22.07`), and `drop_last_k8` (`4.127`, >590x above tolerance).

## Test Cases

- **Case 0 (public / Playground):** Upstream `Uniform[0, 1]` quantized to `fp16`.
- **Case 1:** Signed `Uniform[-1, 1]` quantized to `fp16`, shifted GMEM addresses.
- **Case 2:** Impulse at the last `K` slice (`k = 248..255` in `[-2, 2]`, earlier `k` in `[-0.05, 0.05]`), catching any dropped tail slice.
- **Case 3:** Middle `K`-chunk impulse (`k = 128..191`) plus asymmetric `N`-indexed bias in `B`, catching swapped `(k, n)` coordinates or K-loop indexing bugs.
- **Case 4:** Non-uniform row and column scales (`0.1` to `1.5`) with mixed signs and shifted GMEM addresses.
