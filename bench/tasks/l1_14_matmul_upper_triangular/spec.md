# Task `l1_14_matmul_upper_triangular`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/14_Matmul_for_upper_triangular_matrices.py`
- **Operation:** `torch.triu(torch.matmul(A, B))` with upper-triangular `A = torch.triu(A)` and `B = torch.triu(B)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(N, N)` | `(4096, 4096)` | `(128, 128)` (`4 x 2` grid of `32 x 64` `m32n64k8` MMA tiles, `4` 32-deep `K` strips) |
| `A` dtype & structure | `float32` upper-triangular | `fp16` row-major `(128, 128)`, exact `0.0` for `i > j` (`32 KiB`) |
| `B` dtype & structure | `float32` upper-triangular | `fp16` row-major `(128, 128)`, exact `0.0` for `i > j` (`32 KiB`) |
| `C` dtype & structure | `float32` upper-triangular | `fp32` row-major `(128, 128)`, exact `0.0` for `i > j` (`64 KiB`) |
| Footprint | `~192 MiB` | `128 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

`A` and `B` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). Both input matrices have exact zero strictly below the main diagonal (`i > j`), so the mathematical product `A @ B` is already strictly upper-triangular (`C[i, j] = sum_{k=i..j} A[i, k] * B[k, j]` for `i <= j`, and `0.0` for `i > j`). Because `C` is poisoned with `0x7fbadbad` quiet NaN before launch, any kernel that skips lower-triangle work must still explicitly write `0.0` to all `i > j` elements of `C`.

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc ADESC
.param desc BDESC
.param ptr  C
```

- `ADESC` (opaque 2D TMA descriptor): `A` row-major `(128, 128)` `fp16`, `dimensions = [128, 128]`, `tile = [32, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false`. Each `tma.load.2d` loads 32 rows of 32 `k` (`2 KiB`, stored `row_bytes = 64`) at coordinates `(k_start, m_start)`.
- `BDESC` (opaque 2D TMA descriptor): `B` row-major `(128, 128)` `fp16`, `dimensions = [128, 128]`, `tile = [64, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true`. Each `tma.load.2d` loads 64 columns of 32 `k` transposed to 64 stored rows of 32 `k` (`4 KiB`, stored `row_bytes = 64`) at coordinates `(n_start, k_start)`.
- `C`: `128 x 128` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `ADESC` and `BDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized full-loop `m32n64k8` matmul walking all `4 x 2 = 8` output tiles and all `4` K-strips (`32` tile-K steps, `192 KiB` TMA reads), mirroring upstream's dense `torch.triu(torch.matmul(A, B))`. Real optimization headroom comes from both algorithmic sparsity and architectural pipelining:

- **Skipping zero lower-triangle output tiles:** Two of the eight `32 x 64` output tiles (`m = 64, n = 0` and `m = 96, n = 0`) lie strictly below the main diagonal and require zero TMA loads and zero MMA steps — only zero-fills via `stg.v8`.
- **Pruning zero K-tiles (`k < m_start` and `k >= n_start + 64`):** Across all eight `32 x 64` output tiles, only `13` of the `32` tile-K iterations contain any nonzero terms (`A[i, k] = 0` for `k < i` and `B[k, j] = 0` for `k > j`).
- **Shared-memory reuse of upper-triangular operands:** All `10` nonzero `32 x 32` tiles of `A` (`20 KiB`) and all `6` nonzero `32 x 64` tiles of `B` (`24 KiB`) fit together inside `64 KiB` SMEM (`44 KiB` total), so each nonzero tile needs to cross global memory only once.
- **Multi-warp pipelining and multi-accumulator TMEM overlap:** `8,192`-word TMEM holds up to four `32 x 64` accumulators simultaneously, letting producer, MMA, and epilogue/zero-fill warps overlap TMA loads, tensor-core steps, and `stg.v8` drains.

## Reference and Tolerance

- Reference computes exact `float64` upper-triangular product `C[i, j] = sum_{k=i..j} A[i, k] * B[k, j]` for `i <= j` and exact `0.0` for `i > j`, using the exact decoded `fp16` values written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 2e-4`, `rtol = 2e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases:
  - Case 0 (`triu(Uniform[0, 1])`): `maxAbsErr = 2.740e-5`, `maxRelErr = 7.895e-7` (~7.3x below `atol` and >200x below `atol + rtol * |expected|`).
  - Case 1 (signed `[-1, 1]`): `maxAbsErr = 3.889e-6`, `maxRelErr = 1.233e-4`.
  - Case 2 (main-diagonal dominant): `maxAbsErr = 7.268e-8`, `maxRelErr = 7.480e-5`.
  - Case 3 (upper-right & last-K impulse): `maxAbsErr = 2.579e-6`, `maxRelErr = 2.167e-4`.
  - Case 4 (scaled structured sparse): `maxAbsErr = 6.661e-6`, `maxRelErr = 1.796e-4`.
  - Broken kernels fail decisively: `wrong_k_prune_off_by_one` (`maxAbsErr = 12.29`), `dirty_lower_triangle` (`1.000`), and `skip_nonzero_upper_tile` / `leave_lower_triangle_unwritten` (`NaN`).

## Test Cases

- **Case 0 (public / Playground):** Upstream `triu(Uniform[0, 1])` quantized to `fp16`.
- **Case 1:** Signed `triu(Uniform[-1, 1])` quantized to `fp16`, shifted GMEM addresses.
- **Case 2:** Main-diagonal dominance (`A[i, i], B[i, i]` large in `[-2, -1] U [1, 2]`, off-diagonals small in `[-0.05, 0.05]`), catching off-by-one `k` pruning bounds (`k > i` or `k < j`).
- **Case 3:** Upper-right corner and last-`K` slice impulse (`k = 96..127` strong in `[-1.8, 1.8]`), catching dropped tail K-slices or skipped upper tiles.
- **Case 4:** Non-uniform row/column scales (`0.1` to `2.0`) with structured sparsity inside the upper triangle and shifted GMEM addresses.
