# Task `l2_56_matmul_sigmoid_sum`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level2/56_Matmul_Sigmoid_Sum.py`
- **Operation:** `torch.sum(torch.sigmoid(nn.Linear(input_size, hidden_size)(x)), dim=1, keepdim=True)` (PyTorch `nn.Linear` defaults to `bias=True`):
  `Y[m, 0] = sum_{n=0..N-1} 1 / (1 + exp(-(bias[n] + sum_{k=0..K-1} X[m, k] * W[n, k])))`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(M, K, N)` (`batch, input, hidden`) | `(128, 32768, 32768)` -> `(128, 1)` | `(128, 128, 256)` -> `(128, 1)` (exact upstream `batch_size=128`, `2 x 4` grid of `64 x 64` tiles, `2` 64-deep `K` chunks, `4`-tile row reduction) |
| `X` dtype & layout | `float32` `(128, 32768)` | `fp16` row-major `(128, 128)` (`32 KiB`) |
| `W` dtype & layout | `float32` `(32768, 32768)` (`[N, K]`) | `fp16` row-major `(256, 128)` (`[N, K]`, `64 KiB`) |
| `BIAS` dtype & layout | `float32` `(32768,)` (`nn.Linear.bias`) | `fp32` `(256,)` (`1,024 B`, kept `fp32` to add directly to `fp32` TMEM accumulators) |
| `Y` dtype & layout | `float32` `(128, 1)` | `fp32` `(128, 1)` (`512 B`, row-sum reduction output) |
| Footprint | `~4.02 GiB` | `~97.5 KiB` (`99,840 B`, fits in `1 MiB` GMEM with guards and per-case shifts) |

`X` and `W` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). `W` is stored in PyTorch `nn.Linear`'s exact physical `[N, K]` (`[hidden_size, input_size]`) row-major order, so `WDESC` loads `W` with `transposed = false` directly into the stored-row layout `mma.async` expects. `BIAS` and `Y` remain `fp32`. Sigmoid runs through the special-function unit (`ex2` + `rcp`).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc XDESC
.param desc WDESC
.param ptr  BIAS
.param ptr  Y
```

- `XDESC` (opaque 2D TMA descriptor): `X` row-major `(128, 128)` `fp16`, `dimensions = [128, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(k_start, m_start)` via `tma.load.2d`).
- `WDESC` (opaque 2D TMA descriptor): `W` row-major `(256, 128)` `fp16` (physical `[N, K]`), `dimensions = [128, 256]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(k_start, n_start)` via `tma.load.2d`).
- `BIAS`: `(256,)` `fp32` read-only bias vector (`1,024` bytes, 64-byte aligned), broadcast across rows (`m`) and indexed by column (`n`).
- `Y`: `(128, 1)` `fp32` row-sum output (`512` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `XDESC` and `WDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized kernel: it loads `BIAS` once via two coalesced `ldg.v8` into SMEM (`BBIAS`), walks `m_start = 0, 64` outer and `n_start = 0, 64, 128, 192` inner with serialized TMA + `m64n64k8` MMA (`256 KiB` TMA reads for `96 KiB` of unique `X` + `W`, reloading every `X` tile 4 times and every `W` tile twice), then drains `ACC` serially through `fadd -> fmul -> ex2 -> fadd -> rcp -> tree fadd` before transposing the 64 row sums through a 17-word-stride SMEM buffer (`YSTAGE`) for coalesced `stg.v8`. Real optimization headroom comes from:

- **Eliminating redundant `X` and `W` GMEM reads:** One `64 x 128` half of `X` is `16 KiB` (all of `X` is `32 KiB`), easily fitting in `64 KiB` SMEM so every `X` tile is loaded once and reused across all four `N`-tiles, while dual `64 x 64` TMEM accumulators (or `N`-outer traversal with resident `W`) allow every `W` tile to be reused across both `M`-tiles.
- **Overlapping TMA, Tensor Core, and SFU epilogue across multiple warps:** Because `Y` is only `512 B`, global write traffic is negligible; the core execution engines are TMA, Tensor Core (`128` `m64n64k8` commands), and SFU (`4,096` `ex2`/`rcp` ops). Separating producer, MMA issuer, and multi-warp SFU epilogue workers over dual TMEM accumulators lets the next tile's TMA + MMA execute concurrently with the previous tile's `acc.ld.v8` + bias + sigmoid + row reduction.
- **Hiding 18-cycle SFU and 11-cycle FPU latency inside the epilogue:** Interleaving independent `ex2`, `fadd`, and `rcp` pipelines across multiple row-quarters or multiple epilogue warps, keeping column biases in uniform registers (`r2ur`) or registers to cut `lds.uni` traffic, and overlapping `acc.ld.v8` with SFU execution removes the heavy stall/unit-stall waits seen in the 1-warp baseline.

## Reference and Tolerance

- Pass/fail is judged against an independent exact IEEE `float64` reference computed from the exact decoded `fp16` `X` and `W` values and `fp32` `BIAS` written to GMEM.
- A diagnostic machine SFU reference using `nanosm.ex2` and `nanosm.rcp` is also computed and reported in `sfuMaxAbsErr` / `sfuMaxRelErr` (note the sequential left-to-right `f32` accumulation in the diagnostic SFU reference has slightly higher summation rounding error than the baseline's pairwise 8-element tree reduction, which tracks exact `float64` even more closely).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 5e-4`, `rtol = 2e-4`. Empirically measured on `baseline.qtx` across all 5 cases:
  - Case 0 (non-negative `X`, signed `W`, positive-mean bias): FP64 `maxAbsErr = 4.230e-5`, `maxRelErr = 2.793e-7` (SFU diag `1.373e-4`, `8.977e-7`; ~11.8x below `atol`).
  - Case 1 (signed `X/W`, negative-mean normal bias): FP64 `maxAbsErr = 2.155e-5`, `maxRelErr = 2.237e-7` (SFU diag `7.629e-5`).
  - Case 2 (saturated bimodal logits): FP64 `maxAbsErr = 3.081e-5`, `maxRelErr = 2.680e-7` (SFU diag `6.866e-5`).
  - Case 3 (tail `N`-tile & tail `K`-slice impulse): FP64 `maxAbsErr = 1.808e-5`, `maxRelErr = 1.721e-7` (SFU diag `5.341e-5`).
  - Case 4 (edge rows & non-uniform scales): FP64 `maxAbsErr = 4.183e-5`, `maxRelErr = 2.644e-7` (SFU diag `9.155e-5`).
  - Broken kernels fail decisively: `missing_sigmoid` (`maxAbsErr = 53.68`), `wrong_sigmoid_sign` (`54.26`), `missing_bias` (`26.90`), and `drop_last_n_tile` (`38.84`).

## Test Cases

- **Case 0 (public / Playground):** Upstream-like `X ~ Uniform[0, 0.5]`, mixed-sign `W ~ Uniform[-0.4, 0.4]` quantized to `fp16`, asymmetric positive-mean `BIAS ~ Uniform[-0.5, 1.5]` `fp32` (catching `wrong_sigmoid_sign` loudly on case 0 as well as all other seeds).
- **Case 1:** Mixed-sign `X, W ~ Uniform[-0.6, 0.6]` quantized to `fp16`, negative-mean `BIAS ~ Normal(-0.7, 1.8)` clipped to `[-4, 4]` `fp32`, shifted GMEM addresses.
- **Case 2 (saturation & wide dynamic range):** High-variance `X, W ~ Uniform[-1.2, 1.2]` with bimodal strong positive (`+6`) and negative (`-4.5`) `BIAS`, testing `ex2`/`rcp` stability in saturated regimes without overflow or `NaN`.
- **Case 3 (tail `N`-tile & tail `K`-slice impulse):** Weak weights/biases on `n = 0..191` and strong positive bias (`+3.5`) + strong weights on `n = 192..255` and `k = 120..127`, catching dropped tail tiles.
- **Case 4 (edge rows & non-uniform scales):** Row 0 all-zeros (human-checkable exact `sum_n sigmoid(bias[n])`), row 1 constant `0.25`, remaining rows non-uniform row/column scales (`0.1` to `1.0`) with asymmetric `BIAS` and shifted GMEM addresses.
