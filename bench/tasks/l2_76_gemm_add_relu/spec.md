# Task `l2_76_gemm_add_relu`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level2/76_Gemm_Add_ReLU.py`
- **Operation:** `torch.relu(nn.Linear(in_features, out_features, bias=False)(x) + bias)`, i.e. `Y = relu(X @ W.T + bias)` with `bias` of shape `(out_features,)` broadcast across rows

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(M, K, N)` (`batch, in, out`) | `(1024, 8192, 8192)` | `(128, 128, 128)` (`2 x 2` grid of `64 x 64` output tiles, `2` 64-deep `K` chunks) |
| `X` dtype & layout | `float32` `(1024, 8192)` | `fp16` row-major `(128, 128)` (`32 KiB`) |
| `W` dtype & layout | `float32` `(8192, 8192)` (`[N, K]`) | `fp16` row-major `(128, 128)` (`[N, K]`, `32 KiB`) |
| `BIAS` dtype & layout | `float32` `(8192,)` | `fp32` `(128,)` (`512 B`, kept `fp32` to add directly to `fp32` TMEM accumulators) |
| `Y` dtype & layout | `float32` `(1024, 8192)` | `fp32` row-major `(128, 128)` (`64 KiB`) |
| Footprint | `~320 MiB` | `~128.5 KiB` (`131,584 B`, fits in `1 MiB` GMEM with guards and per-case shifts) |

`X` and `W` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). `W` is stored in PyTorch `nn.Linear`'s exact physical `[N, K]` (`[out_features, in_features]`) row-major order, so `WDESC` loads `W` with `transposed = false` directly into the stored-row layout `mma.async` expects. `BIAS` remains `fp32` (matching upstream `float32` bias and the `fp32` accumulator/output, since `nanosm` has no scalar `fp16 -> fp32` unpack instruction).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc XDESC
.param desc WDESC
.param ptr  BIAS
.param ptr  Y
```

- `XDESC` (opaque 2D TMA descriptor): `X` row-major `(128, 128)` `fp16`, `dimensions = [128, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(k_start, m_start)` via `tma.load.2d`).
- `WDESC` (opaque 2D TMA descriptor): `W` row-major `(128, 128)` `fp16` (physical `[N, K]`), `dimensions = [128, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(k_start, n_start)` via `tma.load.2d`).
- `BIAS`: `(128,)` `fp32` read-only bias vector (`512` bytes, 64-byte aligned), broadcast across rows (`m`) and indexed by column (`n`).
- `Y`: `128 x 128` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `XDESC` and `WDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized output-stationary kernel: it loads `BIAS` once via coalesced `ldg.v8` into a bank-conflict-free `512 B` SMEM staging buffer (`BBIAS`), walks the `2 x 2` output tiles with serialized TMA + `m64n64k8` MMA (re-reading every `X` and `W` tile twice, `128 KiB` TMA reads for `64 KiB` of unique input data), and then drains `ACC` with fused `lds.uni` bias add and `fmax(..., 0.0)` ReLU before `stg.v8`. Real optimization headroom comes from:

- **Multi-warp pipelining and TMA/MMA/epilogue overlap:** Dedicated producer, MMA, and epilogue warps overlapping TMA tile loads, tensor-core commands, and `acc.ld.v8` + bias + ReLU + `stg.v8` epilogue drains across double-buffered SMEM and dual `64 x 64` TMEM accumulators.
- **Eliminating redundant `X` and `W` GMEM reads:** With `64 KiB` SMEM and two `64 x 64` TMEM accumulators, tiles of `X` and `W` can be reused across output tiles rather than loaded twice.
- **Fused multi-warp epilogue scheduling:** Splitting the `64 x 64` epilogue across multiple warps (each holding its own 16-row slice), keeping column biases resident in registers or uniform registers (`r2ur`) to eliminate repeated `lds.uni` traffic, and interleaving `acc.ld.v8`, `fadd`, `fmax`, and `stg.v8` to hide the 11-cycle FPU dependency chains.

## Reference and Tolerance

- Reference computes exact `float64` `Y[m, n] = max(0.0, sum_k X[m, k] * W[n, k] + bias[n])` from the exact decoded `fp16` `X` and `W` values and `fp32` `BIAS` written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 2e-4`, `rtol = 2e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases (all 5 cases have `49.7%..51.3%` positive pre-ReLU entries):
  - Case 0 (signed `[-0.5, 0.5]`, bias `[-1.5, 1.5]`): `maxAbsErr = 1.753e-6`, `maxRelErr = 1.486e-3`.
  - Case 1 (signed `[-1, 1]`, normal bias): `maxAbsErr = 7.031e-6`, `maxRelErr = 2.421e-3` (~28x below `atol`).
  - Case 2 (strong alternating column bias ramp): `maxAbsErr = 2.801e-6`, `maxRelErr = 4.009e-4`.
  - Case 3 (last K-slice impulse): `maxAbsErr = 1.214e-6`, `maxRelErr = 8.794e-5`.
  - Case 4 (non-uniform scales): `maxAbsErr = 6.941e-6`, `maxRelErr = 2.186e-3`.
  - Broken kernels fail decisively across all 5 seeds: `missing_relu` (`maxAbsErr = 4.84..16.9`), `missing_bias` (`1.47..4.00`), `wrong_bias_axis` (`2.91..8.00`), and `wrong_w_coords` (`2.803`).

## Test Cases

All 5 cases use mixed signs in `X`, `W`, and `BIAS` so roughly half of pre-ReLU outputs are negative and half are positive, catching omitted ReLU, omitted bias, or wrong-axis bias broadcast on every seed:

- **Case 0 (public / Playground):** Mixed-sign `X, W ~ Uniform[-0.5, 0.5]` quantized to `fp16`, `BIAS ~ Uniform[-1.5, 1.5]` `fp32` (`49.7%` pre-ReLU positive).
- **Case 1:** Higher-variance `X, W ~ Uniform[-1, 1]` quantized to `fp16`, `BIAS ~ Normal(0, 2.0)` clipped to `[-4, 4]` `fp32`, shifted GMEM addresses (`49.9%` positive).
- **Case 2:** Strong alternating per-column bias ramp across `n = 0..127` with signed `X, W ~ Uniform[-0.6, 0.6]`, catching wrong-axis (`M` vs `N`) bias broadcast loudly (`50.4%` positive).
- **Case 3:** Last-`K` slice impulse (`k = 120..127` in `[-1.8, 1.8]`, earlier `k` in `[-0.08, 0.08]`) with mixed-sign `BIAS ~ Uniform[-2, 2]` (`51.3%` positive).
- **Case 4:** Non-uniform row and column scales (`0.1` to `1.2`) with mixed signs in `X`, `W`, and `BIAS` and shifted GMEM addresses (`50.8%` positive).
