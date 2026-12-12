# Task `l2_1_conv2d_relu_bias_add`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level2/1_Conv2D_ReLU_BiasAdd.py`
- **Operation:** `torch.relu(nn.Conv2d(in_channels, out_channels, kernel_size)(x)) + bias` (`stride=1, padding=0, dilation=1, groups=1`; PyTorch `nn.Conv2d` defaults to `bias=True`, so `conv_bias` is added before ReLU and the separate `bias` parameter is added after ReLU):
  `Y[oh, ow, oc] = max(0, conv_bias[oc] + sum_{kh,kw,ic} X[oh + kh, ow + kw, ic] * W[kh, kw, ic, oc]) + bias[oc]`

## Shape, Layout, and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(B, C_in, C_out, K_h x K_w, H_in x W_in -> H_out x W_out)` | `(128, 64, 128, 3x3, 128x128 -> 126x126)` | `(1, 32, 128, 3x3, 18x18 -> 16x16)` (exact upstream `C_out=128`, `K=3x3`, `stride=1`, `padding=0`, square `H=W`, both biases) |
| `X` layout & dtype | `(B, C_in, H_in, W_in)` `float32` (NCHW) | `(H_in, W_in, C_in) = (18, 18, 32)` `fp16` (NHWC channel-last, `20,736 B`) |
| `W` layout & dtype | `(C_out, C_in, K_h, K_w)` `float32` | `(K_h, K_w, C_in, C_out) = (3, 3, 32, 128)` `fp16` (tap-major, `73,728 B`) |
| `CONV_BIAS` dtype & layout | `(C_out,)` `float32` (`nn.Conv2d.bias`) | `(128,)` `fp32` (`512 B`, applied before ReLU) |
| `BIAS` dtype & layout | `(C_out, 1, 1)` `float32` (`self.bias`) | `(128,)` `fp32` (`512 B`, applied after ReLU) |
| `Y` layout & dtype | `(B, C_out, H_out, W_out)` `float32` (NCHW) | `(H_out, W_out, C_out) = (16, 16, 128)` `fp32` (NHWC channel-last, `131,072 B`) |
| Footprint | `~1.05 GiB` | `~221 KiB` (`226,560 B`, fits in `1 MiB` GMEM with guards and per-case shifts) |

**Layout delta:** Upstream PyTorch uses channel-first `(N, C, H, W)` activations and `(C_out, C_in, K_h, K_w)` weights. This port uses channel-last NHWC `X[h, w, ic]` and `Y[oh, ow, oc]` plus tap-major `W[kh, kw, ic, oc]` (matching upstream `weight[oc, ic, kh, kw]`) so each spatial row segment and each `(kh, kw)` filter slice maps directly to contiguous `fp16` `swizzle64` TMA tiles for `mma.async`. `X` and `W` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). Both `CONV_BIAS` and `BIAS` remain `fp32` to add directly to `fp32` accumulators and post-ReLU outputs.

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc XDESC
.param desc WDESC
.param ptr  CONV_BIAS
.param ptr  BIAS
.param ptr  Y
```

- `XDESC` (opaque 3D TMA descriptor): `X` row-major `(18, 18, 32)` `fp16`, `dimensions = [32, 18, 18]`, `tile = [32, 16]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`1,024 B` per 16-pixel row-tile, stored `row_bytes = 64`, coords `(0, kw, oh + kh)` via `tma.load.3d`; four contiguous loads at `XBUF + 0, +1024, +2048, +3072` assemble a `64 x 32` `swizzle64` activation tile covering four output rows `oh0..oh0+3`).
- `WDESC` (opaque 4D TMA descriptor): `W` row-major `(3, 3, 32, 128)` `fp16`, `dimensions = [128, 32, 3, 3]`, `tile = [64, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true` (`4,096 B`, stored `row_bytes = 64`: 64 stored rows of `oc` x 32 cols of `ic`, coords `(oc, 0, kw, kh)` via `tma.load.4d`).
- `CONV_BIAS`: `(128,)` `fp32` read-only pre-ReLU convolution bias vector (`512` bytes, 64-byte aligned), broadcast across `(oh, ow)` and indexed by `oc`.
- `BIAS`: `(128,)` `fp32` read-only post-ReLU bias vector (`512` bytes, 64-byte aligned), broadcast across `(oh, ow)` and indexed by `oc`.
- `Y`: `(16, 16, 128)` row-major `fp32` output (`131,072` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `XDESC` and `WDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized output-stationary kernel: it stages `CONV_BIAS` and `BIAS` once via coalesced `ldg.v8` into bank-conflict-free SMEM tables, walks the `4 x 2` grid of `64 x 64` output tiles (`oh0 = 0, 4, 8, 12`; `oc = 0, 64`) and all `9` `(kh, kw)` taps, reloading both `XBUF` (`4 KiB`) and `WBUF` (`4 KiB`) on every tap-tile (`576 KiB` total TMA traffic for `92.25 KiB` of unique `X` + `W` data) with no TMA/MMA/epilogue overlap. Substantial optimization headroom comes from:

- **Eliminating redundant 2D activation and weight TMA loads:** With `64 KiB` SMEM and two `64 x 64` TMEM accumulators (`ACC[0]`, `ACC[1]`), submissions can reuse every loaded `X` slice across both `oc = 0` and `oc = 64` output channel tiles, reuse overlapping input image rows across vertical taps (`kh = 0, 1, 2`) and adjacent `oh0` tiles, or keep `W` tap tiles resident in SMEM across all four spatial output tiles (`W` for an entire `oc` tile is `36 KiB`).
- **Multi-warp pipelining and TMA/MMA/epilogue overlap:** Separating TMA producer, Tensor Core issuer, and multi-warp epilogue workers over double-buffered SMEM and dual TMEM accumulators allows TMA loads, `m64n64k8` MMA groups, and fused `acc.ld.v8` + `conv_bias` + ReLU + `bias` + `stg.v8` drains to execute concurrently.
- **Fused multi-warp epilogue scheduling:** Splitting the `64`-row epilogue across multiple warps, holding bias values in registers/uniform registers to cut repeated `lds.uni` traffic, and interleaving the `fadd -> fmax -> fadd` chains across independent columns hides the 11-cycle FPU latency.

## Reference and Tolerance

- Reference computes exact `float64` `Y[oh, ow, oc] = max(0, conv_bias[oc] + sum_{kh,kw,ic} X[oh + kh, ow + kw, ic] * W[kh, kw, ic, oc]) + bias[oc]` from the exact decoded `fp16` `X` and `W` values and `fp32` `CONV_BIAS` and `BIAS` written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 3e-4`, `rtol = 2e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases (48.6%..52.5% of pre-ReLU outputs clipped on every seed):
  - Case 0 (mixed-sign uniform, independent biases): `maxAbsErr = 5.288e-6`, `maxRelErr = 1.212e-3` (`52.5%` clipped).
  - Case 1 (higher-variance signed, independent normal biases): `maxAbsErr = 1.300e-5`, `maxRelErr = 3.442e-3` (`49.7%` clipped; ~23x below `atol`).
  - Case 2 (corner tap `(2, 2)` + border impulse, opposite-sign biases): `maxAbsErr = 3.094e-6`, `maxRelErr = 1.891e-4` (`49.3%` clipped).
  - Case 3 (asymmetric 2D ramp + tap `(1, 2)` impulse + negative-mean post-ReLU bias): `maxAbsErr = 9.694e-6`, `maxRelErr = 4.894e-4` (`48.6%` clipped).
  - Case 4 (non-uniform channel scales + alternating independent biases): `maxAbsErr = 9.485e-6`, `maxRelErr = 6.052e-3` (`48.6%` clipped).
  - Broken kernels fail decisively: `bias_before_relu` fails on every seed (`maxAbsErr = 1.491, 4.000, 2.000, 2.578, 1.942` across cases 0..4), `missing_conv_bias` (`1.490`), `missing_post_bias` (`1.491`), `missing_relu` (`7.001`), `drop_spatial_tap` (`3.393`), and `wrong_spatial_offset` (`6.026`).

## Test Cases

All 5 cases vary `CONV_BIAS` and `BIAS` independently with mixed signs and roughly half of pre-ReLU activations negative, catching swapped/merged biases across ReLU, omitted biases, omitted ReLU, and spatial indexing bugs on every seed:

- **Case 0 (public / Playground):** Mixed-sign `X, W ~ Uniform[-0.5, 0.5]` quantized to `fp16`; independent `CONV_BIAS, BIAS ~ Uniform[-1.5, 1.5]` `fp32`.
- **Case 1:** Higher-variance `X, W ~ Uniform[-0.8, 0.8]` quantized to `fp16`; independent `CONV_BIAS ~ Normal(0, 1.5)` clipped to `[-3.5, 3.5]` and `BIAS ~ Normal(0, 2.0)` clipped to `[-4, 4]` `fp32`, shifted GMEM addresses.
- **Case 2:** Corner tap `(kh=2, kw=2)` and bottom/right border (`h >= 16` or `w >= 16`) impulse with opposite-sign alternating `CONV_BIAS` and `BIAS`.
- **Case 3:** Asymmetric 2D spatial ramp (distinct vertical vs horizontal slopes) with off-diagonal tap `(kh=1, kw=2)` impulse and negative-mean `BIAS`, catching swapped `(H, W)` / `(kh, kw)` indexing and pre-ReLU bias folding.
- **Case 4:** Non-uniform input/output channel scales (`0.1` to `1.0`) with strong alternating independent `CONV_BIAS` and `BIAS` and shifted GMEM addresses.
