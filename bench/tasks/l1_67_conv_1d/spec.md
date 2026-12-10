# Task `l1_67_conv_1d`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/67_conv_standard_1D.py`
- **Operation:** `torch.nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=0, dilation=1, groups=1, bias=False)`

## Shape, Layout, and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(B, C_in, C_out, K_w, L_in -> L_out)` | `(32, 64, 128, 3, 131072 -> 131070)` | `(1, 64, 128, 3, 258 -> 256)` (exact upstream `C_in`, `C_out`, `K_w`, `stride`, `padding`, `dilation`, `groups`, `bias`) |
| `X` layout & dtype | `(B, C_in, L_in)` `float32` (channel-first) | `(L_in, C_in) = (258, 64)` `fp16` (channel-last, `33,024 B`) |
| `W` layout & dtype | `(C_out, C_in, K_w)` `float32` | `(K_w, C_in, C_out) = (3, 64, 128)` `fp16` (tap-major, `49,152 B`) |
| `OUT` layout & dtype | `(B, C_out, L_out)` `float32` (channel-first) | `(L_out, C_out) = (256, 128)` `fp32` (channel-last, `131,072 B`) |
| Footprint | `~3.2 GiB` | `~208 KiB` (`213,248 B`, fits in `1 MiB` GMEM with guards and per-case shifts) |

**Layout delta:** Upstream PyTorch uses channel-first `(N, C, L)` activations and `(C_out, C_in, K_w)` weights. This port uses channel-last `X[t, ic]` and `OUT[t, oc]` plus tap-major `W[dx, ic, oc]` (matching upstream `weight[oc, ic, dx]`) so each spatial window maps directly to contiguous `fp16` TMA tiles for `mma.async`:

```text
OUT[t, oc] = sum_{dx=0..2} sum_{ic=0..63} X[t + dx, ic] * W[dx, ic, oc]
```

`X` and `W` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc XDESC
.param desc WDESC
.param ptr  OUT
```

- `XDESC` (opaque 2D TMA descriptor): `X` row-major `(258, 64)` `fp16`, `dimensions = [64, 258]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(0, t0 + dx)` via `tma.load.2d`).
- `WDESC` (opaque 3D TMA descriptor): `W` row-major `(3, 64, 128)` `fp16`, `dimensions = [128, 64, 3]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true` (`8 KiB`, stored `row_bytes = 128`: 64 stored rows of `oc` x 64 cols of `ic`, coords `(oc, 0, dx)` via `tma.load.3d`).
- `OUT`: `(256, 128)` row-major `fp32` output (`131,072` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `XDESC` and `WDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Reference computes exact `float64` 1D convolution from the exact decoded `fp16` `X` and `W` values written to GMEM (no SFU).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 3e-4`, `rtol = 1e-4`. Empirically measured on `baseline.qtx` under `fp16_raw_window25_rz_v1` across all 5 cases:
  - Case 0 (`Uniform[0, 0.5]`): `maxAbsErr = 1.917e-5`, `maxRelErr = 1.544e-6` (~15.7x below `atol`).
  - Case 1 (signed `[-0.5, 0.5]`): `maxAbsErr = 3.422e-6`, `maxRelErr = 1.419e-3` (near-zero entry; `absErr` is ~88x below `atol`).
  - Case 2 (tap-2 & boundary impulse): `maxAbsErr = 8.029e-6`, `maxRelErr = 9.469e-4`.
  - Case 3 (tap-1 impulse + spatial ramp): `maxAbsErr = 1.892e-5`, `maxRelErr = 1.148e-3` (~15.9x below `atol`).
  - Case 4 (non-uniform channel scales): `maxAbsErr = 6.261e-6`, `maxRelErr = 1.142e-3`.
  - `drop_tap2` fails with `maxAbsErr = 5.705` (>3,800x above tolerance) and `wrong_tap_offset` fails with `maxAbsErr = 3.298` (>2,100x above tolerance).

## Test Cases

- **Case 0 (public / Playground):** `X, W ~ Uniform[0, 0.5]` quantized to `fp16`.
- **Case 1:** Signed `X, W ~ Uniform[-0.5, 0.5]` quantized to `fp16`, shifted GMEM addresses.
- **Case 2:** Tap-2 (`dx = 2`) and boundary (`t = 256, 257`) impulse: `W[0], W[1]` small `[-0.05, 0.05]`, `W[2]` large `[-2, 2]`, strong values at `t = 256, 257`.
- **Case 3:** Tap-1 (`dx = 1`) impulse plus asymmetric spatial ramp along `t`, catching reversed or shifted tap indexing.
- **Case 4:** Non-uniform input/output channel scales (`0.05` to `1.0`) with mixed signs and shifted GMEM addresses.
