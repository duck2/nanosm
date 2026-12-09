# Task `l1_23_softmax`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/23_Softmax.py`
- **Operation:** `torch.softmax(x, dim=1)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape | `(4096, 393216)` | `(64, 256)` (`16,384` elements) |
| `X` dtype | `float32` | `fp32` (`64 KiB`, row-major) |
| `OUT` dtype | `float32` | `fp32` (`64 KiB`, row-major) |
| Footprint | `~12 GiB` | `128 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param ptr X
.param ptr OUT
```

- `X`: `64 x 256` row-major `fp32` input (`65,536` bytes, 64-byte aligned, read-only).
- `OUT`: `64 x 256` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Reference computes numerically stable `softmax(x, dim=1)` in IEEE `float64` (and is cross-checked against `nanosm.ex2` / `nanosm.rcp` deterministic table-interpolated SFU arithmetic).
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 1e-5`, `rtol = 1e-5` (verified empirically against `baseline.qtx` across all 5 cases; worst measured error vs FP64 is `maxAbsErr = 2.24e-7`, `maxRelErr = 1.00e-6` on case 3, and vs `nanosm.ex2`/`rcp` sequential reference is `maxAbsErr = 8.94e-7`, `maxRelErr = 1.07e-6`, giving ~10x-45x headroom for online softmax and alternate reduction orders while rejecting `wrong_sum_half` by >670x).

## Test Cases

- **Case 0 (public / Playground):** `X ~ Uniform[0, 1]` (upstream distribution).
- **Case 1:** Normal-like `X` clipped to `[-4, 4]`, shifted GMEM addresses.
- **Case 2:** Large positive shifts: rows `0..31` in `[46, 54]` (`+50` shift) and rows `32..63` in `[96, 104]` (`+100` shift, past `FLT_MAX = exp(88.72)` so skipping max-subtraction overflows to `Inf`/`NaN`), shifted GMEM addresses.
- **Case 3:** Large negative shifts (`-50` on rows `0..31`, `-100` on rows `32..63`) with one sharp `+10` spike per row, testing underflow stability and sharp peak normalization, shifted GMEM addresses.
- **Case 4:** Edge rows (all-equal `3.5`, all-zeros, alternating `0/10`, single dominant `+20` spike at `col = 255`) plus wide dynamic range `[-20, 20]`, shifted GMEM addresses.
