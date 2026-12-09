# Task `l1_93_masked_cumsum`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/93_masked_cumsum.py`
- **Operation:** `torch.cumsum(x * mask, dim=1)`

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape | `(32768, 32768)` | `(64, 256)` (`16,384` elements) |
| `X` dtype | `float32` | `fp32` (`64 KiB`, row-major) |
| `MASK` dtype | `bool` | `u32` `0` or `1` (`64 KiB`, row-major) |
| `OUT` dtype | `float32` | `fp32` (`64 KiB`, row-major) |
| Footprint | `~9 GiB` | `192 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

Any nonzero `u32` mask word selects `X[r, c]`; zero selects `0.0`. Every test case populates `MASK` with exact `0` or `1` words.

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param ptr X
.param ptr MASK
.param ptr OUT
```

- `X`: `64 x 256` row-major `fp32` input (`65,536` bytes, 64-byte aligned, read-only).
- `MASK`: `64 x 256` row-major `u32` mask (`65,536` bytes, 64-byte aligned, read-only).
- `OUT`: `64 x 256` row-major `fp32` output (`65,536` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Reference computes `acc += (mask[r, c] !== 0 ? x[r, c] : 0.0)` in IEEE `float64` along `dim = 1` for every row `0..63`.
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 5e-4`, `rtol = 2e-4` (verified empirically against `baseline.qtx` across all 5 cases; worst measured error vs FP64 is `1.12e-4` on case 3's `[-50, 50]` cancellation rows, giving ~4.5x headroom across legal FP32 scan associativities while rejecting any dropped element or mask omission by >100x).

## Test Cases

- **Case 0 (public / Playground):** `X ~ Uniform[0, 1]`, `MASK ~ Bernoulli(0.5)`.
- **Case 1:** Signed `X ~ Uniform[-2, 2]`, `MASK ~ Bernoulli(0.5)`, shifted GMEM addresses.
- **Case 2:** Sparse `MASK` (~10% ones, including isolated single-1 rows at `col = 0` and `col = 255`), shifted GMEM addresses.
- **Case 3:** Edge rows (all-zero mask, all-one mask, alternating `0/1` and `1/0`) plus large signed `X ~ Uniform[-50, 50]`, shifted GMEM addresses.
- **Case 4:** Mixed magnitudes (`1e-2` to `10.0`, mixed signs) with shifted GMEM addresses.
