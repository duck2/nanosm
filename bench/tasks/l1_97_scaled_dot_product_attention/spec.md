# Task `l1_97_scaled_dot_product_attention`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level1/97_ScaledDotProductAttention.py`
- **Operation:** `torch.nn.functional.scaled_dot_product_attention(Q, K, V)` (non-causal, `scale = 1 / sqrt(D)`)

## Shape and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(B, H, S_q, S_kv, D)` | `(32, 32, 512, 512, 1024)` (symmetric `S = 512`, `D = 1024`) | `B = 1, H = 2, S_q = 64, S_kv = 256, D = 128` |
| `Q` dtype | `float32` | `fp16` row-major `(2, 64, 128)` (`32 KiB`) |
| `K` dtype | `float32` | `fp16` row-major `(2, 256, 128)` (`128 KiB`) |
| `V` dtype | `float32` | `fp16` row-major `(2, 256, 128)` (`128 KiB`) |
| `O` dtype | `float32` | `fp32` row-major `(2, 64, 128)` (`64 KiB`) |
| Footprint | `~1 GiB` | `352 KiB` (fits in `1 MiB` GMEM with guards and per-case shifts) |

`Q`, `K`, and `V` use `fp16` because the nanosm tensor core (`mma.async`) takes `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`).

## Why `kernels/fa32.qtx` and `kernels/fa32_loop.qtx` Cannot Be Copied

This task differs structurally from the repository's existing FlashAttention example kernels (`kernels/fa32.qtx` and `kernels/fa32_loop.qtx`):

1. **Two independent heads (`H = 2`) with 3D descriptors:** `fa32.qtx` and `fa32_loop.qtx` operate on a single head (`H = 1`) via 2D TMA descriptors. Here `QDESC`, `KDESC`, and `VDESC` are 3D descriptors (`tma.load.3d`) with head index `h` in coordinate 2, and head 0 and head 1 must stay independent.
2. **Head dimension `D = 128` (vs `D = 64`):**
   - The softmax scale is `1 / sqrt(128)` (`log2(e) / sqrt(128) = 0.12751743`, `0x3e0293ee`), not `1 / sqrt(64)` (`0.180336878`).
   - Score matmuls `Q @ K^T` must sum two 64-column halves (`d = 0..63` and `d = 64..127`), i.e., `16 x m32n64k8` per KV block.
   - Output accumulation `P @ V` spans two `32 x 64` N-tiles (`d = 0..63` and `d = 64..127`), requiring `4,096` TMEM words per 32-row query tile (`OACC[0]` and `OACC[1]`). With `S` taking `2,048` words (`6,144` words total), two 32-row query tiles (`2 x 4,096 = 8,192` words for `O` alone, leaving zero room for `S`) cannot simultaneously coexist in `nanosm-v0`'s `8,192`-word TMEM — ruling out `fa32`'s two-query-tile TMEM ping-pong without rethinking the schedule.
3. **Four 64-key blocks (`S_kv = 256`):** `fa32.qtx` hardcodes two blocks (`S_kv = 128`).
4. **Raw `ptr O` output contract:** `fa32.qtx` and `fa32_loop.qtx` take four descriptors including `.param desc ODESC` (and `fa32_loop.qtx` also takes `.param u32 BLOCKS`). This task passes `.param ptr O` directly for row-major `fp32` output at `O + h * 32768 + q * 512`.

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc QDESC
.param desc KDESC
.param desc VDESC
.param ptr  O
```

- `QDESC` (opaque 3D TMA descriptor): `Q` `(2, 64, 128)` `fp16`, `dimensions = [128, 64, 2]`, `tile = [64, 32]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`4 KiB`, stored `row_bytes = 128`, coords `(d0, q0, h)` via `tma.load.3d`).
- `KDESC` (opaque 3D TMA descriptor): `K` `(2, 256, 128)` `fp16`, `dimensions = [128, 256, 2]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(d0, k0, h)` via `tma.load.3d`).
- `VDESC` (opaque 3D TMA descriptor): `V` `(2, 256, 128)` `fp16`, `dimensions = [128, 256, 2]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = true` (`8 KiB`, stored `row_bytes = 128`: 64 stored rows of `d` x 64 cols of `k`, coords `(d0, k0, h)` via `tma.load.3d`).
- `O`: `(2, 64, 128)` row-major `fp32` output (`65,536` bytes; head `h` at `O + h * 32768`, row `q` at `+ q * 512`; 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `QDESC`, `KDESC`, and `VDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Reference and Tolerance

- Pass/fail is judged against an independent exact `float64` mathematical attention reference computed from the exact decoded `fp16` `Q`, `K`, and `V` values written to GMEM.
- A diagnostic machine SFU reference using `nanosm.ex2` and `nanosm.rcp` (with `fp16`-quantized `P`) is also computed and reported in `sfuMaxAbsErr` / `sfuMaxRelErr`.
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 5e-4`, `rtol = 5e-4`. Empirically measured on `baseline.qtx` across all 5 cases:
  - Case 0: FP64 `maxAbsErr = 1.195e-5` (SFU diag `1.510e-5`).
  - Case 1: FP64 `maxAbsErr = 3.291e-5` (SFU diag `3.828e-5`, worst across all 5 cases; ~15.2x below `atol`).
  - Case 2 (zero-key mean): FP64 `maxAbsErr = 6.333e-8`, `maxRelErr = 1.487e-7` (SFU diag `5.960e-8`).
  - Case 3 (late dominant key): FP64 `maxAbsErr = 2.169e-6`, `maxRelErr = 3.166e-6` (SFU diag `2.980e-6`).
  - Case 4 (extreme mixed-sign logits): FP64 `maxAbsErr = 9.044e-6`, `maxRelErr = 9.456e-5` (SFU diag `1.216e-5`).
  - Broken kernels fail decisively: `wrong_scale` (`maxAbsErr = 2.764e-3` on case 0, `1.391e-1` on case 3), `drop_last_kv_block` (`2.922e-2` on case 0, `1.884` on case 3), and `no_o_rescale` (`5.781e-3` on case 0, `86.92` on case 3).

## Test Cases

- **Case 0 (public / Playground):** Dense random `Q, K, V ~ Uniform[-0.5, 0.5]` quantized to `fp16`, distinct per head.
- **Case 1:** Higher-variance `Q, K, V ~ Uniform[-1.0, 1.0]` with distinct scale/bias on head 1 and shifted GMEM addresses.
- **Case 2 (zero-key mean):** Every key `K = 0` for both heads; `V[h]` has distinct signed patterns per head (`mean(V[0]) > 0`, `mean(V[1]) < 0`), so every query row in head `h` produces the exact componentwise mean of `V[h]`.
- **Case 3 (late dominant key):** Strongest matching key placed in the very last KV block (`k = 255` for head 0, `k = 254` for head 1) with scaled dot product `~8` and opposite-sign value vector relative to earlier blocks, catching dropped tail KV blocks or missing `O` rescaling.
- **Case 4:** Extreme mixed-sign logits across all 4 KV blocks and both heads (per-row random dominant block in `0..3` using orthogonal templates) with shifted GMEM addresses.
