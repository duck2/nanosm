# Task `l3_43_mingpt_causal_attention`

## Upstream Pin

- **Repository:** `ScalingIntelligence/KernelBench`
- **Commit:** `423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05)
- **File:** `KernelBench/level3/43_MinGPTCausalAttention.py`
- **Operation:** Full MinGPT multi-head causal self-attention block (`c_attn` QKV linear projection with bias -> multi-head split -> scaled dot-product causal self-attention with strict lower-triangular mask `k <= q` -> head concatenation -> `c_proj` output linear projection with bias; upstream sets `attn_pdrop = 0.0` and `resid_pdrop = 0.0`, so both dropout layers are identity):
  - `[Q, K, V] = split(X @ W_QKV^T + B_QKV, C)` -> per head `h in {0, 1}`: `Q_h, K_h, V_h` of shape `(T, D)`
  - `S_h[t, k] = (Q_h[t] . K_h[k]) / sqrt(D)` for `k <= t`, else `-inf`
  - `O_h = softmax(S_h, dim=-1) @ V_h`
  - `OUT = concat(O_0, O_1) @ W_PROJ^T + B_PROJ`

## Shape, Layout, and Precision Delta

| Field | Upstream KernelBench | nanosm Port |
|---|---|---|
| Shape `(B, T, C, n_head, d_head)` | `(128, 512, 768, 8, 96)` (`max_seqlen=1024`, `dropout=0.0`) | `(1, 64, 128, 2, 64)` (`dropout=0.0`, full 4-stage fused multi-head block, zero GMEM scratchpad) |
| `X` dtype & layout | `float32` `(128, 512, 768)` | `fp16` row-major `(64, 128)` (`16 KiB`) |
| `W_QKV` (`c_attn.weight`) | `float32` `(2304, 768)` (`[3C, C]`) | `fp16` row-major `(384, 128)` (`[3C, C]`, exact PyTorch layout, `96 KiB`) |
| `B_QKV` (`c_attn.bias`) | `float32` `(2304,)` (`[3C]`) | `fp32` `(384,)` (`1,536 B`) |
| `W_PROJ` (`c_proj.weight`) | `float32` `(768, 768)` (`[C, C]`) | `fp16` row-major `(128, 128)` (`[C, C]`, exact PyTorch layout, `32 KiB`) |
| `B_PROJ` (`c_proj.bias`) | `float32` `(768,)` (`[C]`) | `fp32` `(128,)` (`512 B`) |
| `OUT` dtype & layout | `float32` `(128, 512, 768)` | `fp32` row-major `(64, 128)` (`32 KiB`) |
| Footprint | `~390 MiB` | `~178 KiB` (`182,272 B`, fits in `1 MiB` GMEM with guards and per-case shifts) |

**Precision and layout notes:** `X`, `W_QKV`, and `W_PROJ` use `fp16`, and on-chip intermediates `Q_h`, `K_h`, `V_h`, unnormalized `P_h`, and concatenated head outputs `Y_concat` are quantized to `fp16` (`cvt.pack.f16x2`) because `nanosm`'s tensor core (`mma.async`) accepts `fp16` operands and accumulates into `fp32` tensor memory (`fp16_raw_window25_rz_v1`). Both weight matrices (`W_QKV` `[3C, C]` and `W_PROJ` `[C, C]`) and bias vectors (`B_QKV` `[3C]` and `B_PROJ` `[C]`) match PyTorch's exact physical `nn.Linear` layout: rows `0..63` and `64..127` of `W_QKV` are `W_Q` for heads 0 and 1, rows `128..191` and `192..255` are `W_K` for heads 0 and 1, and rows `256..319` and `320..383` are `W_V` for heads 0 and 1.

## How This Task Differs from `l1_97_scaled_dot_product_attention` and `kernels/fa32.qtx`

A submission cannot copy either `l1_97_scaled_dot_product_attention` or `kernels/fa32.qtx`:

1. **Full Level-3 fused Transformer block (4 linear projections + attention):** Both `l1_97` and `fa32` consume pre-projected `Q`, `K`, `V` tensors and write raw attention outputs. `l3_43` takes raw token embeddings `X` plus `c_attn` (`W_QKV`, `B_QKV`) and `c_proj` (`W_PROJ`, `B_PROJ`) parameters, fusing QKV projection + bias, multi-head split, causal attention, head concatenation, and output projection + bias completely on-chip with zero GMEM scratchpad.
2. **Strict causal lower-triangular masking (`k <= q`):** Both `l1_97` and `fa32` are unmasked (full bidirectional attention). `l3_43` enforces `masked_fill(k > q, -inf)` before softmax so future tokens are strictly invisible (verified by the mandatory `no_causal_mask` broken kernel across all 5 seeds).
3. **On-chip `fp16` staging and in-SMEM `V_h` transpose:** Both `l1_97` and `fa32` rely on TMA hardware (`transposed = true`) to transpose `V` from GMEM. Here `V_h` is computed on-chip in TMEM from `X @ W_V[h]^T + b_V[h]`, so the kernel itself packs `Q_h`/`K_h` into `swizzle64` and transposes + packs `V_h` into `swizzle64` SMEM without spilling to GMEM.
4. **Distinct signature and geometry:** Six parameters (`XDESC, WQKVDESC, B_QKV, WPROJDESC, B_PROJ, OUT`) with `T = 64, C = 128, n_head = 2, d_head = 64` (`scale = 1 / sqrt(64)`), versus `l1_97`'s four parameters (`QDESC, KDESC, VDESC, O`, `D = 128`, `S_kv = 256`, `scale = 1 / sqrt(128)`) and `fa32`'s single-head four-descriptor layout (`QDESC, KDESC, VDESC, ODESC`, `H = 1`, `S_kv = 128`).

## `.param` Contract

Exact parameter order, types, and names:

```qtx
.param desc XDESC
.param desc WQKVDESC
.param ptr  B_QKV
.param desc WPROJDESC
.param ptr  B_PROJ
.param ptr  OUT
```

- `XDESC` (opaque 2D TMA descriptor): `X` row-major `(64, 128)` `fp16`, `dimensions = [128, 64]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(c_start, 0)` via `tma.load.2d`).
- `WQKVDESC` (opaque 2D TMA descriptor): `W_QKV` row-major `(384, 128)` `fp16`, `dimensions = [128, 384]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(c_start, out_row)` via `tma.load.2d`).
- `B_QKV`: `(384,)` `fp32` read-only QKV bias vector (`1,536` bytes, 64-byte aligned).
- `WPROJDESC` (opaque 2D TMA descriptor): `W_PROJ` row-major `(128, 128)` `fp16`, `dimensions = [128, 128]`, `tile = [64, 64]`, `elementBytes = 2`, `layout = "swizzle64"`, `transposed = false` (`8 KiB`, stored `row_bytes = 128`, coords `(c_start, oc)` via `tma.load.2d`).
- `B_PROJ`: `(128,)` `fp32` read-only output projection bias vector (`512` bytes, 64-byte aligned).
- `OUT`: `(64, 128)` row-major `fp32` output (`32,768` bytes, 64-byte aligned, poisoned with `0x7fbadbad` NaN before launch, flanked by `512`-byte `0xA5` guard bands before and after).
- Descriptors `XDESC`, `WQKVDESC`, and `WPROJDESC` are opaque: submissions may only reference them in `.param desc` and in the descriptor operand of `tma.load.*` / `tma.store.*`.
- `.warps` count is the submission's choice.

## Optimization Headroom Beyond Baseline

The baseline (`baseline.qtx`) is a plain 1-warp serialized on-chip kernel: it loads `X` once (`16 KiB`), processes head 0 then head 1 sequentially using a single `64 x 64` TMEM accumulator (`ACC`) and single `WBUF` (zero overlap between TMA weight loads, Tensor Core MMAs, and FPU/SFU drains, softmax, packing, and transposes), evaluates all 64 columns of every causal softmax row including masked upper-triangular entries, and runs full `m64n64k8` `P @ V` over all 64 keys. Substantial optimization headroom comes from:

- **Multi-warp pipelining and dual-accumulator (`ACC[0]`, `ACC[1]`) overlap:** With `8,192` TMEM words (two `64 x 64` accumulators), separating TMA producer, MMA issuer, and 2–4 epilogue/softmax warps lets weight TMA loads (`W_K`, `W_V`, `W_PROJ`), Tensor Core matmuls (`K_h`, `S_h`, `V_h`, `O_h`, `c_proj`), and TMEM drains / `swizzle64` packing / causal softmax / `XPOSE` transposes run concurrently. In particular, `V_h` MMA can run in `ACC[1]` while the softmax warps compute causal softmax on `S_h` in `ACC[0]`, and `K_h` MMA can run while `Q_h` is drained and packed.
- **Parallel multi-warp epilogue, softmax, and `V_h` transpose:** Splitting the 64 rows across 4 warps (16 rows per warp) parallelizes every TMEM drain, bias add, `cvt.pack.f16x2`, causal softmax, and `V_h` transpose loop, eliminating the baseline's single-warp stall and depbar overhead.
- **Exploiting causal triangular sparsity:** In `S_h` (`64 x 64`), the entire upper-right `32 x 32` quadrant (`q = 0..31, k = 32..63`) is strictly masked (`P = 0`). Optimized kernels can skip `ex2`/masking on all-masked column blocks for early query rows and compute the top 32 rows of `O_h = P_h @ V_h` with four `m32n64k8` commands over `k = 0..31` instead of eight.
- **On-chip SMEM lifecycle reuse & partial-sum output projection:** Once head 1's `V_1` projection finishes, `XBUF[0..1]` (`16 KiB`) is dead and can be reclaimed for double-buffered `WBUF` during `c_proj`; head 0's contribution `O_0 @ W_PROJ[:, 0..63]^T` can also begin as soon as head 0 completes rather than waiting for head 1.

## Reference and Tolerance

- Pass/fail is judged against an independent exact IEEE `float64` mathematical reference computed from the exact decoded `fp16` `X`, `W_QKV`, `W_PROJ` inputs and `fp32` `B_QKV`, `B_PROJ` biases written to GMEM (with exact `float64` intermediates).
- A diagnostic machine SFU + `fp16`-intermediate reference using `nanosm.ex2`, `nanosm.rcp`, and `fp16`-quantized `Q/K/V/P/Y_concat` is also computed and reported in `sfuMaxAbsErr` / `sfuMaxRelErr`.
- Element-wise check: `|actual - expected| <= atol + rtol * |expected|`, rejecting any `NaN` or `Inf`.
- Calibrated tolerance: `atol = 5e-3`, `rtol = 5e-3` (reflecting the three mandatory on-chip `fp16` quantization boundaries `Q/K/V`, `P`, and `Y_concat` required by `nanosm`'s `fp16`-only tensor core). Empirically measured on `baseline.qtx` across all 5 cases:
  - Case 0 (non-negative `X`, Xavier-scale weights): FP64 `maxAbsErr = 1.366e-3`, `maxRelErr = 7.203e-2` (SFU diag `2.940e-4`, `1.517e-2`; ~3.7x below `atol`).
  - Case 1 (signed `X`, distinct per-head scales): FP64 `maxAbsErr = 1.102e-3`, `maxRelErr = 5.738e-2` (SFU diag `1.981e-4`).
  - Case 2 (future-spike causal trap): FP64 `maxAbsErr = 6.620e-4`, `maxRelErr = 3.794e-2` (SFU diag `4.511e-4`).
  - Case 3 (sharp attention / scale sensitivity): FP64 `maxAbsErr = 9.419e-4`, `maxRelErr = 1.183e-1` (SFU diag `1.627e-4`).
  - Case 4 (temporal ramp & alternating biases): FP64 `maxAbsErr = 5.295e-4`, `maxRelErr = 5.756e-2` (SFU diag `1.754e-4`).
  - Broken kernels fail decisively: `no_causal_mask` fails on every seed (`maxAbsErr = 1.479, 3.111, 1.724, 3.237, 1.887` across cases 0..4), `missing_qkv_bias` (`1.108`), `missing_proj_bias` (`0.4996`), `wrong_scale` (`0.1111`), and `duplicate_head0` (`3.500`).

## Test Cases

- **Case 0 (public / Playground):** Upstream-like `X ~ Uniform[0, 1]`, mixed-sign Xavier-scale `W_QKV, W_PROJ ~ Uniform[-0.22, 0.22]` quantized to `fp16`, `B_QKV ~ Uniform[-0.35, 0.35]`, `B_PROJ ~ Uniform[-0.5, 0.5]` `fp32`.
- **Case 1:** Signed `X ~ Uniform[-0.8, 0.8]` with distinct head 0 (`0.18`) vs head 1 (`0.26`) QKV weight scales and normal biases, shifted GMEM addresses.
- **Case 2 (future-spike causal trap):** Mild activations on early tokens (`t = 0..47`) and a strong coherent spike on late tokens (`t = 48..63`); strictly causal early tokens are blind to the spike while unmasked attention leaks it across every row.
- **Case 3 (sharp attention & scale sensitivity):** Low-rank structured `Q`/`K` alignment across four token groups producing wider scaled logits (`~[-3, +3]`), catching wrong `1 / sqrt(d_head)` scaling (`1 / sqrt(128)` vs `1 / sqrt(64)`) and head swaps.
- **Case 4:** Monotonic temporal ramp along `t = 0..63`, non-uniform channel scales, and strong alternating `B_QKV` and `B_PROJ` with shifted GMEM addresses.
