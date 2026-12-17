# nanosm KernelBench

Cycle-accurate single-SMSP GPU kernel benchmark for `nanosm` (`profiles/nanosm-v0.json`), porting Level 1, Level 2, and Level 3 tasks from KernelBench into `qtx`.

## Quick Start

The judge runs under Node (Node 20+ or emsdk's Node) against the WebAssembly build of `nanosm` (`build_wasm/nanosm_wasm.mjs`). From the repository root, build the WebAssembly module once with Emscripten (see [docs/web.md](../docs/web.md) for emsdk setup and the pinned version in `web/emsdk-version`):

```bash
emcmake cmake -S . -B build_wasm -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_wasm
```

If `nanosm_wasm.mjs` lives elsewhere, point `NANOSM_WASM=/path/to/nanosm_wasm.mjs` at it instead.

**Without building.** The site serves the module of the last commit it published, in a directory named after that commit. On a clone of `master` at that commit, Node is all you need. From the repository root:

```bash
sha=$(git rev-parse HEAD)
mkdir -p build_from_site
curl -fL -o build_from_site/nanosm_wasm.mjs "https://duck2.github.io/nanosm/playground/$sha/nanosm_wasm.mjs"
curl -fL -o build_from_site/nanosm_wasm.wasm "https://duck2.github.io/nanosm/playground/$sha/nanosm_wasm.wasm"
export NANOSM_WASM=build_from_site/nanosm_wasm.mjs
node bench/run.mjs --task l1_7_matmul_small_k bench/tasks/l1_7_matmul_small_k/baseline.qtx
```

A 404 from `curl` means the site does not have that commit (it keeps only the last one it published): build the module as above instead.

Judge one kernel against a task:

```bash
node bench/run.mjs --task <id> <kernel.qtx> [--summary] [--trace PATH] [--asm] [--json]
```

- `--summary`: print the case-0 machine counter summary after the verdict (SMEM bank conflicts, RF read-window refusals, GMEM bus occupancy, TMA/MMA/SFU counters).
- `--trace PATH`: write the case-0 Perfetto timeline JSON to `PATH` (open in `https://ui.perfetto.dev`).
- `--asm`: print the `qtxc` scheduled assembly (register numbers, stalls, depbars) for `<kernel.qtx>` and exit.
- `--json`: emit a single machine-readable JSON verdict record.

Run all reference baselines or the full harness self-test:

```bash
node bench/run.mjs --all-baselines [--json]
node bench/selftest.mjs
```

## What a Result Looks Like

Exit codes: `0` on `PASS`, `1` on `FAIL`, `2` on CLI usage error. Printed verdicts contain no semicolons.

Human-readable output:

```text
PASS l1_7_matmul_small_k cycles=43685 baseline=43685 ratio=1.000x warps=1 (5/5 cases, 2/2 jitter)
```

On failure (compile error, static check, wrong output, guard corruption, or sanitizer/jitter race):

```text
FAIL l1_7_matmul_small_k case 0 Outputs: first wrong at (0, 0): actual 14.25, expected 16.5 ...
```

Machine-readable `--json` output (one JSON object per run; `--summary` adds `"summary"`):

```json
{"pass":true,"task":"l1_7_matmul_small_k","cycles":43685,"caseCycles":[43685,43685,43685,43685,43685],"baselineCycles":43685,"ratio":1,"warps":1,"maxAbsErr":0.000010147690773010254,"maxRelErr":0.0005085033052714843,"jitter":{"jitter-fast":{"pass":true,"cycles":42881},"jitter-slow":{"pass":true,"cycles":60209}},"message":"ok"}
```

`cycles` is the mean cycle count across the 5 cases on `profiles/nanosm-v0.json`, and `ratio` is `baselineCycles / cycles` (higher is faster).

## Pointing an Optimization Agent at a Task

A submission is a single `.qtx` file. `.warps` is the submission's choice; `.param` count, order, types, and names must match the task's `spec.md`.

1. Read `bench/tasks/<id>/spec.md` (exact `.param` contract, TMA descriptor shapes/layouts, tolerance, and optimization headroom) and `bench/tasks/<id>/baseline.qtx` (a working starting point).
2. Write your candidate kernel to a `.qtx` file and judge it with `node bench/run.mjs --task <id> candidate.qtx --summary` (or `--json` in an automated loop).
3. Use `--asm` to inspect register allocation, stall counts, and depbars, and `--trace out.json` to inspect overlap across warps, TMA, Tensor Core, LSU, and SFU.

Reference docs for writing and optimizing `qtx` kernels:

- [docs/qtx.md](../docs/qtx.md): QTX language guide, memory declarations, depbars, barriers, and PTX-to-QTX table.
- [docs/isa.md](../docs/isa.md): instruction-by-instruction ISA reference.
- [docs/tensor-core.md](../docs/tensor-core.md): `mma.async`, TMEM (`acc.ld`/`acc.st`), `swizzle64`, and TMA descriptors.
- [docs/machine.md](../docs/machine.md): pipeline latencies, 2-bank / 3-cycle RF read window, issue loop, and SFU accuracy.
- [docs/profile.md](../docs/profile.md) and [profiles/nanosm-v0.json](../profiles/nanosm-v0.json): exact hardware sizes, queues, and cycle delays.
- [kernels/](../kernels/): hand-written pipelined examples (`kernels/pipeline_tma.qtx`, `kernels/fa32.qtx`).

## Task Layout

Each task lives under `bench/tasks/<id>/` with three files:

- `spec.md`: upstream pin, shape/layout/precision delta, exact `.param` contract, optimization headroom, calibrated tolerance, and test-case descriptions.
- `launch.mjs`: pure ES module with zero `node:*` imports (uses `bench/lib.mjs`). Exports `META`, default `launch(...)`, and `BROKEN_KERNELS`.
- `baseline.qtx`: plain, clean reference kernel with zero `qtxc` warnings and zero SMEM bank conflicts.

## Judging Rules

Every submission goes through the full verification pipeline in `bench/run.mjs`:

1. **Static checks:** verifies exact `.param` count, order, types, and names (`checkSignature`) and enforces opaque TMA descriptors (`checkOpaqueDescriptors`: `.param desc` names may appear only in their declaration and in the descriptor operand of `tma.load.*` / `tma.store.*`).
2. **Five deterministic seeded cases** on `profiles/nanosm-v0.json` with the runtime sanitizer enabled and a fresh `Machine` per case. Each case shifts GMEM buffer bases and inter-buffer gaps, poisons every output buffer with `0x7fbadbad` quiet NaN before launch, brackets every output with `512`-byte `0xA5` guard bands, and checks byte-exact read-only snapshots of every input buffer after halt.
3. **Latency-jittered verification:** re-runs case 0 under `jitter-fast` (`gmem.latency_dram_ticks=20`, `mma.result_latency_cycles=5`) and `jitter-slow` (`gmem.latency_dram_ticks=120`, `mma.result_latency_cycles=16`) to expose unsynchronized timing assumptions.
4. **Independent reference:** pass/fail is judged against an exact IEEE `float64` mathematical reference (from exact decoded `fp16` inputs for tensor-core tasks) using `|actual - expected| <= atol + rtol * |expected|` with `NaN`/`Inf` rejected. Tasks using the special-function unit (`ex2`/`rcp`) also report diagnostic `nanosm.ex2`/`nanosm.rcp` errors (`sfuMaxAbsErr`, `sfuMaxRelErr`).
5. **Seeds:** the 5 case seeds live in-repo in `launch.mjs` for reproducibility and local testing; for outside or leaderboard submissions, evaluation seeds would be held back.

## Baseline Rule

Every `baseline.qtx` already uses vector loads/stores (`ldg.v8` / `stg.v8`) and the hardware engines (TMA, Tensor Core, SFU) in the plain, serialized, bank-conflict-free way. Speedup over baseline comes from real architectural and algorithmic optimization: multi-warp pipelining, double-buffered TMA/MMA overlap, shared-memory reuse (sliding windows, weight residency, triangular sparsity), fused multi-warp epilogues, and TMEM/SMEM scheduling.

## Upstream Pin and Tasks

Pinned to `ScalingIntelligence/KernelBench@423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05).

| Task ID | Role | Upstream File | Port Shape & Dtypes | Baseline Cycles | Warps |
|---|---|---|---|---:|---:|
| `l1_7_matmul_small_k` | Scored | `level1/7_Matmul_with_small_K_dimension_.py` | `M=128, N=128, K=64` (`A/B` fp16, `C` fp32, `96 KiB`) | `43,685` | `1` |
| `l1_6_matmul_large_k` | Scored | `level1/6_Matmul_with_large_K_dimension_.py` | `M=128, N=128, K=1024` (`A/B` fp16, `C` fp32, `576 KiB`) | `442,199` | `1` |
| `l1_17_matmul_transposed_b` | Scored | `level1/17_Matmul_with_transposed_B.py` | `M=128, N=128, K=256`, `B` `[N, K]` (`A/B` fp16, `C` fp32, `192 KiB`) | `120,535` | `1` |
| `l1_14_matmul_upper_triangular` | Scored | `level1/14_Matmul_for_upper_triangular_matrices.py` | `N=128` upper-triangular (`A/B` fp16, `C` fp32, `128 KiB`) | `90,367` | `1` |
| `l1_97_scaled_dot_product_attention` | Scored | `level1/97_ScaledDotProductAttention.py` | `H=2, S_q=64, S_kv=256, D=128` (`Q/K/V` fp16, `O` fp32, `352 KiB`) | `279,765` | `2` |
| `l1_67_conv_1d` | Scored | `level1/67_conv_standard_1D.py` | `L_in=258 -> 256, C_in=64, C_out=128, K_w=3` (`X/W` fp16, `OUT` fp32, `~208 KiB`) | `189,233` | `1` |
| `l1_23_softmax` | Streaming control | `level1/23_Softmax.py` | `(64, 256)` dim=1 (`X/OUT` fp32, `128 KiB`) | `50,549` | `4` |
| `l2_76_gemm_add_relu` | Scored | `level2/76_Gemm_Add_ReLU.py` | `M=128, N=128, K=128`, `W` `[N, K]` (`X/W` fp16, `BIAS/Y` fp32, `~128.5 KiB`) | `74,419` | `1` |
| `l2_1_conv2d_relu_bias_add` | Scored | `level2/1_Conv2D_ReLU_BiasAdd.py` | `18x18 -> 16x16, C_in=32, C_out=128, K=3x3` (`X/W` fp16, `CONV_BIAS/BIAS/Y` fp32, `~221 KiB`) | `287,871` | `1` |
| `l2_56_matmul_sigmoid_sum` | Scored | `level2/56_Matmul_Sigmoid_Sum.py` | `M=128, K=128, N=256 -> (128, 1)` (`X/W` fp16, `BIAS/Y` fp32, `~97.5 KiB`) | `148,641` | `1` |
| `l3_43_mingpt_causal_attention` | Scored | `level3/43_MinGPTCausalAttention.py` | `B=1, T=64, C=128, H=2, D=64` causal block (`X/W` fp16, biases/`OUT` fp32, `~178 KiB`) | `156,921` | `1` |
