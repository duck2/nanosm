# nanosm KernelBench

Cycle-accurate single-SMSP GPU kernel benchmark for `nanosm` (`profiles/nanosm-v0.json`), porting Level 1 tasks from KernelBench into `qtx`.

## Running

Judge one kernel against a task:

```bash
node bench/run.mjs --task <id> <kernel.qtx> [--summary] [--trace PATH] [--asm] [--json]
```

- `--summary`: print the case-0 machine counter summary after the verdict.
- `--trace PATH`: write the case-0 Perfetto timeline JSON to `PATH`.
- `--asm`: print the `qtxc` scheduled assembly for `<kernel.qtx>` and exit.
- `--json`: emit a single machine-readable JSON verdict record.

Run all reference baselines or the full harness self-test:

```bash
node bench/run.mjs --all-baselines [--json]
node bench/selftest.mjs
```

## Task Layout

Each task lives under `bench/tasks/<id>/` with three files:

- `spec.md`: upstream pin, shape/layout/precision delta, exact `.param` contract, calibrated tolerance, and test-case descriptions.
- `launch.mjs`: pure ES module with zero `node:*` imports (uses `bench/lib.mjs`), so the exact same harness runs unchanged in Node and the browser Playground. Exports `META`, default `launch(...)`, and `BROKEN_KERNELS`.
- `baseline.qtx`: plain, clean reference kernel with zero `qtxc` warnings and zero SMEM bank conflicts.

## Judging Rules

Every submission goes through the full verification pipeline in `bench/run.mjs`:

1. **Static checks:** verifies exact `.param` count, order, types, and names (`checkSignature`) and enforces opaque TMA descriptors (`checkOpaqueDescriptors`: `.param desc` names may appear only in their declaration and in the descriptor operand of `tma.load.*` / `tma.store.*`).
2. **Five deterministic seeded cases** on `profiles/nanosm-v0.json` with the runtime sanitizer enabled and a fresh `Machine` per case. Each case shifts GMEM buffer bases and inter-buffer gaps, poisons every output buffer with `0x7fbadbad` quiet NaN before launch, brackets every output with `512`-byte `0xA5` guard bands, and checks byte-exact read-only snapshots of every input buffer after halt.
3. **Latency-jittered verification:** re-runs case 0 under `jitter-fast` (`gmem.latency_dram_ticks=20`, `mma.result_latency_cycles=5`) and `jitter-slow` (`gmem.latency_dram_ticks=120`, `mma.result_latency_cycles=16`) to expose unsynchronized timing assumptions.
4. **Independent reference:** pass/fail is judged against an exact IEEE `float64` mathematical reference (from exact decoded `fp16` inputs for tensor-core tasks) using `|actual - expected| <= atol + rtol * |expected|` with `NaN`/`Inf` rejected. Tasks using the special-function unit (`ex2`/`rcp`) also report diagnostic `nanosm.ex2`/`nanosm.rcp` errors (`sfuMaxAbsErr`, `sfuMaxRelErr`).
5. **Seeds:** the 5 case seeds live in-repo in `launch.mjs` for reproducibility and local testing; for outside or leaderboard submissions, evaluation seeds would be held back.

## Baseline Rule

Every `baseline.qtx` already uses vector loads/stores (`ldg.v8` / `stg.v8`) and the hardware engines (TMA, Tensor Core, SFU) in the plain, serialized, bank-conflict-free way. Speedup over baseline comes from real architectural optimization: multi-warp pipelining, double-buffered TMA/MMA overlap, shared-memory reuse (e.g., sliding windows or weight residency), and TMEM/SMEM scheduling.

## Upstream Pin and Tasks

Pinned to `ScalingIntelligence/KernelBench@423217d9fda91e0c2d67e4a43bf62f96f6d104f1` (2026-03-05).

| Task ID | Role | Upstream File | Port Shape & Dtypes | Baseline Cycles | Warps |
|---|---|---|---|---:|---:|
| `l1_7_matmul_small_k` | Scored | `level1/7_Matmul_with_small_K_dimension_.py` | `M=128, N=128, K=64` (`A/B` fp16, `C` fp32, `96 KiB`) | `43,594` | `1` |
| `l1_6_matmul_large_k` | Scored | `level1/6_Matmul_with_large_K_dimension_.py` | `M=128, N=128, K=1024` (`A/B` fp16, `C` fp32, `576 KiB`) | `441,380` | `1` |
| `l1_97_scaled_dot_product_attention` | Scored | `level1/97_ScaledDotProductAttention.py` | `H=2, S_q=64, S_kv=256, D=128` (`Q/K/V` fp16, `O` fp32, `352 KiB`) | `272,852` | `2` |
| `l1_67_conv_1d` | Scored | `level1/67_conv_standard_1D.py` | `L_in=258 -> 256, C_in=64, C_out=128, K_w=3` (`X/W` fp16, `OUT` fp32, `~208 KiB`) | `189,036` | `1` |
| `l1_23_softmax` | Streaming control | `level1/23_Softmax.py` | `(64, 256)` dim=1 (`X/OUT` fp32, `128 KiB`) | `49,706` | `4` |
