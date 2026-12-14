// One-command CLI judge for nanosm KernelBench tasks.
//
// Usage:
//   node bench/run.mjs --task <id> <kernel.qtx> [--summary] [--trace PATH] [--asm] [--json]
//   node bench/run.mjs --all-baselines [--json]
//
// Runs static opaque-descriptor and .param signature checks, then executes all
// 5 seeded cases on profiles/nanosm-v0.json (with sanitizer enabled, 0xA5 guard
// bands, 0x7fbadbad NaN output poison, and read-only input snapshots), followed
// by case 0 on two latency-jittered profiles (jitter-fast and jitter-slow).
// All printed verdicts and error messages contain no semicolons.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import * as nanosm from "../web/nanosm.mjs";
import { checkOpaqueDescriptors, checkSignature, jitterProfile, plain } from "./lib.mjs";
import * as taskMatmulSmallK from "./tasks/l1_7_matmul_small_k/launch.mjs";
import * as taskMatmulLargeK from "./tasks/l1_6_matmul_large_k/launch.mjs";
import * as taskMatmulTransposedB from "./tasks/l1_17_matmul_transposed_b/launch.mjs";
import * as taskMatmulUpperTri from "./tasks/l1_14_matmul_upper_triangular/launch.mjs";
import * as taskSdpa from "./tasks/l1_97_scaled_dot_product_attention/launch.mjs";
import * as taskConv1d from "./tasks/l1_67_conv_1d/launch.mjs";
import * as taskSoftmax from "./tasks/l1_23_softmax/launch.mjs";
import * as taskGemmAddRelu from "./tasks/l2_76_gemm_add_relu/launch.mjs";
import * as taskConv2dReluBias from "./tasks/l2_1_conv2d_relu_bias_add/launch.mjs";
import * as taskMatmulSigmoidSum from "./tasks/l2_56_matmul_sigmoid_sum/launch.mjs";
import * as taskMinGptCausalAttn from "./tasks/l3_43_mingpt_causal_attention/launch.mjs";

export const BENCH_DIR = fileURLToPath(new URL(".", import.meta.url));
export const ROOT_DIR = fileURLToPath(new URL("..", import.meta.url));
export const DEFAULT_PROFILE_PATH = join(ROOT_DIR, "profiles", "nanosm-v0.json");
export const JITTER_MODES = ["jitter-fast", "jitter-slow"];

export const TASKS = {
    l1_7_matmul_small_k: {
        id: "l1_7_matmul_small_k",
        module: taskMatmulSmallK,
        baselinePath: join(BENCH_DIR, "tasks", "l1_7_matmul_small_k", "baseline.qtx"),
        baselineCycles: 43685,
    },
    l1_6_matmul_large_k: {
        id: "l1_6_matmul_large_k",
        module: taskMatmulLargeK,
        baselinePath: join(BENCH_DIR, "tasks", "l1_6_matmul_large_k", "baseline.qtx"),
        baselineCycles: 442199,
    },
    l1_17_matmul_transposed_b: {
        id: "l1_17_matmul_transposed_b",
        module: taskMatmulTransposedB,
        baselinePath: join(BENCH_DIR, "tasks", "l1_17_matmul_transposed_b", "baseline.qtx"),
        baselineCycles: 120535,
    },
    l1_14_matmul_upper_triangular: {
        id: "l1_14_matmul_upper_triangular",
        module: taskMatmulUpperTri,
        baselinePath: join(BENCH_DIR, "tasks", "l1_14_matmul_upper_triangular", "baseline.qtx"),
        baselineCycles: 90367,
    },
    l1_97_scaled_dot_product_attention: {
        id: "l1_97_scaled_dot_product_attention",
        module: taskSdpa,
        baselinePath: join(BENCH_DIR, "tasks", "l1_97_scaled_dot_product_attention", "baseline.qtx"),
        baselineCycles: 279765,
    },
    l1_67_conv_1d: {
        id: "l1_67_conv_1d",
        module: taskConv1d,
        baselinePath: join(BENCH_DIR, "tasks", "l1_67_conv_1d", "baseline.qtx"),
        baselineCycles: 189233,
    },
    l1_23_softmax: {
        id: "l1_23_softmax",
        module: taskSoftmax,
        baselinePath: join(BENCH_DIR, "tasks", "l1_23_softmax", "baseline.qtx"),
        baselineCycles: 50549,
    },
    l2_76_gemm_add_relu: {
        id: "l2_76_gemm_add_relu",
        module: taskGemmAddRelu,
        baselinePath: join(BENCH_DIR, "tasks", "l2_76_gemm_add_relu", "baseline.qtx"),
        baselineCycles: 74419,
    },
    l2_1_conv2d_relu_bias_add: {
        id: "l2_1_conv2d_relu_bias_add",
        module: taskConv2dReluBias,
        baselinePath: join(BENCH_DIR, "tasks", "l2_1_conv2d_relu_bias_add", "baseline.qtx"),
        baselineCycles: 287871,
    },
    l2_56_matmul_sigmoid_sum: {
        id: "l2_56_matmul_sigmoid_sum",
        module: taskMatmulSigmoidSum,
        baselinePath: join(BENCH_DIR, "tasks", "l2_56_matmul_sigmoid_sum", "baseline.qtx"),
        baselineCycles: 148641,
    },
    l3_43_mingpt_causal_attention: {
        id: "l3_43_mingpt_causal_attention",
        module: taskMinGptCausalAttn,
        baselinePath: join(BENCH_DIR, "tasks", "l3_43_mingpt_causal_attention", "baseline.qtx"),
        baselineCycles: 156921,
    },
};

// Replace semicolons with commas while preserving newlines (for multi-line summaries).
export function stripSemicolons(text) {
    return String(text).replace(/;/g, ",");
}

let wasmLoaded = false;
export async function loadNanosm() {
    if (wasmLoaded) return;
    const url = process.env.NANOSM_WASM
        ? pathToFileURL(resolve(process.env.NANOSM_WASM))
        : new URL("../build_wasm/nanosm_wasm.mjs", import.meta.url);
    await nanosm.load(url);
    wasmLoaded = true;
}

export function loadBaseProfile() {
    return readFileSync(DEFAULT_PROFILE_PATH, "utf8");
}

// Run a callback while suppressing raw console.warn output from nanosm.Launch
// (which can include semicolons from qtxc warning text); warnings are returned
// explicitly via info.warnings sanitized with plain().
function quietly(fn) {
    const origWarn = console.warn;
    console.warn = () => {};
    try {
        return fn();
    } finally {
        console.warn = origWarn;
    }
}

// Execute the full judging pipeline for one kernel submission.
export function judgeKernel({
    task,
    kernel,
    name = "kernel.qtx",
    trace = false,
    profileText = null,
}) {
    const entry = TASKS[task];
    if (!entry) {
        throw new Error(plain(`unknown task '${task}', available: ${Object.keys(TASKS).join(", ")}`));
    }
    const mod = entry.module;
    const meta = mod.META;
    const baseProfile = profileText ?? loadBaseProfile();
    const baselineCycles = entry.baselineCycles;

    const failResult = (failCheck, message, extra = {}) => ({
        pass: false,
        task,
        failCheck,
        cycles: null,
        caseCycles: extra.caseCycles ?? [],
        baselineCycles,
        ratio: null,
        warps: extra.warps ?? null,
        warnings: extra.warnings ?? [],
        maxAbsErr: extra.maxAbsErr ?? null,
        maxRelErr: extra.maxRelErr ?? null,
        sfuMaxAbsErr: extra.sfuMaxAbsErr ?? null,
        sfuMaxRelErr: extra.sfuMaxRelErr ?? null,
        jitter: extra.jitter ?? {},
        summary: extra.summary ?? null,
        traceJson: extra.traceJson ?? null,
        message: plain(message),
    });

    // 1. Static opaque descriptor check.
    const descCheck = checkOpaqueDescriptors(kernel, meta.descParams);
    if (!descCheck.ok) {
        return failResult(descCheck.name, `${descCheck.name}: ${descCheck.detail}`);
    }

    // 2. Compile / kernelInfo + exact .param signature check.
    let info;
    try {
        info = JSON.parse(nanosm.kernelInfo(baseProfile, kernel));
    } catch (error) {
        return failResult("Compile", `compile error: ${error.message}`);
    }
    const warnings = (info.warnings ?? []).map((w) => plain(w));
    const sigCheck = checkSignature(info, meta.params);
    if (!sigCheck.ok) {
        return failResult(sigCheck.name, `${sigCheck.name}: ${sigCheck.detail}`, { warnings });
    }

    // 3. Run all 5 deterministic seeded cases on canonical profile (fresh Machine per case).
    const caseCycles = [];
    let warps = null;
    let maxAbsErr = 0;
    let maxRelErr = 0;
    let sfuMaxAbsErr = null;
    let sfuMaxRelErr = null;
    let case0Summary = null;
    let case0Trace = null;

    for (let c = 0; c < meta.cases; c++) {
        let outcome;
        try {
            outcome = quietly(() => mod.default(nanosm, kernel, {
                profile: baseProfile,
                name,
                trace: trace && c === 0,
                caseIndex: c,
            }));
        } catch (error) {
            return failResult("Runtime", `case ${c}: ${error.message}`, {
                caseCycles,
                warps,
                warnings,
                summary: case0Summary,
                traceJson: case0Trace,
            });
        }
        try {
            warps = outcome.launch.warps;
            const cyc = Number(outcome.result.cycle);
            caseCycles.push(cyc);
            if (c === 0) {
                case0Summary = stripSemicolons(outcome.result.summary);
                case0Trace = trace ? outcome.result.traceJson : null;
            }
            if (outcome.metrics) {
                if (outcome.metrics.maxAbsErr > maxAbsErr) maxAbsErr = outcome.metrics.maxAbsErr;
                if (outcome.metrics.maxRelErr > maxRelErr) maxRelErr = outcome.metrics.maxRelErr;
                if (typeof outcome.metrics.sfuMaxAbsErr === "number") {
                    sfuMaxAbsErr = Math.max(sfuMaxAbsErr ?? 0, outcome.metrics.sfuMaxAbsErr);
                }
                if (typeof outcome.metrics.sfuMaxRelErr === "number") {
                    sfuMaxRelErr = Math.max(sfuMaxRelErr ?? 0, outcome.metrics.sfuMaxRelErr);
                }
            }
            const failed = outcome.checks.find((chk) => !chk.ok);
            if (failed) {
                return failResult(failed.name, `case ${c} ${failed.name}: ${failed.detail ?? failed.value}`, {
                    caseCycles,
                    warps,
                    warnings,
                    maxAbsErr,
                    maxRelErr,
                    sfuMaxAbsErr,
                    sfuMaxRelErr,
                    summary: case0Summary,
                    traceJson: case0Trace,
                });
            }
        } finally {
            outcome.result.close();
        }
    }

    // 4. Re-run case 0 under latency-jittered profiles to catch timing/synchronization races.
    const jitter = {};
    for (const mode of JITTER_MODES) {
        const jp = jitterProfile(baseProfile, mode);
        let outcome;
        try {
            outcome = quietly(() => mod.default(nanosm, kernel, {
                profile: jp,
                name,
                trace: false,
                caseIndex: 0,
            }));
        } catch (error) {
            jitter[mode] = { pass: false, cycles: null, message: plain(error.message) };
            return failResult("Runtime", `${mode}: ${error.message}`, {
                caseCycles,
                warps,
                warnings,
                maxAbsErr,
                maxRelErr,
                sfuMaxAbsErr,
                sfuMaxRelErr,
                jitter,
                summary: case0Summary,
                traceJson: case0Trace,
            });
        }
        try {
            const cyc = Number(outcome.result.cycle);
            const failed = outcome.checks.find((chk) => !chk.ok);
            if (failed) {
                const msg = plain(`${failed.name}: ${failed.detail ?? failed.value}`);
                jitter[mode] = { pass: false, cycles: cyc, message: msg };
                return failResult(failed.name, `${mode} ${msg}`, {
                    caseCycles,
                    warps,
                    warnings,
                    maxAbsErr,
                    maxRelErr,
                    sfuMaxAbsErr,
                    sfuMaxRelErr,
                    jitter,
                    summary: case0Summary,
                    traceJson: case0Trace,
                });
            }
            jitter[mode] = { pass: true, cycles: cyc };
        } finally {
            outcome.result.close();
        }
    }

    const meanCycles = Math.round(caseCycles.reduce((a, b) => a + b, 0) / caseCycles.length);
    const ratio = Number((baselineCycles / meanCycles).toFixed(6));

    return {
        pass: true,
        task,
        failCheck: null,
        cycles: meanCycles,
        caseCycles,
        baselineCycles,
        ratio,
        warps,
        warnings,
        maxAbsErr,
        maxRelErr,
        sfuMaxAbsErr,
        sfuMaxRelErr,
        jitter,
        summary: case0Summary,
        traceJson: case0Trace,
        message: "ok",
    };
}

export function formatVerdict(outcome) {
    if (!outcome.pass) {
        return plain(`FAIL ${outcome.task} ${outcome.message}`);
    }
    const allEqual = outcome.caseCycles.every((c) => c === outcome.caseCycles[0]);
    const perCase = allEqual ? "" : ` cases=[${outcome.caseCycles.join(",")}]`;
    const jitterOk = Object.values(outcome.jitter).filter((j) => j.pass).length;
    const jitterTotal = JITTER_MODES.length;
    const ratioStr = outcome.ratio.toFixed(3);
    return plain(
        `PASS ${outcome.task} cycles=${outcome.cycles} baseline=${outcome.baselineCycles} ` +
        `ratio=${ratioStr}x warps=${outcome.warps}${perCase} ` +
        `(${outcome.caseCycles.length}/${outcome.caseCycles.length} cases, ${jitterOk}/${jitterTotal} jitter)`
    );
}

function toJsonRecord(outcome, includeSummary) {
    const rec = {
        pass: outcome.pass,
        task: outcome.task,
        cycles: outcome.cycles,
        caseCycles: outcome.caseCycles,
        baselineCycles: outcome.baselineCycles,
        ratio: outcome.ratio,
        warps: outcome.warps,
        maxAbsErr: outcome.maxAbsErr,
        maxRelErr: outcome.maxRelErr,
        jitter: outcome.jitter,
        message: plain(outcome.message),
    };
    if (includeSummary && outcome.summary !== null) {
        rec.summary = stripSemicolons(outcome.summary);
    }
    return rec;
}

function padRight(str, width) {
    const s = String(str);
    return s.length >= width ? s : s + " ".repeat(width - s.length);
}

function padLeft(str, width) {
    const s = String(str);
    return s.length >= width ? s : " ".repeat(width - s.length) + s;
}

async function runAllBaselines({ asJson }) {
    const profileText = loadBaseProfile();
    const outcomes = [];
    let allPassed = true;
    for (const entry of Object.values(TASKS)) {
        const kernel = readFileSync(entry.baselinePath, "utf8");
        const outcome = judgeKernel({
            task: entry.id,
            kernel,
            name: basename(entry.baselinePath),
            profileText,
        });
        outcomes.push(outcome);
        if (!outcome.pass) allPassed = false;
    }

    if (asJson) {
        console.log(JSON.stringify({
            pass: allPassed,
            baselines: outcomes.map((o) => toJsonRecord(o, false)),
        }));
    } else {
        const header = [
            padRight("TASK", 36),
            padRight("STATUS", 6),
            padLeft("CYCLES", 9),
            padLeft("WARPS", 6),
            padLeft("J-FAST", 9),
            padLeft("J-SLOW", 9),
            padLeft("MAX_ABS", 11),
            padLeft("MAX_REL", 11),
        ].join("  ");
        console.log(header);
        console.log("-".repeat(header.length));
        for (const o of outcomes) {
            const jFast = o.jitter["jitter-fast"]?.cycles ?? "-";
            const jSlow = o.jitter["jitter-slow"]?.cycles ?? "-";
            const absStr = o.maxAbsErr !== null ? o.maxAbsErr.toExponential(2) : "-";
            const relStr = o.maxRelErr !== null ? o.maxRelErr.toExponential(2) : "-";
            const line = [
                padRight(o.task, 36),
                padRight(o.pass ? "PASS" : "FAIL", 6),
                padLeft(o.cycles ?? "-", 9),
                padLeft(o.warps ?? "-", 6),
                padLeft(jFast, 9),
                padLeft(jSlow, 9),
                padLeft(absStr, 11),
                padLeft(relStr, 11),
            ].join("  ");
            console.log(line);
            if (!o.pass) console.log(`  reason: ${plain(o.message)}`);
        }
    }
    process.exitCode = allPassed ? 0 : 1;
}

async function main() {
    let parsed;
    try {
        parsed = parseArgs({
            allowPositionals: true,
            options: {
                task: { type: "string" },
                kernel: { type: "string" },
                "all-baselines": { type: "boolean", default: false },
                summary: { type: "boolean", default: false },
                trace: { type: "string" },
                asm: { type: "boolean", default: false },
                json: { type: "boolean", default: false },
            },
        });
    } catch (error) {
        console.error(plain(error.message));
        process.exit(2);
    }

    const { values: args, positionals } = parsed;
    const taskIds = Object.keys(TASKS).join("|");
    const usage = `usage: node bench/run.mjs --task ${taskIds} <kernel.qtx> [--summary] [--trace PATH] [--asm] [--json] or --all-baselines`;

    await loadNanosm();

    if (args["all-baselines"]) {
        await runAllBaselines({ asJson: args.json });
        return;
    }

    const kernelPath = args.kernel ?? positionals[0];
    if (!args.task || !(args.task in TASKS) || !kernelPath) {
        console.error(plain(usage));
        process.exit(2);
    }

    const profileText = loadBaseProfile();
    let kernelText;
    try {
        kernelText = readFileSync(kernelPath, "utf8");
    } catch (error) {
        console.log(plain(`FAIL ${args.task} cannot read kernel: ${error.message}`));
        process.exit(1);
    }

    if (args.asm) {
        try {
            process.stdout.write(nanosm.qtxAsm(profileText, kernelText));
        } catch (error) {
            console.log(plain(`FAIL ${args.task} compile error: ${error.message}`));
            process.exitCode = 1;
        }
        return;
    }

    const outcome = judgeKernel({
        task: args.task,
        kernel: kernelText,
        name: basename(kernelPath),
        trace: args.trace !== undefined,
        profileText,
    });

    if (args.trace !== undefined && outcome.traceJson !== null) {
        const outPath = resolve(args.trace);
        mkdirSync(dirname(outPath), { recursive: true });
        writeFileSync(outPath, outcome.traceJson);
    }

    if (args.json) {
        console.log(JSON.stringify(toJsonRecord(outcome, args.summary)));
    } else {
        console.log(formatVerdict(outcome));
        if (args.summary && outcome.summary !== null) {
            process.stdout.write(outcome.summary);
        }
    }

    process.exitCode = outcome.pass ? 0 : 1;
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
    await main();
}
