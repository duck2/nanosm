// FlashAttention on 32-row query tiles: 64 queries, 128 keys, width 64, six warps.
// kernels/fa32.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/fa32.launch.mjs [--case all|rising|stable]
// Optional trace: --case rising --trace fa32.perfetto.json
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).
//
// The launch itself (inputs, reference, descriptors, run, the checks) is fa32.mjs, the
// file the playground runs as launch.js; this runs it once per case, as the Python
// launch does, and prints what that prints.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import * as nanosm from "../nanosm.mjs";
import fa32, { general } from "./fa32.mjs";

const { values: args } = parseArgs({ options: { case: { type: "string", default: "all" }, trace: { type: "string" } } });
if (!["all", "rising", "stable"].includes(args.case)) {
    console.error("--case must be one of all, rising, stable");
    process.exit(2);
}
if (args.trace !== undefined && args.case === "all") {
    console.error("--trace requires --case rising or --case stable");
    process.exit(2);
}

const ROOT = fileURLToPath(new URL("../..", import.meta.url));

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

const kernel = readFileSync(join(ROOT, "kernels", "fa32.qtx"));
const profile = readFileSync(join(ROOT, "profiles", "nanosm-v0.json"));
for (const testCase of args.case === "all" ? ["rising", "stable"] : [args.case]) {
    const { checks, result, onlineError, attentionError, secondAlpha } = fa32(nanosm, kernel, {
        profile, name: "fa32.qtx", trace: args.trace !== undefined, testCase,
    });
    try {
        if (args.trace !== undefined) {
            mkdirSync(dirname(args.trace), { recursive: true });
            writeFileSync(args.trace, result.traceJson);
        }
        const failed = checks.find((check) => !check.ok);
        if (failed !== undefined) throw new Error(failed.detail);
        console.log(`FA32 ${testCase}: PASS, 4096 outputs, cycles=${result.cycle}, ` +
            `online_error=${general(onlineError, 3)}, attention_error=${general(attentionError, 3)}, ` +
            `second_alpha=[${general(Math.min(...secondAlpha), 5)},${general(Math.max(...secondAlpha), 5)}]`);
        process.stdout.write(result.summary);
    } finally {
        result.close();
    }
}
