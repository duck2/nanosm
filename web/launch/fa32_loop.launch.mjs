// FlashAttention over 64 queries and 64 * BLOCKS keys on two 32-row query tiles, six warps.
// kernels/fa32_loop.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/fa32_loop.launch.mjs
// Options: --blocks N (default 16: 1,024 keys), --case rising|stable|both (default rising),
//          --trace PATH (one case only).
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).
//
// The launch itself (inputs, reference, descriptors, run, the checks) is fa32_loop.mjs, the
// file the playground runs as launch.js; this runs it once per case, as the Python launch
// does, and prints what that prints.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import * as nanosm from "../nanosm.mjs";
import { general } from "./fa32.mjs";
import fa32Loop, { BLOCKS } from "./fa32_loop.mjs";

const { values: args } = parseArgs({
    options: {
        blocks: { type: "string", default: String(BLOCKS) },
        case: { type: "string", default: "rising" },
        trace: { type: "string" },
    },
});
const blocks = Number(args.blocks);
if (!Number.isInteger(blocks) || blocks < 2) {
    console.error("--blocks must be a whole number, 2 or more");
    process.exit(2);
}
if (!["rising", "stable", "both"].includes(args.case)) {
    console.error("--case must be one of rising, stable, both");
    process.exit(2);
}
if (args.trace !== undefined && args.case === "both") {
    console.error("--trace requires a single --case (rising or stable)");
    process.exit(2);
}

const ROOT = fileURLToPath(new URL("../..", import.meta.url));

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

const kernel = readFileSync(join(ROOT, "kernels", "fa32_loop.qtx"));
const profile = readFileSync(join(ROOT, "profiles", "nanosm-v0.json"));
for (const testCase of args.case === "both" ? ["rising", "stable"] : [args.case]) {
    const { checks, result, onlineError, attentionError, alphaRange } = fa32Loop(nanosm, kernel, {
        profile, name: "fa32_loop.qtx", trace: args.trace !== undefined, testCase, blocks,
    });
    try {
        if (args.trace !== undefined) {
            mkdirSync(dirname(args.trace), { recursive: true });
            writeFileSync(args.trace, result.traceJson);
        }
        const failed = checks.find((check) => !check.ok);
        if (failed !== undefined) throw new Error(failed.detail);
        console.log(`FA32_LOOP (blocks=${blocks}, keys=${blocks * 64}) ${testCase}: PASS, 4096 outputs, ` +
            `cycles=${result.cycle}, attention_error=${general(attentionError, 3)}, ` +
            `online_error=${general(onlineError, 3)}, alpha=[${general(alphaRange[0], 5)},${general(alphaRange[1], 5)}]`);
        process.stdout.write(result.summary);
    } finally {
        result.close();
    }
}
