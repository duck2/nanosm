// Double-buffered vector add with a TMA producer (two launch-authored
// one-dimensional descriptors) and a SIMT consumer. Checks C = A + B.
// kernels/pipeline_tma.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/pipeline_tma.launch.mjs [--trace PATH]
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import { Launch, load, tmaDesc } from "../nanosm.mjs";

const { values: args } = parseArgs({ options: { trace: { type: "string" } } });

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const A = 0;
const B = 4096;
const C = 8192;
const ELEMENTS = 8 * 16;

await load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

// One descriptor per input tensor (a dense one-dimensional tile of 16
// elements); the stage's buffer and full barrier are the instruction's.
function tensor(base) {
    return tmaDesc({ base, dimensions: [ELEMENTS], tile: [16], layout: "dense" });
}

// The kernel's signature is desc ADESC, desc BDESC, ptr C; its two warps and
// its four barriers are declared in the qtx.
const launch = new Launch({
    kernel: readFileSync(join(ROOT, "kernels", "pipeline_tma.qtx")),
    profile: readFileSync(join(ROOT, "profiles", "nanosm-v0.json")),
    name: "pipeline_tma.qtx",
    args: { ADESC: tensor(A), BDESC: tensor(B), C },
});
launch.gmem.f32(A, Array.from({ length: ELEMENTS }, (_, i) => i));
launch.gmem.f32(B, Array.from({ length: ELEMENTS }, (_, i) => 2 * i));

const result = launch.run({ trace: args.trace !== undefined });
try {
    if (args.trace !== undefined) {
        mkdirSync(dirname(args.trace), { recursive: true });
        writeFileSync(args.trace, result.traceJson);
    }
    const actual = result.gmemF32(C, ELEMENTS);
    if (actual.some((value, i) => value !== 3 * i)) throw new Error("tma pipeline output mismatch");
    console.log("tma pipeline ok");
    process.stdout.write(result.summary);
} finally {
    result.close();
}
