// Double-buffered vector add with a TMA producer (two launch-authored
// one-dimensional descriptors) and a SIMT consumer. Checks C = A + B.
// kernels/pipeline_tma.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/pipeline_tma.launch.mjs [--trace PATH]
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).
//
// The launch itself (descriptors, memory, run, the output check) is
// pipeline_tma.mjs, the file the playground runs as launch.js.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import * as nanosm from "../nanosm.mjs";
import pipelineTma from "./pipeline_tma.mjs";

const { values: args } = parseArgs({ options: { trace: { type: "string" } } });

const ROOT = fileURLToPath(new URL("../..", import.meta.url));

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

const { passed, result } = pipelineTma(nanosm, readFileSync(join(ROOT, "kernels", "pipeline_tma.qtx")), {
    profile: readFileSync(join(ROOT, "profiles", "nanosm-v0.json")),
    name: "pipeline_tma.qtx",
    trace: args.trace !== undefined,
});
try {
    if (args.trace !== undefined) {
        mkdirSync(dirname(args.trace), { recursive: true });
        writeFileSync(args.trace, result.traceJson);
    }
    if (!passed) throw new Error("tma pipeline output mismatch");
    console.log("tma pipeline ok");
    process.stdout.write(result.summary);
} finally {
    result.close();
}
