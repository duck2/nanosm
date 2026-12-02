// C = A x B on the tensor core: A 32 x 16 fp16, B 16 x 64 fp16, C 32 x 64 fp32.
// docs/examples/tensor-core/matmul.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/matmul.launch.mjs [--trace PATH]
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).
//
// The launch itself (inputs, descriptor, run, the output check) is matmul.mjs,
// the file the playground runs as launch.js.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import * as nanosm from "../nanosm.mjs";
import matmul from "./matmul.mjs";

const { values: args } = parseArgs({ options: { trace: { type: "string" } } });

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const HERE = join(ROOT, "docs", "examples", "tensor-core");

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

const { checks, result } = matmul(nanosm, readFileSync(join(HERE, "matmul.qtx")), {
    profile: readFileSync(join(ROOT, "profiles", "nanosm-v0.json")),
    name: "matmul.qtx",
    trace: args.trace !== undefined,
});
try {
    if (args.trace !== undefined) {
        mkdirSync(dirname(args.trace), { recursive: true });
        writeFileSync(args.trace, result.traceJson);
    }
    const failed = checks.find((check) => !check.ok);
    if (failed !== undefined) throw new Error(failed.detail);
    console.log(`matmul ok in ${result.cycle} cycles`);
    process.stdout.write(result.summary);
} finally {
    result.close();
}
