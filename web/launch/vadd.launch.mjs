// Vector add C = A + B over 32 KiB per vector (8192 fp32), four warps, ldg.v8/stg.v8:
// kernels/vadd.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/vadd.launch.mjs
// Options: --profile PATH, --trace PATH (Perfetto output), --warps N (default 4).
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).
//
// Checks every output bit-exactly against an fp32 reference, checks the guard
// bytes after C, pins the algorithmic traffic counters (3 x 32 KiB, zero waste),
// and reports achieved bytes per core cycle against the declared bus.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import { Launch, launchCopyCounters, load } from "../nanosm.mjs";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const [A, B, C] = [0, 32768, 65536];
const N = 8192;
const WARPS = 4;
const GUARD = 512;

// Coprime periods (29, 31) and inexact fractions: an element landing in the
// wrong lane, register or block cannot be hidden by a repeating pattern.
const INPUT_A = Array.from({ length: N }, (_, i) => Math.fround((((i * 13) % 29) - 14) / 7));
const INPUT_B = Array.from({ length: N }, (_, i) => Math.fround((((i * 17) % 31) - 15) / 3));

// Python's "{:g}" for the magnitudes a bus width has: six significant digits,
// no trailing zeros.
function general(value) {
    return String(Number(value.toPrecision(6)));
}

function f32Bits(values) {
    return new Uint32Array(Float32Array.from(values).buffer);
}

function main() {
    const { values: args } = parseArgs({
        options: {
            profile: { type: "string", default: join(ROOT, "profiles", "nanosm-v0.json") },
            trace: { type: "string" },
            warps: { type: "string", default: String(WARPS) },
        },
    });
    const warps = Number(args.warps);
    if (![1, 2, 4, 8, 16].includes(warps)) throw new RangeError("--warps must be one of 1, 2, 4, 8, 16");

    const profileText = readFileSync(args.profile);
    const launch = new Launch({
        kernel: readFileSync(join(ROOT, "kernels", "vadd.qtx")), profile: profileText, name: "vadd.qtx",
        warps, args: { A, B, C },
    });
    launch.gmem.f32(A, INPUT_A);
    launch.gmem.f32(B, INPUT_B);
    launch.gmem.write(C + 4 * N, new Uint8Array(GUARD).fill(0xA5));

    const result = launch.run({ trace: args.trace !== undefined, maxTraceEvents: 1_000_000, cycleLimit: 1_000_000 });
    try {
        if (args.trace !== undefined) {
            mkdirSync(dirname(args.trace), { recursive: true });
            writeFileSync(args.trace, result.traceJson);
        }
        // fp32 add of two floats is exact in double, so one f32 rounding of the
        // double sum is the correctly rounded fp32 sum.
        const expected = INPUT_A.map((a, i) => Math.fround(a + INPUT_B[i]));
        const actual = result.gmemF32(C, N);
        const [gotBits, wantBits] = [f32Bits(actual), f32Bits(expected)];
        for (let index = 0; index < N; index++) {
            if (gotBits[index] !== wantBits[index]) {
                throw new Error(`C[${index}] = ${actual[index]}, expected ${expected[index]}`);
            }
        }
        if (!result.gmem(C + 4 * N, GUARD).every((byte) => byte === 0xA5)) {
            throw new Error("vadd wrote past the end of C");
        }

        const traffic = 3 * 4 * N; // A and B read, C written: 98,304 bytes
        const sectors = traffic / 32;
        // Algorithmic counts, not a pinned performance result: 64 blocks x
        // (2 ldg.v8 + 1 stg.v8), each command exactly 16 whole sectors.
        let expectedCounters = {
            lsu: {
                vector_ld: 128, vector_st: 64, scalar_ld: 0, scalar_st: 0, uni: 0, sectors, bytes: traffic,
                useful_bytes: traffic,
            },
            gmem: { commands: 192, sectors, beats: 4 * sectors, bytes: traffic },
            tma: { commands: 0 },
        };
        // And the launch copy's part: the three pointers (24 bytes) come from
        // global memory as one TMA load, one sector.
        expectedCounters = launchCopyCounters(expectedCounters, launch.copiedBytes,
            { blockAddress: launch.blockAddress });
        const summary = result.summary;
        for (const [engine, wanted] of Object.entries(expectedCounters)) {
            const line = summary.split("\n").find((text) => text.startsWith(engine + ":"));
            const values = Object.fromEntries(Array.from(line.matchAll(/(\w+)=(\d+)/g), ([, key, value]) => [key, Number(value)]));
            for (const [key, value] of Object.entries(wanted)) {
                if (values[key] !== value) throw new Error(`${engine}.${key}: ${values[key]} != ${value}`);
            }
        }

        const profile = JSON.parse(new TextDecoder().decode(profileText));
        const gmem = profile.gmem;
        const bus = gmem.bus_bytes_per_dram_tick * gmem.dram_clock_hz / profile.core.clock_hz;
        const achieved = traffic / result.cycle;
        console.log(`vadd ok: ${N} outputs bit-exact, ${traffic} bytes in ${result.cycle} cycles = ` +
            `${achieved.toFixed(3)} B/cycle of a declared ${general(bus)} B/cycle bus ` +
            `(${(100 * achieved / bus).toFixed(1)}%; warps=${warps}, ` +
            `active_commands=${profile.lsu.active_commands})`);
        process.stdout.write(summary);
    } finally {
        result.close();
    }
}

await load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));
main();
