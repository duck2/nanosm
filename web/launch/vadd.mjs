// Vector add, C = A + B over 8192 fp32 (32 KiB per vector): the launch of
// kernels/vadd.qtx. The playground runs this file as launch.js, and
// web/launch/vadd.launch.mjs runs it under Node.
//
// A launch script is a module whose default export gets the nanosm module
// (web/nanosm.mjs), the kernel's qtx text and options; it sets up memory,
// runs, checks the answer and returns { passed, checks, launch, result }.
// Each check is { name, ok, value, detail }; the caller reads result (the
// run's Result) and closes it. With no `warps` the kernel's own `.warps` line
// gives the count.

const [A, B, C] = [0, 32768, 65536];
const N = 8192;
const GUARD = 512;

// Coprime periods (29, 31) and inexact fractions: an element landing in the
// wrong lane, register or block cannot be hidden by a repeating pattern.
const inputA = Array.from({ length: N }, (_, i) => Math.fround((((i * 13) % 29) - 14) / 7));
const inputB = Array.from({ length: N }, (_, i) => Math.fround((((i * 17) % 31) - 15) / 3));

export default function vadd(nanosm, kernel, {
    profile, name = "kernel.qtx", warps = null, trace = false, cycleLimit = 100_000,
}) {
    const launch = new nanosm.Launch({ kernel, profile, name, warps, args: { A, B, C } });
    launch.gmem.f32(A, inputA);
    launch.gmem.f32(B, inputB);
    launch.gmem.write(C + 4 * N, new Uint8Array(GUARD).fill(0xA5));
    const result = launch.run({ trace, maxTraceEvents: 1_000_000, cycleLimit });

    // fp32 add of two floats is exact in double, so one f32 rounding of the
    // double sum is the correctly rounded fp32 sum.
    const expected = Float32Array.from(inputA, (a, i) => a + inputB[i]);
    const actual = new Float32Array(result.gmem(C, 4 * N).buffer);
    const [gotBits, wantBits] = [new Uint32Array(actual.buffer), new Uint32Array(expected.buffer)];
    let right = 0;
    let wrong = null;
    for (let i = 0; i < N; i++) {
        if (gotBits[i] === wantBits[i]) right++;
        else wrong ??= `C[${i}] = ${actual[i]}, expected ${expected[i]}`;
    }
    const guard = result.gmem(C + 4 * N, GUARD).every((byte) => byte === 0xA5);

    const checks = [
        { name: "Outputs", ok: right === N, value: `${right.toLocaleString("en-US")} of ${N.toLocaleString("en-US")}`, detail: wrong },
        { name: "Guard", ok: guard, value: guard ? "ok" : "written", detail: guard ? null : "vadd wrote past the end of C" },
    ];
    return { passed: checks.every((check) => check.ok), checks, launch, result };
}
