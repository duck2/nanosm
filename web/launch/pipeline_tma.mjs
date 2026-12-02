// Double-buffered vector add, C = A + B over 128 fp32, with a TMA producer warp
// and a SIMT consumer warp: the launch of kernels/pipeline_tma.qtx. The
// playground runs this file as launch.js, and web/launch/pipeline_tma.launch.mjs
// runs it under Node.
//
// A launch script is a module whose default export gets the nanosm module
// (web/nanosm.mjs), the kernel's qtx text and options; it sets up memory,
// runs, checks the answer and returns { passed, checks, launch, result }.
// Each check is { name, ok, value, detail }; the caller reads result (the
// run's Result) and closes it. The kernel's `.warps 2` gives the warp count.

const [A, B, C] = [0, 4096, 8192];
const ELEMENTS = 8 * 16;

// One descriptor per input tensor (a dense one-dimensional tile of 16
// elements); the stage's buffer and full barrier are the instruction's.
function tensor(nanosm, base) {
    return nanosm.tmaDesc({ base, dimensions: [ELEMENTS], tile: [16], layout: "dense" });
}

export default function pipelineTma(nanosm, kernel, { profile, name = "kernel.qtx", trace = false }) {
    // The kernel's signature is desc ADESC, desc BDESC, ptr C; its two warps and
    // its four barriers are declared in the qtx.
    const launch = new nanosm.Launch({
        kernel, profile, name, args: { ADESC: tensor(nanosm, A), BDESC: tensor(nanosm, B), C },
    });
    launch.gmem.f32(A, Array.from({ length: ELEMENTS }, (_, i) => i));
    launch.gmem.f32(B, Array.from({ length: ELEMENTS }, (_, i) => 2 * i));
    const result = launch.run({ trace });

    const actual = result.gmemF32(C, ELEMENTS);
    const right = actual.filter((value, i) => value === 3 * i).length;
    const wrong = actual.findIndex((value, i) => value !== 3 * i);
    const checks = [{
        name: "Outputs", ok: right === ELEMENTS, value: `${right} of ${ELEMENTS}`,
        detail: wrong < 0 ? null : `C[${wrong}] = ${actual[wrong]}, expected ${3 * wrong}`,
    }];
    return { passed: checks.every((check) => check.ok), checks, launch, result };
}
