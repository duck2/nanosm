// Tutorial 1, "QTX": the launch of web/tutorial/qtx.qtx on one warp. OUT is sixteen
// words, one a lane, and IN sixteen more. The playground runs this file as launch.js, and
// web/tutorial/check.mjs runs it under Node.
//
// The launch contract is web/launch/vadd.mjs's: { passed, checks, launch, result }, and
// here also `outputs`, the sixteen words of OUT as unsigned numbers, which the tutorial's
// steps (qtx.steps.mjs) read. The checks here hold for every step: each word of OUT was
// written, and nothing past its end was. What the words should be is the step's to say.

const [OUT, IN] = [0, 4096];
const LANES = 16;
const UNWRITTEN = 0xA5A5A5A5;   // OUT before the run: a word still holding it was not stored
const GUARD = 64;

export const input = Array.from({ length: LANES }, (_, i) => 1000 * (i + 1));

export default function qtx(nanosm, kernel, {
    profile, name = "kernel.qtx", warps = 1, trace = false, cycleLimit = 100_000,
}) {
    const launch = new nanosm.Launch({ kernel, profile, name, warps, args: { OUT, IN } });
    launch.gmem.u32(OUT, new Array(LANES).fill(UNWRITTEN));
    launch.gmem.write(OUT + 4 * LANES, new Uint8Array(GUARD).fill(0xA5));
    launch.gmem.u32(IN, input);
    const result = launch.run({ trace, cycleLimit });

    const outputs = Array.from(new Uint32Array(result.gmem(OUT, 4 * LANES).slice().buffer));
    const row = (first) => {
        const words = outputs.slice(first, first + 8);
        const missing = words.findIndex((word) => word === UNWRITTEN);
        return {
            name: `OUT[${first}..${first + 7}]`,
            ok: missing < 0,
            value: words.map((word) => (word === UNWRITTEN ? "-" : String(word))).join(" "),
            detail: missing < 0 ? null : `no lane stored OUT[${first + missing}]`,
        };
    };
    const guard = result.gmem(OUT + 4 * LANES, GUARD).every((byte) => byte === 0xA5);
    const checks = [
        row(0),
        row(8),
        { name: "Guard", ok: guard, value: guard ? "ok" : "written", detail: guard ? null : "a lane stored past the end of OUT" },
    ];
    return { passed: checks.every((check) => check.ok), checks, outputs, launch, result };
}
