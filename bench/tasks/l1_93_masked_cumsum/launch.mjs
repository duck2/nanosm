// KernelBench L1/93: masked_cumsum (torch.cumsum(x * mask, dim=1))
// Pure ES module (no node:* imports): runs in both Node and browser Playground.

import {
    allocLayout,
    bytesToF32,
    checkFloatArray,
    checkSignature,
    createRng,
    f32ToBytes,
    fillMaskU32,
    fillSignedF32,
    fillUniformF32,
    u32ToBytes,
} from "../../lib.mjs";

export const ROWS = 64;
export const COLS = 256;
const COUNT = ROWS * COLS;
const BYTES = COUNT * 4;

export const META = {
    id: "l1_93_masked_cumsum",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/93_masked_cumsum.py",
    upstreamShape: "(32768, 32768) fp32 + bool, dim=1",
    portShape: "(64, 256) fp32 + u32 mask, dim=1 (192 KiB)",
    cases: 5,
    cycleLimit: 1_000_000,
    params: [
        ["ptr", "X"],
        ["ptr", "MASK"],
        ["ptr", "OUT"],
    ],
    descParams: [],
    tolerance: { atol: 5e-4, rtol: 2e-4 },
};

function makeCase(caseIndex) {
    const rng = createRng(93001 + caseIndex * 1009);
    let x;
    let mask;

    if (caseIndex === 0) {
        // Upstream distribution: uniform [0, 1], ~50% random mask.
        x = fillUniformF32(rng, COUNT, 0, 1);
        mask = fillMaskU32(rng, COUNT, 0.5);
    } else if (caseIndex === 1) {
        // Signed [-2, 2], ~50% mask.
        x = fillSignedF32(rng, COUNT, 2);
        mask = fillMaskU32(rng, COUNT, 0.5);
    } else if (caseIndex === 2) {
        // Sparse mask (~10% ones) with boundary single-1 rows at col=0 and col=255.
        x = fillSignedF32(rng, COUNT, 4);
        mask = fillMaskU32(rng, COUNT, 0.1);
        // Row 0: single 1 at the very last column (col=255).
        for (let c = 0; c < COLS; c++) mask[c] = 0;
        mask[COLS - 1] = 1;
        x[COLS - 1] = Math.fround(3.75);
        // Row 1: single 1 at col=0.
        for (let c = 0; c < COLS; c++) mask[COLS + c] = 0;
        mask[COLS] = 1;
        x[COLS] = Math.fround(-2.5);
        // Row 63: ones only at col=0 and col=255.
        const rLast = (ROWS - 1) * COLS;
        for (let c = 0; c < COLS; c++) mask[rLast + c] = 0;
        mask[rLast] = 1;
        mask[rLast + COLS - 1] = 1;
        x[rLast] = Math.fround(1.25);
        x[rLast + COLS - 1] = Math.fround(2.75);
    } else if (caseIndex === 3) {
        // Edge rows + large signed values [-50, 50].
        x = fillSignedF32(rng, COUNT, 50);
        mask = fillMaskU32(rng, COUNT, 0.5);
        // Row 0: all-zeros mask.
        for (let c = 0; c < COLS; c++) mask[c] = 0;
        // Row 1: all-ones mask.
        for (let c = 0; c < COLS; c++) mask[COLS + c] = 1;
        // Row 2: alternating 0, 1, 0, 1.
        for (let c = 0; c < COLS; c++) mask[2 * COLS + c] = c & 1;
        // Row 3: alternating 1, 0, 1, 0.
        for (let c = 0; c < COLS; c++) mask[3 * COLS + c] = (c + 1) & 1;
    } else {
        // Case 4: mixed magnitudes (1e-2 to 10.0) across rows with shifted bases.
        x = new Float32Array(COUNT);
        mask = fillMaskU32(rng, COUNT, 0.5);
        for (let r = 0; r < ROWS; r++) {
            const scale = r % 4 === 0 ? 0.01 : r % 4 === 1 ? 0.25 : r % 4 === 2 ? 2.0 : 10.0;
            for (let c = 0; c < COLS; c++) {
                x[r * COLS + c] = Math.fround(rng.signed(scale));
            }
        }
    }

    // Exact FP64 cumulative sum along dim=1.
    const expected = new Float64Array(COUNT);
    for (let r = 0; r < ROWS; r++) {
        let acc = 0.0;
        const base = r * COLS;
        for (let c = 0; c < COLS; c++) {
            if (mask[base + c] !== 0) acc += x[base + c];
            expected[base + c] = acc;
        }
    }

    return { x, mask, expected };
}

export default function launch(nanosm, kernel, {
    profile,
    name = "kernel.qtx",
    warps = null,
    trace = false,
    caseIndex = 0,
    cycleLimit = META.cycleLimit,
} = {}) {
    const data = makeCase(caseIndex);
    const layout = allocLayout(caseIndex, [
        { name: "X", role: "input", bytes: BYTES },
        { name: "MASK", role: "input", bytes: BYTES },
        { name: "OUT", role: "output", bytes: BYTES },
    ]);

    const launchObj = new nanosm.Launch({
        kernel,
        profile,
        name,
        warps,
        args: {
            X: layout.addr("X"),
            MASK: layout.addr("MASK"),
            OUT: layout.addr("OUT"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    layout.writeAll(launchObj, {
        X: f32ToBytes(data.x),
        MASK: u32ToBytes(data.mask),
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("OUT"), BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [ROWS, COLS],
    });
    const guardCheck = layout.checkGuards(result);
    const inputCheck = layout.checkInputsIntact(result);

    const checks = [sigCheck, cmp.check, guardCheck, inputCheck];
    return {
        passed: checks.every((c) => c.ok),
        checks,
        launch: launchObj,
        result,
        metrics: { maxAbsErr: cmp.maxAbsErr, maxRelErr: cmp.maxRelErr },
    };
}

// Baseline source copy used to derive deliberately broken self-test kernels
// without filesystem access so this module stays browser-compatible.
const BASELINE_TEMPLATE = `.warps 4
.param ptr X
.param ptr MASK
.param ptr OUT
.equ ROWS,       64
.equ COLS,       256
.equ TILE_BYTES, 64
.equ ROW_STRIDE, 4096
.shmem SCAN[4], bytes=192
        usread %warp, WARP_ID
        sread  %lane, LANE_ID
        setp.ge.u32 p1, %lane, 1
        setp.ge.u32 p2, %lane, 2
        setp.ge.u32 p3, %lane, 4
        setp.ge.u32 p4, %lane, 8
        ushli  %w128, %warp, 7
        ushli  %w64, %warp, 6
        uadd   %wbase, %w128, %w64
        uaddi  %wbase, %wbase, SCAN
        uaddi  %wlast, %wbase, 92
        shli   %lane4, %lane, 2
        ur2r   %wbase_v, %wbase
        add    %base_l, %wbase_v, %lane4
        addi   %slot_a, %base_l, 32
        addi   %slot_b, %base_l, 128
        ld.param.u32 %x_row, [X]
        ld.param.u32 %m_row, [MASK]
        ld.param.u32 %o_row, [OUT]
        ushli  %row_off_u, %warp, 10
        ur2r   %row_off, %row_off_u
        add    %init_off, %row_off, %lane4
        add    %x_row, %x_row, %init_off
        add    %m_row, %m_row, %init_off
        add    %o_row, %o_row, %init_off
        umov   %row, %warp
        mov    %nbr, 0
ROW_LOOP:
        mov    %carry, 0
        addi   %xp, %x_row, 0
        addi   %mp, %m_row, 0
        addi   %op, %o_row, 0
        umov   %col, 0
COL_LOOP:
        ldg    %val, [%xp]
        ldg    %msk, [%mp]
        setp.eq.u32 p0, %msk, 0
@p0     mov    %val, 0
        sts    [%slot_a], %val
@p1     lds    %nbr, [%slot_a - 4]
@p1     fadd   %val, %val, %nbr
        sts    [%slot_b], %val
@p2     lds    %nbr, [%slot_b - 8]
@p2     fadd   %val, %val, %nbr
        sts    [%slot_a], %val
@p3     lds    %nbr, [%slot_a - 16]
@p3     fadd   %val, %val, %nbr
        sts    [%slot_b], %val
@p4     lds    %nbr, [%slot_b - 32]
@p4     fadd   %val, %val, %nbr
        sts    [%slot_a], %val
        fadd   %outv, %val, %carry
        stg    [%op], %outv
        lds.uni %tot, [%wlast]
        fadd   %carry, %carry, %tot
        addi   %xp, %xp, TILE_BYTES
        addi   %mp, %mp, TILE_BYTES
        addi   %op, %op, TILE_BYTES
        uaddi  %col, %col, 16
        usetp.lt.u32 p0, %col, COLS
@p0     bra.uni COL_LOOP
        addi   %x_row, %x_row, ROW_STRIDE
        addi   %m_row, %m_row, ROW_STRIDE
        addi   %o_row, %o_row, ROW_STRIDE
        uaddi  %row, %row, 4
        usetp.lt.u32 p0, %row, ROWS
@p0     bra.uni ROW_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "ignore_mask",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        setp.eq.u32 p0, %msk, 0\n@p0     mov    %val, 0",
            "        ; mask ignored"
        ),
    },
    {
        name: "drop_tail",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p0, %col, COLS",
            "usetp.lt.u32 p0, %col, 240"
        ),
    },
    {
        name: "guard_overwrite",
        expectFail: "Guard",
        kernel: BASELINE_TEMPLATE.replace(
            "        halt",
            "        usetp.eq.u32 p0, %warp, 0\n" +
            "@!p0    bra.uni SKIP_GUARD_BUG\n" +
            "        setp.eq.u32 p0, %lane, 0\n" +
            "        ld.param.u32 %bad_out, [OUT]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_out + 65536], %bad_val\n" +
            "SKIP_GUARD_BUG:\n" +
            "        halt"
        ),
    },
    {
        name: "mutate_input",
        expectFail: "Inputs intact",
        kernel: BASELINE_TEMPLATE.replace(
            "        halt",
            "        usetp.eq.u32 p0, %warp, 0\n" +
            "@!p0    bra.uni SKIP_IN_BUG\n" +
            "        setp.eq.u32 p0, %lane, 0\n" +
            "        ld.param.u32 %bad_in, [X]\n" +
            "        mov    %bad_val, 0x3f800000\n" +
            "@p0     stg    [%bad_in], %bad_val\n" +
            "SKIP_IN_BUG:\n" +
            "        halt"
        ),
    },
];
