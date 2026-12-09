// KernelBench L1/23: Softmax (torch.softmax(x, dim=1))
// Pure ES module (no node:* imports): runs in both Node and browser Playground.

import {
    allocLayout,
    bytesToF32,
    checkFloatArray,
    checkSignature,
    createRng,
    f32ToBytes,
    fillNormalF32,
    fillSignedF32,
    fillUniformF32,
} from "../../lib.mjs";

export const ROWS = 64;
export const COLS = 256;
const COUNT = ROWS * COLS;
const BYTES = COUNT * 4;

export const META = {
    id: "l1_23_softmax",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/23_Softmax.py",
    upstreamShape: "(4096, 393216) fp32, dim=1",
    portShape: "(64, 256) fp32, dim=1 (128 KiB)",
    cases: 5,
    cycleLimit: 500_000,
    params: [
        ["ptr", "X"],
        ["ptr", "OUT"],
    ],
    descParams: [],
    tolerance: { atol: 1e-5, rtol: 1e-5 },
};

function makeCase(caseIndex) {
    const rng = createRng(23001 + caseIndex * 1009);
    let x;

    if (caseIndex === 0) {
        // Upstream distribution: uniform [0, 1].
        x = fillUniformF32(rng, COUNT, 0, 1);
    } else if (caseIndex === 1) {
        // Standard normal-like values clipped to [-4, 4].
        x = fillNormalF32(rng, COUNT, 0, 1.5, 4.0);
    } else if (caseIndex === 2) {
        // Large positive shifts: rows 0..31 in [46, 54] (+50) and rows 32..63 in [96, 104] (+100).
        // exp(100) exceeds FLT_MAX (~exp(88.72)), so skipping max-subtraction overflows to Inf/NaN.
        x = new Float32Array(COUNT);
        for (let r = 0; r < ROWS; r++) {
            const shift = r < 32 ? 50.0 : 100.0;
            for (let c = 0; c < COLS; c++) {
                x[r * COLS + c] = Math.fround(shift + rng.signed(4.0));
            }
        }
    } else if (caseIndex === 3) {
        // Large negative shifts (-50 on rows 0..31, -100 on rows 32..63) + one sharp +10 spike.
        x = new Float32Array(COUNT);
        for (let r = 0; r < ROWS; r++) {
            const shift = r < 32 ? -50.0 : -100.0;
            const spikeCol = (r * 37 + 13) % COLS;
            for (let c = 0; c < COLS; c++) {
                x[r * COLS + c] = Math.fround(shift + rng.signed(4.0));
            }
            x[r * COLS + spikeCol] = Math.fround(shift + 10.0);
        }
    } else {
        // Case 4: edge rows (all-equal, all-zero, alternating spikes, last-col spike) + wide [-20, 20].
        x = fillSignedF32(rng, COUNT, 20.0);
        // Row 0: all equal (exact 1/256 everywhere).
        for (let c = 0; c < COLS; c++) x[c] = Math.fround(3.5);
        // Row 1: all zeros.
        for (let c = 0; c < COLS; c++) x[COLS + c] = 0.0;
        // Row 2: alternating 0.0 and 10.0.
        for (let c = 0; c < COLS; c++) x[2 * COLS + c] = (c & 1) ? 10.0 : 0.0;
        // Row 3: single dominant spike at col=255.
        for (let c = 0; c < COLS; c++) x[3 * COLS + c] = 0.0;
        x[3 * COLS + COLS - 1] = 20.0;
    }

    // Exact FP64 stable softmax along dim=1.
    const expected = new Float64Array(COUNT);
    for (let r = 0; r < ROWS; r++) {
        const base = r * COLS;
        let rowMax = -Infinity;
        for (let c = 0; c < COLS; c++) {
            const v = x[base + c];
            if (v > rowMax) rowMax = v;
        }
        let sum = 0.0;
        for (let c = 0; c < COLS; c++) {
            const e = Math.exp(x[base + c] - rowMax);
            expected[base + c] = e;
            sum += e;
        }
        for (let c = 0; c < COLS; c++) {
            expected[base + c] /= sum;
        }
    }

    return { x, expected };
}

// Machine SFU reference using nanosm.ex2 and nanosm.rcp (deterministic table-interpolated SFU).
export function sfuReference(nanosm, x) {
    const f32 = Math.fround;
    const log2e = f32(Math.LOG2E);
    const out = new Float32Array(COUNT);
    const tmp = new Float32Array(COLS);
    for (let r = 0; r < ROWS; r++) {
        const base = r * COLS;
        let rowMax = -Infinity;
        for (let c = 0; c < COLS; c++) {
            const v = x[base + c];
            if (v > rowMax) rowMax = v;
        }
        let sum = 0;
        for (let c = 0; c < COLS; c++) {
            const e = nanosm.ex2(f32(f32(x[base + c] - rowMax) * log2e));
            tmp[c] = e;
            sum = f32(sum + e);
        }
        const inv = nanosm.rcp(sum);
        for (let c = 0; c < COLS; c++) {
            out[base + c] = f32(tmp[c] * inv);
        }
    }
    return out;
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
        { name: "OUT", role: "output", bytes: BYTES },
    ]);

    const launchObj = new nanosm.Launch({
        kernel,
        profile,
        name,
        warps,
        args: {
            X: layout.addr("X"),
            OUT: layout.addr("OUT"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    layout.writeAll(launchObj, {
        X: f32ToBytes(data.x),
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("OUT"), BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [ROWS, COLS],
    });
    const sfuRef = sfuReference(nanosm, data.x);
    const sfuCmp = checkFloatArray(actual, sfuRef, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "SFU ref",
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
        metrics: {
            maxAbsErr: cmp.maxAbsErr,
            maxRelErr: cmp.maxRelErr,
            sfuMaxAbsErr: sfuCmp.maxAbsErr,
            sfuMaxRelErr: sfuCmp.maxRelErr,
        },
    };
}

const BASELINE_TEMPLATE = `.warps 4
.param ptr X
.param ptr OUT
.equ ROWS,        64
.equ CHUNK_BYTES, 512
.equ ROW_STRIDE,  4096
.shmem RED[4],  bytes=64,   align=64
.shmem EBUF[4], bytes=1024, align=64
.reg %x<8>
        usread %warp, WARP_ID
        sread  %lane, LANE_ID
        ushli  %rbase_u, %warp, 6
        uaddi  %rbase_u, %rbase_u, RED
        ur2r   %rbase, %rbase_u
        shli   %lane4, %lane, 2
        add    %rslot, %rbase, %lane4
        xori   %rx1, %rslot, 4
        xori   %rx2, %rslot, 8
        xori   %rx4, %rslot, 16
        xori   %rx8, %rslot, 32
        ushli  %ebase_u, %warp, 10
        uaddi  %ebase_u, %ebase_u, EBUF
        ur2r   %ebase, %ebase_u
        add    %ebase, %ebase, %lane4
        ld.param.u32 %x_row, [X]
        ld.param.u32 %o_row, [OUT]
        ushli  %row_off_u, %warp, 10
        ur2r   %row_off, %row_off_u
        shli   %lane32, %lane, 5
        add    %init_off, %row_off, %lane32
        add    %x_row, %x_row, %init_off
        add    %o_row, %o_row, %init_off
        umov   %log2e, 1.44269504
        umov   %neg_inf_u, -inf
        umov   %row, %warp
ROW_LOOP:
        ur2r   %lmax, %neg_inf_u
        addi   %xp, %x_row, 0
        umov   %chunk, 0
MAX_LOOP:
        ldg.v8 %x0, [%xp]
        fmax   %t0, %x0, %x1
        fmax   %t1, %x2, %x3
        fmax   %t2, %x4, %x5
        fmax   %t3, %x6, %x7
        fmax   %t0, %t0, %t1
        fmax   %t2, %t2, %t3
        fmax   %t0, %t0, %t2
        fmax   %lmax, %lmax, %t0
        addi   %xp, %xp, CHUNK_BYTES
        uaddi  %chunk, %chunk, 1
        usetp.lt.u32 p0, %chunk, 2
@p0     bra.uni MAX_LOOP
        sts    [%rslot], %lmax
        lds    %nbr, [%rx1]
        fmax   %lmax, %lmax, %nbr
        sts    [%rslot], %lmax
        lds    %nbr, [%rx2]
        fmax   %lmax, %lmax, %nbr
        sts    [%rslot], %lmax
        lds    %nbr, [%rx4]
        fmax   %lmax, %lmax, %nbr
        sts    [%rslot], %lmax
        lds    %nbr, [%rx8]
        fmax   %lmax, %lmax, %nbr
        r2ur   %rmax_u, %lmax
        mov    %lsum, 0
        addi   %xp, %x_row, 0
        addi   %ep, %ebase, 0
        umov   %chunk, 0
EXP_LOOP:
        ldg.v8 %x0, [%xp]
        ; MAX_SUB_START
        fsub   %x0, %x0, %rmax_u
        fsub   %x1, %x1, %rmax_u
        fsub   %x2, %x2, %rmax_u
        fsub   %x3, %x3, %rmax_u
        fsub   %x4, %x4, %rmax_u
        fsub   %x5, %x5, %rmax_u
        fsub   %x6, %x6, %rmax_u
        fsub   %x7, %x7, %rmax_u
        ; MAX_SUB_END
        fmul   %x0, %x0, %log2e
        fmul   %x1, %x1, %log2e
        fmul   %x2, %x2, %log2e
        fmul   %x3, %x3, %log2e
        fmul   %x4, %x4, %log2e
        fmul   %x5, %x5, %log2e
        fmul   %x6, %x6, %log2e
        fmul   %x7, %x7, %log2e
        ex2    %x0, %x0
        ex2    %x1, %x1
        ex2    %x2, %x2
        ex2    %x3, %x3
        ex2    %x4, %x4
        ex2    %x5, %x5
        ex2    %x6, %x6
        ex2    %x7, %x7
        sts    [%ep], %x0
        sts    [%ep + 64], %x1
        sts    [%ep + 128], %x2
        sts    [%ep + 192], %x3
        sts    [%ep + 256], %x4
        sts    [%ep + 320], %x5
        sts    [%ep + 384], %x6
        sts    [%ep + 448], %x7
        fadd   %s0, %x0, %x1
        fadd   %s1, %x2, %x3
        fadd   %s2, %x4, %x5
        fadd   %s3, %x6, %x7
        fadd   %s0, %s0, %s1
        fadd   %s2, %s2, %s3
        fadd   %s0, %s0, %s2
        ; SUM_ACCUM_MARKER
        fadd   %lsum, %lsum, %s0
        addi   %xp, %xp, CHUNK_BYTES
        addi   %ep, %ep, CHUNK_BYTES
        uaddi  %chunk, %chunk, 1
        usetp.lt.u32 p0, %chunk, 2
@p0     bra.uni EXP_LOOP
        sts    [%rslot], %lsum
        lds    %nbr, [%rx1]
        fadd   %lsum, %lsum, %nbr
        sts    [%rslot], %lsum
        lds    %nbr, [%rx2]
        fadd   %lsum, %lsum, %nbr
        sts    [%rslot], %lsum
        lds    %nbr, [%rx4]
        fadd   %lsum, %lsum, %nbr
        sts    [%rslot], %lsum
        lds    %nbr, [%rx8]
        fadd   %lsum, %lsum, %nbr
        rcp    %inv_v, %lsum
        r2ur   %inv_u, %inv_v
        addi   %ep, %ebase, 0
        addi   %op, %o_row, 0
        umov   %chunk, 0
NORM_LOOP:
        lds    %x0, [%ep]
        lds    %x1, [%ep + 64]
        lds    %x2, [%ep + 128]
        lds    %x3, [%ep + 192]
        lds    %x4, [%ep + 256]
        lds    %x5, [%ep + 320]
        lds    %x6, [%ep + 384]
        lds    %x7, [%ep + 448]
        fmul   %x0, %x0, %inv_u
        fmul   %x1, %x1, %inv_u
        fmul   %x2, %x2, %inv_u
        fmul   %x3, %x3, %inv_u
        fmul   %x4, %x4, %inv_u
        fmul   %x5, %x5, %inv_u
        fmul   %x6, %x6, %inv_u
        fmul   %x7, %x7, %inv_u
        stg.v8 [%op], %x0
        addi   %ep, %ep, CHUNK_BYTES
        addi   %op, %op, CHUNK_BYTES
        uaddi  %chunk, %chunk, 1
        usetp.lt.u32 p0, %chunk, 2
@p0     bra.uni NORM_LOOP
        addi   %x_row, %x_row, ROW_STRIDE
        addi   %o_row, %o_row, ROW_STRIDE
        uaddi  %row, %row, 4
        usetp.lt.u32 p0, %row, ROWS
@p0     bra.uni ROW_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "no_max_sub",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            /        ; MAX_SUB_START[\s\S]*?; MAX_SUB_END/,
            "        ; max subtraction omitted"
        ),
    },
    {
        name: "wrong_sum_half",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; SUM_ACCUM_MARKER\n        fadd   %lsum, %lsum, %s0",
            "        usetp.eq.u32 p1, %chunk, 0\n" +
            "@p1     fadd   %lsum, %lsum, %s0"
        ),
    },
    {
        name: "skip_last_row",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p0, %row, ROWS",
            "usetp.lt.u32 p0, %row, 63"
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
