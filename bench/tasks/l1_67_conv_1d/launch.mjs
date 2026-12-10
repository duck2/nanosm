// KernelBench L1/67: Standard 1D Convolution (C_in=64, C_out=128, K_w=3, stride=1, padding=0, bias=False)
// Pure ES module (no node:* imports): runs in both Node and browser Playground.

import {
    allocLayout,
    bytesToF32,
    checkFloatArray,
    checkOpaqueDescriptors,
    checkSignature,
    createRng,
    quantizeF16,
} from "../../lib.mjs";

export const C_IN = 64;
export const C_OUT = 128;
export const K_W = 3;
export const L_IN = 258;
export const L_OUT = 256;
const X_COUNT = L_IN * C_IN;
const W_COUNT = K_W * C_IN * C_OUT;
const OUT_COUNT = L_OUT * C_OUT;
const X_BYTES = X_COUNT * 2;
const W_BYTES = W_COUNT * 2;
const OUT_BYTES = OUT_COUNT * 4;

export const META = {
    id: "l1_67_conv_1d",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/67_conv_standard_1D.py",
    upstreamShape: "(32, 64, 131072) fp32, C_in=64, C_out=128, K=3",
    portShape: "B=1, L_in=258, L_out=256, C_in=64, C_out=128, K_w=3 (X/W fp16, OUT fp32, ~208 KiB)",
    cases: 5,
    cycleLimit: 1_000_000,
    params: [
        ["desc", "XDESC"],
        ["desc", "WDESC"],
        ["ptr", "OUT"],
    ],
    descParams: ["XDESC", "WDESC"],
    tolerance: { atol: 3e-4, rtol: 1e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(6701 + caseIndex * 1009);
    const xRaw = new Float64Array(X_COUNT);
    const wRaw = new Float64Array(W_COUNT);

    if (caseIndex === 0) {
        // Case 0 (public): Uniform[0, 0.5] quantized to fp16.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.uniform(0, 0.5);
        for (let i = 0; i < W_COUNT; i++) wRaw[i] = rng.uniform(0, 0.5);
    } else if (caseIndex === 1) {
        // Case 1: Signed Uniform[-0.5, 0.5] quantized to fp16.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.signed(0.5);
        for (let i = 0; i < W_COUNT; i++) wRaw[i] = rng.signed(0.5);
    } else if (caseIndex === 2) {
        // Case 2: Tap-2 (dx = 2) and boundary (t = 256, 257) impulse.
        for (let t = 0; t < L_IN; t++) {
            const bound = t >= 256 ? 2.0 : 0.4;
            for (let ic = 0; ic < C_IN; ic++) {
                xRaw[t * C_IN + ic] = rng.signed(bound);
            }
        }
        for (let dx = 0; dx < K_W; dx++) {
            const bound = dx === 2 ? 2.0 : 0.05;
            const tapBase = dx * C_IN * C_OUT;
            for (let i = 0; i < C_IN * C_OUT; i++) {
                wRaw[tapBase + i] = rng.signed(bound);
            }
        }
    } else if (caseIndex === 3) {
        // Case 3: Tap-1 (dx = 1) impulse + asymmetric spatial ramp (catches reversed or shifted tap indexing).
        for (let t = 0; t < L_IN; t++) {
            const ramp = -0.8 + 1.6 * (t / (L_IN - 1));
            for (let ic = 0; ic < C_IN; ic++) {
                xRaw[t * C_IN + ic] = ramp + rng.signed(0.3);
            }
        }
        for (let dx = 0; dx < K_W; dx++) {
            const bound = dx === 1 ? 1.5 : 0.08;
            const bias = dx === 0 ? -0.04 : dx === 1 ? 0.12 : 0.06;
            const tapBase = dx * C_IN * C_OUT;
            for (let i = 0; i < C_IN * C_OUT; i++) {
                wRaw[tapBase + i] = bias + rng.signed(bound);
            }
        }
    } else {
        // Case 4: Non-uniform input/output channel scales and mixed signs.
        for (let t = 0; t < L_IN; t++) {
            for (let ic = 0; ic < C_IN; ic++) {
                const icScale = 0.05 + 0.95 * ((ic % 16) / 15);
                xRaw[t * C_IN + ic] = rng.signed(icScale);
            }
        }
        for (let dx = 0; dx < K_W; dx++) {
            for (let ic = 0; ic < C_IN; ic++) {
                for (let oc = 0; oc < C_OUT; oc++) {
                    const ocScale = 0.05 + 0.95 * ((oc % 16) / 15);
                    wRaw[(dx * C_IN + ic) * C_OUT + oc] = rng.signed(ocScale);
                }
            }
        }
    }

    const xQ = quantizeF16(nanosm, xRaw);
    const wQ = quantizeF16(nanosm, wRaw);

    // Exact FP64 1D convolution from exact decoded FP16 inputs:
    // OUT[t, oc] = sum_{dx=0..2} sum_{ic=0..63} X[t + dx, ic] * W[dx, ic, oc]
    const expected = new Float64Array(OUT_COUNT);
    const xVals = xQ.values;
    const wVals = wQ.values;
    for (let t = 0; t < L_OUT; t++) {
        const outRow = t * C_OUT;
        for (let dx = 0; dx < K_W; dx++) {
            const xRow = (t + dx) * C_IN;
            const wTap = dx * C_IN * C_OUT;
            for (let ic = 0; ic < C_IN; ic++) {
                const xv = xVals[xRow + ic];
                const wRow = wTap + ic * C_OUT;
                for (let oc = 0; oc < C_OUT; oc++) {
                    expected[outRow + oc] += xv * wVals[wRow + oc];
                }
            }
        }
    }

    return { xBytes: xQ.bytes, wBytes: wQ.bytes, expected };
}

export default function launch(nanosm, kernel, {
    profile,
    name = "kernel.qtx",
    warps = null,
    trace = false,
    caseIndex = 0,
    cycleLimit = META.cycleLimit,
} = {}) {
    const data = makeCase(nanosm, caseIndex);
    const layout = allocLayout(caseIndex, [
        { name: "X", role: "input", bytes: X_BYTES },
        { name: "W", role: "input", bytes: W_BYTES },
        { name: "OUT", role: "output", bytes: OUT_BYTES },
    ]);

    const xdesc = nanosm.tmaDesc({
        base: layout.addr("X"),
        dimensions: [C_IN, L_IN],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const wdesc = nanosm.tmaDesc({
        base: layout.addr("W"),
        dimensions: [C_OUT, C_IN, K_W],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: true,
    });

    const launchObj = new nanosm.Launch({
        kernel,
        profile,
        name,
        warps,
        args: {
            XDESC: xdesc,
            WDESC: wdesc,
            OUT: layout.addr("OUT"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        X: data.xBytes,
        W: data.wBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("OUT"), OUT_BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [L_OUT, C_OUT],
    });
    const guardCheck = layout.checkGuards(result);
    const inputCheck = layout.checkInputsIntact(result);

    const checks = [sigCheck, descCheck, cmp.check, guardCheck, inputCheck];
    return {
        passed: checks.every((c) => c.ok),
        checks,
        launch: launchObj,
        result,
        metrics: { maxAbsErr: cmp.maxAbsErr, maxRelErr: cmp.maxRelErr },
    };
}

const BASELINE_TEMPLATE = `.warps 1
.param desc XDESC
.param desc WDESC
.param ptr  OUT
.mbar  TILE_LANDED, expect 1
.mbar  MMA_DONE,    expect 1
.shmem XBUF, rows=64, cols=64, elem=2
.shmem WBUF, rows=64, cols=64, elem=2
.tmem  ACC,  rows=64, cols=64
.reg   %c<8>, %d<8>
.ureg  %xc<2>, %wc<3>
.equ L_OUT,         256
.equ C_OUT,         128
.equ K_W,           3
.equ ROW16_BYTES,   8192
.equ ROW32_BYTES,   16384
.equ ROW48_BYTES,   24576
        sread  %lane, LANE_ID
        shli   %lane_row, %lane, 9
        ld.param.u32 %out_base, [OUT]
        add    %out_base, %out_base, %lane_row
        umov   %xbuf, XBUF
        umov   %wbuf, WBUF
        umov   %acc, ACC
        umov   %landed, TILE_LANDED
        umov   %done, MMA_DONE
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %t0, 0
T_LOOP:
        umov   %oc, 0
OC_LOOP:
        umov   %dx, 0
DX_LOOP:
        umov   %xc0, 0
        uadd   %xc1, %t0, %dx
        umov   %wc0, %oc
        umov   %wc1, 0
        umov   %wc2, %dx
        mbar.arrive.expect_tx [%landed], XBUF.bytes + WBUF.bytes
        tma.load.2d [%xbuf], [XDESC, %xc0], [%landed]
        tma.load.3d [%wbuf], [WDESC, %wc0], [%landed]
TMA_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %xp, XBUF
        umov   %wp, WBUF
        usetp.eq.u32 p2, %dx, 0
@p2     bra.uni FIRST_DX
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        bra.uni AFTER_FIRST_DX
FIRST_DX:
        mma.async.init.m64n64k8 [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
AFTER_FIRST_DX:
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        uaddi  %xp, %xp, 16
        uaddi  %wp, %wp, 16
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        mma.commit [%done]
MMA_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MMA_WAIT
        uxori  %mma_par, %mma_par, 1
        uaddi  %dx, %dx, 1
        usetp.lt.u32 p2, %dx, K_W
@p2     bra.uni DX_LOOP
        ushli  %t_bytes, %t0, 9
        ushli  %oc_bytes, %oc, 2
        uadd   %tile_off_u, %t_bytes, %oc_bytes
        ur2r   %tile_off, %tile_off_u
        add    %out, %out_base, %tile_off
        umov   %a0, ACC
        uaddi  %a1, %a0, 16 * ACC.row_words
        uaddi  %a2, %a0, 32 * ACC.row_words
        uaddi  %a3, %a0, 48 * ACC.row_words
        uaddi  %a0_end, %a0, ACC.row_words
OUT_LOOP:
        acc.ld.v8 %c0, [%a0, ACC.row_words]
        acc.ld.v8 %d0, [%a1, ACC.row_words]
        stg.v8 [%out], %c0
        stg.v8 [%out + ROW16_BYTES], %d0
        acc.ld.v8 %c0, [%a2, ACC.row_words]
        acc.ld.v8 %d0, [%a3, ACC.row_words]
        stg.v8 [%out + ROW32_BYTES], %c0
        stg.v8 [%out + ROW48_BYTES], %d0
        uaddi  %a0, %a0, 8
        uaddi  %a1, %a1, 8
        uaddi  %a2, %a2, 8
        uaddi  %a3, %a3, 8
        addi   %out, %out, 32
        usetp.lt.u32 p2, %a0, %a0_end
@p2     bra.uni OUT_LOOP
        uaddi  %oc, %oc, 64
        usetp.lt.u32 p2, %oc, C_OUT
@p2     bra.uni OC_LOOP
        uaddi  %t0, %t0, 64
        usetp.lt.u32 p2, %t0, L_OUT
@p2     bra.uni T_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "drop_tap2",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p2, %dx, K_W",
            "usetp.lt.u32 p2, %dx, 2"
        ),
    },
    {
        name: "wrong_tap_offset",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "uadd   %xc1, %t0, %dx",
            "umov   %xc1, %t0"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %t0, 0",
            "        umov   %zero_u, 0\n" +
            "        lds.uni %peek, [%zero_u + XDESC]\n" +
            "        umov   %t0, 0"
        ),
    },
    {
        name: "missing_wait",
        expectFail: "Runtime",
        kernel: BASELINE_TEMPLATE.replace(
            "MMA_WAIT:\n" +
            "        mbar.try_wait p1, [%done], %mma_par\n" +
            "@!p1    bra.uni MMA_WAIT\n" +
            "        uxori  %mma_par, %mma_par, 1",
            "        ; omitted mbar.try_wait on MMA_DONE"
        ),
    },
    {
        name: "guard_overwrite",
        expectFail: "Guard",
        kernel: BASELINE_TEMPLATE.replace(
            "        halt",
            "        setp.eq.u32 p0, %lane, 0\n" +
            "        ld.param.u32 %bad_out, [OUT]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_out + 131072], %bad_val\n" +
            "        halt"
        ),
    },
];
