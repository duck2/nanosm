// KernelBench L2/1: Conv2D + Conv Bias + ReLU + Post-ReLU Bias Add
//   Y[oh, ow, oc] = relu(conv2d(X, W)[oh, ow, oc] + conv_bias[oc]) + bias[oc]
// Pure ES module (no node:* imports): runs in both Node and browser Playground.

import {
    allocLayout,
    bytesToF32,
    checkFloatArray,
    checkOpaqueDescriptors,
    checkSignature,
    createRng,
    f32ToBytes,
    fillNormalF32,
    fillSignedF32,
    quantizeF16,
} from "../../lib.mjs";

export const H_IN = 18;
export const W_IN = 18;
export const H_OUT = 16;
export const W_OUT = 16;
export const C_IN = 32;
export const C_OUT = 128;
export const K_H = 3;
export const K_W = 3;

const X_COUNT = H_IN * W_IN * C_IN;
const W_COUNT = K_H * K_W * C_IN * C_OUT;
const Y_COUNT = H_OUT * W_OUT * C_OUT;
const X_BYTES = X_COUNT * 2;
const W_BYTES = W_COUNT * 2;
const BIAS_BYTES = C_OUT * 4;
const Y_BYTES = Y_COUNT * 4;

export const META = {
    id: "l2_1_conv2d_relu_bias_add",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level2/1_Conv2D_ReLU_BiasAdd.py",
    upstreamShape: "(128, 64, 128, 128) fp32, C_out=128, K=3x3, conv_bias + relu + bias",
    portShape: "B=1, H_in=W_in=18 -> 16x16, C_in=32, C_out=128, K=3x3 (X/W fp16, biases/Y fp32, ~221 KiB)",
    cases: 5,
    cycleLimit: 1_500_000,
    params: [
        ["desc", "XDESC"],
        ["desc", "WDESC"],
        ["ptr", "CONV_BIAS"],
        ["ptr", "BIAS"],
        ["ptr", "Y"],
    ],
    descParams: ["XDESC", "WDESC"],
    tolerance: { atol: 3e-4, rtol: 2e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(20101 + caseIndex * 1009);
    const xRaw = new Float64Array(X_COUNT);
    const wRaw = new Float64Array(W_COUNT);
    let convBias;
    let postBias;

    if (caseIndex === 0) {
        // Case 0 (public): Mixed-sign X, W and independent mixed-sign conv_bias / post-ReLU bias.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.signed(0.5);
        for (let i = 0; i < W_COUNT; i++) wRaw[i] = rng.signed(0.5);
        convBias = fillSignedF32(rng, C_OUT, 1.5);
        postBias = fillSignedF32(rng, C_OUT, 1.5);
    } else if (caseIndex === 1) {
        // Case 1: Higher-variance signed X, W and independent normal conv_bias / post-ReLU bias.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.signed(0.8);
        for (let i = 0; i < W_COUNT; i++) wRaw[i] = rng.signed(0.8);
        convBias = fillNormalF32(rng, C_OUT, 0.0, 1.5, 3.5);
        postBias = fillNormalF32(rng, C_OUT, 0.0, 2.0, 4.0);
    } else if (caseIndex === 2) {
        // Case 2: Corner tap (kh=2, kw=2) + bottom/right border impulse, opposite-sign biases.
        for (let h = 0; h < H_IN; h++) {
            for (let w = 0; w < W_IN; w++) {
                const bound = (h >= 16 || w >= 16) ? 1.8 : 0.4;
                const base = (h * W_IN + w) * C_IN;
                for (let ic = 0; ic < C_IN; ic++) xRaw[base + ic] = rng.signed(bound);
            }
        }
        for (let kh = 0; kh < K_H; kh++) {
            for (let kw = 0; kw < K_W; kw++) {
                const bound = (kh === 2 && kw === 2) ? 1.5 : 0.04;
                const tapBase = (kh * K_W + kw) * C_IN * C_OUT;
                for (let i = 0; i < C_IN * C_OUT; i++) wRaw[tapBase + i] = rng.signed(bound);
            }
        }
        convBias = new Float32Array(C_OUT);
        postBias = new Float32Array(C_OUT);
        for (let oc = 0; oc < C_OUT; oc++) {
            convBias[oc] = Math.fround(((oc & 1) === 0 ? 1.2 : -1.2) + rng.signed(0.5));
            postBias[oc] = Math.fround(((oc & 1) === 0 ? -1.4 : 1.4) + rng.signed(0.6));
        }
    } else if (caseIndex === 3) {
        // Case 3: Asymmetric 2D spatial ramp (distinct H vs W slopes) + off-diagonal tap (kh=1, kw=2)
        // impulse + negative-mean post-ReLU bias (exposes bias_before_relu and swapped H/W indexing).
        for (let h = 0; h < H_IN; h++) {
            for (let w = 0; w < W_IN; w++) {
                const ramp = -0.6 + 1.2 * (h / (H_IN - 1)) - 0.5 * (w / (W_IN - 1));
                const base = (h * W_IN + w) * C_IN;
                for (let ic = 0; ic < C_IN; ic++) xRaw[base + ic] = ramp + rng.signed(0.3);
            }
        }
        for (let kh = 0; kh < K_H; kh++) {
            for (let kw = 0; kw < K_W; kw++) {
                const bound = (kh === 1 && kw === 2) ? 1.4 : 0.06;
                const tapBase = (kh * K_W + kw) * C_IN * C_OUT;
                for (let i = 0; i < C_IN * C_OUT; i++) wRaw[tapBase + i] = rng.signed(bound);
            }
        }
        convBias = fillSignedF32(rng, C_OUT, 2.0);
        postBias = new Float32Array(C_OUT);
        for (let oc = 0; oc < C_OUT; oc++) {
            postBias[oc] = Math.fround(-0.8 + rng.signed(1.8));
        }
    } else {
        // Case 4: Non-uniform channel scales with strong independent alternating biases.
        for (let h = 0; h < H_IN; h++) {
            for (let w = 0; w < W_IN; w++) {
                const base = (h * W_IN + w) * C_IN;
                for (let ic = 0; ic < C_IN; ic++) {
                    const icScale = 0.1 + 0.9 * ((ic % 16) / 15);
                    xRaw[base + ic] = rng.signed(icScale);
                }
            }
        }
        for (let kh = 0; kh < K_H; kh++) {
            for (let kw = 0; kw < K_W; kw++) {
                const tapBase = (kh * K_W + kw) * C_IN * C_OUT;
                for (let ic = 0; ic < C_IN; ic++) {
                    for (let oc = 0; oc < C_OUT; oc++) {
                        const ocScale = 0.1 + 0.9 * ((oc % 16) / 15);
                        wRaw[tapBase + ic * C_OUT + oc] = rng.signed(ocScale);
                    }
                }
            }
        }
        convBias = new Float32Array(C_OUT);
        postBias = new Float32Array(C_OUT);
        for (let oc = 0; oc < C_OUT; oc++) {
            const ramp = -2.0 + 4.0 * (oc / (C_OUT - 1));
            convBias[oc] = Math.fround(((oc & 1) === 0 ? 1.0 : -1.0) * (0.6 + 0.5 * Math.abs(ramp)) + rng.signed(0.3));
            postBias[oc] = Math.fround(((oc & 2) === 0 ? -1.0 : 1.0) * (0.7 + 0.4 * Math.abs(ramp)) + rng.signed(0.5));
        }
    }

    const xQ = quantizeF16(nanosm, xRaw);
    const wQ = quantizeF16(nanosm, wRaw);

    // Exact FP64 2D convolution + conv_bias + ReLU + post-ReLU bias from decoded FP16 inputs.
    const expected = new Float64Array(Y_COUNT);
    const xVals = xQ.values;
    const wVals = wQ.values;
    let clippedCount = 0;

    for (let oh = 0; oh < H_OUT; oh++) {
        for (let ow = 0; ow < W_OUT; ow++) {
            const yBase = (oh * W_OUT + ow) * C_OUT;
            for (let kh = 0; kh < K_H; kh++) {
                for (let kw = 0; kw < K_W; kw++) {
                    const xBase = ((oh + kh) * W_IN + (ow + kw)) * C_IN;
                    const wTap = (kh * K_W + kw) * C_IN * C_OUT;
                    for (let ic = 0; ic < C_IN; ic++) {
                        const xv = xVals[xBase + ic];
                        const wRow = wTap + ic * C_OUT;
                        for (let oc = 0; oc < C_OUT; oc++) {
                            expected[yBase + oc] += xv * wVals[wRow + oc];
                        }
                    }
                }
            }
            for (let oc = 0; oc < C_OUT; oc++) {
                const preRelu = expected[yBase + oc] + convBias[oc];
                if (preRelu <= 0.0) clippedCount++;
                const afterRelu = preRelu > 0.0 ? preRelu : 0.0;
                expected[yBase + oc] = afterRelu + postBias[oc];
            }
        }
    }

    return {
        xBytes: xQ.bytes,
        wBytes: wQ.bytes,
        convBiasBytes: f32ToBytes(convBias),
        postBiasBytes: f32ToBytes(postBias),
        expected,
        clippedFraction: clippedCount / Y_COUNT,
    };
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
        { name: "CONV_BIAS", role: "input", bytes: BIAS_BYTES },
        { name: "BIAS", role: "input", bytes: BIAS_BYTES },
        { name: "Y", role: "output", bytes: Y_BYTES },
    ]);

    const xdesc = nanosm.tmaDesc({
        base: layout.addr("X"),
        dimensions: [C_IN, W_IN, H_IN],
        tile: [C_IN, W_OUT],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const wdesc = nanosm.tmaDesc({
        base: layout.addr("W"),
        dimensions: [C_OUT, C_IN, K_W, K_H],
        tile: [64, C_IN],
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
            CONV_BIAS: layout.addr("CONV_BIAS"),
            BIAS: layout.addr("BIAS"),
            Y: layout.addr("Y"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        X: data.xBytes,
        W: data.wBytes,
        CONV_BIAS: data.convBiasBytes,
        BIAS: data.postBiasBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("Y"), Y_BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [H_OUT, W_OUT, C_OUT],
    });
    const guardCheck = layout.checkGuards(result);
    const inputCheck = layout.checkInputsIntact(result);

    const checks = [sigCheck, descCheck, cmp.check, guardCheck, inputCheck];
    return {
        passed: checks.every((c) => c.ok),
        checks,
        launch: launchObj,
        result,
        metrics: {
            maxAbsErr: cmp.maxAbsErr,
            maxRelErr: cmp.maxRelErr,
            clippedFraction: data.clippedFraction,
        },
    };
}

const BASELINE_TEMPLATE = `.warps 1
.param desc XDESC
.param desc WDESC
.param ptr  CONV_BIAS
.param ptr  BIAS
.param ptr  Y
.mbar  TILE_LANDED, expect 1
.mbar  MMA_DONE,    expect 1
.shmem XBUF,  rows=64, cols=32, elem=2
.shmem WBUF,  rows=64, cols=32, elem=2
.shmem CBIAS, bytes=512, align=64
.shmem PBIAS, bytes=512, align=64
.tmem  ACC,   rows=64, cols=64
.reg   %cb<8>, %pb<8>, %c<8>, %d<8>
.ureg  %xc<3>, %wc<4>
.equ H_OUT,         16
.equ C_OUT,         128
.equ K_H,           3
.equ K_W,           3
.equ XROW_BYTES,    1024
.equ ROW16_BYTES,   8192
.equ ROW32_BYTES,   16384
.equ ROW48_BYTES,   24576
        sread  %lane, LANE_ID
        shli   %lane32, %lane, 5
        ld.param.u32 %cb_ptr, [CONV_BIAS]
        ld.param.u32 %pb_ptr, [BIAS]
        add    %cb_ptr, %cb_ptr, %lane32
        add    %pb_ptr, %pb_ptr, %lane32
        ldg.v8 %cb0, [%cb_ptr]
        ldg.v8 %pb0, [%pb_ptr]
        shli   %lane4, %lane, 2
        addi   %cb_dst, %lane4, CBIAS
        sts    [%cb_dst],       %cb0
        sts    [%cb_dst + 64],  %cb1
        sts    [%cb_dst + 128], %cb2
        sts    [%cb_dst + 192], %cb3
        sts    [%cb_dst + 256], %cb4
        sts    [%cb_dst + 320], %cb5
        sts    [%cb_dst + 384], %cb6
        sts    [%cb_dst + 448], %cb7
        addi   %pb_dst, %lane4, PBIAS
        sts    [%pb_dst],       %pb0
        sts    [%pb_dst + 64],  %pb1
        sts    [%pb_dst + 128], %pb2
        sts    [%pb_dst + 192], %pb3
        sts    [%pb_dst + 256], %pb4
        sts    [%pb_dst + 320], %pb5
        sts    [%pb_dst + 384], %pb6
        sts    [%pb_dst + 448], %pb7
        shli   %lane_row, %lane, 9
        ld.param.u32 %y_base, [Y]
        add    %y_base, %y_base, %lane_row
        umov   %wbuf, WBUF
        umov   %acc, ACC
        umov   %landed, TILE_LANDED
        umov   %done, MMA_DONE
        umov   %zero_u, 0.0
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %oh0, 0
OH_LOOP:
        umov   %oc, 0
OC_LOOP:
        umov   %kh, 0
KH_LOOP:
        umov   %kw, 0
KW_LOOP:
        umov   %xc0, 0
        ; X_OFFSET_MARKER
        umov   %xc1, %kw
        uadd   %xc2, %oh0, %kh
        umov   %wc0, %oc
        umov   %wc1, 0
        umov   %wc2, %kw
        umov   %wc3, %kh
        mbar.arrive.expect_tx [%landed], XBUF.bytes + WBUF.bytes
        umov   %xsub, XBUF
        tma.load.3d [%xsub], [XDESC, %xc0], [%landed]
        uaddi  %xsub, %xsub, XROW_BYTES
        uaddi  %xc2, %xc2, 1
        tma.load.3d [%xsub], [XDESC, %xc0], [%landed]
        uaddi  %xsub, %xsub, XROW_BYTES
        uaddi  %xc2, %xc2, 1
        tma.load.3d [%xsub], [XDESC, %xc0], [%landed]
        uaddi  %xsub, %xsub, XROW_BYTES
        uaddi  %xc2, %xc2, 1
        tma.load.3d [%xsub], [XDESC, %xc0], [%landed]
        tma.load.4d [%wbuf], [WDESC, %wc0], [%landed]
TMA_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %xp, XBUF
        umov   %wp, WBUF
        uor    %tap_nz, %kh, %kw
        usetp.eq.u32 p2, %tap_nz, 0
@p2     bra.uni FIRST_TAP
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        bra.uni AFTER_FIRST_TAP
FIRST_TAP:
        mma.async.init.m64n64k8 [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
AFTER_FIRST_TAP:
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
        uaddi  %kw, %kw, 1
        usetp.lt.u32 p2, %kw, K_W
@p2     bra.uni KW_LOOP
        uaddi  %kh, %kh, 1
        usetp.lt.u32 p2, %kh, K_H
@p2     bra.uni KH_LOOP
        ushli  %oh_bytes, %oh0, 13
        ushli  %oc_bytes, %oc, 2
        uadd   %tile_off_u, %oh_bytes, %oc_bytes
        ur2r   %tile_off, %tile_off_u
        add    %out, %y_base, %tile_off
        ushri  %bg_off, %oc, 1
        uaddi  %cbg, %bg_off, CBIAS
        uaddi  %pbg, %bg_off, PBIAS
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
        uaddi  %t0_end, %t0, ACC.row_words
OUT_LOOP:
        lds.uni %cb0, [%cbg]
        lds.uni %cb1, [%cbg + 64]
        lds.uni %cb2, [%cbg + 128]
        lds.uni %cb3, [%cbg + 192]
        lds.uni %cb4, [%cbg + 256]
        lds.uni %cb5, [%cbg + 320]
        lds.uni %cb6, [%cbg + 384]
        lds.uni %cb7, [%cbg + 448]
        lds.uni %pb0, [%pbg]
        lds.uni %pb1, [%pbg + 64]
        lds.uni %pb2, [%pbg + 128]
        lds.uni %pb3, [%pbg + 192]
        lds.uni %pb4, [%pbg + 256]
        lds.uni %pb5, [%pbg + 320]
        lds.uni %pb6, [%pbg + 384]
        lds.uni %pb7, [%pbg + 448]
        ; EPILOGUE_BODY_START
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        ; EP_C0_START
        fadd   %c0, %c0, %cb0
        fadd   %c1, %c1, %cb1
        fadd   %c2, %c2, %cb2
        fadd   %c3, %c3, %cb3
        fadd   %c4, %c4, %cb4
        fadd   %c5, %c5, %cb5
        fadd   %c6, %c6, %cb6
        fadd   %c7, %c7, %cb7
        fmax   %c0, %c0, %zero_u
        fmax   %c1, %c1, %zero_u
        fmax   %c2, %c2, %zero_u
        fmax   %c3, %c3, %zero_u
        fmax   %c4, %c4, %zero_u
        fmax   %c5, %c5, %zero_u
        fmax   %c6, %c6, %zero_u
        fmax   %c7, %c7, %zero_u
        fadd   %c0, %c0, %pb0
        fadd   %c1, %c1, %pb1
        fadd   %c2, %c2, %pb2
        fadd   %c3, %c3, %pb3
        fadd   %c4, %c4, %pb4
        fadd   %c5, %c5, %pb5
        fadd   %c6, %c6, %pb6
        fadd   %c7, %c7, %pb7
        ; EP_C0_END
        stg.v8 [%out], %c0
        ; EP_D0_START
        fadd   %d0, %d0, %cb0
        fadd   %d1, %d1, %cb1
        fadd   %d2, %d2, %cb2
        fadd   %d3, %d3, %cb3
        fadd   %d4, %d4, %cb4
        fadd   %d5, %d5, %cb5
        fadd   %d6, %d6, %cb6
        fadd   %d7, %d7, %cb7
        fmax   %d0, %d0, %zero_u
        fmax   %d1, %d1, %zero_u
        fmax   %d2, %d2, %zero_u
        fmax   %d3, %d3, %zero_u
        fmax   %d4, %d4, %zero_u
        fmax   %d5, %d5, %zero_u
        fmax   %d6, %d6, %zero_u
        fmax   %d7, %d7, %zero_u
        fadd   %d0, %d0, %pb0
        fadd   %d1, %d1, %pb1
        fadd   %d2, %d2, %pb2
        fadd   %d3, %d3, %pb3
        fadd   %d4, %d4, %pb4
        fadd   %d5, %d5, %pb5
        fadd   %d6, %d6, %pb6
        fadd   %d7, %d7, %pb7
        ; EP_D0_END
        stg.v8 [%out + ROW16_BYTES], %d0
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; EP_C1_START
        fadd   %c0, %c0, %cb0
        fadd   %c1, %c1, %cb1
        fadd   %c2, %c2, %cb2
        fadd   %c3, %c3, %cb3
        fadd   %c4, %c4, %cb4
        fadd   %c5, %c5, %cb5
        fadd   %c6, %c6, %cb6
        fadd   %c7, %c7, %cb7
        fmax   %c0, %c0, %zero_u
        fmax   %c1, %c1, %zero_u
        fmax   %c2, %c2, %zero_u
        fmax   %c3, %c3, %zero_u
        fmax   %c4, %c4, %zero_u
        fmax   %c5, %c5, %zero_u
        fmax   %c6, %c6, %zero_u
        fmax   %c7, %c7, %zero_u
        fadd   %c0, %c0, %pb0
        fadd   %c1, %c1, %pb1
        fadd   %c2, %c2, %pb2
        fadd   %c3, %c3, %pb3
        fadd   %c4, %c4, %pb4
        fadd   %c5, %c5, %pb5
        fadd   %c6, %c6, %pb6
        fadd   %c7, %c7, %pb7
        ; EP_C1_END
        stg.v8 [%out + ROW32_BYTES], %c0
        ; EP_D1_START
        fadd   %d0, %d0, %cb0
        fadd   %d1, %d1, %cb1
        fadd   %d2, %d2, %cb2
        fadd   %d3, %d3, %cb3
        fadd   %d4, %d4, %cb4
        fadd   %d5, %d5, %cb5
        fadd   %d6, %d6, %cb6
        fadd   %d7, %d7, %cb7
        fmax   %d0, %d0, %zero_u
        fmax   %d1, %d1, %zero_u
        fmax   %d2, %d2, %zero_u
        fmax   %d3, %d3, %zero_u
        fmax   %d4, %d4, %zero_u
        fmax   %d5, %d5, %zero_u
        fmax   %d6, %d6, %zero_u
        fmax   %d7, %d7, %zero_u
        fadd   %d0, %d0, %pb0
        fadd   %d1, %d1, %pb1
        fadd   %d2, %d2, %pb2
        fadd   %d3, %d3, %pb3
        fadd   %d4, %d4, %pb4
        fadd   %d5, %d5, %pb5
        fadd   %d6, %d6, %pb6
        fadd   %d7, %d7, %pb7
        ; EP_D1_END
        stg.v8 [%out + ROW48_BYTES], %d0
        ; EPILOGUE_BODY_END
        uaddi  %cbg, %cbg, 4
        uaddi  %pbg, %pbg, 4
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        addi   %out, %out, 32
        usetp.lt.u32 p2, %t0, %t0_end
@p2     bra.uni OUT_LOOP
        uaddi  %oc, %oc, 64
        usetp.lt.u32 p2, %oc, C_OUT
@p2     bra.uni OC_LOOP
        uaddi  %oh0, %oh0, 4
        usetp.lt.u32 p2, %oh0, H_OUT
@p2     bra.uni OH_LOOP
        halt
`;

function makeEpilogue(vec, mode) {
    const lines = [];
    const addCb = () => { for (let i = 0; i < 8; i++) lines.push(`        fadd   %${vec}${i}, %${vec}${i}, %cb${i}`); };
    const addPb = () => { for (let i = 0; i < 8; i++) lines.push(`        fadd   %${vec}${i}, %${vec}${i}, %pb${i}`); };
    const relu  = () => { for (let i = 0; i < 8; i++) lines.push(`        fmax   %${vec}${i}, %${vec}${i}, %zero_u`); };
    if (mode === "bias_before_relu") {
        addCb();
        addPb();
        relu();
    } else if (mode === "missing_conv_bias") {
        relu();
        addPb();
    } else if (mode === "missing_post_bias") {
        addCb();
        relu();
    } else if (mode === "missing_relu") {
        addCb();
        addPb();
    }
    return lines.join("\n");
}

function replaceAllEpilogues(mode) {
    return BASELINE_TEMPLATE
        .replace(/        ; EP_C0_START[\s\S]*?; EP_C0_END/, makeEpilogue("c", mode))
        .replace(/        ; EP_D0_START[\s\S]*?; EP_D0_END/, makeEpilogue("d", mode))
        .replace(/        ; EP_C1_START[\s\S]*?; EP_C1_END/, makeEpilogue("c", mode))
        .replace(/        ; EP_D1_START[\s\S]*?; EP_D1_END/, makeEpilogue("d", mode));
}

export const BROKEN_KERNELS = [
    {
        name: "bias_before_relu",
        expectFail: "Outputs",
        kernel: replaceAllEpilogues("bias_before_relu"),
    },
    {
        name: "missing_conv_bias",
        expectFail: "Outputs",
        kernel: replaceAllEpilogues("missing_conv_bias"),
    },
    {
        name: "missing_post_bias",
        expectFail: "Outputs",
        kernel: replaceAllEpilogues("missing_post_bias"),
    },
    {
        name: "missing_relu",
        expectFail: "Outputs",
        kernel: replaceAllEpilogues("missing_relu"),
    },
    {
        name: "drop_spatial_tap",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p2, %kh, K_H",
            "usetp.lt.u32 p2, %kh, 2"
        ),
    },
    {
        name: "wrong_spatial_offset",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; X_OFFSET_MARKER\n        umov   %xc1, %kw\n        uadd   %xc2, %oh0, %kh",
            "        umov   %xc1, 0\n        umov   %xc2, %oh0"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %oh0, 0",
            "        umov   %zero_u2, 0\n" +
            "        lds.uni %peek, [%zero_u2 + XDESC]\n" +
            "        umov   %oh0, 0"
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
            "        ld.param.u32 %bad_y, [Y]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_y + 131072], %bad_val\n" +
            "        halt"
        ),
    },
];
