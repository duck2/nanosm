// KernelBench L2/76: Gemm + Bias Add + ReLU (Y = relu(X @ W.T + bias))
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

export const M = 128;
export const N = 128;
export const K = 128;
const X_BYTES = M * K * 2;
const W_BYTES = N * K * 2;
const BIAS_BYTES = N * 4;
const Y_BYTES = M * N * 4;

export const META = {
    id: "l2_76_gemm_add_relu",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level2/76_Gemm_Add_ReLU.py",
    upstreamShape: "batch=1024, in=8192, out=8192 fp32 (nn.Linear + bias + relu)",
    portShape: "M=128, N=128, K=128 (X/W fp16, BIAS/Y fp32, ~128.5 KiB)",
    cases: 5,
    cycleLimit: 500_000,
    params: [
        ["desc", "XDESC"],
        ["desc", "WDESC"],
        ["ptr", "BIAS"],
        ["ptr", "Y"],
    ],
    descParams: ["XDESC", "WDESC"],
    tolerance: { atol: 2e-4, rtol: 2e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(76001 + caseIndex * 1009);
    const xRaw = new Float64Array(M * K);
    const wRaw = new Float64Array(N * K);
    let bias;

    if (caseIndex === 0) {
        // Case 0 (public): Mixed signs in X, W, and BIAS (~50% pre-ReLU positive / negative).
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.signed(0.5);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(0.5);
        bias = fillSignedF32(rng, N, 1.5);
    } else if (caseIndex === 1) {
        // Case 1: Higher-variance signed X, W and normal BIAS, shifted GMEM addresses.
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.signed(1.0);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(1.0);
        bias = fillNormalF32(rng, N, 0.0, 2.0, 4.0);
    } else if (caseIndex === 2) {
        // Case 2: Strong alternating per-column bias ramp (catches wrong-axis bias broadcast loudly).
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.signed(0.6);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(0.6);
        bias = new Float32Array(N);
        for (let n = 0; n < N; n++) {
            const ramp = -2.5 + 5.0 * (n / (N - 1));
            const sign = (n & 1) === 0 ? 1.0 : -1.0;
            bias[n] = Math.fround(sign * (0.8 + 0.6 * Math.abs(ramp)) + rng.signed(0.4));
        }
    } else if (caseIndex === 3) {
        // Case 3: Impulse at last K-slice (k = 120..127) with mixed-sign bias.
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                xRaw[m * K + k] = k >= 120 ? rng.signed(1.8) : rng.signed(0.08);
            }
        }
        for (let n = 0; n < N; n++) {
            for (let k = 0; k < K; k++) {
                wRaw[n * K + k] = k >= 120 ? rng.signed(1.8) : rng.signed(0.08);
            }
        }
        bias = fillSignedF32(rng, N, 2.0);
    } else {
        // Case 4: Non-uniform row/column scales with mixed signs in X, W, and BIAS.
        for (let m = 0; m < M; m++) {
            const scale = 0.1 + 1.1 * ((m % 16) / 15);
            for (let k = 0; k < K; k++) xRaw[m * K + k] = rng.signed(scale);
        }
        for (let n = 0; n < N; n++) {
            const scale = 0.1 + 1.1 * ((n % 16) / 15);
            for (let k = 0; k < K; k++) wRaw[n * K + k] = rng.signed(scale);
        }
        bias = fillSignedF32(rng, N, 2.0);
    }

    const xQ = quantizeF16(nanosm, xRaw);
    const wQ = quantizeF16(nanosm, wRaw);

    // Exact FP64 reference: Y[m, n] = max(0, sum_k X[m, k] * W[n, k] + bias[n]).
    const expected = new Float64Array(M * N);
    const xVals = xQ.values;
    const wVals = wQ.values;
    let posCount = 0;
    for (let m = 0; m < M; m++) {
        const xRow = m * K;
        const yRow = m * N;
        for (let n = 0; n < N; n++) {
            const wRow = n * K;
            let sum = 0.0;
            for (let k = 0; k < K; k++) {
                sum += xVals[xRow + k] * wVals[wRow + k];
            }
            const pre = sum + bias[n];
            if (pre > 0.0) posCount++;
            expected[yRow + n] = pre > 0.0 ? pre : 0.0;
        }
    }

    return {
        xBytes: xQ.bytes,
        wBytes: wQ.bytes,
        biasBytes: f32ToBytes(bias),
        expected,
        posFraction: posCount / (M * N),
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
        { name: "BIAS", role: "input", bytes: BIAS_BYTES },
        { name: "Y", role: "output", bytes: Y_BYTES },
    ]);

    const xdesc = nanosm.tmaDesc({
        base: layout.addr("X"),
        dimensions: [K, M],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const wdesc = nanosm.tmaDesc({
        base: layout.addr("W"),
        dimensions: [K, N],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });

    const launchObj = new nanosm.Launch({
        kernel,
        profile,
        name,
        warps,
        args: {
            XDESC: xdesc,
            WDESC: wdesc,
            BIAS: layout.addr("BIAS"),
            Y: layout.addr("Y"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        X: data.xBytes,
        W: data.wBytes,
        BIAS: data.biasBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("Y"), Y_BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [M, N],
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
            posFraction: data.posFraction,
        },
    };
}

const BASELINE_TEMPLATE = `.warps 1
.param desc XDESC
.param desc WDESC
.param ptr  BIAS
.param ptr  Y
.mbar  TILE_LANDED, expect 1
.mbar  MMA_DONE,    expect 1
.shmem XBUF,  rows=64, cols=64, elem=2
.shmem WBUF,  rows=64, cols=64, elem=2
.shmem BBIAS, bytes=512, align=64
.tmem  ACC,   rows=64, cols=64
.reg   %b<8>, %c<8>, %d<8>
.ureg  %xc<2>, %wc<2>
.equ M,             128
.equ N,             128
.equ K,             128
.equ ROW16_BYTES,   8192
.equ ROW32_BYTES,   16384
.equ ROW48_BYTES,   24576
        sread  %lane, LANE_ID
        shli   %lane32, %lane, 5
        ld.param.u32 %bias_ptr, [BIAS]
        add    %bias_ptr, %bias_ptr, %lane32
        ldg.v8 %b0, [%bias_ptr]
        shli   %lane4, %lane, 2
        addi   %bb_dst, %lane4, BBIAS
        sts    [%bb_dst],       %b0
        sts    [%bb_dst + 64],  %b1
        sts    [%bb_dst + 128], %b2
        sts    [%bb_dst + 192], %b3
        sts    [%bb_dst + 256], %b4
        sts    [%bb_dst + 320], %b5
        sts    [%bb_dst + 384], %b6
        sts    [%bb_dst + 448], %b7
        shli   %lane_row, %lane, 9
        ld.param.u32 %y_base, [Y]
        add    %y_base, %y_base, %lane_row
        umov   %xbuf, XBUF
        umov   %wbuf, WBUF
        umov   %acc, ACC
        umov   %landed, TILE_LANDED
        umov   %done, MMA_DONE
        umov   %zero_u, 0.0
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %m_start, 0
M_LOOP:
        umov   %n_start, 0
N_LOOP:
        umov   %k_start, 0
K_LOOP:
        umov   %xc0, %k_start
        umov   %xc1, %m_start
        ; W_COORDS_MARKER
        umov   %wc0, %k_start
        umov   %wc1, %n_start
        mbar.arrive.expect_tx [%landed], XBUF.bytes + WBUF.bytes
        tma.load.2d [%xbuf], [XDESC, %xc0], [%landed]
        tma.load.2d [%wbuf], [WDESC, %wc0], [%landed]
TMA_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %xp, XBUF
        umov   %wp, WBUF
        usetp.eq.u32 p2, %k_start, 0
@p2     bra.uni FIRST_K
        mma.async.m64n64k8      [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
        bra.uni AFTER_FIRST_K
FIRST_K:
        mma.async.init.m64n64k8 [%acc], [%xp, XBUF.row_bytes], [%wp, WBUF.row_bytes]
AFTER_FIRST_K:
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
        uaddi  %k_start, %k_start, 64
        usetp.lt.u32 p2, %k_start, K
@p2     bra.uni K_LOOP
        ushli  %m_bytes, %m_start, 9
        ushli  %n_bytes, %n_start, 2
        uadd   %tile_off_u, %m_bytes, %n_bytes
        ur2r   %tile_off, %tile_off_u
        add    %out, %y_base, %tile_off
        ushri  %bg, %n_start, 1
        uaddi  %bg, %bg, BBIAS
        ; ROW_BIAS_SETUP
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
        uaddi  %t0_end, %t0, ACC.row_words
OUT_LOOP:
        lds.uni %b0, [%bg]
        lds.uni %b1, [%bg + 64]
        lds.uni %b2, [%bg + 128]
        lds.uni %b3, [%bg + 192]
        lds.uni %b4, [%bg + 256]
        lds.uni %b5, [%bg + 320]
        lds.uni %b6, [%bg + 384]
        lds.uni %b7, [%bg + 448]
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        ; BIAS_ADD_0_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; BIAS_ADD_0_END
        ; RELU_0_START
        fmax   %c0, %c0, %zero_u
        fmax   %c1, %c1, %zero_u
        fmax   %c2, %c2, %zero_u
        fmax   %c3, %c3, %zero_u
        fmax   %c4, %c4, %zero_u
        fmax   %c5, %c5, %zero_u
        fmax   %c6, %c6, %zero_u
        fmax   %c7, %c7, %zero_u
        ; RELU_0_END
        stg.v8 [%out], %c0
        ; BIAS_ADD_1_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; BIAS_ADD_1_END
        ; RELU_1_START
        fmax   %d0, %d0, %zero_u
        fmax   %d1, %d1, %zero_u
        fmax   %d2, %d2, %zero_u
        fmax   %d3, %d3, %zero_u
        fmax   %d4, %d4, %zero_u
        fmax   %d5, %d5, %zero_u
        fmax   %d6, %d6, %zero_u
        fmax   %d7, %d7, %zero_u
        ; RELU_1_END
        stg.v8 [%out + ROW16_BYTES], %d0
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; BIAS_ADD_2_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; BIAS_ADD_2_END
        ; RELU_2_START
        fmax   %c0, %c0, %zero_u
        fmax   %c1, %c1, %zero_u
        fmax   %c2, %c2, %zero_u
        fmax   %c3, %c3, %zero_u
        fmax   %c4, %c4, %zero_u
        fmax   %c5, %c5, %zero_u
        fmax   %c6, %c6, %zero_u
        fmax   %c7, %c7, %zero_u
        ; RELU_2_END
        stg.v8 [%out + ROW32_BYTES], %c0
        ; BIAS_ADD_3_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; BIAS_ADD_3_END
        ; RELU_3_START
        fmax   %d0, %d0, %zero_u
        fmax   %d1, %d1, %zero_u
        fmax   %d2, %d2, %zero_u
        fmax   %d3, %d3, %zero_u
        fmax   %d4, %d4, %zero_u
        fmax   %d5, %d5, %zero_u
        fmax   %d6, %d6, %zero_u
        fmax   %d7, %d7, %zero_u
        ; RELU_3_END
        stg.v8 [%out + ROW48_BYTES], %d0
        uaddi  %bg, %bg, 4
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        addi   %out, %out, 32
        usetp.lt.u32 p2, %t0, %t0_end
@p2     bra.uni OUT_LOOP
        uaddi  %n_start, %n_start, 64
        usetp.lt.u32 p2, %n_start, N
@p2     bra.uni N_LOOP
        uaddi  %m_start, %m_start, 64
        usetp.lt.u32 p2, %m_start, M
@p2     bra.uni M_LOOP
        halt
`;

function addScalarToVec8(vecPrefix, scalarReg) {
    return Array.from({ length: 8 }, (_, i) => `        fadd   %${vecPrefix}${i}, %${vecPrefix}${i}, ${scalarReg}`).join("\n");
}

export const BROKEN_KERNELS = [
    {
        name: "missing_relu",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; RELU_0_START[\s\S]*?; RELU_0_END/, "        ; omitted ReLU")
            .replace(/        ; RELU_1_START[\s\S]*?; RELU_1_END/, "        ; omitted ReLU")
            .replace(/        ; RELU_2_START[\s\S]*?; RELU_2_END/, "        ; omitted ReLU")
            .replace(/        ; RELU_3_START[\s\S]*?; RELU_3_END/, "        ; omitted ReLU"),
    },
    {
        name: "missing_bias",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; BIAS_ADD_0_START[\s\S]*?; BIAS_ADD_0_END/, "        ; omitted bias")
            .replace(/        ; BIAS_ADD_1_START[\s\S]*?; BIAS_ADD_1_END/, "        ; omitted bias")
            .replace(/        ; BIAS_ADD_2_START[\s\S]*?; BIAS_ADD_2_END/, "        ; omitted bias")
            .replace(/        ; BIAS_ADD_3_START[\s\S]*?; BIAS_ADD_3_END/, "        ; omitted bias"),
    },
    {
        name: "wrong_bias_axis",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(
                "        ; ROW_BIAS_SETUP",
                "        ld.param.u32 %bm_ptr, [BIAS]\n" +
                "        ushli  %m4_u, %m_start, 2\n" +
                "        ur2r   %m4, %m4_u\n" +
                "        add    %bm_ptr, %bm_ptr, %m4\n" +
                "        add    %bm_ptr, %bm_ptr, %lane4\n" +
                "        ldg    %bm0, [%bm_ptr]\n" +
                "        ldg    %bm1, [%bm_ptr + 64]\n" +
                "        ldg    %bm2, [%bm_ptr + 128]\n" +
                "        ldg    %bm3, [%bm_ptr + 192]"
            )
            .replace(/        ; BIAS_ADD_0_START[\s\S]*?; BIAS_ADD_0_END/, addScalarToVec8("c", "%bm0"))
            .replace(/        ; BIAS_ADD_1_START[\s\S]*?; BIAS_ADD_1_END/, addScalarToVec8("d", "%bm1"))
            .replace(/        ; BIAS_ADD_2_START[\s\S]*?; BIAS_ADD_2_END/, addScalarToVec8("c", "%bm2"))
            .replace(/        ; BIAS_ADD_3_START[\s\S]*?; BIAS_ADD_3_END/, addScalarToVec8("d", "%bm3")),
    },
    {
        name: "wrong_w_coords",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; W_COORDS_MARKER\n        umov   %wc0, %k_start\n        umov   %wc1, %n_start",
            "        ; treat W as [K, N] with (n_start, k_start) coords instead of (k_start, n_start)\n" +
            "        umov   %wc0, %n_start\n" +
            "        umov   %wc1, %k_start"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %m_start, 0",
            "        umov   %zero_u2, 0\n" +
            "        lds.uni %peek, [%zero_u2 + WDESC]\n" +
            "        umov   %m_start, 0"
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
            "@p0     stg    [%bad_y + 65536], %bad_val\n" +
            "        halt"
        ),
    },
];
