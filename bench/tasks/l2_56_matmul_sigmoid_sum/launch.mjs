// KernelBench L2/56: Matmul (nn.Linear with bias) + Sigmoid + Row Sum
//   Y[m, 0] = sum_{n=0..N-1} sigmoid(bias[n] + sum_{k=0..K-1} X[m, k] * W[n, k])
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
    fillUniformF32,
    quantizeF16,
} from "../../lib.mjs";

export const M = 128;
export const K = 128;
export const N = 256;
const X_BYTES = M * K * 2;
const W_BYTES = N * K * 2;
const BIAS_BYTES = N * 4;
const Y_BYTES = M * 4;

export const META = {
    id: "l2_56_matmul_sigmoid_sum",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level2/56_Matmul_Sigmoid_Sum.py",
    upstreamShape: "batch=128, in=32768, hidden=32768 fp32 (nn.Linear + sigmoid + sum dim=1)",
    portShape: "M=128, K=128, N=256 -> (128, 1) (X/W fp16, BIAS/Y fp32, ~97.5 KiB)",
    cases: 5,
    cycleLimit: 1_000_000,
    params: [
        ["desc", "XDESC"],
        ["desc", "WDESC"],
        ["ptr", "BIAS"],
        ["ptr", "Y"],
    ],
    descParams: ["XDESC", "WDESC"],
    tolerance: { atol: 5e-4, rtol: 2e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(56001 + caseIndex * 1009);
    const xRaw = new Float64Array(M * K);
    const wRaw = new Float64Array(N * K);
    let bias;

    if (caseIndex === 0) {
        // Case 0 (public): Upstream-like non-negative X, signed W, asymmetric positive-mean bias
        // (ensures sum(sigmoid(z)) != sum(sigmoid(-z)) on case 0 as well as all other seeds).
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.uniform(0.0, 0.5);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(0.4);
        bias = fillUniformF32(rng, N, -0.5, 1.5);
    } else if (caseIndex === 1) {
        // Case 1: Mixed-sign X, W and negative-mean normal bias, shifted GMEM addresses.
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.signed(0.6);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(0.6);
        bias = fillNormalF32(rng, N, -0.7, 1.8, 4.0);
    } else if (caseIndex === 2) {
        // Case 2: Saturation / wide dynamic range (bimodal strong positive & negative logits).
        for (let i = 0; i < M * K; i++) xRaw[i] = rng.signed(1.2);
        for (let i = 0; i < N * K; i++) wRaw[i] = rng.signed(1.2);
        bias = new Float32Array(N);
        for (let n = 0; n < N; n++) {
            const center = (n % 3 === 0) ? 6.0 : -4.5;
            bias[n] = Math.fround(center + rng.signed(2.0));
        }
    } else if (caseIndex === 3) {
        // Case 3: Last N-tile (n=192..255) & last K-slice (k=120..127) impulse.
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                xRaw[m * K + k] = k >= 120 ? rng.uniform(0.2, 1.6) : rng.signed(0.08);
            }
        }
        for (let n = 0; n < N; n++) {
            const strongN = n >= 192;
            for (let k = 0; k < K; k++) {
                const bound = (strongN && k >= 120) ? 1.5 : 0.08;
                wRaw[n * K + k] = rng.signed(bound);
            }
        }
        bias = new Float32Array(N);
        for (let n = 0; n < N; n++) {
            bias[n] = Math.fround(n >= 192 ? 3.5 + rng.signed(0.5) : -1.2 + rng.signed(0.4));
        }
    } else {
        // Case 4: Edge rows (row 0 all-zeros -> exact sum_n sigmoid(bias[n]), row 1 constant 0.25)
        // plus non-uniform row/column scales with asymmetric bias.
        for (let m = 0; m < M; m++) {
            const scale = 0.1 + 0.9 * ((m % 16) / 15);
            for (let k = 0; k < K; k++) xRaw[m * K + k] = rng.signed(scale);
        }
        for (let k = 0; k < K; k++) {
            xRaw[k] = 0.0;
            xRaw[K + k] = 0.25;
        }
        for (let n = 0; n < N; n++) {
            const scale = 0.1 + 0.9 * ((n % 16) / 15);
            for (let k = 0; k < K; k++) wRaw[n * K + k] = rng.signed(scale);
        }
        bias = fillSignedF32(rng, N, 2.0);
        for (let n = 0; n < N; n++) bias[n] = Math.fround(bias[n] + 0.65);
    }

    const xQ = quantizeF16(nanosm, xRaw);
    const wQ = quantizeF16(nanosm, wRaw);

    // Exact IEEE FP64 reference: Y[m, 0] = sum_{n=0..N-1} 1 / (1 + exp(-(X[m,:] . W[n,:] + bias[n]))).
    const expected = new Float64Array(M);
    const xVals = xQ.values;
    const wVals = wQ.values;
    for (let m = 0; m < M; m++) {
        const xRow = m * K;
        let rowSum = 0.0;
        for (let n = 0; n < N; n++) {
            const wRow = n * K;
            let dot = 0.0;
            for (let k = 0; k < K; k++) dot += xVals[xRow + k] * wVals[wRow + k];
            const z = dot + bias[n];
            const sig = z >= 0.0
                ? 1.0 / (1.0 + Math.exp(-z))
                : Math.exp(z) / (1.0 + Math.exp(z));
            rowSum += sig;
        }
        expected[m] = rowSum;
    }

    return {
        xBytes: xQ.bytes,
        wBytes: wQ.bytes,
        biasBytes: f32ToBytes(bias),
        xVals,
        wVals,
        bias,
        expected,
    };
}

// Diagnostic machine SFU reference using nanosm.ex2 and nanosm.rcp.
export function sfuReference(nanosm, xVals, wVals, bias) {
    const f32 = Math.fround;
    const negLog2e = f32(-Math.LOG2E);
    const out = new Float32Array(M);
    for (let m = 0; m < M; m++) {
        const xRow = m * K;
        let rowSum = 0;
        for (let n = 0; n < N; n++) {
            const wRow = n * K;
            let dot = 0.0;
            for (let k = 0; k < K; k++) dot += xVals[xRow + k] * wVals[wRow + k];
            const z = f32(f32(dot) + bias[n]);
            const e = nanosm.ex2(f32(z * negLog2e));
            const sig = nanosm.rcp(f32(e + 1.0));
            rowSum = f32(rowSum + sig);
        }
        out[m] = rowSum;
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
        shape: [M, 1],
    });
    const sfuRef = sfuReference(nanosm, data.xVals, data.wVals, data.bias);
    const sfuCmp = checkFloatArray(actual, sfuRef, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "SFU ref",
        shape: [M, 1],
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
            sfuMaxAbsErr: sfuCmp.maxAbsErr,
            sfuMaxRelErr: sfuCmp.maxRelErr,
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
.shmem XBUF,   rows=64, cols=64, elem=2
.shmem WBUF,   rows=64, cols=64, elem=2
.shmem BBIAS,  bytes=1024, align=64
.shmem YSTAGE, bytes=320,  align=64
.tmem  ACC,    rows=64, cols=64
.reg   %b<8>, %c<8>, %d<8>
.ureg  %xc<2>, %wc<2>
.equ M, 128
.equ N, 256
.equ K, 128
        sread  %lane, LANE_ID
        setp.lt.u32 p3, %lane, 8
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
        ldg.v8 %b0, [%bias_ptr + 512]
        sts    [%bb_dst + 512], %b0
        sts    [%bb_dst + 576], %b1
        sts    [%bb_dst + 640], %b2
        sts    [%bb_dst + 704], %b3
        sts    [%bb_dst + 768], %b4
        sts    [%bb_dst + 832], %b5
        sts    [%bb_dst + 896], %b6
        sts    [%bb_dst + 960], %b7
        addi   %ys_st, %lane4, YSTAGE
        shri   %lq, %lane, 1
        shli   %lq64, %lq, 6
        shli   %lq4, %lq, 2
        add    %ys_ld, %lq64, %lq4
        andi   %lh, %lane, 1
        shli   %lh32, %lh, 5
        add    %ys_ld, %ys_ld, %lh32
        addi   %ys_ld, %ys_ld, YSTAGE
        ld.param.u32 %y_base, [Y]
        add    %y_base, %y_base, %lane32
        umov   %xbuf, XBUF
        umov   %wbuf, WBUF
        umov   %acc, ACC
        umov   %landed, TILE_LANDED
        umov   %done, MMA_DONE
        umov   %neg_log2e_u, -1.44269504
        umov   %one_u, 1.0
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %m_start, 0
M_LOOP:
        mov    %sum0, 0
        mov    %sum1, 0
        mov    %sum2, 0
        mov    %sum3, 0
        umov   %n_start, 0
N_LOOP:
        umov   %k_start, 0
K_LOOP:
        umov   %xc0, %k_start
        umov   %xc1, %m_start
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
        ushri  %b_blk, %n_start, 7
        ushli  %b_blk, %b_blk, 9
        uandi  %b_in, %n_start, 127
        ushri  %b_in, %b_in, 1
        uadd   %bg, %b_blk, %b_in
        uaddi  %bg, %bg, BBIAS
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
        ; Q0_BIAS_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; Q0_BIAS_END
        ; Q0_SIG_START
        fmul   %c0, %c0, %neg_log2e_u
        fmul   %c1, %c1, %neg_log2e_u
        fmul   %c2, %c2, %neg_log2e_u
        fmul   %c3, %c3, %neg_log2e_u
        fmul   %c4, %c4, %neg_log2e_u
        fmul   %c5, %c5, %neg_log2e_u
        fmul   %c6, %c6, %neg_log2e_u
        fmul   %c7, %c7, %neg_log2e_u
        ex2    %c0, %c0
        ex2    %c1, %c1
        ex2    %c2, %c2
        ex2    %c3, %c3
        ex2    %c4, %c4
        ex2    %c5, %c5
        ex2    %c6, %c6
        ex2    %c7, %c7
        fadd   %c0, %c0, %one_u
        fadd   %c1, %c1, %one_u
        fadd   %c2, %c2, %one_u
        fadd   %c3, %c3, %one_u
        fadd   %c4, %c4, %one_u
        fadd   %c5, %c5, %one_u
        fadd   %c6, %c6, %one_u
        fadd   %c7, %c7, %one_u
        rcp    %c0, %c0
        rcp    %c1, %c1
        rcp    %c2, %c2
        rcp    %c3, %c3
        rcp    %c4, %c4
        rcp    %c5, %c5
        rcp    %c6, %c6
        rcp    %c7, %c7
        ; Q0_SIG_END
        fadd   %r0, %c0, %c1
        fadd   %r1, %c2, %c3
        fadd   %r2, %c4, %c5
        fadd   %r3, %c6, %c7
        fadd   %r0, %r0, %r1
        fadd   %r2, %r2, %r3
        fadd   %r0, %r0, %r2
        fadd   %sum0, %sum0, %r0
        ; Q1_BIAS_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; Q1_BIAS_END
        ; Q1_SIG_START
        fmul   %d0, %d0, %neg_log2e_u
        fmul   %d1, %d1, %neg_log2e_u
        fmul   %d2, %d2, %neg_log2e_u
        fmul   %d3, %d3, %neg_log2e_u
        fmul   %d4, %d4, %neg_log2e_u
        fmul   %d5, %d5, %neg_log2e_u
        fmul   %d6, %d6, %neg_log2e_u
        fmul   %d7, %d7, %neg_log2e_u
        ex2    %d0, %d0
        ex2    %d1, %d1
        ex2    %d2, %d2
        ex2    %d3, %d3
        ex2    %d4, %d4
        ex2    %d5, %d5
        ex2    %d6, %d6
        ex2    %d7, %d7
        fadd   %d0, %d0, %one_u
        fadd   %d1, %d1, %one_u
        fadd   %d2, %d2, %one_u
        fadd   %d3, %d3, %one_u
        fadd   %d4, %d4, %one_u
        fadd   %d5, %d5, %one_u
        fadd   %d6, %d6, %one_u
        fadd   %d7, %d7, %one_u
        rcp    %d0, %d0
        rcp    %d1, %d1
        rcp    %d2, %d2
        rcp    %d3, %d3
        rcp    %d4, %d4
        rcp    %d5, %d5
        rcp    %d6, %d6
        rcp    %d7, %d7
        ; Q1_SIG_END
        fadd   %r0, %d0, %d1
        fadd   %r1, %d2, %d3
        fadd   %r2, %d4, %d5
        fadd   %r3, %d6, %d7
        fadd   %r0, %r0, %r1
        fadd   %r2, %r2, %r3
        fadd   %r0, %r0, %r2
        fadd   %sum1, %sum1, %r0
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; Q2_BIAS_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; Q2_BIAS_END
        ; Q2_SIG_START
        fmul   %c0, %c0, %neg_log2e_u
        fmul   %c1, %c1, %neg_log2e_u
        fmul   %c2, %c2, %neg_log2e_u
        fmul   %c3, %c3, %neg_log2e_u
        fmul   %c4, %c4, %neg_log2e_u
        fmul   %c5, %c5, %neg_log2e_u
        fmul   %c6, %c6, %neg_log2e_u
        fmul   %c7, %c7, %neg_log2e_u
        ex2    %c0, %c0
        ex2    %c1, %c1
        ex2    %c2, %c2
        ex2    %c3, %c3
        ex2    %c4, %c4
        ex2    %c5, %c5
        ex2    %c6, %c6
        ex2    %c7, %c7
        fadd   %c0, %c0, %one_u
        fadd   %c1, %c1, %one_u
        fadd   %c2, %c2, %one_u
        fadd   %c3, %c3, %one_u
        fadd   %c4, %c4, %one_u
        fadd   %c5, %c5, %one_u
        fadd   %c6, %c6, %one_u
        fadd   %c7, %c7, %one_u
        rcp    %c0, %c0
        rcp    %c1, %c1
        rcp    %c2, %c2
        rcp    %c3, %c3
        rcp    %c4, %c4
        rcp    %c5, %c5
        rcp    %c6, %c6
        rcp    %c7, %c7
        ; Q2_SIG_END
        fadd   %r0, %c0, %c1
        fadd   %r1, %c2, %c3
        fadd   %r2, %c4, %c5
        fadd   %r3, %c6, %c7
        fadd   %r0, %r0, %r1
        fadd   %r2, %r2, %r3
        fadd   %r0, %r0, %r2
        fadd   %sum2, %sum2, %r0
        ; Q3_BIAS_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; Q3_BIAS_END
        ; Q3_SIG_START
        fmul   %d0, %d0, %neg_log2e_u
        fmul   %d1, %d1, %neg_log2e_u
        fmul   %d2, %d2, %neg_log2e_u
        fmul   %d3, %d3, %neg_log2e_u
        fmul   %d4, %d4, %neg_log2e_u
        fmul   %d5, %d5, %neg_log2e_u
        fmul   %d6, %d6, %neg_log2e_u
        fmul   %d7, %d7, %neg_log2e_u
        ex2    %d0, %d0
        ex2    %d1, %d1
        ex2    %d2, %d2
        ex2    %d3, %d3
        ex2    %d4, %d4
        ex2    %d5, %d5
        ex2    %d6, %d6
        ex2    %d7, %d7
        fadd   %d0, %d0, %one_u
        fadd   %d1, %d1, %one_u
        fadd   %d2, %d2, %one_u
        fadd   %d3, %d3, %one_u
        fadd   %d4, %d4, %one_u
        fadd   %d5, %d5, %one_u
        fadd   %d6, %d6, %one_u
        fadd   %d7, %d7, %one_u
        rcp    %d0, %d0
        rcp    %d1, %d1
        rcp    %d2, %d2
        rcp    %d3, %d3
        rcp    %d4, %d4
        rcp    %d5, %d5
        rcp    %d6, %d6
        rcp    %d7, %d7
        ; Q3_SIG_END
        fadd   %r0, %d0, %d1
        fadd   %r1, %d2, %d3
        fadd   %r2, %d4, %d5
        fadd   %r3, %d6, %d7
        fadd   %r0, %r0, %r1
        fadd   %r2, %r2, %r3
        fadd   %r0, %r0, %r2
        fadd   %sum3, %sum3, %r0
        uaddi  %bg, %bg, 4
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        usetp.lt.u32 p2, %t0, %t0_end
@p2     bra.uni OUT_LOOP
        uaddi  %n_start, %n_start, 64
        usetp.lt.u32 p2, %n_start, N
@p2     bra.uni N_LOOP
        sts    [%ys_st],       %sum0
        sts    [%ys_st + 68],  %sum1
        sts    [%ys_st + 136], %sum2
        sts    [%ys_st + 204], %sum3
@p3     lds    %c0, [%ys_ld]
@p3     lds    %c1, [%ys_ld + 4]
@p3     lds    %c2, [%ys_ld + 8]
@p3     lds    %c3, [%ys_ld + 12]
@p3     lds    %c4, [%ys_ld + 16]
@p3     lds    %c5, [%ys_ld + 20]
@p3     lds    %c6, [%ys_ld + 24]
@p3     lds    %c7, [%ys_ld + 28]
        ushli  %m_bytes, %m_start, 2
        add    %y_out, %y_base, %m_bytes
@p3     stg.v8 [%y_out], %c0
        uaddi  %m_start, %m_start, 64
        usetp.lt.u32 p2, %m_start, M
@p2     bra.uni M_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "missing_sigmoid",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; Q0_SIG_START[\s\S]*?; Q0_SIG_END/, "        ; omitted sigmoid")
            .replace(/        ; Q1_SIG_START[\s\S]*?; Q1_SIG_END/, "        ; omitted sigmoid")
            .replace(/        ; Q2_SIG_START[\s\S]*?; Q2_SIG_END/, "        ; omitted sigmoid")
            .replace(/        ; Q3_SIG_START[\s\S]*?; Q3_SIG_END/, "        ; omitted sigmoid"),
    },
    {
        name: "wrong_sigmoid_sign",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "umov   %neg_log2e_u, -1.44269504",
            "umov   %neg_log2e_u, 1.44269504"
        ),
    },
    {
        name: "missing_bias",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; Q0_BIAS_START[\s\S]*?; Q0_BIAS_END/, "        ; omitted bias")
            .replace(/        ; Q1_BIAS_START[\s\S]*?; Q1_BIAS_END/, "        ; omitted bias")
            .replace(/        ; Q2_BIAS_START[\s\S]*?; Q2_BIAS_END/, "        ; omitted bias")
            .replace(/        ; Q3_BIAS_START[\s\S]*?; Q3_BIAS_END/, "        ; omitted bias"),
    },
    {
        name: "drop_last_n_tile",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p2, %n_start, N",
            "usetp.lt.u32 p2, %n_start, 192"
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
            "@p0     stg    [%bad_y + 512], %bad_val\n" +
            "        halt"
        ),
    },
];
