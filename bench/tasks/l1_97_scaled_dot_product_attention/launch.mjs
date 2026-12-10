// KernelBench L1/97: Scaled Dot-Product Attention (non-causal)
// Pure ES module (no node:* imports): runs in both Node and browser Playground.

import {
    allocLayout,
    bytesToF32,
    checkFloatArray,
    checkOpaqueDescriptors,
    checkSignature,
    createRng,
    halfValue,
    quantizeF16,
} from "../../lib.mjs";

export const H = 2;
export const S_Q = 64;
export const S_KV = 256;
export const D = 128;
const Q_COUNT = H * S_Q * D;
const KV_COUNT = H * S_KV * D;
const Q_BYTES = Q_COUNT * 2;
const K_BYTES = KV_COUNT * 2;
const V_BYTES = KV_COUNT * 2;
const O_BYTES = Q_COUNT * 4;
const INV_SQRT_D = 1.0 / Math.sqrt(D);

export const META = {
    id: "l1_97_scaled_dot_product_attention",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/97_ScaledDotProductAttention.py",
    upstreamShape: "(32, 32, 512, 1024) fp32, non-causal",
    portShape: "H=2, S_q=64, S_kv=256, D=128 (Q/K/V fp16, O fp32, 352 KiB)",
    cases: 5,
    cycleLimit: 1_500_000,
    params: [
        ["desc", "QDESC"],
        ["desc", "KDESC"],
        ["desc", "VDESC"],
        ["ptr", "O"],
    ],
    descParams: ["QDESC", "KDESC", "VDESC"],
    tolerance: { atol: 5e-4, rtol: 5e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(9701 + caseIndex * 1009);
    const qRaw = new Float64Array(Q_COUNT);
    const kRaw = new Float64Array(KV_COUNT);
    const vRaw = new Float64Array(KV_COUNT);

    if (caseIndex === 0) {
        // Case 0 (public): Dense random Uniform[-0.5, 0.5], distinct per head.
        for (let i = 0; i < Q_COUNT; i++) qRaw[i] = rng.signed(0.5);
        for (let i = 0; i < KV_COUNT; i++) kRaw[i] = rng.signed(0.5);
        for (let i = 0; i < KV_COUNT; i++) vRaw[i] = rng.signed(0.5);
    } else if (caseIndex === 1) {
        // Case 1: Higher variance Uniform[-1, 1], with head 1 distinct scale and bias.
        for (let h = 0; h < H; h++) {
            const qScale = h === 0 ? 1.0 : 0.7;
            const kScale = h === 0 ? 1.0 : 1.2;
            const vBias = h === 0 ? 0.0 : 0.35;
            for (let q = 0; q < S_Q; q++) {
                const base = (h * S_Q + q) * D;
                for (let d = 0; d < D; d++) qRaw[base + d] = rng.signed(qScale);
            }
            for (let k = 0; k < S_KV; k++) {
                const base = (h * S_KV + k) * D;
                for (let d = 0; d < D; d++) {
                    kRaw[base + d] = rng.signed(kScale);
                    vRaw[base + d] = vBias + rng.signed(1.0);
                }
            }
        }
    } else if (caseIndex === 2) {
        // Case 2 (human-checkable zero-key mean case): K = 0 everywhere; every query in head h
        // must produce the exact componentwise mean of V[h], with distinct head 0 / head 1 means.
        for (let i = 0; i < Q_COUNT; i++) qRaw[i] = rng.signed(1.0);
        // kRaw stays all zeros.
        for (let h = 0; h < H; h++) {
            const headBias = h === 0 ? 0.3 : -0.45;
            for (let k = 0; k < S_KV; k++) {
                const base = (h * S_KV + k) * D;
                const rowWave = ((k % 16) - 7.5) * 0.04;
                for (let d = 0; d < D; d++) {
                    const sign = h === 0 ? 1.0 : -1.0;
                    vRaw[base + d] = headBias + sign * (rowWave + rng.signed(0.6));
                }
            }
        }
    } else if (caseIndex === 3) {
        // Case 3 (late dominant key case): strongest matching key in the very last KV block
        // (k = 255 for head 0, k = 254 for head 1) with scaled score ~8 and opposite-sign value,
        // catching dropped last KV block or missing O rescaling on kb > 0.
        for (let h = 0; h < H; h++) {
            const domKey = h === 0 ? 255 : 254;
            const pattern = new Float64Array(D);
            for (let d = 0; d < D; d++) pattern[d] = ((d + h) & 1) === 0 ? 1.0 : -1.0;

            for (let q = 0; q < S_Q; q++) {
                const base = (h * S_Q + q) * D;
                for (let d = 0; d < D; d++) {
                    qRaw[base + d] = 0.85 * pattern[d] + rng.signed(0.08);
                }
            }
            for (let k = 0; k < S_KV; k++) {
                const base = (h * S_KV + k) * D;
                if (k === domKey) {
                    for (let d = 0; d < D; d++) {
                        kRaw[base + d] = 0.85 * pattern[d];
                        vRaw[base + d] = (h === 0 ? 1.0 : -1.0) * (0.6 + rng.uniform(0.0, 0.8));
                    }
                } else {
                    for (let d = 0; d < D; d++) {
                        kRaw[base + d] = rng.signed(0.25);
                        vRaw[base + d] = (h === 0 ? -1.0 : 1.0) * (0.2 + rng.uniform(0.0, 0.8));
                    }
                }
            }
        }
    } else {
        // Case 4: Extreme mixed-sign logits across all 4 blocks and both heads
        // (per-row random dominant block in 0..3, wide dynamic range).
        for (let h = 0; h < H; h++) {
            const domKeys = h === 0 ? [17, 83, 149, 215] : [41, 107, 173, 239];
            // 4 mutually orthogonal Walsh-like directions across D = 128.
            const templates = Array.from({ length: 4 }, (_, b) => {
                const v = new Float64Array(D);
                for (let d = 0; d < D; d++) {
                    const bit0 = (b & 1) ? ((d & 1) ? -1 : 1) : 1;
                    const bit1 = (b & 2) ? ((d & 2) ? -1 : 1) : 1;
                    v[d] = bit0 * bit1;
                }
                return v;
            });

            for (let k = 0; k < S_KV; k++) {
                const base = (h * S_KV + k) * D;
                const b = Math.floor(k / 64);
                for (let d = 0; d < D; d++) {
                    kRaw[base + d] = rng.signed(0.35);
                    vRaw[base + d] = (b - 1.5) * 0.4 + rng.signed(0.8);
                }
            }
            for (let b = 0; b < 4; b++) {
                const kBase = (h * S_KV + domKeys[b]) * D;
                for (let d = 0; d < D; d++) {
                    kRaw[kBase + d] = 0.9 * templates[b][d];
                    vRaw[kBase + d] = (h === 0 ? 1.0 : -1.0) * (0.5 + 0.3 * b) + rng.signed(0.4);
                }
            }
            for (let q = 0; q < S_Q; q++) {
                const base = (h * S_Q + q) * D;
                const domBlock = rng.int(0, 4);
                const antiBlock = (domBlock + 2) & 3;
                const amp = 0.6 + 0.5 * rng.uniform(0, 1);
                for (let d = 0; d < D; d++) {
                    qRaw[base + d] = amp * templates[domBlock][d] - 0.35 * templates[antiBlock][d] + rng.signed(0.1);
                }
            }
        }
    }

    const qQ = quantizeF16(nanosm, qRaw);
    const kQ = quantizeF16(nanosm, kRaw);
    const vQ = quantizeF16(nanosm, vRaw);

    // Independent exact FP64 attention reference from exact decoded FP16 inputs.
    const expected = new Float64Array(Q_COUNT);
    const scores = new Float64Array(S_KV);
    const weights = new Float64Array(S_KV);
    for (let h = 0; h < H; h++) {
        for (let q = 0; q < S_Q; q++) {
            const qBase = (h * S_Q + q) * D;
            let maxS = -Infinity;
            for (let k = 0; k < S_KV; k++) {
                const kBase = (h * S_KV + k) * D;
                let dot = 0.0;
                for (let d = 0; d < D; d++) {
                    dot += qQ.values[qBase + d] * kQ.values[kBase + d];
                }
                const s = dot * INV_SQRT_D;
                scores[k] = s;
                if (s > maxS) maxS = s;
            }
            let denom = 0.0;
            for (let k = 0; k < S_KV; k++) {
                const w = Math.exp(scores[k] - maxS);
                weights[k] = w;
                denom += w;
            }
            const invDenom = 1.0 / denom;
            for (let d = 0; d < D; d++) {
                let acc = 0.0;
                for (let k = 0; k < S_KV; k++) {
                    acc += weights[k] * vQ.values[(h * S_KV + k) * D + d];
                }
                expected[qBase + d] = acc * invDenom;
            }
        }
    }

    return {
        qBytes: qQ.bytes,
        kBytes: kQ.bytes,
        vBytes: vQ.bytes,
        qVals: qQ.values,
        kVals: kQ.values,
        vVals: vQ.values,
        expected,
    };
}

// Diagnostic machine SFU reference using nanosm.ex2 and nanosm.rcp (with fp16 P staging).
export function sfuReference(nanosm, qVals, kVals, vVals) {
    const f32 = Math.fround;
    const scale = f32(Math.LOG2E / Math.sqrt(D));
    const out = new Float32Array(Q_COUNT);
    const scores = new Float32Array(S_KV);
    const pHalf = new Float64Array(S_KV);

    for (let h = 0; h < H; h++) {
        for (let q = 0; q < S_Q; q++) {
            const qBase = (h * S_Q + q) * D;
            let rowMax = -Infinity;
            for (let k = 0; k < S_KV; k++) {
                const kBase = (h * S_KV + k) * D;
                let dot = 0.0;
                for (let d = 0; d < D; d++) dot += qVals[qBase + d] * kVals[kBase + d];
                const s = f32(dot);
                scores[k] = s;
                if (s > rowMax) rowMax = s;
            }
            let denom = 0;
            for (let k = 0; k < S_KV; k++) {
                const w = nanosm.ex2(f32(f32(scores[k] - rowMax) * scale));
                denom = f32(denom + w);
                pHalf[k] = halfValue(nanosm.float16Bits(w));
            }
            const inv = nanosm.rcp(denom);
            for (let d = 0; d < D; d++) {
                let acc = 0.0;
                for (let k = 0; k < S_KV; k++) {
                    acc += pHalf[k] * vVals[(h * S_KV + k) * D + d];
                }
                out[qBase + d] = f32(f32(acc) * inv);
            }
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
    const data = makeCase(nanosm, caseIndex);
    const layout = allocLayout(caseIndex, [
        { name: "Q", role: "input", bytes: Q_BYTES },
        { name: "K", role: "input", bytes: K_BYTES },
        { name: "V", role: "input", bytes: V_BYTES },
        { name: "O", role: "output", bytes: O_BYTES },
    ]);

    const qdesc = nanosm.tmaDesc({
        base: layout.addr("Q"),
        dimensions: [D, S_Q, H],
        tile: [64, 32],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const kdesc = nanosm.tmaDesc({
        base: layout.addr("K"),
        dimensions: [D, S_KV, H],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const vdesc = nanosm.tmaDesc({
        base: layout.addr("V"),
        dimensions: [D, S_KV, H],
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
            QDESC: qdesc,
            KDESC: kdesc,
            VDESC: vdesc,
            O: layout.addr("O"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        Q: data.qBytes,
        K: data.kBytes,
        V: data.vBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("O"), O_BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [H, S_Q, D],
    });
    const sfuRef = sfuReference(nanosm, data.qVals, data.kVals, data.vVals);
    const sfuCmp = checkFloatArray(actual, sfuRef, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "SFU ref",
        shape: [H, S_Q, D],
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

const BASELINE_TEMPLATE = `.warps 2
.param desc QDESC
.param desc KDESC
.param desc VDESC
.param ptr  O
.mbar  TMA_LANDED, expect 1
.mbar  S_READY,    expect 1
.mbar  P_READY,    expect 2
.mbar  O_DONE,     expect 1
.mbar  TILE_DONE,  expect 2
.shmem QBUF[2], rows=32, cols=64, elem=2
.shmem KBUF[2], rows=64, cols=64, elem=2
.shmem VBUF[2], rows=64, cols=64, elem=2
.shmem PBUF,    rows=32, cols=64, elem=2, align=16 * PBUF.row_bytes
.tmem  S,       rows=32, cols=64
.tmem  OACC[2], rows=32, cols=64
.reg   %col<8>
.ureg  %c<3>
.equ H,           2
.equ S_Q,         64
.equ KV_BLOCKS,   4
        usread %warp, WARP_ID
        sread  %lane, LANE_ID
        ushli  %w_row_u, %warp, 4
        ur2r   %w_row, %w_row_u
        add    %local_row, %w_row, %lane
        ushli  %rows_words, %w_row_u, log2(S.row_words)
        uaddi  %s_rows, %rows_words, S
        uaddi  %o0_rows, %rows_words, OACC[0]
        uaddi  %o1_rows, %rows_words, OACC[1]
        shli   %p_row, %local_row, log2(PBUF.row_bytes)
        addi   %p_row, %p_row, PBUF
        andi   %shuffle, %lane, 3
        shli   %shuffle, %shuffle, 4
        andi   %shuf_hi, %lane, 12
        or     %shuffle, %shuffle, %shuf_hi
        ld.param.u32 %o_param, [O]
        shli   %local_row_bytes, %local_row, 9
        add    %o_lane_base, %o_param, %local_row_bytes
        umov   %scale_u, 0.12751743
        umov   %neg_inf_u, -inf
        umov   %tma_par,  0
        umov   %s_par,    0
        umov   %p_par,    0
        umov   %o_par,    0
        umov   %tile_par, 0
        umov   %h, 0
H_LOOP:
        umov   %q0, 0
Q_LOOP:
        usetp.eq.u32 p0, %warp, 0
@!p0    bra.uni AFTER_Q_LOAD
        umov   %bar, TMA_LANDED
        umov   %c0, 0
        umov   %c1, %q0
        umov   %c2, %h
        mbar.arrive.expect_tx [%bar], QBUF[0].bytes + QBUF[1].bytes
        umov   %tbuf, QBUF[0]
        tma.load.3d [%tbuf], [QDESC, %c0], [%bar]
        umov   %c0, 64
        umov   %tbuf, QBUF[1]
        tma.load.3d [%tbuf], [QDESC, %c0], [%bar]
Q_WAIT:
        mbar.try_wait p1, [%bar], %tma_par
@!p1    bra.uni Q_WAIT
        uxori  %tma_par, %tma_par, 1
AFTER_Q_LOAD:
        ur2r   %max, %neg_inf_u
        mov    %denom, 0
        umov   %kb, 0
KB_LOOP:
        usetp.eq.u32 p0, %warp, 0
@!p0    bra.uni S_WAIT_PRE
        umov   %bar, TMA_LANDED
        ushli  %k0, %kb, 6
        umov   %c0, 0
        umov   %c1, %k0
        umov   %c2, %h
        mbar.arrive.expect_tx [%bar], KBUF[0].bytes + KBUF[1].bytes
        umov   %tbuf, KBUF[0]
        tma.load.3d [%tbuf], [KDESC, %c0], [%bar]
        umov   %c0, 64
        umov   %tbuf, KBUF[1]
        tma.load.3d [%tbuf], [KDESC, %c0], [%bar]
K_WAIT:
        mbar.try_wait p1, [%bar], %tma_par
@!p1    bra.uni K_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %acc, S
        umov   %ap, QBUF[0]
        umov   %bp, KBUF[0]
        mma.async.init.m32n64k8 [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        umov   %ap, QBUF[1]
        umov   %bp, KBUF[1]
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, QBUF.row_bytes], [%bp, KBUF.row_bytes]
        umov   %bar, S_READY
        mma.commit [%bar]
S_WAIT_PRE:
        umov   %bar, S_READY
S_WAIT:
        mbar.try_wait p1, [%bar], %s_par
@!p1    bra.uni S_WAIT
        uxori  %s_par, %s_par, 1
        ur2r   %bmax, %neg_inf_u
        umov   %walk, %s_rows
        uaddi  %end, %s_rows, S.row_words
ROW_MAX:
        acc.ld.v8 %col0, [%walk, S.row_words]
        fmax   %t0, %col0, %col1
        fmax   %t1, %col2, %col3
        fmax   %t2, %col4, %col5
        fmax   %t3, %col6, %col7
        fmax   %t0, %t0, %t1
        fmax   %t2, %t2, %t3
        fmax   %t0, %t0, %t2
        fmax   %bmax, %bmax, %t0
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni ROW_MAX
        fmax   %m_new, %max, %bmax
        usetp.eq.u32 p2, %kb, 0
@p2     bra.uni SKIP_RESCALE
        fsub   %diff, %max, %m_new
        fmul   %diff, %diff, %scale_u
        ex2    %alpha, %diff
        fmul   %denom, %denom, %alpha
        ; O_RESCALE_START
        addi   %alpha_a, %alpha, 0
        addi   %alpha_b, %alpha, 0
        umov   %walk, %o0_rows
        uaddi  %end, %o0_rows, OACC.row_words
RESCALE_O0:
        acc.ld.v8 %col0, [%walk, OACC.row_words]
        fmul   %col0, %col0, %alpha_a
        fmul   %col1, %col1, %alpha_a
        fmul   %col2, %col2, %alpha_b
        fmul   %col3, %col3, %alpha_a
        fmul   %col4, %col4, %alpha_a
        fmul   %col5, %col5, %alpha_b
        fmul   %col6, %col6, %alpha_a
        fmul   %col7, %col7, %alpha_a
        acc.st.v8 [%walk, OACC.row_words], %col0
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni RESCALE_O0
        umov   %walk, %o1_rows
        uaddi  %end, %o1_rows, OACC.row_words
RESCALE_O1:
        acc.ld.v8 %col0, [%walk, OACC.row_words]
        fmul   %col0, %col0, %alpha_a
        fmul   %col1, %col1, %alpha_a
        fmul   %col2, %col2, %alpha_b
        fmul   %col3, %col3, %alpha_a
        fmul   %col4, %col4, %alpha_a
        fmul   %col5, %col5, %alpha_b
        fmul   %col6, %col6, %alpha_a
        fmul   %col7, %col7, %alpha_a
        acc.st.v8 [%walk, OACC.row_words], %col0
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni RESCALE_O1
        ; O_RESCALE_END
SKIP_RESCALE:
        addi   %max, %m_new, 0
        addi   %max_a, %m_new, 0
        addi   %max_b, %m_new, 0
        mov    %bsum, 0
        umov   %walk, %s_rows
        uaddi  %end, %s_rows, S.row_words
        addi   %chunk, %p_row, 0
MAKE_P:
        acc.ld.v8 %col0, [%walk, S.row_words]
        xor    %pa0, %chunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        addi   %chunk, %chunk, 16
        fsub   %col0, %col0, %max_a
        fsub   %col1, %col1, %max_a
        fsub   %col2, %col2, %max_b
        fsub   %col3, %col3, %max_a
        fsub   %col4, %col4, %max_a
        fsub   %col5, %col5, %max_b
        fsub   %col6, %col6, %max_a
        fsub   %col7, %col7, %max_a
        fmul   %col0, %col0, %scale_u
        fmul   %col1, %col1, %scale_u
        fmul   %col2, %col2, %scale_u
        fmul   %col3, %col3, %scale_u
        fmul   %col4, %col4, %scale_u
        fmul   %col5, %col5, %scale_u
        fmul   %col6, %col6, %scale_u
        fmul   %col7, %col7, %scale_u
        ex2    %col0, %col0
        ex2    %col1, %col1
        ex2    %col2, %col2
        ex2    %col3, %col3
        ex2    %col4, %col4
        ex2    %col5, %col5
        ex2    %col6, %col6
        ex2    %col7, %col7
        cvt.pack.f16x2 %pk0, %col0, %col1
        cvt.pack.f16x2 %pk1, %col2, %col3
        cvt.pack.f16x2 %pk2, %col4, %col5
        cvt.pack.f16x2 %pk3, %col6, %col7
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        fadd   %s0, %col0, %col1
        fadd   %s1, %col2, %col3
        fadd   %s2, %col4, %col5
        fadd   %s3, %col6, %col7
        fadd   %s0, %s0, %s1
        fadd   %s2, %s2, %s3
        fadd   %s0, %s0, %s2
        fadd   %bsum, %bsum, %s0
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni MAKE_P
        fadd   %denom, %denom, %bsum
        umov   %bar, P_READY
        mbar.arrive [%bar]
        usetp.eq.u32 p0, %warp, 0
@!p0    bra.uni O_WAIT_PRE
P_WAIT:
        mbar.try_wait p1, [%bar], %p_par
@!p1    bra.uni P_WAIT
        uxori  %p_par, %p_par, 1
        umov   %bar, TMA_LANDED
        ushli  %k0, %kb, 6
        umov   %c0, 0
        umov   %c1, %k0
        umov   %c2, %h
        mbar.arrive.expect_tx [%bar], VBUF[0].bytes + VBUF[1].bytes
        umov   %tbuf, VBUF[0]
        tma.load.3d [%tbuf], [VDESC, %c0], [%bar]
        umov   %c0, 64
        umov   %tbuf, VBUF[1]
        tma.load.3d [%tbuf], [VDESC, %c0], [%bar]
V_WAIT:
        mbar.try_wait p1, [%bar], %tma_par
@!p1    bra.uni V_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %acc, OACC[0]
        umov   %ap, PBUF
        umov   %bp, VBUF[0]
        usetp.eq.u32 p2, %kb, 0
@p2     bra.uni O0_INIT
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        bra.uni O0_REST
O0_INIT:
        mma.async.init.m32n64k8 [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
O0_REST:
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        umov   %acc, OACC[1]
        umov   %ap, PBUF
        umov   %bp, VBUF[1]
        usetp.eq.u32 p2, %kb, 0
@p2     bra.uni O1_INIT
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        bra.uni O1_REST
O1_INIT:
        mma.async.init.m32n64k8 [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
O1_REST:
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, PBUF.row_bytes], [%bp, VBUF.row_bytes]
        umov   %bar, O_DONE
        mma.commit [%bar]
O_WAIT_PRE:
        umov   %bar, O_DONE
O_WAIT:
        mbar.try_wait p1, [%bar], %o_par
@!p1    bra.uni O_WAIT
        uxori  %o_par, %o_par, 1
        uaddi  %kb, %kb, 1
        usetp.lt.u32 p2, %kb, KV_BLOCKS
@p2     bra.uni KB_LOOP
        rcp    %inv, %denom
        addi   %inv_a, %inv, 0
        addi   %inv_b, %inv, 0
        ushli  %h_bytes, %h, 15
        ushli  %q_bytes, %q0, 9
        uadd   %hq_bytes_u, %h_bytes, %q_bytes
        ur2r   %hq_bytes, %hq_bytes_u
        add    %out_ptr, %o_lane_base, %hq_bytes
        umov   %walk, %o0_rows
        uaddi  %end, %o0_rows, OACC.row_words
OUT_O0:
        acc.ld.v8 %col0, [%walk, OACC.row_words]
        fmul   %col0, %col0, %inv_a
        fmul   %col1, %col1, %inv_a
        fmul   %col2, %col2, %inv_b
        fmul   %col3, %col3, %inv_a
        fmul   %col4, %col4, %inv_a
        fmul   %col5, %col5, %inv_b
        fmul   %col6, %col6, %inv_a
        fmul   %col7, %col7, %inv_a
        stg.v8 [%out_ptr], %col0
        addi   %out_ptr, %out_ptr, 32
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni OUT_O0
        umov   %walk, %o1_rows
        uaddi  %end, %o1_rows, OACC.row_words
OUT_O1:
        acc.ld.v8 %col0, [%walk, OACC.row_words]
        fmul   %col0, %col0, %inv_a
        fmul   %col1, %col1, %inv_a
        fmul   %col2, %col2, %inv_b
        fmul   %col3, %col3, %inv_a
        fmul   %col4, %col4, %inv_a
        fmul   %col5, %col5, %inv_b
        fmul   %col6, %col6, %inv_a
        fmul   %col7, %col7, %inv_a
        stg.v8 [%out_ptr], %col0
        addi   %out_ptr, %out_ptr, 32
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni OUT_O1
        umov   %bar, TILE_DONE
        mbar.arrive [%bar]
TILE_WAIT:
        mbar.try_wait p1, [%bar], %tile_par
@!p1    bra.uni TILE_WAIT
        uxori  %tile_par, %tile_par, 1
        uaddi  %q0, %q0, 32
        usetp.lt.u32 p2, %q0, S_Q
@p2     bra.uni Q_LOOP
        uaddi  %h, %h, 1
        usetp.lt.u32 p2, %h, H
@p2     bra.uni H_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "wrong_scale",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "umov   %scale_u, 0.12751743",
            "umov   %scale_u, 0.180336878"
        ),
    },
    {
        name: "drop_last_kv_block",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p2, %kb, KV_BLOCKS",
            "usetp.lt.u32 p2, %kb, 3"
        ),
    },
    {
        name: "no_o_rescale",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            /        ; O_RESCALE_START[\s\S]*?; O_RESCALE_END/,
            "        ; omitted O[0] and O[1] rescaling by alpha on kb > 0"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %h, 0",
            "        umov   %zero_u, 0\n" +
            "        lds.uni %peek, [%zero_u + QDESC]\n" +
            "        umov   %h, 0"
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
            "        ld.param.u32 %bad_o, [O]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_o + 65536], %bad_val\n" +
            "SKIP_GUARD_BUG:\n" +
            "        halt"
        ),
    },
];
