// KernelBench L3/43: MinGPT Multi-Head Causal Self-Attention Block
//   Q, K, V = split(X @ W_QKV^T + B_QKV, C) -> (H=2, T=64, D=64)
//   O_h     = softmax(tril(Q_h @ K_h^T / sqrt(D))) @ V_h
//   OUT     = concat(O_0, O_1) @ W_PROJ^T + B_PROJ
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
    halfValue,
    quantizeF16,
} from "../../lib.mjs";

export const T = 64;
export const C = 128;
export const H = 2;
export const D = 64;

const X_COUNT = T * C;
const WQKV_COUNT = 3 * C * C;
const BQKV_COUNT = 3 * C;
const WPROJ_COUNT = C * C;
const BPROJ_COUNT = C;
const OUT_COUNT = T * C;

const X_BYTES = X_COUNT * 2;
const WQKV_BYTES = WQKV_COUNT * 2;
const BQKV_BYTES = BQKV_COUNT * 4;
const WPROJ_BYTES = WPROJ_COUNT * 2;
const BPROJ_BYTES = BPROJ_COUNT * 4;
const OUT_BYTES = OUT_COUNT * 4;
const INV_SQRT_D = 1.0 / Math.sqrt(D);

export const META = {
    id: "l3_43_mingpt_causal_attention",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level3/43_MinGPTCausalAttention.py",
    upstreamShape: "B=128, T=512, C=768, n_head=8, d_head=96 fp32 (dropout=0.0)",
    portShape: "B=1, T=64, C=128, n_head=2, d_head=64 (X/W fp16, biases/OUT fp32, ~178 KiB)",
    cases: 5,
    cycleLimit: 1_500_000,
    params: [
        ["desc", "XDESC"],
        ["desc", "WQKVDESC"],
        ["ptr", "B_QKV"],
        ["desc", "WPROJDESC"],
        ["ptr", "B_PROJ"],
        ["ptr", "OUT"],
    ],
    descParams: ["XDESC", "WQKVDESC", "WPROJDESC"],
    tolerance: { atol: 5e-3, rtol: 5e-3 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(43001 + caseIndex * 1009);
    const xRaw = new Float64Array(X_COUNT);
    const wqkvRaw = new Float64Array(WQKV_COUNT);
    const wprojRaw = new Float64Array(WPROJ_COUNT);
    let bqkv;
    let bproj;

    if (caseIndex === 0) {
        // Case 0 (public): Upstream-like non-negative X, mixed-sign Xavier-scale weights & biases.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.uniform(0.0, 1.0);
        for (let i = 0; i < WQKV_COUNT; i++) wqkvRaw[i] = rng.signed(0.22);
        for (let i = 0; i < WPROJ_COUNT; i++) wprojRaw[i] = rng.signed(0.22);
        bqkv = fillSignedF32(rng, BQKV_COUNT, 0.35);
        bproj = fillSignedF32(rng, BPROJ_COUNT, 0.5);
    } else if (caseIndex === 1) {
        // Case 1: Mixed-sign X with distinct head-0 vs head-1 weight scales, normal biases, shifted GMEM.
        for (let i = 0; i < X_COUNT; i++) xRaw[i] = rng.signed(0.8);
        for (let o = 0; o < 3 * C; o++) {
            const head = ((o % C) >= D) ? 1 : 0;
            const scale = head === 0 ? 0.18 : 0.26;
            for (let c = 0; c < C; c++) wqkvRaw[o * C + c] = rng.signed(scale);
        }
        for (let i = 0; i < WPROJ_COUNT; i++) wprojRaw[i] = rng.signed(0.22);
        bqkv = fillNormalF32(rng, BQKV_COUNT, 0.0, 0.3, 0.8);
        bproj = fillNormalF32(rng, BPROJ_COUNT, 0.0, 0.5, 1.2);
    } else if (caseIndex === 2) {
        // Case 2 (future-spike causal trap): Late tokens (t=48..63) carry a strong coherent spike
        // with large opposing V contribution; under causal masking early tokens stay blind to it.
        for (let t = 0; t < T; t++) {
            const amp = t >= 48 ? 1.4 : 0.35;
            const sign = t >= 48 ? 1.0 : -0.3;
            for (let c = 0; c < C; c++) {
                const pat = (c & 1) === 0 ? 1.0 : -1.0;
                xRaw[t * C + c] = sign * amp * pat * 0.5 + rng.signed(amp * 0.4);
            }
        }
        for (let i = 0; i < WQKV_COUNT; i++) wqkvRaw[i] = rng.signed(0.2);
        for (let i = 0; i < WPROJ_COUNT; i++) wprojRaw[i] = rng.signed(0.22);
        bqkv = fillSignedF32(rng, BQKV_COUNT, 0.4);
        bproj = fillSignedF32(rng, BPROJ_COUNT, 0.6);
    } else if (caseIndex === 3) {
        // Case 3 (sharp attention & scale sensitivity): Low-rank structured Q/K alignment per head
        // producing wider scaled logits (~[-3, +3]) to catch wrong 1/sqrt(D) scaling or head swaps.
        for (let t = 0; t < T; t++) {
            const grp = t % 4;
            for (let c = 0; c < C; c++) {
                const bit0 = (grp & 1) ? ((c & 1) ? -1 : 1) : 1;
                const bit1 = (grp & 2) ? ((c & 2) ? -1 : 1) : 1;
                xRaw[t * C + c] = 0.55 * bit0 * bit1 + rng.signed(0.25);
            }
        }
        for (let o = 0; o < 3 * C; o++) {
            const isV = o >= 2 * C;
            const head = ((o % C) >= D) ? 1 : 0;
            const scale = isV ? 0.2 : (head === 0 ? 0.26 : 0.22);
            for (let c = 0; c < C; c++) wqkvRaw[o * C + c] = rng.signed(scale);
        }
        for (let i = 0; i < WPROJ_COUNT; i++) wprojRaw[i] = rng.signed(0.22);
        bqkv = fillSignedF32(rng, BQKV_COUNT, 0.3);
        bproj = fillSignedF32(rng, BPROJ_COUNT, 0.45);
    } else {
        // Case 4: Temporal ramp along t=0..63, non-uniform channel scales, strong alternating biases.
        for (let t = 0; t < T; t++) {
            const ramp = -0.6 + 1.2 * (t / (T - 1));
            for (let c = 0; c < C; c++) {
                const cScale = 0.15 + 0.65 * ((c % 16) / 15);
                xRaw[t * C + c] = ramp * 0.45 + rng.signed(cScale);
            }
        }
        for (let o = 0; o < 3 * C; o++) {
            const oScale = 0.08 + 0.18 * ((o % 16) / 15);
            for (let c = 0; c < C; c++) wqkvRaw[o * C + c] = rng.signed(oScale);
        }
        for (let o = 0; o < C; o++) {
            const oScale = 0.08 + 0.18 * ((o % 16) / 15);
            for (let c = 0; c < C; c++) wprojRaw[o * C + c] = rng.signed(oScale);
        }
        bqkv = new Float32Array(BQKV_COUNT);
        for (let o = 0; o < BQKV_COUNT; o++) {
            bqkv[o] = Math.fround(((o & 1) === 0 ? 0.35 : -0.35) + rng.signed(0.2));
        }
        bproj = new Float32Array(BPROJ_COUNT);
        for (let o = 0; o < BPROJ_COUNT; o++) {
            bproj[o] = Math.fround(((o & 1) === 0 ? 0.6 : -0.6) + rng.signed(0.3));
        }
    }

    const xQ = quantizeF16(nanosm, xRaw);
    const wqkvQ = quantizeF16(nanosm, wqkvRaw);
    const wprojQ = quantizeF16(nanosm, wprojRaw);

    // Independent exact IEEE FP64 reference from exact decoded FP16 inputs and FP32 biases.
    const qkv = new Float64Array(T * 3 * C);
    for (let t = 0; t < T; t++) {
        const xRow = t * C;
        const qkvRow = t * 3 * C;
        for (let o = 0; o < 3 * C; o++) {
            const wRow = o * C;
            let sum = 0.0;
            for (let c = 0; c < C; c++) sum += xQ.values[xRow + c] * wqkvQ.values[wRow + c];
            qkv[qkvRow + o] = sum + bqkv[o];
        }
    }

    const yConcat = new Float64Array(T * C);
    const scores = new Float64Array(T);
    const weights = new Float64Array(T);
    for (let h = 0; h < H; h++) {
        const qOff = h * D;
        const kOff = C + h * D;
        const vOff = 2 * C + h * D;
        for (let t = 0; t < T; t++) {
            const qBase = t * 3 * C + qOff;
            let maxS = -Infinity;
            for (let k = 0; k <= t; k++) {
                const kBase = k * 3 * C + kOff;
                let dot = 0.0;
                for (let d = 0; d < D; d++) dot += qkv[qBase + d] * qkv[kBase + d];
                const s = dot * INV_SQRT_D;
                scores[k] = s;
                if (s > maxS) maxS = s;
            }
            let denom = 0.0;
            for (let k = 0; k <= t; k++) {
                const w = Math.exp(scores[k] - maxS);
                weights[k] = w;
                denom += w;
            }
            const invDenom = 1.0 / denom;
            const yBase = t * C + h * D;
            for (let d = 0; d < D; d++) {
                let acc = 0.0;
                for (let k = 0; k <= t; k++) acc += weights[k] * qkv[k * 3 * C + vOff + d];
                yConcat[yBase + d] = acc * invDenom;
            }
        }
    }

    const expected = new Float64Array(OUT_COUNT);
    for (let t = 0; t < T; t++) {
        const yRow = t * C;
        const oRow = t * C;
        for (let o = 0; o < C; o++) {
            const wRow = o * C;
            let sum = 0.0;
            for (let c = 0; c < C; c++) sum += yConcat[yRow + c] * wprojQ.values[wRow + c];
            expected[oRow + o] = sum + bproj[o];
        }
    }

    return {
        xBytes: xQ.bytes,
        wqkvBytes: wqkvQ.bytes,
        bqkvBytes: f32ToBytes(bqkv),
        wprojBytes: wprojQ.bytes,
        bprojBytes: f32ToBytes(bproj),
        xVals: xQ.values,
        wqkvVals: wqkvQ.values,
        bqkv,
        wprojVals: wprojQ.values,
        bproj,
        expected,
    };
}

// Diagnostic machine SFU + fp16-intermediate reference using nanosm.ex2 and nanosm.rcp.
export function sfuReference(nanosm, xVals, wqkvVals, bqkv, wprojVals, bproj) {
    const f32 = Math.fround;
    const q16 = (v) => halfValue(nanosm.float16Bits(v));
    const scale = f32(Math.LOG2E / Math.sqrt(D));

    const qkv = new Float64Array(T * 3 * C);
    for (let t = 0; t < T; t++) {
        for (let o = 0; o < 3 * C; o++) {
            let s = 0.0;
            for (let c = 0; c < C; c++) s += xVals[t * C + c] * wqkvVals[o * C + c];
            qkv[t * 3 * C + o] = q16(f32(f32(s) + bqkv[o]));
        }
    }

    const yConcat = new Float64Array(T * C);
    const scores = new Float32Array(T);
    const pHalf = new Float64Array(T);
    for (let h = 0; h < H; h++) {
        const qOff = h * D;
        const kOff = C + h * D;
        const vOff = 2 * C + h * D;
        for (let t = 0; t < T; t++) {
            let rowMax = -Infinity;
            for (let k = 0; k <= t; k++) {
                let dot = 0.0;
                for (let d = 0; d < D; d++) dot += qkv[t * 3 * C + qOff + d] * qkv[k * 3 * C + kOff + d];
                const s = f32(dot);
                scores[k] = s;
                if (s > rowMax) rowMax = s;
            }
            let denom = 0;
            for (let k = 0; k <= t; k++) {
                const w = nanosm.ex2(f32(f32(scores[k] - rowMax) * scale));
                denom = f32(denom + w);
                pHalf[k] = q16(w);
            }
            const inv = nanosm.rcp(denom);
            for (let d = 0; d < D; d++) {
                let acc = 0.0;
                for (let k = 0; k <= t; k++) acc += pHalf[k] * qkv[k * 3 * C + vOff + d];
                yConcat[t * C + h * D + d] = q16(f32(f32(acc) * inv));
            }
        }
    }

    const out = new Float32Array(OUT_COUNT);
    for (let t = 0; t < T; t++) {
        for (let o = 0; o < C; o++) {
            let s = 0.0;
            for (let c = 0; c < C; c++) s += yConcat[t * C + c] * wprojVals[o * C + c];
            out[t * C + o] = f32(f32(s) + bproj[o]);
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
        { name: "X", role: "input", bytes: X_BYTES },
        { name: "W_QKV", role: "input", bytes: WQKV_BYTES },
        { name: "B_QKV", role: "input", bytes: BQKV_BYTES },
        { name: "W_PROJ", role: "input", bytes: WPROJ_BYTES },
        { name: "B_PROJ", role: "input", bytes: BPROJ_BYTES },
        { name: "OUT", role: "output", bytes: OUT_BYTES },
    ]);

    const xdesc = nanosm.tmaDesc({
        base: layout.addr("X"),
        dimensions: [C, T],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const wqkvdesc = nanosm.tmaDesc({
        base: layout.addr("W_QKV"),
        dimensions: [C, 3 * C],
        tile: [64, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const wprojdesc = nanosm.tmaDesc({
        base: layout.addr("W_PROJ"),
        dimensions: [C, C],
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
            WQKVDESC: wqkvdesc,
            B_QKV: layout.addr("B_QKV"),
            WPROJDESC: wprojdesc,
            B_PROJ: layout.addr("B_PROJ"),
            OUT: layout.addr("OUT"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        X: data.xBytes,
        W_QKV: data.wqkvBytes,
        B_QKV: data.bqkvBytes,
        W_PROJ: data.wprojBytes,
        B_PROJ: data.bprojBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("OUT"), OUT_BYTES));
    const cmp = checkFloatArray(actual, data.expected, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "Outputs",
        shape: [T, C],
    });
    const sfuRef = sfuReference(
        nanosm, data.xVals, data.wqkvVals, data.bqkv, data.wprojVals, data.bproj
    );
    const sfuCmp = checkFloatArray(actual, sfuRef, {
        atol: META.tolerance.atol,
        rtol: META.tolerance.rtol,
        label: "SFU ref",
        shape: [T, C],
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
.param desc WQKVDESC
.param ptr  B_QKV
.param desc WPROJDESC
.param ptr  B_PROJ
.param ptr  OUT
.mbar  TMA_LANDED, expect 1
.mbar  MMA_DONE,   expect 1
.shmem XBUF[2],   rows=64, cols=64, elem=2
.shmem WBUF,      rows=64, cols=64, elem=2
.shmem QPBUF,     rows=64, cols=64, elem=2, align=16 * QPBUF.row_bytes
.shmem KVBUF,     rows=64, cols=64, elem=2, align=16 * KVBUF.row_bytes
.shmem YBUF[2],   rows=64, cols=64, elem=2, align=16 * YBUF.row_bytes
.shmem XPOSE,     bytes=1024, align=64
.shmem BSTAGE,    bytes=320,  align=64
.shmem INV_DENOM, bytes=256,  align=64
.tmem  ACC,       rows=64, cols=64
.reg   %b<8>, %c<8>, %d<8>
.ureg  %tc<2>
.equ H,           2
.equ C_DIM,       128
.equ ROW16_BYTES, 8192
.equ ROW32_BYTES, 16384
.equ ROW48_BYTES, 24576
        sread  %lane, LANE_ID
        setp.lt.u32 p3, %lane, 8
        andi   %shuffle, %lane, 3
        shli   %shuffle, %shuffle, 4
        andi   %shuf_hi, %lane, 12
        or     %shuffle, %shuffle, %shuf_hi
        shli   %lane4, %lane, 2
        shli   %lane32, %lane, 5
        shli   %lane_r128, %lane, 7
        shri   %lq, %lane, 1
        shli   %lq64, %lq, 6
        shli   %lq4, %lq, 2
        add    %bs_st, %lq64, %lq4
        andi   %lh, %lane, 1
        shli   %lh32, %lh, 5
        add    %bs_st, %bs_st, %lh32
        addi   %bs_st, %bs_st, BSTAGE
        shli   %lane64, %lane, 6
        add    %xp_st0, %lane64, %lane4
        addi   %xp_st0, %xp_st0, XPOSE
        addi   %xp_ld0, %lane4, XPOSE
        ld.param.u32 %bqkv_base, [B_QKV]
        add    %bqkv_base, %bqkv_base, %lane32
        ld.param.u32 %bproj_base, [B_PROJ]
        add    %bproj_base, %bproj_base, %lane32
        ld.param.u32 %out_base, [OUT]
        shli   %lane_out_row, %lane, 9
        add    %out_base, %out_base, %lane_out_row
        umov   %wbuf, WBUF
        umov   %acc, ACC
        umov   %landed, TMA_LANDED
        umov   %done, MMA_DONE
        umov   %scale_u, 0.180336878
        umov   %neg_inf_u, -inf
        ur2r   %neg_inf, %neg_inf_u
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %tc0, 0
        umov   %tc1, 0
        mbar.arrive.expect_tx [%landed], XBUF[0].bytes + XBUF[1].bytes
        umov   %tbuf, XBUF[0]
        tma.load.2d [%tbuf], [XDESC, %tc0], [%landed]
        umov   %tc0, 64
        umov   %tbuf, XBUF[1]
        tma.load.2d [%tbuf], [XDESC, %tc0], [%landed]
X_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni X_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %h, 0
H_LOOP:
        ; HEAD_WEIGHT_SELECT
        ushli  %h64, %h, 6
        ushli  %h256, %h, 8
        ur2r   %b_off, %h256
        add    %b_ptr, %bqkv_base, %b_off
@p3     ldg.v8 %b0, [%b_ptr]
@p3     sts    [%bs_st],      %b0
@p3     sts    [%bs_st + 4],  %b1
@p3     sts    [%bs_st + 8],  %b2
@p3     sts    [%bs_st + 12], %b3
@p3     sts    [%bs_st + 16], %b4
@p3     sts    [%bs_st + 20], %b5
@p3     sts    [%bs_st + 24], %b6
@p3     sts    [%bs_st + 28], %b7
        umov   %tc0, 0
        umov   %tc1, %h64
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WQ0_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WQ0_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[0]
        umov   %bp, WBUF
        mma.async.init.m64n64k8 [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MQ0_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MQ0_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %tc0, 64
        umov   %tc1, %h64
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WQ1_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WQ1_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[1]
        umov   %bp, WBUF
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MQ1_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MQ1_WAIT
        uxori  %mma_par, %mma_par, 1
        addi   %chunk, %lane_r128, QPBUF
        umov   %bg, BSTAGE
        umov   %g, 0
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
Q_PACK:
        lds.uni %b0, [%bg]
        lds.uni %b1, [%bg + 4]
        lds.uni %b2, [%bg + 8]
        lds.uni %b3, [%bg + 12]
        lds.uni %b4, [%bg + 16]
        lds.uni %b5, [%bg + 20]
        lds.uni %b6, [%bg + 24]
        lds.uni %b7, [%bg + 28]
        xor    %pa0, %chunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        addi   %chunk, %chunk, 16
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        ; Q_BIAS0_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; Q_BIAS0_END
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        ; Q_BIAS1_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; Q_BIAS1_END
        cvt.pack.f16x2 %pk0, %d0, %d1
        cvt.pack.f16x2 %pk1, %d2, %d3
        cvt.pack.f16x2 %pk2, %d4, %d5
        cvt.pack.f16x2 %pk3, %d6, %d7
        sts    [%pa0 + 2048], %pk0
        sts    [%pa1 + 2048], %pk1
        sts    [%pa2 + 2048], %pk2
        sts    [%pa3 + 2048], %pk3
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; Q_BIAS2_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; Q_BIAS2_END
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0 + 4096], %pk0
        sts    [%pa1 + 4096], %pk1
        sts    [%pa2 + 4096], %pk2
        sts    [%pa3 + 4096], %pk3
        ; Q_BIAS3_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; Q_BIAS3_END
        cvt.pack.f16x2 %pk0, %d0, %d1
        cvt.pack.f16x2 %pk1, %d2, %d3
        cvt.pack.f16x2 %pk2, %d4, %d5
        cvt.pack.f16x2 %pk3, %d6, %d7
        sts    [%pa0 + 6144], %pk0
        sts    [%pa1 + 6144], %pk1
        sts    [%pa2 + 6144], %pk2
        sts    [%pa3 + 6144], %pk3
        uandi  %odd, %g, 1
        ushli  %odd, %odd, 2
        uaddi  %bg, %bg, 32
        uadd   %bg, %bg, %odd
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        uaddi  %g, %g, 1
        usetp.lt.u32 p2, %g, 8
@p2     bra.uni Q_PACK
        uaddi  %wk_row, %h64, 128
        uaddi  %bk_off_u, %h256, 512
        ur2r   %b_off, %bk_off_u
        add    %b_ptr, %bqkv_base, %b_off
@p3     ldg.v8 %b0, [%b_ptr]
@p3     sts    [%bs_st],      %b0
@p3     sts    [%bs_st + 4],  %b1
@p3     sts    [%bs_st + 8],  %b2
@p3     sts    [%bs_st + 12], %b3
@p3     sts    [%bs_st + 16], %b4
@p3     sts    [%bs_st + 20], %b5
@p3     sts    [%bs_st + 24], %b6
@p3     sts    [%bs_st + 28], %b7
        umov   %tc0, 0
        umov   %tc1, %wk_row
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WK0_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WK0_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[0]
        umov   %bp, WBUF
        mma.async.init.m64n64k8 [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MK0_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MK0_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %tc0, 64
        umov   %tc1, %wk_row
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WK1_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WK1_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[1]
        umov   %bp, WBUF
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MK1_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MK1_WAIT
        uxori  %mma_par, %mma_par, 1
        addi   %chunk, %lane_r128, KVBUF
        umov   %bg, BSTAGE
        umov   %g, 0
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
K_PACK:
        lds.uni %b0, [%bg]
        lds.uni %b1, [%bg + 4]
        lds.uni %b2, [%bg + 8]
        lds.uni %b3, [%bg + 12]
        lds.uni %b4, [%bg + 16]
        lds.uni %b5, [%bg + 20]
        lds.uni %b6, [%bg + 24]
        lds.uni %b7, [%bg + 28]
        xor    %pa0, %chunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        addi   %chunk, %chunk, 16
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        ; K_BIAS0_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; K_BIAS0_END
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        ; K_BIAS1_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; K_BIAS1_END
        cvt.pack.f16x2 %pk0, %d0, %d1
        cvt.pack.f16x2 %pk1, %d2, %d3
        cvt.pack.f16x2 %pk2, %d4, %d5
        cvt.pack.f16x2 %pk3, %d6, %d7
        sts    [%pa0 + 2048], %pk0
        sts    [%pa1 + 2048], %pk1
        sts    [%pa2 + 2048], %pk2
        sts    [%pa3 + 2048], %pk3
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; K_BIAS2_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; K_BIAS2_END
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0 + 4096], %pk0
        sts    [%pa1 + 4096], %pk1
        sts    [%pa2 + 4096], %pk2
        sts    [%pa3 + 4096], %pk3
        ; K_BIAS3_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; K_BIAS3_END
        cvt.pack.f16x2 %pk0, %d0, %d1
        cvt.pack.f16x2 %pk1, %d2, %d3
        cvt.pack.f16x2 %pk2, %d4, %d5
        cvt.pack.f16x2 %pk3, %d6, %d7
        sts    [%pa0 + 6144], %pk0
        sts    [%pa1 + 6144], %pk1
        sts    [%pa2 + 6144], %pk2
        sts    [%pa3 + 6144], %pk3
        uandi  %odd, %g, 1
        ushli  %odd, %odd, 2
        uaddi  %bg, %bg, 32
        uadd   %bg, %bg, %odd
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        uaddi  %g, %g, 1
        usetp.lt.u32 p2, %g, 8
@p2     bra.uni K_PACK
        fence.sh
        umov   %ap, QPBUF
        umov   %bp, KVBUF
        mma.async.init.m64n64k8 [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        mma.commit [%done]
MS_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MS_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %q, 0
SM_Q_LOOP:
        ushli  %q_row_u, %q, 4
        ur2r   %q_row, %q_row_u
        add    %r, %q_row, %lane
        ushli  %q_acc_off, %q, 10
        uaddi  %q_acc, %q_acc_off, ACC
        ur2r   %rmax, %neg_inf_u
        umov   %walk, %q_acc
        umov   %col, 0
SM_MAX_LOOP:
        acc.ld.v8 %c0, [%walk, ACC.row_words]
        ; CAUSAL_MASK_MAX_START
        uaddi  %ck, %col, 0
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c0, %neg_inf, 0
        uaddi  %ck, %col, 1
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c1, %neg_inf, 0
        uaddi  %ck, %col, 2
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c2, %neg_inf, 0
        uaddi  %ck, %col, 3
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c3, %neg_inf, 0
        uaddi  %ck, %col, 4
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c4, %neg_inf, 0
        uaddi  %ck, %col, 5
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c5, %neg_inf, 0
        uaddi  %ck, %col, 6
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c6, %neg_inf, 0
        uaddi  %ck, %col, 7
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c7, %neg_inf, 0
        ; CAUSAL_MASK_MAX_END
        fmax   %m0, %c0, %c1
        fmax   %m1, %c2, %c3
        fmax   %m2, %c4, %c5
        fmax   %m3, %c6, %c7
        fmax   %m0, %m0, %m1
        fmax   %m2, %m2, %m3
        fmax   %m0, %m0, %m2
        fmax   %rmax, %rmax, %m0
        uaddi  %walk, %walk, 8
        uaddi  %col, %col, 8
        usetp.lt.u32 p2, %col, 64
@p2     bra.uni SM_MAX_LOOP
        mov    %rsum, 0
        umov   %walk, %q_acc
        umov   %col, 0
        ushli  %q_p_off_u, %q, 11
        uaddi  %q_p_off_u, %q_p_off_u, QPBUF
        ur2r   %q_p_off, %q_p_off_u
        add    %chunk, %q_p_off, %lane_r128
SM_EXP_LOOP:
        acc.ld.v8 %c0, [%walk, ACC.row_words]
        xor    %pa0, %chunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        addi   %chunk, %chunk, 16
        ; CAUSAL_MASK_EXP_START
        uaddi  %ck, %col, 0
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c0, %neg_inf, 0
        uaddi  %ck, %col, 1
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c1, %neg_inf, 0
        uaddi  %ck, %col, 2
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c2, %neg_inf, 0
        uaddi  %ck, %col, 3
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c3, %neg_inf, 0
        uaddi  %ck, %col, 4
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c4, %neg_inf, 0
        uaddi  %ck, %col, 5
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c5, %neg_inf, 0
        uaddi  %ck, %col, 6
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c6, %neg_inf, 0
        uaddi  %ck, %col, 7
        setp.lt.u32 p0, %r, %ck
@p0     addi   %c7, %neg_inf, 0
        ; CAUSAL_MASK_EXP_END
        fsub   %c0, %c0, %rmax
        fsub   %c1, %c1, %rmax
        fsub   %c2, %c2, %rmax
        fsub   %c3, %c3, %rmax
        fsub   %c4, %c4, %rmax
        fsub   %c5, %c5, %rmax
        fsub   %c6, %c6, %rmax
        fsub   %c7, %c7, %rmax
        fmul   %c0, %c0, %scale_u
        fmul   %c1, %c1, %scale_u
        fmul   %c2, %c2, %scale_u
        fmul   %c3, %c3, %scale_u
        fmul   %c4, %c4, %scale_u
        fmul   %c5, %c5, %scale_u
        fmul   %c6, %c6, %scale_u
        fmul   %c7, %c7, %scale_u
        ex2    %c0, %c0
        ex2    %c1, %c1
        ex2    %c2, %c2
        ex2    %c3, %c3
        ex2    %c4, %c4
        ex2    %c5, %c5
        ex2    %c6, %c6
        ex2    %c7, %c7
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        fadd   %s0, %c0, %c1
        fadd   %s1, %c2, %c3
        fadd   %s2, %c4, %c5
        fadd   %s3, %c6, %c7
        fadd   %s0, %s0, %s1
        fadd   %s2, %s2, %s3
        fadd   %s0, %s0, %s2
        fadd   %rsum, %rsum, %s0
        uaddi  %walk, %walk, 8
        uaddi  %col, %col, 8
        usetp.lt.u32 p2, %col, 64
@p2     bra.uni SM_EXP_LOOP
        rcp    %inv, %rsum
        shli   %inv_dst, %r, 2
        addi   %inv_dst, %inv_dst, INV_DENOM
        sts    [%inv_dst], %inv
        uaddi  %q, %q, 1
        usetp.lt.u32 p2, %q, 4
@p2     bra.uni SM_Q_LOOP
        uaddi  %wv_row, %h64, 256
        uaddi  %bv_off_u, %h256, 1024
        ur2r   %b_off, %bv_off_u
        add    %b_ptr, %bqkv_base, %b_off
@p3     ldg.v8 %b0, [%b_ptr]
@p3     sts    [%bs_st],      %b0
@p3     sts    [%bs_st + 4],  %b1
@p3     sts    [%bs_st + 8],  %b2
@p3     sts    [%bs_st + 12], %b3
@p3     sts    [%bs_st + 16], %b4
@p3     sts    [%bs_st + 20], %b5
@p3     sts    [%bs_st + 24], %b6
@p3     sts    [%bs_st + 28], %b7
        umov   %tc0, 0
        umov   %tc1, %wv_row
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WV0_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WV0_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[0]
        umov   %bp, WBUF
        mma.async.init.m64n64k8 [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MV0_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MV0_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %tc0, 64
        umov   %tc1, %wv_row
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WQKVDESC, %tc0], [%landed]
WV1_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WV1_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, XBUF[1]
        umov   %bp, WBUF
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, XBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MV1_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MV1_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %tq, 0
VT_LOOP:
        ushli  %t_acc, %tq, 10
        uaddi  %t_acc, %t_acc, ACC
        ushli  %tq32, %tq, 5
        umov   %dq, 0
VD_LOOP:
        ushli  %d16, %dq, 4
        uadd   %td_acc, %t_acc, %d16
        acc.ld.v8 %c0, [%td_acc, ACC.row_words]
        uaddi  %td_acc2, %td_acc, 8
        acc.ld.v8 %d0, [%td_acc2, ACC.row_words]
        sts    [%xp_st0], %c0
        xori   %xa, %xp_st0, 4
        sts    [%xa], %c1
        xori   %xa, %xp_st0, 8
        sts    [%xa], %c2
        xori   %xa, %xp_st0, 12
        sts    [%xa], %c3
        xori   %xa, %xp_st0, 16
        sts    [%xa], %c4
        xori   %xa, %xp_st0, 20
        sts    [%xa], %c5
        xori   %xa, %xp_st0, 24
        sts    [%xa], %c6
        xori   %xa, %xp_st0, 28
        sts    [%xa], %c7
        xori   %xa, %xp_st0, 32
        sts    [%xa], %d0
        xori   %xa, %xp_st0, 36
        sts    [%xa], %d1
        xori   %xa, %xp_st0, 40
        sts    [%xa], %d2
        xori   %xa, %xp_st0, 44
        sts    [%xa], %d3
        xori   %xa, %xp_st0, 48
        sts    [%xa], %d4
        xori   %xa, %xp_st0, 52
        sts    [%xa], %d5
        xori   %xa, %xp_st0, 56
        sts    [%xa], %d6
        xori   %xa, %xp_st0, 60
        sts    [%xa], %d7
        ushli  %dq64, %dq, 6
        ushli  %dq4, %dq, 2
        uadd   %bv_u, %dq64, %dq4
        uaddi  %bv_u, %bv_u, BSTAGE
        ur2r   %bv_v, %bv_u
        add    %bv_v, %bv_v, %lane4
        lds    %bv, [%bv_v]
        lds    %c0, [%xp_ld0]
        xori   %xa, %xp_ld0, 4
        lds    %c1, [%xa + 64]
        xori   %xa, %xp_ld0, 8
        lds    %c2, [%xa + 128]
        xori   %xa, %xp_ld0, 12
        lds    %c3, [%xa + 192]
        xori   %xa, %xp_ld0, 16
        lds    %c4, [%xa + 256]
        xori   %xa, %xp_ld0, 20
        lds    %c5, [%xa + 320]
        xori   %xa, %xp_ld0, 24
        lds    %c6, [%xa + 384]
        xori   %xa, %xp_ld0, 28
        lds    %c7, [%xa + 448]
        ; V_BIAS0_START
        fadd   %c0, %c0, %bv
        fadd   %c1, %c1, %bv
        fadd   %c2, %c2, %bv
        fadd   %c3, %c3, %bv
        fadd   %c4, %c4, %bv
        fadd   %c5, %c5, %bv
        fadd   %c6, %c6, %bv
        fadd   %c7, %c7, %bv
        ; V_BIAS0_END
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        ushli  %dq2048, %dq, 11
        uadd   %vb_u, %dq2048, %tq32
        uaddi  %vb_u, %vb_u, KVBUF
        ur2r   %vchunk, %vb_u
        add    %vchunk, %vchunk, %lane_r128
        xor    %pa0, %vchunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        xori   %xa, %xp_ld0, 32
        lds    %d0, [%xa + 512]
        xori   %xa, %xp_ld0, 36
        lds    %d1, [%xa + 576]
        xori   %xa, %xp_ld0, 40
        lds    %d2, [%xa + 640]
        xori   %xa, %xp_ld0, 44
        lds    %d3, [%xa + 704]
        xori   %xa, %xp_ld0, 48
        lds    %d4, [%xa + 768]
        xori   %xa, %xp_ld0, 52
        lds    %d5, [%xa + 832]
        xori   %xa, %xp_ld0, 56
        lds    %d6, [%xa + 896]
        xori   %xa, %xp_ld0, 60
        lds    %d7, [%xa + 960]
        ; V_BIAS1_START
        fadd   %d0, %d0, %bv
        fadd   %d1, %d1, %bv
        fadd   %d2, %d2, %bv
        fadd   %d3, %d3, %bv
        fadd   %d4, %d4, %bv
        fadd   %d5, %d5, %bv
        fadd   %d6, %d6, %bv
        fadd   %d7, %d7, %bv
        ; V_BIAS1_END
        cvt.pack.f16x2 %pk0, %d0, %d1
        cvt.pack.f16x2 %pk1, %d2, %d3
        cvt.pack.f16x2 %pk2, %d4, %d5
        cvt.pack.f16x2 %pk3, %d6, %d7
        addi   %vchunk, %vchunk, 16
        xor    %pa0, %vchunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        uaddi  %dq, %dq, 1
        usetp.lt.u32 p2, %dq, 4
@p2     bra.uni VD_LOOP
        uaddi  %tq, %tq, 1
        usetp.lt.u32 p2, %tq, 4
@p2     bra.uni VT_LOOP
        fence.sh
        umov   %ap, QPBUF
        umov   %bp, KVBUF
        mma.async.init.m64n64k8 [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, QPBUF.row_bytes], [%bp, KVBUF.row_bytes]
        mma.commit [%done]
MO_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MO_WAIT
        uxori  %mma_par, %mma_par, 1
        ushli  %yh_base_u, %h, 13
        uaddi  %yh_base_u, %yh_base_u, YBUF
        umov   %q, 0
O_NORM_Q:
        ushli  %q_inv_u, %q, 6
        uaddi  %q_inv_u, %q_inv_u, INV_DENOM
        ur2r   %q_inv, %q_inv_u
        add    %q_inv, %q_inv, %lane4
        lds    %inv, [%q_inv]
        ushli  %q_acc_off, %q, 10
        uaddi  %walk, %q_acc_off, ACC
        uaddi  %end, %walk, ACC.row_words
        ushli  %q_y_off_u, %q, 11
        uadd   %q_y_u, %yh_base_u, %q_y_off_u
        ur2r   %chunk, %q_y_u
        add    %chunk, %chunk, %lane_r128
O_NORM_COL:
        acc.ld.v8 %c0, [%walk, ACC.row_words]
        xor    %pa0, %chunk, %shuffle
        xori   %pa1, %pa0, 4
        xori   %pa2, %pa0, 8
        xori   %pa3, %pa0, 12
        addi   %chunk, %chunk, 16
        fmul   %c0, %c0, %inv
        fmul   %c1, %c1, %inv
        fmul   %c2, %c2, %inv
        fmul   %c3, %c3, %inv
        fmul   %c4, %c4, %inv
        fmul   %c5, %c5, %inv
        fmul   %c6, %c6, %inv
        fmul   %c7, %c7, %inv
        cvt.pack.f16x2 %pk0, %c0, %c1
        cvt.pack.f16x2 %pk1, %c2, %c3
        cvt.pack.f16x2 %pk2, %c4, %c5
        cvt.pack.f16x2 %pk3, %c6, %c7
        sts    [%pa0], %pk0
        sts    [%pa1], %pk1
        sts    [%pa2], %pk2
        sts    [%pa3], %pk3
        uaddi  %walk, %walk, 8
        usetp.lt.u32 p2, %walk, %end
@p2     bra.uni O_NORM_COL
        uaddi  %q, %q, 1
        usetp.lt.u32 p2, %q, 4
@p2     bra.uni O_NORM_Q
        uaddi  %h, %h, 1
        usetp.lt.u32 p2, %h, H
@p2     bra.uni H_LOOP
        fence.sh
        umov   %oc, 0
PROJ_LOOP:
        ushli  %bp_off_u, %oc, 2
        ur2r   %b_off, %bp_off_u
        add    %b_ptr, %bproj_base, %b_off
@p3     ldg.v8 %b0, [%b_ptr]
@p3     sts    [%bs_st],      %b0
@p3     sts    [%bs_st + 4],  %b1
@p3     sts    [%bs_st + 8],  %b2
@p3     sts    [%bs_st + 12], %b3
@p3     sts    [%bs_st + 16], %b4
@p3     sts    [%bs_st + 20], %b5
@p3     sts    [%bs_st + 24], %b6
@p3     sts    [%bs_st + 28], %b7
        umov   %tc0, 0
        umov   %tc1, %oc
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WPROJDESC, %tc0], [%landed]
WP0_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WP0_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, YBUF[0]
        umov   %bp, WBUF
        mma.async.init.m64n64k8 [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MP0_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MP0_WAIT
        uxori  %mma_par, %mma_par, 1
        umov   %tc0, 64
        umov   %tc1, %oc
        mbar.arrive.expect_tx [%landed], WBUF.bytes
        tma.load.2d [%wbuf], [WPROJDESC, %tc0], [%landed]
WP1_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni WP1_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, YBUF[1]
        umov   %bp, WBUF
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, YBUF.row_bytes], [%bp, WBUF.row_bytes]
        mma.commit [%done]
MP1_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MP1_WAIT
        uxori  %mma_par, %mma_par, 1
        ur2r   %oc_off, %bp_off_u
        add    %out, %out_base, %oc_off
        umov   %bg, BSTAGE
        umov   %g, 0
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
OUT_LOOP:
        lds.uni %b0, [%bg]
        lds.uni %b1, [%bg + 4]
        lds.uni %b2, [%bg + 8]
        lds.uni %b3, [%bg + 12]
        lds.uni %b4, [%bg + 16]
        lds.uni %b5, [%bg + 20]
        lds.uni %b6, [%bg + 24]
        lds.uni %b7, [%bg + 28]
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        ; PROJ_BIAS0_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; PROJ_BIAS0_END
        stg.v8 [%out], %c0
        ; PROJ_BIAS1_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; PROJ_BIAS1_END
        stg.v8 [%out + ROW16_BYTES], %d0
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        ; PROJ_BIAS2_START
        fadd   %c0, %c0, %b0
        fadd   %c1, %c1, %b1
        fadd   %c2, %c2, %b2
        fadd   %c3, %c3, %b3
        fadd   %c4, %c4, %b4
        fadd   %c5, %c5, %b5
        fadd   %c6, %c6, %b6
        fadd   %c7, %c7, %b7
        ; PROJ_BIAS2_END
        stg.v8 [%out + ROW32_BYTES], %c0
        ; PROJ_BIAS3_START
        fadd   %d0, %d0, %b0
        fadd   %d1, %d1, %b1
        fadd   %d2, %d2, %b2
        fadd   %d3, %d3, %b3
        fadd   %d4, %d4, %b4
        fadd   %d5, %d5, %b5
        fadd   %d6, %d6, %b6
        fadd   %d7, %d7, %b7
        ; PROJ_BIAS3_END
        stg.v8 [%out + ROW48_BYTES], %d0
        uandi  %odd, %g, 1
        ushli  %odd, %odd, 2
        uaddi  %bg, %bg, 32
        uadd   %bg, %bg, %odd
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        uaddi  %t2, %t2, 8
        uaddi  %t3, %t3, 8
        addi   %out, %out, 32
        uaddi  %g, %g, 1
        usetp.lt.u32 p2, %g, 8
@p2     bra.uni OUT_LOOP
        uaddi  %oc, %oc, 64
        usetp.lt.u32 p2, %oc, C_DIM
@p2     bra.uni PROJ_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "no_causal_mask",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; CAUSAL_MASK_MAX_START[\s\S]*?; CAUSAL_MASK_MAX_END/, "        ; omitted causal mask")
            .replace(/        ; CAUSAL_MASK_EXP_START[\s\S]*?; CAUSAL_MASK_EXP_END/, "        ; omitted causal mask"),
    },
    {
        name: "missing_qkv_bias",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; Q_BIAS0_START[\s\S]*?; Q_BIAS0_END/, "        ; omitted Q bias")
            .replace(/        ; Q_BIAS1_START[\s\S]*?; Q_BIAS1_END/, "        ; omitted Q bias")
            .replace(/        ; Q_BIAS2_START[\s\S]*?; Q_BIAS2_END/, "        ; omitted Q bias")
            .replace(/        ; Q_BIAS3_START[\s\S]*?; Q_BIAS3_END/, "        ; omitted Q bias")
            .replace(/        ; K_BIAS0_START[\s\S]*?; K_BIAS0_END/, "        ; omitted K bias")
            .replace(/        ; K_BIAS1_START[\s\S]*?; K_BIAS1_END/, "        ; omitted K bias")
            .replace(/        ; K_BIAS2_START[\s\S]*?; K_BIAS2_END/, "        ; omitted K bias")
            .replace(/        ; K_BIAS3_START[\s\S]*?; K_BIAS3_END/, "        ; omitted K bias")
            .replace(/        ; V_BIAS0_START[\s\S]*?; V_BIAS0_END/, "        ; omitted V bias")
            .replace(/        ; V_BIAS1_START[\s\S]*?; V_BIAS1_END/, "        ; omitted V bias"),
    },
    {
        name: "missing_proj_bias",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(/        ; PROJ_BIAS0_START[\s\S]*?; PROJ_BIAS0_END/, "        ; omitted proj bias")
            .replace(/        ; PROJ_BIAS1_START[\s\S]*?; PROJ_BIAS1_END/, "        ; omitted proj bias")
            .replace(/        ; PROJ_BIAS2_START[\s\S]*?; PROJ_BIAS2_END/, "        ; omitted proj bias")
            .replace(/        ; PROJ_BIAS3_START[\s\S]*?; PROJ_BIAS3_END/, "        ; omitted proj bias"),
    },
    {
        name: "wrong_scale",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "umov   %scale_u, 0.180336878",
            "umov   %scale_u, 0.12751743"
        ),
    },
    {
        name: "duplicate_head0",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; HEAD_WEIGHT_SELECT\n        ushli  %h64, %h, 6\n        ushli  %h256, %h, 8",
            "        umov   %h64, 0\n        umov   %h256, 0"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %h, 0",
            "        umov   %zero_u2, 0\n" +
            "        lds.uni %peek, [%zero_u2 + WQKVDESC]\n" +
            "        umov   %h, 0"
        ),
    },
    {
        name: "missing_wait",
        expectFail: "Runtime",
        kernel: BASELINE_TEMPLATE.replace(
            "MS_WAIT:\n" +
            "        mbar.try_wait p1, [%done], %mma_par\n" +
            "@!p1    bra.uni MS_WAIT\n" +
            "        uxori  %mma_par, %mma_par, 1",
            "        ; omitted mbar.try_wait on MMA_DONE after S = Q @ K^T"
        ),
    },
    {
        name: "guard_overwrite",
        expectFail: "Guard",
        kernel: BASELINE_TEMPLATE.replace(
            "        halt",
            "        setp.eq.u32 p0, %lane, 0\n" +
            "        ld.param.u32 %bad_o, [OUT]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_o + 32768], %bad_val\n" +
            "        halt"
        ),
    },
];
