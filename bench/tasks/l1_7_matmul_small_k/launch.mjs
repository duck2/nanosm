// KernelBench L1/7: Matmul with small K dimension (C = A @ B)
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

export const M = 128;
export const N = 128;
export const K = 64;
const A_BYTES = M * K * 2;
const B_BYTES = K * N * 2;
const C_BYTES = M * N * 4;

export const META = {
    id: "l1_7_matmul_small_k",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/7_Matmul_with_small_K_dimension_.py",
    upstreamShape: "M=32768, N=32768, K=64 fp32",
    portShape: "M=128, N=128, K=64 (A, B fp16, C fp32, 96 KiB)",
    cases: 5,
    cycleLimit: 500_000,
    params: [
        ["desc", "ADESC"],
        ["desc", "BDESC"],
        ["ptr", "C"],
    ],
    descParams: ["ADESC", "BDESC"],
    tolerance: { atol: 2e-4, rtol: 5e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(7001 + caseIndex * 1009);
    const aRaw = new Float64Array(M * K);
    const bRaw = new Float64Array(K * N);

    if (caseIndex === 0) {
        // Upstream distribution: uniform [0, 1] quantized to fp16.
        for (let i = 0; i < M * K; i++) aRaw[i] = rng.uniform(0, 1);
        for (let i = 0; i < K * N; i++) bRaw[i] = rng.uniform(0, 1);
    } else if (caseIndex === 1) {
        // Signed [-1, 1] quantized to fp16.
        for (let i = 0; i < M * K; i++) aRaw[i] = rng.signed(1);
        for (let i = 0; i < K * N; i++) bRaw[i] = rng.signed(1);
    } else if (caseIndex === 2) {
        // Impulse at last K slice (k = 56..63): catches any dropped K-slice loudly.
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                aRaw[m * K + k] = k >= 56 ? rng.signed(2.0) : rng.signed(0.1);
            }
        }
        for (let k = 0; k < K; k++) {
            for (let n = 0; n < N; n++) {
                bRaw[k * N + n] = k >= 56 ? rng.signed(2.0) : rng.signed(0.1);
            }
        }
    } else if (caseIndex === 3) {
        // Checkerboard / structured sparse rows and columns with mixed signs [-2, 2].
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                const active = ((m + k) & 1) === 0 || (m % 17 === 0);
                aRaw[m * K + k] = active ? rng.signed(2.0) : 0.0;
            }
        }
        for (let k = 0; k < K; k++) {
            for (let n = 0; n < N; n++) {
                const active = ((k + n) & 1) === 0 || (n % 19 === 0);
                bRaw[k * N + n] = active ? rng.signed(2.0) : 0.0;
            }
        }
    } else {
        // Case 4: non-uniform row scales (0.1 to 2.0) with shifted base addresses.
        for (let m = 0; m < M; m++) {
            const scale = 0.1 + 1.9 * ((m % 16) / 15);
            for (let k = 0; k < K; k++) aRaw[m * K + k] = rng.signed(scale);
        }
        for (let k = 0; k < K; k++) {
            const scale = 0.1 + 1.9 * ((k % 8) / 7);
            for (let n = 0; n < N; n++) bRaw[k * N + n] = rng.signed(scale);
        }
    }

    const aQ = quantizeF16(nanosm, aRaw);
    const bQ = quantizeF16(nanosm, bRaw);

    // Exact FP64 matrix product from exact decoded FP16 inputs.
    const expected = new Float64Array(M * N);
    for (let m = 0; m < M; m++) {
        const aRow = m * K;
        const cRow = m * N;
        for (let n = 0; n < N; n++) {
            let sum = 0.0;
            for (let k = 0; k < K; k++) {
                sum += aQ.values[aRow + k] * bQ.values[k * N + n];
            }
            expected[cRow + n] = sum;
        }
    }

    return { aBytes: aQ.bytes, bBytes: bQ.bytes, expected };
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
        { name: "A", role: "input", bytes: A_BYTES },
        { name: "B", role: "input", bytes: B_BYTES },
        { name: "C", role: "output", bytes: C_BYTES },
    ]);

    const adesc = nanosm.tmaDesc({
        base: layout.addr("A"),
        dimensions: [K, M],
        tile: [32, 64],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const bdesc = nanosm.tmaDesc({
        base: layout.addr("B"),
        dimensions: [N, K],
        tile: [64, 32],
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
            ADESC: adesc,
            BDESC: bdesc,
            C: layout.addr("C"),
        },
    });
    const sigCheck = checkSignature(launchObj.info, META.params);
    const descCheck = checkOpaqueDescriptors(kernel, META.descParams);
    layout.writeAll(launchObj, {
        A: data.aBytes,
        B: data.bBytes,
    });

    const result = launchObj.run({ trace, cycleLimit });
    const actual = bytesToF32(result.gmem(layout.addr("C"), C_BYTES));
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
        metrics: { maxAbsErr: cmp.maxAbsErr, maxRelErr: cmp.maxRelErr },
    };
}

const BASELINE_TEMPLATE = `.warps 1
.param desc ADESC
.param desc BDESC
.param ptr  C
.mbar  TILE_LANDED, expect 1
.mbar  MMA_DONE,    expect 1
.shmem ABUF, rows=64, cols=32, elem=2
.shmem BBUF, rows=64, cols=32, elem=2
.tmem  ACC,  rows=64, cols=64
.reg   %c<8>, %d<8>
.ureg  %ac<2>, %bc<2>
.equ M,             128
.equ N,             128
.equ ROW16_BYTES,   8192
.equ ROW32_BYTES,   16384
.equ ROW48_BYTES,   24576
        sread  %lane, LANE_ID
        shli   %lane_row, %lane, 9
        ld.param.u32 %c_base, [C]
        add    %c_base, %c_base, %lane_row
        umov   %abuf, ABUF
        umov   %bbuf, BBUF
        umov   %acc, ACC
        umov   %landed, TILE_LANDED
        umov   %done, MMA_DONE
        umov   %tma_par, 0
        umov   %mma_par, 0
        umov   %m_start, 0
M_LOOP:
        umov   %n_start, 0
N_LOOP:
        umov   %ac0, 0
        umov   %ac1, %m_start
        umov   %bc0, %n_start
        umov   %bc1, 0
        mbar.arrive.expect_tx [%landed], ABUF.bytes + BBUF.bytes
        tma.load.2d [%abuf], [ADESC, %ac0], [%landed]
        tma.load.2d [%bbuf], [BDESC, %bc0], [%landed]
TMA_WAIT0:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT0
        uxori  %tma_par, %tma_par, 1
        umov   %ap, ABUF
        umov   %bp, BBUF
        mma.async.init.m64n64k8 [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        mma.commit [%done]
MMA_WAIT0:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MMA_WAIT0
        uxori  %mma_par, %mma_par, 1
        umov   %ac0, 32
        umov   %ac1, %m_start
        umov   %bc0, %n_start
        umov   %bc1, 32
        mbar.arrive.expect_tx [%landed], ABUF.bytes + BBUF.bytes
        tma.load.2d [%abuf], [ADESC, %ac0], [%landed]
        tma.load.2d [%bbuf], [BDESC, %bc0], [%landed]
TMA_WAIT1:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT1
        uxori  %tma_par, %tma_par, 1
        umov   %ap, ABUF
        umov   %bp, BBUF
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        ; LAST_K8_MARKER
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        mma.commit [%done]
MMA_WAIT1:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MMA_WAIT1
        uxori  %mma_par, %mma_par, 1
        ushli  %m_bytes, %m_start, 9
        ushli  %n_bytes, %n_start, 2
        uadd   %tile_off_u, %m_bytes, %n_bytes
        ur2r   %tile_off, %tile_off_u
        add    %out, %c_base, %tile_off
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t2, %t0, 32 * ACC.row_words
        uaddi  %t3, %t0, 48 * ACC.row_words
        uaddi  %t0_end, %t0, ACC.row_words
OUT_LOOP:
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        stg.v8 [%out], %c0
        stg.v8 [%out + ROW16_BYTES], %d0
        acc.ld.v8 %c0, [%t2, ACC.row_words]
        acc.ld.v8 %d0, [%t3, ACC.row_words]
        stg.v8 [%out + ROW32_BYTES], %c0
        stg.v8 [%out + ROW48_BYTES], %d0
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

export const BROKEN_KERNELS = [
    {
        name: "drop_last_k8",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; LAST_K8_MARKER\n        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]",
            "        ; omitted last m64n64k8 (k = 56..63)"
        ),
    },
    {
        name: "peek_desc",
        expectFail: "Opaque descriptor",
        kernel: BASELINE_TEMPLATE.replace(
            "        umov   %m_start, 0",
            "        umov   %zero_u, 0\n" +
            "        lds.uni %peek, [%zero_u + ADESC]\n" +
            "        umov   %m_start, 0"
        ),
    },
    {
        name: "missing_wait",
        expectFail: "Runtime",
        kernel: BASELINE_TEMPLATE.replace(
            "MMA_WAIT1:\n" +
            "        mbar.try_wait p1, [%done], %mma_par\n" +
            "@!p1    bra.uni MMA_WAIT1\n" +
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
            "        ld.param.u32 %bad_c, [C]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_c + 65536], %bad_val\n" +
            "        halt"
        ),
    },
];
