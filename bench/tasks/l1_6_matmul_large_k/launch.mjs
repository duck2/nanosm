// KernelBench L1/6: Matmul with large K dimension (C = A @ B)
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
export const K = 1024;
const A_BYTES = M * K * 2;
const B_BYTES = K * N * 2;
const C_BYTES = M * N * 4;

export const META = {
    id: "l1_6_matmul_large_k",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/6_Matmul_with_large_K_dimension_.py",
    upstreamShape: "M=256, N=256, K=524288 fp32",
    portShape: "M=128, N=128, K=1024 (A, B fp16, C fp32, 576 KiB)",
    cases: 5,
    cycleLimit: 1_500_000,
    params: [
        ["desc", "ADESC"],
        ["desc", "BDESC"],
        ["ptr", "C"],
    ],
    descParams: ["ADESC", "BDESC"],
    tolerance: { atol: 1e-3, rtol: 1e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(6001 + caseIndex * 1009);
    const aRaw = new Float64Array(M * K);
    const bRaw = new Float64Array(K * N);

    if (caseIndex === 0) {
        // Case 0 (public): Uniform[0, 0.5] quantized to fp16.
        for (let i = 0; i < M * K; i++) aRaw[i] = rng.uniform(0, 0.5);
        for (let i = 0; i < K * N; i++) bRaw[i] = rng.uniform(0, 0.5);
    } else if (caseIndex === 1) {
        // Case 1: Signed Uniform[-0.5, 0.5] quantized to fp16.
        for (let i = 0; i < M * K; i++) aRaw[i] = rng.signed(0.5);
        for (let i = 0; i < K * N; i++) bRaw[i] = rng.signed(0.5);
    } else if (caseIndex === 2) {
        // Case 2: Impulse in last K-slice (k = 1016..1023 in [-2, 2], earlier in [-0.02, 0.02]).
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                aRaw[m * K + k] = k >= 1016 ? rng.signed(2.0) : rng.signed(0.02);
            }
        }
        for (let k = 0; k < K; k++) {
            for (let n = 0; n < N; n++) {
                bRaw[k * N + n] = k >= 1016 ? rng.signed(2.0) : rng.signed(0.02);
            }
        }
    } else if (caseIndex === 3) {
        // Case 3: Impulse in middle K-slice (k = 512..519 in [-2, 2], rest in [-0.02, 0.02]).
        for (let m = 0; m < M; m++) {
            for (let k = 0; k < K; k++) {
                aRaw[m * K + k] = (k >= 512 && k < 520) ? rng.signed(2.0) : rng.signed(0.02);
            }
        }
        for (let k = 0; k < K; k++) {
            for (let n = 0; n < N; n++) {
                bRaw[k * N + n] = (k >= 512 && k < 520) ? rng.signed(2.0) : rng.signed(0.02);
            }
        }
    } else {
        // Case 4: Non-uniform row/column scales (0.05 to 0.8) with mixed signs.
        for (let m = 0; m < M; m++) {
            const scale = 0.05 + 0.75 * ((m % 16) / 15);
            for (let k = 0; k < K; k++) aRaw[m * K + k] = rng.signed(scale);
        }
        for (let n = 0; n < N; n++) {
            const scale = 0.05 + 0.75 * ((n % 16) / 15);
            for (let k = 0; k < K; k++) bRaw[k * N + n] = rng.signed(scale);
        }
    }

    const aQ = quantizeF16(nanosm, aRaw);
    const bQ = quantizeF16(nanosm, bRaw);

    // Exact FP64 matrix product from exact decoded FP16 inputs.
    const expected = new Float64Array(M * N);
    const aVals = aQ.values;
    const bVals = bQ.values;
    for (let m = 0; m < M; m++) {
        const aRow = m * K;
        const cRow = m * N;
        for (let k = 0; k < K; k++) {
            const av = aVals[aRow + k];
            const bRow = k * N;
            for (let n = 0; n < N; n++) {
                expected[cRow + n] += av * bVals[bRow + n];
            }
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
.equ K,             1024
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
        umov   %k_start, 0
K_LOOP:
        umov   %ac0, %k_start
        umov   %ac1, %m_start
        umov   %bc0, %n_start
        umov   %bc1, %k_start
        mbar.arrive.expect_tx [%landed], ABUF.bytes + BBUF.bytes
        tma.load.2d [%abuf], [ADESC, %ac0], [%landed]
        tma.load.2d [%bbuf], [BDESC, %bc0], [%landed]
TMA_WAIT:
        mbar.try_wait p1, [%landed], %tma_par
@!p1    bra.uni TMA_WAIT
        uxori  %tma_par, %tma_par, 1
        umov   %ap, ABUF
        umov   %bp, BBUF
        usetp.eq.u32 p2, %k_start, 0
@p2     bra.uni FIRST_K
        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        bra.uni AFTER_FIRST_K
FIRST_K:
        mma.async.init.m64n64k8 [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
AFTER_FIRST_K:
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
MMA_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MMA_WAIT
        uxori  %mma_par, %mma_par, 1
        uaddi  %k_start, %k_start, 32
        usetp.lt.u32 p2, %k_start, K
@p2     bra.uni K_LOOP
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
            "        usetp.eq.u32 p3, %k_start, 992\n" +
            "@p3     bra.uni SKIP_LAST_K8\n" +
            "        mma.async.m64n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]\n" +
            "SKIP_LAST_K8:"
        ),
    },
    {
        name: "stop_early_k",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "usetp.lt.u32 p2, %k_start, K",
            "usetp.lt.u32 p2, %k_start, 992"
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
            "        ld.param.u32 %bad_c, [C]\n" +
            "        mov    %bad_val, 0x12345678\n" +
            "@p0     stg    [%bad_c + 65536], %bad_val\n" +
            "        halt"
        ),
    },
];
