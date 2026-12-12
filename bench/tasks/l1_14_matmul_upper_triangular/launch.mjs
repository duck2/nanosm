// KernelBench L1/14: Matmul for upper triangular matrices (C = triu(A @ B))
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

export const N = 128;
const A_BYTES = N * N * 2;
const B_BYTES = N * N * 2;
const C_BYTES = N * N * 4;

export const META = {
    id: "l1_14_matmul_upper_triangular",
    upstreamRepo: "ScalingIntelligence/KernelBench",
    upstreamCommit: "423217d9fda91e0c2d67e4a43bf62f96f6d104f1",
    upstreamFile: "KernelBench/level1/14_Matmul_for_upper_triangular_matrices.py",
    upstreamShape: "N=4096 fp32 (triu(A) @ triu(B))",
    portShape: "N=128 (A, B fp16 upper-triangular, C fp32 upper-triangular, 128 KiB)",
    cases: 5,
    cycleLimit: 500_000,
    params: [
        ["desc", "ADESC"],
        ["desc", "BDESC"],
        ["ptr", "C"],
    ],
    descParams: ["ADESC", "BDESC"],
    tolerance: { atol: 2e-4, rtol: 2e-4 },
};

function makeCase(nanosm, caseIndex) {
    const rng = createRng(14001 + caseIndex * 1009);
    const aRaw = new Float64Array(N * N);
    const bRaw = new Float64Array(N * N);

    if (caseIndex === 0) {
        // Case 0 (public): Upstream distribution triu(Uniform[0, 1]) quantized to fp16.
        for (let i = 0; i < N; i++) {
            for (let j = i; j < N; j++) {
                aRaw[i * N + j] = rng.uniform(0, 1);
                bRaw[i * N + j] = rng.uniform(0, 1);
            }
        }
    } else if (caseIndex === 1) {
        // Case 1: Signed triu(Uniform[-1, 1]) quantized to fp16.
        for (let i = 0; i < N; i++) {
            for (let j = i; j < N; j++) {
                aRaw[i * N + j] = rng.signed(1.0);
                bRaw[i * N + j] = rng.signed(1.0);
            }
        }
    } else if (caseIndex === 2) {
        // Case 2: Main-diagonal dominance (catches off-by-one K pruning k > i or k < j).
        for (let i = 0; i < N; i++) {
            aRaw[i * N + i] = (rng.bernoulli(0.5) ? 1 : -1) * rng.uniform(1.0, 2.0);
            bRaw[i * N + i] = (rng.bernoulli(0.5) ? 1 : -1) * rng.uniform(1.0, 2.0);
            for (let j = i + 1; j < N; j++) {
                aRaw[i * N + j] = rng.signed(0.05);
                bRaw[i * N + j] = rng.signed(0.05);
            }
        }
    } else if (caseIndex === 3) {
        // Case 3: Upper-right corner and last-K slice impulse (k = 96..127 strong).
        for (let i = 0; i < N; i++) {
            for (let j = i; j < N; j++) {
                const strongA = j >= 96;
                const strongB = i >= 96 || j >= 96;
                aRaw[i * N + j] = strongA ? rng.signed(1.8) : rng.signed(0.1);
                bRaw[i * N + j] = strongB ? rng.signed(1.8) : rng.signed(0.1);
            }
        }
    } else {
        // Case 4: Non-uniform row/column scales with structured sparsity inside the upper triangle.
        for (let i = 0; i < N; i++) {
            const rowScale = 0.1 + 1.9 * ((i % 16) / 15);
            for (let j = i; j < N; j++) {
                const active = i === j || ((i + j) & 1) === 0 || (j % 11 === 0);
                aRaw[i * N + j] = active ? rng.signed(rowScale) : 0.0;
                const colScale = 0.1 + 1.9 * ((j % 16) / 15);
                bRaw[i * N + j] = active ? rng.signed(colScale) : 0.0;
            }
        }
    }

    const aQ = quantizeF16(nanosm, aRaw);
    const bQ = quantizeF16(nanosm, bRaw);

    // Exact FP64 upper-triangular product triu(A_fp16 @ B_fp16):
    // C[i, j] = sum_{k=i..j} A[i, k] * B[k, j] for i <= j, and exact 0.0 for i > j.
    const expected = new Float64Array(N * N);
    const aVals = aQ.values;
    const bVals = bQ.values;
    for (let i = 0; i < N; i++) {
        const aRow = i * N;
        const cRow = i * N;
        for (let j = i; j < N; j++) {
            let sum = 0.0;
            for (let k = i; k <= j; k++) {
                sum += aVals[aRow + k] * bVals[k * N + j];
            }
            expected[cRow + j] = sum;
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
        dimensions: [N, N],
        tile: [32, 32],
        elementBytes: 2,
        layout: "swizzle64",
        transposed: false,
    });
    const bdesc = nanosm.tmaDesc({
        base: layout.addr("B"),
        dimensions: [N, N],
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
        shape: [N, N],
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
.shmem ABUF, rows=32, cols=32, elem=2
.shmem BBUF, rows=64, cols=32, elem=2
.tmem  ACC,  rows=32, cols=64
.reg   %c<8>, %d<8>
.ureg  %ac<2>, %bc<2>
.equ N,             128
.equ ROW16_BYTES,   8192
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
        ; TILE_BODY_START
        ; K_START_INIT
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
        ; FIRST_K_TEST
        usetp.eq.u32 p2, %k_start, 0
@p2     bra.uni FIRST_K
        mma.async.m32n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        bra.uni AFTER_FIRST_K
FIRST_K:
        mma.async.init.m32n64k8 [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
AFTER_FIRST_K:
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        uaddi  %ap, %ap, 16
        uaddi  %bp, %bp, 16
        mma.async.m32n64k8      [%acc], [%ap, ABUF.row_bytes], [%bp, BBUF.row_bytes]
        mma.commit [%done]
MMA_WAIT:
        mbar.try_wait p1, [%done], %mma_par
@!p1    bra.uni MMA_WAIT
        uxori  %mma_par, %mma_par, 1
        uaddi  %k_start, %k_start, 32
        usetp.lt.u32 p2, %k_start, N
@p2     bra.uni K_LOOP
        ushli  %m_bytes, %m_start, 9
        ushli  %n_bytes, %n_start, 2
        uadd   %tile_off_u, %m_bytes, %n_bytes
        ur2r   %tile_off, %tile_off_u
        add    %out, %c_base, %tile_off
        umov   %t0, ACC
        uaddi  %t1, %t0, 16 * ACC.row_words
        uaddi  %t0_end, %t0, ACC.row_words
OUT_LOOP:
        acc.ld.v8 %c0, [%t0, ACC.row_words]
        acc.ld.v8 %d0, [%t1, ACC.row_words]
        stg.v8 [%out], %c0
        stg.v8 [%out + ROW16_BYTES], %d0
        uaddi  %t0, %t0, 8
        uaddi  %t1, %t1, 8
        addi   %out, %out, 32
        usetp.lt.u32 p2, %t0, %t0_end
@p2     bra.uni OUT_LOOP
NEXT_TILE:
        uaddi  %n_start, %n_start, 64
        usetp.lt.u32 p2, %n_start, N
@p2     bra.uni N_LOOP
        uaddi  %m_start, %m_start, 32
        usetp.lt.u32 p2, %m_start, N
@p2     bra.uni M_LOOP
        halt
`;

export const BROKEN_KERNELS = [
    {
        name: "skip_nonzero_upper_tile",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; TILE_BODY_START",
            "        usetp.eq.u32 p3, %m_start, 0\n" +
            "@!p3    bra.uni NOT_UPPER_RIGHT\n" +
            "        usetp.eq.u32 p3, %n_start, 64\n" +
            "@p3     bra.uni NEXT_TILE\n" +
            "NOT_UPPER_RIGHT:"
        ),
    },
    {
        name: "leave_lower_triangle_unwritten",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        ; TILE_BODY_START",
            "        usetp.ge.u32 p3, %m_start, 64\n" +
            "@!p3    bra.uni NOT_LOWER\n" +
            "        usetp.eq.u32 p3, %n_start, 0\n" +
            "@p3     bra.uni NEXT_TILE\n" +
            "NOT_LOWER:"
        ),
    },
    {
        name: "dirty_lower_triangle",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE.replace(
            "        halt",
            "        setp.eq.u32 p0, %lane, 0\n" +
            "        ld.param.u32 %bad_c, [C]\n" +
            "        mov    %bad_val, 1.0\n" +
            "@p0     stg    [%bad_c + 49152], %bad_val\n" +
            "        halt"
        ),
    },
    {
        name: "wrong_k_prune_off_by_one",
        expectFail: "Outputs",
        kernel: BASELINE_TEMPLATE
            .replace(
                "        ; K_START_INIT\n        umov   %k_start, 0",
                "        uaddi  %k_init, %m_start, 32\n" +
                "        usetp.lt.u32 p3, %k_init, N\n" +
                "@p3     bra.uni HAS_K\n" +
                "        umov   %k_init, 96\n" +
                "HAS_K:\n" +
                "        umov   %k_start, %k_init"
            )
            .replace(
                "        ; FIRST_K_TEST\n        usetp.eq.u32 p2, %k_start, 0",
                "        usetp.eq.u32 p2, %k_start, %k_init"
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
