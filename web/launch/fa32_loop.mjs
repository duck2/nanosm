// FlashAttention over many key blocks: 64 queries on two 32-row query tiles, 64 keys a
// block, width 64, six warps: the launch of kernels/fa32_loop.qtx. The playground runs this
// file as launch.js, and web/launch/fa32_loop.launch.mjs runs it under Node.
//
// A launch script is a module whose default export gets the nanosm module
// (web/nanosm.mjs), the kernel's qtx text and options; it sets up memory,
// runs, checks the answer and returns { passed, checks, launch, result }.
// Each check is { name, ok, value, detail }; the caller reads result (the
// run's Result) and closes it. The kernel's `.warps 6` gives the warp count.
//
// kernels/fa32_loop.launch.py in JavaScript: the same inputs, the same reference with the
// same roundings in the same order, and the same checks with the same tolerances. The
// reference's pieces are fa32.mjs's (the launch of kernels/fa32.qtx), imported.

import {
    BLOCK, CORE_K, ROWS, SCALE, WIDTH, checkClose, checkCounters, checkTile, exp, general, halfValue,
    mmaGroup, pythonSum, sumEight,
} from "./fa32.mjs";

// How many 64-key blocks (the kernel's BLOCKS, 2 or more) when the caller names none.
export const BLOCKS = 16;
const QUERY_TILE = 32;
const f32 = Math.fround;

// Global addresses, 64-byte aligned and apart: Q, K, V, O.
function layoutGlobals(blocks) {
    const keys = blocks * BLOCK;
    const q = 0;
    const k = ROWS * WIDTH * 2;
    const v = k + keys * WIDTH * 2;
    const o = v + keys * WIDTH * 2;
    return [q, k, v, o];
}

// The inputs, as fp16 values. "rising": every block after the first raises K a little more,
// so every block raises each row's maximum; "stable": every block after the first is lower.
export function inputs(nanosm, blocks, testCase) {
    const f16 = (value) => halfValue(nanosm.float16Bits(value));
    const keys = blocks * BLOCK;
    const q = Array.from({ length: ROWS }, (_, row) =>
        Array.from({ length: WIDTH }, (_, d) => ((row * 17 + d * 11) % 31 + 1) / 32));
    const k = Array.from({ length: keys }, (_, key) => {
        const block = Math.floor(key / BLOCK);
        const bias = block === 0 ? 0 : (testCase === "rising" ? 0.75 * block / Math.max(blocks - 1, 1) : -1.0);
        return Array.from({ length: WIDTH }, (_, d) => f16(((key * 13 + d * 7) % 29 - 14) / 32 + bias));
    });
    const v = Array.from({ length: keys }, (_, key) =>
        Array.from({ length: WIDTH }, (_, d) => f16(((key * 19 + d * 23) % 37 - 18) / 16)));
    return [q, k, v];
}

// The reference (fa32_loop.launch.py references): direct attention in doubles ("direct"),
// and the online softmax over every block with the kernel's roundings ("model"), its final
// row maximum and denominator, the last block's P, and the range of the corrections alpha
// after the first block. The model's 2^x and 1/x are the machine's own (nanosm.ex2,
// nanosm.rcp), the direct attention uses nothing of the machine's. The lists summed and the CORE_K-wide pieces the matmuls take are
// made once and reused (a Float64Array holds a double exactly as a list does).
export function references(nanosm, q, k, v, blocks) {
    const f16 = (value) => halfValue(nanosm.float16Bits(value));
    const keys = blocks * BLOCK;
    const [model, direct, finalMax, finalDenominator, finalP] = [[], [], [], [], []];
    let [minAlpha, maxAlpha] = [1.0, 0.0];
    const pieces = (row) => Array.from({ length: WIDTH / CORE_K }, (_, i) => row.slice(CORE_K * i, CORE_K * (i + 1)));
    const kPieces = k.map(pieces);
    // vColumns[key / CORE_K][d]: V's channel d over CORE_K keys from `key`, the B of an O step
    const vColumns = Array.from({ length: keys / CORE_K }, (_, i) =>
        Array.from({ length: WIDTH }, (_, d) => Array.from({ length: CORE_K }, (_, j) => v[CORE_K * i + j][d])));
    const products = new Float64Array(WIDTH);
    const natural = new Float64Array(keys);
    const weights = new Float64Array(keys);
    const weighted = new Float64Array(keys);
    for (let row = 0; row < ROWS; row++) {
        const qRow = q[row];
        const qPieces = pieces(qRow);
        let peak = -Infinity;
        for (let key = 0; key < keys; key++) {
            for (let d = 0; d < WIDTH; d++) products[d] = qRow[d] * k[key][d];
            natural[key] = pythonSum(products) / Math.sqrt(WIDTH);
            peak = Math.max(peak, natural[key]);
        }
        for (let key = 0; key < keys; key++) weights[key] = exp(natural[key] - peak);
        const total = pythonSum(weights);
        for (let d = 0; d < WIDTH; d++) {
            for (let key = 0; key < keys; key++) weighted[key] = weights[key] * v[key][d];
            direct.push(pythonSum(weighted) / total);
        }

        let [maximum, denominator] = [-Infinity, 0];
        let output = new Array(WIDTH).fill(0);
        for (let block = 0; block < blocks; block++) {
            const base = block * BLOCK;
            const raw = [];
            for (let key = 0; key < BLOCK; key++) {
                let acc = 0;
                for (let i = 0; i < WIDTH / CORE_K; i++) acc = mmaGroup(qPieces[i], kPieces[base + key][i], acc);
                raw.push(acc);
            }
            const newMax = Math.max(maximum, f32(Math.max(...raw) * SCALE));
            const alpha = nanosm.ex2(f32(maximum - newMax));
            if (block > 0) [minAlpha, maxAlpha] = [Math.min(minAlpha, alpha), Math.max(maxAlpha, alpha)];
            const probabilities = raw.map((score) => nanosm.ex2(f32(f32(score * SCALE) - newMax)));
            let blockSum = 0;
            for (let chunk = 0; chunk < BLOCK; chunk += 8) blockSum = f32(blockSum + sumEight(probabilities.slice(chunk, chunk + 8)));
            denominator = f32(f32(denominator * alpha) + blockSum);
            maximum = newMax;
            const packed = probabilities.map(f16);
            if (block === blocks - 1) finalP.push(packed);
            if (block > 0) output = output.map((value) => f32(value * alpha));
            for (let key = 0; key < BLOCK; key += CORE_K) {
                const a = packed.slice(key, key + CORE_K);
                const columns = vColumns[(base + key) / CORE_K];
                for (let d = 0; d < WIDTH; d++) output[d] = mmaGroup(a, columns[d], output[d]);
            }
        }
        finalMax.push(maximum);
        finalDenominator.push(denominator);
        const inverse = nanosm.rcp(denominator);
        model.push(...output.map((value) => f32(value * inverse)));
    }
    return { model, direct, finalMax, finalDenominator, p: finalP, alphaRange: [minAlpha, maxAlpha] };
}

// The kernel's algorithmic counts for `blocks` (fa32_loop.launch.py expected_counters), from
// the profile's sector and bus widths and SFU lanes.
function expectedCounters(blocks, profileData) {
    const sectorBytes = profileData.gmem.sector_bytes;
    const busBytes = profileData.gmem.bus_bytes_per_dram_tick;
    const beatsPerSector = Math.ceil(sectorBytes / busBytes);
    // 2 Q tiles (4 KiB each), a K and a V tile (8 KiB each) a block, 2 O stores (8 KiB each)
    const tmaCommands = 2 + 2 * blocks + 2;
    const tmaBytes = 2 * 4096 + 2 * blocks * 8192 + 2 * 8192;
    const sectors = Math.floor(tmaBytes / sectorBytes);
    // 4 MMA groups a block (S0, S1, O0, O1), 8 m32n64k8 commands each
    const mmaCommands = 4 * blocks * 8;
    // per worker (4 of them): a block's 2 x 8 score loads, (blocks - 1) x 8 O corrections (a
    // load and a store each), 8 final O loads; 8 beats each
    const loadBeats = 4 * (blocks * 16 + (blocks - 1) * 8 + 8) * 8;
    const storeBeats = 4 * (blocks - 1) * 8 * 8;
    // per worker: 65 ex2 a block and one rcp
    const sfuOps = 4 * (blocks * 65 + 1);
    return {
        tma: {
            commands: tmaCommands, completed: tmaCommands, logical_bytes: tmaBytes, useful_bytes: tmaBytes,
            sector_bytes: tmaBytes, port_requests: sectors, port_rounds: sectors,
        },
        gmem: { commands: 0, sectors, beats: sectors * beatsPerSector, bytes: tmaBytes },
        mma: {
            commands: mmaCommands, input_steps: mmaCommands * 128, result_steps: mmaCommands * 128,
            shmem_rounds: mmaCommands * 136, a_block_reads: mmaCommands * 8, recurrence_stalls: 0,
        },
        tmem: { load_beats: loadBeats, store_beats: storeBeats },
        sfu: { ops: sfuOps, busy_cycles: sfuOps * Math.floor(16 / profileData.sfu.lanes) },
    };
}

export default function fa32Loop(nanosm, kernel, {
    profile, name = "kernel.qtx", trace = false, testCase = "rising", blocks = BLOCKS,
}) {
    if (!(Number.isInteger(blocks) && blocks >= 2)) throw new Error("fa32_loop requires BLOCKS >= 2");
    const profileData = JSON.parse(typeof profile === "string" ? profile : new TextDecoder().decode(profile));
    const [q, k, v] = inputs(nanosm, blocks, testCase);
    const keys = blocks * BLOCK;
    const [Q_GLOBAL, K_GLOBAL, V_GLOBAL, O_GLOBAL] = layoutGlobals(blocks);

    // The signature: four swizzle64 descriptors (Q a 32-row tile, one per query tile; K a
    // 64-row tile, one per key block; V the same tile transposed, so its stored rows are the
    // 64 channels; O 32 fp32 rows per store) and the block count.
    const fp16 = (base, rows, tileRows, transposed = false) => nanosm.tmaDesc({
        base, dimensions: [WIDTH, rows], tile: [WIDTH, tileRows], elementBytes: 2, layout: "swizzle64", transposed,
    });
    const args = {
        QDESC: fp16(Q_GLOBAL, ROWS, QUERY_TILE),
        KDESC: fp16(K_GLOBAL, keys, BLOCK),
        VDESC: fp16(V_GLOBAL, keys, BLOCK, true),
        ODESC: nanosm.tmaDesc({
            base: O_GLOBAL, dimensions: [WIDTH, ROWS], tile: [WIDTH, QUERY_TILE], elementBytes: 4, layout: "swizzle64",
        }),
        BLOCKS: blocks,
    };
    const launch = new nanosm.Launch({ kernel, profile, name, args });
    for (const [base, matrix] of [[Q_GLOBAL, q], [K_GLOBAL, k], [V_GLOBAL, v]]) {
        const values = matrix.flat();
        const view = new DataView(new ArrayBuffer(2 * values.length));
        values.forEach((value, i) => view.setUint16(2 * i, nanosm.float16Bits(value), true));
        launch.gmem.write(base, new Uint8Array(view.buffer));
    }
    // Poison the output and P (both query tiles' PBUF, side by side) so unwritten entries
    // cannot pass as launch zeros. P's address is the kernel's, a test's look inside.
    launch.gmem.f32(O_GLOBAL, new Array(ROWS * WIDTH).fill(NaN));
    const poison = new Uint8Array(2 * ROWS * BLOCK);
    for (let i = 0; i < poison.length; i += 2) [poison[i], poison[i + 1]] = [0x00, 0x7e];
    launch.testShmem.write(launch.symbol("PBUF[0]"), poison);

    // Where the kernel keeps what the checks look at (its .shmem objects, placed by qtxc).
    const STATS = launch.symbol("STATS");                                     // row maximum, then denominator
    const P_SHARED = [0, 1].map((t) => launch.symbol(`PBUF[${t}]`));          // 32 rows of 128 bytes
    const O_STAGED = [0, 1].map((t) => launch.symbol(`OSTAGE[${t}]`));        // 32 rows of 256 bytes

    // The run, then the reference (the playground draws the run's timeline while this
    // works out what the kernel should have written: neither depends on the other).
    const result = launch.run({ trace, maxTraceEvents: 2_000_000, cycleLimit: 2_000_000 });
    const ref = references(nanosm, q, k, v, blocks);
    const output = result.gmemF32(O_GLOBAL, ROWS * WIDTH);
    const attention = checkClose(output, ref.direct, 2e-4, "direct attention");
    const online = checkClose(output, ref.model, 2e-6, "quantized online reference");
    const mismatches = output.map((value, i) => (value !== ref.model[i] ? i : -1)).filter((i) => i >= 0);

    const statistic = (field, expected, label) => {
        const stored = result.shmem(STATS + field * 256, 256);
        const view = new DataView(stored.buffer, stored.byteOffset, stored.byteLength);
        return checkClose(Array.from({ length: 64 }, (_, i) => view.getFloat32(4 * i, true)), expected, 1e-5, label).detail;
    };
    const statistics = [statistic(0, ref.finalMax, "final row max"), statistic(1, ref.finalDenominator, "final row denom")];
    // Query tile t's P (the last block's) and staged output rows are its own 32-row tiles.
    const pTiles = [0, 1].map((t) => checkTile(result, P_SHARED[t], 128, QUERY_TILE, BLOCK, "e",
        (row, col) => ref.p[QUERY_TILE * t + row][col], `P tile ${t}`));
    const staged = [0, 1].map((t) => checkTile(result, O_STAGED[t], 256, QUERY_TILE, WIDTH, "f",
        (row, col) => ref.model[(QUERY_TILE * t + row) * WIDTH + col], `staged output tile ${t}`));
    const counters = checkCounters(result.summary, nanosm.launchCopyCounters(
        expectedCounters(blocks, profileData), launch.copiedBytes, {
            sectorBytes: profileData.gmem.sector_bytes, busBytes: profileData.gmem.bus_bytes_per_dram_tick,
            blockAddress: launch.blockAddress,
        }));

    const error = (found) => (found.error === null ? "-" : general(found.error, 3));
    const first = (details) => details.find((detail) => detail !== null) ?? null;
    const whole = (count) => count.toLocaleString("en-US");
    const checks = [
        { name: "Attention error", ok: attention.detail === null, value: error(attention), detail: attention.detail },
        { name: "Online error", ok: online.detail === null, value: error(online), detail: online.detail },
        {
            name: "Outputs", ok: mismatches.length === 0,
            value: `${whole(ROWS * WIDTH - mismatches.length)} of ${whole(ROWS * WIDTH)}`,
            detail: mismatches.length ? `output differs from the quantized reference at ${mismatches.length} ` +
                `places, first index ${mismatches[0]}` : null,
        },
        ...[["Row statistics", statistics], ["P", pTiles], ["Staged output", staged], ["Counters", [counters]]]
            .map(([checkName, details]) =>
                ({ name: checkName, ok: first(details) === null, value: first(details) === null ? "ok" : "wrong", detail: first(details) })),
    ];
    return {
        passed: checks.every((check) => check.ok), checks, launch, result,
        onlineError: online.error, attentionError: attention.error, alphaRange: ref.alphaRange,
    };
}
