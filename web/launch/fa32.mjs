// FlashAttention on 32-row query tiles: 64 queries, 128 keys, width 64, six warps: the
// launch of kernels/fa32.qtx. The playground runs this file as launch.js, and
// web/launch/fa32.launch.mjs runs it under Node, once per case.
//
// A launch script is a module whose default export gets the nanosm module
// (web/nanosm.mjs), the kernel's qtx text and options; it sets up memory,
// runs, checks the answer and returns { passed, checks, launch, result }.
// Each check is { name, ok, value, detail }; the caller reads result (the
// run's Result) and closes it. The kernel's `.warps 6` gives the warp count.
//
// kernels/fa32.launch.py, with the reference of kernels/fa.launch.py, in JavaScript: the
// same inputs, the same reference answer with the same roundings in the same order (fp32
// and fp16 as Python's struct rounds them, a sum as Python's sum() adds), and the same
// checks with the same tolerances. Two cases: "rising" (the second key block's maximum is
// higher, so every row's output is corrected) and "stable" (it is lower).
//
// web/launch/fa32_loop.mjs, the same attention over many key blocks, imports the
// reference's pieces from here (the exported functions below).

export const [ROWS, KEYS, WIDTH, BLOCK, QUERY_TILE] = [64, 128, 64, 64, 32];
const [Q_GLOBAL, K_GLOBAL, V_GLOBAL, O_GLOBAL] = [0, 8192, 24576, 65536];
export const CORE_K = 8; // the MMA core's K (profile mma.core_k): one fused group per core step

const f32 = Math.fround;
const bits = new DataView(new ArrayBuffer(8));

// The value of fp16 bits.
export function halfValue(half) {
    const sign = half & 0x8000 ? -1 : 1;
    const [exponent, fraction] = [(half >> 10) & 31, half & 1023];
    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    if (exponent === 0) return sign * fraction * 2 ** -24;
    return sign * (1024 + fraction) * 2 ** (exponent - 25);
}

function floatOfBits(word) {
    bits.setUint32(0, word >>> 0);
    return bits.getFloat32(0);
}

// floor(log2 |x|) of a finite nonzero x: Python's math.frexp(abs(x))[1] - 1.
function exponentOf(x) {
    bits.setFloat64(0, Math.abs(x));
    const biased = bits.getUint16(0) >> 4;
    return biased ? biased - 1023 : exponentOf(x * 2 ** 64) - 64;
}

export const SCALE = f32(Math.log2(Math.E) / Math.sqrt(WIDTH));

// e^x rounded once to the nearest double, as Python's math.exp gives it here (its libm's
// exp is correctly rounded on every argument this launch takes; Math.exp is not, and is a
// last bit off on about one in thirteen). Worked in fixed point with 128 fraction bits:
// x = n ln 2 + r, e^r by its series, then one rounding (Number of a BigInt rounds to
// nearest, ties to even) and an exact scaling by 2^n. Outside |x| <= 700, where the result
// could leave the normal doubles, it is Math.exp's. A launch asks for the same few
// arguments many times over (each row's scores repeat with the data's periods), so each
// answer is kept and given again: the same function of x, worked out once.
const FRACTION = 128n;
const ONE = 1n << FRACTION;
const LN2 = (() => { // 2 atanh(1/3)
    let [sum, power, k] = [0n, ONE / 3n, 0n];
    for (; power > 0n; power /= 9n, k++) sum += power / (2n * k + 1n);
    return 2n * sum;
})();
const expKnown = new Map();
export function exp(x) {
    let value = expKnown.get(x);
    if (value === undefined) {
        value = expWorked(x);
        expKnown.set(x, value);
    }
    return value;
}
function expWorked(x) {
    if (!(Math.abs(x) <= 700)) return Math.exp(x);
    let [whole, shift] = [x, 0];
    while (!Number.isInteger(whole)) { whole *= 2; shift++; } // x = whole / 2^shift, exactly
    const fixed = (BigInt(whole) << FRACTION) / (1n << BigInt(shift));
    const n = BigInt(Math.round(x / Math.LN2));
    const r = fixed - n * LN2; // |r| <= ln 2 / 2, near enough
    let [sum, term] = [ONE, ONE];
    for (let i = 1n; term !== 0n; i++) {
        term = (term * r) / (ONE * i);
        sum += term;
    }
    return Number(sum) * 2 ** -Number(FRACTION) * 2 ** Number(n);
}

// Python's sum() of floats (CPython 3.12 and later): Neumaier's compensated sum.
export function pythonSum(values) {
    let [sum, compensation] = [0, 0];
    for (const x of values) {
        const t = sum + x;
        compensation += Math.abs(sum) >= Math.abs(x) ? (sum - t) + x : (x - t) + sum;
        sum = t;
    }
    return compensation !== 0 && Number.isFinite(compensation) ? sum + compensation : sum;
}

// Python's format(value, f".{precision}g"): the exact binary value rounded to `precision`
// significant digits, ties to even, fixed or exponent form, trailing zeros dropped.
export function general(value, precision) {
    if (Number.isNaN(value)) return "nan";
    if (!Number.isFinite(value)) return value > 0 ? "inf" : "-inf";
    const sign = value < 0 || Object.is(value, -0) ? "-" : "";
    let x = Math.abs(value);
    if (x === 0) return `${sign}0`;
    let shift = 0;
    while (!Number.isInteger(x)) { x *= 2; shift++; }   // x / 2^shift, exactly
    const digits = (BigInt(x) * 5n ** BigInt(shift)).toString(); // value = digits / 10^shift
    let exponent = digits.length - 1 - shift;
    let kept = digits.slice(0, precision).padEnd(precision, "0");
    const rest = digits.slice(precision);
    const beyondHalf = /[1-9]/.test(rest.slice(1));
    if (rest[0] > "5" || (rest[0] === "5" && (beyondHalf || Number(kept.at(-1)) % 2 === 1))) {
        kept = (BigInt(kept) + 1n).toString();
        if (kept.length > precision) { kept = kept.slice(0, precision); exponent++; }
    }
    const strip = (text) => text.replace(/0+$/, "");
    if (exponent >= -4 && exponent < precision) {
        const [whole, fraction] = exponent >= 0
            ? [kept.slice(0, exponent + 1), strip(kept.slice(exponent + 1))]
            : ["0", strip("0".repeat(-exponent - 1) + kept)];
        return sign + whole + (fraction ? `.${fraction}` : "");
    }
    const fraction = strip(kept.slice(1));
    return `${sign}${kept[0]}${fraction ? `.${fraction}` : ""}e${exponent < 0 ? "-" : "+"}${String(Math.abs(exponent)).padStart(2, "0")}`;
}

// The inputs: coprime periods, so a tile or stride offset cannot hide behind power-of-two
// data. K's second block is raised (rising) or lowered (stable).
export function inputs(testCase) {
    const q = Array.from({ length: ROWS }, (_, row) =>
        Array.from({ length: WIDTH }, (_, d) => ((row * 17 + d * 11) % 31 + 1) / 32));
    const k = Array.from({ length: KEYS }, (_, key) => {
        const bias = key < BLOCK ? 0 : (testCase === "rising" ? 0.75 : -1.0);
        return Array.from({ length: WIDTH }, (_, d) => ((key * 13 + d * 7) % 29 - 14) / 32 + bias);
    });
    const v = Array.from({ length: KEYS }, (_, key) =>
        Array.from({ length: WIDTH }, (_, d) => ((key * 19 + d * 23) % 37 - 18) / 16));
    return [q, k, v];
}

// Finite-input reference for fp16_raw_window25_rz_v1 (fa.launch.py mma_group): one fused
// group of CORE_K products plus C, SF Tensor tcgen05's raw-exponent rule, per core step.
// The inputs are exact fp16 values, so each product is exact in a double; every product
// and C is cut to whole units of 2^quantum toward zero (exact: a power-of-two scale, and
// each part is below 2^28) and the units are summed as integers. See
// third_party/tcgen05-LICENSE and src/machine/mma_numeric.cpp for provenance. Written
// without a list made per call, as it is called about a million times a launch.
export function mmaGroup(a, b, c) {
    let finite = a.length === CORE_K && b.length === CORE_K && Number.isFinite(c);
    for (let j = 0; finite && j < CORE_K; j++) finite = Number.isFinite(a[j]) && Number.isFinite(b[j]);
    if (!finite) throw new Error("mma_group takes CORE_K finite pairs and a finite C");
    // the largest exponent of a nonzero product (each factor's at least -14) or of C (at
    // least -126); none: the sum is 0
    let largest = -Infinity;
    for (let j = 0; j < CORE_K; j++) {
        if (a[j] !== 0 && b[j] !== 0) largest = Math.max(largest, Math.max(exponentOf(a[j]), -14) + Math.max(exponentOf(b[j]), -14));
    }
    if (c !== 0) largest = Math.max(largest, Math.max(exponentOf(c), -126));
    if (largest === -Infinity) return 0;
    const quantum = largest - 25;
    const scale = 2 ** -quantum;
    let units = Math.trunc(c * scale);
    for (let j = 0; j < CORE_K; j++) units += Math.trunc(a[j] * b[j] * scale);
    if (units === 0) return 0;
    const sign = units < 0 ? 0x80000000 : 0;
    const magnitude = Math.abs(units);
    const top = 31 - Math.clz32(magnitude);
    const exponent = top + quantum;
    if (exponent > 127) return floatOfBits(sign | 0x7f800000);
    if (exponent >= -126) {
        const mantissa = top >= 23 ? Math.floor(magnitude / 2 ** (top - 23)) : magnitude * 2 ** (23 - top);
        return floatOfBits(sign | ((exponent + 127) << 23) | (mantissa & 0x7fffff));
    }
    const shift = quantum + 149;
    const fraction = shift >= 0 ? magnitude * 2 ** shift : Math.floor(magnitude / 2 ** -shift);
    return fraction ? floatOfBits(sign | fraction) : 0;
}

export function sumEight(values) {
    const pairs = [0, 2, 4, 6].map((i) => f32(values[i] + values[i + 1]));
    return f32(f32(pairs[0] + pairs[1]) + f32(pairs[2] + pairs[3]));
}

// The reference (fa.launch.py references): the online softmax over the two key blocks
// with the kernel's roundings ("model"), the same without the second block's correction
// of the old output ("broken"), each block's row statistics (maximum, denominator,
// alpha), the second block's P, and direct attention in doubles ("direct"). The model's
// 2^x and 1/x are the machine's own (nanosm.ex2, nanosm.rcp: its special-function unit's
// table). The direct attention uses nothing of the machine's.
export function references(nanosm, q, k, v) {
    const f16 = (value) => halfValue(nanosm.float16Bits(value));
    const [model, direct, broken] = [[], [], []];
    const stats = [[[], [], []], [[], [], []]];
    const finalP = [];
    for (let row = 0; row < ROWS; row++) {
        const scores = [];
        for (let key = 0; key < KEYS; key++) {
            let acc = 0;
            for (let d = 0; d < WIDTH; d += CORE_K) acc = mmaGroup(q[row].slice(d, d + CORE_K), k[key].slice(d, d + CORE_K), acc);
            scores.push(acc);
        }
        let [maximum, denominator] = [-Infinity, 0];
        let output = new Array(WIDTH).fill(0);
        const uncorrected = new Array(WIDTH).fill(0);
        for (let block = 0; block < 2; block++) {
            const raw = scores.slice(block * BLOCK, (block + 1) * BLOCK);
            const newMax = Math.max(maximum, f32(Math.max(...raw) * SCALE));
            const alpha = nanosm.ex2(f32(maximum - newMax));
            const probabilities = raw.map((score) => nanosm.ex2(f32(f32(score * SCALE) - newMax)));
            let blockSum = 0;
            for (let chunk = 0; chunk < BLOCK; chunk += 8) blockSum = f32(blockSum + sumEight(probabilities.slice(chunk, chunk + 8)));
            denominator = f32(f32(denominator * alpha) + blockSum);
            maximum = newMax;
            [maximum, denominator, alpha].forEach((value, field) => stats[block][field].push(value));
            const packed = probabilities.map(f16);
            if (block === 1) {
                finalP.push(packed);
                output = output.map((value) => f32(value * alpha));
            }
            for (let key = 0; key < BLOCK; key += CORE_K) {
                const a = packed.slice(key, key + CORE_K);
                for (let d = 0; d < WIDTH; d++) {
                    const b = Array.from({ length: CORE_K }, (_, j) => v[block * BLOCK + key + j][d]);
                    output[d] = mmaGroup(a, b, output[d]);
                    uncorrected[d] = mmaGroup(a, b, uncorrected[d]); // never corrected for block 1
                }
            }
        }
        const inverse = nanosm.rcp(denominator);
        model.push(...output.map((value) => f32(value * inverse)));
        broken.push(...uncorrected.map((value) => f32(value * inverse)));
        const natural = Array.from({ length: KEYS }, (_, key) =>
            pythonSum(q[row].map((x, d) => x * k[key][d])) / Math.sqrt(WIDTH));
        const peak = Math.max(...natural);
        const weights = natural.map((score) => exp(score - peak));
        const total = pythonSum(weights);
        for (let d = 0; d < WIDTH; d++) direct.push(pythonSum(weights.map((weight, key) => weight * v[key][d])) / total);
    }
    return { model, direct, broken, stats, p: finalP };
}

// The largest difference, or a failure (fa.launch.py check_close): { error, detail }.
export function checkClose(actual, expected, limit, label) {
    if (actual.length !== expected.length || !actual.every(Number.isFinite)) {
        return { error: null, detail: `${label}: incomplete or nonfinite result` };
    }
    let worst = 0;
    const errors = actual.map((value, i) => Math.abs(value - expected[i]));
    errors.forEach((error, i) => { if (error > errors[worst]) worst = i; });
    const detail = errors[worst] > limit
        ? `${label}: index ${worst}, actual=${actual[worst]}, expected=${expected[worst]}, error=${errors[worst]} > ${limit}`
        : null;
    return { error: errors[worst], detail };
}

// Where byte `byte` of row `row` of a swizzle64 tile at `base` is stored, src/layout.hpp's
// rule restated (fa32.launch.py swizzle64): the address's own row number R (not counted
// from the tile) XORs its 16-byte piece's slot with R % 4 and its word with (R // 4) % 4.
function swizzle64(base, spacing, row, byte) {
    if (!(spacing >= 64 && (spacing & (spacing - 1)) === 0 && base % spacing === 0)) throw new Error("not a swizzle64 tile");
    const natural = base + row * spacing + byte;
    const key = Math.floor(natural / spacing);
    return natural ^ ((key % 4) << 4) ^ ((Math.floor(key / 4) % 4) << 2);
}

// Every element of a stored tile against expected(row, column), exactly: null, or what
// differs. element "e" is fp16, "f" fp32.
export function checkTile(result, base, spacing, rows, columns, element, expected, label) {
    const size = element === "e" ? 2 : 4;
    const stored = result.shmem(base, rows * spacing);
    const view = new DataView(stored.buffer, stored.byteOffset, stored.byteLength);
    const seen = new Set();
    for (let row = 0; row < rows; row++) {
        for (let col = 0; col < columns; col++) {
            const offset = swizzle64(base, spacing, row, size * col) - base;
            seen.add(offset);
            const actual = element === "e" ? halfValue(view.getUint16(offset, true)) : view.getFloat32(offset, true);
            if (actual !== expected(row, col)) return `${label}: row=${row}, col=${col}: ${actual} != ${expected(row, col)}`;
        }
    }
    return seen.size === rows * columns ? null : `${label}: addresses are not a bijection`;
}

// Algorithmic counts, not a pinned performance result (fa32.launch.py EXPECTED_COUNTERS,
// whose comments say where each comes from).
const EXPECTED_COUNTERS = {
    tma: {
        commands: 8, completed: 8, logical_bytes: 57344, useful_bytes: 57344, sector_bytes: 57344,
        port_requests: 1792, port_rounds: 1792,
    },
    gmem: { commands: 0, sectors: 1792, beats: 7168, bytes: 57344 },
    shmem: { requests: 2336, rounds: 2336 },
    mma: {
        commands: 64, input_steps: 8192, result_steps: 8192, shmem_rounds: 8704, a_block_reads: 512,
        recurrence_stalls: 0,
    },
    tmem: { load_beats: 1536, store_beats: 256 },
    sfu: { ops: 524, busy_cycles: 2096 },
};

export function checkCounters(summary, expectedCounters) {
    for (const [engine, expected] of Object.entries(expectedCounters)) {
        const line = summary.split("\n").find((text) => text.startsWith(engine + ":"));
        const actual = Object.fromEntries(Array.from(line.matchAll(/(\w+)=(\d+)/g), ([, key, value]) => [key, Number(value)]));
        for (const [key, value] of Object.entries(expected)) {
            if (actual[key] !== value) return `${engine}.${key}: ${actual[key] ?? "None"} != ${value}`;
        }
    }
    return null;
}

export default function fa32(nanosm, kernel, { profile, name = "kernel.qtx", trace = false, testCase = "rising" }) {
    const [q, k, v] = inputs(testCase);
    const ref = references(nanosm, q, k, v);
    const secondAlpha = ref.stats[1][2];
    if (testCase === "rising") {
        if (!secondAlpha.every((alpha) => alpha > 0 && alpha < 1)) throw new Error("test must exercise every row's correction");
        const sensitivity = Math.max(...ref.model.map((value, i) => Math.abs(value - ref.broken[i])));
        if (!(sensitivity > 1e-3)) throw new Error("data would not catch omitted old-O correction");
    } else if (!secondAlpha.every((alpha) => alpha === 1)) {
        throw new Error("stable-max control is not stable");
    }

    // The kernel's signature is the four descriptors, one per tensor, all swizzle64 (the
    // profile's mma.layout): Q a 32-row tile (one per query tile), K a 64-row tile (one per
    // key block), V the same tile transposed, so its stored rows are the 64 channels, 64
    // keys each (the tensor core reads B's K along a row); O 32 fp32 rows per store.
    const fp16 = (base, rows, tileRows, transposed = false) => nanosm.tmaDesc({
        base, dimensions: [WIDTH, rows], tile: [WIDTH, tileRows], elementBytes: 2, layout: "swizzle64", transposed,
    });
    const args = {
        QDESC: fp16(Q_GLOBAL, ROWS, QUERY_TILE),
        KDESC: fp16(K_GLOBAL, KEYS, BLOCK),
        VDESC: fp16(V_GLOBAL, KEYS, BLOCK, true),
        ODESC: nanosm.tmaDesc({
            base: O_GLOBAL, dimensions: [WIDTH, ROWS], tile: [WIDTH, QUERY_TILE], elementBytes: 4, layout: "swizzle64",
        }),
    };
    const launch = new nanosm.Launch({ kernel, profile, name, args });
    for (const [base, matrix] of [[Q_GLOBAL, q], [K_GLOBAL, k], [V_GLOBAL, v]]) {
        const values = matrix.flat();
        const view = new DataView(new ArrayBuffer(2 * values.length));
        values.forEach((value, i) => view.setUint16(2 * i, nanosm.float16Bits(value), true));
        launch.gmem.write(base, new Uint8Array(view.buffer));
    }
    // Poison the output and P so unwritten entries cannot pass as launch zeros (P's
    // addresses are the kernel's, a test's look inside, not part of launching). Block b's
    // P is the two tiles PBUF[2 b] and PBUF[2 b + 1], side by side: 64 rows of 128 bytes.
    launch.gmem.f32(O_GLOBAL, new Array(ROWS * WIDTH).fill(NaN));
    const poison = new Uint8Array(2 * ROWS * BLOCK);
    for (let i = 0; i < poison.length; i += 2) [poison[i], poison[i + 1]] = [0x00, 0x7e];
    for (let block = 0; block < 2; block++) launch.testShmem.write(launch.symbol(`PBUF[${2 * block}]`), poison);

    // Where the kernel keeps what the checks look at (its .shmem objects, placed by qtxc).
    const STATS = [0, 1].map((block) => launch.symbol(`STATS[${block}]`));
    const K_SHARED = [0, 1].map((block) => launch.symbol(`KBUF[${block}]`));   // 64 rows of 128 bytes
    const V_SHARED = [0, 1].map((block) => launch.symbol(`VBUF[${block}]`));   // 64 channel rows of 64 keys
    // [key block][query tile]: 32 rows of 128 bytes
    const P_SHARED = [0, 1].map((block) => [0, 1].map((t) => launch.symbol(`PBUF[${2 * block + t}]`)));
    const O_STAGED = [0, 1].map((t) => launch.symbol(`OSTAGE[${t}]`));         // 32 rows of 256 bytes

    const result = launch.run({ trace, maxTraceEvents: 1_000_000, cycleLimit: 1_000_000 });
    const output = result.gmemF32(O_GLOBAL, ROWS * WIDTH);
    const online = checkClose(output, ref.model, 2e-6, "quantized online reference");
    const attention = checkClose(output, ref.direct, 2e-4, "direct attention");
    const mismatches = output.map((value, i) => (value !== ref.model[i] ? i : -1)).filter((i) => i >= 0);

    const statistics = [];
    for (let block = 0; block < 2; block++) {
        ref.stats[block].forEach((values, field) => {
            const stored = result.shmem(STATS[block] + field * 256, 256);
            const view = new DataView(stored.buffer, stored.byteOffset, stored.byteLength);
            const actual = Array.from({ length: 64 }, (_, i) => view.getFloat32(4 * i, true));
            statistics.push(checkClose(actual, values, 1e-5, `block ${block} row statistic ${field}`).detail);
        });
    }
    // Query tile t's P rows (block 1's buffer, the one the check reads) and staged output
    // rows are its own 32-row tiles. Then the stage buffers nothing overwrote (the staged
    // output lies over Q and K block 0): K block 1, V blocks 0 and 1. V's stored row is a
    // channel, its positions the keys.
    const pTiles = [0, 1].map((t) => checkTile(result, P_SHARED[1][t], 128, QUERY_TILE, BLOCK, "e",
        (row, col) => ref.p[QUERY_TILE * t + row][col], `P of query tile ${t} (block 1)`));
    const staged = [0, 1].map((t) => checkTile(result, O_STAGED[t], 256, QUERY_TILE, WIDTH, "f",
        (row, col) => ref.model[(QUERY_TILE * t + row) * WIDTH + col], `staged output, tile ${t}`));
    const stages = [
        checkTile(result, K_SHARED[1], 128, BLOCK, WIDTH, "e", (row, col) => k[BLOCK + row][col], "K block 1"),
        ...[0, 1].map((b) => checkTile(result, V_SHARED[b], 128, WIDTH, BLOCK, "e",
            (channel, key) => v[BLOCK * b + key][channel], `V block ${b}`)),
    ];
    // The kernel's own counts, and the launch copy's part: its launch block (four
    // descriptors, fifteen barrier states: 384 bytes) comes from global memory as one
    // more TMA load, 12 sectors.
    const counters = checkCounters(result.summary, nanosm.launchCopyCounters(
        EXPECTED_COUNTERS, launch.copiedBytes, { blockAddress: launch.blockAddress }));

    const error = (found) => (found.error === null ? "-" : general(found.error, 3));
    const first = (details) => details.find((detail) => detail !== null) ?? null;
    const whole = (count) => count.toLocaleString("en-US");
    const checks = [
        { name: "Online error", ok: online.detail === null, value: error(online), detail: online.detail },
        { name: "Attention error", ok: attention.detail === null, value: error(attention), detail: attention.detail },
        {
            name: "Outputs", ok: mismatches.length === 0,
            value: `${whole(ROWS * WIDTH - mismatches.length)} of ${whole(ROWS * WIDTH)}`,
            detail: mismatches.length ? `output differs from the quantized reference at ${mismatches.length} ` +
                `places, first index ${mismatches[0]}` : null,
        },
        ...[["Row statistics", statistics], ["P", pTiles], ["Staged output", staged], ["K and V", stages],
            ["Counters", [counters]]].map(([checkName, details]) =>
            ({ name: checkName, ok: first(details) === null, value: first(details) === null ? "ok" : "wrong", detail: first(details) })),
    ];
    return {
        passed: checks.every((check) => check.ok), checks, launch, result,
        onlineError: online.error, attentionError: attention.error, secondAlpha,
    };
}
