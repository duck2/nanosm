// C = A x B on the tensor core: A 32 x 16 fp16, B 16 x 64 fp16, C 32 x 64 fp32.
// docs/examples/tensor-core/matmul.launch.py in JavaScript, on the WebAssembly build.
//
// Run from emu2: node web/launch/matmul.launch.mjs [--trace PATH]
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

import { Launch, float16Bits, load, tmaDesc } from "../nanosm.mjs";

const { values: args } = parseArgs({ options: { trace: { type: "string" } } });

const ROOT = fileURLToPath(new URL("../..", import.meta.url));
const HERE = join(ROOT, "docs", "examples", "tensor-core");
const [M, N, K] = [32, 64, 16];
const [A, B, C] = [0, 4096, 8192];

// Python's random.Random(seed) (MT19937, seeded by init_by_array) and its
// randrange(start, stop), so the inputs are the Python twin's, bit for bit.
class PythonRandom {
    constructor(seed) {
        this.state = new Uint32Array(624);
        this.index = 624;
        this.seed([seed >>> 0]);
    }

    seed(key) {
        const mt = this.state;
        mt[0] = 19650218;
        for (let i = 1; i < 624; i++) mt[i] = Math.imul(1812433253, mt[i - 1] ^ (mt[i - 1] >>> 30)) + i;
        let [i, j] = [1, 0];
        for (let k = Math.max(624, key.length); k > 0; k--) {
            mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1664525)) + key[j] + j;
            i++;
            j++;
            if (i >= 624) {
                mt[0] = mt[623];
                i = 1;
            }
            if (j >= key.length) j = 0;
        }
        for (let k = 623; k > 0; k--) {
            mt[i] = (mt[i] ^ Math.imul(mt[i - 1] ^ (mt[i - 1] >>> 30), 1566083941)) - i;
            i++;
            if (i >= 624) {
                mt[0] = mt[623];
                i = 1;
            }
        }
        mt[0] = 0x80000000;
    }

    next32() {
        const mt = this.state;
        if (this.index >= 624) {
            for (let k = 0; k < 624; k++) {
                const y = (mt[k] & 0x80000000) | (mt[(k + 1) % 624] & 0x7fffffff);
                mt[k] = mt[(k + 397) % 624] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
            }
            this.index = 0;
        }
        let y = mt[this.index++];
        y ^= y >>> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >>> 18;
        return y >>> 0;
    }

    // getrandbits(k) for k <= 32, and randrange's rejection sampling over it.
    randrange(start, stop) {
        const width = stop - start;
        const bits = width.toString(2).length;
        let r = this.next32() >>> (32 - bits);
        while (r >= width) r = this.next32() >>> (32 - bits);
        return start + r;
    }
}

function halves(rows) {
    const values = rows.flat();
    const view = new DataView(new ArrayBuffer(2 * values.length));
    values.forEach((value, index) => view.setUint16(2 * index, float16Bits(value), true));
    return new Uint8Array(view.buffer);
}

await load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));

// Multiples of 1/8 in [-2, 2): every product and every sum is exact in fp32, so the answer
// must equal plain arithmetic bit for bit.
const rng = new PythonRandom(1);
const a = Array.from({ length: M }, () => Array.from({ length: K }, () => rng.randrange(-16, 16) / 8));
const b = Array.from({ length: K }, () => Array.from({ length: N }, () => rng.randrange(-16, 16) / 8));

// B is K rows of N in global memory. The tensor core wants it as N rows of K, so the
// descriptor is transposed: dimension 0 (n, 64 long) becomes the stored rows, and each
// stored row holds the 16 k values, 32 bytes.
const bdesc = tmaDesc({
    base: B, dimensions: [N, K], tile: [N, K], elementBytes: 2, layout: "swizzle64", transposed: true,
});

const launch = new Launch({
    kernel: readFileSync(join(HERE, "matmul.qtx")), profile: readFileSync(join(ROOT, "profiles", "nanosm-v0.json")),
    name: "matmul.qtx", args: { BDESC: bdesc, A, C },
});
launch.gmem.write(A, halves(a));
launch.gmem.write(B, halves(b));
launch.gmem.f32(C, new Array(M * N).fill(NaN)); // nothing unwritten passes

const result = launch.run({ trace: args.trace !== undefined });
try {
    if (args.trace !== undefined) {
        mkdirSync(dirname(args.trace), { recursive: true });
        writeFileSync(args.trace, result.traceJson);
    }
    const got = result.gmemF32(C, M * N);
    const want = Array.from({ length: M * N }, (_, i) => {
        const [m, n] = [Math.floor(i / N), i % N];
        let sum = 0;
        for (let k = 0; k < K; k++) sum += a[m][k] * b[k][n];
        return sum;
    });
    const wrong = got.flatMap((g, i) => (g !== want[i] ? [[Math.floor(i / N), i % N, g, want[i]]] : []));
    if (wrong.length) throw new Error(JSON.stringify(wrong.slice(0, 8)));
    console.log(`matmul ok in ${result.cycle} cycles`);
    process.stdout.write(result.summary);
} finally {
    result.close();
}
