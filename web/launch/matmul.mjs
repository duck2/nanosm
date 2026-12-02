// C = A x B on the tensor core: A 32 x 16 fp16, B 16 x 64 fp16, C 32 x 64 fp32:
// the launch of docs/examples/tensor-core/matmul.qtx. The playground runs this
// file as launch.js, and web/launch/matmul.launch.mjs runs it under Node.
//
// A launch script is a module whose default export gets the nanosm module
// (web/nanosm.mjs), the kernel's qtx text and options; it sets up memory,
// runs, checks the answer and returns { passed, checks, launch, result }.
// Each check is { name, ok, value, detail }; the caller reads result (the
// run's Result) and closes it. The kernel's `.warps 1` gives the warp count.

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

// Multiples of 1/8 in [-2, 2): every product and every sum is exact in fp32, so the answer
// must equal plain arithmetic bit for bit.
const rng = new PythonRandom(1);
const a = Array.from({ length: M }, () => Array.from({ length: K }, () => rng.randrange(-16, 16) / 8));
const b = Array.from({ length: K }, () => Array.from({ length: N }, () => rng.randrange(-16, 16) / 8));

export default function matmul(nanosm, kernel, { profile, name = "kernel.qtx", trace = false }) {
    const halves = (rows) => {
        const values = rows.flat();
        const view = new DataView(new ArrayBuffer(2 * values.length));
        values.forEach((value, index) => view.setUint16(2 * index, nanosm.float16Bits(value), true));
        return new Uint8Array(view.buffer);
    };

    // B is K rows of N in global memory. The tensor core wants it as N rows of K, so the
    // descriptor is transposed: dimension 0 (n, 64 long) becomes the stored rows, and each
    // stored row holds the 16 k values, 32 bytes.
    const bdesc = nanosm.tmaDesc({
        base: B, dimensions: [N, K], tile: [N, K], elementBytes: 2, layout: "swizzle64", transposed: true,
    });

    const launch = new nanosm.Launch({ kernel, profile, name, args: { BDESC: bdesc, A, C } });
    launch.gmem.write(A, halves(a));
    launch.gmem.write(B, halves(b));
    launch.gmem.f32(C, new Array(M * N).fill(NaN)); // nothing unwritten passes
    const result = launch.run({ trace });

    const got = result.gmemF32(C, M * N);
    const want = Array.from({ length: M * N }, (_, i) => {
        const [m, n] = [Math.floor(i / N), i % N];
        let sum = 0;
        for (let k = 0; k < K; k++) sum += a[m][k] * b[k][n];
        return sum;
    });
    const wrong = [];
    got.forEach((g, i) => { if (g !== want[i]) wrong.push([Math.floor(i / N), i % N, g, want[i]]); });
    const checks = [{
        name: "Outputs", ok: wrong.length === 0,
        value: `${(M * N - wrong.length).toLocaleString("en-US")} of ${(M * N).toLocaleString("en-US")}`,
        detail: wrong.length ? JSON.stringify(wrong.slice(0, 8)) : null,
    }];
    return { passed: checks.every((check) => check.ok), checks, launch, result };
}
