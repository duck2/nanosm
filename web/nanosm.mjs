// nanosm from JavaScript: the C API (src/capi.h) of the WebAssembly build, and a
// launch over it. What nanosm/_native.py and nanosm/launch.py are for Python, as
// far as a launch script needs: compile a qtx kernel against a profile, write
// global memory and the arguments, run, read memory, the summary and the trace.
//
// Plain JavaScript with no dependency and no file system: a caller passes text
// and bytes in and writes files itself, so the same module serves Node and a
// page. Load the WebAssembly module once (load), then use the rest.

export const OK = 0;
export const INVALID_HANDLE = 0;
export const SIZE_ERROR = (1n << 64n) - 1n;
export const TRACE_TIMELINE = 1 << 0;
export const TRACE_DEBUG = 1 << 1;

let lib = null;

// Loads the build's ES module (nanosm_wasm.mjs, beside its .wasm) from a URL:
// a file: URL under Node, a page's URL in a browser.
export async function load(moduleUrl) {
    const { default: createModule } = await import(String(moduleUrl));
    lib = await createModule();
}

function api() {
    if (lib === null) throw new Error("nanosm is not loaded; call load(moduleUrl) first");
    return lib;
}

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });

function bytesOf(value) {
    if (typeof value === "string") return encoder.encode(value);
    if (value instanceof Uint8Array) return value;
    if (ArrayBuffer.isView(value)) return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
    if (value instanceof ArrayBuffer) return new Uint8Array(value);
    throw new TypeError("expected text or bytes");
}

// Copies each input into linear memory, calls body with their addresses and
// sizes ([address, BigInt size] per input), and frees them again.
function withInputs(inputs, body) {
    const module = api();
    const pieces = inputs.map(bytesOf);
    const addresses = pieces.map((piece) => module._malloc(Math.max(piece.length, 1)));
    try {
        pieces.forEach((piece, index) => module.HEAPU8.set(piece, addresses[index]));
        return body(pieces.flatMap((piece, index) => [addresses[index], BigInt(piece.length)]));
    } finally {
        addresses.forEach((address) => module._free(address));
    }
}

// A caller-owned output buffer of `size` bytes: body gets its address, and
// the bytes are copied out afterwards.
function withOutput(size, body) {
    const module = api();
    const address = module._malloc(Math.max(size, 1));
    try {
        const status = body(address);
        return [status, module.HEAPU8.slice(address, address + size)];
    } finally {
        module._free(address);
    }
}

export function lastError() {
    const module = api();
    const size = Number(u64(module._nanosm_last_error(0, 0n)));
    const [, bytes] = withOutput(size + 1, (output) => module._nanosm_last_error(output, BigInt(size + 1)));
    return decoder.decode(bytes.subarray(0, size));
}

function check(status) {
    if (status !== OK) throw new Error(lastError());
}

// A uint64_t result: WebAssembly hands an i64 to JavaScript as a signed BigInt.
function u64(value) {
    return BigInt.asUintN(64, value);
}

// The string getters' convention (src/capi.h): ask the size, then copy.
function stringResult(call) {
    const size = u64(call(0, 0n));
    if (size === SIZE_ERROR) throw new Error(lastError());
    const [actual, bytes] = withOutput(Number(size) + 1, (output) => u64(call(output, size + 1n)));
    if (actual === SIZE_ERROR) throw new Error(lastError());
    if (actual !== size) throw new Error("nanosm string result changed between size query and copy");
    return decoder.decode(bytes.subarray(0, Number(size)));
}

export function encodeTmaDescriptor(
    base, elementBytes, dimensions, strides, tileLength, tileRows, rowDimension, layout, transposed) {
    const module = api();
    const [status, bytes] = withOutput(64, (output) => module._nanosm_tma_descriptor_encode(
        BigInt(base), elementBytes, ...dimensions, ...strides, tileLength, tileRows, rowDimension,
        layout, transposed, output, 64n));
    check(status);
    return bytes;
}

// What a qtx kernel declares, as JSON text (src/image.hpp emit_kernel_info).
export function kernelInfo(profileJson, qtxSource) {
    const module = api();
    return withInputs([profileJson, qtxSource], (inputs) =>
        stringResult((output, capacity) => module._nanosm_qtx_kernel_info(...inputs, output, capacity)));
}

// The scheduled assembly qtxc makes of a qtx kernel, as text (src/qtxc/qtxc.hpp
// emit_asm).
export function qtxAsm(profileJson, qtxSource) {
    const module = api();
    return withInputs([profileJson, qtxSource], (inputs) =>
        stringResult((output, capacity) => module._nanosm_qtx_asm(...inputs, output, capacity)));
}

export class Session {
    constructor(handle) {
        if (handle === INVALID_HANDLE) throw new Error(lastError());
        this.handle = handle;
    }

    static fromQtx(profileJson, qtxSource, launchStateJson, traceFlags, maxTraceEvents) {
        const module = api();
        return new Session(withInputs([profileJson, qtxSource, launchStateJson], (inputs) =>
            module._nanosm_session_create_qtx(...inputs, traceFlags, BigInt(maxTraceEvents)) >>> 0));
    }

    static fromImage(profileJson, launchImageJson, traceFlags, maxTraceEvents) {
        const module = api();
        return new Session(withInputs([profileJson, launchImageJson], (inputs) =>
            module._nanosm_session_create_image(...inputs, traceFlags, BigInt(maxTraceEvents)) >>> 0));
    }

    liveHandle() {
        if (this.handle === INVALID_HANDLE) throw new Error("nanosm session is closed");
        return this.handle;
    }

    run(cycleLimit) {
        check(api()._nanosm_session_run(this.liveHandle(), BigInt(cycleLimit)));
    }

    get cycle() {
        const value = u64(api()._nanosm_session_cycle(this.liveHandle()));
        if (value === SIZE_ERROR) throw new Error(lastError());
        return Number(value);
    }

    get summary() {
        return this.string("_nanosm_session_summary");
    }

    get traceJson() {
        return this.string("_nanosm_session_trace_json");
    }

    get launchImage() {
        return this.string("_nanosm_session_launch_image");
    }

    string(name) {
        const handle = this.liveHandle();
        return stringResult((output, capacity) => api()[name](handle, output, capacity));
    }

    read(name, address, size) {
        if (address < 0 || size < 0) throw new RangeError("memory address and size must be nonnegative");
        const handle = this.liveHandle();
        const [status, bytes] = withOutput(size, (output) => api()[name](handle, BigInt(address), output, BigInt(size)));
        check(status);
        return bytes;
    }

    readGmem(address, size) {
        return this.read("_nanosm_session_read_gmem", address, size);
    }

    readShmem(address, size) {
        return this.read("_nanosm_session_read_shmem", address, size);
    }

    close() {
        if (this.handle !== INVALID_HANDLE) {
            const handle = this.handle;
            this.handle = INVALID_HANDLE;
            check(api()._nanosm_session_destroy(handle));
        }
    }
}

// x rounded to a whole number, a tie to the even one.
function roundHalfEven(x) {
    const whole = Math.floor(x);
    const rest = x - whole;
    if (rest !== 0.5) return rest < 0.5 ? whole : whole + 1;
    return whole % 2 === 0 ? whole : whole + 1;
}

// The bits of fp16 (IEEE binary16) nearest a number, ties to even: Python's
// struct format "e". A finite number that rounds past 65504 is refused, as
// Python refuses it; infinities pass, and NaN becomes the quiet NaN 0x7e00.
export function float16Bits(value) {
    if (Number.isNaN(value)) return 0x7e00;
    const sign = value < 0 || Object.is(value, -0) ? 0x8000 : 0;
    const magnitude = Math.abs(value);
    if (magnitude === Infinity) return sign | 0x7c00;
    if (magnitude < 2 ** -14) return sign | roundHalfEven(magnitude * 2 ** 24); // subnormal, units of 2^-24
    let exponent = Math.floor(Math.log2(magnitude));
    if (2 ** exponent > magnitude) exponent--;
    if (2 ** (exponent + 1) <= magnitude) exponent++;
    // The significand in 1024ths, 1024..2048; 2048 carries into the exponent.
    const bits = ((exponent + 15) << 10) + roundHalfEven(magnitude / 2 ** exponent * 1024) - 1024;
    if (bits >= 0x7c00) throw new RangeError("float too large to pack with e format");
    return sign | bits;
}

// The special-function unit's four functions, as the machine computes them (its own
// table, docs/machine.md: not Math's, and not correctly rounded). The argument is taken as
// a single-precision value and so is the result. For a launch's reference that follows
// its kernel bit for bit.
const sfuWord = new DataView(new ArrayBuffer(4));
function sfu(name, value) {
    sfuWord.setFloat32(0, value);
    sfuWord.setUint32(0, api()[`_nanosm_sfu_${name}`](sfuWord.getUint32(0)) >>> 0);
    return sfuWord.getFloat32(0);
}
export const ex2 = (value) => sfu("ex2", value);     // 2^value
export const rcp = (value) => sfu("rcp", value);     // 1 / value
export const lg2 = (value) => sfu("lg2", value);     // log2(value)
export const rsqrt = (value) => sfu("rsqrt", value); // 1 / sqrt(value)

function hex(bytes) {
    return Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

// Bytes the launch writes into a memory before the first cycle (launch.py
// SparseMemory): global memory holds the inputs.
export class SparseMemory {
    constructor() {
        this.segments = [];
    }

    write(address, data) {
        const payload = bytesOf(data);
        if (address < 0) throw new RangeError("memory address must be nonnegative");
        if (payload.length === 0) throw new RangeError("memory segment must not be empty");
        this.segments.push({ address, bytes: hex(payload) });
    }

    u32(address, values) {
        const items = Array.from(values);
        const view = new DataView(new ArrayBuffer(4 * items.length));
        items.forEach((value, index) => view.setUint32(4 * index, value, true));
        this.write(address, new Uint8Array(view.buffer));
    }

    f32(address, values) {
        const items = Array.from(values);
        const view = new DataView(new ArrayBuffer(4 * items.length));
        items.forEach((value, index) => view.setFloat32(4 * index, value, true));
        this.write(address, new Uint8Array(view.buffer));
    }
}

// A TMA descriptor (src/tma_descriptor.hpp), the argument for a `.param desc`:
// its 64 bytes. The same keywords as launch.py tma_desc: dimensions d0 .. d3 in
// elements (one to four; the missing ones are 1), strides s1 .. s(n-1) in
// elements (default: dense), tile [length] or [length, rows], rowDimension
// (1..3), layout "dense" or "swizzle64", transposed (swizzle64 only).
export function tmaDesc({
    base, dimensions, tile, elementBytes = 4, strides = null, rowDimension = 1, layout = "dense",
    transposed = false,
}) {
    if (dimensions.length < 1 || dimensions.length > 4) {
        throw new RangeError("tma dimensions must have one to four values");
    }
    const dims = [...dimensions, 1, 1, 1].slice(0, 4);
    if (strides === null) {
        strides = [1, 2, 3].map((k) => dims[0] * (k > 1 ? dims[1] : 1) * (k > 2 ? dims[2] : 1));
    } else if (strides.length !== dimensions.length - 1) {
        throw new RangeError("tma strides must have one value per dimension after the first");
    } else {
        strides = [...strides, 1, 1, 1].slice(0, 3);
    }
    if (tile.length !== 1 && tile.length !== 2) throw new RangeError("tma tile must be [length] or [length, rows]");
    const [length, rows] = [...tile, 1];
    const layoutCode = { dense: 0, swizzle64: 1 }[layout];
    if (layoutCode === undefined) throw new RangeError("tma layout must be 'dense' or 'swizzle64'");
    for (const [name, values] of [["dimensions", dims], ["strides", strides], ["elementBytes", [elementBytes]],
        ["tile", [length, rows]], ["rowDimension", [rowDimension]]]) {
        if (values.some((value) => !Number.isInteger(value) || value < 0 || value > 0xFFFFFFFF)) {
            throw new RangeError(`tma ${name} is outside the C ABI range`);
        }
    }
    if (typeof transposed !== "boolean") throw new TypeError("tma transposed must be a boolean");
    return encodeTmaDescriptor(
        base, elementBytes, dims, strides, length, rows, rowDimension, layoutCode, transposed ? 1 : 0);
}

export class Result {
    constructor(session) {
        this.session = session;
    }

    get cycle() {
        return this.session.cycle;
    }

    get summary() {
        return this.session.summary;
    }

    // The Perfetto trace, as JSON text (a run with trace: true).
    get traceJson() {
        return this.session.traceJson;
    }

    gmem(address, size) {
        return this.session.readGmem(address, size);
    }

    shmem(address, size) {
        return this.session.readShmem(address, size);
    }

    gmemF32(address, count) {
        const bytes = this.gmem(address, 4 * count);
        const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
        return Array.from({ length: count }, (_, index) => view.getFloat32(4 * index, true));
    }

    close() {
        this.session.close();
    }
}

// `expected` (summary line -> counter -> value: a kernel's own algorithmic
// counts) with the launch copy's part added (launch.py launch_copy_counters):
// one TMA load of `copiedBytes` in whole sectors, each one global read and one
// shared-memory round, counted from where the block starts inside its first
// sector. Keys a script does not pin are left alone.
export function launchCopyCounters(expected, copiedBytes,
    { sectorBytes = 32, busBytes = 8, blockAddress = null } = {}) {
    const offset = blockAddress === null ? 0 : blockAddress % sectorBytes;
    const sectors = copiedBytes ? Math.ceil((offset + copiedBytes) / sectorBytes) : 0;
    const extra = {
        tma: {
            commands: copiedBytes ? 1 : 0, completed: copiedBytes ? 1 : 0, logical_bytes: copiedBytes,
            useful_bytes: copiedBytes, sector_bytes: sectors * sectorBytes, port_requests: sectors,
            port_rounds: sectors,
        },
        gmem: { sectors, beats: sectors * sectorBytes / busBytes, bytes: sectors * sectorBytes },
        shmem: { requests: sectors, rounds: sectors },
    };
    const result = {};
    for (const [line, counters] of Object.entries(expected)) result[line] = { ...counters };
    for (const [line, counters] of Object.entries(extra)) {
        for (const [key, value] of Object.entries(counters)) {
            if (result[line] !== undefined && key in result[line]) result[line][key] += value;
        }
    }
    return result;
}

// One launch of a kernel (launch.py Launch): its qtx text, the profile's JSON
// text, its arguments and the host's global memory. `name` labels qtxc's
// warnings. args: one value per parameter, by name ({A: 0, ...}) or in the
// signature's order ([0, ...]): a number for ptr, u32 and f32, the bytes of
// tmaDesc(...) for desc. warps: needed only when the kernel does not say
// `.warps`. blockAddress: where the launch block goes in global memory (null:
// the top). testShmem: bytes written into shared memory before the first cycle,
// untimed (launch.py test_shmem: a test's look inside, not part of launching).
export class Launch {
    constructor({ kernel, profile, name = "kernel", warps = null, args = null, blockAddress = null }) {
        if (warps !== null && warps <= 0) throw new RangeError("active warp count must be positive");
        if (blockAddress !== null && blockAddress < 0) {
            throw new RangeError("the launch block's global address is negative");
        }
        this.kernel = kernel;
        this.profile = profile;
        this.name = name;
        this.blockAddress = blockAddress;
        this.info = JSON.parse(kernelInfo(profile, kernel));
        for (const warning of this.info.warnings ?? []) console.warn(`qtxc: warning: ${name}: ${warning}`);
        this.requestedWarps = warps;
        this.args = this.named(args);
        this.gmem = new SparseMemory();
        this.testShmem = new SparseMemory();
    }

    // The kernel's parameters in order: [type, name].
    get signature() {
        return this.info.params.map((param) => [param.type, param.name]);
    }

    get warps() {
        return this.requestedWarps ?? Number(this.info.warps);
    }

    // The bytes the launch copy brings from global memory into shared memory.
    get copiedBytes() {
        return this.info.flags.length ? Number(this.info.block.bytes) : 0;
    }

    get warnings() {
        return [...(this.info.warnings ?? [])];
    }

    // The value of a name in the kernel's qtx (launch.py symbol): an .equ constant, a
    // section's (a parameter's, an mbar's, a .data's) address in shared memory, or a memory
    // object's (.shmem: a byte address, .tmem: a word address). "NAME[i]" is element i of an
    // array (an object's, or an .mbar's barrier i). For a test that looks inside the
    // kernel's memory (testShmem, Result.shmem); a launch does not need it.
    symbol(name) {
        const open = name.indexOf("[");
        if (open >= 0) {
            const [base, rest] = [name.slice(0, open), name.slice(open + 1)];
            if (!rest.endsWith("]") || !/^\d+$/.test(rest.slice(0, -1).trim())) {
                throw new RangeError(`'${name}': an element is written NAME[i] with a number`);
            }
            const index = Number(rest.slice(0, -1).trim());
            let item = (this.info.objects ?? []).find((object) => object.name === base);
            let count;
            let step;
            if (item !== undefined) {
                [count, step] = [Number(item.count), Number(item.stride)];
            } else {
                item = this.info.sections.find((section) => section.name === base && section.kind === "mbar");
                if (item === undefined) throw new RangeError(`${this.name} has no array '${base}'`);
                [count, step] = [Number(item.count ?? 1), 8];
            }
            if (index >= count) throw new RangeError(`${name} is past the end of ${base}, which has ${count} elements`);
            return Number(item.address) + index * step;
        }
        const value = this.info.symbols?.[name];
        if (value === undefined) throw new RangeError(`${this.name} has no symbol '${name}'`);
        return Number(value);
    }

    named(args) {
        if (args === null) return {};
        if (!Array.isArray(args)) return { ...args };
        const names = this.signature.map(([, name]) => name);
        if (args.length > names.length) {
            throw new RangeError(`${args.length} arguments for a kernel with ${names.length} parameters ` +
                `(${names.join(", ") || "none"})`);
        }
        return Object.fromEntries(args.map((value, index) => [names[index], value]));
    }

    // JavaScript has one number type, so the parameter's type decides what a
    // negative whole number is: an f32's value, or (ptr, u32, a name the
    // signature lacks) a negative integer, refused as Python refuses one. Any
    // other number goes to the machine, which refuses a fraction for ptr and u32.
    static argumentJson(name, value, type) {
        if (value instanceof Uint8Array) return hex(value);
        if (typeof value !== "number") throw new TypeError(`launch argument '${name}' must be a number or bytes`);
        if (!Number.isFinite(value)) throw new RangeError(`launch argument '${name}' is not a finite number`);
        if (type !== "f32" && Number.isInteger(value) && value < 0) {
            throw new RangeError(`launch argument '${name}' is negative`);
        }
        return value;
    }

    stateJson() {
        const document = { format: "nanosm-launch-state-v0", test_shmem: this.testShmem.segments, gmem: this.gmem.segments };
        if (this.requestedWarps !== null) document.active_warps = this.requestedWarps;
        if (Object.keys(this.args).length) {
            const types = Object.fromEntries(this.signature.map(([type, name]) => [name, type]));
            document.args = Object.fromEntries(Object.entries(this.args).map(
                ([name, value]) => [name, Launch.argumentJson(name, value, types[name])]));
        }
        if (this.blockAddress !== null) document.block_address = this.blockAddress;
        return JSON.stringify(document);
    }

    run({ trace = false, traceDebug = false, maxTraceEvents = 200_000, cycleLimit = 100_000 } = {}) {
        let flags = 0;
        if (trace || traceDebug) flags |= TRACE_TIMELINE;
        if (traceDebug) flags |= TRACE_DEBUG;
        const session = Session.fromQtx(this.profile, this.kernel, this.stateJson(), flags, maxTraceEvents);
        try {
            session.run(cycleLimit);
            return new Result(session);
        } catch (error) {
            session.close();
            throw error;
        }
    }
}
