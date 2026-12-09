// Shared pure-ES-module runtime for nanosm KernelBench tasks.
// No node:* imports: every task's launch.mjs imports this module and can run
// unchanged in both Node and the browser Playground worker.

export const GMEM_BYTES = 1048576;
export const LAUNCH_BLOCK_HEADROOM = 16384;
export const ALIGN_BYTES = 64;
export const GUARD_BYTES = 512;
export const GUARD_BYTE = 0xA5;
export const POISON_U32 = 0x7fbadbad; // quiet NaN in IEEE binary32
export const CASE_BASE_SHIFT = 4096;
export const CASE_GAP_SHIFT = 256;

const decoder = new TextDecoder("utf-8", { fatal: true });

// Replace any semicolon with a comma so printed messages never contain one.
export function plain(text) {
    return String(text).replace(/\s*;\s*/g, ", ").replace(/\s+/g, " ").trim();
}

export function textOf(value) {
    if (typeof value === "string") return value;
    if (value instanceof Uint8Array) return decoder.decode(value);
    if (ArrayBuffer.isView(value)) {
        return decoder.decode(new Uint8Array(value.buffer, value.byteOffset, value.byteLength));
    }
    if (value instanceof ArrayBuffer) return decoder.decode(new Uint8Array(value));
    throw new TypeError("expected string or byte view");
}

function alignUp(value, alignment) {
    const rem = value % alignment;
    return rem === 0 ? value : value + (alignment - rem);
}

// Deterministic seeded PRNG: splitmix32 seed mix feeding mulberry32.
export function createRng(seed) {
    let s = (seed >>> 0) + 0x9e3779b9;
    s = Math.imul(s ^ (s >>> 16), 0x85ebca6b);
    s = Math.imul(s ^ (s >>> 13), 0xc2b2ae35);
    let state = (s ^ (s >>> 16)) >>> 0;
    let spare = null;

    function nextU32() {
        state = (state + 0x6d2b79f5) >>> 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return (t ^ (t >>> 14)) >>> 0;
    }

    function uniform(lo = 0, hi = 1) {
        return lo + (nextU32() / 0x100000000) * (hi - lo);
    }

    function signed(bound = 1) {
        return uniform(-bound, bound);
    }

    function normal(mean = 0, std = 1) {
        if (spare !== null) {
            const z = spare;
            spare = null;
            return mean + std * z;
        }
        const u1 = Math.max(uniform(0, 1), 1e-12);
        const u2 = uniform(0, 1);
        const mag = Math.sqrt(-2.0 * Math.log(u1));
        const angle = 2.0 * Math.PI * u2;
        spare = mag * Math.sin(angle);
        return mean + std * (mag * Math.cos(angle));
    }

    function bernoulli(p = 0.5) {
        return uniform(0, 1) < p ? 1 : 0;
    }

    function int(lo, hiExclusive) {
        return lo + Math.floor(uniform(0, 1) * (hiExclusive - lo));
    }

    return { nextU32, uniform, signed, normal, bernoulli, int };
}

export function fillUniformF32(rng, count, lo = 0, hi = 1) {
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = Math.fround(rng.uniform(lo, hi));
    return out;
}

export function fillSignedF32(rng, count, bound = 1) {
    return fillUniformF32(rng, count, -bound, bound);
}

export function fillNormalF32(rng, count, mean = 0, std = 1, clip = null) {
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
        let v = rng.normal(mean, std);
        if (clip !== null) v = Math.max(-clip, Math.min(clip, v));
        out[i] = Math.fround(v);
    }
    return out;
}

export function fillMaskU32(rng, count, probOne = 0.5) {
    const out = new Uint32Array(count);
    for (let i = 0; i < count; i++) out[i] = rng.bernoulli(probOne);
    return out;
}

export function f32ToBytes(values) {
    const view = new DataView(new ArrayBuffer(values.length * 4));
    for (let i = 0; i < values.length; i++) view.setFloat32(i * 4, values[i], true);
    return new Uint8Array(view.buffer);
}

export function u32ToBytes(values) {
    const view = new DataView(new ArrayBuffer(values.length * 4));
    for (let i = 0; i < values.length; i++) view.setUint32(i * 4, values[i] >>> 0, true);
    return new Uint8Array(view.buffer);
}

export function bytesToF32(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const count = Math.floor(bytes.byteLength / 4);
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) out[i] = view.getFloat32(i * 4, true);
    return out;
}

// Exact numeric value of an IEEE binary16 bit pattern.
export function halfValue(bits) {
    const sign = (bits & 0x8000) ? -1 : 1;
    const exponent = (bits >> 10) & 31;
    const fraction = bits & 1023;
    if (exponent === 31) return fraction ? NaN : sign * Infinity;
    if (exponent === 0) return sign * fraction * (2 ** -24);
    return sign * (1024 + fraction) * (2 ** (exponent - 25));
}

// Quantize numbers to FP16 bytes (little-endian) and return exact decoded values.
export function quantizeF16(nanosm, numbers) {
    const n = numbers.length;
    const view = new DataView(new ArrayBuffer(n * 2));
    const values = new Float64Array(n);
    for (let i = 0; i < n; i++) {
        const bits = nanosm.float16Bits(numbers[i]);
        view.setUint16(i * 2, bits, true);
        values[i] = halfValue(bits);
    }
    return { bytes: new Uint8Array(view.buffer), values };
}

function makePoisonBytes(byteLength) {
    const buf = new Uint8Array(byteLength);
    const view = new DataView(buf.buffer);
    const words = Math.floor(byteLength / 4);
    for (let i = 0; i < words; i++) view.setUint32(i * 4, POISON_U32, true);
    for (let i = words * 4; i < byteLength; i++) buf[i] = GUARD_BYTE;
    return buf;
}

// Allocate 64-byte aligned GMEM buffers with per-case shifted bases and inter-buffer gaps,
// 512-byte 0xA5 guard bands before and after every output buffer, 0x7fbadbad NaN output
// poison, and exact byte snapshots of every input buffer to verify read-only integrity.
export function allocLayout(caseIndex, specs) {
    if (!Number.isInteger(caseIndex) || caseIndex < 0) {
        throw new RangeError(`caseIndex must be a non-negative integer, got ${caseIndex}`);
    }
    let cursor = alignUp(caseIndex * CASE_BASE_SHIFT, ALIGN_BYTES);
    const interGap = alignUp(caseIndex * CASE_GAP_SHIFT, ALIGN_BYTES);
    const byName = {};
    const list = [];

    for (let i = 0; i < specs.length; i++) {
        const spec = specs[i];
        if (!spec || typeof spec.name !== "string" || !Number.isInteger(spec.bytes) || spec.bytes <= 0) {
            throw new RangeError(`invalid buffer spec at index ${i}`);
        }
        const role = spec.role ?? "input";
        if (role !== "input" && role !== "output") {
            throw new RangeError(`buffer ${spec.name}: role must be 'input' or 'output'`);
        }
        if (i > 0) cursor += interGap;
        const align = Math.max(ALIGN_BYTES, spec.align ?? ALIGN_BYTES);

        let entry;
        if (role === "output") {
            const addr = alignUp(cursor + GUARD_BYTES, align);
            const leadGuard = addr - GUARD_BYTES;
            const trailGuard = addr + spec.bytes;
            cursor = alignUp(trailGuard + GUARD_BYTES, ALIGN_BYTES);
            entry = {
                name: spec.name,
                role,
                addr,
                bytes: spec.bytes,
                leadGuard,
                trailGuard,
                guardBytes: GUARD_BYTES,
                snapshot: null,
            };
        } else {
            const addr = alignUp(cursor, align);
            cursor = alignUp(addr + spec.bytes, ALIGN_BYTES);
            entry = {
                name: spec.name,
                role,
                addr,
                bytes: spec.bytes,
                leadGuard: null,
                trailGuard: null,
                guardBytes: 0,
                snapshot: null,
            };
        }

        if (cursor > GMEM_BYTES - LAUNCH_BLOCK_HEADROOM) {
            throw new RangeError(`layout overflow at buffer ${spec.name}: end ${cursor} exceeds safe GMEM limit`);
        }
        byName[spec.name] = entry;
        list.push(entry);
    }

    function addr(name) {
        const entry = byName[name];
        if (!entry) throw new RangeError(`unknown buffer '${name}'`);
        return entry.addr;
    }

    function writeAll(launch, inputDataByName) {
        const guardFill = new Uint8Array(GUARD_BYTES).fill(GUARD_BYTE);
        for (const entry of list) {
            if (entry.role === "input") {
                const raw = inputDataByName[entry.name];
                if (raw === undefined) throw new Error(`missing input bytes for buffer '${entry.name}'`);
                const bytes = raw instanceof Uint8Array
                    ? raw
                    : new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
                if (bytes.byteLength !== entry.bytes) {
                    throw new RangeError(`buffer '${entry.name}': expected ${entry.bytes} bytes, got ${bytes.byteLength}`);
                }
                entry.snapshot = bytes.slice();
                launch.gmem.write(entry.addr, entry.snapshot);
            } else {
                launch.gmem.write(entry.leadGuard, guardFill);
                launch.gmem.write(entry.addr, makePoisonBytes(entry.bytes));
                launch.gmem.write(entry.trailGuard, guardFill);
            }
        }
    }

    function checkGuards(result) {
        let totalBands = 0;
        let okBands = 0;
        let firstFail = null;
        for (const entry of list) {
            if (entry.role !== "output") continue;
            for (const [side, address] of [["before", entry.leadGuard], ["after", entry.trailGuard]]) {
                totalBands++;
                const bytes = result.gmem(address, entry.guardBytes);
                let badIdx = -1;
                for (let i = 0; i < bytes.length; i++) {
                    if (bytes[i] !== GUARD_BYTE) {
                        badIdx = i;
                        break;
                    }
                }
                if (badIdx < 0) {
                    okBands++;
                } else if (firstFail === null) {
                    const hexGot = bytes[badIdx].toString(16).padStart(2, "0");
                    firstFail = `${entry.name} ${side}-guard corrupted at byte +${badIdx} (addr ${address + badIdx}): got 0x${hexGot}, expected 0xa5`;
                }
            }
        }
        return {
            name: "Guard",
            ok: firstFail === null,
            value: firstFail === null ? `${okBands}/${totalBands} ok` : `${okBands}/${totalBands} intact`,
            detail: firstFail,
        };
    }

    function checkInputsIntact(result) {
        let totalInputs = 0;
        let okInputs = 0;
        let firstFail = null;
        for (const entry of list) {
            if (entry.role !== "input") continue;
            totalInputs++;
            const after = result.gmem(entry.addr, entry.bytes);
            const before = entry.snapshot;
            let badIdx = -1;
            for (let i = 0; i < before.length; i++) {
                if (after[i] !== before[i]) {
                    badIdx = i;
                    break;
                }
            }
            if (badIdx < 0) {
                okInputs++;
            } else if (firstFail === null) {
                const wantHex = before[badIdx].toString(16).padStart(2, "0");
                const gotHex = after[badIdx].toString(16).padStart(2, "0");
                firstFail = `input ${entry.name} modified at byte +${badIdx} (addr ${entry.addr + badIdx}): got 0x${gotHex}, expected 0x${wantHex}`;
            }
        }
        return {
            name: "Inputs intact",
            ok: firstFail === null,
            value: firstFail === null ? `${okInputs}/${totalInputs} ok` : `${okInputs}/${totalInputs} intact`,
            detail: firstFail,
        };
    }

    return {
        caseIndex,
        buffers: byName,
        list,
        endAddress: cursor,
        addr,
        writeAll,
        checkGuards,
        checkInputsIntact,
    };
}

// Verify exact .param count, order, types, and names via nanosm.kernelInfo().
export function checkSignature(info, expectedParams) {
    const got = (info.params ?? []).map((p) => [p.type, p.name]);
    const fmt = (arr) => arr.map(([t, n]) => `${t} ${n}`).join(", ") || "none";
    let ok = got.length === expectedParams.length;
    if (ok) {
        for (let i = 0; i < expectedParams.length; i++) {
            if (got[i][0] !== expectedParams[i][0] || got[i][1] !== expectedParams[i][1]) {
                ok = false;
                break;
            }
        }
    }
    return {
        name: "Signature",
        ok,
        value: ok ? `${got.length} params ok` : "mismatch",
        detail: ok ? null : plain(`expected (${fmt(expectedParams)}), got (${fmt(got)})`),
    };
}

// Strip /* ... */ comments while preserving newline count so line numbers remain accurate.
function stripBlockComments(source) {
    let out = "";
    let i = 0;
    const n = source.length;
    while (i < n) {
        if (source[i] === "/" && i + 1 < n && source[i + 1] === "*") {
            out += "  ";
            i += 2;
            while (i < n && !(source[i] === "*" && i + 1 < n && source[i + 1] === "/")) {
                out += source[i] === "\n" ? "\n" : " ";
                i++;
            }
            if (i < n) {
                out += "  ";
                i += 2;
            }
        } else {
            out += source[i];
            i++;
        }
    }
    return out;
}

// Find standalone identifier occurrences of any name in `names` (ignoring %reg and .prop prefixes).
function findIdentifierHit(text, nameSet) {
    const re = /(?<![A-Za-z0-9_%.])([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])/g;
    let m;
    while ((m = re.exec(text)) !== null) {
        if (nameSet.has(m[1])) return m[1];
    }
    return null;
}

// Split top-level comma-separated operands while respecting [...] brackets.
function splitOperands(text) {
    const parts = [];
    let depth = 0;
    let start = 0;
    for (let i = 0; i < text.length; i++) {
        const ch = text[i];
        if (ch === "[") depth++;
        else if (ch === "]") depth = Math.max(0, depth - 1);
        else if (ch === "," && depth === 0) {
            parts.push(text.slice(start, i).trim());
            start = i + 1;
        }
    }
    const tail = text.slice(start).trim();
    if (tail.length > 0) parts.push(tail);
    return parts;
}

// Static opaque descriptor check: a .param desc symbol may appear ONLY in its own
// `.param desc NAME` declaration and in the descriptor slot of `tma.load.*` / `tma.store.*`.
// Catches lds, lds.uni, sts, umov, mov, add, uadd, ld.param.*, atom.*, .equ aliasing, etc.
export function checkOpaqueDescriptors(kernelSource, descNames) {
    if (!descNames || descNames.length === 0) {
        return { name: "Opaque descriptor", ok: true, value: "n/a", detail: null };
    }
    const nameSet = new Set(descNames);
    const cleaned = stripBlockComments(textOf(kernelSource));
    const lines = cleaned.split(/\r?\n/);

    for (let idx = 0; idx < lines.length; idx++) {
        const lineNo = idx + 1;
        let line = lines[idx];
        // Strip single-line comments (// and ;).
        const semi = line.indexOf(";");
        const slash = line.indexOf("//");
        let cut = line.length;
        if (semi >= 0 && semi < cut) cut = semi;
        if (slash >= 0 && slash < cut) cut = slash;
        line = line.slice(0, cut).trim();
        if (!line) continue;

        // Strip leading labels (LABEL:).
        while (/^[A-Za-z_][A-Za-z0-9_]*\s*:/.test(line)) {
            line = line.replace(/^[A-Za-z_][A-Za-z0-9_]*\s*:\s*/, "");
        }
        if (!line) continue;

        // Strip optional predicate prefix (@p0, @!p1, @%flag, @!%flag).
        line = line.replace(/^@!?%?[A-Za-z_][A-Za-z0-9_]*\s+/, "").trim();
        if (!line) continue;

        const ws = line.search(/\s/);
        const op = (ws < 0 ? line : line.slice(0, ws)).toLowerCase();
        const rest = ws < 0 ? "" : line.slice(ws + 1).trim();

        if (op === ".param") {
            const match = /^desc\s+([A-Za-z_][A-Za-z0-9_]*)$/.exec(rest);
            if (match && nameSet.has(match[1])) continue;
            const hit = findIdentifierHit(rest, nameSet);
            if (hit !== null) {
                return {
                    name: "Opaque descriptor",
                    ok: false,
                    value: "violation",
                    detail: plain(`line ${lineNo}: .param declaration misuses descriptor ${hit}`),
                };
            }
            continue;
        }

        const tmaMatch = /^tma\.(load|store)\.[1-4]d$/.exec(op);
        if (tmaMatch) {
            const ops = splitOperands(rest);
            const descSlot = tmaMatch[1] === "load" ? 1 : 0;
            for (let i = 0; i < ops.length; i++) {
                if (i === descSlot) {
                    const opText = ops[i];
                    if (opText.startsWith("[") && opText.endsWith("]")) {
                        const inner = opText.slice(1, -1).trim();
                        const comma = inner.indexOf(",");
                        const descExpr = (comma < 0 ? inner : inner.slice(0, comma)).trim();
                        const coordExpr = comma < 0 ? "" : inner.slice(comma + 1).trim();
                        const coordHit = findIdentifierHit(coordExpr, nameSet);
                        if (coordHit !== null) {
                            return {
                                name: "Opaque descriptor",
                                ok: false,
                                value: "violation",
                                detail: plain(`line ${lineNo}: ${op} uses descriptor ${coordHit} in coordinate operand`),
                            };
                        }
                        const descHit = findIdentifierHit(descExpr, nameSet);
                        if (descHit !== null && descExpr !== descHit) {
                            return {
                                name: "Opaque descriptor",
                                ok: false,
                                value: "violation",
                                detail: plain(`line ${lineNo}: ${op} performs arithmetic on descriptor ${descHit}`),
                            };
                        }
                    } else {
                        const hit = findIdentifierHit(opText, nameSet);
                        if (hit !== null) {
                            return {
                                name: "Opaque descriptor",
                                ok: false,
                                value: "violation",
                                detail: plain(`line ${lineNo}: ${op} uses descriptor ${hit} outside [DESC, coord]`),
                            };
                        }
                    }
                } else {
                    const hit = findIdentifierHit(ops[i], nameSet);
                    if (hit !== null) {
                        return {
                            name: "Opaque descriptor",
                            ok: false,
                            value: "violation",
                            detail: plain(`line ${lineNo}: ${op} uses descriptor ${hit} in non-descriptor operand`),
                        };
                    }
                }
            }
            continue;
        }

        const hit = findIdentifierHit(rest, nameSet);
        if (hit !== null) {
            return {
                name: "Opaque descriptor",
                ok: false,
                value: "violation",
                detail: plain(`line ${lineNo}: ${op} accesses opaque descriptor ${hit}`),
            };
        }
    }

    return { name: "Opaque descriptor", ok: true, value: `${descNames.length} opaque`, detail: null };
}

// Create latency-jittered copies of a device profile while preserving all other fields.
// mma.result_latency_cycles must exceed tmem.port_depth + tmem.read_latency_cycles (4 in nanosm-v0).
export function jitterProfile(baseProfileText, mode) {
    const profile = JSON.parse(textOf(baseProfileText));
    const minMmaLatency = profile.tmem.port_depth + profile.tmem.read_latency_cycles + 1;
    if (mode === "jitter-fast") {
        profile.name = `${profile.name}-jitter-fast`;
        profile.gmem.latency_dram_ticks = 20;
        profile.mma.result_latency_cycles = Math.max(5, minMmaLatency);
    } else if (mode === "jitter-slow") {
        profile.name = `${profile.name}-jitter-slow`;
        profile.gmem.latency_dram_ticks = 120;
        profile.mma.result_latency_cycles = 16;
    } else {
        throw new RangeError(`unknown jitter mode '${mode}'`);
    }
    return JSON.stringify(profile, null, 2);
}

function formatCoord(index, shape) {
    if (!shape || shape.length <= 1) return `[${index}]`;
    const coords = new Array(shape.length);
    let rem = index;
    for (let d = shape.length - 1; d >= 0; d--) {
        coords[d] = rem % shape[d];
        rem = Math.floor(rem / shape[d]);
    }
    return `(${coords.join(", ")})`;
}

// Compare every element of `got` against `want` using allclose (absErr <= atol + rtol * |want|),
// rejecting unexpected NaN/Inf and reporting the first wrong coordinate plus worst errors.
export function checkFloatArray(got, want, { atol = 1e-4, rtol = 1e-4, label = "Outputs", shape = null } = {}) {
    if (got.length !== want.length) {
        return {
            check: {
                name: label,
                ok: false,
                value: `length ${got.length} vs ${want.length}`,
                detail: plain(`output length mismatch: got ${got.length}, expected ${want.length}`),
            },
            maxAbsErr: Infinity,
            maxRelErr: Infinity,
            wrongCount: Math.max(got.length, want.length),
            firstWrong: null,
        };
    }

    const n = want.length;
    let wrongCount = 0;
    let firstWrong = null;
    let maxAbsErr = 0;
    let maxRelErr = 0;

    for (let i = 0; i < n; i++) {
        const g = got[i];
        const w = want[i];
        if (!Number.isFinite(w)) {
            const match = Number.isNaN(w) ? Number.isNaN(g) : g === w;
            if (!match) {
                wrongCount++;
                if (firstWrong === null) {
                    firstWrong = { index: i, coord: formatCoord(i, shape), actual: g, expected: w, absErr: Infinity, relErr: Infinity };
                }
            }
            continue;
        }
        if (!Number.isFinite(g)) {
            wrongCount++;
            maxAbsErr = Infinity;
            maxRelErr = Infinity;
            if (firstWrong === null) {
                firstWrong = { index: i, coord: formatCoord(i, shape), actual: g, expected: w, absErr: Infinity, relErr: Infinity };
            }
            continue;
        }
        const absErr = Math.abs(g - w);
        const relErr = Math.abs(w) > 0 ? absErr / Math.abs(w) : (absErr === 0 ? 0 : Infinity);
        if (absErr > maxAbsErr) maxAbsErr = absErr;
        if (Math.abs(w) > atol && relErr > maxRelErr) maxRelErr = relErr;

        const tol = atol + rtol * Math.abs(w);
        if (absErr > tol) {
            wrongCount++;
            if (firstWrong === null) {
                firstWrong = { index: i, coord: formatCoord(i, shape), actual: g, expected: w, absErr, relErr };
            }
        }
    }

    const ok = wrongCount === 0;
    const right = n - wrongCount;
    const detail = ok
        ? null
        : plain(
            `first wrong at ${firstWrong.coord}: actual ${firstWrong.actual}, expected ${firstWrong.expected} ` +
            `(absErr ${Number.isFinite(firstWrong.absErr) ? firstWrong.absErr.toExponential(3) : firstWrong.absErr}, ` +
            `relErr ${Number.isFinite(firstWrong.relErr) ? firstWrong.relErr.toExponential(3) : firstWrong.relErr}), ` +
            `maxAbsErr ${Number.isFinite(maxAbsErr) ? maxAbsErr.toExponential(3) : maxAbsErr}`
        );

    return {
        check: {
            name: label,
            ok,
            value: `${right.toLocaleString("en-US")} of ${n.toLocaleString("en-US")}`,
            detail,
        },
        maxAbsErr,
        maxRelErr,
        wrongCount,
        firstWrong,
    };
}
