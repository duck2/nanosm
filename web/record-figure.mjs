// The landing page's figure: a recording of the real run of kernels/fa32.qtx.
//
// Run from the repository root:
//
//     node web/record-figure.mjs --site DIR   record the figure into DIR/index.html and
//                                             DIR/style.css, a copy of web/site being built
//     node web/record-figure.mjs --check      fail, naming the file, if web/site holds
//                                             anything but the placeholder between the
//                                             markers, or if the recording cannot be made
//
// The figure is recorded only into a built site (the pages job of .github/workflows/build.yml):
// the tracked web/site/index.html and style.css keep the placeholder (below), so a change to
// the machine that moves the run changes no tracked file.
//
// NANOSM_WASM names another nanosm_wasm.mjs; the default is the one in build_wasm/.
//
// It runs the launch of web/launch/fa32.mjs (case "rising", the shipped profile) twice: once
// with the timeline trace, once with the debug trace as well (the only trace that records
// register file reads and writes). Both runs must pass the launch's own checks and print the
// same summary. It cuts the trace into the figure's lanes (index.html, between the lane
// markers) and the lighting of its boxes (style.css, between the lighting markers), and
// touches nothing else.
//
// The lanes: they are LANE_PX wide (the figure's lane at the page's full width). A block
// joins the block before it when both are the same kind and the paper between them is
// narrower than JOIN_PX pixels, provided they have the same name or both are narrower than
// JOIN_PX pixels (then the joined block has no name). A name is drawn only when the block is
// wide enough for it (CHAR_PX a character and the label's padding). A box follows its lane's
// blocks; a dashed box, which has no lane, its own spans under the same rule. The boxes'
// lighting is then slowed down so that no box flashes (see "the boxes' lighting" below).

import { readFileSync, writeFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as nanosm from "./nanosm.mjs";
import fa32 from "./launch/fa32.mjs";
import { timelineRows } from "./site/playground/trace.mjs";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const HTML = join(ROOT, "web", "site", "index.html");
const CSS = join(ROOT, "web", "site", "style.css");

const LANE_PX = 717;   // the lane's inner width in CSS px when main is at its 880 px maximum (measured)
const JOIN_PX = 2;     // blocks of one kind closer than this join
const CHAR_PX = 6;     // the block label's advance a character (Recursive MONO 1, 10 px)
const LABEL_PAD = 6;   // the label's padding, 3 px a side
const WARPS = 6;

// Trace tracks (src/machine/trace.cpp)
const SCHEDULER = 1, WARP_BASE = 100, SHMEM_TRACKS = [1000, 1004, 1005, 1006], TMA = 1010;
const ACC_LD = 1020, ACC_ST = 1021, MMA = 1040, MMA_RESULT = 1041;

// The figure's lanes, top to bottom. The warps' are the owner's names: the kernel's header
// says the same of each warp ("0 loads", "1 matmuls", "2, 3 softmax ...", "4, 5 softmax ...").
const LANE_NAMES = ["TMA", "Bus", "Tensor core", "W0 loads", "W1 matmuls", "W2 softmax", "W3 softmax", "W4 softmax", "W5 softmax"];

// The markers each file keeps around what this writes.
const LANES = ["          <!-- the lanes: written by web/record-figure.mjs -->\n", "          <!-- end of the lanes -->\n"];
const LIGHTING = ["/* the boxes' lighting: written by web/record-figure.mjs, one pair of keyframes for each box */\n",
    "/* end of the boxes' lighting */\n"];

const USAGE = "usage: node web/record-figure.mjs --site DIR | --check";
const [mode, site] = process.argv.slice(2);
if (!(process.argv.length === 3 && mode === "--check") && !(process.argv.length === 4 && mode === "--site")) {
    console.error(USAGE);
    process.exit(2);
}

// ---- the runs ----

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../build_wasm/nanosm_wasm.mjs", import.meta.url));
const kernel = readFileSync(join(ROOT, "kernels", "fa32.qtx"));
const profile = readFileSync(join(ROOT, "profiles", "nanosm-v0.json"));
const baseProfile = JSON.parse(profile.toString("utf8"));

// The same launch with the debug trace on: a Launch whose run asks for it.
class DebugLaunch extends nanosm.Launch {
    run(options) { return super.run({ ...options, traceDebug: true, maxTraceEvents: 4_000_000 }); }
}

function runOnce(module) {
    const { checks, launch, result } = fa32(module, kernel, { profile, name: "fa32.qtx", trace: true, testCase: "rising" });
    try {
        const failed = checks.find((item) => !item.ok);
        if (failed) throw new Error(`fa32: ${failed.name}: ${failed.detail}`);
        const trace = JSON.parse(result.traceJson).traceEvents;
        if (trace.some((event) => event.name === "trace truncated")) throw new Error("fa32: the trace was truncated");
        return { info: launch.info, cycles: result.cycle, summary: result.summary, trace };
    } finally {
        result.close();
    }
}

function run() {
    const plain = runOnce(nanosm);
    const debug = runOnce({ ...nanosm, Launch: DebugLaunch });
    // The debug trace only adds events: the run itself must be the same one.
    if (debug.summary !== plain.summary) throw new Error("fa32: the run with the debug trace differs");
    return { ...plain, rf: debug.trace.filter((e) => e.name === "RF read" || e.name === "RF write") };
}

// ---- names from the kernel's declarations ----

// The kernel's objects at a byte (shmem) or word (tmem) address, each { object, index },
// narrowed by `fits(object, offset in its element)`.
function objectsAt(info, memory, address, fits) {
    const found = [];
    for (const object of info.objects ?? []) {
        if (object.memory !== memory) continue;
        const [base, stride, count] = [Number(object.address), Number(object.stride), Number(object.count ?? 1)];
        if (address < base || address >= base + stride * count) continue;
        const index = Math.floor((address - base) / stride);
        if (fits(object, address - base - index * stride)) found.push({ object, index });
    }
    return found;
}
// The one object that fits, or the run cannot be labelled honestly.
function objectAt(info, memory, address, fits) {
    const found = objectsAt(info, memory, address, fits);
    if (found.length !== 1) throw new Error(`${memory} address ${address}: ${found.length} objects fit`);
    return found[0];
}
const symbol = ({ object, index }) => (Number(object.count ?? 1) > 1 ? `${object.name}[${index}]` : object.name);

// Uniform register values, per warp: the trace's "UR write" instants, [cycle, register, value].
function urWrites(trace) {
    const writes = Array.from({ length: WARPS }, () => []);
    for (const e of trace) {
        if (e.name !== "UR write") continue;
        const [, reg, value] = /^ur(\d+) = (\d+)$/.exec(e.args.detail);
        writes[e.tid - WARP_BASE].push([e.args.start_cycle, Number(reg), Number(value)]);
    }
    return writes;
}
function urValue(writes, cycle, register) {
    let value;
    for (const [at, reg, v] of writes) { if (at > cycle) break; if (reg === register) value = v; }
    if (value === undefined) throw new Error(`ur${register} unwritten at ${cycle}`);
    return value;
}
// An operand "[ur2, 128]" or "[65152, ur0]": its first part's value.
function operand(text, writes, cycle) {
    const first = text.replace(/[[\]]/g, "").split(",")[0].trim();
    return first.startsWith("ur") ? urValue(writes, cycle, Number(first.slice(2))) : Number(first);
}
// An issue instant's bracketed operands: "warp=1, mma.async.m32n64k8 [ur20], [ur2, 128], ... {...}".
function operands(detail) {
    const text = detail.replace(/^warp=\d+, /, "");
    return text.slice(text.indexOf(" ") + 1, text.lastIndexOf(" {")).match(/\[[^\]]*\]/g) ?? [];
}

// ---- the lanes ----

function compress(items, cycles) {
    const perPx = cycles / LANE_PX;
    const join = JOIN_PX * perPx;
    const blocks = [];
    for (const [start, end, kind, label, count = 1] of items) {
        const last = blocks.at(-1);
        const thin = last && last.end - last.start < join && end - start < join;
        if (last && last.kind === kind && start - last.end < join && (last.label === label || thin)) {
            last.end = Math.max(last.end, end);
            last.count += count;
            if (last.label !== label) last.label = "";
        } else {
            blocks.push({ start, end, kind, label, count });
        }
    }
    return blocks;
}

function lanes(rec) {
    const { trace, info, cycles } = rec;
    const sectorBytes = Number(baseProfile.gmem.sector_bytes);
    const writes = urWrites(trace);
    const byStart = (a, b) => a[0] - b[0];
    const issues = trace.filter((e) => e.tid === SCHEDULER && e.ph === "i");

    // TMA: the launch copy and the commands, each from its begin (or the previous one's end:
    // the commands finish in order) to its end. A command is named by the shared-memory
    // object it fills (a load) or reads (a store): the address in its register at issue, and
    // of the objects at that address the one whose element is the command's bytes.
    const tmaIssues = issues.filter((e) => e.name.startsWith("tma."));
    const sectors = new Map();
    for (const e of trace) {
        if (e.name === "tma load write" || e.name === "tma store read") {
            const id = Number(/command=(\d+)/.exec(e.args.detail)[1]);
            sectors.set(id, (sectors.get(id) ?? 0) + 1);
        }
    }
    const commands = trace.filter((e) => e.tid === TMA && e.ph === "b").sort((a, b) => a.args.start_cycle - b.args.start_cycle);
    const tma = [];
    let previousEnd = 0, commandIndex = 0;
    for (const e of commands) {
        const begin = e.args.start_cycle, end = begin + e.args.duration_cycles;
        let label = e.name;   // "launch copy"
        if (e.name === "tma command") {
            const issue = tmaIssues[commandIndex++];
            const store = issue.name.startsWith("tma.store");
            const ops = operands(issue.args.detail);
            const address = operand(ops[store ? 1 : 0], writes[0], issue.args.start_cycle);
            const bytes = sectors.get(Number(e.args.id)) * sectorBytes;
            // Where an overlay (an object declared over= others: OSTAGE, "staged fp32 output
            // ... for the TMA store") and an object under it both fit, a store names the
            // overlay and a load the object under it.
            const whole = objectsAt(info, "shmem", address, (object, offset) => offset === 0 && Number(object.size) === bytes);
            const found = whole.length > 1 ? whole.filter(({ object }) => Boolean(object.over) === store) : whole;
            if (found.length !== 1) throw new Error(`TMA command ${e.args.id}: ${found.length} objects fit`);
            label = symbol(found[0]);
        }
        tma.push([Math.max(begin, previousEnd), end, "mv", label]);
        previousEnd = Math.max(previousEnd, end);
    }
    if (commandIndex !== tmaIssues.length) throw new Error("TMA commands and issues do not pair");

    // Tensor core: each matmul command from its first input step to its last tmem write,
    // named in the kernel's notation S(t,b) / O(t,b) (its comment: "S = scores, O = output,
    // (query tile, key block)"): the accumulator's tmem object and element (S[t] or O[t]) and
    // the element of the B operand's object (KBUF[b] or VBUF[b]), from the registers at issue.
    // An operand's object is the one at its address whose rows are the operand's row bytes.
    const mmaIssues = issues.filter((e) => e.name.startsWith("mma.async"));
    const mmaCommands = trace.filter((e) => e.tid === MMA && e.name.startsWith("mma.async")).map((e) => Number(e.args.id));
    if (mmaIssues.length !== mmaCommands.length) throw new Error("matmul commands and issues do not pair");
    const steps = new Map();
    for (const e of trace) {
        if ((e.tid === MMA && e.name === "MMA input step") || (e.tid === MMA_RESULT && e.name === "MMA tmem write")) {
            const [first, last] = steps.get(Number(e.args.id)) ?? [Infinity, 0];
            steps.set(Number(e.args.id), [Math.min(first, e.args.start_cycle), Math.max(last, e.args.start_cycle + 1)]);
        }
    }
    const tensor = mmaIssues.map((issue, i) => {
        const [d, , b] = operands(issue.args.detail);
        const at = issue.args.start_cycle;
        const rowBytes = Number(b.replace(/[[\]]/g, "").split(",")[1]);
        const acc = objectAt(info, "tmem", operand(d, writes[1], at), () => true);
        const right = objectAt(info, "shmem", operand(b, writes[1], at),
            (object) => Number(object.cols) * Number(object.elem) === rowBytes);
        const [first, last] = steps.get(mmaCommands[i]);
        return [first, last, "mv", `${acc.object.name}(${acc.index},${right.index})`];
    });

    // Bus and warps: the playground's rows (web/site/playground/trace.mjs), issue unnamed.
    const barriers = (info.sections ?? []).filter((s) => s.kind === "mbar");
    const { rows, truncated } = timelineRows(JSON.stringify({ traceEvents: trace }), WARPS, barriers);
    if (truncated) throw new Error("trace truncated");
    const row = (label) => rows.find((r) => r.label === label).items;
    const bus = compress(row("Bus").map(([s, e, k, l]) => [s, e, k, l, 1]), cycles);
    for (const block of bus) {
        const kib = block.count * sectorBytes / 1024;
        block.label = `${Number.isInteger(kib) ? kib : kib.toFixed(1)} KiB ${block.label}`;
    }
    const warpLanes = Array.from({ length: WARPS }, (_, w) =>
        compress(row(`Warp ${w}`).filter(([, , kind]) => kind === "is" || kind === "ho")
            .map(([s, e, kind, name]) => [s, e, kind, kind === "ho" ? name : ""]), cycles));

    // The dashed boxes' spans. Register file: the debug trace's RF reads and writes. Shared
    // memory: its services' slices (A-read, A-write, B-write), the barrier engine's
    // read-modify-writes, the barrier probes, and the tensor core's operand reads (input steps
    // with shared-memory rounds). TMEM: acc.ld and acc.st beats and the tensor core's writes.
    const span = (e) => [e.args.start_cycle, e.args.start_cycle + Math.max(1, e.args.duration_cycles ?? 1), "on", ""];
    const still = {
        rf: rec.rf.map(span),
        shmem: trace.filter((e) => (SHMEM_TRACKS.includes(e.tid) && e.ph === "X")
            || (e.tid === MMA && e.name === "MMA input step" && !/rounds=0\b/.test(e.args.detail))
            || e.name === "mbar try-wait probe").map(span),
        tmem: trace.filter((e) => ((e.tid === ACC_LD || e.tid === ACC_ST) && e.ph === "i")
            || (e.tid === MMA_RESULT && e.name === "MMA tmem write")).map(span),
    };
    for (const key of Object.keys(still)) still[key] = compress(still[key].sort(byStart), cycles);

    return {
        lanes: [compress(tma, cycles), bus, compress(tensor.sort(byStart), cycles), ...warpLanes]
            .map((blocks, i) => ({ name: LANE_NAMES[i], blocks })),
        still,
    };
}

// ---- the figure ----

const percent = (cycle, cycles) => `${+(cycle / cycles * 100).toFixed(2)}%`;
const fits = (block, cycles) => block.label && (block.end - block.start) / cycles * LANE_PX >= block.label.length * CHAR_PX + LABEL_PAD;

function laneMarkup(lanesList, cycles) {
    return lanesList.map(({ name, blocks }, i) => {
        const items = blocks.map((block) => {
            const label = fits(block, cycles) ? `<b>${block.label}</b>` : "";
            return `<i class="${block.kind}" style="left:${percent(block.start, cycles)};width:${percent(block.end - block.start, cycles)}">${label}</i>`;
        }).join("");
        return `          <span style="grid-row:${i + 1}">${name}</span>\n          <div class="lane" style="grid-row:${i + 1}">${items}</div>\n`;
    }).join("");
}

// [start, end, state] runs, sorted and merged (a unit's blocks may overlap: union them).
function union(blocks, state = () => "on") {
    const runs = [];
    for (const block of blocks) {
        const last = runs.at(-1);
        const s = state(block);
        if (last && last[2] === s && block.start <= last[1]) last[1] = Math.max(last[1], block.end);
        else runs.push([block.start, block.end, s]);
    }
    return runs;
}

// ---- the boxes' lighting, compressed in loop time so that no box blinks ----
//
// The lanes keep their blocks; a box's lit spans are slowed down, in seconds of the loop (LOOP_S):
// (1) paper shorter than BRIDGE_S between two spans of the same ink is bridged; (2) a lit span
// shorter than HOLD_S is stretched to HOLD_S over the paper after it, then the paper before it,
// then (where two inks meet) into the next span of the other ink, then the previous one, as
// far as that one keeps HOLD_S; (3) any state still shorter than HOLD_S (paper or ink) takes
// the state of its longer neighbour; (4) where a second still holds more than MAX_CHANGES
// changes, its shortest state takes its longer neighbour's state. The loop is a circle: the
// last state runs on into the first. The generator fails if a box changes state more than
// MAX_CHANGES times in any second.

const LOOP_S = 18, BRIDGE_S = 0.6, HOLD_S = 0.3, MAX_CHANGES = 3;

// A box's states as a circle of segments [start, end, state] covering [0, cycles], state null
// for paper. Adjacent equal states merged; first and last are one state when equal.
function segments(runs, cycles) {
    const out = [];
    let at = 0;
    for (const [start, end, state] of runs) {
        if (start > at) out.push([at, start, null]);
        out.push([Math.max(start, at), end, state]);
        at = Math.max(at, end);
    }
    if (at < cycles) out.push([at, cycles, null]);
    return tidy(out);
}
function tidy(segs) {
    const out = [];
    for (const seg of segs) {
        if (seg[1] <= seg[0]) continue;
        const last = out.at(-1);
        if (last && last[2] === seg[2]) last[1] = seg[1];
        else out.push([...seg]);
    }
    return out;
}
// A segment's length, counting the part across the seam when first and last are one state.
function lengthOf(segs, i) {
    const n = segs.length;
    const own = segs[i][1] - segs[i][0];
    if (n > 1 && segs[0][2] === segs[n - 1][2] && (i === 0 || i === n - 1)) {
        return (segs[0][1] - segs[0][0]) + (segs[n - 1][1] - segs[n - 1][0]);
    }
    return own;
}
const around = (segs, i) => [(i - 1 + segs.length) % segs.length, (i + 1) % segs.length];

function lighting(runs, cycles) {
    const perSecond = cycles / LOOP_S;
    const [bridge, hold] = [BRIDGE_S * perSecond, HOLD_S * perSecond];
    let segs = segments(runs, cycles);
    // (1) bridge
    segs = tidy(segs.map((seg, i) => {
        const [before, after] = around(segs, i);
        return seg[2] === null && segs.length > 2 && lengthOf(segs, i) < bridge
            && segs[before][2] !== null && segs[before][2] === segs[after][2] ? [seg[0], seg[1], segs[before][2]] : seg;
    }));
    // (2) stretch, one short lit span at a time, earliest first
    for (let i = 0; i < segs.length; i++) {
        if (segs[i][2] === null || segs.length < 2 || lengthOf(segs, i) >= hold) continue;
        let need = hold - lengthOf(segs, i);
        const take = (k, forward, keep) => {   // move the border between i and its neighbour k
            if (k < 0 || k >= segs.length || need <= 0) return;
            const room = Math.max(0, (segs[k][1] - segs[k][0]) - keep);
            const step = Math.min(need, room);
            if (forward) { segs[i][1] += step; segs[k][0] += step; } else { segs[i][0] -= step; segs[k][1] -= step; }
            need -= step;
        };
        const paper = (k) => k >= 0 && k < segs.length && segs[k][2] === null;
        if (paper(i + 1)) take(i + 1, true, 0);
        if (paper(i - 1)) take(i - 1, false, 0);
        const moved = segs[i][0];
        segs = tidy(segs);
        i = segs.findIndex((seg) => seg[0] <= moved && moved < seg[1]);
        need = Math.max(0, hold - lengthOf(segs, i));
        if (i + 1 < segs.length && segs[i + 1][2] !== null && segs[i + 1][2] !== segs[i][2]) take(i + 1, true, hold);
        if (i - 1 >= 0 && segs[i - 1][2] !== null && segs[i - 1][2] !== segs[i][2]) take(i - 1, false, hold);
        // (a span still short is left to (3)); carry on after it
        const start = segs[i][0];
        segs = tidy(segs);
        i = segs.findIndex((seg) => seg[0] <= start && start < seg[1]);
    }
    // (3) settle: the shortest state under HOLD_S takes its longer neighbour's state
    for (let guard = 0; guard < 10_000 && segs.length > 1; guard++) {
        let shortest = -1;
        segs.forEach((seg, k) => { if (lengthOf(segs, k) < hold && (shortest < 0 || lengthOf(segs, k) < lengthOf(segs, shortest))) shortest = k; });
        if (shortest < 0) break;
        const [before, after] = around(segs, shortest);
        const into = lengthOf(segs, before) >= lengthOf(segs, after) ? before : after;
        segs[shortest][2] = segs[into][2];
        segs = tidy(segs);
    }
    // (4) where a second of the loop still holds more than MAX_CHANGES changes, the shortest
    // state that begins and ends inside that second takes its longer neighbour's state
    for (let guard = 0; guard < 10_000 && segs.length > 1; guard++) {
        const times = changes(segs, cycles);
        const crowded = times.find((t) => times.filter((u) => (u - t + LOOP_S) % LOOP_S < 1 - 1e-9).length > MAX_CHANGES);
        if (crowded === undefined) break;
        const inside = (cycle) => ((cycle / cycles * LOOP_S) - crowded + LOOP_S) % LOOP_S < 1 - 1e-9;
        let shortest = -1;
        segs.forEach((seg, k) => {
            const [s, e] = [seg[0], seg[1]];
            const whole = lengthOf(segs, k) === e - s && inside(s) && (inside(e) || e === cycles);
            if (whole && (shortest < 0 || lengthOf(segs, k) < lengthOf(segs, shortest))) shortest = k;
        });
        if (shortest < 0) break;   // the check in boxes() reports it
        const [before, after] = around(segs, shortest);
        segs[shortest][2] = segs[lengthOf(segs, before) >= lengthOf(segs, after) ? before : after][2];
        segs = tidy(segs);
    }
    return segs;
}

// The state changes of a circle of segments, in seconds of the loop (the seam counts when the
// last state differs from the first).
function changes(segs, cycles) {
    const at = segs.slice(1).map((seg) => seg[0] / cycles * LOOP_S);
    if (segs.length > 1 && segs[0][2] !== segs.at(-1)[2]) at.unshift(0);
    return at;
}
function mostInASecond(times) {
    let most = 0;
    for (const t of times) {
        most = Math.max(most, times.filter((u) => (u - t + LOOP_S) % LOOP_S < 1 - 1e-9).length);
    }
    return most;
}

// Every box: its class, its name and its lit runs as played.
function boxes(rec) {
    const { cycles, lanes: lanesList, still } = rec;
    const lane = (n) => lanesList.find((l) => l.name === n).blocks;
    const list = [
        ["u-tma", "TMA", union(lane("TMA"))], ["u-bus", "Bus", union(lane("Bus"))], ["u-tc", "Tensor core", union(lane("Tensor core"))],
        ["s-rf", "Register file", union(still.rf)], ["s-sh", "Shared memory", union(still.shmem)], ["s-tm", "TMEM", union(still.tmem)],
        ...lanesList.slice(3).map(({ blocks }, w) => [`w${w}`, `W${w}`, union(blocks, (b) => b.kind)]),
    ];
    return list.map(([cls, name, runs]) => {
        const played = lighting(runs, cycles);
        const times = changes(played, cycles);
        const most = mostInASecond(times);
        if (most > MAX_CHANGES) {
            const states = played.map(([s, e, st]) => `${(s / cycles * LOOP_S).toFixed(2)}-${(e / cycles * LOOP_S).toFixed(2)} ${st ?? "paper"}`);
            throw new Error(`${name} changes ${most} times in one second: ${states.join(", ")}`);
        }
        return { cls, name, runs: played.filter((seg) => seg[2] !== null) };
    });
}

// One keyframes rule: `value(state)` at each run's start, `value(null)` (off) between runs.
function keyframes(name, runs, cycles, value) {
    const stops = new Map([["0%", value(null)]]);
    for (const [start, end, state] of runs) {
        stops.set(percent(start, cycles), value(state));
        if (end < cycles) stops.set(percent(end, cycles), value(null));
    }
    // a later run's start replaces an earlier run's end at the same rounded percent (Map keeps
    // the first insertion's place, so re-sort by number)
    const sorted = [...stops].sort((a, b) => parseFloat(a[0]) - parseFloat(b[0]));
    const body = [];
    for (const [at, v] of sorted) if (body.at(-1)?.[1] !== v) body.push([at, v]);
    if (body.at(-1)[0] !== "100%") body.push(["100%", body.at(-1)[1]]);
    return `@keyframes ${name} { ${body.map(([at, v]) => `${at} { ${v}; }`).join(" ")} }`;
}

// Each box's two rules: its ground (background-color) and its dither (the ::after's visibility).
function figureCss(rec) {
    const { cycles } = rec;
    const out = [];
    const box = (cls, runs, bg, d) => {
        out.push(keyframes(`${cls}-bg`, runs, cycles, bg), keyframes(`${cls}-d`, runs, cycles, d));
        out.push(`.${cls} { animation: ${cls}-bg var(--loop) step-end infinite; }`);
        out.push(`.${cls}::after { animation: ${cls}-d var(--loop) step-end infinite; }`);
    };
    const busyBg = (s) => `background-color: var(${s ? "--bus-t" : "--paper"})`;
    const busyD = (s) => `visibility: ${s ? "visible" : "hidden"}`;
    const warpBg = (s) => `background-color: var(${s === "is" ? "--issue" : s === "ho" ? "--wait-t" : "--paper"})`;
    const warpD = (s) => `visibility: ${s === "ho" ? "visible" : "hidden"}`;
    for (const { cls, runs } of rec.boxes) {
        if (cls.startsWith("w")) box(cls, runs, warpBg, warpD); else box(cls, runs, busyBg, busyD);
    }
    return out.join("\n");
}


// ---- main ----

// The placeholder the tracked files keep between their markers: the lanes empty, and no
// lighting (with no --loop the playhead stands still).
const PLACEHOLDER = { lanes: laneMarkup(LANE_NAMES.map((name) => ({ name, blocks: [] })), 1), lighting: "" };

// A file's text and where the body between its two markers lies. A Windows checkout may
// hold the file with CRLF line ends: it is read as LF and written back with the ends it had.
function marked(file, [open, close]) {
    const raw = readFileSync(file, "utf8");
    const text = raw.replaceAll("\r\n", "\n");
    const start = text.indexOf(open), end = text.indexOf(close);
    if (start < 0 || end < start) throw new Error(`${file}: the markers are missing`);
    return { text, from: start + open.length, end, crlf: raw.includes("\r\n") };
}
function between(file, markers) {
    const { text, from, end } = marked(file, markers);
    return text.slice(from, end);
}
function writeBetween(file, markers, body) {
    const { text, from, end, crlf } = marked(file, markers);
    const written = text.slice(0, from) + body + text.slice(end);
    writeFileSync(file, crlf ? written.replaceAll("\n", "\r\n") : written);
}

const recorded = mode === "--check"
    ? [[HTML, LANES, PLACEHOLDER.lanes], [CSS, LIGHTING, PLACEHOLDER.lighting]]
        .filter(([file, markers, placeholder]) => between(file, markers) !== placeholder).map(([file]) => file)
    : [];
for (const file of recorded) {
    console.error(`${relative(ROOT, file).replaceAll("\\", "/")}: holds more than the placeholder between the figure's markers, the figure is recorded only into a built site (docs/web.md)`);
}

const rec = run();
Object.assign(rec, lanes(rec));
rec.boxes = boxes(rec);
const figure = { lanes: laneMarkup(rec.lanes, rec.cycles), lighting: `:root { --loop: ${LOOP_S}s; }\n${figureCss(rec)}\n` };
if (mode === "--site") {
    writeBetween(join(resolve(site), "index.html"), LANES, figure.lanes);
    writeBetween(join(resolve(site), "style.css"), LIGHTING, figure.lighting);
}
if (recorded.length) process.exit(1);
console.log(`fa32 rising: ${rec.cycles} cycles, the figure ${mode === "--check" ? "can be recorded" : `is written into ${site}`}`);
