// The run's trace (the Perfetto JSON of src/machine/trace.cpp) cut down to the timeline's
// rows, in the worker: each row a list of [start, end, kind, name] in cycles, kind "is"
// (issue), "ho" (a warp asleep on a barrier: the trace's "mbar wait"), "wait" (any other
// wait: carried with its name, not drawn) or "mv" (busy). Nothing is added that the trace
// does not say; what it says that the rows do not carry is left out (the counters, shared
// memory, the gmem commands, the warps' "halted"). The one name from elsewhere is a
// barrier's: the trace gives the address a warp waits on, and the kernel's own declaration
// (its .mbar, from the launch's kernel info) says which barrier is at that address.

const SCHEDULER = 1;          // issue instants: name the opcode, detail "warp=N, <instruction>"
const WARP_BASE = 100;        // a warp's state slices: name the state, detail what it waits for
const BUS = 1001;             // "read sector" / "write sector" slices
const TMA = 1010;             // TMA commands and the launch copy (async begin / end)
const TENSOR = [1040, 1041];  // the tensor core's instants

// The lanes, empty: Bus and one per warp.
export function emptyRows(warps) {
    const rows = [{ label: "Bus", items: [] }];
    for (let warp = 0; warp < warps; warp++) rows.push({ label: `Warp ${warp}`, items: [] });
    return rows;
}

// A wait's name, in the trace's words (src/machine/issue.cpp gives each state its
// detail): a depbar wait is "depbar" and its bar ("depbar sb0"); a warp ready but not
// examined because another warp issued is "not examined"; any other wait is its detail
// ("stall count", "LSU queue full", ...), or its state when it has none.
function waitName(state, detail) {
    if (state === "depbar") return detail ? `depbar ${detail}` : state;
    if (state.startsWith("not examined")) return "not examined";
    return detail || state;
}

// The barrier at a shared address, as the kernel declares it ("FULL[1]", "DONE"), or "" when
// no declared barrier holds the address. barriers: the kernel info's mbar sections.
function barrierName(address, barriers) {
    for (const { name, address: base, bytes, count = 1 } of barriers) {
        if (address < base || address >= base + bytes) continue;
        return count > 1 ? `${name}[${Math.floor((address - base) / (bytes / count))}]` : name;
    }
    return "";
}

// The first of a sorted list of [cycle, ...] at or after `cycle`.
function firstAtOrAfter(list, cycle) {
    let low = 0, high = list.length;
    while (low < high) {
        const middle = (low + high) >> 1;
        if (list[middle][0] < cycle) low = middle + 1; else high = middle;
    }
    return low;
}

export function timelineRows(traceJson, warps, barriers = []) {
    const issues = Array.from({ length: warps }, () => ({ at: [], name: [] }));
    const states = Array.from({ length: warps }, () => []);
    // the warp's barrier instants ("mbar try-wait probe", "mbar sleep", "mbar wake"), each
    // [cycle, the address it names]
    const touches = Array.from({ length: warps }, () => []);
    const bus = [], tma = [], tensor = [];
    let truncated = false;
    for (const event of JSON.parse(traceJson).traceEvents) {
        const args = event.args ?? {};
        const start = args.start_cycle;
        const end = start + (args.duration_cycles ?? 0);
        if (event.name === "trace truncated") truncated = true;
        else if (event.tid === SCHEDULER && event.ph === "i") {
            const warp = Number(/^warp=(\d+)/.exec(args.detail)[1]);
            issues[warp].at.push(start);
            issues[warp].name.push(event.name);
        } else if (event.tid >= WARP_BASE && event.tid < WARP_BASE + warps && event.ph === "X") {
            states[event.tid - WARP_BASE].push([start, end, event.name, args.detail ?? ""]);
        } else if (event.tid >= WARP_BASE && event.tid < WARP_BASE + warps && event.ph === "i"
                   && event.name.startsWith("mbar ") && /\baddress=(\d+)/.test(args.detail ?? "")) {
            touches[event.tid - WARP_BASE].push([start, Number(/\baddress=(\d+)/.exec(args.detail)[1])]);
        } else if (event.tid === BUS && event.ph === "X") {
            bus.push([start, end, "mv", event.name === "write sector" ? "write" : "read"]);
        } else if (event.tid === TMA && event.ph === "b") {
            tma.push([start, end, "mv", event.name]);
        } else if (TENSOR.includes(event.tid) && event.ph === "i") {
            tensor.push([start, event.name]);
        }
    }
    // The tensor core's instants (an input step, a tmem write, a command: one cycle each,
    // hundreds of thousands in a long run) as one item a run of busy cycles with no idle
    // cycle inside, named when every instant in it has the one name.
    const tensorItems = [];
    for (const [cycle, name] of tensor.sort((a, b) => a[0] - b[0])) {
        const last = tensorItems.at(-1);
        if (last && cycle <= last[1]) {
            last[1] = Math.max(last[1], cycle + 1);
            if (last[3] !== name) last[3] = "";
        } else {
            tensorItems.push([cycle, cycle + 1, "mv", name]);
        }
    }

    // A unit's lane is there only when the kernel used the unit: the TMA's when it did more
    // than the launch's own copy of the image, the tensor core's when it did anything. The
    // bus's lane is always there, as it is before a run.
    const byStart = (a, b) => a[0] - b[0];
    const warpRows = emptyRows(warps).slice(1);
    const rows = [{ label: "Bus", items: bus.sort(byStart) }];
    if (tma.some((item) => item[3] !== "launch copy")) rows.push({ label: "TMA", items: tma.sort(byStart) });
    if (tensorItems.length) rows.push({ label: "Tensor core", items: tensorItems });
    rows.push(...warpRows);
    for (let warp = 0; warp < warps; warp++) {
        const { at, name } = issues[warp];
        // The first issue at or after `cycle`.
        const next = (cycle) => {
            let low = 0, high = at.length;
            while (low < high) {
                const middle = (low + high) >> 1;
                if (at[middle] < cycle) low = middle + 1; else high = middle;
            }
            return low;
        };
        const items = warpRows[warp].items;
        const touched = touches[warp].sort(byStart);
        for (const [start, end, state, detail] of states[warp].sort(byStart)) {
            if (state === "issued") {
                // the opcode, when every instruction issued in the slice has the same one
                const names = new Set(name.slice(next(start), next(end)));
                items.push([start, end, "is", names.size === 1 ? [...names][0] : ""]);
            } else if (state === "mbar wait") {
                // the barrier named by the first of the warp's barrier instants in the slice
                const touch = touched[firstAtOrAfter(touched, start)];
                items.push([start, end, "ho", touch && touch[0] <= end ? barrierName(touch[1], barriers) : ""]);
            } else if (state !== "halted") {
                items.push([start, end, "wait", waitName(state, detail)]);
            }
        }
    }
    return { rows, truncated };
}
