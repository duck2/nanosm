// The machine, in a module worker so that a kernel that never stops cannot hold the page
// (Stop ends this worker; the page starts another). Messages in: { kernel, launch }, the
// texts of kernel.qtx and launch.js, to run them; or { want: "trace" }, for the last run's
// trace. Messages out, each with a kind:
// - "timeline": as soon as a run of the launch's returns, the timeline's rows cut from its
//   trace, so the page draws them while the launch goes on to its checks;
// - "done", or for an error where the error came from: "compile" (qtxc), "machine" (the
//   run threw: a PANIC, the cycle cap), "launch" (launch.js) or "page" (this worker
//   itself): what main.mjs draws, once the launch has returned or thrown;
// - "trace": the last run's whole trace (the Perfetto JSON), only when asked for. The
//   worker keeps it, and the page asks only when the visitor opens Perfetto.
//
// The launch script's contract (web/launch/vadd.mjs is one): its default export is called
// with this module's nanosm API, the kernel's text and { profile, trace: true }; it sets up
// memory, runs, checks the answer and returns { passed, checks }, each check
// { name, ok, value, detail }, and may return `outputs`, a list of numbers it read back
// (a tutorial's steps check them: main.mjs). The cycles, counters, trace and register count shown are read
// here from the run itself, not from what the script returns, and the bus ceiling from the
// profile the script gave that run's Launch. launch.js may import the page's own modules by
// a relative name (`import ... from "./fa32.mjs"`): the name is read from this directory.

import * as nanosm from "./nanosm.mjs";
import { timelineRows } from "./trace.mjs";

const ready = (async () => {
    await nanosm.load(new URL("nanosm_wasm.mjs", import.meta.url));
    const response = await fetch(new URL("nanosm-v0.json", import.meta.url));
    if (!response.ok) throw new Error(`nanosm-v0.json: ${response.status}`);
    return response.text();
})();

// The last run's trace, kept for "View in Perfetto".
let lastTrace = null;

// The bus's bytes per core cycle that a profile declares (its JSON, as text or bytes).
function declaredBus(profile) {
    const data = JSON.parse(typeof profile === "string" ? profile : new TextDecoder().decode(profile));
    return data.gmem.bus_bytes_per_dram_tick * data.gmem.dram_clock_hz / data.core.clock_hz;
}

// Every run the script makes, recorded as it returns (trace on, whatever the script asked),
// with the bus of the profile that Launch was given; its timeline goes to the page at once.
// Every Result is kept in `results` so that handle() closes it, whatever the script does
// after the run.
function recordingApi(runs, results) {
    class Launch extends nanosm.Launch {
        run(options = {}) {
            let result;
            try {
                result = super.run({ ...options, trace: true });
            } catch (error) {
                error.machine = true;
                throw error;
            }
            results.push(result);
            lastTrace = result.traceJson;
            const run = {
                warps: this.warps,
                cycles: result.cycle,
                summary: result.summary,
                registers: JSON.parse(result.session.launchImage).kernel.register_count,
                busDeclared: declaredBus(this.profile),
            };
            // the kernel's barriers (name, address, bytes, count), to name the one a wait is on
            const barriers = (this.info.sections ?? []).filter((section) => section.kind === "mbar");
            try {
                self.postMessage({ kind: "timeline", cycles: run.cycles, timeline: timelineRows(lastTrace, run.warps, barriers) });
            } catch (error) {
                error.page = true;
                throw error;
            }
            runs.push(run);
            return result;
        }
    }
    return { ...nanosm, Launch };
}

// "name   value" and "name: k=v k=v" lines of the run's summary (src/machine/trace.cpp).
function summaryValue(summary, pattern) {
    const found = pattern.exec(summary);
    return found === null ? null : Number(found[1]);
}

// launch.js's relative imports, read from this directory (a module made from a Blob has no
// directory of its own to read them from).
function placeImports(source) {
    return source.replace(/(\bfrom\s*|\bimport\s*\(\s*)(["'])(\.\.?\/[^"'\n]*)\2/g,
        (whole, before, quote, name) => `${before}${quote}${new URL(name, import.meta.url)}${quote}`);
}

async function handle({ kernel, launch }) {
    const profile = await ready;
    lastTrace = null;
    let asm;
    try {
        asm = nanosm.qtxAsm(profile, kernel);
    } catch (error) {
        const line = /\bline (\d+)/.exec(error.message);
        return { kind: "compile", message: error.message, line: line ? Number(line[1]) : null };
    }

    const url = URL.createObjectURL(new Blob([placeImports(launch)], { type: "text/javascript" }));
    const runs = [];
    const results = [];
    let answer;
    const started = performance.now();
    try {
        const script = await import(url);
        answer = await script.default(recordingApi(runs, results), kernel, { profile, trace: true });
    } catch (error) {
        const kind = error.machine ? "machine" : (error.page ? "page" : "launch");
        return { kind, message: String(error.message ?? error), asm };
    } finally {
        URL.revokeObjectURL(url);
        // every Result the script made is closed here, returned or not, the script
        // finished or threw (closing one twice does nothing)
        for (const result of results) {
            try { result.close(); } catch { /* the module could not close it: nothing more to do */ }
        }
    }
    const milliseconds = performance.now() - started;
    const run = runs.at(-1);
    if (run === undefined) return { kind: "launch", message: "launch.js did not run the kernel", asm };

    return {
        kind: "done",
        asm,
        passed: Boolean(answer?.passed),
        checks: (answer?.checks ?? []).map(({ name, ok, value, detail }) =>
            ({ name: String(name), ok: Boolean(ok), value: String(value ?? ""), detail: detail ? String(detail) : null })),
        outputs: Array.isArray(answer?.outputs) ? answer.outputs.map(Number) : null,
        cycles: run.cycles,
        warps: run.warps,
        registers: run.registers,
        busBytes: summaryValue(run.summary, /^gmem: .*\bbytes=(\d+)/m),
        busDeclared: run.busDeclared,
        issue: summaryValue(run.summary, /^issue utilization\s+([\d.]+)%/m),
        milliseconds,
    };
}

self.onmessage = async ({ data }) => {
    if (data.want === "trace") {
        self.postMessage({ kind: "trace", traceJson: lastTrace });
        return;
    }
    let reply;
    try {
        reply = await handle(data);
    } catch (error) {
        reply = { kind: "page", message: String(error.message ?? error) };
    }
    if (reply.kind !== "done") lastTrace = null;
    self.postMessage(reply);
};
