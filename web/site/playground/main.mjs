// The playground's page: the problems, the two editors, Run (and Stop), and the panes drawn
// from what the worker sends back. State is small and flows one way: a run's reply is drawn,
// and each problem keeps its own editors' states and its last passing run's cycles for the
// change. A tutorial problem also has steps, and the count of them the visitor has done.

import { drawAssembly } from "./asm.mjs";
import { editor, kernelState, launchState, markLine, showColumnZero } from "./editor.mjs";
import { resizablePanes } from "./panes.mjs";
import { drawSteps, parseSteps } from "./steps.mjs";
import { Timeline } from "./timeline.mjs";

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => [...document.querySelectorAll(selector)];
const number = (value) => Math.round(value).toLocaleString("en-US");

async function text(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`${url}: ${response.status}`);
    return response.text();
}

// The live problems (the list's entries with a data-problem, index.html), each by its name in
// the address (playground/#flash-attention): the shipped kernel and its launch module, which
// the page shows as kernel.qtx and launch.js. Vector add starts from its kernel with a line
// pointing at `.warps 1` above it (launch.js names no warp count, so the kernel's gives it)
// and a `wait` between its two loads; the others start from theirs as shipped (each names its
// own warp count). A tutorial (web/tutorial/) also has its steps' texts (`text`, steps.mjs
// says the format) and their checks (`checks`, a module beside its launch, not in launch.js).
const PROBLEMS = {
    "qtx": {
        kernel: "qtx.qtx", launch: "qtx.mjs", text: "qtx.txt", checks: "qtx.steps.mjs",
        start: (shipped) => shipped,
    },
    "vector-add": {
        kernel: "vadd.qtx", launch: "vadd.mjs",
        start: (shipped) =>
            "; >>> Change the warp count on the next line and press Run. Any count from 1 to 16 works.\n" +
            ".warps 1\n" + shipped.replace(/^(\s*ldg\.v8 %a0, \[%a_ptr\]\n)/m, "$1        wait\n"),
    },
    "tma-pipeline": { kernel: "pipeline_tma.qtx", launch: "pipeline_tma.mjs", start: (shipped) => shipped },
    "small-matmul": { kernel: "matmul.qtx", launch: "matmul.mjs", start: (shipped) => shipped },
    "flash-attention": { kernel: "fa32.qtx", launch: "fa32.mjs", start: (shipped) => shipped },
};
// The steps a visitor has done, kept in the browser's storage (the page works without it).
const doneKey = (id) => `nanosm-steps-${id}`;
function loadDone(id) {
    try {
        const count = Number(localStorage.getItem(doneKey(id)));
        return Number.isInteger(count) && count > 0 ? count : 0;
    } catch {
        return 0;
    }
}
function saveDone(id, count) {
    try {
        if (count > 0) localStorage.setItem(doneKey(id), String(count)); else localStorage.removeItem(doneKey(id));
    } catch { /* no storage: the count lasts while the page is open */ }
}

await Promise.all(Object.entries(PROBLEMS).map(async ([id, problem]) => {
    const [shipped, launchText] = await Promise.all([text(problem.kernel), text(problem.launch)]);
    problem.id = id;
    problem.startText = problem.start(shipped);
    problem.kernelState = kernelState(problem.startText);
    problem.launchState = launchState(launchText);
    problem.lastPassed = null;   // the cycles of the problem's last run that passed
    problem.steps = null;        // a tutorial's: [{title, paragraphs, check}]
    if (problem.text === undefined) return;
    const [stepText, module] = await Promise.all([text(problem.text), import(new URL(problem.checks, import.meta.url))]);
    const texts = parseSteps(stepText);
    if (texts.length !== module.steps.length) {
        throw new Error(`${problem.text} has ${texts.length} steps and ${problem.checks} ${module.steps.length}`);
    }
    problem.steps = texts.map((step, index) => ({ ...step, check: module.steps[index].check }));
    problem.done = Math.min(loadDone(id), problem.steps.length);
}));

// The problem the address names, or Flash attention.
const named = () => (Object.hasOwn(PROBLEMS, location.hash.slice(1)) ? location.hash.slice(1) : "flash-attention");

// The list marks the problem shown, and its description is the one shown.
function showProblem(id) {
    for (const item of $$(".plist li")) item.classList.toggle("on", item.dataset.problem === id);
    for (const block of $$(".b-desc [data-problem]")) block.hidden = block.dataset.problem !== id;
}

const OK_ICON = '<svg class="ic line ok" viewBox="0 0 12 12"><path d="M1.5 6.5 4.8 10l5.7-8" stroke-width="2.2"/></svg>';
const NO_ICON = '<svg class="ic line" viewBox="0 0 12 12"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7" stroke-width="2.2"/></svg>';

// A tutorial's steps in its description, and the tick by its name in the list once all are done.
function drawTutorial(problem) {
    drawSteps($(`.b-desc [data-problem="${problem.id}"] .steps`), problem.steps, problem.done, OK_ICON);
    const item = $(`.plist li[data-problem="${problem.id}"]`);
    item.querySelector("svg")?.remove();
    if (problem.done === problem.steps.length) item.insertAdjacentHTML("afterbegin", OK_ICON);
}
for (const each of Object.values(PROBLEMS)) if (each.steps) drawTutorial(each);

let problem = PROBLEMS[named()];
showProblem(named());

const kernel = editor($(".ed.src"), problem.kernelState);
const launch = editor($(".ed.js"), problem.launchState);
const timeline = new Timeline($(".time"));
timeline.show(null);
resizablePanes($(".app"));

// The editors show column 0 after the load, a change of tab and a Run (editor.mjs says why).
const showStart = () => { showColumnZero(kernel); showColumnZero(launch); };
showStart();
for (const tab of $$("#c-kern, #c-launch, #p-kern")) tab.addEventListener("change", showStart);

let worker = null;
let running = false;
let traceJson = null;
let sentKernel = null;   // the kernel.qtx text the last Run sent, for a step's check

function startWorker() {
    worker = new Worker(new URL("worker.mjs", import.meta.url), { type: "module" });
    worker.onmessage = ({ data }) => finish(data);
    worker.onerror = (event) => finish({ kind: "page", message: event.message || "the worker stopped" });
}
startWorker();

// Run's key: a solid triangle before the word, a solid square while it reads Stop, drawn as the
// die in the top bar is (hard edges, one ink).
const RUN_KEY = '<svg class="ic" viewBox="0 0 12 12" shape-rendering="crispEdges" aria-hidden="true"><path d="M2 1v10l9-5z"/></svg>Run';
const STOP_KEY = '<svg class="ic" viewBox="0 0 12 12" shape-rendering="crispEdges" aria-hidden="true"><path d="M2 2h8v8h-8z"/></svg>Stop';

function setRunning(value) {
    running = value;
    for (const key of $$(".key.go")) key.innerHTML = value ? STOP_KEY : RUN_KEY;
}

function run() {
    if (running) {
        worker.terminate();
        startWorker();
        finish({ kind: "page", message: "Stopped" });
        return;
    }
    setRunning(true);
    markLine(kernel, null);
    showStart();
    sentKernel = kernel.state.doc.toString();
    worker.postMessage({ kernel: sentKernel, launch: launch.state.doc.toString() });
}
for (const key of $$(".key.go")) key.addEventListener("click", run);

function row(name, value, icon = "") {
    const tr = document.createElement("tr");
    const label = document.createElement("td");
    label.textContent = name;
    const cell = document.createElement("td");
    cell.className = "m";
    cell.innerHTML = icon;
    cell.append(value);
    tr.append(label, cell);
    return tr;
}

function meter(selector, value, percent) {
    const bar = $(`${selector} .barx i`);
    if (percent === null) bar.removeAttribute("style"); else bar.style.setProperty("--v", Math.min(100, percent).toFixed(1));
    $(`${selector} b`).textContent = value;
}

// Python's "{:g}" for a bus width: six significant digits, no trailing zeros.
const general = (value) => String(Number(value.toPrecision(6)));

// Where an error came from (worker.mjs's kinds), in a word or two over its block.
const SOURCE = { compile: "Compiler", machine: "Machine", launch: "launch.js", page: "Page" };

// A tutorial's current step, checked against a run that finished: {name, title, why}, why
// null when the step holds; null when there is no step to check.
function checkStep(reply) {
    if (problem.steps === null || problem.done === problem.steps.length || reply.kind !== "done") return null;
    const step = problem.steps[problem.done];
    let why;
    try {
        why = step.check({
            ran: true, passed: reply.passed, checks: reply.checks, outputs: reply.outputs, cycles: reply.cycles,
            kernel: sentKernel, asm: reply.asm,
        });
    } catch (error) {
        why = `the step's check stopped: ${error.message}`;
    }
    return { name: `Step ${problem.done + 1}`, title: step.title, why };
}

function finish(reply) {
    setRunning(false);
    const result = $(".result");
    const checks = $(".result .checks");
    const takes = $(".result .takes");
    checks.replaceChildren();
    takes.replaceChildren();
    for (const box of result.querySelectorAll(".msg")) box.remove();
    const message = (source, text) => {
        const box = document.createElement("div");
        box.className = "msg";
        const from = document.createElement("div");
        from.className = "from";
        from.textContent = source;
        const block = document.createElement("pre");
        block.textContent = text;
        box.append(from, block);
        result.append(box);
    };

    const done = reply.kind === "done";
    const passed = done && reply.passed;
    // kernel.asm is the last compile's; a run stopped by the key has none
    const copies = reply.asm === undefined ? null : drawAssembly($(".asm"), reply.asm);
    if (reply.asm === undefined) $(".asm").replaceChildren();
    if (done && copies !== null) takes.append(row("Registers", number(reply.registers)), row("Copies", number(copies)));
    if (reply.kind === "compile") markLine(kernel, reply.line);
    showStart();

    // the Cycles meter (and on a phone, beside Run): the count of a run that passed, and
    // its change from the last one that passed
    const change = passed && problem.lastPassed !== null ? reply.cycles - problem.lastPassed : null;
    const changeText = change === null ? "" : (change > 0 ? "+" : "") + number(change);
    for (const score of $$(".score")) {
        score.hidden = !passed;
        score.textContent = passed ? `${number(reply.cycles)} cy` : "";
    }
    $(".meter.cycles b").textContent = passed ? number(reply.cycles) : "-";
    for (const delta of $$(".delta")) {
        delta.hidden = change === null;
        delta.textContent = changeText;
    }

    if (done) {
        const step = checkStep(reply);
        for (const check of reply.checks) checks.append(row(check.name, check.value, check.ok ? OK_ICON : NO_ICON));
        if (step !== null) checks.append(row(step.name, step.title, step.why === null ? OK_ICON : NO_ICON));
        checks.append(row("Cycles", number(reply.cycles)));
        if (change !== null) checks.append(row("Change", changeText));
        const failed = reply.checks.filter((check) => !check.ok && check.detail).map((check) => check.detail);
        if (failed.length) message(SOURCE.launch, failed.join("\n"));
        // a step that holds is ticked and the next one shown, in the description; one that
        // does not says why under the checks, as a failed check does
        if (step !== null && step.why !== null) {
            message(step.name, step.why);
            $("#d-res").checked = true;
        } else if (step !== null) {
            problem.done++;
            saveDone(problem.id, problem.done);
            drawTutorial(problem);
            $("#l-desc").checked = true;
            $("#p-prob").checked = true;
            $(`.b-desc [data-problem="${problem.id}"] .steps li:last-child`).scrollIntoView({ block: "nearest" });
        }
        const achieved = reply.busBytes / reply.cycles;
        meter(".meter.bus", `${achieved.toFixed(2)} / ${general(reply.busDeclared)} B/cy`, 100 * achieved / reply.busDeclared);
        meter(".meter.issue", `${Math.round(reply.issue)}%`, reply.issue);
        timeline.show({ rows: reply.timeline.rows, cycles: reply.cycles });
        $(".legend .cut").hidden = !reply.timeline.truncated;
        traceJson = reply.traceJson;
        console.log(`nanosm: ${reply.cycles} cycles, ${reply.warps} warps, ${reply.milliseconds.toFixed(0)} ms in the worker`);
        if (passed) problem.lastPassed = reply.cycles;
    } else {
        message(SOURCE[reply.kind] ?? SOURCE.page, reply.message);
        meter(".meter.bus", "-", null);
        meter(".meter.issue", "-", null);
        timeline.show(null);
        $(".legend .cut").hidden = true;
        traceJson = null;
        $("#d-res").checked = true;
    }
}

// The last run's count, change, assembly, timeline and result go, as before a first Run. A
// run still going is ended, as Stop ends it, and draws nothing.
function clearRun() {
    if (running) {
        worker.terminate();
        startWorker();
        setRunning(false);
    }
    markLine(kernel, null);
    $(".asm").replaceChildren();
    $(".result .checks").replaceChildren();
    $(".result .takes").replaceChildren();
    for (const box of $$(".result .msg")) box.remove();
    for (const score of $$(".score")) { score.hidden = true; score.textContent = ""; }
    $(".meter.cycles b").textContent = "-";
    for (const delta of $$(".delta")) { delta.hidden = true; delta.textContent = ""; }
    meter(".meter.bus", "-", null);
    meter(".meter.issue", "-", null);
    timeline.show(null);
    $(".legend .cut").hidden = true;
    traceJson = null;
}

// A problem picked from the list (or named in the address): the problem left keeps its
// editors' states (text, undo, marks); the one picked gets its own back and its description,
// its name goes into the address (in place, no history entry), and its kernel runs as it
// stands, unless it is a tutorial: there the visitor's Run is the one its step checks.
function pick(id) {
    if (PROBLEMS[id] === problem) return;
    problem.kernelState = kernel.state;
    problem.launchState = launch.state;
    problem = PROBLEMS[id];
    kernel.setState(problem.kernelState);
    launch.setState(problem.launchState);
    showProblem(id);
    if (location.hash !== `#${id}`) history.replaceState(null, "", `#${id}`);
    clearRun();
    for (const view of [kernel, launch]) view.scrollDOM.scrollTop = 0;
    showStart();
    if (problem.steps === null) run();
}
for (const item of $$(".plist li[data-problem]")) {
    item.tabIndex = 0;
    item.addEventListener("click", () => pick(item.dataset.problem));
    item.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        pick(item.dataset.problem);
    });
}
// a name typed into the address (or a link to another problem on this page)
window.addEventListener("hashchange", () => pick(named()));

// The problem the page opens on runs as it stands (the worker answers once its module is
// ready), unless it is a tutorial.
if (problem.steps === null) run();

// "Start over": a tutorial's steps undone and its kernel as it started, the last run's
// panes cleared.
for (const key of $$(".b-desc .over")) {
    key.addEventListener("click", () => {
        const tutorial = PROBLEMS[key.closest("[data-problem]").dataset.problem];
        tutorial.done = 0;
        saveDone(tutorial.id, 0);
        drawTutorial(tutorial);
        tutorial.kernelState = kernelState(tutorial.startText);
        if (tutorial !== problem) return;
        kernel.setState(tutorial.kernelState);
        clearRun();
        showStart();
    });
}

// "View in Perfetto": the same trace, handed to ui.perfetto.dev by postMessage (its documented
// way to open a trace without a server); if no window opens, the file is saved instead.
const PERFETTO = "https://ui.perfetto.dev";
function save(json) {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([json], { type: "application/json" }));
    link.download = "nanosm-trace.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
function openPerfetto(event) {
    event.preventDefault();
    if (traceJson === null) return;
    const json = traceJson;
    const opened = window.open(PERFETTO);
    if (!opened) { save(json); return; }
    const ping = setInterval(() => {
        // while the new window is still this page's blank one, its origin is ours: wait
        try { if (opened.location.href === "about:blank") return; } catch { /* Perfetto's now */ }
        opened.postMessage("PING", PERFETTO);
    }, 50);
    const stop = () => { clearInterval(ping); window.removeEventListener("message", pong); };
    const pong = (message) => {
        if (message.source !== opened || message.data !== "PONG") return;
        stop();
        const buffer = new TextEncoder().encode(json).buffer;
        opened.postMessage({ perfetto: { buffer, title: "nanosm", fileName: "nanosm-trace.json" } }, PERFETTO, [buffer]);
    };
    window.addEventListener("message", pong);
    setTimeout(stop, 30000);
}
for (const link of $$(".perfetto")) link.addEventListener("click", openPerfetto);
