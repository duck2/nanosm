// Keeps the playground's tutorials true. For each tutorial and each of its steps, from the
// starting kernel: the kernel as the steps before left it, the step's known good edit
// (`solve` in its steps module) applied to it, both run through the tutorial's launch; the
// step's check must hold after the edit and must not have held before it. Before the first
// step nothing has run. Also: the text file has one text a step. One line a step; the
// exit status is 1 if any step fails.
//
// Run from emu2: node web/tutorial/check.mjs
// NANOSM_WASM names the build's nanosm_wasm.mjs (default build_wasm/).

import { readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import * as nanosm from "../nanosm.mjs";
import { parseSteps } from "../site/playground/steps.mjs";

const HERE = fileURLToPath(new URL(".", import.meta.url));
const ROOT = join(HERE, "..", "..");

// Each tutorial: its name in the address, and its files here by that stem.
const TUTORIALS = [{ id: "qtx", stem: "qtx" }];

await nanosm.load(process.env.NANOSM_WASM ? pathToFileURL(process.env.NANOSM_WASM) : new URL("../../build_wasm/nanosm_wasm.mjs", import.meta.url));
const profile = readFileSync(join(ROOT, "profiles", "nanosm-v0.json"), "utf8");

// What the page gives a step's check after a Run (main.mjs): the launch's answer and the
// run's own count, or for a kernel that does not compile or a launch that throws, ran false.
function runOf(launchScript, kernel) {
    let asm;
    try {
        asm = nanosm.qtxAsm(profile, kernel);
    } catch (error) {
        return { ran: false, why: error.message, kernel };
    }
    let answer;
    try {
        answer = launchScript(nanosm, kernel, { profile });
    } catch (error) {
        return { ran: false, why: error.message, kernel, asm };
    }
    try {
        return {
            ran: true, passed: answer.passed, checks: answer.checks, outputs: answer.outputs,
            cycles: answer.result.cycle, kernel, asm,
        };
    } finally {
        answer.result.close();
    }
}

let failures = 0;
for (const { id, stem } of TUTORIALS) {
    const { default: launchScript } = await import(pathToFileURL(join(HERE, `${stem}.mjs`)));
    const { steps } = await import(pathToFileURL(join(HERE, `${stem}.steps.mjs`)));
    const texts = parseSteps(readFileSync(join(HERE, `${stem}.txt`), "utf8"));
    if (texts.length !== steps.length) {
        console.log(`${id}: ${stem}.txt has ${texts.length} steps and ${stem}.steps.mjs ${steps.length}`);
        failures++;
        continue;
    }
    let kernel = readFileSync(join(HERE, `${stem}.qtx`), "utf8");
    let before = { ran: false, why: "nothing has run yet", kernel };
    for (const [index, step] of steps.entries()) {
        const label = `${id} step ${index + 1} (${texts[index].title})`;
        let after;
        try {
            after = runOf(launchScript, step.solve(kernel));
        } catch (error) {
            console.log(`${label}: FAIL, its edit: ${error.message}`);
            failures++;
            break;
        }
        const heldBefore = step.check(before) === null;
        const why = step.check(after);
        if (!after.ran) {
            console.log(`${label}: FAIL, the kernel after the edit did not run: ${after.why}`);
        } else if (why !== null) {
            console.log(`${label}: FAIL, its check does not hold after the edit: ${why}`);
        } else if (heldBefore) {
            console.log(`${label}: FAIL, its check already held before the edit`);
        } else {
            console.log(`${label}: ok, holds after its edit (${after.cycles} cycles), not before (${step.check(before)})`);
        }
        if (!after.ran || why !== null || heldBefore) {
            failures++;
            break;
        }
        kernel = after.kernel;
        before = after;
    }
}
process.exit(failures ? 1 : 0);
