// Tutorial 1's steps, in the order of their texts in qtx.txt. The playground calls a step's
// `check` after every Run while that step is the visitor's current one, with what the run
// produced:
//
//   { ran, passed, checks, outputs, cycles, kernel, asm }
//
// ran: it compiled and the launch returned; passed: the launch's own checks all held
// (checks, as the Result tab shows them); outputs: the sixteen words of OUT the launch read
// back (qtx.mjs); cycles: the run's count; kernel, asm: the texts of kernel.qtx and
// kernel.asm. A check returns null when the step holds, or a sentence saying why it does
// not. Each tests the outputs: any edit that makes them right does the step.
//
// `solve` is a known good edit, from the kernel as the step before left it, that
// web/tutorial/check.mjs applies to show that the step can be done and that its check did
// not already hold. The page does not use it.

import { input } from "./qtx.mjs";

function replaceOnce(text, from, to) {
    const at = text.indexOf(from);
    if (at < 0 || text.indexOf(from, at + 1) >= 0) throw new Error(`the edit's line is not in the kernel once: ${from.trim()}`);
    return text.slice(0, at) + to + text.slice(at + from.length);
}

// The outputs against what each lane should store, or why not: the first lane that is off.
function lanesStore(run, want, what) {
    if (!run.ran) return "the kernel did not run";
    if (!run.passed) return "the launch's checks did not all hold";
    if (!Array.isArray(run.outputs) || run.outputs.length !== 16) return "launch.js did not give back the sixteen words of OUT";
    const lane = run.outputs.findIndex((word, i) => word !== want(i));
    return lane < 0 ? null : `lane ${lane} stored ${run.outputs[lane]}, and ${what} is ${want(lane)}`;
}

export const steps = [
    {   // Run it: every lane stores the same number
        check: (run) => lanesStore(run, () => run.outputs[0], "what lane 0 stored"),
        solve: (kernel) => kernel,
    },
    {   // Sixteen lanes
        check: (run) => lanesStore(run, (lane) => lane, "its lane number"),
        solve: (kernel) => replaceOnce(kernel, "        mov    %value, 7\n", "        mov    %value, %lane\n"),
    },
    {   // Names
        check: (run) => lanesStore(run, (lane) => lane + 100, "its lane number plus 100"),
        solve: (kernel) => replaceOnce(kernel, "        mov    %value, %lane\n",
            "        mov    %hundred, 100\n" +
            "        add    %value, %lane, %hundred\n"),
    },
    {   // The waiting
        check: (run) => lanesStore(run, (lane) => lane + 100 + input[lane], "its lane number plus 100 plus IN"),
        solve: (kernel) => replaceOnce(kernel, "        add    %value, %lane, %hundred\n",
            "        add    %value, %lane, %hundred\n" +
            "        ld.param.u32 %in, [IN]\n" +
            "        add    %in, %in, %offset\n" +
            "        ldg    %x, [%in]\n" +
            "        add    %value, %value, %x\n"),
    },
];
