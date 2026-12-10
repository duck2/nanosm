// Self-test for the nanosm KernelBench harness and all registered tasks.
//
// Verifies:
//   1. Every task's baseline.qtx passes all 5 cases + both jittered profiles,
//      compiles with zero qtxc warnings, matches its recorded baseline cycles,
//      and emits zero semicolons in its formatted verdict.
//   2. Every task's BROKEN_KERNELS entry fails for its exact expected check,
//      and emits zero semicolons in its formatted verdict.
//   3. Static opaque descriptor checker rejects all forbidden forms (lds.uni,
//      lds, sts, umov, mov, add, uadd, ld.param.u32, .equ alias, arithmetic
//      inside tma.load) while allowing valid tma.load.2d, tma.load.3d,
//      comments, and %reg.
//   4. Static .param signature checker (checkSignature) accepts exact matches
//      and rejects wrong count, type, name, and order.

import { readFileSync } from "node:fs";
import { basename } from "node:path";

import { checkOpaqueDescriptors, checkSignature, plain } from "./lib.mjs";
import { formatVerdict, judgeKernel, loadBaseProfile, loadNanosm, TASKS } from "./run.mjs";

function assertNoSemicolon(label, text) {
    if (String(text).includes(";")) {
        throw new Error(plain(`semicolon leaked in ${label}: ${text}`));
    }
}

function runStaticChecks(profileText) {
    const descNames = ["ADESC", "BDESC"];
    const badCases = [
        ["lds.uni direct", ".param desc ADESC\nlds.uni %r, [ADESC]\n"],
        ["lds.uni offset", ".param desc ADESC\numov %z, 0\nlds.uni %r, [%z + ADESC]\n"],
        ["lds", ".param desc ADESC\nmov %z, 0\nlds %r, [%z + ADESC]\n"],
        ["sts", ".param desc ADESC\nmov %z, 0\nsts [%z + ADESC], %v\n"],
        ["umov", ".param desc ADESC\numov %u, ADESC\n"],
        ["mov", ".param desc ADESC\nmov %r, ADESC\n"],
        ["add", ".param desc ADESC\nadd %r, %x, ADESC\n"],
        ["uadd", ".param desc ADESC\nuadd %u, %x, ADESC\n"],
        ["ld.param.u32", ".param desc ADESC\nld.param.u32 %r, [ADESC]\n"],
        [".equ alias", ".param desc ADESC\n.equ ALIAS, ADESC\n"],
        ["tma desc arithmetic", ".param desc ADESC\ntma.load.2d [%buf], [ADESC + 4, %c0], [%bar]\n"],
        ["tma wrong slot", ".param desc ADESC\n.param desc BDESC\ntma.load.2d [ADESC], [BDESC, %c0], [%bar]\n"],
    ];

    const goodCases = [
        ["valid tma.load.2d", ".param desc ADESC\ntma.load.2d [%abuf], [ADESC, %ac0], [%landed]\n"],
        ["valid tma.load.3d", ".param desc ADESC\ntma.load.3d [%abuf], [ADESC, %ac0], [%landed]\n"],
        ["comments mention ADESC", "; ADESC comment\n// ADESC comment\n/* ADESC\nBDESC */\n.param desc ADESC\n"],
        ["register %ADESC", ".param desc ADESC\nmov %ADESC, 1\n"],
        ["prefix MY_ADESC", ".param desc ADESC\n.equ MY_ADESC, 4\nmov %x, MY_ADESC\n"],
    ];

    let failed = 0;
    for (const [label, src] of badCases) {
        const chk = checkOpaqueDescriptors(src, descNames);
        if (chk.ok) {
            console.log(plain(`FAIL static opaque-desc (${label}): unexpectedly allowed`));
            failed++;
        } else {
            assertNoSemicolon(`static ${label}`, chk.detail);
        }
    }
    for (const [label, src] of goodCases) {
        const chk = checkOpaqueDescriptors(src, descNames);
        if (!chk.ok) {
            console.log(plain(`FAIL static opaque-desc (${label}): false positive: ${chk.detail}`));
            failed++;
        }
    }

    const expectedSig = [["desc", "ADESC"], ["desc", "BDESC"], ["ptr", "C"]];
    const sigOk = checkSignature(
        { params: [{ type: "desc", name: "ADESC" }, { type: "desc", name: "BDESC" }, { type: "ptr", name: "C" }] },
        expectedSig
    );
    if (!sigOk.ok) {
        console.log(plain(`FAIL static signature (exact match): false positive: ${sigOk.detail}`));
        failed++;
    }
    const badSigs = [
        ["missing param", { params: [{ type: "desc", name: "ADESC" }, { type: "ptr", name: "C" }] }],
        ["extra param", { params: [{ type: "desc", name: "ADESC" }, { type: "desc", name: "BDESC" }, { type: "ptr", name: "C" }, { type: "u32", name: "N" }] }],
        ["wrong type", { params: [{ type: "ptr", name: "ADESC" }, { type: "desc", name: "BDESC" }, { type: "ptr", name: "C" }] }],
        ["wrong name", { params: [{ type: "desc", name: "ADESC" }, { type: "desc", name: "BDESC" }, { type: "ptr", name: "OUT" }] }],
        ["swapped order", { params: [{ type: "desc", name: "BDESC" }, { type: "desc", name: "ADESC" }, { type: "ptr", name: "C" }] }],
    ];
    for (const [label, info] of badSigs) {
        const chk = checkSignature(info, expectedSig);
        if (chk.ok || chk.name !== "Signature") {
            console.log(plain(`FAIL static signature (${label}): unexpectedly allowed or wrong check name`));
            failed++;
        } else {
            assertNoSemicolon(`static sig ${label}`, chk.detail);
        }
    }

    const badSigKernel = `.warps 1
.param ptr X
.param ptr WRONG_NAME
        halt
`;
    const badSigOutcome = judgeKernel({
        task: "l1_23_softmax",
        kernel: badSigKernel,
        name: "bad_signature.qtx",
        profileText,
    });
    const badSigVerdict = formatVerdict(badSigOutcome);
    assertNoSemicolon("static badSig verdict", badSigVerdict);
    if (badSigOutcome.pass || badSigOutcome.failCheck !== "Signature") {
        console.log(plain(`FAIL static signature (judgeKernel e2e): expected failCheck 'Signature', got '${badSigOutcome.failCheck}'`));
        failed++;
    }

    const sanitized = plain("a; b ; c\n; d");
    assertNoSemicolon("plain()", sanitized);
    if (failed === 0) {
        console.log(
            `PASS static checks (${badCases.length} desc rejects, ${goodCases.length} desc allows, ` +
            `${badSigs.length + 1} sig rejects, 1 sig allow, plain() ok)`
        );
    }
    return failed;
}

async function main() {
    await loadNanosm();
    const profileText = loadBaseProfile();
    let failures = 0;

    failures += runStaticChecks(profileText);

    for (const entry of Object.values(TASKS)) {
        const mod = entry.module;
        const kernel = readFileSync(entry.baselinePath, "utf8");
        const outcome = judgeKernel({
            task: entry.id,
            kernel,
            name: basename(entry.baselinePath),
            profileText,
        });
        const verdict = formatVerdict(outcome);
        assertNoSemicolon(`baseline ${entry.id}`, verdict);

        let baseOk = true;
        const notes = [];
        if (!outcome.pass) {
            baseOk = false;
            notes.push(`baseline failed: ${outcome.message}`);
        }
        if (outcome.warnings.length > 0) {
            baseOk = false;
            notes.push(`expected 0 qtxc warnings, got ${outcome.warnings.length}: ${outcome.warnings[0]}`);
        }
        if (outcome.pass && outcome.cycles !== entry.baselineCycles) {
            baseOk = false;
            notes.push(`baselineCycles mismatch: recorded ${entry.baselineCycles}, measured ${outcome.cycles}`);
        }

        if (baseOk) {
            const sfuPart = outcome.sfuMaxAbsErr !== null
                ? ` sfuMaxAbs=${outcome.sfuMaxAbsErr.toExponential(2)} sfuMaxRel=${outcome.sfuMaxRelErr.toExponential(2)}`
                : "";
            const line = plain(
                `${verdict} jFast=${outcome.jitter["jitter-fast"].cycles} jSlow=${outcome.jitter["jitter-slow"].cycles} ` +
                `maxAbs=${outcome.maxAbsErr.toExponential(2)} maxRel=${outcome.maxRelErr.toExponential(2)}${sfuPart}`
            );
            assertNoSemicolon(`baseline report ${entry.id}`, line);
            console.log(line);
        } else {
            failures++;
            const line = plain(`FAIL selftest baseline ${entry.id}: ${notes.join(", ")}`);
            assertNoSemicolon(`baseline fail ${entry.id}`, line);
            console.log(line);
        }

        // Test every deliberately broken kernel for this task.
        for (const bk of mod.BROKEN_KERNELS) {
            const bkOutcome = judgeKernel({
                task: entry.id,
                kernel: bk.kernel,
                name: `${entry.id}_${bk.name}.qtx`,
                profileText,
            });
            const bkVerdict = formatVerdict(bkOutcome);
            assertNoSemicolon(`broken ${entry.id}/${bk.name}`, bkVerdict);

            if (bkOutcome.pass) {
                failures++;
                console.log(plain(`FAIL selftest broken ${entry.id}/${bk.name}: unexpectedly PASSED (${bkVerdict})`));
            } else if (bkOutcome.failCheck !== bk.expectFail) {
                failures++;
                console.log(plain(
                    `FAIL selftest broken ${entry.id}/${bk.name}: expected failCheck '${bk.expectFail}', ` +
                    `got '${bkOutcome.failCheck}' (${bkVerdict})`
                ));
            } else {
                const line = plain(`PASS broken ${entry.id}/${bk.name} caught [${bkOutcome.failCheck}]: ${bkOutcome.message}`);
                assertNoSemicolon(`broken report ${entry.id}/${bk.name}`, line);
                console.log(line);
            }
        }
    }

    if (failures > 0) {
        console.log(plain(`SELFTEST FAILED (${failures} failures)`));
        process.exitCode = 1;
    } else {
        console.log("SELFTEST PASSED (all baselines, broken kernels, static checks, and semicolon assertions ok)");
    }
}

await main();
