// A tutorial problem's steps in the Description: the text file they are written in, and
// their drawing. web/tutorial/check.mjs reads the texts with the same parseSteps.
//
// The file: steps separated by a line of `---`; in a step the first line is its title and
// the rest is paragraphs separated by blank lines; `backticks` mark code. Nothing else is
// markup.

// [{title, paragraphs: [text]}], one a step.
export function parseSteps(text) {
    const steps = [];
    for (const block of text.replace(/\r\n?/g, "\n").split(/^[ \t]*---[ \t]*$/m)) {
        const lines = block.split("\n").map((line) => line.trim());
        while (lines.length && lines[0] === "") lines.shift();
        if (lines.length === 0) continue;
        const title = lines.shift();
        const paragraphs = lines.join("\n").split(/\n{2,}/)
            .map((paragraph) => paragraph.split("\n").filter(Boolean).join(" "))
            .filter(Boolean);
        steps.push({ title, paragraphs });
    }
    return steps;
}

// A paragraph's text as nodes: plain text, and <code> for what is between backticks.
function paragraph(text) {
    const p = document.createElement("p");
    text.split("`").forEach((piece, index) => {
        if (index % 2 === 0) { p.append(piece); return; }
        const code = document.createElement("code");
        code.textContent = piece;
        p.append(code);
    });
    return p;
}

// The steps done, ticked, and the current one under them; every step when all are done.
export function drawSteps(list, steps, done, tick) {
    const shown = steps.slice(0, Math.min(steps.length, done + 1));
    list.replaceChildren(...shown.map((step, index) => {
        const item = document.createElement("li");
        const title = document.createElement("h3");
        if (index < done) title.innerHTML = tick;
        title.append(`${index + 1}. ${step.title}`);
        item.append(title, ...step.paragraphs.map(paragraph));
        return item;
    }));
}
