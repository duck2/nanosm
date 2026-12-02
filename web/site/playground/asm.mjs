// kernel.asm: the scheduled assembly qtxc made (nanosm.mjs qtxAsm, the text the qtxc tool
// writes), drawn in the page's compact form: the labels and instructions, each control
// field that holds its default value hidden. The text's head (its comment, .profile, the
// declarations and the .name lines) is not drawn.

const DEFAULTS = { pred: "PT", stall: "0", set: "-", read: "-", wait: "-" };
const INSTRUCTION = /^ {8}(.*?) \{([^}]*)\}(?: ; (.*))?$/;
const LABEL = /^([A-Za-z_][\w.]*):$/;
const REGISTER = /^(u?r\d+|p\d|PT)$/;

function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
}

// "opcode operands": the opcode bold, registers in their ink, a branch's label in its ink.
function instructionCode(text, labels) {
    const code = [];
    const [opcode] = text.split(" ", 1);
    code.push(element("span", "op", opcode));
    const rest = text.slice(opcode.length);
    for (const piece of rest.split(/([A-Za-z_][\w.]*)/)) {
        if (piece === "") continue;
        if (REGISTER.test(piece)) code.push(element("span", "reg", piece));
        else if (opcode.startsWith("bra") && labels.has(piece)) code.push(element("span", "lab", piece));
        else code.push(document.createTextNode(piece));
    }
    return code;
}

// "{pred=PT, stall=0, set=sb0, read=sb1, wait=-}" as the mock draws it: "{set=sb0, read=sb1}",
// the values bold; all default, the braces too are hidden.
function controlFields(text) {
    const fields = text.split(", ").map((field) => field.split("="));
    const shown = fields.filter(([key, value]) => DEFAULTS[key] !== value);
    if (shown.length === 0) return element("span", "ctl d", ` {${text}}`);
    const ctl = element("span", "ctl");
    ctl.append(" {");
    let first = true;
    fields.forEach(([key, value], index) => {
        const separator = index === 0 ? "" : ", ";
        if (DEFAULTS[key] === value) {
            ctl.append(element("span", "d", separator + `${key}=${value}`));
            return;
        }
        if (separator) ctl.append(first ? element("span", "d", separator) : separator);
        first = false;
        ctl.append(`${key}=`, element("b", null, value));
    });
    ctl.append("}");
    return ctl;
}

// Draws the text into the list; returns how many bank-conflict copies qtxc inserted (each
// carries the note "qtxc: a copy of ...").
export function drawAssembly(list, text) {
    const lines = text.split("\n");
    const labels = new Set(lines.map((line) => LABEL.exec(line)?.[1]).filter(Boolean));
    let started = false;
    let copies = 0;
    const items = [];
    for (const line of lines) {
        const label = LABEL.exec(line);
        const instruction = INSTRUCTION.exec(line);
        if (!label && !instruction) continue;
        started = true;
        const code = element("code");
        if (label) {
            code.append(element("span", "lab", line));
        } else {
            const [, body, control, note] = instruction;
            code.append("\t", ...instructionCode(body, labels), controlFields(control));
            if (note !== undefined) {
                code.append(element("span", "cmt", ` ; ${note}`));
                if (note.startsWith("qtxc: a copy of ")) copies++;
            }
        }
        const item = element("li");
        item.append(element("span"), code);
        items.push(item);
    }
    list.replaceChildren(...items);
    return started ? copies : null;
}
