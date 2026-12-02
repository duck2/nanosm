// The two editors, kernel.qtx and launch.js: CodeMirror 6 (vendor/codemirror.mjs) in the
// page's faces, paper and code inks, with a small QTX tokenizer, and the one mark the page
// makes in them: the line a compile error names.

import {
    EditorState, EditorView, GutterMarker, HighlightStyle, RangeSet, StateEffect, StateField,
    StreamLanguage, defaultKeymap, drawSelection, gutterLineClass, history, historyKeymap, indentUnit,
    indentWithTab, javascript, keymap, lineNumbers, syntaxHighlighting, tags,
} from "./vendor/codemirror.mjs";

// QTX (docs/qtx.md) by line: a label, a directive, an opcode with its suffixes, then
// operands: %names and predicates, numbers, the label a branch names; comments in all
// three forms.
const qtx = StreamLanguage.define({
    name: "qtx",
    startState: () => ({ block: false, opcode: null }),
    token(stream, state) {
        if (stream.sol()) state.opcode = null;
        if (state.block) {
            if (stream.skipTo("*/")) { stream.match("*/"); state.block = false; } else stream.skipToEnd();
            return "comment";
        }
        if (stream.eatSpace()) return null;
        if (stream.match("/*")) { state.block = true; return "comment"; }
        if (stream.match(";") || stream.match("//")) { stream.skipToEnd(); return "comment"; }
        if (stream.match(/^@!?%?\w+/)) return "variableName";
        if (stream.match(/^%\w+(<\d+>)?/)) return "variableName";
        if (state.opcode === null) {
            if (stream.match(/^[A-Za-z_]\w*:/)) return "labelName";
            if (stream.match(/^\.\w+/)) { state.opcode = ""; return "keyword"; }
            const word = stream.match(/^[A-Za-z_][\w.]*/);
            if (word) { state.opcode = word[0]; return "operatorKeyword"; }
        }
        if (stream.match(/^-?(0x[0-9a-fA-F]+|\d+(\.\d+)?)/)) return "number";
        if (stream.match(/^(u?r\d+|p\d|PT)\b/)) return "variableName";
        const name = stream.match(/^[A-Za-z_]\w*/);
        if (name) return state.opcode.startsWith("bra") ? "labelName" : null;
        stream.next();
        return null;
    },
    languageData: { commentTokens: { line: ";" } },
});

// The inks of the page's code (style.css): opcodes bold in ink, registers, labels; the
// launch's keywords in the label ink and its strings in the register ink, as the mock's
// launch.js; comments in the comment ink (playground.css).
const inks = HighlightStyle.define([
    { tag: tags.operatorKeyword, color: "var(--op)", fontWeight: "var(--strong)" },
    { tag: tags.variableName, color: "var(--reg)" },
    { tag: tags.labelName, color: "var(--lab)" },
    { tag: tags.keyword, color: "var(--lab)" },
    { tag: tags.string, color: "var(--reg)" },
    { tag: tags.comment, color: "var(--comment)" },
]);
const launchInks = HighlightStyle.define([
    { tag: tags.keyword, color: "var(--lab)" },
    { tag: [tags.string, tags.special(tags.string)], color: "var(--reg)" },
    { tag: tags.comment, color: "var(--comment)" },
]);

const paper = EditorView.theme({
    "&": { height: "100%", backgroundColor: "var(--paper)", color: "var(--ink)", fontSize: "var(--s-body)" },
    "&.cm-focused": { outline: "none" },
    ".cm-scroller": {
        fontFamily: "var(--mono)", fontVariationSettings: "var(--mono-axes)", lineHeight: "20px",
        scrollbarWidth: "thin", scrollbarColor: "var(--dim) var(--paper)",
    },
    ".cm-content": { padding: "4px 0", caretColor: "var(--ink)" },
    ".cm-line": { padding: "0 12px 0 10px" },
    ".cm-gutters": { backgroundColor: "var(--paper)", color: "var(--dim)", border: "none" },
    ".cm-lineNumbers .cm-gutterElement": { minWidth: "30px", padding: "0 8px 0 0", textAlign: "right" },
    ".cm-cursor": { borderLeftColor: "var(--ink)" },
    "&.cm-focused > .cm-scroller > .cm-selectionLayer .cm-selectionBackground, .cm-selectionBackground":
        { background: "var(--pick)" },
    // the line a compile error names: the picked line's left edge, and its number, in red
    ".cm-gutterElement.error": { boxShadow: "inset 3px 0 0 var(--err)", color: "var(--err)", fontWeight: "var(--strong)" },
});

// The marked line's start, or null. An edit clears the mark; the next compile says again.
const markError = StateEffect.define();
const errorNumber = new (class extends GutterMarker { elementClass = "error"; })();
const errorLine = StateField.define({
    create: () => null,
    update(start, transaction) {
        if (transaction.docChanged) start = null;
        for (const effect of transaction.effects) {
            if (!effect.is(markError)) continue;
            const line = effect.value;
            const lines = transaction.state.doc.lines;
            start = line !== null && line >= 1 && line <= lines ? transaction.state.doc.line(line).from : null;
        }
        return start;
    },
    provide: (field) => gutterLineClass.from(field, (start) =>
        start === null ? RangeSet.empty : RangeSet.of([errorNumber.range(start)])),
});

function make(text, language, highlight) {
    return EditorState.create({
        doc: text,
        extensions: [
            lineNumbers(),
            history(),
            drawSelection(),
            indentUnit.of("    "),
            keymap.of([...defaultKeymap, ...historyKeymap, indentWithTab]),
            language,
            syntaxHighlighting(highlight),
            paper,
            errorLine,
        ],
    });
}

const js = StreamLanguage.define(javascript);

// An editor's state (its text, undo history and marks): one per problem and file, so that
// the page can put a problem's own back into the editor (view.setState) as it was left.
export function kernelState(text) {
    return make(text, qtx, inks);
}

export function launchState(text) {
    return make(text, js, launchInks);
}

export function editor(parent, state) {
    return new EditorView({ parent, state });
}

// Scrolls the editor back to column 0. Every line of the editor is as wide as its longest
// line (a comment in vadd.qtx runs past the pane), so anything that scrolls a line into
// view as an element (the browser tool's click on a line, the browser's own find) or that
// follows the cursor to a long line's end leaves the editor scrolled sideways, the first
// characters hidden behind the line numbers. The page calls this after a load, a tab
// change and a Run.
export function showColumnZero(view) {
    view.scrollDOM.scrollLeft = 0;
}

// Marks line `line` (1-based) of the editor as a compile error's, or clears the mark (null).
export function markLine(view, line) {
    view.dispatch({ effects: markError.of(line) });
    if (line !== null && line >= 1 && line <= view.state.doc.lines) {
        view.dispatch({ effects: EditorView.scrollIntoView(view.state.doc.line(line).from, { y: "center", x: "nearest" }) });
    }
}
