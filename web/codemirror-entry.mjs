// What the playground takes from CodeMirror 6: the entry of the one prebuilt file
// web/site/playground/vendor/codemirror.mjs (docs/web.md, "The playground", says how it
// is made). Nothing here runs in the page; the page imports the bundle.
export { EditorState, RangeSet, StateEffect, StateField } from "@codemirror/state";export { EditorView, GutterMarker, drawSelection, gutterLineClass, keymap, lineNumbers } from "@codemirror/view";
export { HighlightStyle, StreamLanguage, indentUnit, syntaxHighlighting } from "@codemirror/language";
export { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
export { javascript } from "@codemirror/legacy-modes/mode/javascript";
export { tags } from "@lezer/highlight";
