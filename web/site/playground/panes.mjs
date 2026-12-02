// The three dividers, dragged: the left pane's handle (a press without a drag still folds
// the pane), the line between the editor and kernel.asm, and the dock's top line. A drag
// sets a variable on .app that playground.css sizes the grid by: --left (px), --centre and
// --right (shares of what the left pane leaves), --dock (a share of the window's height).
// The sizes are kept for the visitor in localStorage. The page works without it: a read or
// a write that fails leaves the page's own sizes.

const KEY = "nanosm-playground-panes";
const LEFT = [200, 0.5];     // the left pane: at least 200 px, at most half the window
const CENTRE = [0.2, 0.8];   // the editor's share beside kernel.asm
const DOCK = [0.12, 0.75];   // the dock's share of the window's height

const clamp = (value, [low, high]) => Math.min(high, Math.max(low, value));
const isNumber = (value) => typeof value === "number" && Number.isFinite(value);

function load() {
    try {
        const sizes = JSON.parse(localStorage.getItem(KEY));
        return sizes !== null && typeof sizes === "object" ? sizes : {};
    } catch {
        return {};
    }
}

function save(sizes) {
    try {
        localStorage.setItem(KEY, JSON.stringify(sizes));
    } catch {
        // no storage: the sizes last until the page is left
    }
}

// Calls move(event) for each pointer move while `element` is pressed and dragged more than
// 3 px, then done(). A press that is not a drag, or one made while enabled() is false, is
// left alone, so a label still clicks.
function draggable(element, move, done, enabled = () => true) {
    let press = null;
    let dragged = false;   // the click that ends a drag does not fold the pane
    element.addEventListener("click", (event) => {
        if (dragged) event.preventDefault();
        dragged = false;
    }, { capture: true });
    element.addEventListener("pointerdown", (event) => {
        if (event.button !== 0 || !enabled()) return;
        press = { x: event.clientX, y: event.clientY, dragging: false };
        element.setPointerCapture(event.pointerId);
        event.preventDefault();   // no text selection while dragging
    });
    element.addEventListener("pointermove", (event) => {
        if (press === null) return;
        if (!press.dragging && Math.hypot(event.clientX - press.x, event.clientY - press.y) <= 3) return;
        press.dragging = true;
        move(event);
    });
    const release = () => {
        if (press?.dragging) {
            done();
            dragged = true;
            setTimeout(() => { dragged = false; }, 0);
        }
        press = null;
    };
    element.addEventListener("pointerup", release);
    element.addEventListener("pointercancel", () => { press = null; });
}

export function resizablePanes(app) {
    const sizes = load();
    const left = app.querySelector(".left");
    const centre = app.querySelector(".centre");
    const right = app.querySelector(".right");

    const apply = () => {
        if (isNumber(sizes.left)) {
            app.style.setProperty("--left", `${clamp(sizes.left, [LEFT[0], Math.max(LEFT[0], LEFT[1] * window.innerWidth)])}px`);
        }
        if (isNumber(sizes.centre)) {
            const share = clamp(sizes.centre, CENTRE);
            app.style.setProperty("--centre", `${share}fr`);
            app.style.setProperty("--right", `${1 - share}fr`);
        }
        if (isNumber(sizes.dock)) app.style.setProperty("--dock", `${100 * clamp(sizes.dock, DOCK)}vh`);
    };
    apply();
    const keep = () => save(sizes);

    // the left pane's edge: only while the pane is open (folded, the handle only unfolds it)
    const handle = left.querySelector(".handle");
    draggable(handle, (event) => {
        const edge = left.getBoundingClientRect().left;
        sizes.left = Math.round(clamp(event.clientX - edge + handle.offsetWidth / 2, [LEFT[0], LEFT[1] * window.innerWidth]));
        apply();
    }, keep, () => getComputedStyle(left.querySelector(".leftcol")).display !== "none");

    draggable(right.querySelector(".split.col"), (event) => {
        const from = centre.getBoundingClientRect().left;
        const to = right.getBoundingClientRect().right;
        sizes.centre = clamp((event.clientX - from) / (to - from), CENTRE);
        apply();
    }, keep);

    draggable(app.querySelector(".split.row"), (event) => {
        sizes.dock = clamp((window.innerHeight - event.clientY) / window.innerHeight, DOCK);
        apply();
    }, keep);
}
