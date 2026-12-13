// The timeline: the rows trace.mjs made from the run's trace, drawn as the mock's lanes. The
// whole run fits the width at first; pressed and drawn across, a span opens (a band shows
// it while the pointer is down); pressed twice, the whole run again. Before a run (and after one that gave no trace) the lanes are drawn
// empty. Only issues, barrier waits and busy units are drawn: a warp's other waits are
// paper. Blocks of one kind less than a pixel apart are drawn as one block when they have
// one name, or when both are narrower than a pixel (the joined block then has no name); a
// block wide enough carries its name. Every lane has one height: the pane's room under the
// legend and above the axis, shared between the lanes, between a floor and a cap (below
// the floor the pane scrolls); it follows the pane when the pane's size changes.
// On a phone (playground.css's max-width 700px block) time runs down instead: the lanes are
// columns under their names, the whole run is drawn, fitted to the pane's height unless that
// is coarser than PHONE_SCALE cycles a pixel, and then at that scale in a box that scrolls
// down. A finger scrolls it natively, a tap shows the hair, and no drag opens a span.

import { emptyRows } from "./trace.mjs";

const LABEL_ROWS = 1;   // the legend's row comes first
const EMPTY = emptyRows(1);
const DRAWN = new Set(["is", "ho", "mv"]);   // trace.mjs's kinds that are drawn
const LANE = [16, 40];                       // a lane's height in px, at least and at most
const PHONE = matchMedia("(max-width: 700px)");   // the query of playground.css's phone block
const PHONE_SCALE = 10;                      // the phone's coarsest scale, cycles a pixel
const TAP = 10;                              // how far in px a finger may move and still tap

function element(tag, className) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    return node;
}

// A step of 1, 2 or 5 times a power of ten giving about `count` ticks over `range`.
function niceStep(range, count) {
    const rough = range / Math.max(count, 1);
    const power = 10 ** Math.floor(Math.log10(rough));
    for (const multiple of [1, 2, 5, 10]) if (multiple * power >= rough) return multiple * power;
    return 10 * power;
}

const number = (value) => Math.round(value).toLocaleString("en-US");

// A row's drawn blocks between two cycles, at perCycle px a cycle, joined as the comment at
// the top says.
function blocks(row, from, to, perCycle) {
    const joined = [];
    for (const [start, end, kind, label] of row.items) {
        if (!DRAWN.has(kind) || end <= from || start >= to) continue;
        const left = Math.max(start, from), right = Math.min(end, to);
        const last = joined.at(-1);
        const near = last && last.kind === kind && (left - last.right) * perCycle < 1;
        const thin = near && (last.right - last.left) * perCycle < 1 && (right - left) * perCycle < 1;
        if (near && (last.label === label || thin)) {
            last.right = Math.max(last.right, right);
            if (last.label !== label) last.label = "";
        } else {
            joined.push({ left, right, kind, label });
        }
    }
    return joined;
}

export class Timeline {
    constructor(container) {
        this.container = container;
        this.legend = [...container.children];
        this.legendRow = container.querySelector(".legend");
        this.data = null;
        this.view = null;
        this.drag = null;
        this.touch = null;       // on a phone, where a finger went down
        this.ruleAt = null;      // on a phone, the hair's cycle
        this.scrolled = 0;       // on a phone, how far down the run the box is scrolled
        new ResizeObserver(() => this.draw()).observe(container);
        container.addEventListener("pointerdown", (event) => (PHONE.matches ? this.touchDown(event) : this.press(event)));
        container.addEventListener("pointermove", (event) => (PHONE.matches ? this.hover(event) : this.move(event)));
        container.addEventListener("pointerup", (event) => (PHONE.matches ? this.tap(event) : this.release(event)));
        container.addEventListener("pointercancel", () => {
            this.drag = null;
            this.touch = null;   // the finger scrolled: the hair stays
            if (!PHONE.matches) this.showHair(null);
        });
        container.addEventListener("pointerleave", (event) => {
            if (!PHONE.matches) this.showHair(null);
            else if (event.pointerType === "mouse") this.showRule(null);
        });
        container.addEventListener("dblclick", () => { if (this.data && !PHONE.matches) { this.view = [0, this.data.cycles]; this.draw(); } });
    }

    // data: { rows, cycles } or null (nothing to draw)
    show(data) {
        this.data = data;
        this.view = data ? [0, data.cycles] : null;
        this.ruleAt = null;
        this.scrolled = 0;
        // the legend names the kinds this run drew; before a run, Issue and Bus
        const kinds = data ? new Set(data.rows.flatMap((row) => row.items.map((item) => item[2]))) : new Set(["is", "mv"]);
        for (const swatch of this.legendRow.querySelectorAll("span > i")) {
            swatch.parentElement.hidden = !(DRAWN.has(swatch.className) && kinds.has(swatch.className));
        }
        this.draw();
    }

    // The lanes' one height: what the pane has under the legend and above the axis, shared.
    laneHeight(count, axis) {
        const style = getComputedStyle(this.container);
        const gap = parseFloat(style.rowGap) || 0;
        const room = this.container.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom)
            - this.legendRow.offsetHeight - axis.offsetHeight - gap * (count + 1);
        return Math.min(LANE[1], Math.max(LANE[0], Math.floor(room / count)));
    }

    // The cycle under a pointer's x, or null outside the lanes' column.
    cycleAt(clientX) {
        if (!this.axis) return null;
        const box = this.axis.getBoundingClientRect();
        if (clientX < box.left || clientX > box.right || box.width === 0) return null;
        const [from, to] = this.view;
        return from + (clientX - box.left) / box.width * (to - from);
    }

    // A press holds the pointer (setPointerCapture), so the release reaches the pane wherever
    // it happens: a release outside the lanes opens no span, and the drag ends either way.
    press(event) {
        const cycle = this.cycleAt(event.clientX);
        if (cycle === null || event.button !== 0) return;
        this.drag = { x: event.clientX, cycle };
        this.container.setPointerCapture(event.pointerId);
        this.showHair(cycle);
    }

    move(event) {
        this.showHair(this.cycleAt(event.clientX));
    }

    release(event) {
        const drag = this.drag;
        this.drag = null;
        const cycle = this.cycleAt(event.clientX);
        if (!drag || cycle === null || Math.abs(event.clientX - drag.x) < 6) { this.showHair(cycle); return; }
        const from = Math.max(0, Math.floor(Math.min(drag.cycle, cycle)));
        const to = Math.min(this.data.cycles, Math.ceil(Math.max(drag.cycle, cycle)));
        if (to - from >= 2) { this.view = [from, to]; this.draw(); }
    }

    // The hair: a line at the cycle under the pointer, and while a span is drawn, one at its
    // start and the band between them (the hair's ink, through the sparsest dither).
    showHair(cycle) {
        if (!this.hair) return;
        const [from, to] = this.view;
        const place = (value) => (value - from) / (to - from) * 100;
        const marks = [];
        const band = [];
        if (this.drag && cycle !== null) {
            marks.push([this.drag.cycle, false]);
            const span = element("span", "band");
            span.style.left = `${place(Math.min(this.drag.cycle, cycle))}%`;
            span.style.width = `${Math.abs(place(cycle) - place(this.drag.cycle))}%`;
            band.push(span);
        }
        if (cycle !== null) marks.push([cycle, true]);
        this.hair.replaceChildren(...band, ...marks.flatMap(([value, labelled]) => {
            const line = element("i");
            line.style.left = `${place(value)}%`;
            if (!labelled) return [line];
            const label = element("b");
            label.textContent = number(value);
            label.style.left = `${place(value)}%`;
            if (place(value) > 90) label.style.transform = "translateX(-100%)";
            return [line, label];
        }));
    }

    // On a phone: a finger down, the hair under a mouse, and a tap (a finger up near where
    // it went down; one that scrolled was cancelled by the browser) puts the hair there.
    touchDown(event) {
        if (event.pointerType !== "mouse") this.touch = { x: event.clientX, y: event.clientY };
    }

    hover(event) {
        if (event.pointerType === "mouse") this.showRule(this.cycleAtY(event.clientY));
    }

    tap(event) {
        const touch = this.touch;
        this.touch = null;
        if (touch && Math.hypot(event.clientX - touch.x, event.clientY - touch.y) < TAP) {
            this.showRule(this.cycleAtY(event.clientY));
        }
    }

    // The cycle under a pointer's y, or null outside the columns. The run starts 1px down
    // the grid, inside the columns' top edge.
    cycleAtY(clientY) {
        if (!this.rule || !this.data || this.run === 0) return null;
        const y = clientY - this.columns.getBoundingClientRect().top - 1;
        if (y < 0 || y > this.run) return null;
        return y / this.run * this.data.cycles;
    }

    // The phone's hair: a line across the axis and the columns at a cycle, the cycle over its
    // left end (under it at the very top).
    showRule(cycle) {
        this.ruleAt = cycle;
        if (!this.rule) return;
        this.rule.hidden = cycle === null;
        if (cycle === null) return;
        const top = 1 + cycle / this.data.cycles * this.run;
        this.rule.style.top = `${top}px`;
        this.rule.firstChild.textContent = number(cycle);
        this.rule.classList.toggle("under", top < 16);
    }

    draw() {
        if (PHONE.matches) { this.drawDown(); return; }
        this.container.replaceChildren(...this.legend);
        this.axis = null;
        this.hair = null;
        const rows = this.data ? this.data.rows : EMPTY;
        const [from, to] = this.view ?? [0, 1];
        const span = to - from;
        const fragment = document.createDocumentFragment();
        const lanes = [];
        rows.forEach((row, index) => {
            const gridRow = `${LABEL_ROWS + index + 1}`;
            const name = element("span");
            name.textContent = row.label;
            name.style.gridRow = gridRow;
            const holder = element("div", "lanes");
            holder.style.gridRow = gridRow;
            const lane = element("div", "lane");
            holder.append(lane);
            fragment.append(name, holder);
            lanes.push([lane, row]);
        });
        const axisRow = LABEL_ROWS + rows.length + 1;
        const axisName = element("span");
        axisName.style.gridRow = `${axisRow}`;
        const axis = element("div", "axis");
        axis.style.gridRow = `${axisRow}`;
        fragment.append(axisName, axis);
        if (!this.data) {
            this.container.append(fragment);
            this.container.style.setProperty("--lane", `${this.laneHeight(rows.length, axis)}px`);
            return;
        }
        this.axis = axis;
        this.hair = element("div", "hair");
        this.hair.style.gridRow = `${LABEL_ROWS + 1} / ${axisRow + 1}`;
        fragment.append(this.hair);
        this.container.append(fragment);
        this.container.style.setProperty("--lane", `${this.laneHeight(rows.length, axis)}px`);

        const width = this.axis.getBoundingClientRect().width || 1;
        const perCycle = width / span;
        for (const [lane, row] of lanes) {
            const parts = document.createDocumentFragment();
            for (const block of blocks(row, from, to, perCycle)) {
                const item = element("i", block.kind);
                item.style.left = `${(block.left - from) / span * 100}%`;
                item.style.width = `${(block.right - block.left) / span * 100}%`;
                const pixels = (block.right - block.left) * perCycle;
                if (block.label && pixels >= block.label.length * 6.5 + 10) {
                    const name = element("b");
                    name.textContent = block.label;
                    item.append(name);
                }
                parts.append(item);
            }
            lane.append(parts);
        }

        const step = niceStep(span, width / 110);
        const ticks = [];
        for (let value = Math.ceil(from / step) * step; value <= to; value += step) {
            const place = (value - from) / span * 100;
            const tick = element("b");
            tick.textContent = number(value);
            tick.style.left = `${place}%`;
            if (place < 3) tick.style.transform = "none";
            else if (place > 97) tick.style.transform = "translateX(-100%)";
            ticks.push(tick);
        }
        this.axis.replaceChildren(...ticks);
    }

    // The phone's run in px: the box's room under the names, or the run at PHONE_SCALE when
    // that is longer. The columns' top and bottom edges are 1px each, outside the run.
    runLength(scroll, heads) {
        const style = getComputedStyle(scroll);
        const room = scroll.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom) - heads.offsetHeight - 2;
        return Math.max(0, Math.round(Math.max(room, (this.data ? this.data.cycles : 1) / PHONE_SCALE)));
    }

    // The phone's timeline: the lanes' names over their columns, then the axis and the
    // columns, `run` px tall, in a box that scrolls down (the comment at the top says how tall).
    drawDown() {
        if (this.container.clientWidth === 0) return;   // the tab is hidden: drawn when it shows
        // the same run drawn at this width and as long as it would be drawn now (a run longer
        // than the pane is, whatever the pane's height, which a phone's address bar changes as
        // it comes and goes): only the scroll comes back
        const drawn = [this.data, this.container.clientWidth];
        if (this.drawn && this.scroll?.parentNode === this.container && drawn.every((value, index) => value === this.drawn[index])
            && this.runLength(this.scroll, this.heads) === this.run) {
            this.scroll.scrollTop = this.scrolled;
            return;
        }
        this.drawn = drawn;
        this.axis = null;
        this.hair = null;
        const rows = this.data ? this.data.rows : EMPTY;
        const cycles = this.data ? this.data.cycles : 1;
        const scroll = element("div", "vscroll");
        scroll.style.setProperty("--lanes", `${rows.length}`);
        const heads = element("div", "vheads");
        heads.append(element("span"), ...rows.map((row) => {
            const name = element("span");
            name.textContent = row.label;
            return name;
        }));
        const grid = element("div", "vgrid");
        const axis = element("div", "vaxis");
        const columns = rows.map(() => element("div", "vcol"));
        grid.append(axis, ...columns);
        scroll.append(heads, grid);
        this.container.replaceChildren(...this.legend, scroll);
        this.scroll = scroll;
        this.heads = heads;
        this.columns = grid;
        this.rule = null;
        // names a column is too narrow for are all set on end
        heads.classList.toggle("tall", [...heads.children].some((name) => name.scrollWidth > name.clientWidth));

        this.run = this.runLength(scroll, heads);
        grid.style.setProperty("--run", `${this.run}px`);
        if (!this.data) return;
        const perCycle = this.run / cycles;
        const width = columns[0].clientWidth;

        rows.forEach((row, index) => {
            const parts = document.createDocumentFragment();
            for (const block of blocks(row, 0, cycles, perCycle)) {
                const item = element("i", block.kind);
                const pixels = (block.right - block.left) * perCycle;
                item.style.top = `${block.left * perCycle}px`;
                item.style.height = `${pixels}px`;
                if (block.label && pixels >= 14 && width >= block.label.length * 6.5 + 8) {
                    const name = element("b");
                    name.textContent = block.label;
                    item.append(name);
                }
                parts.append(item);
            }
            columns[index].append(parts);
        });

        const step = niceStep(cycles, this.run / 100);
        const ticks = [];
        for (let value = 0; value <= cycles; value += step) {
            const top = 1 + value * perCycle;
            const tick = element("b");
            tick.textContent = number(value);
            tick.style.top = `${top}px`;
            if (top < 8) tick.style.transform = "none";
            else if (top > this.run - 6) tick.style.transform = "translateY(-100%)";
            ticks.push(tick);
        }
        axis.replaceChildren(...ticks);

        this.rule = element("div", "vrule");
        this.rule.append(element("b"));
        grid.append(this.rule);
        this.showRule(this.ruleAt);
        scroll.scrollTop = this.scrolled;
        scroll.addEventListener("scroll", () => { this.scrolled = scroll.scrollTop; });
    }
}
