# nanosm in WebAssembly

The machine and qtxc, built with Emscripten behind the C API (`src/capi.h`), and
`web/nanosm.mjs`, a JavaScript module over it. Run under Node, the JavaScript launches give
the native build's answers, cycles and traces.

## Emscripten

The version is the one in `web/emsdk-version` (nothing else in the repository names one).
Install it with the Emscripten project's emsdk, checked out at that release's tag, as the
workflow (`.github/workflows/build.yml`) does. From the repository root:

    version=$(cat web/emsdk-version)
    git clone --branch "$version" https://github.com/emscripten-core/emsdk.git ../emsdk
    ../emsdk/emsdk install "$version"
    ../emsdk/emsdk activate "$version"
    source ../emsdk/emsdk_env.sh     # Windows PowerShell: ..\emsdk\emsdk_env.ps1

The environment script has to run in every new shell. On Windows, put MSYS2's `mingw64\bin`
first on the PATH before you run it (see AGENTS.md). The launches have been run with Node
20.19.5 and with emsdk's own Node, 24.19.0 (`$EMSDK_NODE`).

## Build

    emcmake cmake -S . -B build_wasm -G Ninja -DCMAKE_BUILD_TYPE=Release -DNANOSM_WERROR=ON
    cmake --build build_wasm

The build makes `build_wasm/nanosm_wasm.mjs` (an ES module whose default export is the
module factory) and `build_wasm/nanosm_wasm.wasm` beside it, plus the test binaries
(`nanosm_tests.js`, `nanosm_tests_nosan.js`, `nanosm_capi_tests.js`). Each test binary
runs under Node and reads the repository's files from the working directory:

    node build_wasm/nanosm_tests.js

`qtxc`, `qtxas` and `nanosm_run` are not built for WebAssembly, and ctest has no Python
launches there.

## Run a launch

From the repository root:

    node web/launch/vadd.launch.mjs
    node web/launch/pipeline_tma.launch.mjs --trace pipeline_tma.json
    node web/launch/matmul.launch.mjs
    node web/launch/fa32.launch.mjs --case rising --trace fa32.perfetto.json
    node web/launch/fa32_loop.launch.mjs

Each one is the twin of a Python launch (`kernels/vadd.launch.py`,
`kernels/pipeline_tma.launch.py`, `docs/examples/tensor-core/matmul.launch.py`,
`kernels/fa32.launch.py`, `kernels/fa32_loop.launch.py`). It checks the same answers and
prints what that launch prints;
`fa32.launch.mjs` runs both of the Python launch's cases unless `--case` names one, and
computes the same reference in JavaScript, bit for bit (its `exp` is correctly rounded, as
Python's `math.exp` is on those arguments and `Math.exp` is not; the kernel's 2^x and 1/x
are the machine's own, `nanosm.ex2` and `nanosm.rcp`, in both languages). `fa32_loop.launch.mjs`
takes the Python launch's `--blocks N` (default 16, 1,024 keys), `--case rising|stable|both`
(default rising) and `--trace PATH`, and imports its reference's pieces from
`web/launch/fa32.mjs`. `NANOSM_WASM`
names another `nanosm_wasm.mjs`; the default is the one in `build_wasm/`.

The playground's tutorial (below) has a check of its own, with no Python twin:

    node web/tutorial/check.mjs

For each step it applies a known good edit to the kernel as the steps before left it, runs
it, and requires that the step's check holds after the edit and did not hold before it,
one line a step.

## web/nanosm.mjs

It has no dependencies and no file access: callers pass text and bytes in, and write
files themselves. First call `await load(url)` with the URL of `nanosm_wasm.mjs` (a
`file:` URL under Node). Then:

- `Launch({kernel, profile, name, warps, args, blockAddress})`: `kernel` is the qtx and
  `profile` the profile's JSON, each as text or bytes. `name` labels qtxc's warnings.
  `args` is given by name or in signature order: a number for `ptr`, `u32` and `f32`,
  and the bytes from `tmaDesc` for `desc`. A launch has `.gmem` (a `SparseMemory`:
  `write`, `u32`, `f32`), `.testShmem` (the same, written into shared memory before the
  first cycle, a test's look inside), `.signature`, `.warps`, `.copiedBytes`, `.warnings`,
  `.symbol(name)` (an address or constant of the kernel's, `"NAME[i]"` for an element, as
  launch.py's `symbol`) and `.run({trace, traceDebug, maxTraceEvents, cycleLimit})`, which
  returns a `Result`.
- `Result`: `.cycle`, `.summary`, `.traceJson` (when the run had `trace: true`),
  `.gmem(address, size)`, `.shmem(address, size)`, `.gmemF32(address, count)`, `.close()`.
- `tmaDesc({base, dimensions, tile, elementBytes, strides, rowDimension, layout,
  transposed})` and `launchCopyCounters(expected, copiedBytes, {blockAddress})`, as in
  `nanosm/launch.py`. `float16Bits(value)` gives the fp16 bits of a number, as Python's
  struct format `e` does (round to nearest even; it refuses a number too large for fp16).
- `ex2(x)`, `rcp(x)`, `lg2(x)`, `rsqrt(x)`: the special-function unit's four functions as
  the machine computes them (`docs/machine.md`), on a single-precision value, as
  `nanosm.ex2` and the others in Python. For a reference that follows a kernel bit for bit.
- The C API underneath: `Session` (`fromQtx`, `fromImage`, `run`, `cycle`, `summary`,
  `traceJson`, `launchImage`, `readGmem`, `readShmem`, `close`), `kernelInfo`,
  `qtxAsm(profile, kernel)` (the scheduled assembly qtxc writes), `encodeTmaDescriptor`
  and `lastError`, plus the constants `OK`, `INVALID_HANDLE`,
  `SIZE_ERROR`, `TRACE_TIMELINE` and `TRACE_DEBUG`.

Every error throws an `Error` carrying the C API's message, which is the same text Python
raises.

## The site

`web/site/` is the landing page as plain files: `index.html`, `style.css`, the two faces
in `fonts/` (each with its licence beside it) and the figure's four pictures in `img/`,
and the playground in `playground/` (below). The landing page's only script is the few lines every page carries after its theme
key: the key starts on the visitor's last choice (kept in the browser's storage), or
on the device's theme the first time. Every address
in the site is relative, so it works at a server's root and under a sub-path alike. To look at it, from the repository root:

    python -m http.server --directory web/site --bind 127.0.0.1 8000

and open http://127.0.0.1:8000/.

The figure under the blurb, headed `fa32.qtx`, is a recording of the real run of
`kernels/fa32.qtx` (case rising) at the shipped profile. Its lanes are the run's trace,
compressed to the figure's width; its boxes light as their lanes do, slowed down so that no
box changes more than three times a second. It is recorded when the site is built, not
committed: `web/site/index.html` and `style.css` hold only a placeholder between the
figure's marker comments (empty lanes, the boxes unlit), and `web/record-figure.mjs` writes
the lanes and the boxes' keyframes between the markers of a built copy. From the repository
root:

    node web/record-figure.mjs --site _site   # record the figure into _site/index.html and _site/style.css
    node web/record-figure.mjs --check        # fail if web/site holds more than the placeholder, or the run fails

`NANOSM_WASM` names another `nanosm_wasm.mjs`, as for the launches.

It is a GitHub Pages project page at https://duck2.github.io/nanosm/, deployed by the
`pages` job of the workflow on a push to master that passes the other jobs.

### The docs

`design.md` and the six files in `docs/` are pages of the site too, built by pandoc
(3.1.3, the version Ubuntu 24.04 installs from apt) from three files:

- `web/docs-template.html`: the page. The landing page's top bar, then a pane with the
  list of the pages and the page's contents, and the text. The list is written by hand.
- `web/site/docs.css`: what reading needs on top of `style.css` (the measure, headings,
  code, tables, footnotes, the pane and the phone's layout).
- `web/docs-filter.lua`: the list of the pages with their titles; links between them
  are pointed at the built pages, a link to `README.md` at the repository's front page
  on GitHub, and a link to any other file of the repository at that file on GitHub; a
  page or `README.md` named as code in the text (`` `docs/qtx.md` ``) becomes a link
  too; HTML comments are dropped; `design.md` stops at its heading "ignore below
  this!!! old content".

A page is named after its source: `docs/qtx.md` is `docs/qtx.html`, `design.md` is
`docs/design.html` (the filter takes `design.md` from the root or from `docs/`; if it
moves into `docs/`, drop the word `design.md` from the loop below). The markdown is read as GitHub reads it (`-f gfm`), so an anchor
that works on GitHub works on the site. The output goes to `_site/`, which is not
committed: `web/site` copied, and the pages in `_site/docs/`. From the repository root,
in a POSIX shell (WSL on Windows):

    mkdir -p _site/docs _site/playground/licenses
    cp -r web/site/. _site/
    node web/record-figure.mjs --site _site
    cp web/nanosm.mjs web/launch/vadd.mjs web/launch/pipeline_tma.mjs web/launch/matmul.mjs \
      web/launch/fa32.mjs web/launch/fa32_loop.mjs build_wasm/nanosm_wasm.mjs build_wasm/nanosm_wasm.wasm profiles/nanosm-v0.json \
      kernels/vadd.qtx kernels/pipeline_tma.qtx docs/examples/tensor-core/matmul.qtx kernels/fa32.qtx kernels/fa32_loop.qtx \
      web/tutorial/qtx.qtx web/tutorial/qtx.mjs web/tutorial/qtx.steps.mjs web/tutorial/qtx.txt \
      _site/playground/
    cp LICENSE _site/playground/licenses/nanosm-LICENSE.txt
    cp third_party/nlohmann/LICENSE.MIT _site/playground/licenses/nlohmann-json-LICENSE.txt
    cp third_party/tcgen05-LICENSE _site/playground/licenses/tcgen05-LICENSE.txt
    for src in design.md docs/*.md; do
      pandoc "$src" -f gfm --toc --no-highlight --template web/docs-template.html \
        --lua-filter web/docs-filter.lua -o "_site/docs/$(basename "$src" .md).html"
    done
    python -m http.server --directory _site --bind 127.0.0.1 8000

and open http://127.0.0.1:8000/docs/design.html. The publish job runs the same lines, then
moves everything in `_site/playground/` but `index.html` and `licenses/` into a directory
named after the commit and points `index.html`'s `playground.css` and `main.mjs` into it:
GitHub Pages lets a browser keep a file for ten minutes, so without it a visitor could get a
new page with an old script, or the other way round. The page's scripts load every file
relative to themselves, so they work in either layout. It also writes `sitemap.xml`, which
lists the landing page, the playground and every doc page, and every page names its own
address in a canonical link. The
`node` and `cp` lines need the Release build of `build_wasm` (above). Serve it from WSL, not from
Windows' Python: that one takes `.mjs` to be `text/plain` (from the registry), and a
browser does not run a module sent as that, so the playground stays empty.

To add a page: put the markdown in `docs/`, add a row with its title to the list at
the top of `web/docs-filter.lua` (the build stops with an error naming any `docs/*.md`
that is not in it), and add its entry to the list in `web/docs-template.html`.

### The playground

A tutorial's texts are a plain text file, one a tutorial (`web/tutorial/qtx.txt`): steps
separated by a line of `---`; in a step the first line is its title and the rest is
paragraphs separated by blank lines; `backticks` mark code. Nothing else is markup.

`web/site/playground/` is a page where a visitor edits a kernel and its launch, runs them
and sees the cycles, the scheduled assembly and a timeline from the run's trace. Six
problems so far, in two groups of the list. Tutorials: "1. QTX". Sandbox: the five kernels
with a JavaScript launch: vector add, the TMA pipeline, the tensor core matmul (Small
matmul), FlashAttention (`kernels/fa32.qtx`) and FlashAttention over 16 blocks of 64 keys
(`kernels/fa32_loop.qtx`). The left pane opens on its Problems tab, and the page runs its
problem's kernel as soon as it opens. Picking a problem loads its kernel, launch and
description and runs them as they stand; a tutorial waits for Run instead, and brings its
Description (its steps) forward in the left pane. A visitor's edits to each problem are kept
while the page stays open. The address names the problem: `playground/#qtx`,
`#vector-add`, `#tma-pipeline`, `#small-matmul`, `#flash-attention`,
`#flash-attention-1024` (no name, or one it does not know: Small matmul); picking one
writes its name there without a new history entry.

A tutorial has steps. Its Description shows the steps done, each ticked, and the current
one under them. Every Run that finishes is checked against the current step; the check's
row joins the Result tab's checks, and when it holds the step is ticked and the next one
shown, and when it does not the Result tab says why. With every step done the problem's
name in the list is ticked. The count done and the tutorial's kernel.qtx as the visitor
left it (kept on every Run, when another problem is picked and when the page goes away)
are kept in the browser's localStorage (the page works without it), so that after a reload
the ticks and the kernel still agree. "Start over" sets the count to none and puts the
kernel back as it started, and keeps neither.
Tutorial 1 is in `web/tutorial/`: its kernel `qtx.qtx`, its launch `qtx.mjs` (the contract
below, and it also returns `outputs`, the sixteen words it read back), its steps' checks
`qtx.steps.mjs` (each a function of what the run produced; with each, the known good edit
that `check.mjs` applies) and its texts `qtx.txt`. The checks are not in launch.js, which
the visitor edits.

Plain ES modules, no framework and no build step:

- `index.html` and `playground.css` (on top of `../style.css`).
- `main.mjs`: the page; `editor.mjs`: the two editors; `asm.mjs`: kernel.asm;
  `steps.mjs`: a tutorial's texts read and drawn;
  `timeline.mjs`: the timeline; `trace.mjs`: the trace cut down to the timeline's rows;
  `panes.mjs`: the dividers a visitor drags (the sizes are kept in the browser's
  localStorage, and the page works without it).
- `worker.mjs`: the machine, in a module worker (Stop ends it and starts another). As soon
  as a run returns, it cuts the trace to the timeline's rows and sends only those, and the
  page draws them while the launch goes on to its checks (Run still reads Stop). It keeps
  the run's whole trace and hands it to the page only for "View in Perfetto".
- `vendor/codemirror.mjs`: CodeMirror 6 as one file, with `codemirror-LICENSE.txt`.

The `cp` line above puts beside them what the page loads at run time: `nanosm.mjs`, the
WebAssembly module, the profile, and each problem's kernel and launch module
(`kernels/vadd.qtx` and `web/launch/vadd.mjs`, `kernels/pipeline_tma.qtx` and
`web/launch/pipeline_tma.mjs`, `docs/examples/tensor-core/matmul.qtx` and
`web/launch/matmul.mjs`, `kernels/fa32.qtx` and `web/launch/fa32.mjs`,
`kernels/fa32_loop.qtx` and `web/launch/fa32_loop.mjs`), and the
tutorial's four files. The page loads
nothing from another origin; "View in Perfetto"
opens https://ui.perfetto.dev and hands it the trace.

A launch script is a module whose default export gets the nanosm module, the kernel's
text and options (`profile`, `trace`, ...); it sets up memory, runs, checks the answer
and returns `{passed, checks, launch, result}`. Each problem has one, shared by the page
and Node: the playground shows it as launch.js and runs it in the worker, and the Node
launch runs it (`web/launch/vadd.mjs` under `vadd.launch.mjs`, `pipeline_tma.mjs` under
`pipeline_tma.launch.mjs`, `matmul.mjs` under `matmul.launch.mjs`, `fa32.mjs` under
`fa32.launch.mjs`, `fa32_loop.mjs` under `fa32_loop.launch.mjs`). A launch script may
import another of the page's modules by a relative name, as `fa32_loop.mjs` imports
`./fa32.mjs`: the worker reads that name from the playground's directory (so in the page
it is the shipped `fa32.mjs`, not the visitor's edits to Flash attention's launch.js). The
vector add launch names no warp count unless its caller does:
`kernels/vadd.qtx` has no `.warps` line, so the page puts `.warps 1` at the top of the
kernel it starts from, under a comment line that tells the visitor to change it, and
`vadd.launch.mjs` passes four (`--warps`). The other four kernels declare their own
(`.warps 2`, `.warps 1`, `.warps 6`, `.warps 6`). The FlashAttention launch runs one case per call
(`testCase`, default `"rising"`): the page runs that one, the case whose second key block
corrects every row's output; `fa32.launch.mjs` runs both. `fa32_loop.mjs` also takes
`blocks` (default its `BLOCKS`, 16) and runs the reference after the run, so that the
page's timeline is not held up by it.
The worker reads the cycles, counters, trace and register count from the run itself, not
from what the script returns, and the bus ceiling and the kernel's barriers (to name the
barrier a wait is on) from that run's `Launch`. It closes every `Result` the script made,
whether the script returned or threw.

`vendor/codemirror.mjs` was bundled from `web/codemirror-entry.mjs` with esbuild 0.28.2,
from @codemirror/state 6.7.6, view 6.44.2, language 6.13.1, commands 6.11.2 and
legacy-modes 6.5.5, and @lezer/highlight 1.2.5 (with what they pull in: the licence
file lists each package and version). From the repository root, in a POSIX shell:

    npm install --no-save --prefix /tmp/cm @codemirror/state@6.7.6 @codemirror/view@6.44.2 \
      @codemirror/language@6.13.1 @codemirror/commands@6.11.2 @codemirror/legacy-modes@6.5.5 \
      @lezer/highlight@1.2.5 esbuild@0.28.2
    NODE_PATH=/tmp/cm/node_modules /tmp/cm/node_modules/.bin/esbuild web/codemirror-entry.mjs \
      --bundle --format=esm --minify --legal-comments=none --outfile=web/site/playground/vendor/codemirror.mjs
