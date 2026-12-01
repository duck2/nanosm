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

Each one is the twin of a Python launch (`kernels/vadd.launch.py`,
`kernels/pipeline_tma.launch.py`, `docs/examples/tensor-core/matmul.launch.py`). It checks
the same answers and prints what that launch prints. `NANOSM_WASM` names another
`nanosm_wasm.mjs`; the default is the one in `build_wasm/`.

## web/nanosm.mjs

It has no dependencies and no file access: callers pass text and bytes in, and write
files themselves. First call `await load(url)` with the URL of `nanosm_wasm.mjs` (a
`file:` URL under Node). Then:

- `Launch({kernel, profile, name, warps, args, blockAddress})`: `kernel` is the qtx and
  `profile` the profile's JSON, each as text or bytes. `name` labels qtxc's warnings.
  `args` is given by name or in signature order: a number for `ptr`, `u32` and `f32`,
  and the bytes from `tmaDesc` for `desc`. A launch has `.gmem` (a `SparseMemory`:
  `write`, `u32`, `f32`), `.signature`, `.warps`, `.copiedBytes`, `.warnings` and
  `.run({trace, traceDebug, maxTraceEvents, cycleLimit})`, which returns a `Result`.
- `Result`: `.cycle`, `.summary`, `.traceJson` (when the run had `trace: true`),
  `.gmem(address, size)`, `.shmem(address, size)`, `.gmemF32(address, count)`, `.close()`.
- `tmaDesc({base, dimensions, tile, elementBytes, strides, rowDimension, layout,
  transposed})` and `launchCopyCounters(expected, copiedBytes, {blockAddress})`, as in
  `nanosm/launch.py`. `float16Bits(value)` gives the fp16 bits of a number, as Python's
  struct format `e` does (round to nearest even; it refuses a number too large for fp16).
- The C API underneath: `Session` (`fromQtx`, `fromImage`, `run`, `cycle`, `summary`,
  `traceJson`, `launchImage`, `readGmem`, `readShmem`, `close`), `kernelInfo`,
  `encodeTmaDescriptor` and `lastError`, plus the constants `OK`, `INVALID_HANDLE`,
  `SIZE_ERROR`, `TRACE_TIMELINE` and `TRACE_DEBUG`.

Every error throws an `Error` carrying the C API's message, which is the same text Python
raises.

## The site

`web/site/` is the landing page as plain files: `index.html`, `style.css`, the two faces
in `fonts/` (each with its licence beside it) and the figure's four pictures in `img/`.
There is no build step and no script. Every address in it is relative, so it works at a
server's root and under a sub-path alike. To look at it, from the repository root:

    python -m http.server --directory web/site --bind 127.0.0.1 8000

and open http://127.0.0.1:8000/.

It is not published yet. When it is, it will be a GitHub Pages project page at
https://duck2.github.io/nanosm/, deployed by a job of the workflow on a push to master.
