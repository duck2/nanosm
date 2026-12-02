# For agents working in this repository

nanosm is a cycle-accurate simulator of one GPU streaming multiprocessor, with a small
language (qtx) for its kernels. The kernels are meant to be written by models and read by
people.

- `README.md` and `design.md` are written by the human. Do not edit them.
- To write or change a kernel, read `docs/qtx.md`, then the kernel in `kernels/` nearest to
  what you need. A kernel is `NAME.qtx` with `NAME.launch.py` beside it.
- To change the machine, read `design.md` and `docs/machine.md`, then the unit's file in
  `src/machine/` (each opens with a description; the list is at the top of
  `src/machine/machine.cpp`).

## Build and run

    cmake -S . -B build -G Ninja -DNANOSM_WERROR=ON     # configure (once)
    cmake --build build                                 # build
    ctest --test-dir build -j 16 --output-on-failure    # every test (-LE slow: the fast ones)
    python -B -m nanosm kernels/vadd.launch.py          # run one kernel and check its answer

The same with `-B build_nosan -DNANOSM_SANITIZER=OFF` has the sanitizer compiled out. Build
and test both before a change to `src/` is done. A change to a kernel needs only its launch
script to pass. It builds with GCC and with Clang (`-B build_clang
-DCMAKE_CXX_COMPILER=clang++`), and the two must give the same cycles.

Not Clang 18: it compiles this code wrongly without a message. A struct or class template
with default member initializers that is nested in `Machine` and used by one of
`Machine`'s own members can be marked invalid silently, and every statement that touches
the member is dropped, with no error under `-Wall -Wextra -Werror`. GCC 13 to 16 and
Clang 23 are fine. The structs concerned are defined outside `Machine` (the comment above
the class), but that is not a guarantee; the workflow builds with GCC and with Emscripten
only.

The WebAssembly build and its JavaScript launches: `docs/web.md`.

On Windows the compiler's own directory (MSYS2's `mingw64\bin`) has to come before any other
directory on the PATH that carries a `libstdc++-6.dll`, Git's `mingw64\bin` for one; otherwise
the compiler and everything it builds exit at once without a message.

## Rules

- In the simulator, state that takes the clock edge is a register, a group of registers, a
  pipeline, a FIFO, a memory or a black box. Never keep it in a standard-library container.
- Say plainly when you add a black box (a unit modelled opaquely) or change what one takes
  in, gives out or how long it takes.
- Comments describe the machine as it is, not how it got there.
- A kernel whose cycle count moved is a finding: say which and why.
- If the language or the machine gets in your way, or a design looks wrong, say so in your
  report. That is wanted.
