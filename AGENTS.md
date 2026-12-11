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

Clang 18 is broken and it silently miscompiles the code. Safe to ignore as we don't use it.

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
- A test's comment says what the test covers in three lines or fewer. It quotes no numbers
  the code already holds and does not explain the machine: that goes in `docs/`.
- Kernel cycle counts may move after machine edits. That's ok. Just mention when it happens.
- If the language or the machine gets in your way, or a design looks wrong, say so in your
  report. That is wanted.
