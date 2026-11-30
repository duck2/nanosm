# Writing a kernel in qtx

*Written by models from the code, and checked against it by other models. The pages a person wrote are `README.md` and `design.md`.*

## Running

A kernel `K.qtx` has a launch script `K.launch.py` beside it that gives the inputs, runs
the machine, checks the answer and prints the cycle count and where the cycles went. Add
`--trace out.json` for a timeline to open in https://ui.perfetto.dev.
`build/qtxc profiles/nanosm-v0.json K.qtx K.asm` compiles without running and writes the
scheduled assembly, which shows what the compiler decided for every instruction.

## The language

A kernel is one `.qtx` file: every warp starts at its first instruction and runs until
`halt` or the end of the file. You write instructions on named registers; the compiler, qtxc, numbers the
registers, makes each instruction wait for what it depends on, and places the memory you
declare. Limits are the profile's; qtxc refuses what does not fit and names the line. The
instruction set is `src/isa.hpp`.

```
; OUT[i] = 3 * IN[i] + 1, one unsigned word per lane of every warp.
.param ptr IN
.param ptr OUT

        usread %warp, WARP_ID
        ushli  %warp, %warp, 6          ; 64 bytes per warp: 16 lanes of 4 bytes
        ur2r   %offset, %warp           ; a uniform value into every lane
        sread  %lane, LANE_ID
        shli   %lane, %lane, 2          ; 4 bytes per lane
        add    %offset, %offset, %lane
        ld.param.u32 %in, [IN]
        ld.param.u32 %out, [OUT]
        add    %in, %in, %offset
        add    %out, %out, %offset
        ldg    %n, [%in]
        shli   %twice, %n, 1
        add    %n, %n, %twice
        addi   %n, %n, 1
        stg    [%out], %n
```

```python
import struct
from pathlib import Path
from nanosm import Launch

HERE = Path(__file__).resolve().parent
IN, OUT, WARPS = 0, 4096, 2
values = list(range(1, 16 * WARPS + 1))

launch = Launch(kernel=HERE / "triple.qtx", profile=HERE.parent / "profiles" / "nanosm-v0.json",
                warps=WARPS, args={"IN": IN, "OUT": OUT})
launch.gmem.u32(IN, values)
with launch.run() as result:
    got = list(struct.unpack(f"<{len(values)}I", result.gmem(OUT, 4 * len(values))))
    assert got == [3 * v + 1 for v in values], got
    print(f"ok in {result.cycle} cycles")
    print(result.summary, end="")
```

## Launch

A kernel declares what a launch must give it, beside its code:

```
.warps 2                     ; optional: written for exactly two warps
.param ptr  OUT              ; the signature, in order: ptr, u32, f32, or desc (a TMA descriptor)
.param u32  COUNT
.mbar  FULL[2], expect 1     ; two barriers, each completing after one arrival
.data  TABLE, f32 0.5, 0.25  ; constant words (f32 or u32)
```

- The host passes one argument per `.param` and writes global memory. It never touches
  shared memory or registers.
- These lines reach shared memory by a copy that runs while the kernel has already started,
  in the order written. An instruction that names one waits for it, unless every path to it
  has named that line before (then it has landed); code that names none runs meanwhile.
- `ld.param.u32 %x, [COUNT]` (or `.f32`) reads a parameter into every lane. Of a `ptr` it
  reads the low word: a global address is one 32-bit register.
- A name is its address in shared memory: `umov %m, FULL[1]`.
- One float constant needs no `.data`: `mov %x, 0.5` in every lane, `umov %u, 0.5` in a
  uniform register.
- The Python side is `nanosm/launch.py`: `Launch(...)`, `launch.gmem`, `launch.run(...)`,
  `result.gmem(...)`, `result.cycle`, `result.summary`. A launch prints qtxc's warnings itself.
- Float results are the implementation's (rounding and denormals are not specified), so a
  check compares with a tolerance.

## Registers

| | written | holds |
|---|---|---|
| vector | `%x` | 32 bits in each lane |
| uniform | `%x` | one 32-bit value for the warp |
| predicate | `p0`, `p1`, ... or `%name` | one bit per lane |

(`%p0` .. `%p6` are the predicates themselves, so a register cannot have those names.)

- A name is defined at its first write, and qtxc gives it a number. Registers do not start
  at zero: a read that no path from the kernel's start reaches with the name written is an
  error naming the line, either "never written" (a misspelling, most often: qtxc suggests a
  near name) or "before anything writes it" (the read comes before the name's only writes).
  A read that some paths reach unwritten is not refused; what it reads there is undefined.
  A write under `@p` counts as a write. The instruction decides a name's
  kind: `add` takes vector registers, `uadd` uniform ones. `ur2r %vec, %uni` copies a
  uniform value into every lane; `r2ur %uni, %vec` takes lane 0.
- One source of a per-lane ALU or FPU instruction may be a uniform register: the second
  (`fadd %d, %x, %u`, `setp.lt.u32 p0, %x, %u`), or either multiplicand of `fma`. A name is
  uniform when the rest of the kernel makes it so. Of `add and or xor fmul fmax fmin` a
  uniform first source is swapped into the second; any other uniform first source, or an
  addend, needs `ur2r` first. The uniform source takes no bank.
- Every warp has its own registers. Warps share only memory and barriers.
- The vector file is banked and an instruction's distinct sources must sit in different banks.
  qtxc arranges that; where it cannot, it inserts a copy and warns with the line. (An `sts`'s
  or a `stg`'s address and data may share a bank: they are read one after the other, a cycle
  later.)
- Some instructions take eight neighbouring registers and name the first. Declare the
  group: `.reg %a<8>` gives `%a0`..`%a7`; `.ureg %c<2>` is a uniform group.
- `sread %x, LANE_ID` or `THREAD_ID`; `usread %u, WARP_ID` or `N_WARPS`.

## Masks

`@p0` or `@!p0` before a per-lane instruction writes only the lanes where the predicate is
set (clear): `@p0 add %x, %x, %y`. It costs what the unmasked instruction costs. Uniform
instructions, barriers, the TMA and the tensor core refuse a mask.

## Memory

Shared memory (bytes) and tensor memory (words, the tensor core's accumulators) belong to
the kernel. Declare what you use and qtxc places it:

```
.shmem STAGE[2], bytes=64                  ; two plain buffers: STAGE[0], STAGE[1]
.shmem QBUF[2],  rows=32, cols=64, elem=2  ; two tiles: rows x cols elements of elem bytes
.tmem  S[2],     rows=32, cols=64          ; two accumulators
        lds   %x, [%byte + STAGE[1]]
        umov  %q, QBUF[0]
```

`NAME` is an address and `NAME[i]` an element's. `NAME.bytes`, `NAME.stride`,
`NAME.row_bytes` (tensor memory: `.words`, `.row_words`) are constants. `align=` replaces
the default alignment; `over=A, B` lays an object on others on purpose; nothing else
overlaps. An object is bookkeeping: the machine sees only addresses, and who may touch a
buffer when is the kernel's argument, made with barriers.

Wherever a constant goes it may be an expression (`+ - * / << >>`, parentheses,
`log2(x)`), and `.equ NAME, expression` names one.

## Instructions

`d` is the destination; `b|imm` a register or a constant, `b|f` a register or a float
literal (`0.0`, `-1.5e3`). In the per-lane integer, float and compare rows, the second
source (for `fma`, either multiplicand) may be a uniform register.

| what | instructions |
|---|---|
| integers, per lane | `mov d, a\|imm`; `add sub and or xor shl shr d, a, b\|imm`; `addi andi ori xori shli shri d, a, imm`; `not d, a`; `mul24.u32 d, a, b`. `sub` wraps. Shifts are logical. `mul24.u32` multiplies the low 24 bits of `a` and `b`, unsigned, and returns the low 32 bits of the 48-bit product (it runs on the float multiplier, at the FPU's latency). There is no divide. |
| floats, per lane | `fadd fsub fmul fmax fmin d, a, b\|f`; `fma d, a, b\|f, c` (a x b + c); `fneg fabs d, a`; `ex2 d, a` (2^a); `rcp d, a`; `cvt.pack.f16x2 d, lo, hi\|f`. `fmax` and `fmin` with one NaN return the other operand. |
| compare, per lane | `setp.{eq,ne,lt,le,gt,ge}.{u32,s32} p, a, b\|imm`; `setp.{eq,ne,lt,le,gt,ge}.f32 p, a, b\|f` (on the FPU: its predicate comes later than an integer compare's). A NaN makes every float compare false except `ne`, which it makes true; -0 equals +0. |
| uniform | `umov d, a\|imm`; `uadd usub ushl ushr uand uor uxor d, a, b\|imm`; `uaddi ushli ushri uandi uori uxori d, a, imm`; `usetp.{...}.{u32,s32} p, a, b\|imm` |
| branch | `bra.uni L`; `@p bra.uni L` (every lane must agree); `halt` (the end of the file is one too) |
| per-lane branch | `@p bra L`: each lane takes it or not ("Per-lane branches" below). `ssy L` and `sync`, the stack operations under it, are qtxc's to write; a kernel may write them itself instead (`kernels/diverge.qtx`). |
| shared memory | `lds d, [a + imm]`; `sts [a + imm], s`; `lds.uni d, [u + imm]`; `atom.{add,and,xor,exch}.uni d, [u + imm], u2`; `fence.sh` |
| global memory | `ldg d, [a + imm]`; `stg [a + imm], s` (a word per lane); `ldg.v8 d0, [a + imm]`; `stg.v8 [a + imm], s0` (a sector of eight words per lane); `ldg.uni d, [u + imm]`. The `imm` of `lds`, `sts`, `ldg`, `stg`, `ldg.v8`, `stg.v8` is signed 19-bit (-262144 .. 262143). |
| barriers | `mbar.init [u], count`; `mbar.arrive [u]`; `mbar.arrive.expect_tx [u], bytes`; `mbar.try_wait p, [u], parity`; `mbar.test_wait p, [u], parity` |
| TMA | `tma.load.Nd [buffer], [DESC, coord0], [barrier]`; `tma.store.Nd [DESC, coord0], [buffer], [barrier]` |
| tensor core | `mma.async.SHAPE [acc], [a, spacing], [b, spacing]`; `mma.async.init.SHAPE`; `mma.commit [barrier]`; `acc.ld`, `acc.st`, `acc.ld.v8`, `acc.st.v8` |
| other | `ld.param.u32 d, [NAME]`, `ld.param.f32`; `wait` |

Small print that the table leaves out:

- Comments are `;` or `//` to the end of the line, and `/* ... */`.
- An immediate of `mov`, `addi` and the other `...i` forms is signed 22-bit (-2097152 ..
  2097151).
- A constant as the second source of `add sub and or xor shl shr` (or their uniform twins)
  is the `...i` form; `sub d, a, 5` is `addi d, a, -5`. Of `add and or xor` (`uadd uand uor
  uxor`) it may be the first source too. It is read as a 32-bit word: `and %y, %x,
  0xFFFFFF00` is `andi %y, %x, -256`.
- A constant shift count is 0 .. 31, or refused; a count in a register uses its low five
  bits.
- A constant the immediate cannot hold (`mov %x, 0x3F800000`, `mov %x, 1.5`, `add %y, %x,
  0x12345678`) and a float literal (`fmax %y, %x, 0.0`) cost an instruction and a uniform
  register: qtxc writes a `umov` of it just before, marked in the assembly, and the
  instruction reads that register (`mov` becomes `ur2r`; a mask stays on it).
- The `umov` runs, and is waited for, every time: in a loop, a `umov` of your own before
  the loop, read inside it, pays once.
- A float literal or a uniform register written first in `fmul fmax fmin` is swapped into
  the second source (the result is the same bits, NaNs included); `fadd`, `fsub` and
  `setp.f32` take one only as the second source.
- `not d, a` is `xori d, a, -1`; `fneg d, a` and `fabs d, a` flip and clear the sign bit
  (`xor` and `and` with a constant), a NaN's included.
- The offset of an `atom.*.uni` is signed 14-bit (-8192 .. 8191).
- In `fma d, a, b, c` either multiplicand may be uniform or a float literal; the addend
  `c` may not.
- No uniform instruction takes `@p` (a conditional `bra.uni` is the exception: its
  predicate is the condition). Where a per-lane branch has split the lanes and only some
  are active, uniform arithmetic (`umov`, `uadd`, `usetp`, ...) still runs: it happens once
  in every arm that issues it, and `usetp` writes its predicate in the active lanes only.
  What cannot run there is anything that acts for the whole warp or reads lane 0: `r2ur`,
  `bra.uni`, `lds.uni` / `ldg.uni` (so `ld.param` too), the atomics, the barrier
  instructions, the TMA and the tensor core (`acc.ld` and `acc.st` included). qtxc
  refuses it with the line; in a kernel that writes its own `ssy` / `sync` it is a
  sanitizer `PANIC`. A per-lane instruction with a uniform source is fine.
- `.reg %x<8>` names `%x0` .. `%x7` by appending the digit, so `.reg %s0<8>` gives `%s00`
  .. `%s07`; write `.reg %s0_<8>` for `%s0_0`.
- A write under `@p` keeps the register's old value wanted once the name has been written:
  the lanes it skips still hold it, so no other name may take that register meanwhile. Before
  the name's first write there is no old value, and the register is free for other names
  (the skipped lanes then hold whatever is there). Any other write replaces the value
  in the lanes it writes, also inside an `ssy` .. `sync` arm, where the lanes that are off
  keep theirs untouched; so a register is free again once its name is dead, divergent code
  or not. (qtxc shares a register between names only when the kernel would not fit
  otherwise; with `.warps`, it tries sharing before refusing the warp count.)

## Per-lane branches

`@p bra L` is a branch each lane takes or not. Write it the way the code reads; qtxc adds
the `ssy` and `sync` that run one group of lanes, then the other, then bring them back
together (the assembly shows them, marked `; qtxc:`). Four shapes, which may sit inside
one another:

```
@p0     bra SKIP            ; an if: lanes where p0 is set skip the arm
        ...
SKIP:

@p0     bra ELSE            ; an if / else
        ...                 ;   lanes where p0 is clear
        bra JOIN
ELSE:   ...                 ;   lanes where p0 is set
JOIN:

LOOP:   ...                 ; a loop lanes leave one by one, tested at the bottom
@p0     bra LOOP

LOOP:   ...                 ; or with a way out at the top or in the middle
@p0     bra DONE
        ...
        bra LOOP
DONE:
```

- A loop may have several ways out and a test at the bottom as well, if they all leave to
  the same place. It has one way in.
- The arm that runs into the join (an if's arm, the second arm of an if / else) may also
  branch to it, from its end or its middle: `bra JOIN`, or `@q bra JOIN` for some of its
  lanes. The first arm of an if / else leaves only by its closing `bra JOIN`.
- Anything else is refused with the line: a branch into the middle of an arm, a branch out
  of two of these at once, ways out of one loop that go to different places. The stack
  can be written by hand for such a kernel (`ssy`, `sync`: `kernels/diverge.qtx`); a
  kernel that writes either is left exactly as written.
- The divergence stack is `core.divergence_stack_entries` deep (8 in `nanosm-v0`). An
  if holds two entries while its first arm runs; a loop holds one, and a second for a
  moment as lanes leave. qtxc adds them up and refuses a kernel that nests too deep.
- Where the lanes may be split (an arm; the whole of a loop that lanes leave one by one)
  there can be no `halt` and no instruction that needs every lane (the list above): each is
  a compile error with the line.
- A split is not free: switching to the other lanes is a redirect, as a taken branch is.
  For an arm of two or three instructions, `@p` on the instructions is cheaper. Loads and
  stores stay in flight through a `sync` qtxc placed, as through a branch; a `sync` the
  kernel wrote itself waits for all of the warp's.

## Barriers and the engines

Warps signal each other, and the TMA and the tensor core signal warps, through barriers. A
barrier's phase completes when its expected arrivals have happened and its outstanding
bytes are zero; it then flips to the next phase.

```
        mbar.arrive.expect_tx [%full], A_TILE[0].bytes   ; one arrival, and a tile still to come
        tma.load.1d [%buf], [ADESC, %tile], [%full]      ; the TMA takes the bytes off when done
        ...
WAIT:   mbar.try_wait p3, [%full], %parity               ; sleeps; can give up with p3 clear
@!p3    bra.uni WAIT
        uxori %parity, %parity, 1                        ; the parity is the kernel's to keep
```

A TMA descriptor (`.param desc D`, built in the launch script with `tma_desc(...)`,
`src/tma_descriptor.hpp`) says what a tensor is and how big a tile is; the instruction
says which tile, where in shared memory and which barrier to tell. `mma.commit [%m]` is
one arrival made by the tensor core when the matmuls queued before it are done. `wait`
holds a warp until its own loads and stores have finished; it does not wait for a TMA copy
or a matmul's results. `kernels/pipeline_tma.qtx` and `kernels/fa32.qtx` are the patterns
whole.

## Good to know before the first kernel

- **A scalar `ldg` or `stg` moves a whole sector for each lane's word.** Nothing merges
  requests. `ldg.v8` / `stg.v8` move the sector's eight words, so streaming code gives each
  lane eight neighbouring words. The run summary's byte counters show the difference.
- **The start of a kernel decides when its first load goes out.** A kernel's `.param`
  values arrive by a copy that takes a while after cycle 0; `ld.param` is a shared-memory
  load (shared memory serves few loads at once); every warp runs the same opening lines,
  one instruction a cycle among them; and qtxc issues instructions in the order written.
  Put what the first `ldg` needs first and the rest of the setup after it.
- **A branch waits for the predicate it reads and for nothing else.** A load or a store
  issued before a `bra` or `bra.uni` stays in flight across it; the instruction that reads
  the loaded register is the one that waits. A loop can keep loads in flight round its back
  edge by loading into two registers in turn (a second load into one register waits for
  the first to land). `halt` and `wait` wait for the warp's own loads and stores, and so
  does a `sync` the kernel wrote itself.
- **A warp's own shared-memory accesses happen in the order written.** An `lds` after an
  `sts` of the same warp sees the store; no `fence.sh` is needed between them.
- **There is no shuffle between lanes, on purpose.** Lanes combine through shared memory:
  each lane stores its value in its own word, loads another lane's (the address differs in
  one bit: `xori`), combines, and repeats for each bit of the lane number.
