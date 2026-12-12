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
instruction set, word by word, is [isa.md](isa.md).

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
  The wait belongs to the name: an address written as a number, or computed from one line's
  name to reach a later line, does not wait for those bytes (`wait` does not either), and
  the sanitizer stops a run that reads them too early.
- `ld.param.u32 %x, [COUNT]` (or `.f32`) reads a parameter into every lane. Of a `ptr` it
  reads the low word: a global address is one 32-bit register.
- A name is its address in shared memory: `umov %m, FULL[1]`.
- One float constant needs no `.data`: `mov %x, 0.5` in every lane, `umov %u, 0.5` in a
  uniform register.
- The Python side is `nanosm/launch.py`: `Launch(...)`, `launch.gmem`, `launch.run(...)`,
  `result.gmem(...)`, `result.cycle`, `result.summary`. A launch prints qtxc's warnings itself.
- Float results are the implementation's (rounding and denormals are not specified), so a
  check compares with a tolerance. `ex2`, `rcp`, `lg2` and `rsqrt` are not correctly
  rounded: they are the special-function unit's own table, within one or two floats of
  the exact value, and `lg2` near 1 within an absolute error of 2^-22.9
  ([machine.md](machine.md#the-special-function-unit) has the figures).
  A reference that has to follow a kernel bit for bit takes them from the machine:
  `nanosm.ex2(x)`, `nanosm.rcp(x)`, `nanosm.lg2(x)`, `nanosm.rsqrt(x)`.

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
- The vector file is banked and qtxc spreads an instruction's distinct sources over different
  banks where it can (`src/qtxc/registers.cpp`), for fewer read-window refusals
  (`docs/machine.md`). A bank reads one register in each cycle of `rf.read_window_cycles`
  (3 in `nanosm-v0`), so same-bank sources need no copy at a window of 3; at a window of 2,
  three distinct vector sources (`fma`) cannot all live in one bank, so qtxc avoids that by
  bank choice, inserts a copy and warns with the line only if it cannot, and refuses it on a
  one-bank profile. An `sts`'s or a `stg`'s address and data may share a bank: they are read
  one after the other, after issue.
- Some instructions take eight neighbouring registers and name the first. Declare the
  group: `.reg %a<8>` gives `%a0`..`%a7`; `.ureg %c<2>` is a uniform group.
- `sread %x, LANE_ID` or `THREAD_ID`; `usread %u, WARP_ID` or `N_WARPS`.

## Masks

`@p0` or `@!p0` before a per-lane instruction writes only the lanes where the predicate is
set (clear): `@p0 add %x, %x, %y`. It costs what the unmasked instruction costs. Only the
per-lane instructions take one: the integer, float and compare instructions, `mov`, `sread`, `ur2r`,
`ex2`, `rcp`, `lg2`, `rsqrt`, and `lds sts ldg stg ldg.v8 stg.v8`. Everything else refuses a mask (uniform instructions,
`lds.uni`, `ldg.uni`, the atomics, barriers, the TMA, the tensor core).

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
| floats, per lane | `fadd fsub fmul fmax fmin d, a, b\|f`; `fma d, a, b\|f, c` (a x b + c); `fneg fabs d, a`; `ex2 d, a` (2^a); `rcp d, a` (1 / a); `lg2 d, a` (log2 a); `rsqrt d, a` (1 / sqrt a); `cvt.pack.f16x2 d, lo, hi\|f`. `fmax` and `fmin` with one NaN return the other operand. `ex2 rcp lg2 rsqrt` are the special-function unit's: slower than the others, approximate (within one or two floats of the exact value), and `lg2` near 1 has an absolute error, not a relative one ([machine.md](machine.md#the-special-function-unit)). |
| compare, per lane | `setp.{eq,ne,lt,le,gt,ge}.{u32,s32} p, a, b\|imm`; `setp.{eq,ne,lt,le,gt,ge}.f32 p, a, b\|f` (on the FPU: its predicate comes later than an integer compare's). A NaN makes every float compare false except `ne`, which it makes true; -0 equals +0. |
| uniform | `umov d, a\|imm`; `uadd usub ushl ushr uand uor uxor d, a, b\|imm`; `uaddi ushli ushri uandi uori uxori d, a, imm`; `usetp.{...}.{u32,s32} p, a, b\|imm` |
| branch | `bra.uni L`; `@p bra.uni L` (every lane must agree); `halt` (the end of the file is one too) |
| divergent branch | `@p bra L`: each lane takes it or not ("Divergent branches" below). `ssy L` and `sync`, the stack operations under it, are qtxc's to write; a kernel may write them itself instead (`kernels/diverge.qtx`). |
| shared memory | `lds d, [a + imm]`; `sts [a + imm], s`; `lds.uni d, [u + imm]`; `atom.{add,and,xor,exch}.uni d, [u + imm], u2`; `fence.sh` |
| global memory | `ldg d, [a + imm]`; `stg [a + imm], s` (a word per lane); `ldg.v8 d0, [a + imm]`; `stg.v8 [a + imm], s0` (a sector of eight words per lane); `ldg.uni d, [u + imm]`. The `imm` of `lds`, `sts`, `ldg`, `stg`, `ldg.v8`, `stg.v8` is signed 19-bit (-262144 .. 262143). |
| barriers | `mbar.init [u], count`; `mbar.arrive [u]`; `mbar.arrive.expect_tx [u], bytes`, each also written `.release` (the same) or `.relaxed` (`mbar.arrive.relaxed [u]`: "What an instruction waits for"); `mbar.try_wait p, [u], parity`; `mbar.test_wait p, [u], parity` |
| TMA | `tma.load.Nd [buffer], [DESC, coord0], [barrier]`; `tma.store.Nd [DESC, coord0], [buffer], [barrier]` |
| tensor core | `mma.async.SHAPE [acc], [a, spacing], [b, spacing]`; `mma.async.init.SHAPE`; `mma.commit [barrier]`; `acc.ld`, `acc.st`, `acc.ld.v8`, `acc.st.v8` |
| other | `ld.param.u32 d, [NAME]`, `ld.param.f32`; `wait`; `fence.g` |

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
  predicate is the condition). Where a divergent branch has split the lanes and only some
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

## Divergent branches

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

## What an instruction waits for

qtxc makes every instruction wait for what it depends on, in two ways, and the scheduled
assembly shows both in each instruction's `{...}`.

A result that arrives a fixed number of cycles after its instruction (the ALU's, the
FPU's, the special-function unit's, a uniform instruction's) is waited for with a **stall**: `stall=11` on an `fadd`
says the warp's next instruction issues eleven cycles after it, because that instruction
reads its result. `docs/machine.md` ("From an instruction to the one that reads its result")
has the numbers. An independent instruction written between the two uses those cycles.

A result that arrives whenever it arrives is waited for with a **depbar**, a counter the
instruction raises and its unit lowers. A warp has six, `sb0` .. `sb5`:

| who raises one | until | in the assembly |
|---|---|---|
| a load: `lds`, `lds.uni`, `ldg`, `ldg.v8`, `ldg.uni`, an atomic, `acc.ld`, `acc.ld.v8` | its data is in the register | `set=` |
| a store: `sts`, `stg`, `stg.v8`, `acc.st`, `acc.st.v8` | it is in memory | `set=` |
| a `tma.store` | memory has acknowledged its last write | `set=` |
| a per-lane load or store (`lds`, `ldg`, `ldg.v8`, `sts`, `stg`, `stg.v8`), a second one | it has read its address and data registers, which it does after it is issued | `read=` |
| the launch, up to four (`core.launch_flags`) | the kernel's `.param`, `.mbar` and `.data` lines have arrived | `.flag` |

| who waits (`wait=`) | for |
|---|---|
| an instruction that reads a register | a load still to write it |
| an instruction that writes a register | a load still to write it, and a load or store still to read it |
| `acc.ld`, `acc.st` | the warp's earlier `acc.st`; an `acc.st` also for its earlier `acc.ld` |
| `mbar.arrive`, `mbar.arrive.expect_tx`, bare or `.release` | the warp's stores (`sts`, `stg`, `stg.v8`, `acc.st`), so that whoever the arrival wakes sees them, and its loads from global and tensor memory still to land (`ldg`, `ldg.v8`, `ldg.uni`, `acc.ld`), so that it may overwrite what they read. Not its `lds` (the machine takes the warp's shared reads before its arrival), unless the `lds` shares a global load's counter (an `lds` and an `ldg` of one register on two paths that join share one); not its `tma.store`s. Written `.relaxed`, an arrival waits for none of these, neither the stores nor the loads |
| an instruction that names a `.param`, `.mbar` or `.data` line | the launch flag that covers it, the first time |
| `halt`, `wait`, a `sync` the kernel wrote itself | every counter raised by work this warp issued, a `tma.store`'s included (not a launch flag it has not named) |
| `fence.g` | the counter of the warp's `sts`, `stg` and `stg.v8`, and that of its `tma.store`s. Not its loads, not a launch flag. An `acc.st` delays it only when all six counters were in use and the `acc.st` had to share the stores' |

Nothing else waits. A branch waits for its predicate only. No engine waits for the warp's
memory writes, and the warp waits for no engine but through a `tma.store`'s counter:
"Handing memory over" below.

- A counter counts, so several instructions can share one, and whoever waits on it waits
  for all of them. A warp's `sts` and `stg` share one, and its `acc.st` another when one
  is free; its `tma.store`s share one of their own; the late reads share one. (An `acc.st` guards the registers
  it stores with its own counter, not a late-read one.) A load takes the counter an earlier load of the same register has, if it can.
- Six is not many. A kernel that loads and stores has a store counter and a late-read
  counter in use, and a launch flag or two at its start, which leaves three or four for
  loads in flight. When a seventh thing needs a counter, its
  instruction waits for the oldest one first (a `tma.store`'s last). A
  `wait=` on a load can be that; it can also be the load's own register still awaited, or
  a launch flag. Loading eight words with one `ldg.v8` takes one counter where eight `ldg` would
  take eight.
- Because counters are shared, an instruction sometimes waits for something it does not
  depend on. The assembly shows which counter; the run's trace shows how long.
- Issue reads each depbar's stored nonzero bit (`depbar_nonzero_` in `src/machine/issue.cpp`),
  which comes from the stored counter alone, so a raise from zero takes one cycle to appear.
  An instruction immediately followed by a waiter on a bar it raises therefore carries
  `stall >= 2` (inserted by `qtxc` and checked at load by `src/qtxc/checks.cpp`, matching
  [Huerta et al. section 5.1.1](https://arxiv.org/html/2503.20481v1#S5.SS1.SSS1)).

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
holds a warp until its loads and stores in flight have come down, its `tma.store`s
included. It does not wait for a `tma.load` or for a matmul; barriers say those. [tensor-core.md](tensor-core.md) is the tensor core, tensor
memory and the TMA in full, with a complete small kernel. `kernels/pipeline_tma.qtx` and
`kernels/fa32.qtx` are the patterns whole.

### Handing memory over

qtxc orders registers for you. Memory that one party writes and another reads is ordered
by the kernel, as in PTX, and the machine checks little of it:

- **To an engine, in one warp.** Before a `tma.store` or an `mma.async` reads what the
  warp stored with `sts`, write `fence.sh`: it holds the warp until its own shared-memory
  accesses (`lds`, `sts`, atomics, `mbar.*`) have reached the RAM. It covers nothing
  else: not global memory, not tensor memory, not another warp. The same before a TMA or
  an `mma.commit` uses a barrier the warp has just made with `mbar.init`. Before an
  `mma.async` adds to an accumulator the warp wrote with `acc.st`, write `wait`.
- **Global memory.** What a kernel may rely on about the order of accesses to global
  memory is not settled. Safe today: a warp's `ldg` reads what that warp's earlier `stg`
  wrote; between warps, order through a barrier; and the TMA is a separate path from the
  warps' loads and stores, so a `tma.load` after an `stg` of the same bytes can read the
  old bytes, and an `stg` still queued can land after a later `tma.store`. Write `fence.g`
  (or `wait`) after the `stg` first. Do not build on anything else.
- **A `tma.store`'s barrier** says that the tile has left shared memory, so the buffer
  may be reused. It does not say the bytes are in global memory: after the barrier alone,
  an `ldg` or a `tma.load` of them can read the old ones. `fence.g` after a `tma.store`
  holds the warp until memory has acknowledged the store's writes (and those of its
  earlier `stg`s; its `sts`s share their counter, so it waits for them too). `wait` also
  works, and waits for the warp's loads as well. To tell another warp the bytes are there,
  `fence.g`, then `mbar.arrive`.
- **Between warps**, only a barrier orders anything: an `lds`, an `acc.ld` or an
  `mma.async` in one warp does not wait for another warp's `sts`, `acc.st` or matmul.
  Matmuls from two warps into one accumulator run in the order they were issued, which a
  barrier must decide.
- **An arrival hands the warp's memory over.** Whoever `mbar.arrive` or
  `mbar.arrive.expect_tx` wakes sees what the warp stored (`sts`, `stg`, `acc.st`) and may
  overwrite what it loaded (`lds`, `ldg`, `acc.ld`): "I am done reading the buffer, refill
  it" needs nothing more. A `tma.store` or a matmul is not covered (`fence.g`, or the
  engine's barrier). Written `.relaxed`, the arrival hands over nothing, neither the stores
  nor the loads, and the warp goes on without waiting for them: for an arrival that only
  says the loads were issued, say, with nothing to publish.
- **The sanitizer is a net with holes here.** It stops a run when a warp's access and an
  engine's overlap at that cycle; a few instructions more in between and the same
  missing fence passes. It does not look at global memory, nor at two warps' ordinary
  loads and stores. A run that passes has not shown that the handoffs are right.

A barrier has traps of its own. It starts in phase 0, so a wait for parity 1 on a fresh
barrier succeeds at once, and so does a second wait whose parity was not flipped. An
arrival beyond the expected count is not refused: it counts toward the next phase. A
`try_wait` gives up after `sync.mbar_try_wait_timeout_cycles` with its predicate clear
and the warp goes on, so always branch back on it. An `expect_tx` whose bytes are not the
tile's leaves the phase open and the waiter waiting.

## Good to know before the first kernel

- **The warps share one issue slot.** The machine issues one instruction a cycle in all.
  The warp that issued last issues again if it can. When it cannot (a stall count, a
  depbar, a barrier, an unresolved branch, a unit with no room, or its next instruction
  not fetched yet), the highest-numbered warp that can issue does. So a warp keeps the
  slot for as long as its instructions need no wait, and of the warps waiting for the slot
  the highest-numbered goes first: warp 2 before warp 1, warp 1 before warp 0. Nothing
  ages a waiting warp: a low-numbered warp issues only in the cycles every higher one
  leaves, and can wait a long time behind busy ones. A warp with nothing useful to do should sleep on a barrier
  (`mbar.try_wait`), which takes it out of the pick; starting fewer warps is the other
  lever.
- **Nothing loads into a uniform register.** `lds.uni` and `ldg.uni` take a uniform
  address and write a vector register, the same word in every lane; `r2ur` then takes
  lane 0 into a uniform register. The uniform instructions have no multiply and no
  modulo.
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
  the first to land). `halt` and `wait` wait for every load and store the warp has in
  flight, a `tma.store` included (not a `tma.load`, not a matmul), and so does a `sync`
  the kernel wrote itself.
- **A warp's own shared-memory accesses happen in the order written.** An `lds` after an
  `sts` of the same warp sees the store; no `fence.sh` is needed between them. The tensor
  core is not the warp: before an `mma.async` reads a tile the warp stored, write
  `fence.sh` (and `wait` after an `acc.st` into its accumulator). qtxc does not add them.
- **There is no shuffle between lanes, on purpose.** Lanes combine through shared memory:
  each lane stores its value in its own word, loads another lane's (the address differs in
  one bit: `xori`), combines, and repeats for each bit of the lane number.

## Coming from PTX

qtx reads like PTX and is a smaller language on a smaller machine. The PTX spellings are
from NVIDIA's PTX ISA manual; where a row says "none", the machine has no such thing.

| PTX | qtx |
|---|---|
| `.reg .u32 %a;` declarations | none: a name exists from its first write. `.reg %a<8>` only declares eight neighbours for a `.v8` instruction |
| a type on every instruction (`add.s32`, `mul.f32`), `;` after each | a type only where it changes the meaning (`setp.lt.u32` / `.s32` / `.f32`, `mul24.u32`, `ld.param.u32` / `.f32`); one instruction a line; `;` starts a comment |
| `mov.u32 %a, 5;` | `mov %a, 5`; any 32-bit constant or a float literal works |
| `add sub and or xor shl shr` | the same names; registers are 32 bits; `shr` is logical |
| `mul.lo.s32` | `mul24.u32`: the low 24 bits of each operand, unsigned. No full multiply, no divide |
| `add.f32 sub.f32 mul.f32 fma.rn.f32 max.f32 min.f32 neg.f32 abs.f32` | `fadd fsub fmul fma fmax fmin fneg fabs` |
| `ex2.approx.f32`, `rcp.approx.f32`, `lg2.approx.f32`, `rsqrt.approx.f32` | `ex2`, `rcp`, `lg2`, `rsqrt`: approximate, inside the error bounds the manual (PTX ISA 9.5) states for these four, and not a real GPU's bits ([machine.md](machine.md#the-special-function-unit)). No `sqrt`, `sin`, `cos`, `tanh`, `div`, and no correctly rounded `rcp.rn` or `sqrt.rn` |
| `cvt` between integers and floats | none. `cvt.pack.f16x2` packs two floats into one word of two half floats |
| 64-bit integers, `f64` | none; an address is one 32-bit register |
| `setp.lt.f32 %p, %a, %b;` | `setp.lt.f32 p0, %a, %b`; seven predicates, `p0` .. `p6`, or a name |
| `@%p add ...` | `@p0 add ...`, `@!p0 add ...` |
| `selp` | none: write the value under a mask (`@p0 mov %x, %y`) |
| `@%p bra L;` | the same; qtxc writes the divergence stack's `ssy` / `sync` ("Divergent branches") |
| `bra.uni L;` | the same; `@p bra.uni L` is a promise that every lane agrees, and lanes that do not are a sanitizer `PANIC` |
| `ret;` | `halt`, or the end of the file |
| `ld.global`, `st.global` | `ldg`, `stg`; `ldg.v8`, `stg.v8` for a sector of eight words per lane |
| `ld.shared`, `st.shared` | `lds`, `sts` |
| `ld.param.u64 %a, [name];` | `ld.param.u32 %a, [NAME]` or `.f32` |
| `.shared .align 4 .b8 buf[64];` | `.shmem BUF, bytes=64` |
| `%tid.x`, `%laneid`, `%warpid` | `sread %x, THREAD_ID` or `LANE_ID`; `usread %u, WARP_ID` or `N_WARPS` |
| `atom.shared.add.u32` | `atom.add.uni`, `.and`, `.xor`, `.exch`: one access for the warp, at a uniform address |
| `bar.sync` | none. Warps wait for each other with `mbar.*` |
| `mbarrier.init`, `.arrive`, `.arrive.expect_tx`, `.try_wait.parity`, `.test_wait.parity` | `mbar.init`, `mbar.arrive`, `mbar.arrive.expect_tx`, `mbar.try_wait`, `mbar.test_wait` |
| `mbarrier.arrive` / `.arrive.expect_tx` with `.release` (the default) or `.relaxed` | `mbar.arrive` / `mbar.arrive.expect_tx`, bare or `.release`, or `.relaxed`. The release waits for the warp's stores and for its `ldg`s and `acc.ld`s still to land; `.relaxed` for neither the stores nor the loads |
| `fence.mbarrier_init` after `mbarrier.init` | `fence.sh` after `mbar.init`, before a TMA instruction or an `mma.commit` uses the barrier. A barrier declared with `.mbar` needs neither: the launch makes it |
| `cp.async.bulk.tensor.Nd` (the TMA) | `tma.load.Nd`, `tma.store.Nd` |
| `cp.async.bulk.commit_group`, `cp.async.bulk.wait_group 0` after a store (the destination is written) | `fence.g` after the `tma.store`. It also waits for the warp's `stg`s and `sts`s. There are no groups and no count |
| `cp.async.bulk.wait_group.read` (the source has been read) | the `tma.store`'s barrier |
| `wgmma.mma_async`, `tcgen05.mma` | `mma.async.SHAPE` |
| `wgmma.commit_group` / `wait_group`, `tcgen05.commit` | `mma.commit [barrier]`, then wait on the barrier |
| `tcgen05.ld`, `tcgen05.st` | `acc.ld`, `acc.st` and their `.v8` forms |

Two things a PTX author will not expect. A warp-uniform value has registers and
instructions of its own (`umov`, `uadd`, `usetp`, `bra.uni` on its predicate): addresses of
tiles, loop counters and barrier parities live there. And the waits are in the open: what
NVIDIA's toolchain puts into the machine code below PTX (a stall count and dependency
barriers on each instruction, as the community's SASS disassemblers show them), qtxc
writes into the scheduled assembly, a text you can read and edit ("What an instruction
waits for").
