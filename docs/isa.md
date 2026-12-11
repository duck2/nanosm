# The instruction set

*Written by models from the code, and checked against it by other models. The pages a person wrote are `README.md` and `design.md`.*

This page is the machine's side of a kernel: what a 64-bit instruction word holds and what
each opcode does. Writing a kernel, and what qtxc writes for you (register numbers, `mov` of
a wide constant, `ld.param`, `wait`, constants in `add`), is [qtx.md](qtx.md). The units and
their delays are [machine.md](machine.md). The instruction set is two tables in
`src/isa.hpp`, `NANOSM_FORMS` and `NANOSM_OPCODES`; `encode` and `decode` are in
`src/isa.cpp`. It is revision 5 (`isa_revision`).

## The word

An instruction is one 64-bit word. The top 26 bits are the opcode and the control fields;
the low 38 bits are the payload, whose layout the opcode's form decides.

```
 63      56 55 54  52 51    47 46  44 43    38 37                                 0
+----------+--+------+--------+------+--------+-----------------------------------+
|  opcode  |! | pred | stall  | set  |  wait  |              payload              |
+----------+--+------+--------+------+--------+-----------------------------------+
      8     1    3       5       3       6                     38

 the payload
 37      30 29      22 21      14 13       6 5        1  0
+----------+----------+----------+----------+----------+--+
| field 0  | field 1  | field 2  | field 3  |    0     |U |
+----------+----------+----------+----------+----------+--+
```

- **Register fields** 0 to 3 are 8 bits each and hold a register number; the form says
  which file each names. The registers go into fields 0, 1, 2, 3 in the order the assembly
  writes them (`fma r4, r1, r2, r3`: r4 in field 0, r3 in field 3). The one exception is
  `tma.store`, which keeps `tma.load`'s fields: the buffer in field 0, the coordinates in
  field 1, the barrier in field 2.
- **The U bit** (bit 0) says that field 2 names a uniform register, not a vector one. Only
  the per-lane instructions that may take a uniform second source have it (listed under
  [Registers](#registers)).
- **The immediate** sits in the low bits and covers the register fields under it; a form
  with an immediate there names no register in them.

| immediate | bits | holds | in |
|---|---|---|---|
| s22 | 21..0 | signed, -2097152 .. 2097151 | `mov`, the `...i` forms, compares with a constant, `lds.uni`, `ldg.uni`, `acc.ld` / `acc.st` (words per row), the `mbar` constants, branches, `sread` / `usread` (the special register's number) |
| memory | 21..19, 18..0 | the read depbar, then a signed 19-bit offset, -262144 .. 262143 | `lds sts ldg stg ldg.v8 stg.v8` |
| s14 | 13..0 | signed, -8192 .. 8191 | `atom.*.uni` |
| descriptor | 13..0 | unsigned: a TMA descriptor's shared-memory address in 64-byte units | `tma.*` |
| spacings | 13..7, 6..0 | A's and B's row spacing, each in 16-byte units | `mma.async` |
| word | 31..0 | any 32-bit word; the register is then in bits 37..32 | `umov d, x` |

A payload bit that the form does not define is reserved and must be zero. Kernel load
refuses a word with one set, and a word whose opcode is not in the table. Opcode 0x00 is
not an instruction: a fetch past the kernel's end reads zero words.

### The control fields

| field | bits | assembly | |
|---|---|---|---|
| predicate | 55 (invert), 54..52 | `pred=p3`, `pred=!p3`, `pred=PT`, or `@p3` / `@!p3` before the mnemonic | 7 is PT |
| stall | 51..47 | `stall=0` .. `stall=31` | |
| set depbar | 46..44 | `set=sb0` .. `set=sb5`, `set=-` | 7 is none; 6 is refused |
| read depbar | 21..19, the memory forms only | `read=sb0` .. `read=sb5`, `read=-` | 7 is none; 6 is refused |
| wait mask | 43..38 | `wait=sb0\|sb2`, `wait=-` | one bit per depbar |

- **Predicate.** On a per-lane instruction it is a write mask: the instruction writes (an
  `sts` or `stg` sends) only the active lanes where the predicate is set, or clear with the
  invert bit. The instruction costs the same either way, and `@!PT` turns every lane off. On
  `bra` it makes a divergent branch, and on `bra.uni` it is the condition. Every other
  instruction must carry plain PT.
- **Stall.** The warp's next instruction issues no sooner than this many cycles after this
  one. qtxc writes here the distance to an instruction that reads a fixed-delay result.
- **Set depbar.** A depbar is one of six counters per warp, `sb0` .. `sb5`. An instruction
  that sets one raises it at issue and lowers it when it completes. The instructions that
  set one (the groups below say which) must name one; every other must say none.
- **Read depbar.** The six per-lane memory instructions read their vector registers after
  issue. A read depbar is raised at issue and lowered when the last of those registers has
  been read, so a later write to them waits only for that. It must be another counter than
  the set depbar.
- **Wait mask.** The instruction does not issue while any depbar it names is above zero,
  nor in the first cycle it is zero again (`docs/machine.md`).

A worked word, from `fadd r1, r1, r1 {pred=PT, stall=11, set=-, wait=sb0}`:

```
0675f04040404000
  opcode 0x06 fadd   pred 0111: PT   stall 01011: 11   set 111: none   wait 000001: sb0
  field 0 = 1 (r1)   field 1 = 1 (r1)   field 2 = 1 (r1)   field 3 = 0   U = 0
```

## Registers

| | written | in the word | limit in `nanosm-v0` |
|---|---|---|---|
| vector | `r0` .. `r255`, 32 bits in each of the 16 lanes | an 8-bit field | see below |
| uniform | `ur0` .. | an 8-bit field; `umov d, x`'s is 6 bits | `urf.registers`: 32, so `ur0` .. `ur31` |
| predicate | `p0` .. `p6`, one bit per lane; `PT`, always set | 3 bits as a mask; a register field as a destination | no instruction writes `PT` |
| depbar | `sb0` .. `sb5`, per warp | 3-bit set and read fields, a 6-bit wait mask | up to `core.launch_flags` (4) of them start as launch flags |
| special | `LANE_ID`, `THREAD_ID` (`sread`); `WARP_ID`, `N_WARPS` (`usread`) | the s22 immediate: 0, 2, 1, 3 | |

- A kernel's register count is its highest vector register plus one. Register `r` is in
  bank `r mod rf.banks` (2). Each warp takes the count over the banks, rounded up, rows of
  every bank, and that times the warps must fit `rf.rows_per_bank` (512): 64 registers at
  16 warps.
- An arithmetic instruction (and `r2ur`) reads its distinct vector sources through the read
  window: one register of a bank a cycle, over the `rf.read_window_cycles` (3) cycles after
  its issue. So it may have that many in one bank (`add r1, r2, r4`: r2 and r4 are both bank
  0, read in two cycles). The assembler and kernel load refuse one with more: three in one
  bank at a window of 2. qtxc spreads sources across banks where it can and inserts a copy
  only when an instruction exceeds a bank's read window (`src/qtxc/registers.cpp`). An `sts`
  or `stg` reads its address and data after issue and may have both in one bank.
- A uniform second source takes no bank. These may take one, in field 2 with the U bit:
  `add sub and or xor shl shr`, the register forms of `setp` (`.f32` included), `fadd fsub
  fmul fmax fmin mul24.u32 cvt.pack.f16x2`, and `fma` (a multiplicand). The assembler moves
  a uniform first multiplicand of `fma` into field 2 (`fma r4, ur2, r1, r3` is `fma r4, r1,
  ur2, r3`) and refuses a uniform register anywhere else in these.
- The launch flags: a kernel's launch block (its `.param`, `.mbar` and `.data` lines) is
  copied into shared memory after the start. Each flag is a depbar, from `sb5` downward,
  that starts counted once in every warp and is lowered when the block's first so many bytes
  have landed. The assembly and hex write one `.flag sb5, 64` (the depbar, the bytes).

## The instructions

There are 130 rows in `NANOSM_OPCODES` and 16 more opcodes in the matmul block, 146 in all.
Each table gives the opcode's value, its assembly form, what it does and its immediate; the
text above it says which unit takes it, whether its result has a fixed delay or sets a
depbar, and which rows take a predicate mask. `d` is the destination, `a`, `b`, `c` the
sources in that order, `i` the immediate, `p` a predicate. `u`, `m` and `s` are uniform
registers, and so is every register operand of the TMA and `mma.async` rows. `CC` stands
for the comparisons `eq ne lt le gt ge`.

### ALU

The integer pipeline. A fixed delay: see [From an instruction to the one that reads its
result](machine.md#from-an-instruction-to-the-one-that-reads-its-result). Every row takes a
mask.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x01 | `sread d, s` | `LANE_ID`: the lane, 0 .. 15. `THREAD_ID`: warp x 16 + lane (16: `lanes`) | s22: the special register |
| 0x02 | `mov d, i` | `i`, sign-extended, into every lane | s22 |
| 0x03 0x5e 0x19 0x1a 0x1b 0x1c 0x1d | `add sub and or xor shl shr d, a, b` | `sub` is a - b and wraps. A shift count is `b`'s low 5 bits; `shr` is logical | none |
| 0x04 0x05 0x22 0x1e 0x1f 0x07 | `addi shli shri andi ori xori d, a, i` | the same with a constant. A shift count must be 0 .. 31: the assembler takes another, and the run stops with a `PANIC` when it executes | s22, sign-extended |
| 0x08 .. 0x0d | `setp.CC.u32 p, a, b` | `p` = a CC b, unsigned, in each lane | none |
| 0x28 .. 0x2d | `setp.CC.u32 p, a, i` | the same with a constant | s22, sign-extended |
| 0x48 .. 0x4b | `setp.{lt,le,gt,ge}.s32 p, a, b` | signed (eq and ne need no signed form) | none |
| 0x4c .. 0x4f | `setp.{lt,le,gt,ge}.s32 p, a, i` | the same with a constant | s22, sign-extended |
| 0x91 | `ur2r d, a` | uniform register `a` into every lane of `d` | none |

In assembly `mov d, a` of a register is `addi d, a, 0`.

### FPU

Single precision, a fixed delay (the same link). Every row takes a mask.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x06 0x0f 0x0e | `fadd fsub fmul d, a, b` | a + b, a - b, a x b | none |
| 0x14 0x5c | `fmax fmin d, a, b` | one NaN gives the other operand; `fmin` prefers -0 to +0 | none |
| 0x15 | `fma d, a, b, c` | a x b + c; `c` is in field 3 | none |
| 0x16 | `cvt.pack.f16x2 d, a, b` | `a` and `b` to half precision, `a` in the low 16 bits, `b` in the high | none |
| 0x5d | `mul24.u32 d, a, b` | the low 32 bits of (a mod 2^24) x (b mod 2^24), unsigned: the float multiplier's array | none |
| 0x56 .. 0x5b | `setp.CC.f32 p, a, b` | compares the values: a NaN makes all but `ne` false, -0 equals +0, a subnormal input is zero | none |

### Special-function unit

Four lanes a cycle, a fixed delay (the same link), the same for the four. Every row takes a
mask. The results are approximate, the unit's own table: [what it computes and how
accurate it is](machine.md#the-special-function-unit).

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x17 | `ex2 d, a` | 2^a | none |
| 0x18 | `rcp d, a` | 1 / a | none |
| 0x5f | `lg2 d, a` | log2 a; NaN below zero, -inf at a zero | none |
| 0x60 | `rsqrt d, a` | 1 / sqrt a; NaN below zero, an infinity of its sign at a zero | none |

### Uniform ALU

One integer ALU for the whole SM, one value per warp instruction. A fixed delay
(`urf.issue_to_port_cycles`; the same link has the distances). No row takes a mask.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x80 | `umov d, a` | a copy | none |
| 0x81 | `umov d, x` | the 32-bit word `x`, a float's bits included | word |
| 0x82 0x84 0x85 0x86 0x89 0x8a 0x8b | `uadd usub ushl ushr uand uor uxor d, a, b` | as the ALU's; a shift count is `b`'s low 5 bits | none |
| 0x83 0x87 0x88 0x8c 0x8d 0x8e | `uaddi ushli ushri uandi uori uxori d, a, i` | with a constant; a shift count must be 0 .. 31, as above | s22, sign-extended |
| 0x8f | `usread d, s` | `WARP_ID`: the warp's number; `N_WARPS`: the number of warps | s22: the special register |
| 0x90 | `r2ur d, a` | lane 0 of vector register `a` | none |
| 0x92 .. 0x97 | `usetp.CC.u32 p, a, b` | `p` = a CC b, unsigned, in every active lane | none |
| 0x98 .. 0x9d | `usetp.CC.u32 p, a, i` | the same with a constant | s22, sign-extended |
| 0x9e .. 0xa1 | `usetp.{lt,le,gt,ge}.s32 p, a, b` | signed | none |
| 0xa2 .. 0xa5 | `usetp.{lt,le,gt,ge}.s32 p, a, i` | signed, with a constant | s22, sign-extended |

### Control

Resolved in the issue register's cycle; nothing after a branch or a `sync` issues until it
has resolved. No result, no depbar. The divergence stack is `core.divergence_stack_entries`
(8) deep; a profile with none refuses `ssy`, `sync` and a predicated `bra`.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x20 | `bra j` | with PT, every active lane goes. With a predicate, a divergent branch: the active lanes where it holds are taken; if both sides have lanes, (taken lanes, target) is pushed and the rest fall through | s22: a displacement |
| 0x21 | `bra.uni j` | the whole warp goes or not, on lane 0 of its predicate; the sanitizer checks that every lane agrees and that every lane is active | s22: a displacement |
| 0x2e | `ssy j` | pushes (the active mask, the target) | s22: a displacement |
| 0x2f | `sync` | pops the top entry: its mask becomes the active mask and the warp goes to its address | none |

A displacement is in bytes from the next instruction, a multiple of 8 (`bra +0` is the next
instruction). The predicate field is the branch's own on `bra` and `bra.uni`; `ssy` and
`sync` refuse one.

### Shared memory and barriers

Shared memory's read and write queues. The loads, stores and atomics set a depbar, lowered
when they complete. The barrier changes set none. A probe (`test_wait`, `try_wait`) holds its
warp until its predicate is written. `fence.sh` sets none either: it waits at issue. Only
`lds` and `sts` take a mask.

| opcode | assembly | what it does | immediate | |
|---|---|---|---|---|
| 0x10 | `lds d, [a + i]` | each lane loads the word at its address | memory | depbar |
| 0x11 | `sts [a + i], b` | each lane stores `b` at its address | memory | depbar |
| 0x26 | `lds.uni d, [u + i]` | one word, into every lane | s22 | depbar |
| 0x39 0x3a 0x3b 0x3c | `atom.{add,and,xor,exch}.uni d, [u + i], b` | one word, updated once with uniform `b` (`add` wraps, `exch` writes `b`); every active lane's `d` gets the old word | s14 | depbar |
| 0x30 0x31 | `mbar.init [u], i` or `[u], b` | the barrier at `u` (8 bytes, 8-byte aligned): phase 0, `i` arrivals expected (1 .. 32767) | s22 or none | |
| 0x32 | `mbar.arrive [u]` | one arrival | none | |
| 0x33 0x34 | `mbar.arrive.expect_tx [u], i` or `[u], b` | one arrival, and `i` bytes still to come | s22 or none | |
| 0x35 0x36 | `mbar.test_wait p, [u], i` or `p, [u], b` | `p` is set if the phase of parity `i` (0 or 1) has completed | s22 or none | |
| 0x37 0x38 | `mbar.try_wait p, [u], i` or `p, [u], b` | the same, but the warp sleeps until that phase completes (`p` set) or `sync.mbar_try_wait_timeout_cycles` (65536) pass (`p` clear). Only the first `sync.mbar_wait_slots` (16) warps may use it | s22 or none | |
| 0x27 | `fence.sh` | issues only once every earlier shared-memory access of the warp has reached the RAM, so nothing after it issues before that. It holds only its own warp and only for shared memory: not the TMA, the tensor core, tensor memory or global memory | none | |

A barrier's phase completes when its expected arrivals have happened and its outstanding
bytes are zero ([qtx.md](qtx.md), "Barriers and the engines"). It starts in phase 0, so a
probe for parity 1 before any phase has completed succeeds at once. An arrival beyond the
expected count counts toward the next phase.

### Load / store unit

Global memory, through one queue. Each sets a depbar, lowered when it completes. All but
`ldg.uni` take a mask.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0x12 | `ldg d, [a + i]` | each lane loads the word at its address | memory |
| 0x13 | `stg [a + i], b` | each lane stores `b` | memory |
| 0x23 | `ldg.v8 d, [a + i]` | each lane loads the 32-byte sector at its address, which must be sector-aligned, into `d` .. `d+7` | memory |
| 0x24 | `stg.v8 [a + i], b` | each lane stores `b` .. `b+7` as one sector | memory |
| 0x25 | `ldg.uni d, [u + i]` | one word, into every lane | s22 |

`ldg.v8` and `stg.v8` need a profile with 32-byte sectors (`gmem.sector_bytes`).

### TMA

One queue, `tma.queue_commands` (4) deep. No mask. The TMA takes a copy's bytes off the
barrier's outstanding count: a load's when the tile has landed in shared memory; a store's
when the tile has been read out of shared memory, which is before its bytes are in global
memory. A store also sets a depbar, lowered when memory has acknowledged the store's last
write (a store clipped to nothing makes no write and lowers it all the same); a load sets
none. At most `tma.queue_commands` stores are unacknowledged at once, those issued and
not yet in the queue included: the next one waits at issue. A profile without a TMA queue
refuses these.

| opcode | assembly | what it does | immediate | |
|---|---|---|---|---|
| 0x40 .. 0x43 | `tma.load.Nd [s], [D, c], [m]`, N = 1 .. 4 | copies the tile at coordinates `c` .. `c+N-1` of the tensor descriptor `D` describes, from global memory into shared memory at `s`, and tells barrier `m` | descriptor | |
| 0x44 .. 0x47 | `tma.store.Nd [D, c], [s], [m]` | the other way, shared memory at `s` into the tile | descriptor | depbar |

`D` is a constant: the descriptor's address in shared memory, 64-byte aligned, inside
shared memory (a `.param desc` line places one there). Its layout is
`src/tma_descriptor.hpp`.

### Tensor core and the accumulator transfers

The tensor core's queue (`mma.queue_commands`, 2) and one engine each for `acc.ld` and
`acc.st`. An accumulator is a tensor-memory word address in a uniform register: its region
is rows of S words, and word (r, c) is at the address + r x S + c (`src/layout.hpp`). None
takes a mask.

| opcode | assembly | what it does | immediate | |
|---|---|---|---|---|
| 0x70 + 2k | `mma.async.SHAPE [c], [a, sa], [b, sb]` | C += A x B, with shape k of the profile's `mma.shapes` | spacings | |
| 0x71 + 2k | `mma.async.init.SHAPE [c], [a, sa], [b, sb]` | C = A x B | spacings | |
| 0x62 | `mma.commit [m]` | one arrival on barrier `m`, made when the matmuls queued before it are done | none | |
| 0x50 | `acc.ld d, [u, S]` | lane L reads word u + L x S | s22: S | depbar |
| 0x51 | `acc.ld.v8 d, [u, S]` | lane L reads u + L x S .. + 7 into `d` .. `d+7` | s22: S | depbar |
| 0x52 | `acc.st [u, S], b` | lane L writes `b` to word u + L x S | s22: S | depbar |
| 0x53 | `acc.st.v8 [u, S], b` | lane L writes `b` .. `b+7` | s22: S | depbar |

- The matmul block is 0x70 .. 0x7f: eight shapes, two opcodes each. The profile names
  them; `nanosm-v0` lists two, `m64n64k8` (0x70, 0x71) and `m32n64k8` (0x72, 0x73). An
  opcode past the list's end is refused at assembly and at kernel load.
- `c` holds the accumulator's tensor-memory address (its rows are the shape's n words), in
  field 0. `a` and `b` hold the shared-memory address of the 16-byte piece each operand
  starts at in its row 0. `[a]` alone is a spacing of 16. In `nanosm-v0`'s `swizzle64`
  layout a spacing is a power of two, at least the bytes the shape reads in a row, at most
  1024.
- An `mma.async` sets no depbar. A later `mma.commit`'s arrival says that it has read its
  operands and that its results are done.
- S is a power of two, 4 or more, and at most tensor memory's words (8192 in `nanosm-v0`).

### The rest

No operands, no result, no depbar. Neither takes a mask.

| opcode | assembly | what it does | immediate |
|---|---|---|---|
| 0xfe | `nop` | nothing: only its control fields act (a wait mask holds it, a stall delays the next issue) | none |
| 0xff | `halt` | the warp ends | none |

## The three texts

A kernel is written three ways, and `build/qtxc` and `build/qtxas` go from each to the next:

```
build/qtxc  profiles/nanosm-v0.json K.qtx K.asm     qtx -> scheduled assembly
build/qtxas profiles/nanosm-v0.json K.asm K.hex     assembly -> hex
```

- **qtx** ([qtx.md](qtx.md)): named registers, no control fields.
- **Scheduled assembly**: register numbers, and the control fields in a block after each
  instruction. qtxc writes every field; a hand-written block may leave any out (the default
  is `pred=PT, stall=0, set=-, wait=-`), and `read=` appears only when it names a depbar.
  The assembly refuses what is qtx only: `ld.param` (write the `umov` and `lds.uni` it
  stands for), `wait` and `fence.g` (write `nop {wait=...}`); `not`, `fneg`, `fabs` and constants in
  place of registers are qtx's too.
- **Hex**: one word a line, 16 hex digits, with the instruction decoded after a `;`. Its
  header adds `.registers`, the register count.

```
; assembly                                                        hex
sread r2, LANE_ID {pred=PT, stall=8, set=-, wait=-}               0174700080000000
lds r1, [r0] {pred=PT, stall=0, set=sb0, read=sb1, wait=-}        1070000040080000
fadd r1, r1, r1 {pred=PT, stall=11, set=-, wait=sb0}              0675f04040404000
halt {pred=PT, stall=0, set=-, wait=sb0|sb1}                      ff7070c000000000
```

Assembly and hex both start with `.profile nanosm-v0, 0x8486b9f4fa60e78d`: the profile's
name and its fingerprint, a hash of every profile field and of the instruction set's
revision. The assembler and kernel load refuse a kernel whose name or fingerprint is not the
profile's, so a schedule never runs under timings it was not made for, nor in a reader of
another instruction-set revision.
