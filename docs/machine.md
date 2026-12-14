# The machine: an overview

*Written by models from the code, and checked against it by other models. The pages a person wrote are `README.md` and `design.md`.*

Every size and delay is a number in the device profile, `profiles/nanosm-v0.json`. To learn
a unit, find its source file in the list at the top of `src/machine/machine.cpp` and read
`design.md`.

```
 instruction memory (64-bit words)
        |   fetch: one instruction a cycle, following issue's pick;
        |   each word is decoded once, as it lands
        v
 instruction buffers, one per warp (decoded instructions)
        |
        v
      ISSUE ------------------------------> branch
        |   at most one instruction a          resolves the next cycle; the
        |   cycle, from one warp               divergence stack is here
        v
 register read: the vector file, the uniform file, the predicates
        |
        +--> arithmetic: ALU, FPU, special-function unit --> register write
        |
        +--> a unit's queue (the vector registers are read there, later):
        |        shared memory and barriers | load / store unit
        |
        +--> dispatch to one unit: TMA | tensor core
```

```
                     one bus, one direction at a time
 global memory ==== memory controller ==+== load / store unit ==== register file
                                        |
                                        +== TMA ================== shared memory

 shared memory   port A: the warps' loads and stores, barriers and atomics, TMA store reads
                 port B: TMA load writes; the tensor core's operand reads (a write side and
                         a read side: the two do not compete)

 tensor core     operands from shared memory -> accumulators in tensor memory,
                 which the warps read and write a row per lane
```

A warp waits in four ways: a stall count the compiler put after an instruction, a depbar
(a per-warp counter raised by a load, a store, an atomic or an accumulator transfer until
it completes, by a `tma.store` until memory has acknowledged its last write, and at the start by the launch
until the kernel's parameters have arrived; a per-lane load or store may also raise a second one, its read
depbar, until it has read its registers), a
barrier in shared memory (how warps wait for each other and for the engines), or a unit
with no room.

Issue does not read the depbar counters directly: it tests one stored bit per counter
made from the stored counter alone (`drive_depbar` in `src/machine/issue.cpp`). Both a
raise and a clear therefore take one cycle to appear in `depbar_nonzero_`, so an adjacent
instruction waiting on a bar its predecessor raises needs `stall >= 2` (as in NVIDIA's
scoreboards: [Huerta et al. section 5.1.1](https://arxiv.org/html/2503.20481v1#S5.SS1.SSS1)),
and a waiter issues two cycles after the last word is written.

A warp's own shared-memory accesses also use stored nonzero bits, with the raise forwarded.
A load waits at issue for the warp's stores to be served, a store for its loads, and
`fence.sh` for all of them to be in the RAM. Each of the three is a count with a stored
bit beside it, set by the warp's own access as it issues and cleared a cycle after the
count is zero (`drive_shmem_counts` in `src/machine/shmem.cpp`).

## From an instruction to the one that reads its result

There is no bypass around the register file: a result is written into it and read back
out. So an instruction that reads another's register result issues no sooner than

```
 rf.read_window_cycles - 1 + rf.read_latency_cycles + the unit's latency + rf.write_depth_cycles + 1
```

cycles after it. In `nanosm-v0` the read window is 3 cycles, the read takes 2 and the write
2, so the register file's share is 7 whatever the unit:

| unit | its latency | from the profile | cycles to a dependent instruction |
|---|---:|---|---:|
| ALU: the integer instructions, `mov`, `sread`, `ur2r` | 1 | `core.alu_latency_cycles` | 8 |
| FPU: the float instructions, `mul24.u32`, `cvt.pack.f16x2` | 4 | `core.fadd_latency_cycles` | 11 |
| special-function unit: `ex2`, `rcp`, `lg2`, `rsqrt` | 11 | `sfu.latency_cycles` (8), plus 3 because it serves `sfu.lanes` (4) of the 16 lanes a cycle | 18 |

The read window is the cycles after its issue that such an instruction's register reads are
given, and its unit starts when a read in the last of them is out of the RAM
(`issue_to_last_sample` and `issue_to_operands` in `src/timing.hpp`). A bank reads one
register a cycle, so an instruction with two or three sources in one bank reads them in
different cycles of its window, and the unit starts at the same cycle whichever they were:

```
 cycle                  0       1        2      3      4      5
 add r4, r0, r1         issue   r0, r1   .      .      .      operands at the ALU
 fma r5, r0, r2, r4     issue   r0       r2     r4     .      operands at the FPU   (three in bank 0)
```

Issue books the cycles: each read takes the earliest cycle of the window its bank has free,
and an instruction whose reads do not fit the cycles left is refused, it alone, until they
do (`reads_fit_window` and `book_reads` in `src/machine/rf.cpp`, the summary's
`window_refused`). Nothing is held after issue. The words wait for their instruction in the
bank's read pipeline: the RAM's stages, then `rf.read_window_cycles - 1` holding stages
(`booked_operand`). `r2ur` reads its register the same way.

The units that read registers after issue (the shared-memory collect stages, the load /
store unit, `acc.st`) do not go to the register file themselves. Each offers the register
it wants next, one of the offers is picked into a single request register, and the
register file sees that one request: an address and whom the word is for
(`src/machine/rf.cpp` `decide_rf_reads`). The request reads in the first cycle its bank
has no booked read, a cycle after it was picked at the soonest, and the word goes back on
one bus to the unit that asked. A unit that reads several registers offers the next one
while the current one is at the register file, so a `stg.v8` or an `acc.st.v8` still reads
a register a cycle. An `sts` or a `stg` reads its address and then its data. A request
that is denied gets a bubble if a booked read also has the bank in the cycle after the
denial: `rf.read_window_cycles + 2` cycles after the denial, one cycle of that bank that
issue may not book, one such bubble a bank at a time (`drive_rf_read_policy`, the
summary's `read_bubbles`). If the bank is free in that next cycle the request takes it and
no bubble is made. An arithmetic instruction is not
refused for a bubble in its window unless its reads no longer fit beside it: it reads a
cycle later in the window.

A predicate does not go through the vector register file and is nearer. A uniform
register's write is at its port `urf.issue_to_port_cycles` (5) after its instruction's
issue, whichever instruction: the longest of them is `r2ur`, whose vector register is read
through the window. A `usetp` writes no uniform register and is not held to that.

| from | to | cycles |
|---|---|---:|
| an integer `setp` | an instruction masked by its predicate, or a `bra` on it | 6 |
| a `setp.f32` (the FPU's) | the same | 9 |
| a uniform instruction (`umov`, `uadd`, `usread`, `r2ur`, ...) | an instruction that reads its uniform register | 6 |
| a `usetp` | an instruction that uses its predicate (a `bra.uni`, most often) | 3 |

qtxc writes the distance as the stall count of the first instruction (`fadd ... {stall=11}`
followed by its reader), less whatever independent instructions the kernel puts between
the two. Other warps issue in those cycles.

Every instruction that writes a vector register on a fixed schedule is one of these three
delays. `sread`, `mov` and `ur2r` compute nothing and go through the ALU all the same:
issue's write calendar books a result's write port by its delay from issue (window + read +
latency: 6, 9 and 16 here), and each further delay would be one more thing for issue to
check.

## The special-function unit

`ex2` (2^x), `rcp` (1 / x), `lg2` (log2 x) and `rsqrt` (1 / sqrt x), on single-precision
values, four lanes a cycle. One unit serves the four, so they have one timing (the table
above).

What it computes is its own, written out in `src/machine/sfu.cpp`: a table and a quadratic,
in integer arithmetic, so a result is the same bits on every host and in the WebAssembly
build. It is a unit of the kind Oberman and Siu describe ("A High-Performance
Area-Efficient Multifunction Interpolator", ARITH 2005), with that paper's sizes:

```
 x --> reduce --> X (23 fraction bits) --+-- top m bits --> table --> C0 (26b)  C1 (16b)  C2 (10b)
         |                               +-- Xl (the rest) --> Xl x Xl, its top 15 bits = Sq
         | sign, exponent, special cases       S = C0 +- C1 x Xl +- C2 x Sq + bias    (one integer sum)
         +-----------------------------------> cut S to 24 bits, put the exponent back --> result
```

| | reduce | m, table entries | result |
|---|---|---|---|
| `rcp` | X = the significand, in [1, 2) | 7, 128 | S cut to 24 bits in (1/2, 1], the exponent negated |
| `rsqrt` | X in [1, 4): two tables, picked by the exponent's low bit | 6, 64 + 64 | the same, the exponent halved |
| `ex2` | x to fixed point with 23 fraction bits, to nearest: x = I + F, X = F | 6, 64 | S cut to 24 bits in [1, 2), exponent I |
| `lg2` | X = the significand, E the exponent | 6, 64 | E + S (38 fraction bits), rounded once, to nearest even |

The paper gives m, the three widths, the 15-bit square and a bias per function. The rest is
this machine's own choice: each coefficient's bit weight, the bias values, the cut of the
exact square, `lg2`'s sum and rounding, and that `ex2` rounds its argument to the nearest
2^-23 before the table is read (a half goes away from zero, so `ex2` of 2^-24 is
1 + 2^-23). The tables (384 entries, `src/machine/sfu_tables.inc`) are generated and
checked in. No build runs the script, which needs numpy and takes about six minutes:

    python -B scripts/gen_sfu_tables.py            # rewrites src/machine/sfu_tables.inc
    python -B scripts/gen_sfu_tables.py --check    # fails if the file is not what it would write

It is not a real GPU's table, and its results do not match a real GPU's bit for bit.

How accurate it is, measured over every one of the 2^32 inputs of each function against
the correctly rounded result:

| | largest error, in units of the result's last place | floats from the correctly rounded result | correctly rounded | largest relative error |
|---|---:|---|---:|---:|
| `rcp` | 0.9305 | at most 1 | 87.66% | 2^-23.36 |
| `rsqrt` | 1.5745 | at most 2 | 77.90% | 2^-22.99 |
| `ex2` | 1.5860 | at most 2 | 93.98% | 2^-22.77 |
| `lg2`, x outside (0.5, 2) | 1.3288 | at most 1 | 98.67% | 2^-22.61 |
| `lg2`, x in (0.5, 2) | an absolute error of at most 2^-22.90 | | | |

Each is monotonic wherever its function is. Exact: `rcp` and `lg2` of a power of two,
`rsqrt` of a power of four, `ex2` of a whole number. Near x = 1 `lg2`'s result is near zero
and its error is absolute, not relative: `lg2` of 1 - 2^-24 comes out 18% off. A kernel
that needs log(1 + t) for a small t should not take it from `lg2`.

These figures are inside what NVIDIA's PTX manual (PTX ISA 9.5, "Floating Point
Instructions") states for its approximate instructions: `rcp.approx.f32` "maximum ulp error
is 1", `ex2.approx.f32` "2 ulp from correctly rounded result", `rsqrt.approx.f32` a relative
error of 2^-22.9, `lg2.approx.f32` an absolute error of 2^-22 for x in (0.5, 2) and a
relative error of 2^-22 elsewhere. Nothing more is claimed about NVIDIA's hardware: the
paper's authors were at NVIDIA, but no source read for this says which unit a GPU has.

Special cases: a NaN gives the NaN 0x7fc00000. `rcp` of a zero is an infinity of its sign
and of an infinity a zero of its sign. `rsqrt` of a zero is an infinity of its sign, of
+inf +0, of anything below zero NaN. `ex2` of -inf is +0, of +inf +inf, of 128 or more
+inf. `lg2` of either zero is -inf, of +inf +inf, of anything below zero NaN. As everywhere
in the float units, a subnormal input is a zero of its sign and a result below 2^-126 is a
zero.

The unit as a black box, before and now. Before: it took one vector operand and gave `ex2`
or `rcp` of each lane, computed opaquely (the host's `exp2` and a division in double
precision, rounded once), `sfu.latency_cycles` plus its lane groups later. Now: it takes
one vector operand and gives `ex2`, `rcp`, `lg2` or `rsqrt` of each lane, computed by the
table and sum above, exactly as many cycles later as before. Its values are no longer
opaque: the tables and the arithmetic are in the source. Its stages and its timing still
are (a result is computed when the instruction executes and held for the unit's latency),
and two functions were added.

## Issue's loop

Every other long path in the machine runs one way and has a delay in the profile, so a
pipeline stage there moves a number. Issue is a loop: a warp that issues in one cycle must
be able to issue again in the next, so this has to close in one cycle:

```
 stored bits --> ready, per warp --> pick: last warp, else highest ready --> winner --> next stored bits
```

The pick: the warp that issued last issues again if it is ready. Otherwise the
highest-numbered ready warp does. This is the order Huerta et al. ("Dissecting and
Modeling the Architecture of Modern GPU Cores", MICRO 2025) report for NVIDIA: greedy,
then the youngest warp, which is the highest-numbered here. "Last" is one register, the
warp of the most recent accepted instruction. It holds through cycles in which nothing
issues. A warp that has halted stays in it until another warp issues (it is never ready,
so the fixed order decides). At launch it holds 0: until something has issued, warp 0 is
tried first and the fixed order after it. Fetch brings warp 0 its first instruction, so warp 0
issues first in any case unless its first instruction has to wait. Nothing ages a waiting
warp: a low-numbered warp issues only in the cycles every higher one leaves.

Fetch follows the pick: the instruction memory's one 64-bit read a cycle goes to the warp in
"last" if it has room in its instruction buffer (`core.instruction_buffer_entries`, 4 in
`nanosm-v0`), otherwise to the highest-numbered warp with room (`decide_fetch` in
`src/machine/front_end.cpp`). Huerta et al. assume a fetch that follows the warp that issued.
The fallback to the highest-numbered warp is this machine's. A word that lands into a buffer
empty after that cycle's pop sets a per-warp `landed` bit (`step_front_end`), holding that
warp at issue for one cycle so decoding stays outside issue's loop: `fetch_to_issue` is 3
cycles and the earliest taken branch interval is 5 (`src/timing.hpp`). Those waits appear in
the run summary's `front end:` line as `just_landed` beside `fifo_empty`
(`src/machine/trace.cpp`).

Everything issue asks is a register: the warp's own state (stall count, one bit per
depbar, three bits for its shared-memory order, a probe out, asleep, a branch pending, the
`landed` bit), a
credit count for the queue or engine it goes to (one
count per queue and engine, up at issue, down when the unit frees the entry), the write
calendar's entry for the instruction's kind and bank, one write inhibit bit per
register-file bank (set a cycle after a late writer was kept from the bank by a booked
write, not when it only lost the one late write of the cycle to the other bank:
`src/machine/rf.cpp` `drive_rf_write_policy`), and per bank the read
window's cycles already taken (booked by earlier instructions, or a bubble, which enters
from a register). Issue looks at no other unit's decision of the same
cycle. A profile in which two of the ALU, FPU and special-function unit's write delays
differ by exactly one cycle is refused, so that a calendar booking is never looked at in
the cycle after it is made.

What those registers are made from is part of the loop too. A depbar's bit is made from
the counter's stored value alone, and from no completion or raise of the same cycle
(completions come from many places: every write port of the register file, the store
acknowledgements, the memory queues, the accumulator engines). Both a clear and a raise
from zero are therefore seen a cycle late, and an instruction waiting on a depbar its
predecessor raises requires `stall >= 2` (`check_kernel` in `src/qtxc/checks.cpp`,
following [Huerta et al. section 5.1.1](https://arxiv.org/html/2503.20481v1#S5.SS1.SSS1)).
The three bits for shared memory's order are still made from their counts' stored values
and issue's own access, and from no grant of the same cycle.

How deep the loop is has only been mapped, never placed or routed (7-series, LUT6 levels).
The whole loop was mapped with a round-robin pick, which the machine had before this one:
about 12 with the inhibits in the same cycle, 10 with them a cycle late, 8 with the three
stages written by hand, each next-state bit depending on about 550 register bits (so no
mapping could be shallower than 4). Earlier a specimen was mapped
(2026-12-09): the pick alone, sixteen warps and fifteen global busy bits, every piece of
logic written as one LUT, without the logic that prepares a warp's stored bits. It maps at
6 levels with the round-robin pick and at 5 with a greedy one, for 15 more flip-flops (a
copy of which global bits the last warp's next instruction tests, so that "the last warp
can issue" is known early). The specimen's fixed order starts at warp 0, the mirror image
of this pick's. A specimen is not the machine. The simulator models cycles and
cannot see depth; what a hardware build would add (a registered winner, one stored "own
ok" bit and one stored calendar bit per warp, the calendar written a cycle late, those 15
flip-flops) changes no cycle count.

The full loop as the machine now has it is in `rtl/issue.sv` (16 warps, two-bank read
window, depbars, shared-memory order, all eight credit counters, SFU/URF occupancy, write
calendar and inhibit, and the greedy-then-highest pick, each combinational piece written
as one LUT6). `rtl/check_issue.py` maps it with Yosys for 7-series at 2 LUT6 levels to
`ready`, 4 to `grant` and `winner_oh`, and at most 5 to `winner_id` and every next-state
register (2,039 LUTs, 270 flip-flops), and replays simulator port dumps
(`--dump-issue-ports`) in lockstep through `rtl/issue_tb.sv`. Replays of the six
targeted kernels in `tests/issue_rtl_test.cpp` (highest-first fallback, 1-cycle-late
depbar clear, same-bank read-window refusal, the read bubble's filter, control/mbar/engines,
and TMA launch/store)
plus `pipeline_tma`, `diverge`, and `fa32` match the simulator on every cycle. This is a
mapping with a replay and not a placed-and-routed design.

The simulator is written so that it could be hardware: state that takes the clock edge is
a register, a group of registers, a pipeline, a FIFO, a memory or a black box
(`src/machine/reg.hpp` and its neighbours), and each has one writer a cycle.
`python -B -m nanosm --state-report kernels/vadd.launch.py` lists all of it. A sanitizer
(on in the default build) stops a run with `PANIC` when a kernel breaks a rule the machine
does not check, such as reading a register before its write has landed.
