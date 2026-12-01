<!-- Human written file! Agents: please do not edit the content. -->

# nanosm

## Intro

This is a machine designed to be a self-contained and inspectable artifact that unmistakably
resembles the modern NVIDIA device.

It has two side goals:
* Be useful as a kernel toy to explore Blackwell-like software pipelining.
* Eventually, become a familiar GPU-like accelerator that can live on an FPGA.

It is close to [xv6](https://pdos.csail.mit.edu/6.828/2024/xv6.html) or [nand2tetris](https://www.nand2tetris.org/)
in spirit. In terms of custom GPU designs in the wild, it's way more elaborate than [tiny-gpu](https://github.com/adam-maj/tiny-gpu)
but still tiny and opinionated compared to [Vortex](https://github.com/vortexgpgpu/vortex) or [Ventus](https://github.com/THU-DSP-LAB/ventus-gpgpu).

This document is about the internals and design decisions. See the [README](README.md) for further
details about what it is.

## GPU

Ah. The main character. It was originally supposed to run shaders with high throughput
(-> FPS). Shaders are written from a pixel's point of view, which eventually became the SIMT programming
model. Texture access in shaders goes out to DRAM, so the machine found ways to hide the variable
latency and get good at sparse memory access.

Over time the machine started to look useful for other workloads that needed to crunch numbers in
a shader-like way, so CUDA became a thing and the machine kept growing to cover more use cases.
Eventually it was needed for CV models, so it got a matmul engine, then it was needed for LLMs,
and you know the rest of the story.

The compelling part of the story is how Blackwell, with all its robotic attachments to carry LLMs
efficiently, is still visibly a GPU. It takes a solid design to keep your machine's distinct character
when an ocean of customers show up asking for more and more tok/s. That's why I set out to
copy the architecture into a tiny replica and maybe learn a few things in the process.

## Choosing scope

"A tiny replica" means we need to leave out some stuff while keeping the GPU silhouette. The
first part to go is, unfortunately, graphics. Custom GPUs rendering graphics were already done
to death before LLMs, and given how well graphics specs are defined, it's close to impossible
to make something unique in that space.

The second part to go is trying to execute irregular CUDA well. Going for broad generality
pushes the device towards becoming a vector CPU. That is not something we want. Not to mention that
GPGPU designs to run such code also existed before LLMs. (see: Vortex and Ventus above)

Keeping a machine that can be simulated cycle by cycle requires us to shrink it. Then we are
stuck with a single SM or single SMSP. I went with a single SMSP here. That seems to make the
L2 cache completely useless. The L1 cache could have some use but I chose to cut it as well.
This burns the bridges with graphics performance, but what to do.

So we end up with the robotic attachments from Hopper/Blackwell, which are the async MMA and TMA
engines. Those are typically driven by tile-based kernels written with CUTLASS or CuTe DSL.
Tile kernels need surprisingly few niceties from the CUDA era, mainly atomics and barriers,
and of course we keep the core GPU mechanics such as a SIMT execution model, warp scheduling
and shared memory.

The result is a machine with a neat subset of features that could _plausibly_ run modern
tile-based kernels. Note that "neat" doesn't mean "easy"... it ended up taking several months
*with* AI help to piece a v0 together.

## Device profiles

Given the initial goals, we want our device to be able to take two kinds of shape in terms of design
parameters and constraints such as bus bandwidth, arithmetic latencies etc:

* Canonical profile:
  * Physically plausible
  * Roughly models a target GPU, like [VPR](https://github.com/verilog-to-routing/vtr-verilog-to-routing)'s "Stratix IV-like" profile
  * Presents fun and realistic challenges in a kernel toy
* Implementation-specific profiles:
  * Whatever you ended up with when porting it to a real FPGA.
  * Formed by resource constraints (no more fun...)
  * A HW/SW co-design arena in the future?

Currently the profile includes the parts I anticipated to move in a real device, or the corners
an FPGA version would like to cut etc. You can see [docs/profile.md](docs/profile.md) for what is parameterized.
I expect quite a few changes to that if there is a concrete RTL implementation.

I'm also thinking about adding problem-specific profiles to pose extra challenges.

## QTX

To write later. For now, see the agent-maintained [docs/qtx.md](docs/qtx.md).

## ISA

To write later. For now, see the agent-maintained [docs/isa.md](docs/isa.md).

## Launch shenanigans

The real Nvidia GPU has an advantage in launch that is hard for this device to replicate
without any L1/L2 cache. The host loads some pointers into device memory during launch and
they are used to fetch data from global memory.

In Nvidia, the L1 cache gets a partition that functions as the "constant memory" (CMEM).
CMEM access looks transparent from the programs' point of view. It triggers a fetch from
global memory the first time and returns from cache afterwards. Real GPUs get to
amortize this thanks to their coalescer, L2 and many cores but those are the exact things
we don't have.

The homebrew solution we currently have is this: the TMA unit starts loading parameters/constants
from global memory at launch, and it broadcasts a [depbar](#depbar) for each loaded partition.
This way warps can get started while the load is in progress.

## Internals

Here are all the things we need to wire together:

* [SIMT core](#simt-core)
* [Register file (RF)](#rf)
* [Shared memory (shmem)](#shmem)
* [Atomics unit (RMW)](#rmw)
* [Tensor core (MMA)](#tensor-core)
* [MMA accumulator memory (TMEM)](#tmem)
* [Tile mover (TMA)](#tma)
* [Load-store unit (LSU)](#lsu)
* [Uniform register file (URF)](#urf)

None of those units are super complicated by themselves. The complexity comes from one core
being tasked to juggle resources between the units without deadlocks or starvation.

## SIMT core

This is the issue unit + vector core, often known as the "CUDA core" in Nvidia devices. The vector
core has 16 lanes in the canonical profile.

The core issues (i.e. decides to execute) one instruction (ix) every cycle in program order for each
warp. There is no separate issue for scalar instructions.

It starts many "warps" on the same program, each with an independent context (see: [RF](#rf))
On every cycle it picks one ready warp and issues its instruction. A warp is ready if its ix:

* is a fixed-latency ix, and the write calendar is available on its return
* is a variable-latency ix, and the corresponding variable-latency ix queue has space in it.
* and if it has a uniform parameter, the [uniform RF](#urf) is available.
* and its stall count has reached zero.
* and if waiting on a depbar, that particular depbar is cleared. 

### Stall counts and depbars

The machine uses these two tools to enforce RF ordering and prevent race conditions between
readers and writers (see: [Hazard](https://en.wikipedia.org/wiki/Hazard_(computer_architecture)))

Both mechanisms are handled by the QTX compiler automatically.

Stall counts are inserted when an ix depends on a write by the previous fixed-latency ix.

For example, this QTX code:

```
fadd  %y, %x, %x   ; FPU: the result lands some cycles later
add   %z, %y, %x   ; reads %y
```

turns into this in ASM:

```
fadd r1, r0, r0 {pred=PT, stall=9, set=-, wait=-}  ; after issue, wait 9 cycles for the result to land in r1
add r3, r1, r0 {pred=PT, stall=6, set=-, wait=-}
```

The depbar mechanism is known as the [scoreboard](https://modal.com/gpu-glossary/perf/scoreboard-stall) in Nvidia terminology.
I avoided calling it a scoreboard so it's not confused with hardware-managed scoreboards in CPU arch.
There are 6 depbars available for each warp. Depbars are fired by:

* a load (lds/ldg) when its data lands in RF
* a store (sts/stg) when its data is committed
* launch (see [Launch shenanigans](#launch-shenanigans))

lds/ldg/sts/stg also fire a "read depbar" when they complete reading their operands.

Instructions can wait for depbars if they depend on any of the events listed above.

An example for depbars:

```
ldg   %w, [%z]    ; a load from global memory: who knows when
add   %z, %w, %x  ; reads %w
```

becomes this:

```
ldg r2, [r3] {pred=PT, stall=0, set=sb0, read=sb1, wait=-}  ; fire sb1 when r3 is read, fire sb0 when data makes it into r2
add r3, r2, r0 {pred=PT, stall=0, set=-, wait=sb0|sb1}      ; wait for both sb0 and sb1 because it depends on r2 and r3
```

### Arithmetic units

This refers to the integer ALU, the FPU and the SFU. They are modeled as pipelines with
fixed latency. The throughput is 1 per lane for ALU/FPU and 1/4 for the SFU.

Note that Nvidia's SFU has variable latency and it uses depbars instead. This machine has much
simpler special function units and doesn't care about float64 math so we are currently able
to handle it with stall counts.

Beyond that, there is nothing special about them: they are modeled as black boxes with latency
defined in the [device profile](#device-profiles).

### Write calendar

The issue unit reserves RF write slots in advance for stall counted instructions. In order to
avoid starving other RF writers (ldg, lds, acc.ld) it inserts bubbles when there is a pending
variable latency write. This is probably not how Nvidia does it, but it fits a tiny device better.
See [RF](#rf) for more details.

### Variable-latency instruction queues

Variable-latency instructions go into their respective queue when issued. They are blocked from
being issued if the target queue is full.

Right now there are separate queues for:

* Shmem port A reads (see: [Port A arbitration](#port-a-arbitration))
* Shmem port A writes
* Global memory reads/writes

The following aren't implemented as queues, but they still have credit counters to signal
availability for the issue unit:

* TMA commands
* MMA commands
* TMEM <-> RF commands (acc.ld, acc.st)

(One TODO is to have a common queue that can dispatch to those to make the issue path easier
to handle.)

Currently shmem ordering is handled here as well. Warps need to see their shmem writes in program
order so the issue unit will hold a warp's load until its earlier stores have been served.

<!-- todo: RF reads when leaving the queue -->

### Issue timing and the wakeup-select loop

Issue timing is kind of an Achilles' heel for this design. Actually it's an Achilles' heel for
every design to date that has a wakeup-select loop. See [Palacharla et al. 1997](https://ftp1.cs.wisc.edu/sohi/trs/complexity.1328.pdf) and
also "[Loose loops sink chips (2002)](https://pages.cs.wisc.edu/~markhill/restricted/hpca2002_loose_loops.pdf)".

We want to be able to issue one ix every cycle from a single warp. However, one issued ix
changes the "ready" flag for every other warp because it just took up some resources. So there
is a long logic path between the current and the next state of the "ready" flags. We face a tradeoff:

* a) Give up on issuing 1 ix/cycle from a single ready warp. Nvidia devices can do this, so giving up will
reduce likeness and impose the wrong optimization challenge on users.
* b) Risk a timing path that may be hard to implement on real hardware. A feedback path is one of
the most brutal things in HW design, because the usual techniques to optimize timing don't apply.

We take b) there and do our best to optimize the path. The rationale is this:

* This probably won't become an ASIC, and ASICs are more forgiving of long logic paths, so we
only need to care about FPGA.
* An FPGA implementation would likely double pump its BRAMs and DSPs. This means the core needs
to run at half of max DSP clock. On a hobby grade 7-series this is ~150 MHz = 6.6 ns. That would
comfortably fit 6 logic levels and maybe 7 if low utilization. I generated some RTL prototypes
that seem to hit 7 levels, so it seems possible to squeeze it in.

What if it doesn't squeeze in? It's possible to go down to a single queue for variable latency
instructions or reduce maximum warp count to shave off another level or two.

If it still doesn't fit, well, maybe I just suck at hardware design and there isn't anything
further to do. You can insert a register after ready and drop the ambition of 1 ix/cycle from a
single warp. The machine should still work, sadly without one of its family jewels.

### Warp scheduling

Warps are scheduled in a round-robin way. We issue the next ready warp after the "head pointer"
and move the ptr to the next slot after the issued warp. Nvidia does this differently:
they issue the last issued warp if available, earliest PC ("youngest") otherwise.

## Register file (RF)

The RF is the per-lane scratchpad (one vector lane can't read others' registers). Currently it is
hardcoded to three 1R 1W banks, so register r lives in bank r % 3 and only one register can be
read from a bank in a single cycle. That is subject to change because it's neither Nvidia nor
is easy to fit on an FPGA.

Warps get their dedicated RF slices just like vector lanes. This way their RF dependencies are
completely decoupled. Right now they share the RF equally and a lower warp count in the launch
config results in more registers for each warp.

PTX has a `setmaxnreg` directive to change each warp's RF share, but that's a TODO for us currently.

### RF port arbitration

RF has input/output connections to pretty much everything else in the machine, so "who uses
RF port X this cycle" is something we need to handle.

The main way to mediate access is the [write calendar](#write-calendar). We only issue fixed-latency
instructions if their write slot is guaranteed when they return. However, variable latency
instructions need to use the RF too. They use staging buffers at the end of their queue and wait
for ports to be available. The issue core inserts bubbles on purpose to avoid starving them.

In particular, if a variable-latency instruction cannot use a port because it's occupied, it
sets the "inhibit bit" for that bank. Issue refuses instructions that would use that port and
a bubble gets inserted.

This is likely *not* how Nvidia does it. According to Huerta25 [^1], fixed latency instructions
arrive through a result queue in Ampere, and they can get forwarded to later instructions that
want to read them. That is not happening on an FPGA. Not only the result queue would make us
run out of flip flops, the wide muxes to forward the results would choke the router.

I think this approach is OK in terms of modeling because who in the world would depend on the
result queue for kernel performance. This way works and lets different engines use the RF just
as well.

## Shared memory (shmem)

The shared memory is a common scratchpad that can be addressed by any warp or thread. It is
byte addressed and has a number of banks (typically equal to number of lanes) that can be read
or written in parallel.

Our shmem is hardcoded to have 2 read and 2 write ports. This is a very FPGA minded decision:
ports are more expensive in ASIC compared to FPGA. In any case, it lets us simplify shmem port
arbitration and have an easier time reasoning about TMA/MMA bandwidth.

The current port allocation is:

* Read port A: shared between lds, RMW and TMA store operations.
* Write port A: shared between sts and RMW.
* Read port B: Reserved for [MMA](#mma) operations.
* Write port B: Reserved for [TMA](#tma) load operations.

### Bank conflicts

This is the most written about GPU subject in the universe. If all your reads land in one bank
you have to wait for the bank to finish reading your request.

For the machine, the fact that the read may come back in several cycles means there has to be
a buffer to store it into, and the buffer can be busy, and now whoever wants the buffer has
to check if it's in use, and so on and so forth. We tank all of this complexity so the user
can make their warps talk to each other.

### Port A arbitration

Port A is shared between multiple engines. When an engine starts a transaction (picks up the
buffer to read/write) it doesn't get preempted. There is one staging buffer for Read A and Write A.

Read A priorities:
* RMW waiting to read
* Round-robin between TMA store and lds

Write A priorities:
* RMW waiting to write
* sts

Read A and Write A currently have separate [queues](#variable-latency-instruction-queues). This
may be too luxurious. Subject to change.

Write A can be paused between an RMW read and RMW write to enforce atomicity.

### Port B

Now, this is not known to exist on Nvidia, but I had to introduce it for the sake of my own
sanity. MMA operand reads and TMA loads cause a lot of problems if stuck in a queue.

[MMA](#mma-tensor-core) needs maximum read bandwidth to saturate the expensive tensor core.
That means the memory access needs to be pipelined, but there is a buffer with a state machine
on port A, so we bypass that, and then how do others read shmem while MMA is in progress, they
probably don't or we introduce some convoluted machinery to insert bubbles, but we don't even
know how many bubbles to introduce. Ugh.

[TMA](#tma) loads come through a long pipeline from DRAM that cannot easily apply backpressure.
If someone is holding up port A and the TMA load has bank conflicts, the DRAM pipe will back up
and we don't have caches in front of it to help with that. Then we either need a giant FIFO or
some kind of per-bank arbitration which would quickly get out of hand.

Can't we make it work with only port A? Maybe. It is not physically impossible. But Port B is
plausible on an FPGA and saves a lot of complexity.

## Atomics and barriers (RMW)

If we are going to run software pipelined kernels we need a way to communicate between warps and
all the different engines. That is handled by barriers and atomic ops.

Both are handled by a "read-modify-write" (RMW) engine implementing [operations](https://en.wikipedia.org/wiki/Read%E2%80%93modify%E2%80%93write) everyone has seen
in their microarchitecture class. We have one engine for the entire device. Therefore, both
atomic ops and barrier ops are warp-uniform, i.e. all of your lanes need to be active to issue
them. That's different from Nvidia but it didn't seem to break anything.

Atomic ops consist of `atom.{add,and,xor,exch}.uni`. Each does what you expect from it. The RMW
pauses all shmem stores while its operation is underway.

Our atomics only exist in shmem because there isn't anyone in the outside world to sync with using
gmem atomics.

### The barrier (mbar)

A barrier (mbarrier in Nvidia, mbar here because reasons) is an 8-byte value sitting in shared
memory. It looks like:

```
[phase] [valid] [expected arrivals] [remaining arrivals] [tx_bytes]
0       1       2                   17                   32       64
```

This implements something like Java's [phasers](https://docs.oracle.com/javase/8/docs/api/java/util/concurrent/Phaser.html),
but it also has tx_bytes for TMA to use it. I searched for it but couldn't find a widely used
CS term for this kind of reusable barrier with numbered phases and an option to arrive without
waiting. Nvidia added it starting with Ampere. Maybe some principal engineer at Nvidia really
liked phasers. Who knows.

The mbar is typically used like this: you set your expected arrivals once at the start, then
you wait on a certain phase with `try_wait` (called "parity"). If current phase != parity it
skips the wait. If `phase = 0`, `mbar.try_wait 1` will fall through and vice versa.

If we decide to wait, the warp goes into a wait slot with the mbar address and starts sleeping.
(shmem addresses are small so it's ok to have a bunch of comparators for this)

Note that we added an actual hardware sleep here. It's not a spin lock! Well, there is a timeout for
`try_wait` but it's 64K cycles in the canonical profile so it never times out in practice (matches
Nvidia).

Other warps can arrive at the barrier. When remaining arrivals = 0 and tx_bytes = 0, the RMW "flips"
the barrier: it resets remaining arrivals from expected arrivals, flips the phase bit and wakes
up any sleeping warps in the wait slots with matching mbar address.

### Mbar gotchas

One common question is why one would wait on a certain phase instead of just waiting in general.
That is to cover the case where you start `try_wait` *after* the barrier has flipped. Since there
is a phase bit you would see that it already flipped and you don't need to actually wait.

Now you could ask: what if it flipped twice before I started waiting? That's called the
[ABA problem](https://en.wikipedia.org/wiki/ABA_problem). Unfortunately the hardware don't handle that.
Neither does Nvidia. The usual defense in software is having a two barrier handshake.
It's a bit tricky. To cite `fa32.qtx`:

```
// softmax warp
mbar.try_wait p1, [%s_ready], %block  // wait for S ready from tensor core
// [...] compute P
mbar.arrive [%p_ready] // flip "P ready"

// matmul warp
mbar.try_wait p1, [%p0_ready], %prev_parity  // wait for P ready from softmax warp
mma.async ...
mma.commit [%s0_ready]  // flip "S ready"
```

This is a way to "ack" before each flip so one warp can't flip the barrier several times.
A further question: how do the warps get past the first `try_wait`? Because the barrier is initialized
to phase=0 and the first `try_wait`s are set to wait on parity=1 so they fall through. Please don't
be mad at me. This is exactly [how CUTLASS does it](https://github.com/NVIDIA/cutlass/blob/main/include/cutlass/pipeline/sm90_pipeline.hpp) for Hopper.

Another question I kept having was why does the phase bit keep going back and forth instead of
just stopping after one flip. That seems to be providing the reusability in a loop.
All in all you could have a different barrier impl for your GPU. Nvidia didn't have this before Ampere.

The `tx_bytes` part didn't even exist in Ampere. It came with Hopper. What it does in nanosm is this:
the TMA warp calls `mbar.arrive.expect_tx` to arrive *and* bump tx_bytes. Then the barrier is being
held up only by `tx_bytes`. The TMA engine reduces `tx_bytes` with each new tile that lands. When
`tx_bytes == 0` the barrier flips as described above.

`tx_bytes < 0` does not flip a barrier. It just means the TMA arrived before the barrier arrived.
When the `arrive.expect_tx` comes with the expected byte count it should flip properly. If it never
flips properly the sanitizer will complain at the end of the program.

### Using the mbar

To create a barrier either use the `.mbar` directive or `mbar.init`. `mbar.init` currently needs a
`fence.sh` after it (subject to change)

To wait on a barrier, `mbar.test_wait` (doesn't need wait slot) or `mbar.try_wait`.

To arrive on a barrier, `mbar.arrive` from SIMT, `mbar.arrive.expect_tx` to let TMA arrive on it,
or `mma.commit` to let MMA arrive on it.

Both `mbar.arrive` forms have "release" semantics (same with Nvidia). That means they wait for
all synchronous loads/stores to complete before arriving. You can use `mbar.arrive.relaxed`
to skip waiting for loads/stores.

## TMA

<!-- PROMPT (from claude, 2026-11-29): THE TMA. Checked against src/machine/tma.cpp,
     tma_ports.cpp and src/tma_descriptor.hpp.

     - It copies a tile between global and shared memory without a warp touching the data.
       1 to 4 dimensions. A descriptor (64 bytes in shared memory, a `.param desc`, built in
       the launch script) says what the tensor is: base, dimensions, strides, the tile's
       size, the element size, the layout (dense or swizzle64) and whether it is transposed.
       The instruction says which tile, which buffer, which barrier.
     - A queue of 4 commands (tma.queue_commands); one walks at a time, oldest first, a
       32-byte sector at a time; 16 sectors may be in flight (tma.sector_credits).
     - A load: a request to the memory controller (the TMA and the load / store unit take
       turns on one request channel), the sector comes back, and a "placement" writes it
       into shared memory through write port B, already shuffled into the layout. Elements
       outside the tensor are written as zero.
     - A store: the source is read through shared memory's read port A into a store
       register, goes out through the egress FIFO it shares with the warps' stores (the
       TMA first), and on to memory.
     - Done means: a load's bytes come off its barrier when the tile has landed in shared
       memory. A store's when the tile has LEFT shared memory, which is before it is in
       global memory. RFC20 gives a store a depbar for "in global memory"; NVIDIA has the
       same two waits (cp.async.bulk.wait_group and its .read form).
     - Its coordinates are uniform registers read over several cycles, which holds other
       readers of the uniform file meanwhile.
     - The launch uses it: the kernel's .param / .mbar / .data lines are copied in by the
       TMA queue's first command while the warps already run. (In "Launch shenanigans"
       this is called an epilogue; it happens at the start.)
     - The bus is one bus, one direction at a time, 4 bytes a core cycle in the canonical
       profile. Every kernel so far is limited by it.
     Delete this prompt when the section is written. -->

(to write)

## Tensor core (MMA)

<!-- PROMPT (from claude, 2026-11-29): THE TENSOR CORE. docs/tensor-core.md has the
     mechanics with measured numbers; this section can be the why.

     - The physical core is 4 x 4 x 8: one step is 128 multiply-adds, one step a cycle. A
       command (m32n64k8, m64n64k8) is walked in steps: 128 and 256 of them.
     - Operands are fp16 tiles in shared memory, read on read port B, one bank round a
       cycle. A step that starts a new block of 4 rows of A needs two rounds: 136 cycles of
       reading for m32n64k8's 128 steps.
     - Results are fp32 in tensor memory, 14 cycles behind the reads.
     - Why asynchronous: the warp issues the command and goes on; this is Blackwell's
       tcgen05 shape (accumulators in their own memory), not Hopper's wgmma (accumulators in
       registers). Two signals: its depbar comes down when the operands have been read (the
       tiles may be refilled); mma.commit arrives on a barrier when the results are in.
     - Why there is no precise wait for "operands read" (cimbo, 2026-11-29): the party
       that cares whether a matmul is finished is typically another warp, and it gets the
       commit's barrier. The issuing warp cares whether it can issue the next matmul, and
       the queue gates that at issue by itself. Results trail the operand reads by only
       14 cycles, so waiting for the commit's barrier before refilling the tiles costs
       next to nothing; a second fence or a second depbar would be extra steps for no
       reason. (`wait` and `halt` still cover the depbar. No shipped kernel waits on it
       alone: fa32 uses commit barriers throughout.)
     - The queue holds 2 commands, a commit counts as one, and it is one queue for the
       whole machine.
     - The swizzle64 layout is for it: the same 16-byte piece of any 4 neighbouring rows
       lands on 16 different banks, so a step's operands are one round.
     - The arithmetic is not IEEE: each step sums 8 exact products and the accumulator in
       a 25-bit window below the largest exponent, cut toward zero, never rounded. Why
       you chose that (cost? determinism?) is yours to say; docs/tensor-core.md shows what
       it does to numbers.
     Delete this prompt when the section is written. -->

(to write)

## Tensor memory (TMEM)

<!-- PROMPT (from claude, 2026-11-29): TENSOR MEMORY. Checked against the profile and
     src/machine/tensor_core.cpp.

     - 8,192 fp32 words (16 banks of 512). It holds the accumulators: four m32n64 results
       or two m64n64. It is the kernel's, like shared memory; qtxc places `.tmem` objects.
     - Only the tensor core writes results into it. A warp reaches it with acc.ld and
       acc.st, a row per lane: lane l gets row l. One engine each; an engine moves one
       column of 16 words a cycle, so the .v8 forms (8 columns into 8 registers) take 8.
     - Where a word is stored depends on the row length, so the reader must name the
       writer's words-per-row.
     - Why a separate memory at all: a result goes from the tensor core to a register only
       when the kernel asks, without passing through shared memory. It is what Blackwell
       does (tcgen05 and TMEM), and it keeps shared memory's ports for operands.
     Delete this prompt when the section is written. -->

(to write)

## Load / store unit and global memory

<!-- PROMPT (from claude, 2026-11-29): THE LSU AND GLOBAL MEMORY. Checked against
     src/machine/lsu.cpp and gmem.cpp. The "Internals" list above links to #lsu and no
     such section exists yet.

     - Every warp's ldg / stg (and .v8, .uni) goes through one queue (4 entries), 2
       commands active. A command reads its address and data registers AFTER issue through
       whatever register-file read ports are free: that is the read depbar.
     - No coalescer: every lane of a scalar ldg or stg is its own 32-byte sector request.
       ldg.v8 / stg.v8 move the sector's eight words to or from eight registers, which is
       how a kernel streams.
     - No L1, no L2: every access goes to memory. A load takes about a hundred cycles at
       best in the canonical profile (gmem.latency_dram_ticks 50, at half the core clock)
       and a few hundred in a busy kernel; the bus moves 4 bytes a core cycle and every
       kernel so far is limited by it. This is the price of "Choosing scope" above, and worth saying so.
     - The memory controller is a placeholder that serves its queue in order. Nobody
       decided that order should be a promise, and an HBM board would not give it
       (independent ports, no order between them). trash/rfc20.md proposes what a kernel
       may rely on instead: a warp sees its own stores; between warps only a barrier; with
       the TMA an explicit wait; acknowledgements as the point of truth, in place of the
       L2 NVIDIA has and we do not.
     Delete this prompt when the section is written. -->

(to write)

<!-- PROMPT (from claude, 2026-11-29): THREE SMALLER GAPS, each wants a short section
     where you see fit.

     BRANCHES AND DIVERGENCE (under "SIMT core"). No prediction: nothing of a warp issues
     until its branch has resolved (2 cycles when it falls through, 4 when taken). bra.uni
     moves the whole warp. `@p bra` is a divergent branch: a stack of (mask, pc) per warp, 8
     deep, the pre-Volta way (ssy pushes, sync pops), and one pc per warp. qtxc writes the
     ssy / sync for four shapes, so an author types the branch as in PTX. Divergent code is
     correct and slow on purpose; `@p` on the instructions is the fast path. Why pre-Volta
     and not per-lane pcs is your decision from the summer.

     QTX (the stub near the top). The compiler owns the stall counts and the depbars, names
     the registers and lowers divergent branches; the scheduled assembly is a text a person
     can read and edit ("asm is supposed to be at some point hand writable too like .s");
     a kernel carries its profile's fingerprint so a schedule never runs under other
     timings. No repeat construct, by decision. docs/qtx.md is the manual, and docs/isa.md
     now exists for the ISA stub's link.

     THE SANITIZER. On by default; it stops a run with PANIC, a cycle and a pc when a kernel
     breaks a rule the machine does not check. It is thorough for registers and for the
     launch, and a net with holes for memory handed between warps and engines (the audit in
     trash/ordering-audit/). Worth a paragraph so nobody mistakes a passing run for a proof.
     Delete this prompt when the sections are written. -->

# ignore below this!!! old content

## Uniform register file (URF)

I thought URFs are against the GPU spirit and fought hard to not add it, but unfortunately it
made it in.

Every warp has its own section of URF. There aren't any variable latency writes for the URF,
so it doesn't need a write calendar. Some bureaucratic instructions (TMA, MMA, etc.) read their
operands in several rounds and block issue for URF-reading instructions in the process.

## Shared memory (shmem)

## RMW and barriers

todo

## TMA

Just a TMA with 4 dimensions. Too bored to explain it in detail.

## MMA (tensor core)

goes biong biong with dot product engine and walks over the big tile wheee

## TMEM

probably requires more explanations

--- old material (ignore below this, probably outdated)

## MMA (tensor core)

`mma.async[.init] ACC, [rA], [rB]` captures two uniform shmem byte addresses and autonomously
walks the profile-static M,N,K shape in K/N/M order using the physical core shape. Both inputs
are fp16; each output uses ascending-kk fused accumulation into fp32 tmem. `.init` starts the
command from zero. The canonical 64x64x8, 4x4x4 profile uses RFC05's 64-byte-aligned XOR layout;
`dense` is retained as a profile-fingerprinted diagnostic layout and unsupported XOR shapes reject.

Physical input steps use shmem port B only. Distinct 32-bit words per bank determine conflict
rounds (same-word half accesses broadcast); the canonical XOR footprint is one round. Result
records are finite and retire to the targeted coarse tmem bank after `result_latency_cycles`.
A matching in-flight output block causes an explicit recurrence bubble. Adjacent commands may
feed while an older tail retires; there is no implicit command-boundary drain.

The attached depbar clears after the final input step, meaning operands consumed rather than
results ready. `mma.commit [rM]` is an ordered queue marker which presents one ordinary mbar
arrival only after all earlier tmem writes retire. MMA and acc.ld/st exclude one another on the
same coarse bank, including outstanding result writes; queued commands do not claim ownership.
Queue depth, initiation interval, result latency, logical/core shapes, and layout are in the
device profile and fingerprint.

## acc.ld (accumulator load)
- Load-shaped warp instruction, NONDESTRUCTIVE (pure read — two-pass softmax is legal): accumulator → RF
  ONLY, row-per-lane (makes softmax shuffle-free), variable latency, completes via dep-barrier. Epilogue
  applied in flight: none / scale / exp LUT / convert.
- Example: `acc.ld.exp r8, acc0, bias=r4, db=4` — lane m receives exp(S[m,:] - bias[m]) streamed over the
  tile; dep-barrier 4 clears at the last beat. A load that reads the accumulator and applies an op.
- accum→shmem = acc.ld + sts through the RF (tmem→smem doesn't exist as a datapath on blackwell either).

## memory
- Movement graph, 4 edges: (1) tma gmem⇄shmem (2) operands shmem→engine (3) acc.ld accum→RF (4) lds/sts.
- One writer type per structure: shmem{tma, sts} accum{mma} rf{alu, ldg, acc.ld} gmem{stg, tma-out}.
- shmem: banked, deterministic conflict serialization. No queues needed — FIFOs never create fence
  obligations, only second paths do. Access paths are the Shmem section's ports: A = SIMT + DMA + RMW,
  B = MMA.
- gmem: uncached, ldg/stg kept. Vocabulary: SECTOR = 32B aligned unit; REQUEST = one sector in the
  controller queue; BEAT = one bus cycle (a sector transfers in ceil(32/B) beats). Sector rule: a warp
  access becomes one request per unique sector touched; broadcast load = 1. Multiple lanes in one stg
  writing the same 32 bit word PANIC before the command enters the controller. No L1/L2: locality is
  software's job. 1 outstanding ldg per warp.
- Current first controller is the honest placeholder: finite sector capacity, fixed ready latency,
  FIFO selection and one shared fixed-width bus. A command admits all of its sectors atomically or
  structurally stalls; a command bigger than the whole controller PANICS. Replacing FIFO/fixed-ready
  with the bank/row policy below must not change coalescing, request shape, bus beats or depbar semantics.
- Core cycle is the simulator master time. Integer core_clock_hz and dram_clock_hz in the device
  profile drive a rational phase accumulator, which may produce zero, one or several DRAM ticks in
  one core cycle. Controller ready latency and bus bytes are per DRAM tick; instruction latencies,
  stall counts, issue, RF and on-chip engines remain in core cycles. No floating-point time.
- atomics: the CUDA menu (add/sub/min/max/and/or/xor/exch/cas u32/s32 + f32 add); old value returns via
  dep-barrier. shmem = globally blocking RMW engine on port A; gmem = atomic station at the controller
  (read beat + ALU + write beat, per-address ordered).
- gmem is a DRAM-controller-like model — structurally honest, numerically fictional: published
  addr→(bank,row,col) mapping; per-bank open row + busy-until (L_hit / L_miss declared); controller queue
  capacity Q; FR-FCFS with deterministic tie-breaks (hits > misses, reads > writes until write-queue
  watermark, oldest, request-id); shared bus = bandwidth bottleneck; read/write turnaround penalty;
  optional deterministic refresh. Wall: no bank groups / command timing / channels / ECC. Ordering:
  out-of-order service but PER-ADDRESS ordered (write-queue forwarding); on-chip paths remain true FIFOs.
  NO stochastic noise, ever. Trace: per-bank tracks, row hit/miss coloring, turnaround marks, queue depth.
- tma: blessed-tile bulk copy. Request form: trash/rfc01.md (closed, synced here). 64B shmem descriptors, rank 1-3; the
  instruction carries a descriptor address and one coordinate-register-group base. OOB =
  zero-fill reads / dropped writes; transpose-at-load for K.
  Engine queue depth: CONFIGURABLE, default 1 (ISA-invisible knob, same as the mma engine's).
  No cp.async analog: irregular gmem→shmem staging goes through the RF, deliberately.

## sizing
- Jurisdiction (subject to change): absolute sizes are FPGA (fit 7-series: DSP→tile, BRAM→srams, clock);
  ratios are nvidia-shaped (declared gmem ≈ 2-4 B/cyc, few hundred cycles latency).
- ONE canonical device profile, published as a datasheet. Configurable in emu2 (designer), fixed for users.
  The ground truth is profiles/nanosm-v0.json; unit-bearing names distinguish core cycles from
  DRAM ticks.

## implementation
- Launch is only initial state: encoded kernel words, active warp count, sparse shmem image and sparse
  gmem image. Memories are zeroed, image segments are applied in order before cycle 0, then warps start
  at pc 0. Tooling currently serializes this as self-contained nanosm-launch-v0 JSON with hex words
  and byte strings. The format is not architectural; loading it produces the same Launch struct.
- Demo launch state is authored in a Python file beside the qtx kernel. Python calls the simulator
  in-process through a memory-only C ABI; it does not spawn the command-line runner. A self-contained
  launch JSON may be emitted for replay, but it is a transport artifact, not competing ground truth.
- Bookkeeping (mbar words, dep-barriers, counters) is tracked as state, never as a busy resource.
  Mbar try-wait slots are the exception: they are a profile-sized device, and an instruction stalls
  structurally when every slot is occupied.
- Kernel completion: every warp halted, DMA/MMA/RMW engines idle, controller queues (including the
  write queue) drained. The harness reads gmem only after this, so a trailing fence.g is hygiene,
  not load-bearing.
- Counters: every resource accounts every cycle, mandatory stall reasons, attribution sums to total (a test).
- Trace is typed at the event source (`issue`, warp state, depbar, shmem request, gmem command/sector/bus,
  queue depth), never reconstructed from rendered debug strings. Constant-size summary counters are
  always on. Perfetto/Chrome JSON capture is opt-in, repeated warp states become duration intervals,
  bus beats are debug-only, queue counters emit only on change, and a hard event limit emits an
  explicit truncation marker. Scheduler attribution sums to cycles; warp attribution sums to
  cycles * active_warps.
- No traps: every error PANICS deterministically (pc, reason, cycle, full state) — hazard violation, mbar
  misuse, OOB (incl. shmem, no wrapping), misalign, stack overflow, cycle cap (the whole sandbox).
- Initial state = FF reset: all architectural state zeroed; gmem = the loaded image.

[^1]: https://arxiv.org/abs/2503.20481
