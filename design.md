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

* exists (see [Fetch](#fetch))
* is a fixed-latency ix,
  * and the [RF write calendar](#write-calendar) is available on its return
  * and the [RF read window](#read-window) has space in it for each bank it's asking for
* is a variable-latency ix, and the corresponding variable-latency ix queue has space in it.
* and if it has a uniform parameter, the [uniform RF](#urf) is available.
* and its stall count has reached zero.
* and if waiting on a depbar, that particular depbar is cleared.

The machine uses [stall counts](#stall-counts) and [depbars](#dependency-barriers-depbars) to
enforce RF ordering and prevent race conditions between readers and writers
 (see: [Hazard](https://en.wikipedia.org/wiki/Hazard_(computer_architecture))).
Both mechanisms are handled by the QTX compiler automatically.

### Stall counts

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

### Dependency barriers (depbars)

The depbar mechanism is known as the [scoreboard](https://modal.com/gpu-glossary/perf/scoreboard-stall) in Nvidia terminology.
I avoided calling it a scoreboard so it's not confused with hardware-managed scoreboards in CPU arch.

Depbars are implemented as counters. Waiting for a depbar always waits for a zero value. There are
6 depbars available for each warp. A depbar setter increments it when the ix is issued and decrements
when the operation is done. Current instructions and their depbar firing events:

* a load (lds/ldg) when its data lands in RF
* a store (sts/stg) when its data is committed
* launch (see [Launch shenanigans](#launch-shenanigans))

lds/ldg/sts/stg also fire a "read depbar" when they complete reading their operands.

Instructions can wait for depbars if they depend on any of the events listed above.

An example for depbars:

```
ldg   %w, [%z]
add   %z, %w, %x  ; needs to read %w (ldg load) and write to %z (ldg address)
```

becomes this:

```
ldg r2, [r3] {pred=PT, stall=2, set=sb0, read=sb1, wait=-}  ; fire sb1 when %z is read, sb0 when %w is written
add r3, r2, r0 {pred=PT, stall=0, set=-, wait=sb0|sb1}  ; wait for both depbars
```

Currently the simulator just assigns a counter width that wouldn't be exceeded given current delays.
That's ~6 bits per depbar for the canonical profile but it's not set in stone. Can be changed to
cheap out for real devices later.

### Depbar timing

It takes a cycle to update the counter, so if the waiting instruction is right after the setting
instruction it would see a stale value. qtxc inserts stall=2 for the setter to avoid this. This
matches Ampere behavior. (see Huerta25 section 5.1.1)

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
is a long logic path between the current and the next state of the "ready" flags. This is a famous
problem in out of order processors (see [^3],[^4]).

All in all, the tradeoff is:

* a) Give up on issuing 1 ix/cycle from a single ready warp. Nvidia devices can do this, so giving
up will reduce similarity and impose the wrong optimization challenge on users.
* b) Risk a timing path that may be hard to implement on real hardware. A feedback path is hard
to optimize because the usual tricks don't apply (such as skewing the clock to the target FF)

We take b) there and do our best to optimize the path, because:

* 1/cycle from single warp is rare for soft GPUs. It would be a flex to have the capability.
* This probably won't become an ASIC, and ASICs are more forgiving of long logic paths, so we
only need to care about FPGA.
* An FPGA implementation would likely double pump its BRAMs and DSPs. This means the core needs
to run at half of max DSP clock. On a hobby grade 7-series this is ~150 MHz = 6.6 ns. That would
comfortably fit 6 logic levels.

A Neon agent helpfully hand tuned our current issue core to 5 LUT6 levels in `rtl/issue.sv`.
So we know it is possible. If it doesn't fit for your FPGA and clock regime, well, maybe I just
suck at hardware design and there isn't anything further to do. In any case we can always cheap
out by inserting registers into this loop and drop the ambition of 1 ix/cycle. The machine would
still work, sadly without one of its family jewels.

### Warp scheduling

Each cycle we issue from:

* Last scheduled warp, if available
* A ready warp with the highest warp number

This is simple in hardware and apparently what Nvidia does according to Huerta25[^1].

### Fetch

Even though I didn't model fetching instructions from global memory, there is still some nuance
in getting instructions from a single-port instruction cache especially when trying to issue
1/cycle from a single busy warp.

Currently, every warp has its own buffer of 4 instructions (`core.instruction_buffer_entries`)
This comes from delays between issue to fetch. It's possible to cheap out on this buffer but
it costs single warp issue rate.

### Arithmetic units

This refers to the integer ALU, the FPU and the SFU. They are modeled as pipelines with
fixed latency. The throughput is 1 per lane for ALU/FPU and 1/4 for the [SFU](#sfu).

Beyond that, there is nothing special about them: they are modeled as black boxes with latency
defined in the [device profile](#device-profiles). I deliberately left numerics a bit vague with
the simulator defaulting to Nvidia-like or common behavior. Later implementations can optimize
numerical accuracy against whatever it costs.

### SFU

Note that Nvidia's SFU has variable latency and it uses depbars whereas nanosm uses stall counts
for the SFU instructions. That is subject to change because Nvidia SFU may be shared between SMSPs,
but right now this device is only one SMSP so we never had to care about it.

The implementation is kinda slopped to look like Oberman05 [^2]. I didn't look too carefully into it,
but it should have ~22 bits of precision as described in the PTX manual. If not it needs to be fixed.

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


(to write)

## Tensor core (MMA)


(to write)

## Tensor memory (TMEM)


(to write)

## Load / store unit and global memory


(to write)


[^1]: https://arxiv.org/abs/2503.20481
[^2]: https://acsel-lab.com/arithmetic/arith17/papers/ARITH17_Oberman.pdf
