# The device profile

*Written by models from the code, and checked against it by other models. The pages a person wrote are `README.md` and `design.md`.*

A device profile is one JSON file that gives the machine its sizes and delays. The
compiler, the assembler and the simulator all read the same file, so a kernel is scheduled
for the machine it will run on. A kernel carries a stamp of the profile and of the
instruction set's revision, and a machine with another profile refuses it.

`profiles/nanosm-v0.json` is the canonical profile: the machine a newcomer should expect.
Its numbers were chosen for kernel authors first; a profile for a particular FPGA would
make several of them smaller. Each field is described where it is declared, in
`src/profile.hpp`, and `validate_device_profile` (`src/profile.cpp`) states which
combinations are refused. An unknown field is refused too.

Delays in the core are counted in core cycles. The memory controller counts in DRAM ticks.
The "canonical" column is the value in `nanosm-v0.json`.

## The core

| field | canonical | what it is |
|---|---|---|
| `lanes` | 16 | lanes in a warp |
| `core.warps` | 16 | warp slots; a launch may start fewer |
| `core.clock_hz` | 1 GHz | the core clock, only used against the DRAM clock |
| `core.alu_latency_cycles` | 1 | register stages of the per-lane ALU |
| `core.fadd_latency_cycles` | 4 | register stages of the per-lane FPU (`fadd`, `fsub`, `fmul`, `fma`, `fmax`, `fmin`, `cvt.pack`, the float compares, `mul24.u32`; `ex2`, `rcp`, `lg2` and `rsqrt` are the special-function unit's) |
| `core.instruction_buffer_entries` | 4 | decoded instructions a warp's instruction buffer can hold (1..16); four sustains one issue a cycle for a lone warp |
| `core.divergence_stack_entries` | 8 | entries of each warp's divergence stack; 0 means no `ssy` / `sync` |
| `core.launch_flags` | 4 | how many of a warp's six depbars the launch may use to signal that the kernel's `.param` / `.mbar` / `.data` lines have arrived |
| `sfu.lanes` | 4 | lanes the special-function unit serves per cycle; a warp's `ex2`, `rcp`, `lg2` or `rsqrt` occupies it for lanes / this many cycles |
| `sfu.latency_cycles` | 8 | its register stages, the same for its four functions. What it computes is not in the profile: `src/machine/sfu.cpp` and its table ([machine.md](machine.md#the-special-function-unit)) |

Two of the ALU, FPU and special-function unit's write delays may not differ by exactly one
cycle (`docs/machine.md`, "Issue's loop").

## Register files

| field | canonical | what it is |
|---|---|---|
| `rf.banks` | 2 | banks of the vector register file; register `r` is in bank `r mod rf.banks`, and a bank reads one register a cycle |
| `rf.rows_per_bank` | 512 | rows per bank, one lane-wide register each. A warp gets `banks x rows_per_bank / warps` registers, at most 256: 64 at sixteen warps, 128 at eight |
| `rf.read_ports_per_bank` | 1 | distinct registers one bank serves per cycle. It must be 1 |
| `rf.write_ports_per_bank` | 1 | writes one bank takes per cycle |
| `rf.read_latency_cycles` | 2 | from a read's address to its value |
| `rf.read_window_cycles` | 3 | the read window: the cycles after its issue that a fixed-latency instruction's register reads are given, one register of a bank in each, so an instruction may have that many distinct sources in one bank. 2 or 3. Its result is that much later (`docs/machine.md`, "From an instruction to the one that reads its result") |
| `rf.write_depth_cycles` | 2 | from a write at the port to the RAM |
| `urf.registers` | 32 | uniform registers per warp |
| `urf.read_latency_cycles` | 1 | from a uniform read's address to its value |
| `urf.write_depth_cycles` | 1 | from a uniform write at the port to the RAM |
| `urf.alu_latency_cycles` | 1 | register stages of the uniform ALU |
| `urf.issue_to_port_cycles` | 5 | every uniform writer presents its result this long after issue. At least the longest of them: `r2ur`, 1 + (`rf.read_window_cycles` - 1) + `rf.read_latency_cycles` |

## Shared memory and barriers

| field | canonical | what it is |
|---|---|---|
| `shmem.bytes` | 65,536 | size |
| `shmem.banks` | 16 | word-wide banks; lanes that hit one bank in one access are served in turns |
| `shmem.read_queue_entries` | 4 | loads and barrier probes waiting after issue |
| `shmem.write_queue_entries` | 4 | stores, barrier changes and atomics waiting after issue |
| `shmem.writeback_entries` | 2 | loaded words waiting for a register-file write |
| `shmem.port_a_depth` | 2 | from a grant to the RAM |
| `shmem.read_latency_cycles` | 2 | from the RAM to the words at the port |
| `shmem.rmw_compute_cycles` | 2 | the read-modify-write engine's stages (barrier updates, atomics) |
| `sync.mbar_wait_slots` | 16 | warps that may sleep in `mbar.try_wait` at once; warp `w` uses slot `w` |
| `sync.mbar_try_wait_timeout_cycles` | 65,536 | how long a `try_wait` sleeps before it gives up |

## Tensor core, tensor memory, TMA

| field | canonical | what it is |
|---|---|---|
| `mma.shapes` | m64n64k8, m32n64k8 | the matmul shapes this device has instructions for |
| `mma.core_m`, `core_n`, `core_k` | 4, 4, 8 | the physical core: a step of this size is one cycle's work, so these set the rate (in this profile a step that starts a new block of A rows takes two cycles to read its operands: [tensor-core.md](tensor-core.md), "How long a matmul takes") |
| `mma.queue_commands` | 2 | matmul commands waiting |
| `mma.result_latency_cycles` | 8 | from a step entering the core to its results |
| `mma.layout` | swizzle64 | how operand tiles lie in shared memory (`dense` is an unswizzled baseline) |
| `mma.numeric_model` | fp16_raw_window25_rz_v1 | the arithmetic model of the core |
| `tmem.fine_banks` | 16 | banks of tensor memory |
| `tmem.words_per_fine_bank` | 512 | words per bank: 8,192 fp32 accumulator words in all |
| `tmem.max_vector_width` | 8 | read from the file and range-checked; nothing else uses it |
| `tmem.port_depth` | 2 | from a request to the RAM |
| `tmem.read_latency_cycles` | 2 | from the RAM to the words |
| `tma.queue_commands` | 4 | TMA commands waiting. Also how many `tma.store`s may be unacknowledged by memory at once; the next one waits at issue |
| `tma.sector_credits` | 16 | sectors the TMA may have outstanding at once |
| `tma.store_sector_registers` | 1 | sectors of a store read from shared memory and not yet sent |
| `tma.walker_start_cycles` | 2 | stages between a command's descriptor arriving and its first address |

## Global memory and the load / store unit

| field | canonical | what it is |
|---|---|---|
| `gmem.bytes` | 1 MiB | size |
| `gmem.sector_bytes` | 32 | the unit every request moves |
| `gmem.dram_clock_hz` | 500 MHz | the memory controller's clock |
| `gmem.bus_bytes_per_dram_tick` | 8 | the data bus: 4 bytes per core cycle at the canonical clocks |
| `gmem.latency_dram_ticks` | 50 | from a request to its data |
| `gmem.turnaround_dram_ticks` | 0 | idle ticks when the bus changes direction (0: this is one core among many on the bus) |
| `gmem.queue_sectors` | 64 | sectors outstanding at the controller at once |
| `lsu.active_commands` | 2 | `ldg` / `stg` commands being served at once |
| `lsu.queue_entries` | 4 | global-memory instructions waiting after issue |
| `lsu.load_group_lanes` | 4 | lanes of an `ldg.v8` written to the register file together |
| `lsu.store_group_lanes` | 16 | lanes of a `stg.v8` read from the register file together |
| `lsu.read_streams` | 2 | must be 2 |
| `lsu.pluck_words_per_cycle` | 2 | words per cycle between the unit's FIFOs and its buffers |
| `lsu.ingress_sectors`, `egress_sectors` | 8, 16 | FIFO sizes toward the core and toward the bus |
| `lsu.ingress_latency_cycles`, `egress_latency_cycles` | 1, 1 | the FIFOs' write-to-read delay |
| `lsu.sectors_in_flight` | 16 | scalar and uniform requests outstanding at once |

## Changing one

Copy `nanosm-v0.json`, change a number, and pass the copy with `--profile` to a launch
script (`kernels/vadd.launch.py --profile my.json`) or as the first argument of `qtxc`.
The kernel is compiled for that profile, so stall counts and register numbers follow.
