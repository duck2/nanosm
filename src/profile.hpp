#pragma once

#include "isa.hpp"
#include "layout.hpp"

#include <stdint.h>
#include <stdexcept>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace nanosm {

class ProfileError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The device profile (docs/profile.md): one is read by qtxc, qtxas and the simulator. The core's
// delays are in core cycles, the memory controller's in DRAM ticks.
struct DeviceProfile {
    std::string name;
    uint32_t lanes = 0;
    uint32_t rf_banks = 0;
    // Warp slots (core.warps). A launch may not ask for more warps.
    uint32_t core_warps = 16;
    // Entries of each warp's instruction buffer, in fetch packets
    // (core.instruction_buffer_packets). A packet is two instruction words.
    uint32_t core_instruction_buffer_packets = 2;
    // Entries of each warp's divergence stack (core.divergence_stack_entries). 0 means no
    // stack: a kernel with ssy, sync or a predicated bra is refused.
    uint32_t core_divergence_stack_entries = 8;
    // How many of a warp's six depbars, from sb5 downward, the launch may use as launch flags
    // (core.launch_flags, src/isa.hpp LaunchFlag). At least 1: the launch block reaches shared
    // memory only by the timed copy, so a kernel with sections needs a flag to wait on.
    uint32_t core_launch_flags = 4;
    // Rows of one RF bank. A row holds one lane-wide register (lanes x 4 bytes). A launch fits
    // when its warps x the kernel's rows in each bank fit.
    uint32_t rf_rows_per_bank = 0;
    // Distinct registers one bank serves per cycle. An instruction's distinct sources in one
    // bank, read in its one round, may not exceed it.
    uint32_t rf_read_ports_per_bank = 0;
    uint32_t rf_write_ports_per_bank = 0;
    // Register stages from a read's address sample to its operand at the RF output.
    uint32_t rf_read_latency_cycles = 2;
    // The read window: the cycles after its issue that a fixed-latency instruction's register
    // reads are given (src/timing.hpp issue_to_last_sample). 2 or 3.
    uint32_t rf_read_window_cycles = 3;
    // Register stages from a write's presentation at the RF write port up to and including the
    // RAM. Which edge the write lands at: the convention at the top of src/timing.hpp.
    uint32_t rf_write_depth_cycles = 2;
    // The uniform register file: 32-bit registers per warp, its read latency and its write
    // depth, counted as the RF's. The read latency may not exceed rf.read_latency_cycles: an
    // instruction's uniform operands must reach its unit with its vector ones.
    uint32_t urf_registers = 32;
    uint32_t urf_read_latency_cycles = 1;
    uint32_t urf_write_depth_cycles = 1;
    // The uniform ALU's register stages.
    uint32_t urf_alu_latency_cycles = 1;
    // Every uniform-register writer presents its result at the URF write port this many cycles
    // after its issue. It must cover the longest writer (src/timing.hpp
    // urf_longest_writer_path).
    uint32_t urf_issue_to_port_cycles = 5;
    uint32_t shmem_bytes = 0;
    uint32_t shmem_banks = 0;
    // Entries of the read queue (lds, lds.uni, the barrier probes) and of the write queue (sts,
    // the barrier changes, the atomics).
    uint32_t shmem_read_queue_entries = 4;
    uint32_t shmem_write_queue_entries = 4;
    // Entries of the write-back buffer: loads whose words wait for a register-file write.
    uint32_t shmem_writeback_entries = 2;
    // Register stages from a shared-memory grant to the RAM (a read's sample, a write's edge).
    // The same for A-read, A-write and the port-B write, so accesses reach the RAM in grant
    // order.
    uint32_t shmem_port_a_depth = 2;
    // Register stages from a read's RAM sample to its words at the port output.
    uint32_t shmem_read_latency_cycles = 2;
    // Register stages of the read-modify-write engine's ALU, which the barrier updates and the
    // atomics use.
    uint32_t shmem_rmw_compute_cycles = 2;
    // Tensor memory: fine_banks word-wide banks of words_per_fine_bank 32-bit words each.
    uint32_t tmem_fine_banks = 0;
    uint32_t tmem_words_per_fine_bank = 0;
    // Range-checked, and nothing else reads it.
    uint32_t tmem_max_vector_width = 0;
    // Tensor memory's depths: register stages from a request leaving its producer to the RAM
    // (the same for reads and writes), and from a read's sample to its words at the output.
    uint32_t tmem_port_depth = 2;
    uint32_t tmem_read_latency_cycles = 2;
    // The logical MMA shapes this device runs. Shape i takes opcode pair i of the mma.async
    // block (src/isa.hpp mma_block_first), so the list's order matters.
    // validate_device_profile states the rules a shape follows.
    std::vector<MmaShape> mma_shapes;
    // The physical core: one step of this size enters per cycle once its operands are read.
    uint32_t mma_core_m = 0;
    uint32_t mma_core_n = 0;
    uint32_t mma_core_k = 0;
    uint32_t mma_queue_commands = 0;
    // Core cycles from a step entering the core to its results leaving it.
    uint32_t mma_result_latency_cycles = 0;
    // The layout the tensor core reads both operands in (mma.layout, src/layout.hpp): fixed
    // for a device, not chosen by an instruction. dense is an unswizzled baseline.
    TileLayout mma_layout = TileLayout::dense;
    // The special-function unit: the lanes it serves per cycle and its register stages.
    // timing.sfu is derived from the two.
    uint32_t sfu_lanes = 0;
    uint32_t sfu_latency_cycles = 0;
    uint32_t mbar_wait_slots = 0;
    uint32_t mbar_try_wait_timeout_cycles = 0;
    uint32_t tma_queue_commands = 0;
    uint32_t tma_sector_credits = 0;
    // Sectors of a tma.store read from shared memory and not yet in the egress FIFO.
    uint32_t tma_store_sector_registers = 1;
    // Register stages between the cycle a TMA command's descriptor words are back and the cycle
    // its walker registers are loaded (src/machine/machine.hpp TmaWalkerStart). 0: none.
    uint32_t tma_walker_start_cycles = 2;
    uint64_t gmem_bytes = 0;

    Timing timing;
    uint64_t core_clock_hz = 0;
    uint64_t dram_clock_hz = 0;
    uint32_t gmem_sector_bytes = 0;
    uint32_t gmem_bus_bytes_per_dram_tick = 0;
    uint32_t gmem_latency_dram_ticks = 0;
    // The least idle DRAM ticks between the last data beat in one direction and the first beat
    // in the other, on the one bidirectional data bus. Ticks the bus was idle anyway count.
    uint32_t gmem_turnaround_dram_ticks = 0;
    uint32_t gmem_queue_sectors = 0;

    // The load / store unit. Its commands being served at once, machine-wide, of every kind.
    uint32_t lsu_active_commands = 0;
    // Entries of the queue in front of the command slots, which instructions leave in issue
    // order.
    uint32_t lsu_queue_entries = 4;
    // Lanes of a v8 instruction that pass through the load buffer and the store buffer together
    // (src/machine/machine.hpp LsuBuffer). A buffer holds eight words for each lane of its
    // group. The store buffer also holds a scalar store's lanes, so store_group_lanes x 8 is at
    // least the lanes.
    uint32_t lsu_load_group_lanes = 0;
    uint32_t lsu_store_group_lanes = 0;
    // Ordered read streams: stream 0 the TMA's reads, stream 1 every read of the load / store
    // unit. It must be 2. A scalar store's tag is numbered from here up.
    uint32_t lsu_read_streams = 0;
    // 32-bit words per core cycle at the ingress FIFO's read port and at the shared egress
    // FIFO's write port.
    uint32_t lsu_pluck_words_per_cycle = 0;
    // Ingress and egress FIFO capacity, in sectors.
    uint32_t lsu_ingress_sectors = 0;
    uint32_t lsu_egress_sectors = 0;
    // The FIFOs' write-to-read latency in core cycles: a beat (ingress) or a completed sector
    // (egress) written in cycle t is readable at t + latency. Never 0.
    uint32_t lsu_ingress_latency_cycles = 0;
    uint32_t lsu_egress_latency_cycles = 0;
    // Free-ID tags: write sectors of scalar stores outstanding at once. A tag lets their
    // acknowledgements return in any order.
    uint32_t lsu_sectors_in_flight = 0;
};

using Config = DeviceProfile;

DeviceProfile load_device_profile(const std::string& path);
DeviceProfile parse_device_profile(std::string_view source);
// The stamp a kernel carries and every reader compares with its own: a hash of the profile's
// every field and of the instruction set's revision (src/isa.hpp isa_revision). Another
// `revision` gives the stamp a reader of that revision carries, for a test.
uint64_t device_profile_fingerprint(const DeviceProfile& profile, uint32_t revision = isa_revision);
std::string format_profile_fingerprint(uint64_t fingerprint);
void validate_device_profile(const DeviceProfile& profile);

// The shape an mma.async opcode means on this profile. nullopt for any other opcode, or for an
// opcode of the block past the end of the shape list.
std::optional<MmaShape> mma_shape_of(const DeviceProfile& profile, Opcode opcode);

// Steps of one K block a command of `shape` walks before it visits the same accumulator block
// again.
uint32_t mma_blocks_per_k(const DeviceProfile& profile, const MmaShape& shape);
// The fewest such steps that keep a shape with k > core_k from stalling on its own accumulator.
uint32_t mma_min_blocks_per_k(const DeviceProfile& profile);

// Legal but wasteful profile choices (an MMA shape that reads only part of the last 16-byte
// piece of each swizzle64 operand row, say). Warnings, not errors.
std::vector<std::string> device_profile_warnings(const DeviceProfile& profile);
// Prints each distinct warning to stderr once per process. parse_device_profile calls it after
// validation.
void report_profile_warnings(const DeviceProfile& profile);

} // namespace nanosm
