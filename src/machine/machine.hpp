#pragma once

#include "qtxc/qtxc.hpp"
#include "image.hpp"
#include "limits.hpp"
#include "mbar.hpp"
#include "profile.hpp"
#include "machine/blackbox.hpp"
#include "machine/fifo.hpp"
#include "machine/fixed.hpp"
#include "machine/memory.hpp"
#include "machine/pipe.hpp"
#include "machine/reg.hpp"
#include "machine/regs.hpp"
#include "timing.hpp"
#include "machine/sanitizer.hpp"
#include "machine/state.hpp"
#include "machine/trace.hpp"
#include "tma_descriptor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <stdint.h>
#include <deque>
#include <iosfwd>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

// class Machine: the whole simulated SM. Its member functions are in src/machine/*.cpp (the
// list of files is at the top of machine.cpp). This header, in order:
//   - test seams and hooks (ControllerTestOrder, LsuEdge)
//   - admission: IssuePlan, Credit, Refusal
//   - the structs and templates of Machine's state that are not nested in it
//   - class Machine, public: construction, tick / run, the read accessors
//   - "Machine structures": what each unit's state is made of
//   - "Register contents that change together": the structs one Reg holds
//   - "Wires": this cycle's decisions, one struct per decision
//   - "State": the memories, then every Reg, then unit-internal state
//   - "tick()": the decision functions in dependency order, the register drivers, the helpers
namespace nanosm {

// Test seam: the order the placeholder gmem controller serves its queue in. fifo (the default)
// is acceptance order and interleave_ordered_streams is another legal order.
// illegal_ordered_reorder breaks the controller's contract on purpose, to test the SM's
// tripwire.
enum class ControllerTestOrder : uint8_t {
    fifo,
    illegal_ordered_reorder,
    interleave_ordered_streams,
};

// Test hook: one event each time data crosses one of these edges between the bus, the FIFOs,
// the buffers and the register file. Recorded only when enabled, and the machine never reads
// it. Each enumerator says what id and aux are.
enum class LsuEdge : uint8_t {
    bus_read_beat,     // bus -> ingress FIFO. id = request, aux = byte offset in sector
    ingress_read,      // ingress FIFO read port. id = request, aux = byte offset
    tma_reg_write,     // ingress -> TMA sector register. id = request, aux = byte offset
    buffer_write,      // ingress -> the load buffer. id = command, aux = request
    rf_write_beat,     // the load buffer -> RF. id = command, aux = register
    tma_place_round,   // TMA sector register -> shmem (at its grant). id = request, aux = round
    rf_read_beat,      // RF -> the store buffer. id = command, aux = register
    tma_store_round,   // shmem -> TMA store register (at return). id = tma command, aux = round
    egress_write,      // store buffer / TMA store register -> egress. id = slot, aux: 0 TMA, 1 LSU
    write_request,     // a write's request accepted by the controller. id = request, aux = slot
    bus_write_beat,    // egress FIFO -> bus. id = request, aux = byte offset in sector
    write_ack,         // the write's acknowledgement. id = request
};

struct LsuEdgeEvent {
    uint64_t cycle = 0;
    uint64_t dram_tick = 0;
    LsuEdge edge = LsuEdge::bus_read_beat;
    uint64_t id = 0;
    uint64_t aux = 0;
    uint32_t bytes = 0;
};

// ===========================================================================
// Admission
// ===========================================================================

// The queues and engines whose room issue asks for: one credit count each
// (Machine::credits_). A tma.store takes two (tma_queue and tma_store_record).
enum class Credit : uint8_t { tma_queue, mma_queue, acc_ld, acc_st, read_queue, write_queue, lsu_queue, tma_store_record };
inline constexpr std::size_t credit_kinds = 8;

// Each credit's resource, for a diagnostic.
inline const char* credit_name(Credit credit) {
    static constexpr std::array<const char*, credit_kinds> names = {"the TMA queue", "the MMA queue",
        "the acc.ld engine", "the acc.st engine", "shared memory's read queue", "shared memory's write queue",
        "the load / store unit's queue", "the TMA's store records"};
    return names[static_cast<std::size_t>(credit)];
}

// The credit an instruction taken by this unit takes at its accept, if any (a tma.store's
// second one is IssuePlan::tma_store's).
inline std::optional<Credit> credit_for(IssueUnit unit) {
    switch (unit) {
    case IssueUnit::tma: return Credit::tma_queue;
    case IssueUnit::mma: return Credit::mma_queue;
    case IssueUnit::acc_load: return Credit::acc_ld;
    case IssueUnit::acc_store: return Credit::acc_st;
    case IssueUnit::shared_read: return Credit::read_queue;
    case IssueUnit::shared_write: return Credit::write_queue;
    case IssueUnit::lsu: return Credit::lsu_queue;
    default: return std::nullopt;
    }
}

// What issue asks of an instruction, from its word and the profile alone. Admission
// (Machine::admission_refusal) decides from it and from registers, never from an operand's
// value. Made once, as the instruction lands (Machine::predecode).
struct IssuePlan {
    // The unit that takes it (src/isa.hpp's opcode table). none: no instruction, a word past
    // the kernel's last.
    IssueUnit unit = IssueUnit::none;
    // The registers it reads through the read window, each distinct one once, and the bank
    // of each.
    Bounded<uint8_t, limits::round_reads> reads;
    Bounded<uint8_t, limits::round_reads> read_banks;
    // The same round's uniform registers, and whether more rounds follow it (a tma, an
    // mma.async).
    Bounded<uint8_t, limits::round_uniform_reads> uniform_reads;
    bool later_uniform_rounds = false;
    // A tma.store: it also needs a free store record (Credit::tma_store_record).
    bool tma_store = false;
    // A fixed RF-write booking: the register, its bank, and the cycles from issue to the
    // result at that bank's write port.
    std::optional<uint8_t> write_reg;
    uint8_t write_bank = 0;
    uint32_t write_delay = 0;
    bool operator==(const IssuePlan&) const = default;
};

// Why admission refused an instruction (Machine::admission_refusal).
enum class Refusal : uint8_t {
    rf_read_window,
    urf_read_ports_held,
    sfu_busy,
    rf_write_booked,
    rf_write_inhibited,
    tma_queue_full,
    tma_store_records_full,
    mma_queue_full,
    acc_engine_busy,
    shmem_ordered,
    shmem_fence,
    read_queue_full,
    write_queue_full,
    lsu_queue_full,
};

// A round-robin choice: up to `ports` of the ready holders, scanning from `cursor`. The cursor
// moves past the last holder granted, and only on a grant.
struct RoundRobinGrant {
    std::vector<uint32_t> granted;  // holder indices, in grant order
    uint32_t cursor_after = 0;
};
RoundRobinGrant round_robin_grant(const std::vector<uint8_t>& ready, uint32_t cursor, uint32_t ports);

// The shmem byte address the MMA reads operand element (outer, k) of a command of `shape`
// from, its operand at `base` with row spacing `spacing` (outer: m for A, n for B). Named here
// so tests can hold a TMA tile against it.
uint32_t mma_operand_address(const Config& config, const MmaShape& shape, uint32_t base, uint32_t spacing,
    bool a_operand, uint32_t outer, uint32_t k);

// Defined here, outside class Machine: every class template with default member initializers,
// and every struct that a Bounded<> holds (as its items, or as the elements of an std::array
// item). Their default member initializers can be needed before Machine's closing brace, and
// those of anything nested in Machine exist only at that brace. Clang 18 rejects a Bounded<>
// of a nested struct there, and it silently drops a nested template's initializer and every
// statement that uses it.

// One register's words, a word per lane (core.lanes of them).
using LaneWords = Bounded<uint32_t, limits::lanes>;

// An instruction as the instruction buffer holds it, decoded: the word's fields and what issue
// asks of it.
struct BufferedInstruction {
    DecodedInstruction instruction;
    IssuePlan plan;
    bool operator==(const BufferedInstruction&) const = default;
};

// One write in an RF write port's pipeline (one pipeline per write port). It enters when it
// is presented at the port and is at the RAM in the last stage, where it lands at the clock
// edge (src/timing.hpp).
struct RfWrite {
    uint32_t warp = 0;
    uint8_t reg = 0;
    LaneWords values;
    uint64_t lane_enables = 0;
    std::optional<uint8_t> clear_depbar;                 // the depbar its landing counts down
    Bounded<uint8_t, limits::v8_registers> visible_regs; // (S) the registers visible once it lands
};

// A read of the read window, booked at its instruction's issue on its bank's read port: an
// arithmetic instruction's source, or an r2ur's (Machine::rf_read_schedule_).
struct RfBookedRead {
    uint32_t warp = 0;
    uint8_t reg = 0;
};

// Issue's booking of one source: the read, and the cycle of the window it takes, counted
// from the issue (1 is the cycle after it).
struct RfReadBooking {
    RfBookedRead read;
    uint8_t cycle = 0;
};

// A cycle of a bank's read port that no read of the window may book: the inserted bubble for
// the async readers (Machine::rf_read_bubbles_).
struct RfReadBubble {};

// A predicate at the predicate file's input now. The file is flip-flops and has it from the
// next cycle, in its enabled lanes.
struct PredicateWrite {
    uint32_t warp = 0;
    uint8_t predicate = 0;
    uint64_t bits = 0;
    uint64_t lane_enables = 0;
};

// An instruction in a memory queue (Machine::MemoryQueue): its warp, the instruction, its
// lanes and its uniform operands. It samples its predicate and its uniform registers the cycle
// after its issue (`sampled`).
struct QueuedEntry {
    uint32_t warp = 0;
    uint32_t pc = 0;                  // (S) PANIC text
    uint64_t lanes = 0;               // the active mask, ANDed with the write mask at the sample
    DecodedInstruction instruction;
    Bounded<uint8_t, limits::round_uniform_reads> uniform_reads;
    Bounded<uint32_t, limits::round_uniform_reads> uniform_operands; // by uniform read, sampled
    uint8_t wait = 0;                 // cycles until it may leave the queue
    bool sampled = false;
};

// A command in the MMA's queue (Machine::MmaPipeline).
struct MmaCommand {
    uint64_t id = 0;         // the command's number (mma_command_number_): its steps' tags name it
    bool commit = false;
    bool init = false;
    MmaShape shape;          // from the opcode
    uint32_t c_pointer = 0;  // urC as read: the result's logical tmem word, rows of n words
    uint32_t a_base = 0;    // the operand's first 16-byte piece in its row 0
    uint32_t b_base = 0;
    uint32_t a_spacing = 0;  // bytes from one operand row to the next (the instruction's)
    uint32_t b_spacing = 0;
    uint32_t mbar_address = 0;
    uint32_t next_step = 0;
    uint32_t outstanding_results = 0;
    bool operands_consumed = false;
};

// One sector request an LSU command will make: the sector, the lane that asked, and the byte
// offset of the lane's word in the sector.
struct LsuSector {
    uint64_t sector_address = 0;
    uint32_t lane = 0;
    uint32_t word_offset = 0;
};

// A shmem write. Its bytes land at the clock edge of the cycle it reaches the RAM: every read
// of shmem in that cycle sees the old word. At most 8 bytes (an mbar's two words).
struct ShmemWrite {
    uint32_t address = 0;
    Bounded<uint8_t, 8> bytes;
};

// One dispatch entry's uniform operands latched in the RF read stage now
// (Machine::Wires::dispatch_samples).
struct DispatchSample {
    std::size_t stage = 0;
    std::size_t uniform_first = 0;
    uint32_t warp = 0;
    Bounded<uint32_t, limits::round_uniform_reads> uniform_operands;
};

// A unit's command slots (the LSU's and the TMA's): N slots and the occupied slots' age order.
// A command takes the lowest free slot of the profile's capacity and leaves from any slot. A
// command (C) carries its number (id) and its slot. C::unit and C::capacity name the unit and
// its profile knob in internal errors.
template <typename C, std::size_t N>
struct CommandSlots {
    std::array<std::optional<C>, N> slots{};
    Bounded<uint8_t, N> by_age; // occupied slots, oldest first
    [[nodiscard]] std::size_t size() const { return by_age.size(); }
    [[nodiscard]] bool empty() const { return by_age.empty(); }
    // The command in slot `slot`. It must be there.
    [[nodiscard]] const C& in_slot(uint8_t slot) const {
        if (slot >= slots.size() || !slots[slot].has_value()) {
            throw SimError(std::string("internal reference to the empty ") + C::unit + " command slot " +
                std::to_string(slot));
        }
        return *slots[slot];
    }
    // The command in slot `slot`. `id` is the number the referring state carries beside the
    // slot (a check that the slot was not reused).
    [[nodiscard]] const C& in_slot(uint8_t slot, uint64_t id) const {
        if (slot >= slots.size() || !slots[slot].has_value() || slots[slot]->id != id) {
            throw SimError(std::string("internal: ") + C::unit + " command #" + std::to_string(id) +
                " is not in slot " + std::to_string(slot));
        }
        return *slots[slot];
    }
    [[nodiscard]] C& in_slot(uint8_t slot, uint64_t id) {
        return const_cast<C&>(std::as_const(*this).in_slot(slot, id));
    }
    [[nodiscard]] const C* find_in_slot(uint8_t slot, uint64_t id) const {
        if (slot >= slots.size() || !slots[slot].has_value() || slots[slot]->id != id) return nullptr;
        return &*slots[slot];
    }
    [[nodiscard]] C* find_in_slot(uint8_t slot, uint64_t id) {
        return const_cast<C*>(std::as_const(*this).find_in_slot(slot, id));
    }
    [[nodiscard]] const C* find(uint64_t id) const {
        for (const auto slot : by_age) {
            if (slots[slot]->id == id) return &*slots[slot];
        }
        return nullptr;
    }
    [[nodiscard]] C* find(uint64_t id) { return const_cast<C*>(std::as_const(*this).find(id)); }
    [[nodiscard]] const C& at(uint64_t id) const {
        const auto* command = find(id);
        if (command == nullptr) {
            throw SimError(std::string("internal: ") + C::unit + " command #" + std::to_string(id) + " is in no slot");
        }
        return *command;
    }
    [[nodiscard]] C& at(uint64_t id) { return const_cast<C&>(std::as_const(*this).at(id)); }
    // The commands, oldest first.
    [[nodiscard]] Bounded<const C*, N> oldest_first() const {
        Bounded<const C*, N> commands;
        for (const auto slot : by_age) commands.push_back(&*slots[slot]);
        return commands;
    }
    // The lowest slot of the profile's `capacity` free once the commands `leaving` (by number)
    // have left.
    [[nodiscard]] std::optional<uint8_t> lowest_free(
        std::size_t capacity, const Bounded<uint64_t, N>& leaving = {}) const {
        for (std::size_t slot = 0; slot < capacity && slot < slots.size(); ++slot) {
            if (!slots[slot].has_value() ||
                std::find(leaving.begin(), leaving.end(), slots[slot]->id) != leaving.end()) {
                return static_cast<uint8_t>(slot);
            }
        }
        return std::nullopt;
    }
    // A new command takes the lowest free slot of the profile's `capacity`. Returns the slot.
    uint8_t take(C command, std::size_t capacity) {
        const auto slot = lowest_free(capacity);
        if (!slot.has_value()) {
            throw SimError(std::string("internal: the ") + C::unit + " holds more than " + C::capacity + " commands");
        }
        command.slot = *slot;
        slots[*slot] = std::move(command);
        by_age.push_back(*slot);
        return *slot;
    }
    void release(uint64_t id) {
        for (std::size_t index = 0; index < by_age.size(); ++index) {
            const auto slot = by_age[index];
            if (slots[slot]->id != id) continue;
            slots[slot].reset();
            by_age.erase_at(index);
            return;
        }
        throw SimError(std::string("internal: ") + C::unit + " command #" + std::to_string(id) +
            " left a slot it is not in");
    }
};

// One line per async writer of the register file, in the write decision's round-robin order:
// the write-back buffer's entries (shmem.writeback_entries of them), the atomic's old-word
// register, the load / store unit's load buffer, the acc.ld pipeline's output.
template <typename T>
struct RfWriterLines {
    std::vector<T> writeback;
    T atomic_return{};
    T load_buffer{};
    T acc_ld{};
    [[nodiscard]] std::size_t size() const { return writeback.size() + 3; }
    [[nodiscard]] T& operator[](std::size_t line) {
        return const_cast<T&>(std::as_const(*this)[line]);
    }
    [[nodiscard]] const T& operator[](std::size_t line) const {
        const auto entries = writeback.size();
        if (line < entries) return writeback[line];
        if (line == entries) return atomic_return;
        if (line == entries + 1) return load_buffer;
        return acc_ld;
    }
};

// The register file's async readers, in round-robin order: the acc.st engine's next beat, the
// load / store unit's store-data beat (stg.v8), shared memory's read side's collect stage, its
// write side's, the load / store unit's command slots. Each wants a read port of one bank in
// the current cycle, in which the issue register's instruction owns the ports it samples.
enum class RfReader : uint8_t { acc_st, lsu_store, read_collect, write_collect, lsu_collect };
inline constexpr std::size_t rf_readers = 5;
// One line per reader, in RfReader order.
template <typename T>
struct RfReaderLines {
    std::array<T, rf_readers> lines{};
    [[nodiscard]] T& operator[](RfReader reader) { return lines[static_cast<std::size_t>(reader)]; }
    [[nodiscard]] const T& operator[](RfReader reader) const { return lines[static_cast<std::size_t>(reader)]; }
    [[nodiscard]] T& operator[](std::size_t line) { return lines[line]; }
    [[nodiscard]] const T& operator[](std::size_t line) const { return lines[line]; }
};

class Machine {
public:
    Machine(Config config, Kernel kernel, Launch launch, TraceOptions trace_options = {});
    // The registers are registered by address (src/machine/reg.hpp): never copied or moved.
    Machine(const Machine&) = delete;
    Machine& operator=(const Machine&) = delete;

    void set_controller_test_order(ControllerTestOrder order) { controller_test_order_ = order; }
    void enable_edge_probe() { edge_probe_enabled_ = true; }
    // Test seam: dump issue's port inputs and (grant, winner) each cycle for RTL lockstep replay.
    void set_issue_port_dump(std::ostream* out) { issue_port_dump_ = out; }
    // Test seam: run the register drivers and the independent request generators in a random
    // order every cycle. No result, trace byte or counter may change.
    void set_driver_shuffle_seed(uint64_t seed);
    [[nodiscard]] const std::vector<LsuEdgeEvent>& edge_events() const { return edge_events_; }
    [[nodiscard]] uint32_t tma_sector_credits_used() const { return tma_.cur().credits_used; }
    // Test seams (Q, between ticks): the commands in the TMA's queue, and its store records in
    // use.
    [[nodiscard]] std::size_t tma_commands_held() const { return tma_.cur().commands.size(); }
    [[nodiscard]] std::size_t tma_store_records_in_use() const {
        const auto& records = tma_store_records_.cur();
        return static_cast<std::size_t>(std::count_if(records.begin(), records.end(), [](const auto& r) { return r.valid; }));
    }
    [[nodiscard]] std::size_t lsu_commands_in_flight() const { return lsu_commands_.cur().size(); }
    // Test seams: whether each engine's one-entry mbar event register is full.
    [[nodiscard]] bool tma_mbar_event_held() const { return tma_mbar_event_.cur().has_value(); }
    [[nodiscard]] bool mma_mbar_event_held() const { return mma_mbar_event_.cur().has_value(); }
    // Test seams (Q, between ticks): a warp's depbar counter, and the bit issue tests for it.
    [[nodiscard]] uint32_t depbar_value(uint32_t warp, uint8_t bar) const { return depbar_.cur().at(warp).at(bar); }
    [[nodiscard]] bool depbar_nonzero(uint32_t warp, uint8_t bar) const {
        return (depbar_nonzero_.cur().at(warp) >> bar & 1u) != 0;
    }
    // Test seam (between ticks): overwrite one word in instruction memory, bypassing load checks.
    void poke_instruction_word(std::size_t index, uint64_t word) { instruction_memory_.poke(0, index, 0, word); }
    // Test seams (Q, between ticks): the owner of the load buffer (0) or the store buffer (1)
    // (an LSU command id: the buffer holds its slot), its valid bits and their count.
    [[nodiscard]] std::optional<uint64_t> lsu_buffer_owner(uint32_t index) const {
        const auto& owner = lsu_buffers_.at(index).cur().owner;
        if (!owner.has_value()) return std::nullopt;
        return lsu_commands_.cur().in_slot(*owner).id;
    }
    [[nodiscard]] std::vector<uint8_t> lsu_buffer_valid(uint32_t index) const {
        return lsu_buffers_.at(index).cur().valid;
    }
    [[nodiscard]] uint32_t lsu_buffer_valid_count(uint32_t index) const {
        return lsu_buffers_.at(index).cur().valid_count;
    }
    // What each piece of clocked state is (its kind, unit and size), in declaration order.
    [[nodiscard]] std::vector<StateSize> state_sizes() const { return clocked_.sizes(); }
    // The state report (src/machine/state_report.cpp): every piece of clocked state by unit,
    // and every black box's contract.
    [[nodiscard]] std::string state_report() const;
    // Every black box's contract (src/machine/blackbox.hpp).
    [[nodiscard]] const std::vector<BlackBoxDeclaration>& black_boxes() const { return black_boxes_; }
    // Test seams (Q, between ticks): a warp's active mask and its divergence stack's depth.
    // There is no seam to set the mask.
    [[nodiscard]] uint64_t active_mask(uint32_t warp) const { return divergence_.cur().at(warp).active; }
    [[nodiscard]] uint32_t divergence_depth(uint32_t warp) const { return divergence_.cur().at(warp).depth; }
    // Test seam (between ticks): tmem word `word` (word w is in fine bank w % tmem.fine_banks).
    [[nodiscard]] uint32_t tmem_word(uint32_t word) const {
        return tmem_.peek(word % config_.tmem_fine_banks, word / config_.tmem_fine_banks)[0];
    }
    // Test seam (between ticks): uniform register `reg` of warp `warp`.
    [[nodiscard]] uint32_t read_ureg(uint32_t warp, uint32_t reg) const;

    void tick();
    void run(uint64_t cycle_limit = 100000);

    [[nodiscard]] bool done() const;
    [[nodiscard]] uint64_t cycle() const { return cycle_; }
    [[nodiscard]] const TraceRecorder& trace() const { return *trace_; }
    // Shared memory's shmem.bytes bytes in address order, an observer's copy (the memory's last
    // row may hold more, which no address reaches).
    [[nodiscard]] std::vector<uint8_t> shmem() const {
        return std::vector<uint8_t>(shmem_.contents().begin(),
            shmem_.contents().begin() + static_cast<std::ptrdiff_t>(shmem_bytes()));
    }
    [[nodiscard]] const std::vector<uint8_t>& gmem() const { return gmem_; }

    [[nodiscard]] uint32_t read_shmem_u32(uint32_t byte_address) const;
    [[nodiscard]] uint32_t read_gmem_u32(uint64_t byte_address) const;
    [[nodiscard]] MbarState read_mbar_state(uint32_t byte_address) const;
    [[nodiscard]] uint32_t read_reg(
        uint32_t warp, uint32_t lane, uint32_t reg) const;
    // Host and test seam: a complete_tx written into the TMA's mbar event register between
    // ticks. It throws if that register is full.
    void complete_mbar_tx(uint32_t byte_address, uint32_t bytes, uint8_t parity);

private:
    // =======================================================================
    // Machine structures
    // =======================================================================

    // A try_wait's wait slot: slot w is warp w's (mbar_wait_slots_).
    struct MbarWaitSlot {
        uint32_t byte_address = 0;
        uint8_t parity = 0;
        uint8_t predicate_dst = 0;
        bool parked = false;
        uint32_t timeout_left = 0;   // parked: cycles before it times out
    };

    // A launched warp: its warp slot's number. Everything else a warp has is in the registers
    // and memories below, indexed by it.
    struct Warp {
        uint32_t id = 0;
    };

    // A warp's instruction buffer: its valid instructions, head first (a few registers in a row,
    // not a memory). Its next value is made in one calculation per warp (step_front_end).
    struct InstructionBuffer {
        Bounded<BufferedInstruction, limits::instruction_buffer_entries> entries; // head first
        [[nodiscard]] std::size_t size() const { return entries.size(); }
        [[nodiscard]] bool empty() const { return entries.empty(); }
        [[nodiscard]] const BufferedInstruction& head() const { return entries.front(); }
        void pop_head() { entries.pop_front(); }
        void append(const BufferedInstruction& entry) { entries.push_back(entry); }
        void flush() { entries.clear(); }
        bool operator==(const InstructionBuffer&) const = default;
    };
    // One warp slot's front end. The warp's next instruction is the buffer's head, held one
    // cycle when it landed into an empty buffer (landed). While the warp runs, fetch_pc is pc
    // plus 8 for each buffered entry and for its read in flight (step_front_end checks it).
    struct WarpFrontEnd {
        InstructionBuffer buffer;      // fetched instructions, head first
        uint32_t pc = 0;               // the warp's next instruction
        uint32_t fetch_pc = 0;         // the next instruction to read (a multiple of 8)
        bool landed = false;           // head landed into an empty buffer last cycle; holds issue one cycle
        bool halted = false;           // a halt was accepted, or the slot was not launched
        bool operator==(const WarpFrontEnd&) const = default;
    };

    // The instruction memory's read in flight: the instruction address it sampled, and the warp
    // it is for. The instruction is at the memory's output in the cycle this register holds it.
    struct FetchRead {
        uint32_t warp = 0;
        uint32_t pc = 0; // the address sampled
        bool operator==(const FetchRead&) const = default;
    };

    // The issue register's control part: a bra, bra.uni, ssy or sync accepted last cycle. It
    // resolves now (src/timing.hpp issue_to_branch_resolve).
    struct IssuedBranch {
        uint32_t warp = 0;
        uint32_t pc = 0;         // the instruction's own pc
        DecodedInstruction instruction; // opcode, predicate, invert, offset
    };

    // A divergence stack entry: a (mask, pc) pair, whoever pushed it (an ssy or a divergent
    // bra). A sync pops one and switches to it.
    struct DivergenceEntry {
        uint32_t pc = 0;    // where the warp goes when it is popped
        uint64_t mask = 0;  // the lanes it makes active when popped
        bool operator==(const DivergenceEntry&) const = default;
    };
    // Per warp slot: the active mask, the stack's depth and a registered copy of the top entry
    // (meaningless at depth 0), so that a sync resolves without reading the stack memory.
    struct WarpDivergence {
        uint64_t active = 0;
        uint32_t depth = 0;
        DivergenceEntry top;
        bool operator==(const WarpDivergence&) const = default;
    };
    // The stack memory's read in flight after a pop: the new top's warp and index. The entry is
    // at the memory's output in the cycle this register holds it, and the top copy takes it at
    // that cycle's edge.
    struct DivergenceRefill {
        uint32_t warp = 0;
        uint32_t index = 0;
        bool operator==(const DivergenceRefill&) const = default;
    };

    // The fixed-latency units. Each is a black box of one latency (src/machine/blackbox.hpp,
    // its contract is in arith.cpp): the result of an instruction it takes when the instruction
    // executes is in its output register that many cycles later, at its write port.
    // arithmetic_black_boxes_ is in this order.
    enum class ArithmeticUnit : uint8_t { alu, fpu, sfu };
    static constexpr std::size_t arithmetic_units = 3;
    struct ArithmeticResult {
        uint32_t warp = 0;
        uint8_t dst = 0;           // its register, or a setp's predicate
        bool predicate = false;    // a setp: the predicate file takes it, not an RF write port
        LaneWords values;
        uint64_t lane_enables = 0; // the issue cycle's active mask AND the write mask
    };

    // The fixed results at the write port now (RfWrite): one per arithmetic unit at most.
    using FixedRfWrites = Bounded<RfWrite, arithmetic_units>;

    // A register's words on their way from a bank's read port to the unit that takes them
    // (rf_read_pipes_).
    struct RfReadWord {
        LaneWords values;
        uint32_t warp = 0; // whose read it is: a check of the model, not hardware
        uint8_t reg = 0;
    };

    // A fixed-latency instruction in the arithmetic pipeline (arithmetic_reads_), from its
    // accepted issue until a read in the read window's last cycle is at the RF output, when
    // it executes. It carries no vector operand: each is in its bank's read pipeline
    // (booked_operand).
    struct ArithmeticRead {
        uint32_t warp = 0;
        uint32_t pc = 0;                             // (S) PANIC text: the instruction's own pc
        uint64_t active_mask = 0;                    // ANDed with the write mask at the sample
        DecodedInstruction instruction;
        Bounded<uint8_t, limits::round_reads> reads;       // its distinct source registers
        Bounded<uint8_t, limits::round_reads> read_cycles; // by read: the window cycle it booked
        // Its uniform registers (ur2r's source, or an ALU / FPU instruction's uniform second
        // source), and their values by uniform read, latched in the cycle after issue.
        Bounded<uint8_t, limits::round_uniform_reads> uniform_reads;
        Bounded<uint32_t, limits::round_uniform_reads> uniform_operands;
    };

    // An engine instruction (mma.async, mma.commit, acc.ld, acc.st and their v8 forms) between
    // its accepted issue and its unit, in the dispatch pipeline (dispatch_pipe_: stage 0 is
    // its sample, the last stage its dispatch). It carries its uniform operands, latched at
    // their rounds' samples, and reads no vector register through it.
    struct DispatchEntry {
        uint32_t warp = 0;
        uint32_t pc = 0;                             // the instruction's own pc
        uint64_t active_mask = 0;                    // the issue cycle's
        DecodedInstruction instruction;
        // Every round's uniform registers, and their values by uniform read, latched at the
        // samples.
        Bounded<uint8_t, limits::round_uniform_reads> uniform_reads;
        Bounded<uint32_t, limits::round_uniform_reads> uniform_operands;
    };

    // One uniform-register write in the URF write pipeline (src/timing.hpp), from its writer's
    // accepted issue to its landing. A usetp rides it as far as the uniform ALU's output, where
    // its predicate goes to the predicate file.
    struct UrfWrite {
        uint32_t warp = 0;
        uint32_t pc = 0;                  // (S) PANIC text: the instruction's own pc
        uint64_t active_mask = 0;         // the issue cycle's: a usetp's lane enables
        DecodedInstruction instruction;          // the opcode, its registers and immediate
        // From the sample: the uniform sources in operand order.
        Bounded<uint32_t, limits::round_uniform_reads> operands;
        uint8_t read_cycle = 0;           // an r2ur: the window cycle its vector read booked
        // The result, from its execution on. An r2ur's: lane 0 of its register, from the cycle
        // after the read is at its unit (issue_to_operands).
        std::optional<uint32_t> value;
    };

    // A SIMT shmem access in its side's serve register: the lanes that access (an lds.uni's one
    // access is lane 0's), each one's byte address and bank round, the number of rounds and how
    // many are granted. A round's lanes are on different banks.
    struct SlotRounds {
        uint64_t lanes = 0;
        std::array<uint32_t, limits::lanes> address{};
        std::array<uint8_t, limits::lanes> round{};
        uint32_t rounds = 0;
        uint32_t granted = 0;
        [[nodiscard]] bool started() const { return granted != 0; }
        [[nodiscard]] bool serviced() const { return granted == rounds; }
        [[nodiscard]] bool in_round(uint32_t lane, uint32_t r) const { return (lanes >> lane & 1) != 0 && round[lane] == r; }
    };

    // ---- the memory queues (src/machine/dispatch.cpp) ----
    // One queue each for shared memory's read side, its write side and the load / store unit.
    // Shared memory's two come first: a side's index is its queue's.
    enum class MemoryQueue : uint8_t { shmem_read, shmem_write, lsu };
    static constexpr std::size_t memory_queues = 3;
    static constexpr std::size_t shmem_sides = 2;
    static constexpr std::size_t queue_index(MemoryQueue queue) { return static_cast<std::size_t>(queue); }
    static constexpr std::array<MemoryQueue, shmem_sides> shmem_side_queues{MemoryQueue::shmem_read, MemoryQueue::shmem_write};

    // A queue's entries in issue order, head first (shmem.read_queue_entries,
    // shmem.write_queue_entries or lsu.queue_entries of them).
    using MemoryQueueEntries =
        Bounded<QueuedEntry, std::max(limits::shmem_queue_entries, limits::lsu_queue_entries)>;

    // ---- shared memory's two sides (src/machine/shmem.cpp) ----

    // A side's collect stage: one access at a time, reading its vector registers (an lds its
    // address, an sts its address and its data) through the RF's async read ports.
    struct ShmemCollect {
        QueuedEntry entry;
        bool address_read = false;
        bool data_read = false;
        uint8_t wait = 0;  // cycles until its latest sample is at the RF output
        LaneWords address; // lds / sts: src0, every lane, from its sample
        LaneWords data;    // sts: src1
    };

    // One entry of the write-back buffer: a load from its first round's grant until the RF
    // write decision grants its write. Complete, and a ready async RF writer, when every
    // round's words are back.
    struct WritebackEntry {
        uint32_t warp = 0;
        uint8_t dst = 0;
        uint64_t mask = 0;
        uint8_t depbar = 0;
        uint32_t rounds = 0;
        uint32_t returned = 0;
        LaneWords words;
        [[nodiscard]] bool complete() const { return returned == rounds; }
    };

    // The atomic's old-word register, held from the atomic's RMW start to its RF write grant.
    // `word`: its read's word, from the port output on. It goes to every active lane of dst.
    struct AtomicReturn {
        uint32_t warp = 0;
        uint8_t dst = 0;
        uint64_t mask = 0;
        uint8_t depbar = 0;
        std::optional<uint32_t> word;
    };

    // A warp's shared-memory counts: its reads and its writes issued and not yet serviced, and
    // its accesses whose last round has not reached the RAM (fence.sh). Issue tests the three
    // nonzero bits, not the counts: a count that reaches zero is seen a cycle late
    // (drive_shmem_counts).
    struct ShmemWarpCounts {
        uint32_t reads = 0;
        uint32_t writes = 0;
        uint32_t not_at_ram = 0;
        bool reads_nonzero = false;
        bool writes_nonzero = false;
        bool not_at_ram_nonzero = false;
        bool probe = false; // its mbar.test_wait or mbar.try_wait is out: the warp issues nothing
        bool operator==(const ShmemWarpCounts&) const = default;
    };

    // One beat in the acc.ld engine's pipeline (acc_ld_pipe_): one column of the transfer, a
    // word per lane, with its destination and completion context.
    struct AccLdBeat {
        uint32_t warp = 0;
        uint8_t reg = 0;
        uint32_t address = 0;         // lane 0's logical tmem word (the pointer + its column)
        uint32_t row_words = 0;       // the region's words per row: lane l reads address + l x it
        bool sampled = false;         // its tmem words are read (once, at the tmem RAM stage)
        LaneWords values; // the words, from the tmem sample on
        // The transfer's final beat: its sample ends the read, its RF write clears the depbar.
        bool last = false;
        uint8_t depbar = 0;
        bool operator==(const AccLdBeat&) const = default;
    };

    // One acc.st beat between its RF read and its tmem write (acc_st_pipe_).
    struct AccStBeat {
        uint32_t column = 0;
        LaneWords values;
    };

    // The transfer an engine is running: the region at `pointer` (a logical tmem word,
    // src/layout.hpp) whose rows are row_words words. Lane l moves row l, beat j column j.
    struct AccTransfer {
        uint32_t warp = 0;
        uint8_t rf_base = 0;
        uint8_t depbar = 0;
        uint32_t pointer = 0;
        uint32_t row_words = 0;
        uint32_t width = 1;
        uint32_t next_column = 0;   // beats launched (acc.ld: tmem reads, acc.st: RF reads)
        // acc.st: how many of its beats landed in tmem. The acc.st engine frees when the last
        // one lands.
        uint32_t landed = 0;
    };

    // A step's tag, beside the core's black box from the step's entry to its result's tmem
    // write: its command, its result block (mma_block_words) and whether C is zero.
    // The black box (mma_core_, its contract is in tensor_core.cpp) takes the step's A and B
    // blocks as the step enters and its C at tmem's output, and has the result in its output
    // register mma.result_latency_cycles after entry.
    struct MmaTag {
        uint64_t command = 0;
        uint32_t c_pointer = 0;
        uint32_t m0 = 0;
        uint32_t n0 = 0;
        uint32_t row_words = 0; // the shape's n
        bool init_step = false; // C = 0 instead of the tmem words
    };
    // A result block: core_m x core_n words, row-major.
    using MmaBlock = Bounded<uint32_t, limits::mma_block>;
    struct MmaWrite {
        MmaTag tag;
        MmaBlock values;
    };
    // Inside the core's black box: a step's A and B blocks, from its entry until its C comes.
    struct MmaCoreStep {
        uint64_t entered = 0;
        Bounded<uint16_t, limits::mma_block> a; // core_m x core_k fp16
        Bounded<uint16_t, limits::mma_block> b; // core_n x core_k fp16 (B transposed)
    };

    // One core step: which tile, which K block, and whether it reads its A block or uses the
    // held one. It travels with the step's rounds through port B.
    struct MmaStep {
        uint64_t command = 0;
        uint32_t c_pointer = 0;  // the command's result pointer (rows of shape.n words)
        bool last_step = false;  // the command's last step: its final sample frees the operands
        bool init_step = false;  // C = 0 instead of the tmem value
        bool reload_a = false;   // it reads its A block (n block 0). Otherwise it uses the held one
        uint32_t m0 = 0;
        uint32_t n0 = 0;
        uint32_t k0 = 0;
        uint32_t a_base = 0;
        uint32_t b_base = 0;
        uint32_t a_spacing = 0;
        uint32_t b_spacing = 0;
        MmaShape shape;          // the command's: the dense layout's strides follow it
    };

    // A step's operand elements by position: its A block (core_m x core_k, row-major, read
    // only by a step that reloads A), then its B block (core_k x core_n, k-major). Each one's
    // shared-memory address follows from the step (mma_element_address).
    static constexpr std::size_t mma_step_elements = 2 * limits::mma_block;

    // The step whose port-B rounds are being granted, and the bank round of each of its
    // elements (set once, when it starts).
    struct MmaFetch {
        MmaStep step;
        uint32_t rounds = 0;
        uint32_t next_round = 0;
        std::array<uint8_t, mma_step_elements> element_round{};
    };

    // One granted port-B read round, in the read pipeline (mma_reads_).
    struct MmaRead {
        MmaStep step;
        bool last_round = false;
        std::array<bool, mma_step_elements> in_round{};    // the step's elements this round reads
        std::array<uint16_t, mma_step_elements> values{};  // their bits, from the RAM sample on
    };

    // What the RMW engine does with what it reads: an mbar operation (both mbar words), or a
    // uniform atomic (one word, its old value back through the old-word register).
    enum class MbarRmwOperation : uint8_t {
        init,
        arrive,
        arrive_expect_tx,
        complete_tx,
        atom_add,
        atom_and,
        atom_xor,
        atom_exch,
    };

    // Field marks, throughout this file: an unmarked field is hardware. (S) marks a field read
    // only for a PANIC decision or its text, (T) one read only for the trace.
    // Neither is pipeline width.

    // A request to the RMW engine: an mbar operation or a uniform atomic (its address, and its
    // operand in `value`). A complete_tx changes the mbar's current phase: the phase its sender
    // meant (`parity`, `tma_command`) is for the sanitizer only.
    struct MbarRmwRequest {
        MbarRmwOperation operation = MbarRmwOperation::arrive;
        uint32_t byte_address = 0;
        uint32_t value = 0;
        std::optional<uint32_t> warp;   // a SIMT operation's warp. none: an engine event
        uint8_t parity = 0;            // (S) the host's complete_tx: the phase it says it completes
        std::optional<uint64_t> tma_command; // (S) a TMA's complete_tx: its command
        uint32_t pc = 0;                // (S) PANIC text
        DecodedInstruction instruction;        // (S) PANIC text
    };

    // The two engines that present mbar events to the RMW engine.
    enum class MbarEngine : uint8_t { tma, mma };

    // The RMW engine's one operation, from its start to its final write grant. No new store
    // transaction starts on A-write meanwhile (the store pause).
    struct ActiveMbarRmw {
        MbarRmwRequest request;
        bool read_granted = false;
        // (T) Whose engine event this is (none: SIMT). Read only for the trace label and the
        // engine_waits_on_other counter.
        std::optional<MbarEngine> engine;
    };

    // An RMW start: the requester that enters the idle RMW engine now.
    struct RmwStart {
        std::optional<MbarEngine> engine;   // that engine's event register. none: the SIMT one
    };

    // A probe (test_wait / try_wait): where its result goes and what it compares.
    struct MbarReadRequest {
        bool test = false;
        uint32_t warp = 0;
        uint8_t predicate_dst = 0;      // (a try_wait's wait slot is its warp's)
        uint32_t byte_address = 0;
        uint8_t parity = 0;
        uint32_t pc = 0;                // (S) PANIC text
        DecodedInstruction instruction;        // (S) PANIC text
    };

    // The read side's serve stage: the one access whose rounds A-read grants, a load (lds,
    // lds.uni) or a probe. Free from its last round's grant.
    struct ReadServe {
        uint32_t warp = 0;
        uint32_t pc = 0;                   // (S)
        DecodedInstruction instruction;    // (S) / (T)
        SlotRounds access;
        bool uniform = false;              // lds.uni: its one word to every lane
        uint8_t dst = 0;
        uint64_t mask = 0;                 // the load's RF write lane enables
        uint8_t depbar = 0;
        std::optional<uint32_t> writeback; // a load's write-back entry, from its first grant
        std::optional<MbarReadRequest> probe;
    };

    // The write side's serve stage. One store (its rounds on A-write, with each accessing
    // lane's word), free from its last round's grant. Or one barrier change or atomic, the RMW
    // engine's SIMT requester, free from its RMW's start.
    struct WriteServe {
        uint32_t warp = 0;
        uint32_t pc = 0;                   // (S)
        DecodedInstruction instruction;    // (S) / (T)
        SlotRounds access;
        std::array<uint32_t, limits::lanes> data{};
        uint8_t depbar = 0;
        std::optional<MbarRmwRequest> rmw;
        uint8_t dst = 0;                   // an atomic's
        uint64_t mask = 0;                 // an atomic's
    };

    // ---- gmem controller (placeholder) + LSU ----
    // The two clients of the one gmem request channel.
    enum class GmemClient : uint8_t { tma, lsu };

    // The read streams' IDs: the TMA's reads, and every LSU read. Each stream returns in
    // request order. A scatter's write takes a free-ID tag above them (lsu.read_streams + tag),
    // so that the scatters' acknowledgements may return in any order.
    static constexpr uint32_t tma_stream = 0;
    static constexpr uint32_t lsu_stream = 1;   // every LSU read, in request order

    // One entry of the controller queue: address and metadata only. Read data is in DRAM and
    // write data in the SM's egress FIFO until its beats go on the bus.
    struct GmemSectorRequest {
        enum class Owner : uint8_t {
            lsu,
            tma_load,
            tma_store,
        };

        uint64_t id = 0;            // request number (trace, probe). The wire is stream + tag
        uint64_t command = 0;       // (T) tma command id or lsu command id
        // A write: its store's record (an LSU store's in store_acks_, a TMA store's in
        // tma_store_records_).
        uint32_t ack_record = 0;
        uint32_t stream = 0;        // a read's stream. A scatter's write: lsu.read_streams + tag
        uint64_t sector_address = 0;
        uint64_t ready_dram_tick = 0;
        bool load = false;
        Owner owner = Owner::lsu;
        // A read: the sector as DRAM holds it when its burst starts. The SM never holds it: its
        // beats go on the bus.
        std::vector<uint8_t> data;
        uint64_t byte_enable = 0;   // writes: bit b enables sector byte b (AXI strobes)
        uint64_t egress_slot = 0;   // (T) writes: the running number of the egress slot of its data
        uint32_t beats = 0;
        uint32_t next_beat = 0;
    };

    // One sector's work for the TMA: a run of elements along one tile row, contiguous in global
    // memory and inside one gmem sector, or a zero fill of at most a sector's bytes for a
    // load's out-of-range elements. Element i is at global_address + i x element_bytes, and in
    // shared memory at the layout's place for shared_address + i x step (src/layout.hpp).
    // A store's command may leave its slot while its runs are still on their way: nothing looks
    // `slot` up from then on, and its writes name their store's record instead.
    struct TmaRun {
        uint8_t slot = 0;             // the command's queue slot
        uint8_t store_record = 0;     // a store's: its record in tma_store_records_
        uint64_t command = 0;         // (T) the command's number, for the trace and the sanitizer
        uint64_t global_address = 0;  // element 0's global byte address (a zero fill: 0, unused)
        uint32_t shared_address = 0;  // element 0's unshuffled shared byte address
        uint8_t elements = 0;         // 1 .. sector bytes / element bytes
        uint8_t element_bytes = 0;    // 1, 2 or 4
        bool zero_fill = false;       // a load's out-of-range elements: zeros, no gmem request
        TileLayout layout = TileLayout::dense;
        bool transposed = false;      // swizzle64: element i is in stored row i (step = spacing)
        uint32_t spacing = 0;         // swizzle64: the stored row's bytes, a power of two (16 ..)
    };

    // What the SM remembers about an accepted LSU read until its sector has been consumed:
    // where each returning byte goes. One FIFO of records per read stream (lsu_reads_ holds
    // these, tma_reads_ the sectors' TmaRuns). A stream returns in request order, so only its
    // oldest record is ever looked at.
    enum class LsuReadKind : uint8_t { vector, gather, uniform };
    struct LsuRead {
        LsuReadKind kind = LsuReadKind::vector;
        uint8_t slot = 0;           // the command's slot
        uint8_t lane = 0;           // the lane that asked
        uint8_t word_offset = 0;    // gather / uniform: the word's byte offset in the sector
        // (T) The command's number. A gather's or an ldg.uni's record outlives its command (the
        // rest of its sector is still read and dropped), and its slot may hold a new command
        // by then.
        uint64_t command = 0;
    };

    // One bus beat as the controller delivers it this cycle (a wire): bus -> ingress FIFO.
    struct IngressBeat {
        uint64_t request = 0;       // (T) the simulator's request number
        uint8_t stream = 0;         // the read stream it returns on (tma_stream or lsu_stream)
        uint32_t offset = 0;        // byte offset of this beat in its sector
        std::vector<uint8_t> bytes; // gmem.bus_bytes_per_dram_tick at most
    };

    // One word of the SM's ingress FIFO, as the read port sees it. The FIFO is written a bus
    // beat wide and read lsu.pluck_words_per_cycle words wide, so a beat may be read over
    // several cycles. An entry is readable lsu.ingress_latency_cycles after it is written.
    struct IngressWord {
        uint32_t word = 0;
        uint8_t stream = 0;         // tma_stream or lsu_stream
        uint64_t request = 0;       // (S, T) the request number: the order check, the edge probe
        uint32_t offset = 0;        // (S) its byte offset in its sector, as the bus sent it
    };

    // A run of words the read port takes this cycle for one consumer: one stream's words
    // inside one bus beat of one sector (a wire).
    struct IngressPiece {
        uint8_t stream = 0;
        uint32_t offset = 0;        // its first byte's place in the sector
        Bounded<uint32_t, limits::sector_bytes / 4> words;
        uint64_t request = 0;       // (S, T) the first word's request number
        uint32_t sent_offset = 0;   // (S) the first word's offset as the bus sent it
        [[nodiscard]] uint32_t bytes() const { return static_cast<uint32_t>(4 * words.size()); }
    };

    // The TMA stream's sector register: filled from the ingress FIFO, then placed into shmem by
    // the port-B write's bank rounds. Free after its last round's grant.
    struct TmaSectorRegister {
        std::optional<uint64_t> request;
        uint64_t sector_address = 0;
        Bounded<uint8_t, limits::sector_bytes> data;  // gmem.sector_bytes, sized at construction
        uint32_t filled = 0;        // bytes plucked in
        bool complete = false;      // all bytes in: its ticket is in the TMA queue's returns
    };

    // One of the LSU's two buffers (lsu_buffers_): the load buffer, from the ingress FIFO to
    // the RF write port, or the store buffer, from the RF read port to the egress FIFO. It
    // holds one lane group of its owning command (lsu_group_width) and has an owner only while
    // data is in it. No register serves both directions, so a store never holds the buffer
    // that returning data needs.
    struct LsuBuffer {
        std::optional<uint8_t> owner;    // the owning command's slot
        uint32_t group = 0;              // which lane group of the owner
        uint64_t lanes = 0;              // the group's active lanes (a load's RF write enables)
        Bounded<uint32_t, limits::v8_registers * limits::lanes> words;     // sized at construction
        Bounded<uint8_t, limits::v8_registers * limits::lanes> valid;      // one bit per word
        uint32_t valid_count = 0;
        uint32_t expected = 0;           // the words this group brings (valid_count when complete)
        uint32_t beats = 0;              // v8 load: RF writes granted. v8 store: RF read beats in
        uint32_t beats_total = 0;        // the beats a v8 group takes. A gather / uniform load: 1
    };

    enum class LsuKind : uint8_t { vector_load, vector_store, scalar_load, scalar_store, uniform_load };

    // An admitted ldg, stg, ldg.v8, stg.v8 or ldg.uni: the owner of one command slot from the
    // cycle it leaves the queue. A load holds the slot until its last register write is
    // granted, a store until the cycle after its last sector request is accepted (its
    // acknowledgements are counted in its StoreAckRecord).
    struct LsuCommand {
        static constexpr const char* unit = "LSU";                     // (CommandSlots' errors)
        static constexpr const char* capacity = "lsu.active_commands";
        uint64_t id = 0;            // the command's number (lsu_command_number_)
        uint8_t slot = 0;           // the command slot it holds (chosen as it leaves the queue)
        LsuKind kind = LsuKind::vector_load;
        uint32_t warp = 0;
        uint32_t pc = 0;            // (S) PANIC text: the instruction's own pc
        DecodedInstruction instruction; // its registers and immediate, for its reads and its plan
        uint8_t reg = 0;            // rD (loads) / rS (vector store)
        uint8_t depbar = 0;
        uint8_t read_depbar = 7;    // vector store: lowered by its last data read (7: none)
        bool planned = false;       // its requests are planned (`sectors`)
        bool address_read = false;  // its address register's read granted
        bool data_read = false;     // scalar store: its data register's read granted
        // The instruction's lanes (the active mask AND its write mask, as sampled). An inactive
        // lane makes no request, and a load writes only these lanes (a uniform load: all).
        uint64_t lanes = 0;
        // One per active lane, in lane order (ldg / stg: the lane's word. ldg.v8 / stg.v8: the
        // lane's sector, word offset 0). A uniform load: one.
        Bounded<LsuSector, limits::lanes> sectors;
        uint32_t requests_total = 0;
        uint32_t requests_emitted = 0;
        uint32_t lanes_written = 0;    // loads: active lanes whose data is written to the RF
        uint32_t group_beats_read = 0; // v8 store: RF read beats of the current group (0..8)
        uint32_t sectors_pushed = 0; // v8 store: lanes (sectors) moved into the egress FIFO
        uint32_t words_pushed = 0; // stores: this sector's words (v8) / sectors (scalar) in egress
        uint32_t ack_record = 0;   // stores: the acknowledgement record taken at the plan
    };

    // A command slot's register read on its way through the RF's read stages
    // (lsu_collect_pipe_): its address, a scalar store's data, or both.
    struct LsuOperandRead {
        uint8_t slot = 0;
        uint64_t command = 0;             // (T) its number: a check that the slot was not reused
        std::optional<LaneWords> address; // src0, every lane
        std::optional<LaneWords> data;    // a scalar store's src1, every lane
    };

    // A store between its plan and its completion: the warp and depbar its last acknowledgement
    // counts down, and the acknowledgements still owed (one per sector request). With none
    // owed in Q it completes now, and the record is free from the next cycle.
    struct StoreAckRecord {
        bool valid = false;
        uint32_t warp = 0;
        uint8_t depbar = 0;
        uint32_t acks_owed = 0;
        uint64_t command = 0;      // (T) the store's command number: the trace, a check on each ack
        bool operator==(const StoreAckRecord&) const = default;
    };

    // A tma.store between its push into the TMA queue and the cycle after its last write's
    // acknowledgement: the warp and depbar that acknowledgement counts down, the writes made
    // and not yet acknowledged, and whether its walker has finished. Its command's slot may be
    // free long before the record is.
    struct TmaStoreRecord {
        bool valid = false;
        uint32_t warp = 0;
        uint8_t depbar = 0;
        uint32_t writes_owed = 0;
        bool walked = false;
        uint64_t command = 0;      // (T) the store's command number: a check on each ack
        bool operator==(const TmaStoreRecord&) const = default;
    };

    // The load / store unit's command slots (lsu.active_commands of them). State that refers to
    // a command holds its slot number. This cycle's wires name it by its number
    // (LsuCommand::id).
    using LsuCommandSlots = CommandSlots<LsuCommand, limits::lsu_active_commands>;

    // (T) Trace phases and per-command stall counts of an LSU command, read only for its trace
    // slice. Updated in place by the decisions that see the stall: increments and set-once
    // fields, so their order cannot matter.
    struct LsuCommandPhases {
        uint64_t admit_cycle = 0;
        std::optional<uint64_t> requests_done_cycle;
        std::optional<uint64_t> first_return_cycle;
        uint64_t request_wait = 0;
        uint64_t rf_wait = 0;
        uint64_t egress_wait = 0;
    };

    // The egress FIFO is three pieces: the write port's open slot (EgressOpenSlot), a FIFO of
    // write requests (its head is the request pointer) and a FIFO of sectors (its head is the
    // slot the bus reads). A slot whose last word is written is pushed into both FIFOs at once.
    // EgressRequest is the request FIFO's entry: what the write request needs.
    struct EgressRequest {
        GmemClient client = GmemClient::lsu;
        uint8_t owner = 0;          // LSU: its command's slot. TMA: its store's record
        uint32_t index = 0;         // LSU: the command's request index this slot carries
        uint64_t sector_address = 0;
        uint64_t byte_enable = 0;
        uint64_t id = 0;            // (T) running slot number (trace / probe)
        uint64_t command = 0;       // (T) its command's number
    };
    struct EgressOpenSlot : EgressRequest {
        uint32_t words_total = 0;   // words the client writes into this slot
        uint32_t words_written = 0;
        // The words written so far. In hardware they are already in the RAM at the write
        // pointer's slot, and the push is the write pointer moving on.
        std::array<uint8_t, limits::sector_bytes> data{};
    };
    // The data FIFO's entry: the slot's sector (gmem.sector_bytes of it).
    struct EgressSector {
        std::array<uint8_t, limits::sector_bytes> data{};
        uint64_t id = 0;            // (T) running slot number: checked to be at the head
    };

    struct WriteAck {
        uint64_t dram_tick = 0;
        uint64_t request = 0;
        GmemClient client = GmemClient::lsu;
        uint32_t ack_record = 0;     // the store's record, among its client's records
        uint64_t command = 0;        // (T)
        std::optional<uint32_t> tag; // scalar scatter: the free-ID tag to return
    };

    // Where a TMA command is, from its descriptor read to its completion event.
    enum class TmaCommandState : uint8_t {
        descriptor,
        starting, // its walker's start is in the start pipeline (TmaWalkerStart)
        walking,
        data_complete,
        event_presented,
        launch_done, // the launch copy, its last sector landed: it leaves the queue next cycle
    };

    // One TMA command, from its push into the queue to its completion event's claim. The
    // decoded descriptor is not kept here: it goes into the walker's registers (TmaWalker).
    struct TmaCommand {
        static constexpr const char* unit = "TMA";                     // (CommandSlots' errors)
        static constexpr const char* capacity = "tma.queue_commands";
        uint64_t id = 0;            // the command's number (tma_command_number_)
        uint8_t slot = 0;           // the queue slot it holds (set when it takes one)
        // The instruction's operands: the opcode's direction, the descriptor's address, the
        // tile's coordinates (zero past the opcode's N), the buffer's and the barrier's shared
        // addresses (their low bits are not wired, src/tma_descriptor.hpp).
        TmaDirection direction = TmaDirection::load;
        uint32_t descriptor_address = 0;
        std::array<int32_t, tma_max_coordinates> coordinates{};
        uint32_t shmem_address = 0;
        uint32_t mbar_address = 0;
        TmaCommandState state = TmaCommandState::descriptor;
        uint64_t logical_bytes = 0;     // the tile's bytes: what its completion subtracts
        uint64_t useful_bytes = 0;      // (T) in-range bytes moved, for the trace
        uint32_t pending_load_writes = 0;    // sectors walked whose placement is not yet at the RAM
        uint32_t pending_store_captures = 0; // store sectors whose source read has not returned
        uint8_t store_record = 0;            // a store: its record in tma_store_records_
        bool walker_done = false;
        // The launch copy (start_launch_copy): no instruction, no descriptor, no barrier.
        // launch_landed: the bytes of the launch block whose placement has reached the RAM, in
        // order from its start.
        bool launch = false;
        uint32_t launch_landed = 0;
    };

    // The TMA's walker: one set of registers, serving the frontend command from its
    // descriptor's return to its last step (one command walks at a time). It steps once a
    // cycle (plan_tma_walker): an in-range run, a load's zero fill of an out-of-range stretch,
    // or a store's out-of-range stretch of one row, skipped whole.
    struct TmaWalker {
        // Computed at the descriptor's decode, loaded from the start pipeline, fixed for the
        // command.
        uint64_t row_step_global = 0;   // s_row x element bytes: one row to the next in gmem
        // Unshuffled shmem from one row to the next: the stored row (tile length x element
        // bytes) or, transposed, the element bytes.
        uint32_t row_step_shared = 0;
        uint16_t x_low = 0;             // the tile positions inside the tensor along dimension 0:
        uint16_t x_high = 0;            // [x_low, x_high)
        uint16_t y_low = 0;             // the tile rows inside the tensor: [y_low, y_high). Empty
        uint16_t y_high = 0;            // if the other two dimensions' coordinates are outside it
        uint16_t tile_length = 0;
        uint16_t tile_rows = 0;
        uint8_t element_bytes = 0;
        TileLayout layout = TileLayout::dense;
        bool transposed = false;
        uint32_t spacing = 0;           // swizzle64: the stored row's bytes
        // Stepped.
        // Global address of row y's element 0, modulo 2^64: exact wherever the row is in range
        // (it may start "negative").
        uint64_t row_global = 0;
        uint32_t row_shared = 0;        // unshuffled shared address of row y's element 0
        uint16_t x = 0;                 // the next element along the row
        uint16_t y = 0;                 // the row
    };

    // One stage of the walker's start pipeline (tma.walker_start_cycles register stages between
    // a command's descriptor return and the loading of its walker): the finished walker
    // registers and the command's queue slot. Only the frontend command is in it.
    struct TmaWalkerStart {
        uint8_t slot = 0;           // the command's queue slot
        uint64_t command = 0;       // (T) its number
        TmaWalker walker;
    };

    enum class TmaPortKind : uint8_t {
        descriptor,
        load_write,
        store_read,
    };

    // One shmem transaction of the TMA: its run and how many bank rounds it has been granted. A
    // load's placement (port-B write), a store's source read (A-read) or the descriptor read
    // (A-read: the run of the descriptor's words, dense). A round's pieces follow from the run
    // and the round number (tma_round_plan), so nothing per piece is held.
    struct TmaPortRequest {
        // One element of the run (its number), served in one round: its bytes lie in one shared
        // word.
        using Piece = uint8_t;
        TmaPortKind kind = TmaPortKind::descriptor;
        uint64_t sector_request = 0; // (T) a placement's sector request (the edge probe)
        TmaRun run;                  // run.command: the command
        uint32_t rounds = 0;         // bank rounds (tma_round_plan)
        uint32_t next_round = 0;     // rounds granted
    };

    // A placement ticket (tma_returns_): a TMA sector ready for its port-B write, either the
    // TMA stream's sector register, complete, or a zero fill (run.zero_fill: no bus data).
    struct TmaReturn {
        TmaRun run;
        uint64_t sector_request = 0; // (T) the request id (trace, probe)
    };

    // A TMA store sector register (tma.store_sector_registers of them, used as a ring in
    // reservation order: tma_store_head_ is the oldest held). A source read reserves the one
    // after the held ones and its rounds fill it by its index. The egress drains the head. Not
    // a FIFO: a register is written after it is taken.
    struct TmaStoreRegister {
        TmaRun run;                 // its run: each byte's place in `data`, the byte enables
        uint32_t rounds = 0;        // the source read's rounds
        std::array<uint8_t, limits::sector_bytes> data{}; // gmem.sector_bytes of it
        uint32_t returned = 0;      // source rounds whose words are in `data`
        uint32_t words_out = 0;     // words already written into the egress FIFO
        [[nodiscard]] bool complete() const { return returned == rounds; }
    };

    struct IssueAttempt {
        bool issued = false;
        WarpState state = WarpState::structural;
        std::string reason;
    };

    // =======================================================================
    // Register contents that change together (one Reg each, below)
    // =======================================================================

    struct DepbarEvent {
        uint32_t warp = 0;
        uint8_t bar = 0;
    };

    // One granted A-read round in the A-read pipeline. Its client and the fields that go with it
    // say where its words go at the port output: a write-back entry, a TMA store register, the
    // TMA frontend latch, the RMW engine's ALU or a probe's result.
    enum class ReadClient : uint8_t { load, probe, rmw, tma_frontend, tma_store };
    struct ReadBeat {
        ReadClient client = ReadClient::load;
        uint32_t slot = 0;                    // load: its write-back entry. tma_store: its register
        std::size_t round = 0;                // tma_*: the transaction's round
        // Word-aligned byte addresses, at most one per bank, and their contents, read at the RAM
        // sample.
        Bounded<uint32_t, limits::shmem_banks> addresses;
        Bounded<uint32_t, limits::shmem_banks> words;
        Bounded<uint8_t, limits::shmem_banks> lanes;  // load: each word's lane
        bool uniform = false;                 // load: lds.uni, its one word to every lane
        std::optional<MbarReadRequest> probe; // probe: the request
        std::optional<uint32_t> last_of_warp; // a SIMT read's last round: its warp (for fence.sh)
    };

    struct MbarWake {
        uint32_t address = 0;
        uint8_t phase = 0;
    };

    // A TMA placement's last round at the RAM: its command's load write ends.
    struct PlacementEnd {
        uint8_t slot = 0;        // the command's queue slot
        uint64_t command = 0;    // (T) its number
        uint32_t shared_end = 0; // the end of the run's bytes in shmem (the launch copy's mark)
    };

    // One granted write round in a write pipeline (A-write, port-B write), with the completions
    // that happen as it reaches the RAM. At most a word per bank, kept as the pieces it was made
    // of (hardware would hold a word and byte enables per bank).
    struct WriteBeat {
        Bounded<ShmemWrite, 4 * limits::shmem_banks> writes;
        std::optional<DepbarEvent> sts_done;  // an sts's last round: its depbar counts down
        std::optional<MbarWake> wake;         // an RMW write that flips the phase: the waiters wake
        std::optional<PlacementEnd> placed;   // a TMA placement's last round: its load write ends
        std::optional<uint32_t> last_of_warp; // a SIMT write's last round or RMW write: its warp
    };

    // What the RMW engine's ALU computed from the words it read: the word to write back (an
    // mbar's eight bytes, or an atomic's four in the low half) and, for an mbar operation that
    // flips the phase, the new phase.
    struct RmwUpdate {
        uint64_t word = 0;
        std::optional<uint8_t> wake_phase;
    };

    // The RMW engine: the operation in flight (while it holds one no store transaction starts:
    // store_pause()) and the fairness state between its requesters.
    struct RmwEngine {
        std::optional<ActiveMbarRmw> active;
        // The engine whose event was started last. When both engines hold an event, the other
        // engine's goes. Starts at mma, so the first such tie serves the TMA.
        MbarEngine last_served = MbarEngine::mma;
        // Whether the last start was the SIMT requester's (true) or an engine event's. When both
        // classes hold a request at a start, the class that did not start last goes. Starts
        // false, so the first such tie serves the SIMT requester.
        bool simt_started_last = false;
    };

    // The TMA's A-read transaction: a descriptor read, held until its last round's words are
    // back, or a store-source read, held until its last round's grant. The TMA starts no other
    // read while it is held.
    struct TmaReadTransaction {
        TmaPortRequest request;       // next_round: rounds granted
        uint32_t returned = 0;        // descriptor: rounds whose words are back
        uint32_t store_register = 0;  // store-source: the TMA store register its rounds land in
        // The frontend latch: the descriptor's bytes as its rounds come back.
        std::array<uint8_t, tma_descriptor_bytes> latch{};
    };

    // A-read's round-robin pointer over its new requesters (the read side, then the TMA), and
    // A-write's alternation bit.
    struct ShmemArbiters {
        uint32_t a_read = 0;
        // The last start on A-write was an RMW (true) or a store transaction (false). When an
        // RMW and a store both wait to start, the one that did not start last goes. Starts
        // false: the first contested start goes to the RMW.
        bool rmw_started_last = false;
        bool operator==(const ShmemArbiters&) const = default;
    };

    // The RF read decision's state, per RF bank: whether a ready async reader got no port
    // last cycle (that asks for a bubble), and the round-robin cursor over the async readers
    // (drive_rf_read_policy).
    struct RfReadPolicy {
        uint8_t denied = 0;
        uint32_t cursor = 0;
        bool operator==(const RfReadPolicy&) const = default;
    };

    // The RF write decision's state, per RF bank: the async_owed bit, the inhibit bit issue
    // reads and the round-robin cursor over the async writers' lines (drive_rf_write_policy).
    struct RfWritePolicy {
        uint8_t owed = 0;
        uint8_t inhibit = 0;
        uint32_t cursor = 0;
        bool operator==(const RfWritePolicy&) const = default;
    };

    // One warp's depbar counters, sb0..sb5: how many of the warp's instructions that count on
    // the depbar are admitted and not yet decremented. At most depbar_counter_max_ each.
    using DepbarCounters = std::array<uint32_t, 6>;
    // [0] the acc.ld engine, [1] the acc.st engine.
    using AccEngines = std::array<std::optional<AccTransfer>, 2>;

    // The MMA engine's queue and pipeline. (Its event register is separate.)
    struct MmaPipeline {
        // The commands in order, oldest first (mma.queue_commands at the most). Not a queue read
        // only at its head: the second can issue steps while the first still waits for its
        // results, and a result finds its command by the command's number.
        Bounded<MmaCommand, limits::mma_queue_commands> slots;
        std::optional<MmaFetch> fetch;  // the step whose rounds port B is granting
        // The core's operand latch, by element position: the A and B values of the step whose
        // rounds are arriving at the port output.
        std::array<uint16_t, mma_step_elements> latch{};
        // The held A block: written when a reloading step enters the core, used by the steps
        // after it.
        Bounded<uint16_t, limits::mma_block> a_held;
    };

    // The URF's multi-round operand read (the rounds: src/timing.hpp uniform_read_rounds). A tma
    // and an mma.async read more uniform registers than the two read ports give one round.
    // UrfReadRounds is the round counter both use, loaded at accept: while it has rounds left
    // after the one it samples next, issue refuses every uniform reader (urf_read_ports_held).
    struct UrfReadHeader {
        uint32_t warp = 0;
        uint32_t pc = 0;            // (S) PANIC text: the instruction's own pc
        uint64_t active_mask = 0;   // (S) the uniform operation's partial-mask PANIC
        DecodedInstruction instruction;    // the opcode and its registers: they pick each round's
    };
    struct UrfReadRounds {
        UrfReadHeader header;
        uint32_t round = 0;         // the round sampled next
        uint32_t later_rounds = 0;  // rounds still to sample after it
    };
    // A pair of uniform registers sampled for a tma, on its way to the URF output
    // (tma_read_pairs_) with its tag: which round it is and whether it is the command's last.
    // The tag keeps the words of back-to-back commands apart.
    struct TmaReadPair {
        uint32_t round = 0;                  // 0: buffer and barrier. Later rounds: two coordinates
        bool last = false;                   // the command's last round
        std::optional<UrfReadHeader> header; // round 0: the instruction's fields
        Bounded<uint32_t, limits::round_uniform_reads> words; // the values, in operand order
    };
    // The TMA operand read's holding register: the command being read, filled as its pairs
    // arrive. With the last pair the command is pushed into the TMA queue.
    struct TmaReadHolding {
        UrfReadHeader header;
        uint32_t buffer = 0;        // urS as read (its low bits are the sanitizer's)
        uint32_t barrier = 0;       // urM as read
        std::array<int32_t, tma_max_coordinates> coordinates{}; // zero until supplied
    };

    // The TMA's command slots (CommandSlots): each holds one command from the cycle its operand
    // read pushes it until it leaves. A command leaves from any slot: a store can be done before
    // an older load's placements have landed.
    using TmaCommandSlots = CommandSlots<TmaCommand, limits::tma_queue_commands>;
    // The TMA engine's command queue and walker bookkeeping. (Its event register, its shmem
    // transactions, the sector registers and the placement tickets are separate.)
    struct TmaQueue {
        TmaCommandSlots commands;               // tma.queue_commands slots
        std::optional<uint64_t> frontend;       // the command the descriptor read and walker serve
        std::optional<uint64_t> event_command;  // the command whose event the event register holds
        uint32_t credits_used = 0;              // of tma.sector_credits
        TmaWalker walker;                       // the frontend command's walk
    };

    // =======================================================================
    // Wires: this cycle's decisions
    // =======================================================================

    // ---- The register file's async ports (src/machine/rf.cpp) ----
    // Each async writer and reader presents at most one request a cycle, from its own Q. The RF
    // decides from the requests and gives each one a grant.

    // One bank's part of the RF write or read decision: the ports fixed issue holds now (the
    // calendar's bookings, or the read schedule's), whether a request is ready for the
    // bank, whether the bank offered a free write port, whether one was granted, how many ports
    // the grants take, and the bank's round-robin cursor after this cycle.
    struct RfBankDecision {
        uint32_t fixed = 0;
        bool ready = false;
        bool offered = false; // the write decision's: ready and a port free of fixed bookings
        bool granted = false;
        bool denied = false; // the read decision's: a ready reader got no port
        uint32_t ports = 0;
        uint32_t cursor_after = 0;
    };

    // The async writers' lines (RfWriterLines): a writer's request is the write it would make
    // now, its grant one bit.
    using RfWriteRequests = RfWriterLines<std::optional<RfWrite>>;

    // The RF write decision of this cycle, from the requests.
    struct RfWriteDecision {
        RfWriterLines<uint8_t> granted;
        std::array<RfBankDecision, limits::rf_banks> banks{};
        bool contested_offer = false;        // two or more banks offered a free port
        std::optional<uint8_t> winning_bank; // the one bank granted the shared late-write bus
    };

    // A side's collect stage as an async reader of the RF.
    static constexpr RfReader collect_reader(MemoryQueue side) {
        return side == MemoryQueue::shmem_read ? RfReader::read_collect : RfReader::write_collect;
    }
    // A read request: the register, and the second register of a pair wanted with it in this
    // cycle (an sts's data, a one-word stg's). The pair takes a port of its bank only if one is
    // left after the round-robin.
    struct RfReadRequest {
        uint32_t warp = 0;
        uint8_t reg = 0;
        std::optional<uint8_t> pair;
    };
    using RfReadRequests = RfReaderLines<std::optional<RfReadRequest>>;
    // A reader's grant: the words of each register granted, sampled now.
    struct RfReadGrant {
        std::optional<LaneWords> words;
        std::optional<LaneWords> pair_words;
    };

    // The RF read decision of this cycle, from the requests and the read schedule's reads now.
    struct RfReadDecision {
        RfReaderLines<RfReadGrant> granted;
        std::array<RfBankDecision, limits::rf_banks> banks{};
    };

    // A-read's port output -> a write-back entry (one round's words).
    struct WritebackFill {
        uint32_t entry = 0;
        Bounded<std::pair<uint32_t, uint32_t>, limits::lanes> lanes; // (lane, word)
    };

    // A-read's port output -> a TMA store register (one source round's words).
    struct TmaStoreFill {
        uint32_t store_register = 0;
        uint8_t slot = 0;          // the command's queue slot
        uint64_t command = 0;      // (T) its number
        // (byte offset in the sector, byte): at most a sector's.
        Bounded<std::pair<uint32_t, uint8_t>, limits::sector_bytes> bytes;
        bool last = false;         // the source read's last round: the register is complete
    };

    // LSU / TMA -> egress FIFO (the shared egress write port).
    struct EgressWrite {
        std::optional<GmemClient> client;        // who writes the egress FIFO this cycle
        std::optional<EgressOpenSlot> new_slot;  // a new grant opens this slot
        // (byte offset in the slot, word): a sector's at most.
        Bounded<std::pair<uint32_t, uint32_t>, limits::sector_bytes / 4> words;
        bool slot_complete = false;              // the open slot's last word lands now
        uint64_t lsu_command = 0;
        bool lsu_group_drained = false;          // a vector store's group left the store buffer
        bool lsu_store_drained = false;          // a scalar store's data left the store buffer
        bool tma_store_drained = false;          // the head TMA store register's last word leaves
    };

    // The TMA walker's step this cycle, planned from Q. none: nothing to do, or blocked. skip: a
    // store's out-of-range stretch passes (no sector). The others emit `run` when their
    // resource grants it.
    struct TmaWalkerPlan {
        enum class Sector : uint8_t { none, skip, zero_fill, load, store };
        Sector sector = Sector::none;
        TmaWalker walker_after;     // the walker after this step
        bool done_after = false;    // this step ends the tile
        TmaRun run;
        uint64_t sector_address = 0; // load / store: the run's sector
    };

    // What the TMA wants this cycle, from Q (independent of the LSU's wants).
    struct TmaRequests {
        std::optional<uint64_t> present;             // the command whose event it presents
        std::optional<MbarRmwRequest> present_event; // that event (complete_tx)
        std::optional<TmaPortRequest> placement;     // the front ticket's placement, to start
        std::optional<TmaPortRequest> a_read;        // a descriptor or store-source read to start
        std::optional<uint64_t> frontend;            // the frontend command (selection persists)
        bool frontend_reset = false;
        std::optional<TmaWalkerPlan> walker;
        std::optional<uint32_t> store_register;      // the store register a source read reserves
        bool write_request = false;                  // a TMA store sector is at the request pointer
    };

    // What the LSU wants on the request channel, from Q.
    struct LsuRequestWant {
        std::optional<uint64_t> command;  // its oldest command with requests left, if ready
    };

    // The gmem request channel: one accepted request per core cycle.
    struct RequestChannel {
        std::optional<GmemClient> granted;
        uint64_t lsu_command = 0;                  // the LSU command granted
        bool tma_write = false;                    // the TMA's grant is a store write, not a read
        bool egress_requested = false;             // the egress request FIFO's head is accepted
        bool walker_proceeds = false;              // the walker emits its sector this cycle
        // Request ids, assigned in the fixed order TMA write, walker sector, LSU (a zero fill
        // takes its id after them, in step_tma).
        uint64_t tma_write_id = 0;
        uint64_t walker_id = 0;                    // the walker's read sector
        uint64_t lsu_id = 0;
        std::optional<uint32_t> lsu_tag;           // the free-ID tag an LSU scalar request takes
        std::optional<GmemSectorRequest> accepted; // the request the controller queue takes
        std::optional<TmaRun> new_tma_read;        // a TMA read accepted now: its read record
        std::optional<LsuRead> new_lsu_read;       // an LSU read accepted now: its read record
    };

    // A slot's number and what goes into it.
    template <typename T>
    struct IntoSlot {
        uint32_t slot;
        T contents;
    };

    // The shmem grants of this cycle: one select per service.
    enum class AReadUser : uint8_t { none, read_side, rmw, tma };
    struct AReadGrant {
        AReadUser user = AReadUser::none;
        bool tma_start = false;           // tma: a new transaction, round 0 now
        std::optional<uint32_t> pointer_after; // a round-robin grant: the pointer's next value
        static AReadGrant to(AReadUser user) {
            AReadGrant grant;
            grant.user = user;
            return grant;
        }
    };
    enum class AWriteUser : uint8_t { none, store, rmw };
    struct AWriteGrant {
        AWriteUser user = AWriteUser::none;
        bool store_start = false;         // store: its first round (a store transaction starts)
        bool rmw_start = false;           // an RMW starts now (its store pause begins)
    };
    enum class BWriteUser : uint8_t { none, tma_continue, tma_start };

    // Shared memory this cycle (step_shmem): the RAM stage, the grants, their data paths.
    struct ShmemCycle {
        std::optional<ReadBeat> sampled;             // the read round at the RAM now and its words
        std::optional<ReadBeat> delivered;           // the read round at the port output now
        std::vector<ShmemWrite> writes;              // the write rounds at the RAM now
        std::size_t port_a_writes = 0;               // the first this many are port A's
        AWriteGrant a_write;
        std::optional<RmwStart> rmw_start;           // the requester the RMW engine takes now
        AReadGrant a_read;
        BWriteUser b_write = BWriteUser::none;
        std::optional<ReadBeat> a_read_beat;         // the rounds granted now, into their pipelines
        std::optional<WriteBeat> a_write_beat;
        std::optional<WriteBeat> b_write_beat;
        ShmemArbiters arbiters;                      // the arbiters after the grants
        // The warp whose own read / write has its last round granted now (an RMW: its final
        // write): the access is serviced.
        std::optional<uint32_t> read_serviced;
        std::optional<uint32_t> write_serviced;
        // The warp whose own access has its last round at the RAM now (a read's sample, a
        // write's landing): fence.sh's count.
        std::optional<uint32_t> read_at_ram;
        std::optional<uint32_t> write_at_ram;
        std::optional<uint32_t> probe_returned;      // a warp's probe is at the port output now
        // What the grants and returns do to their requesters.
        std::optional<uint32_t> writeback_reserved;  // the entry a load's first grant takes now
        std::optional<WritebackFill> writeback_fill; // a load round's words for its entry
        std::optional<uint32_t> atomic_fill;         // an atomic's old word, into its register
        // An atomic's RMW starts now: the old-word register is its.
        std::optional<AtomicReturn> atomic_reserved;
        std::optional<RmwUpdate> rmw_update;         // the RMW's update, entering ALU stage 0
        std::optional<ActiveMbarRmw> rmw_started;    // the operation the RMW engine takes now
        bool simt_rmw_started = false;               // rmw_start takes the write side's request
        // The two sides' stages this cycle (advance_shmem_sides): a collect stage's access moves
        // into serve, by side. A try_wait installs its wait slot as it leaves the queue.
        std::optional<ReadServe> read_serve_in;
        std::optional<WriteServe> write_serve_in;
        std::array<bool, shmem_sides> collect_out{};
        std::optional<IntoSlot<MbarWaitSlot>> wait_slot;
        bool tma_event_claimed = false;              // rmw_start takes the TMA's event register
        bool mma_event_claimed = false;              // ... the MMA's event register
        // The TMA read transaction's next value, when it changes.
        bool tma_read_changed = false;
        std::optional<TmaReadTransaction> tma_read_after;
        // A descriptor read's last words came back now: its latch.
        std::optional<TmaReadTransaction> tma_read_done;
        std::optional<uint32_t> tma_store_reserved;  // the store register a source read reserves
        std::optional<TmaStoreFill> tma_store_fill;  // a source round's words for its register
        // The placement transaction's next value, when it changes.
        bool tma_write_changed = false;
        std::optional<TmaPortRequest> tma_write_after;
        bool tma_sector_released = false;            // a placement's last round frees the register
        std::optional<PlacementEnd> tma_placed;      // a placement's last write reached the RAM now
        std::optional<uint32_t> park;                // a try_wait's probe back incomplete: it parks
    };

    // LSU: the ingress FIFO read port this cycle.
    struct IngressPluck {
        uint32_t words = 0;                               // read from the FIFO head (they leave it)
        // One word into a buffer. `lane` is the buffer word it goes into.
        struct LaneWrite { uint32_t buffer = 0; uint32_t lane = 0; uint32_t word = 0; };
        std::vector<LaneWrite> lanes;                     // words into the load buffer
        // Each stream's read records: the heads whose sector's last byte was consumed now (they
        // leave), and the bytes consumed of the head after.
        struct StreamHead {
            uint32_t finished = 0;
            uint32_t received = 0;
            bool changed = false;
        };
        StreamHead tma_reads;
        StreamHead lsu_reads;
        // The group whose first word claims the free load buffer now.
        struct LoadClaim {
            uint8_t slot = 0;         // its command's slot
            uint32_t group = 0;
            uint64_t lanes = 0;       // its active lanes
            uint32_t expected = 0;    // the words it brings
            uint32_t beats_total = 0; // the RF writes it needs
        };
        std::optional<LoadClaim> load_claim;
        std::optional<TmaSectorRegister> tma_sector_after; // the TMA sector register after its fill
        std::optional<TmaReturn> tma_ticket;               // the sector completed: placement ticket
    };

    // The placeholder controller's DRAM ticks this core cycle.
    struct ControllerTick {
        std::vector<IngressBeat> ingress_beats;          // bus -> ingress FIFO
        uint32_t egress_slots_freed = 0;                 // last beats left the FIFO head
        uint32_t tma_credit_releases = 0;                // TMA write acks
        std::vector<uint32_t> freed_tags;                // scatter write acks
        // Per acknowledgement record (store_acks_): its write acks now. Sized to the records by
        // the first ack of the cycle. Empty: none.
        std::vector<uint32_t> store_acks;
        // The same for the TMA's store records (tma_store_records_).
        Bounded<uint8_t, limits::tma_queue_commands> tma_store_acks;
    };

    // LSU: the store-data beat the oldest stg.v8 wants to read from the RF now (lsu_store_read).
    struct LsuStoreRead {
        uint64_t command = 0;        // the command's number
        uint8_t slot = 0;            // its command slot
        uint32_t warp = 0;
        uint8_t reg = 0;             // rS + beat
        uint32_t group = 0;          // the lane group this beat is for
        uint32_t beat = 0;           // which of rS .. rS+7
        uint64_t lanes = 0;          // the group's active lanes
        bool last_group = false;     // the command reads this register for the last time
        uint8_t read_depbar = 7;     // the command's read depbar (its last read lowers it)
    };
    // The LSU's store-data RF read (vector stores) on its way through the RF's read stages
    // (lsu_read_pipe_) to the store buffer.
    struct LsuRfRead {
        std::optional<uint8_t> command;  // the store's command slot
        LaneWords values;   // the register, every lane
        uint32_t group = 0;             // the lane group it is for
        uint32_t beat = 0;              // which of rS .. rS+7
        uint64_t lanes = 0;             // the group's active lanes: the words kept
    };

    // The front end this cycle, all from Q: the fetch grant, the word at the instruction
    // memory's output, and the branch in the issue register resolved.
    struct FetchGrant {
        std::optional<uint32_t> warp; // granted now: the memory samples its fetch_pc at this edge
        uint32_t pc = 0;              // the instruction's address (a multiple of 8)
    };
    struct FetchedInstruction {
        uint32_t warp = 0;
        BufferedInstruction word{};   // the memory output, decoded
    };
    struct BranchResolution {
        uint32_t warp = 0;
        bool taken = false;           // a redirect: a taken branch, or a sync that jumps
        uint32_t target = 0;          // taken: the warp's pc and fetch pc from the next cycle
        // The divergence stack (drive_divergence): the warp's active mask from the next cycle,
        // an entry pushed at this edge, the top entry leaving.
        std::optional<uint64_t> mask;
        std::optional<DivergenceEntry> push;
        std::size_t push_slot = 0;    // its memory word: warp x entries + depth
        bool pop = false;
    };

    // What an accepted instruction changes outside the issue unit now.
    struct IssueDecision {
        std::optional<uint32_t> popped;                   // the warp whose head was accepted
        uint8_t stall = 0;                                // ... its instruction's stall count
        bool sfu = false;                                 // ... an SFU op (its occupancy countdown)
        bool halt = false;                                // ... a halt: the warp's front end stops
        std::optional<IssuedBranch> branch;               // ... a branch: into the issue register
        std::optional<DepbarEvent> depbar_admission;      // ... the depbar it sets
        std::optional<DepbarEvent> read_depbar_admission; // ... and its read depbar
        std::optional<uint32_t> rf_write_bank;            // a fixed RF-write booking to this bank
        std::optional<std::size_t> rf_write_stage;        // ... at this stage of the write calendar
        std::optional<ArithmeticRead> arithmetic;         // into the arithmetic pipeline
        Bounded<RfReadBooking, limits::round_reads> rf_reads; // its bookings in the read schedule
        std::optional<DispatchEntry> dispatch;            // into the dispatch pipeline
        struct QueuePush {
            MemoryQueue queue = MemoryQueue::shmem_read;
            QueuedEntry entry;
        };
        std::optional<QueuePush> queued;                  // into a memory queue
        std::optional<UrfWrite> urf_write;                // into the URF write pipeline
        std::optional<UrfReadRounds> urf_rounds;          // a tma, an mma.async: the round counter
        std::optional<Credit> credit;                     // the credit it takes
        bool tma_store_record = false;                    // a tma.store: a store record's as well
    };

    // Everything a dispatched instruction hands to its unit (the unit takes it now).
    struct DispatchDecision {
        std::optional<MmaCommand> mma;
        struct AccAdmission { bool load = false; AccTransfer transfer; };
        std::optional<AccAdmission> acc;
    };

    // The load / store unit's front end this cycle (step_lsu_queue, and the RF read decision's
    // grant to a command slot).
    struct LsuFrontEnd {
        // The queue's head leaves now: the command it becomes, in the slot it takes.
        std::optional<LsuCommand> entering;
        // The command whose address is at the RF output now: its plan.
        struct Plan {
            uint64_t command = 0;
            Bounded<LsuSector, limits::lanes> sectors;
            uint32_t requests_total = 0;
            uint32_t ack_record = 0;     // a store's acknowledgement record (free in Q)
        };
        std::optional<Plan> plan;
        // A scalar store's data at the RF output now: into the store buffer.
        std::optional<std::pair<uint8_t, LaneWords>> store_data; // (its slot, every lane)
        // A command slot's registers sampled now (RfReader::lsu_collect, its pair included): into
        // the read stages.
        std::optional<LsuOperandRead> read;
    };

    // All of a cycle's wires, in the order tick() computes them.
    struct Wires {
        // The front end, from Q only.
        FetchGrant fetch;
        std::optional<FetchedInstruction> fetched;
        std::optional<BranchResolution> branch;
        // The divergence stack memory's output now: a pop's read of the new top, for its warp's
        // top copy (warp, entry).
        std::optional<std::pair<uint32_t, DivergenceEntry>> divergence_refilled;
        // The RF write decision: the async writers' grants, and per bank what the policy
        // registers take next.
        RfWriteDecision rf_write;
        // LSU commands leaving their slots: a load whose last RF write is granted now, a store
        // whose last sector request was accepted last cycle.
        Bounded<uint64_t, limits::lsu_active_commands> released_lsu_commands;
        // Per RF write port (bank x rf.write_ports_per_bank + port): the fixed write presented now,
        // entering rf_fixed_write_stage0_.
        std::vector<std::optional<RfWrite>> rf_fixed_stage0_writes;
        // The single late write granted now (from shmem's local select, the load buffer, or acc.ld),
        // entering rf_late_write_stage0_.
        std::optional<RfWrite> rf_late_stage0_write;
        // The predicate writes now. At most: the ALU's setp, the FPU's setp.f32, the URF write
        // port's usetp, a probe's result, and a completing try_wait per wait slot.
        Bounded<PredicateWrite, limits::warps + 4> predicate_writes;
        // The tmem writes at the RAM now (an MMA result block, an acc.st beat), as (physical
        // word, value). They land at this cycle's clock edge, after every tmem read of the cycle.
        Bounded<std::pair<uint32_t, uint32_t>, limits::mma_block> mma_tmem_writes;
        Bounded<std::pair<uint32_t, uint32_t>, limits::lanes> acc_st_tmem_writes;
        // The depbar completions, in the order they happened (collected from several steps).
        std::vector<DepbarEvent> depbar_completions;
        Bounded<uint32_t, limits::warps> completed_waits; // try-wait slots completed this cycle
        // Credits given back now, by resource (Credit): the entries their units free at this
        // edge (return_credit).
        std::array<uint8_t, credit_kinds> credit_returns{};
        // The egress write, request generation, the selects.
        EgressWrite egress;
        TmaRequests tma;
        LsuRequestWant lsu_want;
        RequestChannel channel;
        ShmemCycle shmem;
        // Next state of the MMA, the acc engines (acc_next) and the TMA queue (tma_next): each
        // is computed on a copy of its Q, and its driver commits it with what dispatch or the
        // operand read adds.
        MmaPipeline mma_next;
        // The MMA's pipelines this cycle: the round at the shmem RAM with the elements it
        // sampled, the round port B granted, the tag of the step entering the core, and the
        // result leaving the core with its tag.
        std::optional<MmaRead> mma_read_sampled;
        std::optional<MmaRead> mma_read_granted;
        std::optional<MmaTag> mma_tag_entering;
        std::optional<MmaWrite> mma_write_entering;
        std::optional<MbarRmwRequest> mma_present;    // a commit's arrival, into the event register
        AccEngines acc_next;
        // The acc.ld pipeline this cycle: the beat at the tmem RAM stage with the words it
        // sampled, the engine's next read entering stage 0, or a hold (its output is valid and
        // was denied the RF write).
        std::optional<AccLdBeat> acc_ld_sampled;
        std::optional<AccLdBeat> acc_ld_launch;
        bool acc_ld_hold = false;
        IngressPluck ingress;
        ControllerTick controller;
        TmaQueue tma_next;
        // The placement ticket entering tma_returns_ now, and whether its head leaves now (its
        // placement starts).
        std::optional<TmaReturn> tma_returns_pushed;
        bool tma_return_taken = false;
        // A walker start entering the start pipeline's stage 0 now (its descriptor came back
        // this cycle).
        std::optional<TmaWalkerStart> tma_walker_starting;
        // The TMA operand read's end: the holding register's next value, when it changes, and
        // the command its last pair pushes into the TMA queue.
        bool tma_holding_changed = false;
        std::optional<TmaReadHolding> tma_holding_after;
        std::optional<TmaCommand> tma_pushed;
        // The record a store pushed now takes (its index is the command's store_record), and
        // the walker's step on the frontend store's record: a write made, its walk finished.
        std::optional<TmaStoreRecord> tma_store_record_taken;
        struct TmaStoreWalk {
            uint8_t record = 0;
            bool write = false;
            bool walked = false;
        };
        std::optional<TmaStoreWalk> tma_store_walk;
        // The load / store unit's queue and command slots' front end.
        LsuFrontEnd lsu;
        // The arithmetic pipeline's stage 0: its instruction with the uniform registers and the
        // write mask it sampled now.
        std::optional<ArithmeticRead> arithmetic_sampled;
        // Per RF bank: the read schedule's read sampled now, entering the bank's read pipeline.
        std::vector<std::optional<RfReadWord>> rf_window_reads;
        DispatchDecision dispatch;
        // The async RF readers' grants and words, decided before issue.
        RfReadDecision rf_read;
        std::optional<AccStBeat> acc_st_read;  // the acc.st engine's beat read now
        LsuRfRead lsu_rf_read;                 // the LSU store-data beat read now
        // The collect stages' registers sampled now, every lane, by side: an access's address,
        // an sts's data (both from one read when they are one register).
        struct CollectSample {
            std::optional<LaneWords> address;
            std::optional<LaneWords> data;
        };
        std::array<CollectSample, shmem_sides> collect_sampled;
        // The memory queues (sample_newest): the newest entry's sample the cycle after its
        // issue, which is its lanes and its uniform operands. `dropped`: no lane is left and it
        // leaves its queue now. At most one queue has an entry to sample (one issue a cycle).
        // And each queue's head leaving now (never the entry dropped now).
        struct QueueSample {
            MemoryQueue queue = MemoryQueue::shmem_read;
            uint32_t warp = 0;
            uint64_t lanes = 0;
            Bounded<uint32_t, limits::round_uniform_reads> uniform_operands;
            bool dropped = false;
        };
        std::optional<QueueSample> queue_sample;
        std::array<bool, memory_queues> queue_pops{};
        // Issue.
        IssueDecision issue;
        // The front ends after this cycle (step_front_end, after issue), one per warp slot. A
        // vector on purpose: a Bounded of limits::warps front ends would build that many
        // instruction buffers on the host's stack every cycle, which was measurably slower.
        std::vector<WarpFrontEnd> front_end_next;
        // The RF read stage: the dispatch entries' uniform operands latched now (stage 0's issue
        // round, or a later round of an mma.async).
        Bounded<DispatchSample, 2> dispatch_samples;
        // The read stage's port uses, counted for its checks (not hardware): the read
        // schedule's RF samples by bank, the URF samples.
        struct RoundReads {
            std::array<uint32_t, limits::rf_banks> rf{};
            uint32_t urf = 0;
        };
        RoundReads round_reads;
        // The URF write pipeline: the write at the RAM now (it lands at this cycle's edge) and
        // the operands its stage-0 write samples now.
        std::optional<UrfWrite> urf_landing;
        std::optional<Bounded<uint32_t, limits::round_uniform_reads>> urf_sample;
        // The URF write pipeline's work this cycle, by stage: the write at that stage as it goes
        // on, or nothing for a usetp leaving at the uniform ALU's output.
        Bounded<std::pair<std::size_t, std::optional<UrfWrite>>, 4> urf_stage_work;
        // The round counter's tma round sampled now.
        std::optional<TmaReadPair> tma_sampled;
    };

    // =======================================================================
    // State
    // =======================================================================

    Config config_;
    Kernel kernel_;
    uint64_t cycle_ = 0;
    // Shadow state that only decides whether to PANIC. Write-only from here: the rule is at the
    // top of sanitizer.hpp.
    Sanitizer sanitizer_;
    // The roll call of everything clocked below: tick() ends with clocked_.commit(), and the
    // state report walks it.
    AllClocked clocked_{sanitizer_, cycle_};

    // ---- Memories (src/machine/memory.hpp: read and written through their ports) ----
    // Each memory is a black box (src/machine/blackbox.hpp). Beside it are its shape (built in
    // the constructor) and its declaration as a black box (read by declare_black_boxes). The
    // edge its writes land at: src/timing.hpp.
    std::vector<Warp> warps_;  // the launched warps (their slot numbers, fixed at launch)
    // The vector register file: one memory per bank, a row one lane-wide register (a write
    // enables lanes one by one). Warp w's register r is at rf_address(w, r).
    Memory<uint32_t> rf_{clocked_,Unit::register_file, "vector register file"};
    [[nodiscard]] MemoryShape rf_shape() const {
        return MemoryShape{config_.rf_banks, config_.rf_rows_per_bank, config_.lanes, uint64_t{32} * config_.lanes,
            config_.rf_read_ports_per_bank, config_.rf_write_ports_per_bank, config_.rf_read_latency_cycles,
            SameCycle::read_first};
    }
    [[nodiscard]] BlackBoxDeclaration rf_black_box() const {
        return memory_blackbox(rf_, "rf.read_latency_cycles",
            "the read schedule's booked reads; the shared-memory collect stages, the load / store unit's command-slot "
            "reads and store-data beats, the acc.st beats (the async readers, in the open)",
            config_.rf_write_depth_cycles == 1 ? "the RF stage-0 write registers (in the open)"
                                               : "the RF write pipelines' last stages (in the open)");
    }
    // A warp's rows in each bank: the kernel's register count over the banks, rounded up
    // (rf_address).
    uint32_t rf_rows_per_warp_ = 0;
    // The uniform register file: one memory of 32-bit words, warp w's register r at row
    // urf_row(w, r). Its ports are fixed: urf_read_ports and urf_write_ports (src/timing.hpp).
    Memory<uint32_t> urf_{clocked_,Unit::uniform_file, "uniform register file"};
    [[nodiscard]] MemoryShape urf_shape() const {
        return MemoryShape{1, std::size_t{config_.core_warps} * config_.urf_registers, 1, 32, urf_read_ports,
            urf_write_ports, config_.urf_read_latency_cycles, SameCycle::read_first};
    }
    [[nodiscard]] BlackBoxDeclaration urf_black_box() const {
        return memory_blackbox(urf_, "urf.read_latency_cycles",
            "the issue register's round, the round counter, the URF write pipeline's sample (in the open)",
            "the URF write pipeline's last stage (in the open)");
    }
    // Shared memory: one memory per bank of 4-byte words, word w of the byte address space in
    // bank w mod banks, row w / banks. A write enables bytes one by one. Two read and two write
    // ports per bank: port A is the A-read and A-write services', port B the tensor core's
    // operand reads and the TMA's placements.
    Memory<uint8_t> shmem_{clocked_,Unit::shared_memory, "shared memory"};
    [[nodiscard]] MemoryShape shmem_shape() const {
        // An mbar's two words are read and written in one round (a probe, an RMW's read and
        // write), so a one-bank shared memory's words are 8 bytes (shmem_word_bytes_). The
        // bank rounds still count 4-byte words.
        const uint32_t word_bytes = config_.shmem_banks == 1 ? 8 : 4;
        const std::size_t line_bytes = std::size_t{word_bytes} * config_.shmem_banks;
        return MemoryShape{config_.shmem_banks, (config_.shmem_bytes + line_bytes - 1) / line_bytes, word_bytes,
            uint64_t{8} * word_bytes, 2, 2, config_.shmem_read_latency_cycles, SameCycle::read_first};
    }
    [[nodiscard]] BlackBoxDeclaration shmem_black_box() const {
        return memory_blackbox(shmem_, "shmem.read_latency_cycles",
            "the A-read and port-B read pipelines' RAM stage (in the open)",
            "the A-write and port-B write pipelines' last stages (in the open)");
    }
    static constexpr uint32_t shmem_port_a = 0;
    static constexpr uint32_t shmem_port_b = 1;
    uint32_t shmem_word_bytes_ = 4; // its word's bytes (shmem_shape)
    std::vector<uint8_t> gmem_;                   // the controller's (outside the SM)
    // Tensor memory: one memory per fine bank of 32-bit words, physical word w (src/layout.hpp)
    // in fine bank w % fine_banks, row w / fine_banks. Of each fine bank's two read and two
    // write ports, port 0 is the MMA's (its C read, its results) and port 1 the accumulator
    // engines' (acc.ld reads, acc.st writes).
    Memory<uint32_t> tmem_{clocked_,Unit::tensor_core, "tensor memory"};
    [[nodiscard]] MemoryShape tmem_shape() const {
        return MemoryShape{config_.tmem_fine_banks, config_.tmem_words_per_fine_bank, 1, 32, 2, 2,
            config_.tmem_read_latency_cycles, SameCycle::read_first};
    }
    [[nodiscard]] BlackBoxDeclaration tmem_black_box() const {
        return memory_blackbox(tmem_, "tmem.read_latency_cycles",
            "the MMA core's step tags and the acc.ld pipeline at their RAM stage (in the open)",
            "the MMA result write and acc.st pipelines' last stages (in the open)");
    }
    static constexpr uint32_t tmem_port_mma = 0;
    static constexpr uint32_t tmem_port_acc = 1;
    [[nodiscard]] uint32_t read_tmem(uint32_t word, uint32_t port, const char* tag) {
        return tmem_.read(word % config_.tmem_fine_banks, word / config_.tmem_fine_banks, tag, port)[0];
    }
    [[nodiscard]] std::size_t tmem_words() const {
        return std::size_t{config_.tmem_fine_banks} * config_.tmem_words_per_fine_bank;
    }
    // The divergence stack memory: warp w's entry i at row w x entries + i. One write port (a
    // push) and one read port (a pop's refill of the top copy, its address in
    // divergence_refill_).
    Memory<DivergenceEntry> divergence_stack_{clocked_,Unit::branches, "divergence stack"};
    [[nodiscard]] MemoryShape divergence_stack_shape() const {
        return MemoryShape{1, std::size_t{config_.core_warps} * config_.core_divergence_stack_entries, 1,
            uint64_t{32} + config_.lanes, 1, 1, 1, SameCycle::read_first};
    }
    [[nodiscard]] BlackBoxDeclaration divergence_stack_black_box() const {
        return memory_blackbox(divergence_stack_, "a pop's new top the next cycle",
            "the divergence stack memory read register (in the open)",
            "the issue register's branch (a push; in the open)");
    }
    // The instruction memory: the kernel's words, one 64-bit instruction per row, loaded by the
    // host before the first cycle and never written. One read port, its address in fetch_read_.
    // Its size is the kernel's: the profile has none.
    Memory<uint64_t> instruction_memory_{clocked_,Unit::front_end, "instruction memory"};
    [[nodiscard]] MemoryShape instruction_memory_shape() const {
        return MemoryShape{1, kernel_.words.size(), 1, 64, 1, 0, instruction_read_cycles,
            SameCycle::read_only};
    }
    [[nodiscard]] BlackBoxDeclaration instruction_memory_black_box() const {
        return memory_blackbox(instruction_memory_, "a fetch's instruction word the next cycle",
            "the instruction memory read register (in the open)", "");
    }

    // ---- Registers: the declared storage boundaries ----
    // The front end: per warp slot its instruction buffer, PCs and halted bit, then the
    // instruction memory's read in flight and the issue register's branch.
    Regs<WarpFrontEnd> front_end_{clocked_,Unit::front_end, "instruction buffers (decoded instructions) and PCs"};
    Reg<std::optional<FetchRead>> fetch_read_{clocked_,Unit::front_end, "instruction memory read (address, tag)"};
    Reg<std::optional<IssuedBranch>> issue_branch_{clocked_,Unit::branches, "issue register: branch"};
    // The warp whose instruction was accepted last (0 at launch, and it holds while nothing
    // issues). Issue's scheduler drives it and tries it first, then the other warps from the
    // highest-numbered down. Fetch takes the same order (decide_fetch).
    Reg<uint32_t> last_issued_{clocked_,Unit::issue, "scheduler last issued warp"};
    // Per warp slot its active mask, stack depth and top copy, and the stack memory's one read
    // in flight.
    Regs<WarpDivergence> divergence_{clocked_,Unit::branches, "active masks, divergence stack depths and tops"};
    Reg<std::optional<DivergenceRefill>> divergence_refill_{clocked_,Unit::branches, "divergence stack memory read"};
    // State issue tests and other units complete. Per warp slot its depbar counters, each at
    // most depbar_counter_max_.
    Regs<DepbarCounters> depbar_{clocked_,Unit::issue, "depbar counters"};
    uint32_t depbar_counter_max_ = 0;
    // What issue tests for a wait mask: per warp slot one bit a counter. Made from the counters'
    // Q alone, never from a raise or completion of the same cycle, so both are seen a cycle late
    // (drive_depbar).
    Regs<uint8_t> depbar_nonzero_{clocked_,Unit::issue, "depbar nonzero bits (what issue tests)"};
    // Issue's credits, one member per Credit, each at most its resource's capacity
    // (credit_capacity). The TMA queue's starts at 1 when the launch copy's command is in the
    // queue at reset.
    Regs<uint8_t> credits_{clocked_,Unit::issue, "credits (one count per queue and engine)"};
    // The acknowledgement records beyond the command slots (Machine::Machine).
    uint32_t store_ack_records_detached_ = 0;
    // sync.mbar_wait_slots slots. Slot w is warp w's.
    Regs<std::optional<MbarWaitSlot>> mbar_wait_slots_{clocked_,Unit::barriers, "mbar wait slots"};
    // Shared memory: the two sides (each a queue, a collect stage and a serve stage), the
    // write-back buffer and the atomic's old-word register, the warps' counts, the RMW engine,
    // the services' pipelines and arbiters, the engines' event registers.
    // The three memory queues, by MemoryQueue: shared memory's two and the load / store unit's.
    Reg<MemoryQueueEntries> queues_[memory_queues]{
        {clocked_, Unit::shared_memory, "read queue"},  // shmem.read_queue_entries
        {clocked_, Unit::shared_memory, "write queue"}, // shmem.write_queue_entries
        {clocked_, Unit::load_store, "LSU queue"}};     // lsu.queue_entries
    // The sides' collect stages, by side (queue_index of its queue).
    Reg<std::optional<ShmemCollect>> collects_[shmem_sides]{
        {clocked_, Unit::shared_memory, "read side: collect stage"},
        {clocked_, Unit::shared_memory, "write side: collect stage"}};
    Reg<std::optional<ReadServe>> read_serve_{clocked_,Unit::shared_memory, "read side: serve stage"};
    Reg<std::optional<WriteServe>> write_serve_{clocked_,Unit::shared_memory, "write side: serve stage"};
    // shmem.writeback_entries entries.
    Regs<std::optional<WritebackEntry>> writeback_{clocked_,Unit::shared_memory, "write-back buffer"};
    Reg<std::optional<AtomicReturn>> atomic_return_{clocked_,Unit::barriers, "atomic old-word register"};
    // Per warp slot.
    Regs<ShmemWarpCounts> shmem_counts_{clocked_,Unit::shared_memory,
        "per-warp shmem counts, their nonzero bits and probe bits"};
    Reg<RmwEngine> rmw_{clocked_,Unit::barriers, "RMW engine"};
    // A-read: shmem.port_a_depth stages to the RAM, where the round's words are sampled, then
    // shmem.read_latency_cycles to the port output (the last stage). A-write and port-B write:
    // shmem.port_a_depth stages to the RAM (the last stage), where the bytes land.
    Pipe<ReadBeat> a_read_pipe_{clocked_,Unit::shared_memory, "A-read pipeline"};
    Pipe<WriteBeat> a_write_pipe_{clocked_,Unit::shared_memory, "A-write pipeline"};
    Pipe<WriteBeat> b_write_pipe_{clocked_,Unit::shared_memory, "port-B write pipeline"};
    // The RMW engine's ALU stages (shmem.rmw_compute_cycles of them): the update enters stage 0
    // when the read's words are at the port output, and its write is granted from the last.
    Pipe<RmwUpdate> rmw_alu_{clocked_,Unit::barriers, "RMW engine: ALU stages"};
    Reg<ShmemArbiters> shmem_arbiters_{clocked_,Unit::shared_memory, "shmem A-read / A-write arbiters"};
    // The engines' event registers, one entry each: the RMW engine's requesters beside the
    // write side's serve stage. The TMA's holds a complete_tx (a command's data complete, or
    // the host's complete_mbar_tx), the MMA's a commit's arrive.
    Reg<std::optional<MbarRmwRequest>> tma_mbar_event_{clocked_,Unit::barriers, "TMA mbar event register"};
    Reg<std::optional<MbarRmwRequest>> mma_mbar_event_{clocked_,Unit::barriers, "MMA mbar event register"};
    // The MMA and the accumulator transfers.
    Reg<MmaPipeline> mma_{clocked_,Unit::tensor_core, "MMA queue and pipeline"};
    // The next MMA command's number (a commit takes one too): a result's tag and a step's last
    // round find their command in the queue by it.
    Reg<uint64_t> mma_command_number_{clocked_,Unit::tensor_core, "MMA command number", 1};
    // The port-B read pipeline: shmem.port_a_depth stages to the shmem RAM, where a round's
    // elements are sampled, then shmem.read_latency_cycles to the port output (the last stage).
    Pipe<MmaRead> mma_reads_{clocked_,Unit::tensor_core, "MMA port-B read pipeline"};
    // The steps in the core and on their way to tmem (MmaTag): the core's black box, the tags
    // beside it (mma.result_latency_cycles stages) and the results' write pipeline
    // (tmem.port_depth stages, the last at the tmem RAM).
    BlackBox<MmaBlock, std::deque<MmaCoreStep>> mma_core_{clocked_,Unit::tensor_core, "MMA core"};
    Pipe<MmaTag> mma_tags_{clocked_,Unit::tensor_core, "MMA core: step tags"};
    Pipe<MmaWrite> mma_writes_{clocked_,Unit::tensor_core, "MMA result write pipeline"};
    Reg<AccEngines> acc_engines_{clocked_,Unit::tensor_core, "acc transfer engines"};
    // The acc.ld engine's pipeline: tmem.port_depth stages to the tmem RAM, then
    // tmem.read_latency_cycles to the output, the last stage. The whole pipeline holds while
    // the RF write decision denies its output.
    Pipe<AccLdBeat> acc_ld_pipe_{clocked_,Unit::tensor_core, "acc.ld pipeline"};
    // The acc.st engine's beats on their way to tmem: the RF's read stages, then
    // tmem.port_depth stages to the RAM, the last stage.
    Pipe<AccStBeat> acc_st_pipe_{clocked_,Unit::tensor_core, "acc.st pipeline"};
    // TMA.
    Reg<TmaQueue> tma_{clocked_,Unit::tma, "TMA command queue"};
    // The next TMA command's number. The launch copy takes 0 at reset.
    Reg<uint64_t> tma_command_number_{clocked_,Unit::tma, "TMA command number"};
    Pipe<TmaWalkerStart> tma_walker_start_pipe_{clocked_,Unit::tma, "TMA walker start pipeline"};
    // The TMA's shmem transactions. Round 0 of each is granted in the cycle tma_requests builds
    // it, so the placement's register holds only the rounds after the first.
    Reg<std::optional<TmaPortRequest>> tma_write_txn_{clocked_,Unit::tma, "TMA placement transaction"};
    Reg<std::optional<TmaReadTransaction>> tma_read_txn_{clocked_,Unit::tma, "TMA read transaction"};
    Reg<TmaSectorRegister> tma_sector_{clocked_,Unit::tma, "TMA sector register"};
    // The placement tickets (TmaReturn): tma.sector_credits entries, one write port. A sector
    // the ingress completes has the port before the walker's zero fill.
    Fifo<TmaReturn> tma_returns_{clocked_,Unit::tma, "TMA placement tickets"};
    // tma.store_sector_registers registers, and the ring's head (the oldest held one, which the
    // egress drains).
    Regs<std::optional<TmaStoreRegister>> tma_store_registers_{clocked_,Unit::tma, "TMA store sector registers"};
    Reg<uint32_t> tma_store_head_{clocked_,Unit::tma, "TMA store sector registers: head"};
    // The URF's round counter (UrfReadRounds), then the TMA operand read's URF read stages with
    // their tags and its holding register.
    Reg<std::optional<UrfReadRounds>> urf_read_rounds_{clocked_,Unit::uniform_file, "URF operand read: round counter"};
    Pipe<TmaReadPair> tma_read_pairs_{clocked_,Unit::tma, "TMA operand read: URF read stages and tags"};
    Reg<std::optional<TmaReadHolding>> tma_holding_{clocked_,Unit::tma, "TMA operand read: holding register"};
    // LSU.
    Reg<LsuCommandSlots> lsu_commands_{clocked_,Unit::load_store, "LSU command slots"};
    // The next LSU command's number.
    Reg<uint64_t> lsu_command_number_{clocked_,Unit::load_store, "LSU command number"};
    // [load_buffer] and [store_buffer].
    Regs<LsuBuffer> lsu_buffers_{clocked_,Unit::load_store, "LSU load and store buffers"};
    static constexpr uint32_t load_buffer = 0;
    static constexpr uint32_t store_buffer = 1;
    Fifo<IngressWord> ingress_{clocked_,Unit::load_store, "ingress FIFO"};
    Reg<std::optional<EgressOpenSlot>> egress_open_{clocked_,Unit::load_store, "egress FIFO: the write port's open slot"};
    Fifo<EgressRequest> egress_requests_{clocked_,Unit::load_store, "egress FIFO: write requests"};
    Fifo<EgressSector> egress_data_{clocked_,Unit::load_store, "egress FIFO: sectors"};
    // The read records, one FIFO per read stream, and the bytes consumed of each head's sector.
    Fifo<TmaRun> tma_reads_{clocked_,Unit::tma, "read records: TMA stream"};
    Fifo<LsuRead> lsu_reads_{clocked_,Unit::load_store, "read records: LSU stream"};
    Reg<uint32_t> tma_read_received_{clocked_,Unit::tma, "read records: TMA stream head's bytes consumed"};
    Reg<uint32_t> lsu_read_received_{clocked_,Unit::load_store, "read records: LSU stream head's bytes consumed"};
    // One bit per free-ID tag (lsu.sectors_in_flight of them). 1: in flight.
    Regs<uint8_t> free_id_tags_{clocked_,Unit::load_store, "free-ID tags"};
    // The stores whose acknowledgements are not all in: one record each, from the store's plan
    // until the cycle after its last acknowledgement. The store's command slot is free long
    // before. How many records there are is worked out in Machine::Machine.
    Regs<StoreAckRecord> store_acks_{clocked_,Unit::load_store, "stores awaiting acknowledgement"};
    // The TMA's stores whose writes are not all acknowledged: tma.queue_commands records
    // (TmaStoreRecord). A tma.store takes a record's credit at its issue, so the next tma.store
    // waits at issue while every record is taken.
    Regs<TmaStoreRecord> tma_store_records_{clocked_,Unit::tma, "TMA stores awaiting acknowledgement"};
    // The RF write path: the fixed units (black boxes, each with its output register), split stage
    // 0 (one fixed register per bank write port plus one shared late-write register), and the
    // downstream write pipelines (rf.write_depth_cycles - 1 stages per port, fed by a 2:1 merge).
    std::array<BlackBox<ArithmeticResult>, arithmetic_units> arithmetic_black_boxes_{{
        {clocked_,Unit::arithmetic, "ALU"},
        {clocked_,Unit::arithmetic, "FPU"},
        {clocked_,Unit::arithmetic, "special-function unit"},
    }};
    // The units slowest first: at one port cycle their results are presented in the order they
    // executed.
    std::array<ArithmeticUnit, arithmetic_units> units_slowest_first_{};
    Regs<std::optional<RfWrite>> rf_fixed_write_stage0_{clocked_, Unit::register_file,
        "RF write stage 0 (fixed), per port"};
    Reg<std::optional<RfWrite>> rf_late_write_stage0_{clocked_, Unit::register_file, "RF write stage 0 (late)"};
    std::deque<Pipe<RfWrite>> rf_write_pipes_;
    // The predicate files: per warp slot seven predicates of core.lanes bits. Flip-flops, not a
    // memory (src/timing.hpp). Predicate p of warp w is member predicate_index(w, p), and bit l
    // is lane l.
    Regs<uint64_t> predicates_{clocked_,Unit::register_file, "predicate files"};
    static constexpr uint32_t predicates_per_warp = 7;
    [[nodiscard]] static std::size_t predicate_index(uint32_t warp, uint32_t predicate) {
        return std::size_t{warp} * predicates_per_warp + predicate;
    }
    Regs<RfWritePolicy> rf_write_policy_{clocked_,Unit::register_file, "RF write policy (async_owed, inhibit, cursor), per bank"};
    // Ordered bank priority for the shared late-write bus: the first offering bank wins and moves
    // to the back only on a contested (multi-bank) offer.
    Regs<uint8_t> rf_write_bank_order_{clocked_, Unit::register_file, "RF write bank priority order"};
    Regs<RfReadPolicy> rf_read_policy_{clocked_,Unit::register_file, "RF read policy (denied, cursor), per bank"};
    // The read window, one of each per bank (built in the constructor, src/machine/rf.cpp).
    // The read schedule: the bank's read port's coming cycles, each free or booked for one
    // read. The last stage is this cycle's read, the stage before it the next cycle's
    // (read_schedule_stage). Issue books the cycles after its own, rf.read_window_cycles of
    // them, and the async readers take a cycle whose last stage is empty.
    std::deque<Pipe<RfBookedRead>> rf_read_schedule_;
    // The bubbles: cycles of the same port that issue may not book, in the same stages. One
    // enters at stage 0 (the window's last cycle) and none while another is in the pipeline.
    std::deque<Pipe<RfReadBubble>> rf_read_bubbles_;
    // The read pipeline behind the port: a booked read's words through the RAM's read stages
    // (rf.read_latency_cycles) and then the holding stages (rf.read_window_cycles - 1), where
    // a read of an early cycle waits for its instruction's last. Nothing else holds them.
    std::deque<Pipe<RfReadWord>> rf_read_pipes_;
    // Issue -> units: the dispatch pipeline (issue_to_dispatch stages), carrying engine
    // instructions (DispatchEntry). An instruction dispatches from the last stage.
    Pipe<DispatchEntry> dispatch_pipe_{clocked_,Unit::dispatch, "dispatch pipeline"};
    // The LSU's store-data RF reads travelling to the store buffer: the RF's read stages. The
    // last stage is the RF output.
    Pipe<LsuRfRead> lsu_read_pipe_{clocked_,Unit::load_store, "LSU store-data read pipeline"};
    // The command slots' register reads (their addresses, a scalar store's data) travelling to
    // the RF output the same way.
    Pipe<LsuOperandRead> lsu_collect_pipe_{clocked_,Unit::load_store, "LSU command slots' read pipeline"};
    // The URF write pipeline (UrfWrite): the uniform ALU's and r2ur's path from the issue
    // register to the URF RAM.
    Pipe<UrfWrite> urf_pipe_{clocked_,Unit::uniform_file, "URF write pipeline"};

    // ---- Unit-internal state (only its own unit's code touches it) ----
    // Issue: the scheduler's registers (drive_scheduler), and last_issued_ above.
    // Per warp slot, its stall countdown: the cycles before the warp may issue again. It loads
    // the accepted instruction's stall count less one (the count includes the accept's own
    // cycle), and the warp is held while it is nonzero.
    Regs<uint8_t> stall_left_{clocked_,Unit::issue, "stall countdowns"};
    // The special-function unit's occupancy countdown. An SFU op holds the unit for
    // sfu_occupancy() cycles, one per lane group: the countdown loads that less one at the
    // accept, and an SFU op may be accepted when it is 0.
    Reg<uint32_t> sfu_busy_{clocked_,Unit::issue, "SFU occupancy countdown"};
    [[nodiscard]] uint32_t sfu_occupancy() const { return (config_.lanes + config_.sfu_lanes - 1) / config_.sfu_lanes; }
    // The arithmetic pipeline: issue_to_operands stages, an instruction beside its reads. It
    // samples its uniform registers and its write mask in stage 0 and executes from the last
    // stage, when a read in the read window's last cycle is at the RF output.
    Pipe<ArithmeticRead> arithmetic_reads_{clocked_,Unit::arithmetic, "arithmetic pipeline: issue to operands"};
    // The RF write ports' reservation calendar: a count of booked ports per bank in each stage.
    // The last stage is this cycle's port, the stage before it the next cycle's, and so on.
    // Fixed issue books a future cycle only (write_calendar_stage), and the async writers take
    // what the current cycle has free.
    Pipe<Bounded<uint32_t, limits::rf_banks>> write_calendar_{clocked_,Unit::register_file, "RF write calendar"};
    // The gmem controller (outside the SM): its queue, its bus entry and its B channel
    // (pending_write_acks_: an acknowledgement per write whose last beat has left and whose
    // acknowledgement is not yet due). The queue and the bus entry together hold at most
    // gmem.queue_sectors.
    std::deque<GmemSectorRequest> gmem_queue_;
    std::optional<GmemSectorRequest> gmem_bus_;
    // The bus's last data beat: its DRAM tick and direction (true: a read). The controller's
    // own state, for gmem.turnaround_dram_ticks.
    std::optional<uint64_t> gmem_last_beat_tick_;
    bool gmem_last_beat_load_ = false;
    std::deque<WriteAck> pending_write_acks_;
    ControllerTestOrder controller_test_order_ = ControllerTestOrder::fifo;
    // The request channel's arbitration register (the SM's, beside the controller it feeds):
    // the client whose request the channel accepted last, which yields a tie
    // (select_request_channel). The LSU at reset, so the TMA asks first.
    Reg<GmemClient> request_channel_last_{clocked_, Unit::load_store, "request channel: client accepted last",
        GmemClient::lsu};
    std::optional<uint32_t> last_served_read_stream_; // interleave_ordered_streams test order
    uint64_t dram_tick_ = 0;
    uint64_t dram_phase_ = 0;
    // (T) Running numbers no decision depends on, so not machine state: an egress slot's number
    // (the check that writes leave in FIFO order, and the edge probe) and a gmem request's (the
    // trace, the edge probe and the sanitizer's stream-order check). A gmem request number may
    // be taken several times in one cycle.
    uint64_t next_egress_slot_id_ = 0;
    uint64_t next_gmem_request_id_ = 0;
    // The launch record (src/image.hpp): the registers the host writes before the first cycle,
    // read-only after. None: nothing to copy.
    struct LaunchRegisters {
        uint64_t global_address = 0;
        uint32_t shared_address = 0;
        uint32_t bytes = 0;
        Bounded<LaunchFlag, 6> flags; // at most core.launch_flags, one per depbar
    };
    Reg<std::optional<LaunchRegisters>> launch_record_{clocked_,Unit::launch, "launch record"};
    // (T) trace-only per-command LSU phases.
    std::map<uint64_t, LsuCommandPhases> lsu_phases_;
    bool edge_probe_enabled_ = false;
    std::vector<LsuEdgeEvent> edge_events_;
    std::optional<TraceRecorder> trace_;

    // The driver-shuffle test seam.
    std::optional<std::mt19937_64> shuffle_;
    // Off-by-default observer stream for rtl/issue_tb.sv lockstep replay.
    std::ostream* issue_port_dump_ = nullptr;

    // =======================================================================
    // tick(): decisions (wires) in dependency order, then drivers, then commit
    // =======================================================================
    // Machine::tick (src/machine/machine.cpp) fixes the order the decisions run in. That order is
    // a constraint: a decision reads registers' Q, memories and the wires computed before it.

    // ---- the front end, from Q only: fetch, the memory output, the branch ----
    [[nodiscard]] FetchGrant decide_fetch() const;
    [[nodiscard]] std::optional<FetchedInstruction> instruction_memory_output();
    // The decoder at the memory's output: one word's buffer entry, from the word and the profile.
    [[nodiscard]] BufferedInstruction predecode(uint64_t word) const;
    [[nodiscard]] std::optional<BranchResolution> resolve_branch() const;
    [[nodiscard]] std::optional<std::pair<uint32_t, DivergenceEntry>> divergence_memory_output();
    void land_divergence_push(const Wires& w);
    // Whether the control instruction in the issue register holds its warp (no issue, no fetch)
    // until it resolves: every one but ssy.
    [[nodiscard]] static bool holds_its_warp(const IssuedBranch& branch);
    // After issue: every warp's front end after this cycle (pop, landing, halt, redirect, fetch
    // pc), and its trace.
    void step_front_end(Wires& w);
    // ---- RF write path: the async writers' requests, the decision, the port, the RAM stage ----
    [[nodiscard]] std::vector<std::optional<RfWrite>> writeback_rf_writes() const;
    [[nodiscard]] std::optional<RfWrite> atomic_return_rf_write() const;
    [[nodiscard]] std::optional<RfWrite> shmem_rf_write(
        const RfWriteRequests& requests, const RfWriterLines<uint8_t>& granted) const;
    [[nodiscard]] std::optional<RfWrite> load_buffer_rf_write() const;
    [[nodiscard]] std::optional<RfWrite> acc_ld_rf_write() const;
    [[nodiscard]] RfWriteDecision decide_rf_writes(const RfWriteRequests& requests) const;
    [[nodiscard]] uint32_t writes_booked_now(uint32_t bank) const;
    void rf_write_port(const FixedRfWrites& fixed, const RfWriteRequests& requests, Wires& w);
    [[nodiscard]] const std::optional<RfWrite>& rf_stage0_output(std::size_t port) const;
    [[nodiscard]] const std::optional<RfWrite>& rf_ram_write(std::size_t port) const;
    void take_load_buffer_grant(const std::optional<RfWrite>& request, Wires& w);
    void rf_ram_stage(Wires& w);
    void land_rf_writes();
    void release_lsu_command(Wires& w, uint64_t id);
    void release_requested_stores(Wires& w);
    void complete_stores(Wires& w);
    [[nodiscard]] uint32_t free_store_ack_record() const;
    void complete_tma_stores(Wires& w);
    [[nodiscard]] uint8_t free_tma_store_record() const;
    [[nodiscard]] uint32_t write_acks_in_flight_max(uint32_t extra_dram_ticks) const;
    // The load buffer's group: the buffer word lane `lane` takes its next write's word from, and
    // whether that write is its command's last.
    [[nodiscard]] uint32_t load_buffer_word(const LsuCommand& command, const LsuBuffer& buffer, uint32_t lane) const;
    [[nodiscard]] bool load_buffer_write_ends_command(const LsuCommand& command, const LsuBuffer& buffer) const;
    // ---- store path: before the requests (it frees a TMA store register or the store buffer) ----
    EgressWrite decide_egress_write();
    // ---- request generation (the two are independent: any order) ----
    [[nodiscard]] TmaRequests tma_requests(const EgressWrite& egress) const;
    [[nodiscard]] LsuRequestWant lsu_request_want() const;
    // ---- shared resources: one select each ----
    RequestChannel select_request_channel(const TmaRequests& tma, const LsuRequestWant& lsu);
    void assign_channel_requests(RequestChannel& channel, const TmaRequests& tma);
    void accept_tma_read(RequestChannel& channel, const TmaWalkerPlan& plan);
    void accept_lsu_request(RequestChannel& channel);
    // shmem: the RAM stage, one select per service, their data paths.
    void step_shmem(Wires& w);
    void shmem_ram_stage(ShmemCycle& shmem);
    struct ShmemWord {
        uint32_t bank = 0;
        uint32_t row = 0;
        uint32_t byte = 0; // the byte's place in the word
    };
    [[nodiscard]] ShmemWord shmem_word(uint32_t byte_address) const;
    [[nodiscard]] uint32_t read_shmem_word(uint32_t byte_address, uint32_t port, const char* tag);
    void land_shmem_writes(const Wires& w);
    [[nodiscard]] std::size_t shmem_bytes() const { return config_.shmem_bytes; }
    void commit_shmem_writes(Wires& w);
    void deliver_shmem_read(Wires& w);
    [[nodiscard]] AWriteGrant select_a_write() const;
    [[nodiscard]] std::optional<RmwStart> select_rmw_admission(const Wires& w) const;
    [[nodiscard]] AReadGrant select_a_read(const Wires& w) const;
    [[nodiscard]] BWriteUser select_b_write(const Wires& w) const;
    void serve_rmw_start(Wires& w);
    void serve_a_read(Wires& w);
    void serve_a_write(Wires& w);
    void serve_b_write(Wires& w);
    // ---- the MMA and the acc engines: one calculation each on a copy of Q ----
    // After step_shmem: a commit may present into the event register the RMW engine claims now.
    void step_mma(Wires& w);
    void step_acc_transfers(Wires& w);
    void step_acc_ld(std::optional<AccTransfer>& engine, Wires& w);
    std::optional<AccLdBeat> launch_acc_ld_beat(std::optional<AccTransfer>& engine);
    void sample_acc_ld_beat(AccLdBeat& beat);
    void step_acc_st(std::optional<AccTransfer>& engine, Wires& w);
    // After step_shmem: a wake this cycle wins over the deadline.
    void decide_mbar_timeouts(Wires& w);
    IngressPluck decide_ingress(const Wires& w);
    void step_gmem_controller(Wires& w);
    void step_tma(Wires& w);
    // ---- the TMA operand read's end: the pair at the URF output now, the push ----
    void arrive_tma_operands(Wires& w);
    [[nodiscard]] TmaCommand tma_command_from(const TmaReadHolding& holding, Wires& w);
    [[nodiscard]] bool urf_read_ports_held() const;
    // The value uniform register `reg` of `warp` will have at a sample next cycle: its Q, or the
    // write landing at this cycle's edge. The sanitizer's issue-time look at a tmem pointer.
    [[nodiscard]] uint32_t uniform_at_next_sample(uint32_t warp, uint8_t reg) const;
    // ---- dispatch: the dispatch pipeline's end, the unit takes it ----
    void dispatch_issued(Wires& w);
    void hand_over(const DispatchEntry& op, Wires& w);
    void dispatch_mma(const DispatchEntry& op, Wires& w);
    void dispatch_acc_transfer(const DispatchEntry& op, Wires& w);
    // ---- the load / store unit's queue and command slots (src/machine/lsu.cpp) ----
    // The newest entry's sample (and the drop of one left with no lane), the head's move into a
    // command slot (one the RF write grant released in this cycle included), and the plan of the
    // command whose address is at the RF output now.
    void step_lsu_queue(Wires& w);
    void advance_lsu_queue(Wires& w);
    [[nodiscard]] LsuCommand lsu_command_from(const QueuedEntry& entry) const;
    void plan_arriving_address(Wires& w);
    [[nodiscard]] const LsuCommand* lsu_collect_command() const;
    [[nodiscard]] std::optional<RfReadRequest> lsu_collect_rf_read() const;
    void take_lsu_collect_read(Wires& w);
    // ---- the memory queues (src/machine/dispatch.cpp) ----
    // The entry issue hands a queue, the newest entry's sample the cycle after its issue (and the
    // drop of one left with no lane), and the head leaving.
    [[nodiscard]] QueuedEntry queued_entry(const Warp& warp, const Instruction& inst, const IssuePlan& plan) const;
    [[nodiscard]] static std::vector<std::pair<uint8_t, AsyncReader>> late_vector_reads(const Instruction& inst);
    void sample_newest(MemoryQueue queue, Wires& w);
    void drop_queued(const QueuedEntry& entry, Wires& w);
    [[nodiscard]] uint64_t sampled_lanes(const QueuedEntry& entry) const;
    [[nodiscard]] static QueuedEntry with_sample(QueuedEntry entry, const Wires::QueueSample& sample);
    [[nodiscard]] QueuedEntry leaving_head(MemoryQueue queue, const Wires& w) const;
    [[nodiscard]] bool head_may_leave(MemoryQueue queue) const;
    static void pop_queue(Wires& w, MemoryQueue queue);
    [[nodiscard]] static Credit queue_credit(MemoryQueue queue);
    // A collect's register reads (a side's collect stage, a command slot): the register it asks
    // for next, and what a granted read latches.
    struct CollectRead { bool address = false; bool data = false; };
    [[nodiscard]] static std::optional<uint8_t> next_collect_register(
        const DecodedInstruction& inst, bool pair, bool address_read, bool data_read, bool data);
    [[nodiscard]] static CollectRead collect_read(const DecodedInstruction& inst, bool pair, bool address_read, bool named);
    // ---- shared memory's two sides (src/machine/shmem.cpp) ----
    // The sanitizer's record of a queued access at its sample.
    void record_queued_access(const QueuedEntry& entry);
    // The queues, collect and serve stages after this cycle's grants.
    void advance_shmem_sides(Wires& w);
    [[nodiscard]] bool collect_ready(const ShmemCollect& collect) const;
    [[nodiscard]] ReadServe read_serve_from(const ShmemCollect& collect) const;
    [[nodiscard]] WriteServe write_serve_from(const ShmemCollect& collect) const;
    [[nodiscard]] MbarWaitSlot wait_slot_for(const QueuedEntry& entry) const;
    [[nodiscard]] std::optional<RfReadRequest> collect_rf_read(MemoryQueue side) const;
    void take_collect_reads(Wires& w);
    [[nodiscard]] bool read_serve_requests() const;
    [[nodiscard]] std::optional<uint32_t> free_writeback_entry() const;
    [[nodiscard]] bool write_serve_rmw_ready() const;
    // ---- the async RF readers, before issue: the requests, the decision, the grants taken ----
    [[nodiscard]] std::optional<RfReadRequest> acc_st_rf_read() const;
    [[nodiscard]] std::optional<LsuStoreRead> lsu_store_read(const EgressWrite& egress) const;
    [[nodiscard]] std::optional<RfReadRequest> lsu_store_rf_read(const EgressWrite& egress) const;
    RfReadDecision decide_rf_reads(const RfReadRequests& requests);
    void take_acc_st_read(Wires& w);
    void take_lsu_store_read(Wires& w);
    // ---- issue (the scheduler): admission, then acceptance ----
    void decide_issue(Wires& w);
    void dump_issue_ports(const Wires& w, const RfWriteRequests& rf_writes) const;
    IssueAttempt try_issue(Warp& warp, Wires& w);
    // The first reason the warp's head instruction cannot be accepted now.
    [[nodiscard]] std::optional<Refusal> admission_refusal(const Warp& warp, const IssuePlan& plan) const;
    [[nodiscard]] uint32_t credit_capacity(Credit credit) const;
    [[nodiscard]] bool credit_free(Credit credit) const {
        return credits_.cur()[static_cast<std::size_t>(credit)] < credit_capacity(credit);
    }
    // A unit frees one entry of `credit`'s resource at this edge.
    static void return_credit(Wires& w, Credit credit) { ++w.credit_returns[static_cast<std::size_t>(credit)]; }
    IssueAttempt refuse(Refusal refusal);
    void accept(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w);
    void accept_arithmetic(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w);
    // An accepted uniform-register writer (uniform arithmetic, usetp, r2ur): its write enters the
    // URF write pipeline. r2ur's vector read is booked in the read schedule.
    void accept_uniform(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w);
    // An accepted engine instruction: its metadata work now (depbar, the sanitizer's destination
    // and reader records), its entry into the dispatch pipeline.
    void accept_for_dispatch(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w);
    // An accepted shared or global memory instruction: its metadata work now, its entry into its
    // queue.
    void accept_queued(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w);
    // An accepted tma or mma.async: it loads the URF's round counter.
    void load_urf_rounds(Warp& warp, const Instruction& inst, Wires& w);
    void panic_if_malformed(const Warp& warp, const Instruction& inst) const;
    void check_issue_hazards(const Warp& warp, const Instruction& inst) const;
    // ---- the RF read stage: the read schedule's reads, the issue register's uniform round and
    // the round counter's, each unit's stage 0 sampling its own uniform operands ----
    void step_rf_window_reads(Wires& w);
    std::vector<uint32_t> read_urf_round(Wires& w, uint32_t warp, const std::vector<uint8_t>& regs, const char* tag);
    void step_arithmetic_reads(Wires& w);
    void sample_dispatch_round(Wires& w);
    void sample_urf_pipe(Wires& w);
    void sample_urf_rounds(Wires& w);
    void check_urf_round_reads(const Wires& w) const;
    void check_round_reads(const Wires& w) const;
    // ---- the URF write pipeline: its write port and RAM stage (from Q), and its next state
    // after the read stage (the ALU, r2ur, issue's entry) ----
    void urf_ram_stage(Wires& w);
    void step_urf(Wires& w);
    [[nodiscard]] std::optional<uint32_t> urf_value_at(std::size_t stage, const UrfWrite& write) const;
    [[nodiscard]] uint32_t execute_uniform(const UrfWrite& write) const;
    void land_urf_write(const Wires& w);

    // ---- register drivers: next state from Q and the wires, in any order ----
    using Driver = void (Machine::*)(const Wires&);
    void drive_front_end(const Wires& w);
    void drive_fetch(const Wires& w);
    void drive_issue_branch(const Wires& w);
    void drive_divergence(const Wires& w);
    void drive_depbar(const Wires& w);
    void drive_scheduler(const Wires& w);
    void drive_credits(const Wires& w);
    void drive_wait_slots(const Wires& w);
    void drive_queues(const Wires& w);
    void drive_shmem_collects(const Wires& w);
    void drive_shmem_serves(const Wires& w);
    void drive_writeback(const Wires& w);
    void drive_atomic_return(const Wires& w);
    void drive_shmem_counts(const Wires& w);
    void drive_rmw_engine(const Wires& w);
    void drive_a_read_pipe(const Wires& w);
    void drive_write_pipes(const Wires& w);
    void drive_shmem_arbiters(const Wires& w);
    void drive_tma_event(const Wires& w);
    void drive_mma_event(const Wires& w);
    void drive_mma(const Wires& w);
    void drive_acc_transfers(const Wires& w);
    void drive_tma_queue(const Wires& w);
    void drive_tma_walker_start(const Wires& w);
    void drive_tma_transactions(const Wires& w);
    void drive_tma_sector(const Wires& w);
    void drive_tma_store_registers(const Wires& w);
    void drive_tma_returns(const Wires& w);
    void drive_tma_operand_read(const Wires& w);
    void drive_lsu_commands(const Wires& w);
    void drive_lsu_buffers(const Wires& w);
    void drive_ingress(const Wires& w);
    void drive_egress(const Wires& w);
    void drive_read_records(const Wires& w);
    void drive_free_id_tags(const Wires& w);
    void drive_request_channel(const Wires& w);
    void drive_rf_write_pipes(const Wires& w);
    void drive_store_acks(const Wires& w);
    void drive_tma_store_records(const Wires& w);
    void drive_predicates(const Wires& w);
    void drive_acc_ld_pipe(const Wires& w);
    void drive_rf_write_policy(const Wires& w);
    void drive_rf_read_policy(const Wires& w);
    void drive_rf_read_schedule(const Wires& w);
    void drive_rf_read_pipes(const Wires& w);
    void drive_dispatch_pipe(const Wires& w);
    void drive_arithmetic_reads(const Wires& w);
    void drive_write_calendar(const Wires& w);
    void drive_lsu_read_pipe(const Wires& w);
    void drive_lsu_collect_pipe(const Wires& w);
    void drive_urf_pipe(const Wires& w);
    void run_drivers(const Wires& w);

    // ---- helpers ----
    // Sanitizer argument builders: pure reads of hardware state whose results go only to
    // sanitizer_.
    [[nodiscard]] IssueSite site(const Warp& warp, const Instruction& inst) const;
    [[nodiscard]] IssueSite site(const DispatchEntry& op) const;
    [[nodiscard]] IssueSite site(const QueuedEntry& entry) const;
    [[nodiscard]] IssueSite site(const LsuCommand& command) const;
    // An lds / sts's register as a sample now would read it, every lane (the sanitizer's record
    // of a queued access at its sample).
    [[nodiscard]] LaneWords rf_peek(uint32_t warp, uint8_t reg) const;
    [[nodiscard]] std::vector<uint32_t> access_addresses(const SlotRounds& access) const;
    [[nodiscard]] std::vector<std::vector<uint32_t>> round_addresses(const SlotRounds& access) const;
    [[nodiscard]] std::optional<std::pair<uint32_t, uint32_t>> mma_operand_span(
        uint32_t base, uint32_t spacing, bool a_operand, const MmaShape& shape) const;
    [[nodiscard]] std::vector<uint8_t> shmem_after_edge(uint32_t address, uint32_t size, const Wires& w) const;
    [[nodiscard]] std::array<uint8_t, tma_descriptor_bytes> tma_descriptor_at_accept(
        uint32_t address, const Wires& w) const;
    [[nodiscard]] std::optional<uint64_t> pending_tma_completion_mbar(uint32_t mbar, const Wires& w) const;

    // The RF write calendar: issue books its fixed write, a future cycle, by the bank and delay
    // its buffer entry holds.
    [[nodiscard]] bool write_slot_free(uint32_t bank, uint32_t delay) const;
    void reserve_write(uint32_t bank, uint32_t delay, Wires& w);
    [[nodiscard]] std::size_t write_calendar_stage(uint32_t delay) const;

    // The read window (src/machine/rf.cpp): issue tests that an instruction's reads fit the
    // cycles its banks have free, books them, and its unit takes each from its bank's read
    // pipeline when it starts.
    [[nodiscard]] std::size_t read_schedule_stage(uint32_t delay) const;
    [[nodiscard]] bool read_cycle_free(uint32_t bank, uint32_t delay) const;
    [[nodiscard]] bool reads_fit_window(const IssuePlan& plan) const;
    Bounded<uint8_t, limits::round_reads> book_reads(uint32_t warp, const IssuePlan& plan, Wires& w);
    [[nodiscard]] const LaneWords& booked_operand(uint32_t warp, uint8_t reg, uint8_t cycle) const;

    // Depbars: completions are recorded as they happen. Issue tests the nonzero bits
    // (depbar_nonzero_), which follow the counters a cycle behind on both raise and clear.
    void record_depbar_completion(Wires& w, uint32_t warp, uint8_t bar, const std::string& underflow);
    [[nodiscard]] uint32_t depbar_after_completions(const Wires& w, uint32_t warp, uint8_t bar) const;
    void admit_depbar(Wires& w, uint32_t warp, uint8_t bar);
    // The read depbar of a vector memory form (Control::read_depbar, when it names one): raised
    // with its admission, lowered when its last vector source has been read (or when it is
    // dropped with no lane, its sources unread).
    void admit_read_depbar(Wires& w, uint32_t warp, const Instruction& inst);
    void lower_read_depbar(Wires& w, uint32_t warp, const Instruction& inst);
    // The mbar wait slots (slot w is warp w's): a warp parked in its slot (Q).
    [[nodiscard]] bool wait_slot_completed(const Wires& w, uint32_t slot) const;
    [[nodiscard]] bool warp_waiting_in_slot(uint32_t warp) const;
    void complete_mbar_try_wait(Wires& w, uint32_t slot, bool result);

    [[nodiscard]] uint64_t full_mask() const;

    // shmem requesters and their data paths.
    [[nodiscard]] bool store_pause() const;
    [[nodiscard]] bool rmw_requester_held() const;
    [[nodiscard]] bool rmw_awaits_read(const Wires& w) const;
    [[nodiscard]] bool read_side_in_service() const;
    [[nodiscard]] bool store_in_service() const;
    [[nodiscard]] bool store_waiting() const;
    [[nodiscard]] bool tma_read_in_service() const;
    [[nodiscard]] AReadGrant a_read_round_robin(const Wires& w) const;
    ReadBeat read_side_round(Wires& w);
    ReadBeat tma_read_round(const TmaPortRequest& request, bool start, uint32_t store_register);
    WriteBeat store_round();
    RmwUpdate rmw_update(const ReadBeat& read);
    [[nodiscard]] static bool is_atomic_operation(MbarRmwOperation operation);
    [[nodiscard]] static RmwUpdate atomic_update(const MbarRmwRequest& request, uint32_t old_word);
    // The RMW's write round: the update's word at the operation's address.
    [[nodiscard]] WriteBeat rmw_write_round(const RmwUpdate& update) const;
    WriteBeat placement_round(const TmaPortRequest& request, bool start);
    void advance_tma_read(Wires& w);
    void fill_tma_store_register(const ReadBeat& beat, Wires& w);
    [[nodiscard]] std::optional<uint32_t> tma_store_register_free(const EgressWrite& egress) const;
    void deliver_probe(const ReadBeat& beat, Wires& w);
    void count_engine_wait_on_other(const Wires& w);
    [[nodiscard]] MbarEngine engine_to_claim(bool tma_held, bool mma_held) const;
    [[nodiscard]] static std::string rmw_label(const ActiveMbarRmw& active);
    [[nodiscard]] std::vector<uint32_t> tma_round_addresses(const TmaPortRequest& request,
        const std::vector<TmaPortRequest::Piece>& pieces) const;
    void wake_mbar_waiters(Wires& w, uint32_t byte_address, uint8_t new_phase);

    // MMA, acc.
    void advance_mma(MmaPipeline& mma, Wires& w);
    [[nodiscard]] std::optional<MmaFetch> next_mma_step(MmaPipeline& mma, Wires& w);
    [[nodiscard]] MmaRead grant_mma_round(MmaPipeline& mma);
    [[nodiscard]] std::optional<uint32_t> mma_element_address(const MmaStep& step, std::size_t element) const;
    [[nodiscard]] std::size_t mma_elements() const;
    void sample_mma_read(MmaPipeline& mma, MmaRead& read);
    void enter_mma_core(MmaPipeline& mma, const MmaStep& step, Wires& w);
    void read_mma_c(const MmaTag& tag);
    void finish_mma_step(const MmaBlock& c);
    void declare_mma_core_black_box();
    [[nodiscard]] static MmaTag mma_tag(const MmaStep& step);
    void land_tmem_writes(const Wires& w);

    // The black boxes' contracts, each declared beside its black box and gathered here
    // (src/machine/state_report.cpp).
    void declare_black_boxes();
    std::vector<BlackBoxDeclaration> black_boxes_;
    // The physical tmem word of logical word `logical` in a region whose rows are row_words
    // words (src/layout.hpp). Dispatch panicked on any word outside tmem, so past that this is
    // an internal error.
    [[nodiscard]] std::size_t tmem_index(uint64_t logical, uint32_t row_words) const;
    // The physical words of `rows` rows x `columns` columns of the region at `pointer`
    // (row_words words per row), row-major. nullopt when one lies outside tmem (the dispatch
    // PANIC).
    [[nodiscard]] std::optional<std::vector<uint32_t>> tmem_region_words(
        uint32_t pointer, uint32_t row_words, uint32_t rows, uint32_t columns) const;
    [[nodiscard]] std::vector<uint32_t> mma_block_words(const MmaTag& tag) const;
    // An acc.ld / acc.st's region for the sanitizer: its pointer, the instruction's words per
    // row and width, its words (sorted here).
    [[nodiscard]] TmemRegion tmem_region(uint32_t pointer, const Instruction& inst, std::vector<uint32_t> words) const;
    void execute_arithmetic(const ArithmeticRead& pending);
    [[nodiscard]] static ArithmeticUnit arithmetic_unit(const Instruction& inst);
    void declare_arithmetic_black_boxes();
    // The units' outputs now: the results at the RF write port, a setp's predicate at the
    // predicate file.
    [[nodiscard]] FixedRfWrites arithmetic_rf_writes() const;
    void present_setp_predicate(Wires& w) const;

    // TMA.
    void apply_tma_requests(TmaQueue& tma, Wires& w);
    void apply_tma_walker(TmaQueue& tma, Wires& w);
    void complete_tma_frontend_read(TmaQueue& tma, const TmaReadTransaction& read, Wires& w);
    void complete_tma_load_write(TmaQueue& tma, const PlacementEnd& placed);
    void complete_tma_store_capture(TmaQueue& tma, uint8_t slot, uint64_t command);
    void mark_tma_data_complete(TmaCommand& command);
    // The launch copy (docs/qtx.md "Launch"): the TMA's first command and walker and the warps'
    // launch flags, from the launch record. Then each landed sector's bytes and the flags they
    // clear.
    void start_launch_copy(const LaunchRecord& record);
    void land_launch_bytes(TmaQueue& tma, const PlacementEnd& placed, Wires& w);
    void release_tma_credit(TmaQueue& tma);
    void trace_tma_depths(const TmaQueue& tma, uint64_t at_cycle);
    // (T) The placement tickets as step_tma has left them so far this cycle: what
    // trace_tma_depths reports.
    std::size_t tma_returns_traced_ = 0;
    [[nodiscard]] std::size_t tma_store_registers_held() const;
    [[nodiscard]] std::optional<uint64_t> next_tma_frontend_command(const TmaQueue& tma) const;
    [[nodiscard]] std::optional<uint64_t> next_data_complete_tma_command(const TmaQueue& tma) const;
    // A TMA transaction's bank rounds, each a list of pieces (a wire, decoded from the run), and
    // the bounds they are checked against.
    using TmaRoundPlan = std::vector<std::vector<TmaPortRequest::Piece>>;
    [[nodiscard]] TmaRoundPlan tma_round_plan(const TmaPortRequest& request) const;
    [[nodiscard]] uint32_t tma_max_rounds() const;
    [[nodiscard]] uint32_t tma_max_pieces() const;
    [[nodiscard]] TmaPortRequest tma_port_request(TmaPortKind kind, const TmaRun& run, uint64_t sector_request = 0) const;
    [[nodiscard]] uint32_t tma_piece_address(const TmaRun& run, const TmaPortRequest::Piece& piece) const;
    [[nodiscard]] uint64_t run_sector_address(const TmaRun& run) const;
    [[nodiscard]] uint32_t run_sector_offset(const TmaRun& run) const;
    [[nodiscard]] uint64_t run_byte_enable(const TmaRun& run) const;
    [[nodiscard]] TmaWalkerPlan plan_tma_walker(const TmaCommand& command, const TmaWalker& walker,
        uint32_t credits_used, bool store_register_free) const;
    void validate_tma_runtime_descriptor(const TmaCommand& command, const TmaDescriptor& descriptor) const;
    [[nodiscard]] TmaWalker tma_walker_start(const TmaCommand& command, const TmaDescriptor& descriptor) const;

    // Issue.
    // The warp's buffer head (Q), as it was decoded when it landed. A pc past the kernel's words
    // is reported here ("fell off kernel"), not at the fetch.
    [[nodiscard]] const BufferedInstruction& head_entry(const Warp& warp) const;
    [[nodiscard]] uint32_t head_pc(uint32_t warp) const { return front_end_.cur().at(warp).pc; }
    void check_register_hazards(const Warp& warp, const Instruction& inst) const;
    // A conditional branch's predicate, every lane, read from the predicate file in the issue
    // register's cycle (resolve_branch).
    [[nodiscard]] std::vector<uint32_t> capture_predicate(const Warp& warp, uint8_t predicate) const;
    // A masked instruction's write mask as lanes (bit l = lane l writes), read from the
    // predicate file in its operand round (step_arithmetic_reads, sample_newest).
    [[nodiscard]] uint64_t write_mask_lanes(const Warp& warp, const Instruction& inst) const;
    // A uniform-register operand, as the round latched it at its sample: uniform by construction
    // (the partial-mask rule still applies).
    [[nodiscard]] uint32_t uniform_operand(const DispatchEntry& op, uint8_t ureg) const;
    [[nodiscard]] uint32_t mbar_address_operand(const DispatchEntry& op) const;
    // A queued instruction's uniform operand (from its sample), its mbar address (8-byte aligned
    // in shmem: PANIC otherwise), a probe's parity, a barrier change's or an atomic's request.
    [[nodiscard]] uint32_t entry_uniform(const QueuedEntry& entry, uint8_t ureg) const;
    [[nodiscard]] uint32_t entry_mbar_address(const QueuedEntry& entry) const;
    [[nodiscard]] uint8_t entry_parity(const QueuedEntry& entry) const;
    [[nodiscard]] MbarRmwRequest entry_rmw_request(const QueuedEntry& entry) const;
    [[nodiscard]] MbarState load_mbar(uint32_t byte_address) const;
    // Where a warp's vector register is in the register file's memories (its bank and row), and
    // a read of every lane of it through one of its bank's read ports.
    struct RfAddress {
        uint32_t bank = 0;
        uint32_t row = 0;
    };
    [[nodiscard]] RfAddress rf_address(uint32_t warp, uint32_t reg) const;
    [[nodiscard]] std::vector<uint32_t> read_rf(uint32_t warp, uint8_t reg, const char* tag);
    // A uniform register through one of the URF's read ports now.
    [[nodiscard]] uint32_t read_urf(uint32_t warp, uint8_t reg, const char* tag);
    [[nodiscard]] std::size_t urf_row(uint32_t warp, uint32_t reg) const {
        return std::size_t{warp} * config_.urf_registers + reg;
    }
    // A SIMT access's bank rounds (lds / sts: by bank, from each lane's base + the immediate.
    // lds.uni: one access). `checked`: an address that overflows, is unaligned or is out of
    // bounds PANICs. Unchecked (the sanitizer's record), such an access has no rounds (nullopt).
    [[nodiscard]] std::optional<SlotRounds> shmem_rounds(const QueuedEntry& entry, const LaneWords& bases, bool checked) const;
    [[nodiscard]] std::optional<SlotRounds> uniform_shmem_round(const QueuedEntry& entry, uint32_t base, bool checked) const;
    // The lanes in round `round` of an access, in bank order (one per bank at most): the round's
    // words at the RAM.
    [[nodiscard]] Bounded<uint8_t, limits::shmem_banks> round_lanes(const SlotRounds& access, uint32_t round) const;
    [[nodiscard]] std::optional<uint32_t> shmem_address(const QueuedEntry& entry, uint32_t base, bool checked) const;
    void apply_image(
        std::vector<uint8_t>& memory,
        const std::vector<ImageSegment>& image,
        const std::string& name);
    [[noreturn]] void panic(const Warp& warp, const Instruction& inst, const std::string& reason) const;
    [[noreturn]] void panic(const DispatchEntry& op, const std::string& reason) const;
    [[noreturn]] void panic(const QueuedEntry& entry, const std::string& reason) const;
    [[noreturn]] void panic(const LsuCommand& command, const std::string& reason) const;
    [[noreturn]] void mbar_rmw_panic(
        const MbarRmwRequest& request, const std::string& reason) const;

    // ---- gmem controller + LSU (src/machine/gmem.cpp, src/machine/lsu.cpp) ----
    [[nodiscard]] std::size_t gmem_outstanding_sectors() const;
    [[nodiscard]] std::optional<std::size_t> select_controller_entry() const;
    void tick_gmem_controller(Wires& w, bool& return_ready_low);
    void finish_gmem_write(GmemSectorRequest request);
    void deliver_write_acks(Wires& w);
    [[nodiscard]] static bool is_store(LsuKind kind);
    // A command's requests from its lanes' bases (or ldg.uni's one base): base + immediate, every
    // check, one LsuSector per request.
    [[nodiscard]] LsuFrontEnd::Plan plan_lsu_command(const LsuCommand& command, const LaneWords& bases) const;
    [[nodiscard]] static bool store_has_data_left(const LsuCommand& command);
    [[nodiscard]] bool store_buffer_free() const;
    [[nodiscard]] uint32_t lsu_group_width(const LsuCommand& command) const;
    [[nodiscard]] uint64_t lsu_group_lanes(const LsuCommand& command, uint32_t group) const;
    [[nodiscard]] bool load_buffer_released(const Wires& w) const;
    bool load_buffer_takes(const LsuCommand& command, uint32_t group, IngressPluck& pluck, const Wires& w) const;
    [[nodiscard]] const LsuCommand* find_lsu_command(uint64_t id) const;
    [[nodiscard]] const LsuCommand& lsu_read_command(const LsuRead& record) const;
    [[nodiscard]] std::optional<uint32_t> free_id_tag() const;
    [[nodiscard]] const EgressRequest* egress_request_slot(bool head_requested_now) const;
    [[nodiscard]] const LsuCommand* lsu_request_candidate(bool head_requested_now) const;
    GmemSectorRequest write_request(const EgressRequest& slot, GmemClient client, uint64_t id,
        std::optional<uint32_t> tag);
    GmemSectorRequest lsu_read_request(const LsuCommand& command, uint64_t id);
    void pluck_tma(const IngressPiece& piece, const TmaRun& run, TmaSectorRegister& reg, IngressPluck& pluck);
    [[nodiscard]] bool pluck_vector(const LsuRead& record, const IngressPiece& piece, IngressPluck& pluck,
        const Wires& w);
    [[nodiscard]] bool pick_scalar_word(const LsuRead& record, const IngressPiece& piece, IngressPluck& pluck,
        const Wires& w);
    void note_first_return(uint64_t command);
    void probe(LsuEdge edge, uint64_t id, uint64_t aux, uint32_t bytes);
    [[nodiscard]] std::string lsu_phase_detail(uint64_t command, bool store) const;
};

uint32_t float_bits(float value);
float bits_float(uint32_t value);
// fp16 <-> fp32 bit conversions. The encode direction is cvt.pack.f16x2's rule: round to nearest
// even, overflow to infinity, subnormal halves, and a NaN keeps its truncated payload or gets the
// quiet bit. Finite and infinite halves round-trip exactly. The MMA does not use these: it keeps
// its operands as raw halves and decodes them itself (mma_numeric.cpp).
uint32_t half_to_float_bits(uint16_t half);
uint16_t float_to_half_bits(uint32_t bits);

} // namespace nanosm
