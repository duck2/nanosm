#pragma once

// The Sanitizer: the shadow state the simulator keeps only to decide whether to PANIC (who owns
// a range, when a register is ready, what is still travelling to the RAM). None of it is
// hardware. The machine calls record_*() to say what happened and check_*() to ask whether
// something is legal. Both return nothing and may throw a PANIC (SimError).
// Nothing flows back: the machine computes exactly the same with NANOSM_SANITIZER=0, which
// compiles this class to no-ops (scripts/sanitizer_off_check.py compares the two builds). So no
// accessor, no bool, no "enabled" flag: a fact the machine needs is the machine's own state.

#include "qtxc/qtxc.hpp"
#include "isa.hpp"
#include "profile.hpp"
#include "tma_descriptor.hpp"

#include <array>
#include <cstddef>
#include <deque>
#include <map>
#include <optional>
#include <stdint.h>
#include <string>
#include <utility>
#include <vector>

#ifndef NANOSM_SANITIZER
#define NANOSM_SANITIZER 1
#endif

namespace nanosm {

// The issuing warp and instruction a check is about (PANIC text only).
// mma_shapes, the profile's shape list, names an mma.async by its shape.
struct IssueSite {
    uint64_t cycle = 0;
    uint32_t warp = 0;
    uint32_t pc = 0;
    DecodedInstruction inst;
    const std::vector<MmaShape>* mma_shapes = nullptr;
};

// PANIC text shared by Machine and Sanitizer. Compiled in both builds.
[[noreturn]] void throw_issue_panic(const IssueSite& site, const std::string& reason);
// requester == nullptr: an engine's request ("source=engine").
[[noreturn]] void throw_mbar_rmw_panic(
    uint64_t cycle, uint32_t address, const std::string& reason, const IssueSite* requester);

// Which async reader of a register finished (selects the internal-underflow text).
enum class AsyncReader : uint8_t { acc_st, stg_v8, shmem_collect, lsu };

// Where a SIMT shmem access is granted: shared memory's read side (lds,
// lds.uni, probes) or write side (sts, barrier changes, atomics: an RMW at
// its final write). Each side serves its accesses one at a time, in the
// order they were recorded.
enum class SimtShmemHolder : uint8_t { read_side, write_side };

// A tmem region an instruction touches (src/layout.hpp): `rows` x `columns` of the region at
// `pointer` (a logical word) whose rows are row_words words, and the physical words they are,
// sorted. Ownership and races are decided on `words`. The rest is PANIC text.
struct TmemRegion {
    uint32_t pointer = 0;
    uint32_t row_words = 0;
    uint32_t rows = 0;
    uint32_t columns = 0;
    std::vector<uint32_t> words;
};

#if NANOSM_SANITIZER

class Sanitizer {
public:
    Sanitizer() = default;

    // ---- lifetime ----
    void record_launch(const Config& config, const Kernel& kernel, uint32_t warps);
    void record_cycle_start();

    // ---- RF / predicate hazards ----
    // A waiter reached issue while its depbar's counter was nonzero but its nonzero bit was
    // still clear (the previous cycle's raise is not visible yet; stall >= 2 is required).
    void check_depbar_visible(const IssueSite& site, uint8_t wait_mask, uint8_t nonzero,
        const std::array<uint32_t, 6>& counters) const;
    // Cycles follow src/timing.hpp. A register's ready cycle is the first cycle a sample sees its
    // latest write (a pending asynchronous write: never, until it lands), not the cycle the write
    // lands. read_until is the exclusive end of its pending fixed samples. A predicate's ready
    // cycle is the first cycle it is in the file.
    void record_reg_ready(uint32_t warp, uint32_t reg, uint64_t visible_cycle);
    void record_reg_read_until(uint32_t warp, uint32_t reg, uint64_t exclusive_end);
    void record_async_reader_add(uint32_t warp, uint32_t reg);
    void record_async_reader_done(uint32_t warp, uint32_t reg, AsyncReader reader);
    void record_pred_ready(uint32_t warp, uint32_t pred, uint64_t cycle);
    void check_pred_waw(const IssueSite& site, uint8_t pred) const;
    void check_pred_raw(const IssueSite& site, uint8_t pred, uint64_t sample_cycle) const;
    // RAW: each source register, with the cycle this instruction samples it, is visible by then.
    void check_rf_raw(const IssueSite& site, const std::vector<std::pair<uint8_t, uint64_t>>& samples) const;
    // WAW / WAR for a write that cannot become visible before earliest_visible: it lands after
    // the older write lands and at or after the older samples, and no asynchronous reader still
    // owns the register.
    void check_rf_waw_war(const IssueSite& site, uint8_t dst, unsigned width, uint64_t earliest_visible) const;

    // ---- uniform-register hazards (src/timing.hpp) ----
    // A uniform register's ready cycle is the first cycle a sample sees its latest write. RAW:
    // each source, sampled at sample_cycle, is visible by then. WAW: the younger write, visible
    // from visible_cycle, lands after the older one. There is no WAR check: a uniform write
    // always lands after every sample of an earlier reader.
    void record_uniform_ready(uint32_t warp, uint32_t reg, uint64_t visible_cycle);
    void check_uniform_raw(const IssueSite& site, const std::vector<uint8_t>& sources, uint64_t sample_cycle) const;
    void check_uniform_waw(const IssueSite& site, uint8_t dst, uint64_t visible_cycle) const;

    // ---- declared uniformity ----
    // A declared-uniform operand taken from a per-lane file (the bra.uni predicate) holds one
    // value in every lane. The machine reads lane 0 only. lane_values: the operand, by lane.
    void check_warp_uniform(
        const IssueSite& site, const std::vector<uint32_t>& lane_values, const std::string& what) const;
    // A uniform operation (an instruction with a declared-uniform operand, or bra.uni) under a
    // partial active mask. The machine reads lane 0 whatever the mask.
    void check_uniform_mask(const IssueSite& site, uint64_t active_mask, uint64_t full_mask) const;
    // ---- divergence ----
    // A halt finds its warp converged: an empty divergence stack and every lane active. The
    // machine just halts the warp, and the other lanes' work is dropped.
    void check_halt_converged(const IssueSite& site, uint32_t stack_depth, uint64_t active_mask,
        uint64_t full_mask) const;
    // A tma's buffer and barrier addresses are aligned (tma_buffer_alignment and
    // tma_barrier_alignment, src/tma_descriptor.hpp). The machine ignores their low bits.
    void check_tma_operand_alignment(const IssueSite& site, uint32_t buffer, uint32_t barrier) const;
    // A swizzle64 tensor-core operand (src/layout.hpp): the `row_bytes` the shape reads from
    // `pointer` in every row lie in one row, whose start is a multiple of
    // swizzle64_base_alignment(spacing). The machine checks none of this. A swizzle64 TMA tile's
    // buffer is checked in record_tma_accept.
    void check_swizzle64_operand(const IssueSite& site, const std::string& operand, uint32_t pointer,
        uint32_t spacing, uint32_t row_bytes) const;
    // A tmem pointer and the `columns` it touches (src/layout.hpp tmem_pointer_aligned). The
    // machine checks only that the words are in tmem. `what` names the operand.
    void check_tmem_pointer(const IssueSite& site, const std::string& what, uint32_t pointer,
        uint32_t row_words, uint32_t columns) const;

    // ---- same-word stores ----
    // Two active lanes of one store name one word (a stg.v8: one sector). The machine lets one
    // land quietly. word_addresses: the active lanes' addresses, in lane order. `space` names the
    // memory, or the sector, in the PANIC text.
    void check_store_word_collision(
        const IssueSite& site, const std::vector<uint64_t>& word_addresses, const std::string& space) const;

    // ---- shmem ownership ----
    // word_addresses: every lane access of every round, duplicates included.
    void check_simt_shmem_access(
        const IssueSite& site, const std::vector<uint32_t>& word_addresses, bool load) const;
    void check_simt_mbar_rmw(const IssueSite& site, uint32_t address) const;
    // A probe (mbar.test_wait / try_wait) reads the mbar's two words: only a write-owner
    // conflicts with it.
    void check_simt_mbar_probe(const IssueSite& site, uint32_t address) const;
    void check_engine_mbar_rmw(uint64_t cycle, uint32_t address, bool complete_tx) const;

    // ---- missing fence.sh / race ----
    // A SIMT shmem access, shadowed from now until each of its rounds has reached the RAM: the
    // engine-command accepts check their bytes against the rounds not yet there. Called at the
    // access's issue + 1 (Machine::record_queued_access), which check_engine_footprint relies on.
    // rounds: each bank round's byte addresses. access_bytes: the bytes at each address.
    void record_simt_shmem_issue(const IssueSite& site, SimtShmemHolder holder, uint32_t index,
        const std::vector<std::vector<uint32_t>>& rounds, uint32_t access_bytes, bool write);
    // The next round of the oldest access in (holder, index) with rounds left is granted now
    // (cycle) and reaches the RAM at ram_cycle. An sts round is also checked against the live
    // mbars.
    void record_simt_shmem_grant(uint64_t cycle, SimtShmemHolder holder, uint32_t index, uint64_t ram_cycle);

    // ---- live mbars are opaque ----
    // A SIMT mbar.init, or the launch's declaration (Launch::mbars), makes [address, address + 8)
    // a live mbar until kernel end. From then on only mbar operations may touch it.
    void record_launch_mbars(const std::vector<uint32_t>& addresses);
    // PANICs over an mbar that is already live.
    void record_mbar_init(const IssueSite& site, uint32_t address);
    // A non-mbar write granted now (a TMA placement round, a uniform atomic's write): `writer`
    // names it, byte_ranges are its [begin, end).
    void check_live_mbar_write(uint64_t cycle, const std::string& writer,
        const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges) const;

    // A TMA command's accept: PANICs on a conflict, else records its descriptor and box owners.
    // site.cycle is the accept, issue_cycle the command's issue. descriptor_bytes: the descriptor
    // as the engine will read it. completion_mbar_word: the barrier's word at accept (none:
    // outside shmem), for check_complete_tx_phase. The machine reads no mbar at a TMA's start.
    void record_tma_accept(
        const IssueSite& site, uint64_t issue_cycle, uint64_t command, uint32_t descriptor_address,
        const std::array<uint8_t, tma_descriptor_bytes>& descriptor_bytes, bool load,
        uint32_t shmem_address, uint32_t completion_mbar, std::optional<uint64_t> completion_mbar_word);
    // An engine command's barrier [mbar, mbar + 8) at its accept (site, issued at issue_cycle)
    // against the SIMT writes that make a barrier (an mbar.init, an sts or an atomic, not an
    // arrival) and have not reached the RAM. `label` names the barrier in the PANIC text.
    void check_engine_barrier(
        const IssueSite& site, uint64_t issue_cycle, const std::string& label, uint32_t mbar) const;
    // A complete_tx reaches its mbar, whose current phase is `phase`: it is the phase its sender
    // meant, which is a TMA command's accept-time peek (tma_command), else the host's stated
    // parity.
    void check_complete_tx_phase(uint64_t cycle, uint32_t address, std::optional<uint64_t> tma_command,
        uint8_t stated_parity, bool phase);
    // Every mbar RMW's resulting tx count. At kernel end each touched mbar's count is zero.
    void record_mbar_tx(uint32_t address, int32_t tx);
    void check_kernel_end(uint64_t cycle) const;
    void record_tma_descriptor_read(
        uint64_t command, const TmaDescriptor& decoded, uint32_t shmem_address, bool load);
    void record_tma_data_complete(uint64_t command);
    // ---- the launch copy (docs/qtx.md "Launch") ----
    // The launch block's bytes [begin, end) in shared memory are write-owned by the launch copy
    // until they land from global memory. record_launch_landed: everything below landed_end has
    // landed.
    void record_launch_copy(uint32_t begin, uint32_t end);
    void record_launch_landed(uint32_t landed_end);
    // An mma.async's accept: PANICs on a conflict, else records its A and B operand owners and
    // its result's tmem owner. issue_cycle: the command's issue (site.cycle is its accept).
    void record_mma_accept(
        const IssueSite& site, uint64_t issue_cycle, uint64_t command, const TmemRegion& result,
        std::optional<std::pair<uint32_t, uint32_t>> a_span,
        std::optional<std::pair<uint32_t, uint32_t>> b_span);
    // ---- row spacing: a reader states its writer's (src/layout.hpp) ----
    // A reader of a word that states another row spacing than the word's last writer did PANICs.
    // A write that states no spacing forgets its words. This is a matmul's part: a_words /
    // b_words are the shmem words its operands read (byte address / 4), and its result's words
    // are checked as its accumulator unless init, then recorded.
    void record_mma_row_spacing(const IssueSite& site, uint64_t command, bool init, const TmemRegion& result,
        const std::vector<uint32_t>& a_words, uint32_t a_spacing, const std::vector<uint32_t>& b_words,
        uint32_t b_spacing);
    // A swizzle64 TMA store's source round, granted now: the words it reads (byte addresses of
    // whole words) against the spacing their writer used. A store with no swizzle64 source is
    // not checked.
    void check_tma_store_source(uint64_t cycle, uint64_t command, const std::vector<uint32_t>& word_addresses) const;
    void record_mma_fetch_start(uint64_t command);
    void record_mma_operands_consumed(uint64_t command);
    void record_mma_retired(uint64_t command);

    // ---- tmem ownership, by the physical words touched ----
    // A transfer whose words meet an accepted matmul's result (queued or running, until its last
    // result retires).
    void check_acc_transfer_vs_mma(const IssueSite& site, const TmemRegion& region) const;
    // A transfer whose words meet a transfer still in flight (a load over a store, or a store
    // over a load or a store).
    void check_acc_transfer_overlap(const IssueSite& site, const TmemRegion& region, bool load) const;
    void record_acc_transfer_accept(const IssueSite& site, bool load, const TmemRegion& region, uint8_t depbar);
    // The transfer in the acc.ld (load) or acc.st engine made its final tmem access: its tmem
    // ownership ends now. A load's ends at its final tmem read, not at its final RF write.
    void record_acc_transfer_final_beat(bool load);

    // ---- clocked registers (src/machine/reg.hpp): at most one write per tick ----
    void record_register_write(uint32_t id, const char* tag);
    // Throws: the register has found a second write. This class only names the first writer.
    void check_register_rewrite(
        uint32_t id, const std::string& name, uint64_t cycle, const char* tag) const;
    // ---- memories (src/machine/memory.hpp): a port takes one word per cycle ----
    // A memory used more ports in one cycle than it has. `what` says what is wrong, in words.
    void panic_memory_ports(const std::string& name, const std::string& what, uint64_t cycle, const char* tag) const;

    // ---- boundary tripwire: an ordered read ID returns in request order ----
    void record_ordered_request(uint32_t stream, uint64_t request);
    void check_ordered_beat(uint64_t cycle, uint32_t stream, uint64_t request, uint32_t byte_offset) const;
    void record_ordered_pluck(uint32_t stream, uint32_t bytes);

    // ---- admitted LSU commands never exceed the command slots ----
    void check_lsu_admitted(std::size_t admitted) const;
    // A reader of the load or store buffer (the RF drain, the egress write port) takes only lanes
    // marked valid: lanes [first_lane, first_lane + lanes) of `valid`, the register's Q.
    void check_buffer_lanes_valid(uint64_t cycle, uint32_t buffer, const std::vector<uint8_t>& valid,
        uint32_t first_lane, uint32_t lanes, const char* reader) const;

private:
    enum class ShmemOwnerKind : uint8_t {
        tma_load,       // write-owner of the destination box until its last shmem write commits
        tma_store,      // read-owner of the source box until its last source read
        tma_descriptor, // read-owner of the 64-byte descriptor until the engine reads it
        mma_a,          // read-owner of the A operand until the final operand read
        mma_b,          // read-owner of the B operand until the final operand read
        launch_copy,    // write-owner of the launch block's bytes that have not landed yet
    };

    struct ShmemOwner {
        ShmemOwnerKind kind = ShmemOwnerKind::tma_load;
        uint64_t command = 0; // tma or mma command id
        bool write = false;
        uint32_t begin = 0;   // byte range [begin, end)
        uint32_t end = 0;
        uint32_t warp = 0;
        uint32_t pc = 0;
        uint64_t issue_cycle = 0;
        std::optional<uint32_t> completion_mbar; // tma: the instruction's completion mbar
        bool fetching = false;                   // mma: its first operand fetch has started
    };

    enum class TmemOwnerKind : uint8_t {
        mma,    // write-owner (read-modify-write) of its whole result until its last result retires
        acc_ld, // read-owner of its rows x columns until its final tmem read
        acc_st, // write-owner of its rows x columns until its final tmem write
    };

    struct TmemOwner {
        TmemOwnerKind kind = TmemOwnerKind::mma;
        uint64_t id = 0; // mma command id or acc transfer id
        TmemRegion region;
        uint32_t warp = 0;
        uint32_t pc = 0;
        uint64_t issue_cycle = 0;
        uint8_t depbar = 0; // acc_ld, acc_st: the transfer's depbar
    };

    struct WarpHazards {
        std::vector<uint64_t> ready_cycle;   // RAW/WAW: the latest write's visibility
        std::vector<uint64_t> read_until;    // WAR: last scheduled sample, exclusive end
        std::vector<uint32_t> async_readers; // WAR: asynchronous readers that have not read it yet
        std::array<uint64_t, 7> predicate_ready_cycle{};
        std::vector<uint64_t> uniform_ready_cycle; // uniform RAW/WAW: the latest write's visibility
    };

    struct OrderedRequest {
        uint64_t request = 0;
        uint32_t received = 0; // bytes plucked
    };

    // One SIMT shmem access until all its rounds have reached the RAM.
    struct SimtShmemRound {
        std::vector<uint32_t> addresses;   // byte address of each access in the round
        std::optional<uint64_t> ram_cycle; // granted: the cycle it reaches the RAM (grant + D)
    };
    struct SimtShmemAccess {
        SimtShmemHolder holder = SimtShmemHolder::read_side;
        uint32_t index = 0;                // 0 (one access at a time per side)
        uint32_t warp = 0;
        uint32_t pc = 0;
        uint64_t issue_cycle = 0;
        Instruction inst;
        bool write = false;
        uint32_t access_bytes = 4;         // 4 (lds / sts word) or 8 (mbar)
        std::vector<SimtShmemRound> rounds;
        std::size_t granted = 0;
    };

    struct LiveMbar {
        uint32_t address = 0;
        bool declared_by_launch = false; // live from launch (else: a SIMT mbar.init, below)
        uint32_t warp = 0;
        uint32_t pc = 0;
        uint64_t init_cycle = 0;
    };
    struct LiveMbarHit {
        const LiveMbar* mbar = nullptr;
        uint64_t first_byte = 0; // the mbar bytes the write round writes: [first_byte, last_byte)
        uint64_t last_byte = 0;
    };

    // The missing-fence / race check of one byte range of an engine command accepted at site and
    // issued at issue_cycle (label: "tma load #3 destination"). `claim` is the owner the command
    // becomes of the range, for the PANIC text of an access its warp issued after it.
    void check_engine_footprint(const IssueSite& site, uint64_t issue_cycle, const std::string& label,
        uint64_t begin, uint64_t end, bool write, const ShmemOwner& claim) const;
    // The bytes of [begin, end) an access's rounds that have not reached the RAM by `cycle`
    // touch: [first, last) (empty: last <= first), and how many lane accesses they are.
    struct PendingOverlap {
        uint64_t first = 0;
        uint64_t last = 0;
        uint32_t accesses = 0;
    };
    [[nodiscard]] static PendingOverlap pending_overlap(
        const SimtShmemAccess& access, uint64_t begin, uint64_t end, uint64_t cycle);
    // "sts [r2], r3 (pc 40, issued cycle 17), whose write has not reached the RAM"
    [[nodiscard]] static std::string describe_simt_access(const SimtShmemAccess& access);
    [[nodiscard]] const LiveMbar* live_mbar_overlapping(uint64_t begin, uint64_t end) const;
    [[nodiscard]] std::optional<LiveMbarHit> live_mbar_hit(
        const std::vector<std::pair<uint32_t, uint32_t>>& byte_ranges) const;
    [[nodiscard]] static std::string describe_live_mbar(const LiveMbar& mbar);

    [[nodiscard]] const ShmemOwner* shmem_owner_overlapping(
        uint64_t begin, uint64_t end, bool writers_only) const;
    [[nodiscard]] std::string describe_shmem_owner(const ShmemOwner& owner) const;
    [[nodiscard]] std::string shmem_race(
        const std::string& access, uint64_t begin, uint64_t end, const ShmemOwner& owner) const;
    [[nodiscard]] static bool tmem_overlap(const TmemRegion& a, const TmemRegion& b);
    [[nodiscard]] static std::string describe_tmem_region(const TmemRegion& region);
    [[nodiscard]] std::string describe_tmem_owner(const TmemOwner& owner) const;
    void release_tmem_owner(TmemOwnerKind kind, uint64_t id);

    // Row spacing shadow: who last wrote a word with a spacing (a swizzle64 TMA load, a matmul's
    // result, an acc.st), and the spacing. One byte a word, the writer in the top two bits
    // (none = 0) and log2(spacing) below.
    enum class SpacingWriter : uint8_t { none = 0, tma_load = 1, mma = 2, acc_st = 3 };
    void check_row_spacing(const IssueSite& site, const std::string& reader, bool tmem,
        const std::vector<uint32_t>& words, uint32_t spacing) const;
    void record_row_spacing(bool tmem, const std::vector<uint32_t>& words, uint32_t spacing, SpacingWriter writer);
    void forget_row_spacing(uint64_t begin_byte, uint64_t end_byte); // shmem bytes [begin, end)
    std::vector<uint8_t> shmem_row_spacing_;
    std::vector<uint8_t> tmem_row_spacing_;
    // An accepted swizzle64 TMA store, until its data completes: the spacing its source rounds
    // are checked with, and its instruction (PANIC text).
    struct TmaStoreSpacing {
        uint64_t command = 0;
        uint32_t spacing = 0;
        uint32_t warp = 0;
        uint32_t pc = 0;
        Instruction inst;
        const std::vector<MmaShape>* mma_shapes = nullptr;
    };
    std::vector<TmaStoreSpacing> tma_store_spacings_;
    [[nodiscard]] std::string stream_name(uint32_t stream) const;

    // Copied from the launch (no reference into Machine, which may move).
    uint32_t lanes_ = 0;
    uint32_t lsu_read_streams_ = 0;
    uint32_t gmem_sector_bytes_ = 0;
    uint32_t lsu_active_commands_ = 0;

    // The shmem ranges owned now (a few outstanding commands: the checks are linear scans).
    std::vector<ShmemOwner> shmem_owners_;
    // SIMT shmem accesses that may not have reached the RAM yet (pruned at each
    // record_simt_shmem_issue).
    std::vector<SimtShmemAccess> simt_shmem_;
    // Live mbars: those the launch declared or a SIMT mbar.init made live, until kernel end.
    std::vector<LiveMbar> live_mbars_;
    // TMA command -> its completion mbar's phase at accept, until its complete_tx.
    std::vector<std::pair<uint64_t, bool>> tma_completion_phases_;
    // mbar address -> its tx count as the last RMW left it.
    std::map<uint32_t, int32_t> mbar_tx_;
    std::vector<TmemOwner> tmem_owners_;
    uint64_t next_acc_transfer_id_ = 0;
    // The tmem owner ids of the transfers each engine has accepted and not yet finished, oldest
    // first ([0] acc.ld, [1] acc.st). The acc.ld engine takes its next transfer before the last
    // one's final tmem read, so more than one can be here. They finish in acceptance order.
    std::array<std::deque<uint64_t>, 2> acc_transfer_in_engine_;
    std::vector<WarpHazards> warps_;
    // Registers written this tick and their first writer's tag.
    std::vector<std::pair<uint32_t, const char*>> register_writes_;
    std::vector<std::deque<OrderedRequest>> ordered_requests_; // per ordered read ID
};

#else // NANOSM_SANITIZER == 0: every entry point is a no-op.

class Sanitizer {
public:
#define NANOSM_SANITIZER_NOOP(name) \
    template <typename... Args> void name(Args&&...) const {}
    NANOSM_SANITIZER_NOOP(record_launch)
    NANOSM_SANITIZER_NOOP(record_cycle_start)
    NANOSM_SANITIZER_NOOP(check_depbar_visible)
    NANOSM_SANITIZER_NOOP(record_reg_ready)
    NANOSM_SANITIZER_NOOP(record_reg_read_until)
    NANOSM_SANITIZER_NOOP(record_async_reader_add)
    NANOSM_SANITIZER_NOOP(record_async_reader_done)
    NANOSM_SANITIZER_NOOP(record_pred_ready)
    NANOSM_SANITIZER_NOOP(check_pred_waw)
    NANOSM_SANITIZER_NOOP(check_pred_raw)
    NANOSM_SANITIZER_NOOP(check_rf_raw)
    NANOSM_SANITIZER_NOOP(check_rf_waw_war)
    NANOSM_SANITIZER_NOOP(record_uniform_ready)
    NANOSM_SANITIZER_NOOP(check_uniform_raw)
    NANOSM_SANITIZER_NOOP(check_uniform_waw)
    NANOSM_SANITIZER_NOOP(check_warp_uniform)
    NANOSM_SANITIZER_NOOP(check_uniform_mask)
    NANOSM_SANITIZER_NOOP(check_halt_converged)
    NANOSM_SANITIZER_NOOP(check_tma_operand_alignment)
    NANOSM_SANITIZER_NOOP(check_swizzle64_operand)
    NANOSM_SANITIZER_NOOP(check_tmem_pointer)
    NANOSM_SANITIZER_NOOP(check_store_word_collision)
    NANOSM_SANITIZER_NOOP(check_simt_shmem_access)
    NANOSM_SANITIZER_NOOP(check_simt_mbar_rmw)
    NANOSM_SANITIZER_NOOP(check_simt_mbar_probe)
    NANOSM_SANITIZER_NOOP(check_engine_mbar_rmw)
    NANOSM_SANITIZER_NOOP(record_simt_shmem_issue)
    NANOSM_SANITIZER_NOOP(record_simt_shmem_grant)
    NANOSM_SANITIZER_NOOP(record_launch_mbars)
    NANOSM_SANITIZER_NOOP(record_mbar_init)
    NANOSM_SANITIZER_NOOP(check_live_mbar_write)
    NANOSM_SANITIZER_NOOP(record_tma_accept)
    NANOSM_SANITIZER_NOOP(check_engine_barrier)
    NANOSM_SANITIZER_NOOP(check_complete_tx_phase)
    NANOSM_SANITIZER_NOOP(record_mbar_tx)
    NANOSM_SANITIZER_NOOP(check_kernel_end)
    NANOSM_SANITIZER_NOOP(record_tma_descriptor_read)
    NANOSM_SANITIZER_NOOP(record_tma_data_complete)
    NANOSM_SANITIZER_NOOP(record_launch_copy)
    NANOSM_SANITIZER_NOOP(record_launch_landed)
    NANOSM_SANITIZER_NOOP(record_mma_accept)
    NANOSM_SANITIZER_NOOP(record_mma_row_spacing)
    NANOSM_SANITIZER_NOOP(check_tma_store_source)
    NANOSM_SANITIZER_NOOP(record_mma_fetch_start)
    NANOSM_SANITIZER_NOOP(record_mma_operands_consumed)
    NANOSM_SANITIZER_NOOP(record_mma_retired)
    NANOSM_SANITIZER_NOOP(check_acc_transfer_vs_mma)
    NANOSM_SANITIZER_NOOP(check_acc_transfer_overlap)
    NANOSM_SANITIZER_NOOP(record_acc_transfer_accept)
    NANOSM_SANITIZER_NOOP(record_acc_transfer_final_beat)
    NANOSM_SANITIZER_NOOP(record_register_write)
    NANOSM_SANITIZER_NOOP(check_register_rewrite)
    NANOSM_SANITIZER_NOOP(panic_memory_ports)
    NANOSM_SANITIZER_NOOP(record_ordered_request)
    NANOSM_SANITIZER_NOOP(check_ordered_beat)
    NANOSM_SANITIZER_NOOP(record_ordered_pluck)
    NANOSM_SANITIZER_NOOP(check_lsu_admitted)
    NANOSM_SANITIZER_NOOP(check_buffer_lanes_valid)
#undef NANOSM_SANITIZER_NOOP
};

#endif

} // namespace nanosm
