// The qtx compilation pipeline and the instruction scheduler.
//   compile_qtx: parse_qtx -> lower_divergence -> unwritten-read check -> allocate_and_lower
//                -> the depbars, their waits and the stall counts over the CFG.
//   schedule_fixed_stalls: the stall counts of a hand assembly, block by block.

#include "qtxc/internal.hpp"
#include "timing.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace nanosm {
namespace {

// ---------------------------------------------------------------------------
// Shared scheduling state (fixed-latency and async depbar tracking).
// ---------------------------------------------------------------------------

struct FixedState {
    std::array<int32_t, 256> reg_rem{};
    std::array<int32_t, 256> read_rem{};
    std::array<int32_t, 256> ureg_rem{};
    std::array<int32_t, 7> pred_rem{};

    bool operator==(const FixedState&) const = default;

    [[nodiscard]] int32_t max_rem() const {
        int32_t m = 0;
        for (const auto v : reg_rem) m = std::max(m, v);
        for (const auto v : read_rem) m = std::max(m, v);
        for (const auto v : ureg_rem) m = std::max(m, v);
        for (const auto v : pred_rem) m = std::max(m, v);
        return m;
    }

    [[nodiscard]] FixedState stepped(int32_t dt) const {
        FixedState out;
        for (std::size_t i = 0; i < 256; ++i) {
            out.reg_rem[i] = std::max<int32_t>(0, reg_rem[i] - dt);
            out.read_rem[i] = std::max<int32_t>(0, read_rem[i] - dt);
            out.ureg_rem[i] = std::max<int32_t>(0, ureg_rem[i] - dt);
        }
        for (std::size_t i = 0; i < 7; ++i) out.pred_rem[i] = std::max<int32_t>(0, pred_rem[i] - dt);
        return out;
    }

    void merge_max(const FixedState& other) {
        for (std::size_t i = 0; i < 256; ++i) {
            reg_rem[i] = std::max(reg_rem[i], other.reg_rem[i]);
            read_rem[i] = std::max(read_rem[i], other.read_rem[i]);
            ureg_rem[i] = std::max(ureg_rem[i], other.ureg_rem[i]);
        }
        for (std::size_t i = 0; i < 7; ++i) pred_rem[i] = std::max(pred_rem[i], other.pred_rem[i]);
    }

    [[nodiscard]] int32_t fixed_wait(const Instruction& inst, const DeviceProfile& profile) const {
        int32_t wait = 0;
        for (const auto s : vector_sources(inst)) {
            wait = std::max<int32_t>(wait, reg_rem[s] - static_cast<int32_t>(issue_to_sample));
        }
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            const auto earliest = static_cast<int32_t>(issue_to_visible_min(inst, profile));
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) {
                wait = std::max<int32_t>(wait, reg_rem[*dst + j] - earliest + 1); // WAW
                wait = std::max<int32_t>(wait, read_rem[*dst + j] - earliest);    // WAR
            }
        }
        if (inst.control.predicate != 7) {
            wait = std::max<int32_t>(wait, pred_rem[inst.control.predicate] - static_cast<int32_t>(issue_to_predicate_sample));
        }
        if (const auto dst = predicate_destination(inst); dst.has_value()) {
            wait = std::max<int32_t>(wait, pred_rem[*dst]);
        }
        for (const auto s : uniform_sources(inst)) {
            wait = std::max<int32_t>(wait, ureg_rem[s] - static_cast<int32_t>(issue_to_urf_sample));
        }
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            wait = std::max<int32_t>(wait, ureg_rem[*dst] - static_cast<int32_t>(issue_to_urf_visible(profile)) + 1);
        }
        return wait;
    }

    void record(const Instruction& inst, const DeviceProfile& profile) {
        for (const auto reg : rf_read_round(issue_sources(inst))) {
            read_rem[reg] = std::max<int32_t>(read_rem[reg], static_cast<int32_t>(issue_to_last_sample(profile) + 1));
        }
        if (uses_arithmetic_pipeline(inst)) {
            if (const auto dst = vector_destination(inst); dst.has_value()) {
                reg_rem[*dst] = std::max<int32_t>(reg_rem[*dst], static_cast<int32_t>(issue_to_visible(inst, profile)));
            }
            if (const auto dst = predicate_destination(inst); dst.has_value()) {
                pred_rem[*dst] = std::max<int32_t>(pred_rem[*dst], static_cast<int32_t>(issue_to_predicate_visible(inst, profile)));
            }
        } else if (const auto dst = predicate_destination(inst);
                   dst.has_value() && fixed_latency(inst, profile.timing) != 0) {
            pred_rem[*dst] = std::max<int32_t>(pred_rem[*dst], static_cast<int32_t>(fixed_latency(inst, profile.timing)));
        }
        if (is_usetp(inst.opcode)) {
            pred_rem[inst.dst] = std::max<int32_t>(pred_rem[inst.dst], static_cast<int32_t>(issue_to_uniform_predicate_visible(profile)));
        }
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            ureg_rem[*dst] = std::max<int32_t>(ureg_rem[*dst], static_cast<int32_t>(issue_to_urf_visible(profile)));
        }
    }

    [[nodiscard]] int32_t drained_rem(const DeviceProfile& profile) const {
        int32_t ready = 1;
        const auto earliest = static_cast<int32_t>(earliest_rf_visible(profile));
        for (const auto v : reg_rem) ready = std::max<int32_t>(ready, v - static_cast<int32_t>(issue_register_stages));
        for (const auto e : read_rem) ready = std::max<int32_t>(ready, e - earliest);
        for (const auto r : pred_rem) ready = std::max<int32_t>(ready, r);
        for (const auto v : ureg_rem) ready = std::max<int32_t>(ready, v - static_cast<int32_t>(issue_to_urf_sample));
        return ready;
    }
};

struct AsyncState {
    std::array<uint8_t, 256> pending_register{};
    std::array<uint8_t, 256> pending_async_read_mask{};
    uint8_t live = 0;
    uint8_t flag_pending = 0;
    uint8_t store_barriers = 0;
    uint8_t acc_store_barriers = 0;
    uint8_t tma_store_barriers = 0;
    uint8_t read_barriers = 0;
    uint8_t global_load_barriers = 0;
    uint8_t acc_load_mask = 0;
    uint8_t acc_store_mask = 0;

    bool merge(const AsyncState& other) {
        bool changed = false;
        const auto or_into = [&](uint8_t& dst, uint8_t src) {
            const auto next = static_cast<uint8_t>(dst | src);
            if (next != dst) { dst = next; changed = true; }
        };
        for (std::size_t r = 0; r < 256; ++r) {
            or_into(pending_register[r], other.pending_register[r]);
            or_into(pending_async_read_mask[r], other.pending_async_read_mask[r]);
        }
        or_into(live, other.live);
        or_into(flag_pending, other.flag_pending);
        or_into(store_barriers, other.store_barriers);
        or_into(acc_store_barriers, other.acc_store_barriers);
        or_into(tma_store_barriers, other.tma_store_barriers);
        or_into(read_barriers, other.read_barriers);
        or_into(global_load_barriers, other.global_load_barriers);
        or_into(acc_load_mask, other.acc_load_mask);
        or_into(acc_store_mask, other.acc_store_mask);
        return changed;
    }

    void release(uint8_t mask) {
        if (mask == 0) return;
        const auto keep = static_cast<uint8_t>(~mask);
        for (auto& m : pending_register) m &= keep;
        for (auto& m : pending_async_read_mask) m &= keep;
        live &= keep;
        flag_pending &= keep;
        store_barriers &= keep;
        acc_store_barriers &= keep;
        tma_store_barriers &= keep;
        read_barriers &= keep;
        global_load_barriers &= keep;
        acc_load_mask &= keep;
        acc_store_mask &= keep;
    }

    void reset_warp_state() {
        pending_register.fill(0);
        pending_async_read_mask.fill(0);
        live = 0;
        store_barriers = 0;
        acc_store_barriers = 0;
        tma_store_barriers = 0;
        read_barriers = 0;
        global_load_barriers = 0;
        acc_load_mask = 0;
        acc_store_mask = 0;
    }
};

std::optional<uint8_t> lowest_bit(uint8_t mask) {
    for (uint8_t bar = 0; bar < 6; ++bar) {
        if ((mask & (1u << bar)) != 0) return bar;
    }
    return std::nullopt;
}

bool is_exact_sync(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    std::size_t idx) {
    return insts[idx].opcode == Opcode::sync && idx < sync_targets.size() && !sync_targets[idx].empty();
}

bool is_draining_sync(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    std::size_t idx) {
    return insts[idx].opcode == Opcode::sync && (idx >= sync_targets.size() || sync_targets[idx].empty());
}

// What instruction `idx` of a qtx program waits for, given the counters `state`
// says are live before it.
uint8_t needed_wait_mask(const AssemblyProgram& program, std::size_t idx, const AsyncState& state) {
    const auto& inst = program.instructions[idx];
    const bool drains_sync = is_draining_sync(program.instructions, program.sync_targets, idx);
    uint8_t wait = 0;
    for (const auto s : vector_sources(inst)) wait |= state.pending_register[s];
    if (const auto dst = vector_destination(inst); dst.has_value()) {
        for (unsigned j = 0; j < register_span(inst.opcode); ++j) {
            wait |= state.pending_register[*dst + j];
            wait |= state.pending_async_read_mask[*dst + j];
        }
    }
    if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8 ||
        inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
        wait |= state.acc_store_mask;
        if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) wait |= state.acc_load_mask;
    }
    // An arrival not written `.relaxed` is a release: it waits for the warp's stores and for its
    // global and accumulator loads. Not for an lds (the machine takes the warp's shared reads
    // before its arrival: src/machine/shmem.cpp) and not for a tma.store's counter.
    if ((inst.opcode == Opcode::mbar_arrive || inst.opcode == Opcode::mbar_arrive_expect_tx_i ||
         inst.opcode == Opcode::mbar_arrive_expect_tx_r) &&
        !program.relaxed_arrivals[idx]) {
        wait |= state.store_barriers;
        wait |= state.acc_store_barriers;
        wait |= state.global_load_barriers;
        wait |= state.acc_load_mask;
    }
    // `fence.g` is a nop that waits for the store counters (sts, stg, stg.v8) and the tma.store
    // counter. `wait` is one that waits for every live one.
    if (inst.opcode == Opcode::nop && program.global_fences[idx]) {
        wait |= state.store_barriers;
        wait |= state.tma_store_barriers;
    } else if (inst.opcode == Opcode::halt || inst.opcode == Opcode::nop ||
               (inst.opcode == Opcode::sync && drains_sync)) {
        wait |= state.live;
    }
    wait |= static_cast<uint8_t>(program.named_flags[idx] & state.flag_pending);
    return wait;
}

void record_async_effects(const Instruction& inst, AsyncState& state, bool drains_sync) {
    if (inst.opcode == Opcode::sync && drains_sync) {
        state.reset_warp_state();
        return;
    }
    const auto set_bit = [&](uint8_t bar) -> uint8_t {
        const auto bit = static_cast<uint8_t>(1u << bar);
        state.live |= bit;
        return bit;
    };
    if (inst.opcode == Opcode::lds || inst.opcode == Opcode::lds_uni || inst.opcode == Opcode::ldg ||
        inst.opcode == Opcode::ldg_v8 || inst.opcode == Opcode::ldg_uni || is_atomic(inst.opcode)) {
        const auto bit = set_bit(inst.control.set_depbar);
        for (unsigned j = 0; j < register_span(inst.opcode); ++j) state.pending_register[inst.dst + j] |= bit;
        if (inst.opcode == Opcode::ldg || inst.opcode == Opcode::ldg_v8 || inst.opcode == Opcode::ldg_uni) {
            state.global_load_barriers |= bit;
        }
        if (inst.opcode == Opcode::lds || inst.opcode == Opcode::ldg || inst.opcode == Opcode::ldg_v8) {
            const auto rbit = set_bit(inst.control.read_depbar);
            state.read_barriers |= rbit;
            state.pending_async_read_mask[inst.src0] |= rbit;
        }
    } else if (inst.opcode == Opcode::sts || inst.opcode == Opcode::stg || inst.opcode == Opcode::stg_v8) {
        const auto bit = set_bit(inst.control.set_depbar);
        state.store_barriers |= bit;
        const auto rbit = set_bit(inst.control.read_depbar);
        state.read_barriers |= rbit;
        state.pending_async_read_mask[inst.src0] |= rbit;
        for (unsigned j = 0; j < register_span(inst.opcode); ++j) state.pending_async_read_mask[inst.src1 + j] |= rbit;
    } else if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8) {
        const auto bit = set_bit(inst.control.set_depbar);
        for (unsigned j = 0; j < register_span(inst.opcode); ++j) state.pending_register[inst.dst + j] |= bit;
        state.acc_load_mask |= bit;
    } else if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
        const auto bit = set_bit(inst.control.set_depbar);
        state.acc_store_barriers |= bit;
        state.acc_store_mask |= bit;
        for (unsigned j = 0; j < register_span(inst.opcode); ++j) state.pending_async_read_mask[inst.src1 + j] |= bit;
    } else if (is_tma_store(inst.opcode)) {
        // Down when memory has acknowledged its last write: `fence.g`, `wait`, `halt` and a sync
        // the kernel wrote wait for it, nothing else.
        state.tma_store_barriers |= set_bit(inst.control.set_depbar);
    }
}

// The least cycles from u's issue to v's along the edge u -> v (src/timing.hpp). A conditional
// branch to the next instruction is one CFG edge for both outcomes, so the smaller interval
// counts. A sync that pops the next instruction's pc is not a redirect (src/machine/branch.cpp).
int32_t min_edge_interval(const Instruction& u, std::size_t u_idx, std::size_t v_idx) {
    if (is_branch(u.opcode)) {
        if (has_write_mask(u) && v_idx == u_idx + 1) return static_cast<int32_t>(branch_not_taken_interval);
        return static_cast<int32_t>(branch_taken_interval);
    }
    if (u.opcode == Opcode::sync) {
        return static_cast<int32_t>(v_idx == u_idx + 1 ? branch_not_taken_interval : branch_taken_interval);
    }
    return 1;
}

int32_t edge_interval(
    const std::vector<Instruction>& insts, const Cfg& cfg, const std::vector<uint8_t>& stalls,
    std::size_t pred, std::size_t succ) {
    const auto u = cfg.blocks[pred].last;
    const auto v = cfg.blocks[succ].first;
    return std::max<int32_t>(min_edge_interval(insts[u], u, v), stalls[u]);
}

bool raise_stall(
    std::vector<uint8_t>& stalls, std::size_t target_idx, int32_t need, uint32_t err_line, const char* msg) {
    if (need > static_cast<int32_t>(encoding::stall_mask)) {
        throw SimError("line " + std::to_string(err_line) + ": " + msg);
    }
    if (need > static_cast<int32_t>(stalls[target_idx])) {
        stalls[target_idx] = static_cast<uint8_t>(need);
        return true;
    }
    return false;
}

bool edge_active(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    const Cfg& cfg, const BlockLoops& loops, std::size_t pred, std::size_t succ, bool include_back_edges) {
    if (!loops.reachable[pred] || loops.entry_depth_of(cfg, pred, succ) > 0) return false;
    if (is_draining_sync(insts, sync_targets, cfg.blocks[pred].last)) return false;
    if (!include_back_edges && loops.rpo_pos[pred] >= loops.rpo_pos[succ]) return false;
    return true;
}

std::vector<uint8_t> known_landed_flags(const Cfg& cfg, const std::vector<uint8_t>& named_flags) {
    constexpr uint8_t every = 0x3f;
    std::vector<uint8_t> landed(cfg.count, every);
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t i = 0; i < cfg.count; ++i) {
            uint8_t known = i == 0 || cfg.predecessors[i].empty() ? 0 : every;
            for (const auto before : cfg.predecessors[i]) known &= static_cast<uint8_t>(landed[before] | named_flags[before]);
            if (known != landed[i]) { landed[i] = known; changed = true; }
        }
    }
    return landed;
}

// ---------------------------------------------------------------------------
// Pass 1: check the instructions and choose the depbar numbers.
// ---------------------------------------------------------------------------

std::optional<uint8_t> find_free_bar(
    uint8_t blocked, std::optional<uint8_t> preferred, std::optional<uint8_t> exclude, uint8_t avoid) {
    for (const uint8_t extra_block : {avoid, uint8_t{0}}) {
        const uint8_t mask = static_cast<uint8_t>(blocked | extra_block);
        if (preferred.has_value() && *preferred != exclude && (mask & (1u << *preferred)) == 0) return *preferred;
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if (bar != exclude && (mask & (1u << bar)) == 0) return bar;
        }
    }
    return std::nullopt;
}

// Checks every instruction (check_instruction) and gives each one that sets a depbar its counter.
// Returns, per instruction, the counters it took over while they were live and so must wait for.
std::vector<uint8_t> pin_depbars(
    AssemblyProgram& program, const Cfg& cfg, const BlockLoops& loops,
    const DeviceProfile& profile, uint8_t launch_flags) {
    const auto inst_count = program.instructions.size();
    const auto num_blocks = cfg.blocks.size();
    const auto landed = known_landed_flags(cfg, program.named_flags);
    const auto pending_at_mask = [&](std::size_t i) -> uint8_t {
        const uint8_t done = i < landed.size() ? landed[i] : 0;
        return static_cast<uint8_t>(launch_flags & ~done);
    };

    struct LoopBars {
        uint8_t load = 0, store = 0, acc_store = 0, tma_store = 0, read = 0;
    };
    std::vector<AsyncState> block_out(num_blocks);
    std::vector<bool> visited(num_blocks, false);
    std::vector<uint8_t> pinned_wait(inst_count, 0);
    std::vector<LoopBars> loop_bars(loops.loops.size() + 1);
    std::array<std::optional<uint8_t>, 256> preferred_load_bar{};
    std::optional<uint8_t> preferred_store_bar, preferred_acc_store_bar, preferred_tma_store_bar, preferred_read_bar;
    std::array<uint64_t, 6> allocated_at{};
    uint64_t allocations = 0;

    for (std::size_t bid = 0; bid < num_blocks; ++bid) {
        AsyncState cur;
        const auto& block = cfg.blocks[bid];
        const uint32_t lid = loops.loop_id[bid];
        if (bid == 0) {
            cur.flag_pending = launch_flags;
        } else if (loops.reachable[bid]) {
            bool merged = false;
            for (const auto p : block.preds) {
                if (p < bid && visited[p] && loops.reachable[p]) {
                    cur.merge(block_out[p]);
                    merged = true;
                    if (lid != 0 && loops.loop_id[p] != lid) {
                        auto& lb = loop_bars[lid];
                        for (const auto m : block_out[p].pending_register) lb.load |= m;
                        lb.store |= block_out[p].store_barriers;
                        lb.acc_store |= block_out[p].acc_store_barriers;
                        lb.tma_store |= block_out[p].tma_store_barriers;
                        lb.read |= block_out[p].read_barriers;
                    }
                }
            }
            if (!merged) cur.flag_pending = pending_at_mask(block.first);
        } else {
            cur.flag_pending = pending_at_mask(block.first);
        }

        const auto claim = [&](uint8_t bar) -> uint8_t {
            cur.live |= static_cast<uint8_t>(1u << bar);
            allocated_at[bar] = ++allocations;
            return bar;
        };
        const auto allocate_free = [&](std::optional<uint8_t> preferred,
                                       std::optional<uint8_t> exclude = std::nullopt,
                                       uint8_t avoid = 0) -> std::optional<uint8_t> {
            const auto bar = find_free_bar(static_cast<uint8_t>(cur.live | cur.flag_pending), preferred, exclude, avoid);
            return bar.has_value() ? std::optional<uint8_t>{claim(*bar)} : std::nullopt;
        };
        const auto allocate = [&](std::size_t index, std::optional<uint8_t> preferred = std::nullopt,
                                  std::optional<uint8_t> exclude = std::nullopt, uint8_t avoid = 0) -> uint8_t {
            if (const auto free = allocate_free(preferred, exclude, avoid); free.has_value()) return *free;
            if (const auto reuse = find_free_bar(cur.live, preferred, exclude, avoid); reuse.has_value()) return claim(*reuse);
            // The oldest counter is waited for and taken over, a tma.store's last: it comes down
            // only when global memory has acknowledged.
            std::optional<uint8_t> chosen;
            for (const bool skip_tma_store : {true, false}) {
                for (uint8_t bar = 0; bar < 6; ++bar) {
                    if (bar == exclude) continue;
                    if (skip_tma_store && (cur.tma_store_barriers & (1u << bar)) != 0) continue;
                    if (!chosen.has_value() || allocated_at[bar] < allocated_at[*chosen]) chosen = bar;
                }
                if (chosen.has_value()) break;
            }
            const auto mask = static_cast<uint8_t>(1u << *chosen);
            if (loops.reachable[bid]) pinned_wait[index] |= mask;
            cur.release(mask);
            return claim(*chosen);
        };
        const auto pick_read_bar = [&](std::size_t index, uint8_t set_bar) -> uint8_t {
            const auto active = static_cast<uint8_t>(cur.read_barriers & ~(1u << set_bar));
            if (const auto existing = lowest_bit(active); existing.has_value()) return *existing;
            const auto& lb = loop_bars[lid];
            const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.acc_store | lb.tma_store);
            const auto rbar = allocate(index, preferred_read_bar, set_bar, avoid);
            preferred_read_bar = rbar;
            if (lid != 0) loop_bars[lid].read |= static_cast<uint8_t>(1u << rbar);
            return rbar;
        };
        const auto pick_load_bar = [&](std::size_t index, const Instruction& inst) -> uint8_t {
            const auto pref = preferred_load_bar[inst.dst];
            const uint8_t pref_bit = pref.has_value() ? static_cast<uint8_t>(1u << *pref) : uint8_t{0};
            const auto& lb = loop_bars[lid];
            const uint8_t avoid = lid == 0 ? 0
                : static_cast<uint8_t>(lb.store | lb.acc_store | lb.tma_store | lb.read | (lb.load & ~pref_bit));
            const auto bar = allocate(index, pref, std::nullopt, avoid);
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) preferred_load_bar[inst.dst + j] = bar;
            if (lid != 0) loop_bars[lid].load |= static_cast<uint8_t>(1u << bar);
            return bar;
        };
        const auto pick_completion_bar = [&](std::size_t index, uint8_t own_mask, uint8_t other_mask,
                                             std::optional<uint8_t>& preferred_own, uint8_t avoid) -> uint8_t {
            if (const auto existing = lowest_bit(own_mask); existing.has_value()) return *existing;
            uint8_t bar = 0;
            if (other_mask == 0) bar = allocate(index, preferred_own, std::nullopt, avoid);
            else if (const auto free = allocate_free(preferred_own, std::nullopt, avoid); free.has_value()) bar = *free;
            else bar = *lowest_bit(other_mask);
            preferred_own = bar;
            return bar;
        };

        for (std::size_t index = block.first; index <= block.last; ++index) {
            auto& inst = program.instructions[index];
            check_instruction(inst, profile, "line " + std::to_string(inst.line));
            inst.control.stall = 0;
            inst.control.wait_mask = 0;

            const bool drains = is_draining_sync(program.instructions, program.sync_targets, index);
            cur.release(needed_wait_mask(program, index, cur));

            const auto& lb = loop_bars[lid];
            if (inst.opcode == Opcode::lds || inst.opcode == Opcode::lds_uni || inst.opcode == Opcode::ldg ||
                inst.opcode == Opcode::ldg_v8 || inst.opcode == Opcode::ldg_uni || is_atomic(inst.opcode)) {
                const auto bar = pick_load_bar(index, inst);
                inst.control.set_depbar = bar;
                if (inst.opcode == Opcode::lds || inst.opcode == Opcode::ldg || inst.opcode == Opcode::ldg_v8) {
                    inst.control.read_depbar = pick_read_bar(index, bar);
                }
            } else if (inst.opcode == Opcode::sts || inst.opcode == Opcode::stg || inst.opcode == Opcode::stg_v8) {
                const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.acc_store | lb.tma_store | lb.read);
                const auto sbar =
                    pick_completion_bar(index, cur.store_barriers, cur.acc_store_barriers, preferred_store_bar, avoid);
                inst.control.set_depbar = sbar;
                if (lid != 0) loop_bars[lid].store |= static_cast<uint8_t>(1u << sbar);
                inst.control.read_depbar = pick_read_bar(index, sbar);
            } else if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8) {
                inst.control.set_depbar = pick_load_bar(index, inst);
            } else if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
                const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.tma_store | lb.read);
                const auto abar = pick_completion_bar(
                    index, cur.acc_store_barriers, cur.store_barriers, preferred_acc_store_bar, avoid);
                inst.control.set_depbar = abar;
                if (lid != 0) loop_bars[lid].acc_store |= static_cast<uint8_t>(1u << abar);
            } else if (is_tma_store(inst.opcode)) {
                // A class of its own: all of a warp's tma.stores share one counter, as its sts
                // and stg share one.
                if (const auto existing = lowest_bit(cur.tma_store_barriers); existing.has_value()) {
                    inst.control.set_depbar = *existing;
                } else {
                    const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.acc_store | lb.read);
                    const auto tbar = allocate(index, preferred_tma_store_bar, std::nullopt, avoid);
                    inst.control.set_depbar = tbar;
                    preferred_tma_store_bar = tbar;
                }
                if (lid != 0) loop_bars[lid].tma_store |= static_cast<uint8_t>(1u << inst.control.set_depbar);
            }

            record_async_effects(inst, cur, drains);
        }
        block_out[bid] = cur;
        visited[bid] = true;
    }
    return pinned_wait;
}

// ---------------------------------------------------------------------------
// Pass 2a: the depbar waits.
// ---------------------------------------------------------------------------

std::vector<AsyncState> propagate_async(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    const Cfg& cfg, const BlockLoops& loops, const std::vector<uint8_t>& waits, uint8_t launch_flags) {
    std::vector<AsyncState> in(cfg.blocks.size());
    if (!in.empty()) in[0].flag_pending = launch_flags;
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto bid : loops.rpo) {
            AsyncState cur = in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                cur.release(waits[idx]);
                record_async_effects(insts[idx], cur, is_draining_sync(insts, sync_targets, idx));
            }
            for (const auto succ : block.succs) {
                if (in[succ].merge(cur)) changed = true;
            }
        }
    }
    return in;
}

// Gives every instruction its wait mask: a fixpoint over the CFG with the depbars pinned, then a
// pruning of the wait bits an earlier wait made redundant, kept only if a second fixpoint
// confirms it.
void schedule_async_waits(
    AssemblyProgram& program, const Cfg& cfg, const BlockLoops& loops,
    const std::vector<uint8_t>& pinned_wait, uint8_t launch_flags) {
    const auto inst_count = program.instructions.size();
    std::vector<AsyncState> block_in(cfg.blocks.size());
    std::vector<uint8_t> wait_masks(inst_count, 0);
    if (!block_in.empty()) block_in[0].flag_pending = launch_flags;

    for (bool changed = true; changed;) {
        changed = false;
        for (const auto bid : loops.rpo) {
            AsyncState cur = block_in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const bool drains = is_draining_sync(program.instructions, program.sync_targets, idx);
                const auto w = static_cast<uint8_t>(pinned_wait[idx] | needed_wait_mask(program, idx, cur));
                wait_masks[idx] = w;
                cur.release(w);
                record_async_effects(inst, cur, drains);
            }
            for (const auto succ : block.succs) {
                if (block_in[succ].merge(cur)) changed = true;
            }
        }
    }

    for (;;) {
        const auto clean_in =
            propagate_async(program.instructions, program.sync_targets, cfg, loops, wait_masks, launch_flags);
        std::vector<uint8_t> candidate(inst_count, 0);
        bool shrank = false;
        for (const auto bid : loops.rpo) {
            AsyncState cur = clean_in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const bool drains = is_draining_sync(program.instructions, program.sync_targets, idx);
                const auto w = static_cast<uint8_t>(pinned_wait[idx] | needed_wait_mask(program, idx, cur));
                candidate[idx] = w;
                if (w != wait_masks[idx]) shrank = true;
                cur.release(wait_masks[idx]);
                record_async_effects(inst, cur, drains);
            }
        }
        if (!shrank) break;

        const auto verify_in =
            propagate_async(program.instructions, program.sync_targets, cfg, loops, candidate, launch_flags);
        bool sound = true;
        for (const auto bid : loops.rpo) {
            AsyncState cur = verify_in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const bool drains = is_draining_sync(program.instructions, program.sync_targets, idx);
                const auto need = static_cast<uint8_t>(pinned_wait[idx] | needed_wait_mask(program, idx, cur));
                if ((need & ~candidate[idx]) != 0) { sound = false; break; }
                cur.release(candidate[idx]);
                record_async_effects(inst, cur, drains);
            }
            if (!sound) break;
        }
        if (!sound) break;
        wait_masks = std::move(candidate);
    }

    for (std::size_t idx = 0; idx < inst_count; ++idx) program.instructions[idx].control.wait_mask = wait_masks[idx];
}

// ---------------------------------------------------------------------------
// Pass 2b: the stall counts inside loops and across forward edges.
// ---------------------------------------------------------------------------

void compute_fixed_states(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    const Cfg& cfg, const BlockLoops& loops, const DeviceProfile& profile, const std::vector<uint8_t>& stalls,
    bool include_back_edges, std::vector<FixedState>& block_out) {
    for (auto& s : block_out) s = FixedState{};
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto bid : loops.rpo) {
            FixedState cur;
            const auto& block = cfg.blocks[bid];
            for (const auto p : block.preds) {
                if (!edge_active(insts, sync_targets, cfg, loops, p, bid, include_back_edges)) continue;
                cur.merge_max(block_out[p].stepped(edge_interval(insts, cfg, stalls, p, bid)));
            }
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = insts[idx];
                if (is_draining_sync(insts, sync_targets, idx)) {
                    cur = FixedState{};
                } else {
                    cur.record(inst, profile);
                    if (idx < block.last) cur = cur.stepped(std::max<int32_t>(1, stalls[idx]));
                }
            }
            if (!(cur == block_out[bid])) {
                block_out[bid] = cur;
                changed = true;
            }
        }
    }
}

// Raises stalls until every fixed-latency dependency is met inside loops and across forward
// edges. Loop-entry edges stay out of the loop body's state: settle_loop_entries settles them.
std::vector<FixedState> schedule_fixed_latencies(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    const Cfg& cfg, const BlockLoops& loops, const DeviceProfile& profile, std::vector<uint8_t>& stalls) {
    std::vector<FixedState> block_out(cfg.blocks.size());

    const auto run_pass = [&](bool include_back_edges) {
        const auto check_edge = [&](std::size_t pred, std::size_t succ) -> bool {
            if (!edge_active(insts, sync_targets, cfg, loops, pred, succ, include_back_edges)) return false;
            const auto u = cfg.blocks[pred].last;
            const auto v = cfg.blocks[succ].first;
            const int32_t d = edge_interval(insts, cfg, stalls, pred, succ);
            const int32_t extra = block_out[pred].stepped(d).fixed_wait(insts[v], profile);
            return extra > 0 && raise_stall(stalls, u, d + extra, insts[v].line,
                "required stall exceeds the five-bit field (nop insertion not implemented)");
        };

        for (;;) {
            compute_fixed_states(insts, sync_targets, cfg, loops, profile, stalls, include_back_edges, block_out);
            bool grew = false;
            // With back edges on (the stalls inside bodies are settled by then), settle the
            // predecessor -> block-first stalls before the ones inside blocks, so that a loop
            // head's body sees the back-edge branch's stall first.
            if (include_back_edges) {
                for (const auto bid : loops.rpo) {
                    for (const auto p : cfg.blocks[bid].preds) {
                        if (check_edge(p, bid)) grew = true;
                    }
                }
                if (grew) continue;
            }

            for (const auto bid : loops.rpo) {
                const auto& block = cfg.blocks[bid];
                for (const auto p : block.preds) {
                    if (check_edge(p, bid)) grew = true;
                }
                FixedState cur;
                for (const auto p : block.preds) {
                    if (!edge_active(insts, sync_targets, cfg, loops, p, bid, include_back_edges)) continue;
                    cur.merge_max(block_out[p].stepped(edge_interval(insts, cfg, stalls, p, bid)));
                }
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    const auto& inst = insts[idx];
                    if (idx > block.first) {
                        const int32_t d = std::max<int32_t>(1, stalls[idx - 1]);
                        const int32_t extra = cur.fixed_wait(inst, profile);
                        if (extra > 0) {
                            if (raise_stall(stalls, idx - 1, d + extra, inst.line,
                                    "required stall exceeds the five-bit field (nop insertion not implemented)")) {
                                grew = true;
                            }
                            cur = cur.stepped(extra);
                        }
                    }
                    if (is_draining_sync(insts, sync_targets, idx)) {
                        const int32_t need = cur.drained_rem(profile);
                        if (need > std::max<int32_t>(1, stalls[idx]) &&
                            raise_stall(stalls, idx, need, inst.line, "control-flow drain exceeds the five-bit stall field")) {
                            grew = true;
                        }
                        cur = FixedState{};
                    } else {
                        cur.record(inst, profile);
                        if (idx < block.last) cur = cur.stepped(std::max<int32_t>(1, stalls[idx]));
                    }
                }
                block_out[bid] = cur;
                // Once this block's own stalls are settled, raise the stall of a branch or of a
                // sync qtxc placed at its end for every active successor before visiting any
                // successor's body, so that all outgoing arms see the full stall.
                if (is_branch(insts[block.last].opcode) || is_exact_sync(insts, sync_targets, block.last)) {
                    for (const auto succ : block.succs) {
                        if (check_edge(bid, succ)) grew = true;
                    }
                }
            }
            if (!grew) break;
        }
    };

    // Forward edges and blocks first, back edges after: a loop body must have its true length
    // before a dependency round its back edge is checked.
    run_pass(false);
    run_pass(true);
    return block_out;
}

// ---------------------------------------------------------------------------
// Pass 2c: the loop-entry edges, deepest loop first, later predecessor first.
// ---------------------------------------------------------------------------

void settle_loop_entries(
    const std::vector<Instruction>& insts, const std::vector<std::vector<std::size_t>>& sync_targets,
    const Cfg& cfg, const BlockLoops& loops, const DeviceProfile& profile,
    std::vector<uint8_t>& stalls, std::vector<FixedState>& block_out) {
    struct EntryEdge {
        uint32_t depth = 0;
        std::size_t pred = 0;
        std::size_t succ = 0;
    };
    std::vector<EntryEdge> entry_edges;
    for (const auto bid : loops.rpo) {
        if (is_draining_sync(insts, sync_targets, cfg.blocks[bid].last)) continue;
        const auto& succs = cfg.blocks[bid].succs;
        for (std::size_t k = 0; k < succs.size(); ++k) {
            if (loops.entry_depth[bid][k] > 0) entry_edges.push_back({loops.entry_depth[bid][k], bid, succs[k]});
        }
    }
    std::sort(entry_edges.begin(), entry_edges.end(), [&](const EntryEdge& a, const EntryEdge& b) {
        if (a.depth != b.depth) return a.depth > b.depth;
        if (loops.rpo_pos[a.pred] != loops.rpo_pos[b.pred]) return loops.rpo_pos[a.pred] > loops.rpo_pos[b.pred];
        return a.succ < b.succ;
    });

    const auto num_blocks = cfg.blocks.size();
    uint32_t current_depth = 0;
    bool depth_grew = false;
    for (const auto& edge : entry_edges) {
        if (edge.depth != current_depth) {
            if (depth_grew) {
                compute_fixed_states(insts, sync_targets, cfg, loops, profile, stalls, true, block_out);
                depth_grew = false;
            }
            current_depth = edge.depth;
        }
        const auto u = cfg.blocks[edge.pred].last;
        const FixedState& F_u = block_out[edge.pred];
        const int32_t max_r = F_u.max_rem();
        if (max_r == 0) continue;
        const int32_t d0 = edge_interval(insts, cfg, stalls, edge.pred, edge.succ);
        if (d0 >= max_r) continue;

        std::vector<int32_t> min_dt(num_blocks, max_r);
        std::vector<std::vector<std::size_t>> buckets(static_cast<std::size_t>(max_r));
        min_dt[edge.succ] = d0;
        buckets[static_cast<std::size_t>(d0)].push_back(edge.succ);
        int32_t extra = 0;

        for (int32_t dt = d0; dt < max_r; ++dt) {
            auto& bucket = buckets[static_cast<std::size_t>(dt)];
            for (std::size_t bi = 0; bi < bucket.size(); ++bi) {
                const auto bid = bucket[bi];
                if (dt > min_dt[bid]) continue;
                int32_t t = dt;
                const auto& block = cfg.blocks[bid];
                bool stopped = false;
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    if (t >= max_r) { stopped = true; break; }
                    const auto& inst = insts[idx];
                    const auto F_t = F_u.stepped(t);
                    extra = std::max(extra, F_t.fixed_wait(inst, profile));
                    if (is_draining_sync(insts, sync_targets, idx)) {
                        extra = std::max(extra, F_t.drained_rem(profile) - std::max<int32_t>(1, stalls[idx]));
                        stopped = true;
                        break;
                    }
                    if (inst.opcode == Opcode::halt) {
                        stopped = true;
                        break;
                    }
                    if (idx < block.last) t += std::max<int32_t>(1, stalls[idx]);
                }
                if (stopped || t >= max_r) continue;
                for (const auto next_bid : block.succs) {
                    const int32_t ndt = t + edge_interval(insts, cfg, stalls, bid, next_bid);
                    if (ndt < max_r && ndt < min_dt[next_bid]) {
                        min_dt[next_bid] = ndt;
                        buckets[static_cast<std::size_t>(ndt)].push_back(next_bid);
                    }
                }
            }
        }
        if (extra > 0 && raise_stall(stalls, u, d0 + extra, insts[u].line,
                "the stall before a loop head exceeds the five-bit field")) {
            depth_grew = true;
        }
    }
}

// A depbar raise enters depbar_nonzero_ one cycle after issue, so an adjacent instruction
// waiting on any bar raised by its predecessor needs stall >= depbar_raise_to_wait.
// A raiser never branches or halts, so every adjacent (idx, idx + 1) falls through.
void enforce_depbar_raise_stalls(std::vector<Instruction>& instructions) {
    for (std::size_t idx = 0; idx + 1 < instructions.size(); ++idx) {
        const uint8_t raised = depbar_raise_mask(instructions[idx]);
        if ((raised & instructions[idx + 1].control.wait_mask) != 0 &&
            instructions[idx].control.stall < depbar_raise_to_wait) {
            instructions[idx].control.stall = static_cast<uint8_t>(depbar_raise_to_wait);
        }
    }
}

} // namespace

AssemblyProgram compile_qtx(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads) {
    validate_device_profile(profile);
    auto ir = parse_qtx(source, profile);
    lower_divergence(ir, profile);
    const auto unwritten = check_unwritten_reads ? unwritten_read(ir, build_cfg(ir)) : std::nullopt;
    auto program = allocate_and_lower(ir, profile);

    const auto cfg = build_cfg(program.instructions, &program.sync_targets);
    const auto loops = analyze_loops(cfg);
    uint8_t launch_flags = 0;
    for (const auto& flag : program.flags) launch_flags |= static_cast<uint8_t>(1u << flag.bar);

    const auto pinned_wait = pin_depbars(program, cfg, loops, profile, launch_flags);
    schedule_async_waits(program, cfg, loops, pinned_wait, launch_flags);
    std::vector<uint8_t> stalls(program.instructions.size(), 0);
    auto block_out = schedule_fixed_latencies(program.instructions, program.sync_targets, cfg, loops, profile, stalls);
    settle_loop_entries(program.instructions, program.sync_targets, cfg, loops, profile, stalls, block_out);
    for (std::size_t idx = 0; idx < program.instructions.size(); ++idx) program.instructions[idx].control.stall = stalls[idx];
    enforce_depbar_raise_stalls(program.instructions);

    if (unwritten.has_value()) throw SimError(*unwritten);
    return program;
}

AssemblyProgram compile_qtx_file(const std::string& path, const DeviceProfile& profile) {
    return compile_qtx(read_file(path), profile);
}

Kernel schedule_fixed_stalls(Kernel kernel, const DeviceProfile& profile) {
    std::vector<Instruction> instructions;
    instructions.reserve(kernel.words.size());
    for (const auto word : kernel.words) instructions.push_back(decode(word));
    const auto cfg = build_cfg(instructions);

    const auto set_stall = [](Instruction& inst, int32_t stall) {
        if (stall > static_cast<int32_t>(encoding::stall_mask)) {
            throw SimError("a fixed-latency dependency needs a stall beyond the five-bit field");
        }
        inst.control.stall = static_cast<uint8_t>(stall);
    };

    struct LoopEntry {
        std::size_t before = 0;
        int32_t entry_step = 0;
        FixedState before_loop;
        int32_t extra = 0;

        void check(const Instruction& inst, const DeviceProfile& prof, int32_t block_vtime) {
            extra = std::max(extra, before_loop.stepped(block_vtime).fixed_wait(inst, prof));
        }
        void check_end(const DeviceProfile& prof, int32_t next) {
            extra = std::max(extra, before_loop.stepped(next - 1).drained_rem(prof) - 1);
        }
    };

    FixedState state;
    int32_t block_vtime = 0;
    int32_t prev_step = 0;
    std::optional<std::size_t> previous;
    std::optional<LoopEntry> entry;

    const auto settle = [&]() {
        if (entry->extra > 0) set_stall(instructions[entry->before], entry->entry_step + entry->extra);
        entry.reset();
    };
    const auto reset_block = [&]() {
        state = FixedState{};
        block_vtime = 0;
        prev_step = 0;
        previous.reset();
    };

    for (std::size_t index = 0; index < instructions.size(); ++index) {
        auto& inst = instructions[index];
        if (cfg.loop_heads[index] && previous.has_value()) {
            if (entry.has_value()) {
                entry->check_end(profile, block_vtime);
                settle();
            }
            if (instructions[*previous].opcode != Opcode::halt) {
                entry = LoopEntry{*previous, prev_step, state, 0};
            }
            reset_block();
        }
        if (const int32_t wait = state.fixed_wait(inst, profile); wait > 0) {
            if (!previous.has_value()) throw SimError("internal: first instruction cannot need a stall");
            set_stall(instructions[*previous], prev_step + wait);
            state = state.stepped(wait);
            block_vtime += wait;
        }
        if (entry.has_value()) {
            entry->check(inst, profile, block_vtime);
            if (inst.opcode == Opcode::halt) settle();
        }
        state.record(inst, profile);
        if (transfers_control(inst.opcode)) {
            const int32_t need = state.drained_rem(profile);
            if (need > std::max<int32_t>(inst.control.stall, 1)) set_stall(inst, need);
            if (entry.has_value()) {
                entry->check_end(profile, block_vtime + std::max<int32_t>(inst.control.stall, 1));
                settle();
            }
            reset_block();
            continue;
        }
        const int32_t step = std::max<int32_t>(inst.control.stall, 1);
        state = state.stepped(step);
        previous = index;
        prev_step = step;
        block_vtime += step;
    }
    if (entry.has_value()) settle();
    enforce_depbar_raise_stalls(instructions);
    for (std::size_t index = 0; index < instructions.size(); ++index) kernel.words[index] = encode(instructions[index]);
    return kernel;
}

} // namespace nanosm
