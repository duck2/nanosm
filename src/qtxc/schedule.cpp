// QTX compilation pipeline and instruction scheduler (src/qtxc/):
//   compile_qtx: parse_qtx -> split-without-ssy check -> unwritten-read check
//                -> allocate_and_lower -> CFG depbar & fixed-latency scheduling.
//   schedule_fixed_stalls: fixed-latency stall pass for hand assembly.

#include "qtxc/internal.hpp"
#include "timing.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace nanosm {
namespace {

// ---------------------------------------------------------------------------
// Hand-assembly fixed-latency scheduler (schedule_fixed_stalls).
// ---------------------------------------------------------------------------

struct FixedTimeline {
    std::array<int64_t, 256> reg_visible{}, read_until{}, ureg_visible{};
    std::array<int64_t, 7> predicate_ready{};

    [[nodiscard]] int64_t required(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) const {
        int64_t at = vtime;
        for (const auto s : vector_sources(inst)) at = std::max(at, reg_visible[s] - int64_t{issue_to_sample});
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            const int64_t earliest = issue_to_visible_min(inst, profile);
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) {
                at = std::max(at, reg_visible[*dst + j] - earliest + 1); // WAW
                at = std::max(at, read_until[*dst + j] - earliest);      // WAR
            }
        }
        if (inst.control.predicate != 7) {
            at = std::max(at, predicate_ready[inst.control.predicate] - int64_t{issue_to_predicate_sample});
        }
        if (const auto dst = predicate_destination(inst); dst.has_value()) at = std::max(at, predicate_ready[*dst]);
        for (const auto s : uniform_sources(inst)) at = std::max(at, ureg_visible[s] - int64_t{issue_to_urf_sample});
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            at = std::max(at, ureg_visible[*dst] - int64_t{issue_to_urf_visible(profile)} + 1);
        }
        return at;
    }

    void record(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) {
        for (const auto reg : rf_read_round(issue_sources(inst))) {
            read_until[reg] = std::max<int64_t>(read_until[reg], vtime + issue_to_sample + 1);
        }
        if (uses_arithmetic_pipeline(inst)) {
            if (const auto dst = vector_destination(inst); dst.has_value()) reg_visible[*dst] = vtime + issue_to_visible(inst, profile);
            if (const auto dst = predicate_destination(inst); dst.has_value()) {
                predicate_ready[*dst] = vtime + issue_to_predicate_visible(inst, profile);
            }
        } else if (const auto dst = predicate_destination(inst);
                   dst.has_value() && fixed_latency(inst, profile.timing) != 0) {
            predicate_ready[*dst] = vtime + fixed_latency(inst, profile.timing);
        }
        if (is_usetp(inst.opcode)) predicate_ready[inst.dst] = vtime + issue_to_uniform_predicate_visible(profile);
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            ureg_visible[*dst] = vtime + issue_to_urf_visible(profile);
        }
    }

    [[nodiscard]] int64_t drained(int64_t vtime, const DeviceProfile& profile) const {
        int64_t ready = vtime + 1;
        const int64_t earliest = earliest_rf_visible(profile);
        for (const auto v : reg_visible) ready = std::max<int64_t>(ready, v - issue_register_stages);
        for (const auto e : read_until) ready = std::max(ready, e - earliest);
        for (const auto r : predicate_ready) ready = std::max(ready, r);
        for (const auto v : ureg_visible) ready = std::max<int64_t>(ready, v - int64_t{issue_to_urf_sample});
        return ready;
    }

    void reset() { reg_visible.fill(0); read_until.fill(0); predicate_ready.fill(0); ureg_visible.fill(0); }
};

struct LoopEntry {
    std::size_t before = 0;
    int64_t before_vtime = 0, head_vtime = 0;
    FixedTimeline before_loop;
    int64_t extra = 0;

    void check(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) {
        const auto at = head_vtime + vtime;
        extra = std::max(extra, before_loop.required(inst, profile, at) - at);
    }
    void check_end(const DeviceProfile& profile, int64_t next) {
        const auto at = head_vtime + next;
        extra = std::max(extra, before_loop.drained(at - 1, profile) - at);
    }
    [[nodiscard]] std::optional<int64_t> stall() const {
        return extra == 0 ? std::nullopt : std::optional<int64_t>{head_vtime + extra - before_vtime};
    }
};

struct FixedScheduler {
    FixedTimeline timeline;
    int64_t vtime = 0, previous_vtime = 0;
    std::optional<std::size_t> previous;
    std::optional<LoopEntry> entry;

    template <typename ApplyStall>
    void settle(std::vector<Instruction>& insts, const ApplyStall& apply) {
        if (const auto s = entry->stall(); s.has_value()) apply(insts[entry->before], *s);
        entry.reset();
    }

    template <typename ApplyStall>
    void enter_loop_head(std::vector<Instruction>& insts, const DeviceProfile& profile, const ApplyStall& apply) {
        if (!previous.has_value()) return;
        if (entry.has_value()) { entry->check_end(profile, vtime); settle(insts, apply); }
        if (insts[*previous].opcode != Opcode::halt) entry = LoopEntry{*previous, previous_vtime, vtime, timeline};
        reset_block();
    }

    template <typename ApplyDepStall, typename ApplyEntryStall>
    void place(Instruction& inst, std::vector<Instruction>& insts, const DeviceProfile& profile,
               bool clear_stall, const ApplyDepStall& apply_dep, const ApplyEntryStall& apply_entry) {
        if (const auto req = timeline.required(inst, profile, vtime); req > vtime) {
            if (!previous.has_value()) throw SimError("internal: first instruction cannot need a stall");
            apply_dep(insts[*previous], inst, req - previous_vtime);
            vtime = req;
        }
        if (clear_stall) inst.control.stall = 0;
        if (entry.has_value()) {
            entry->check(inst, profile, vtime);
            if (inst.opcode == Opcode::halt) settle(insts, apply_entry);
        }
        timeline.record(inst, profile, vtime);
    }

    template <typename ApplyDrainStall, typename ApplyEntryStall>
    void drain_control(Instruction& inst, std::vector<Instruction>& insts, const DeviceProfile& profile,
                       const ApplyDrainStall& apply_drain, const ApplyEntryStall& apply_entry) {
        const auto all_ready = timeline.drained(vtime, profile);
        if (all_ready - vtime > std::max<int64_t>(inst.control.stall, 1)) apply_drain(inst, all_ready - vtime);
        if (entry.has_value()) {
            entry->check_end(profile, vtime + std::max<int64_t>(inst.control.stall, 1));
            settle(insts, apply_entry);
        }
        reset_block();
    }

    void advance(std::size_t index, int64_t step) { previous = index; previous_vtime = vtime; vtime += step; }
    void reset_block() { timeline.reset(); previous.reset(); previous_vtime = 0; vtime = 0; }
};

// ---------------------------------------------------------------------------
// QTX CFG scheduler (compile_qtx): scheduling state carried along CFG edges.
// ---------------------------------------------------------------------------

struct AsyncState {
    std::array<uint8_t, 256> pending_register{};
    std::array<uint8_t, 256> pending_async_read_mask{};
    uint8_t live = 0;
    uint8_t flag_pending = 0;
    uint8_t store_barriers = 0;
    uint8_t acc_store_barriers = 0;
    uint8_t mma_barriers = 0;
    uint8_t read_barriers = 0;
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
        or_into(mma_barriers, other.mma_barriers);
        or_into(read_barriers, other.read_barriers);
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
        mma_barriers &= keep;
        read_barriers &= keep;
        acc_load_mask &= keep;
        acc_store_mask &= keep;
    }

    void reset_warp_state() {
        pending_register.fill(0);
        pending_async_read_mask.fill(0);
        live = 0;
        store_barriers = 0;
        acc_store_barriers = 0;
        mma_barriers = 0;
        read_barriers = 0;
        acc_load_mask = 0;
        acc_store_mask = 0;
    }
};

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
            read_rem[reg] = std::max<int32_t>(read_rem[reg], static_cast<int32_t>(issue_to_sample + 1));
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

std::optional<uint8_t> lowest_bit(uint8_t mask) {
    for (uint8_t bar = 0; bar < 6; ++bar) {
        if ((mask & (1u << bar)) != 0) return bar;
    }
    return std::nullopt;
}

uint8_t needed_wait_mask(const Instruction& inst, const AsyncState& state, uint8_t named_flags) {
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
    if (inst.opcode == Opcode::mbar_arrive) {
        wait |= state.store_barriers;
        wait |= state.acc_store_barriers;
    }
    if (inst.opcode == Opcode::halt || inst.opcode == Opcode::nop || inst.opcode == Opcode::sync) {
        wait |= state.live;
    }
    wait |= static_cast<uint8_t>(named_flags & state.flag_pending);
    return wait;
}

void record_async_effects(const Instruction& inst, AsyncState& state) {
    if (inst.opcode == Opcode::sync) {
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
    } else if (is_mma_async(inst.opcode)) {
        const auto bit = set_bit(inst.control.set_depbar);
        state.mma_barriers |= bit;
    }
}

// Minimum hardware issue interval along an edge u -> v (src/timing.hpp).
// A conditional branch whose target is the next instruction carries both the
// fall-through (2) and taken (4) outcomes on one deduplicated CFG edge; the
// smaller interval governs fixed-latency countdown.
int32_t min_edge_interval(const Instruction& u, std::size_t u_idx, std::size_t v_idx) {
    if (is_branch(u.opcode)) {
        if (has_write_mask(u) && v_idx == u_idx + 1) return static_cast<int32_t>(branch_not_taken_interval);
        return static_cast<int32_t>(branch_taken_interval);
    }
    return 1;
}

struct BlockGraphInfo {
    std::vector<bool> reachable;
    std::vector<std::size_t> rpo;
    std::vector<std::size_t> rpo_pos;
    // Innermost cyclic SCC containing each block (0 = outside all loops).
    std::vector<uint32_t> loop_id;
    uint32_t loop_count = 0;
    // Parallel to cfg.blocks[bid].succs: greatest loop depth entered by this edge (0 = not a loop entry).
    std::vector<std::vector<uint32_t>> entry_depth;
};

void mark_loop_entries(
    const Cfg& cfg, const std::vector<std::size_t>& nodes, uint32_t depth, BlockGraphInfo& info) {
    if (nodes.empty()) return;
    const auto num_blocks = cfg.blocks.size();
    std::vector<bool> in_set(num_blocks, false);
    for (const auto b : nodes) in_set[b] = true;

    // Iterative Tarjan SCC over the subgraph induced by `nodes`.
    constexpr uint32_t unvisited = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> disc(num_blocks, unvisited), low(num_blocks, 0);
    std::vector<bool> on_stack(num_blocks, false);
    std::vector<std::size_t> tarjan_stack;
    std::vector<std::vector<std::size_t>> sccs;
    uint32_t timer = 0;

    struct Frame {
        std::size_t b = 0;
        std::size_t next = 0;
    };
    std::vector<Frame> dfs;
    for (const auto start : nodes) {
        if (disc[start] != unvisited) continue;
        disc[start] = low[start] = timer++;
        tarjan_stack.push_back(start);
        on_stack[start] = true;
        dfs.push_back({start, 0});
        while (!dfs.empty()) {
            auto& top = dfs.back();
            const auto& succs = cfg.blocks[top.b].succs;
            if (top.next < succs.size()) {
                const auto s = succs[top.next++];
                if (!in_set[s]) continue;
                if (disc[s] == unvisited) {
                    disc[s] = low[s] = timer++;
                    tarjan_stack.push_back(s);
                    on_stack[s] = true;
                    dfs.push_back({s, 0});
                } else if (on_stack[s]) {
                    low[top.b] = std::min(low[top.b], disc[s]);
                }
            } else {
                const auto b = top.b;
                dfs.pop_back();
                if (!dfs.empty()) low[dfs.back().b] = std::min(low[dfs.back().b], low[b]);
                if (low[b] == disc[b]) {
                    std::vector<std::size_t> comp;
                    for (;;) {
                        const auto w = tarjan_stack.back();
                        tarjan_stack.pop_back();
                        on_stack[w] = false;
                        comp.push_back(w);
                        if (w == b) break;
                    }
                    sccs.push_back(std::move(comp));
                }
            }
        }
    }

    for (const auto& comp : sccs) {
        bool cyclic = comp.size() > 1;
        if (!cyclic) {
            const auto b = comp[0];
            const auto& succs = cfg.blocks[b].succs;
            cyclic = std::find(succs.begin(), succs.end(), b) != succs.end();
        }
        if (!cyclic) continue;

        const uint32_t lid = ++info.loop_count;
        std::vector<bool> in_comp(num_blocks, false);
        for (const auto b : comp) {
            in_comp[b] = true;
            info.loop_id[b] = lid;
        }

        std::vector<bool> is_entry(num_blocks, false);
        for (const auto v : comp) {
            if (v == 0) is_entry[v] = true;
            for (const auto u : cfg.blocks[v].preds) {
                if (!info.reachable[u] || in_comp[u]) continue;
                is_entry[v] = true;
                const auto& succs = cfg.blocks[u].succs;
                for (std::size_t k = 0; k < succs.size(); ++k) {
                    if (succs[k] == v) info.entry_depth[u][k] = std::max(info.entry_depth[u][k], depth);
                }
            }
        }

        // Remove entry blocks to break outer cycles and find strictly nested loops.
        std::vector<std::size_t> inner;
        inner.reserve(comp.size());
        for (const auto b : comp) {
            if (!is_entry[b]) inner.push_back(b);
        }
        if (inner.size() < comp.size() && !inner.empty()) {
            mark_loop_entries(cfg, inner, depth + 1, info);
        }
    }
}

BlockGraphInfo analyze_blocks(const Cfg& cfg) {
    BlockGraphInfo info;
    const auto num_blocks = cfg.blocks.size();
    info.reachable.assign(num_blocks, false);
    info.rpo_pos.assign(num_blocks, num_blocks);
    info.loop_id.assign(num_blocks, 0);
    info.entry_depth.resize(num_blocks);
    for (std::size_t b = 0; b < num_blocks; ++b) info.entry_depth[b].assign(cfg.blocks[b].succs.size(), 0);
    if (num_blocks == 0) return info;

    struct Frame {
        std::size_t b = 0;
        std::size_t next = 0;
    };
    std::vector<Frame> stack{{0, 0}};
    info.reachable[0] = true;
    std::vector<std::size_t> postorder;
    postorder.reserve(num_blocks);
    while (!stack.empty()) {
        auto& top = stack.back();
        const auto& succs = cfg.blocks[top.b].succs;
        if (top.next < succs.size()) {
            const auto s = succs[top.next++];
            if (!info.reachable[s]) {
                info.reachable[s] = true;
                stack.push_back({s, 0});
            }
        } else {
            postorder.push_back(top.b);
            stack.pop_back();
        }
    }
    info.rpo.assign(postorder.rbegin(), postorder.rend());
    for (std::size_t pos = 0; pos < info.rpo.size(); ++pos) info.rpo_pos[info.rpo[pos]] = pos;

    mark_loop_entries(cfg, info.rpo, 1, info);
    return info;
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

void refuse_split_without_ssy(const IrProgram& ir, const DeviceProfile& profile) {
    if (profile.core_divergence_stack_entries == 0) return;
    for (const auto& inst : ir.insts) {
        if (inst.opcode == Opcode::ssy) return;
    }
    for (const auto& inst : ir.insts) {
        if (!ir_is_divergent_branch(inst) || inst.predicate == pred_pt) continue;
        const auto name = inst.predicate < 7 ? "p" + std::to_string(inst.predicate)
            : "%" + ir.pred_regs.at(inst.predicate - pred_named_base).name;
        throw SimError("line " + std::to_string(inst.line) + ": '@" + (inst.predicate_invert ? "!" : "") +
            name + " " + inst.source + "' splits the warp's lanes and the kernel has no ssy; a per-lane branch needs "
            "an ssy / sync pair around it (kernels/diverge.qtx), or bra.uni if every lane agrees");
    }
}

} // namespace

AssemblyProgram compile_qtx(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads) {
    validate_device_profile(profile);
    auto ir = parse_qtx(source, profile);
    refuse_split_without_ssy(ir, profile);
    const auto unwritten = check_unwritten_reads ? unwritten_read(ir, build_cfg(ir)) : std::nullopt;
    auto program = allocate_and_lower(ir, profile);

    const auto inst_count = program.instructions.size();
    const auto cfg = build_cfg(program.instructions);
    const auto num_blocks = cfg.blocks.size();
    const auto graph = analyze_blocks(cfg);

    uint8_t launch_flag_mask = 0;
    for (const auto& flag : program.flags) launch_flag_mask |= static_cast<uint8_t>(1u << flag.bar);
    const auto landed = known_landed_flags(cfg, program.named_flags);
    const auto pending_at_mask = [&](std::size_t i) -> uint8_t {
        const uint8_t done = i < landed.size() ? landed[i] : 0;
        return static_cast<uint8_t>(launch_flag_mask & ~done);
    };

    // Pass 1: single pass in program order to validate instructions and pin
    // set_depbar / read_depbar once. Loads prefer the counter already used by
    // another load of the same physical register so joins stay single-counter,
    // and loop-body roles avoid each other's counters when a free one exists.
    struct LoopBars {
        uint8_t load = 0;
        uint8_t store = 0;
        uint8_t acc_store = 0;
        uint8_t mma = 0;
        uint8_t read = 0;
    };
    std::vector<AsyncState> p1_out(num_blocks);
    std::vector<bool> p1_visited(num_blocks, false);
    std::vector<uint8_t> pinned_wait(inst_count, 0);
    std::vector<LoopBars> loop_bars(graph.loop_count + 1);
    std::array<std::optional<uint8_t>, 256> preferred_load_bar{};
    std::optional<uint8_t> preferred_store_bar, preferred_acc_store_bar, preferred_mma_bar, preferred_read_bar;
    std::array<uint64_t, 6> allocated_at{};
    uint64_t allocations = 0;

    for (std::size_t bid = 0; bid < num_blocks; ++bid) {
        AsyncState cur;
        const auto& block = cfg.blocks[bid];
        const uint32_t lid = graph.loop_id[bid];
        if (bid == 0) {
            cur.flag_pending = launch_flag_mask;
        } else if (graph.reachable[bid]) {
            bool merged = false;
            for (const auto p : block.preds) {
                if (p < bid && p1_visited[p] && graph.reachable[p]) {
                    cur.merge(p1_out[p]);
                    merged = true;
                    if (lid != 0 && graph.loop_id[p] != lid) {
                        auto& lb = loop_bars[lid];
                        for (const auto m : p1_out[p].pending_register) lb.load |= m;
                        lb.store |= p1_out[p].store_barriers;
                        lb.acc_store |= p1_out[p].acc_store_barriers;
                        lb.mma |= p1_out[p].mma_barriers;
                        lb.read |= p1_out[p].read_barriers;
                    }
                }
            }
            if (!merged) cur.flag_pending = pending_at_mask(block.first);
        } else {
            cur.flag_pending = pending_at_mask(block.first);
        }

        const auto allocate_free = [&](std::optional<uint8_t> preferred,
                                       std::optional<uint8_t> exclude = std::nullopt,
                                       uint8_t avoid = 0) -> std::optional<uint8_t> {
            const uint8_t blocked = static_cast<uint8_t>(cur.live | cur.flag_pending);
            for (const uint8_t extra_block : {avoid, uint8_t{0}}) {
                const uint8_t mask = static_cast<uint8_t>(blocked | extra_block);
                if (preferred.has_value() && *preferred != exclude && (mask & (1u << *preferred)) == 0) {
                    cur.live |= static_cast<uint8_t>(1u << *preferred);
                    allocated_at[*preferred] = ++allocations;
                    return *preferred;
                }
                for (uint8_t bar = 0; bar < 6; ++bar) {
                    if (bar != exclude && (mask & (1u << bar)) == 0) {
                        cur.live |= static_cast<uint8_t>(1u << bar);
                        allocated_at[bar] = ++allocations;
                        return bar;
                    }
                }
            }
            return std::nullopt;
        };

        const auto allocate = [&](std::size_t index, std::optional<uint8_t> preferred = std::nullopt,
                                  std::optional<uint8_t> exclude = std::nullopt,
                                  uint8_t avoid = 0) -> uint8_t {
            if (const auto free = allocate_free(preferred, exclude, avoid); free.has_value()) return *free;
            std::optional<uint8_t> chosen;
            for (const uint8_t extra_block : {avoid, uint8_t{0}}) {
                const uint8_t mask = static_cast<uint8_t>(cur.live | extra_block);
                if (preferred.has_value() && *preferred != exclude && (mask & (1u << *preferred)) == 0) {
                    chosen = *preferred;
                    break;
                }
                for (uint8_t bar = 0; bar < 6; ++bar) {
                    if (bar != exclude && (mask & (1u << bar)) == 0) { chosen = bar; break; }
                }
                if (chosen.has_value()) break;
            }
            if (!chosen.has_value()) {
                for (const bool skip_mma : {true, false}) {
                    for (uint8_t bar = 0; bar < 6; ++bar) {
                        if (bar == exclude) continue;
                        if (skip_mma && (cur.mma_barriers & (1u << bar)) != 0) continue;
                        if (!chosen.has_value() || allocated_at[bar] < allocated_at[*chosen]) chosen = bar;
                    }
                    if (chosen.has_value()) break;
                }
                const auto mask = static_cast<uint8_t>(1u << *chosen);
                if (graph.reachable[bid]) pinned_wait[index] |= mask;
                cur.release(mask);
            }
            cur.live |= static_cast<uint8_t>(1u << *chosen);
            allocated_at[*chosen] = ++allocations;
            return *chosen;
        };

        const auto pick_read_bar = [&](std::size_t index, uint8_t set_bar) -> uint8_t {
            const auto active = static_cast<uint8_t>(cur.read_barriers & ~(1u << set_bar));
            if (const auto existing = lowest_bit(active); existing.has_value()) return *existing;
            const auto& lb = loop_bars[lid];
            const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.acc_store | lb.mma);
            const auto rbar = allocate(index, preferred_read_bar, set_bar, avoid);
            preferred_read_bar = rbar;
            if (lid != 0) loop_bars[lid].read |= static_cast<uint8_t>(1u << rbar);
            return rbar;
        };

        const auto pick_completion_bar = [&](std::size_t index, uint8_t own_mask, uint8_t other_mask,
                                             std::optional<uint8_t>& preferred_own, uint8_t avoid) -> uint8_t {
            if (const auto existing = lowest_bit(own_mask); existing.has_value()) return *existing;
            uint8_t bar = 0;
            if (other_mask == 0) {
                bar = allocate(index, preferred_own, std::nullopt, avoid);
            } else if (const auto free = allocate_free(preferred_own, std::nullopt, avoid); free.has_value()) {
                bar = *free;
            } else {
                bar = *lowest_bit(other_mask);
            }
            preferred_own = bar;
            return bar;
        };

        for (std::size_t index = block.first; index <= block.last; ++index) {
            auto& inst = program.instructions[index];
            check_instruction(inst, profile, "line " + std::to_string(inst.line));
            inst.control.stall = 0;
            inst.control.wait_mask = 0;

            const auto sim_wait = needed_wait_mask(inst, cur, program.named_flags[index]);
            cur.release(sim_wait);

            const auto& lb = loop_bars[lid];
            if (inst.opcode == Opcode::lds || inst.opcode == Opcode::lds_uni || inst.opcode == Opcode::ldg ||
                inst.opcode == Opcode::ldg_v8 || inst.opcode == Opcode::ldg_uni || is_atomic(inst.opcode)) {
                const auto pref = preferred_load_bar[inst.dst];
                const uint8_t pref_bit = pref.has_value() ? static_cast<uint8_t>(1u << *pref) : uint8_t{0};
                const uint8_t avoid = lid == 0 ? 0
                    : static_cast<uint8_t>(lb.store | lb.acc_store | lb.mma | lb.read | (lb.load & ~pref_bit));
                const auto bar = allocate(index, pref, std::nullopt, avoid);
                inst.control.set_depbar = bar;
                for (unsigned j = 0; j < register_span(inst.opcode); ++j) preferred_load_bar[inst.dst + j] = bar;
                if (lid != 0) loop_bars[lid].load |= static_cast<uint8_t>(1u << bar);
                if (inst.opcode == Opcode::lds || inst.opcode == Opcode::ldg || inst.opcode == Opcode::ldg_v8) {
                    inst.control.read_depbar = pick_read_bar(index, bar);
                }
            } else if (inst.opcode == Opcode::sts || inst.opcode == Opcode::stg || inst.opcode == Opcode::stg_v8) {
                const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.acc_store | lb.mma | lb.read);
                const auto sbar =
                    pick_completion_bar(index, cur.store_barriers, cur.acc_store_barriers, preferred_store_bar, avoid);
                inst.control.set_depbar = sbar;
                if (lid != 0) loop_bars[lid].store |= static_cast<uint8_t>(1u << sbar);
                inst.control.read_depbar = pick_read_bar(index, sbar);
            } else if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8) {
                const auto pref = preferred_load_bar[inst.dst];
                const uint8_t pref_bit = pref.has_value() ? static_cast<uint8_t>(1u << *pref) : uint8_t{0};
                const uint8_t avoid = lid == 0 ? 0
                    : static_cast<uint8_t>(lb.store | lb.acc_store | lb.mma | lb.read | (lb.load & ~pref_bit));
                const auto bar = allocate(index, pref, std::nullopt, avoid);
                inst.control.set_depbar = bar;
                for (unsigned j = 0; j < register_span(inst.opcode); ++j) preferred_load_bar[inst.dst + j] = bar;
                if (lid != 0) loop_bars[lid].load |= static_cast<uint8_t>(1u << bar);
            } else if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
                const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.mma | lb.read);
                const auto abar = pick_completion_bar(
                    index, cur.acc_store_barriers, cur.store_barriers, preferred_acc_store_bar, avoid);
                inst.control.set_depbar = abar;
                if (lid != 0) loop_bars[lid].acc_store |= static_cast<uint8_t>(1u << abar);
            } else if (is_mma_async(inst.opcode)) {
                if (const auto existing = lowest_bit(cur.mma_barriers); existing.has_value()) {
                    inst.control.set_depbar = *existing;
                } else {
                    const uint8_t avoid = lid == 0 ? 0 : static_cast<uint8_t>(lb.load | lb.store | lb.acc_store | lb.read);
                    const auto mbar = allocate(index, preferred_mma_bar, std::nullopt, avoid);
                    inst.control.set_depbar = mbar;
                    preferred_mma_bar = mbar;
                    if (lid != 0) loop_bars[lid].mma |= static_cast<uint8_t>(1u << mbar);
                }
            }

            record_async_effects(inst, cur);
        }
        p1_out[bid] = cur;
        p1_visited[bid] = true;
    }

    // Pass 2a: monotone CFG fixpoint for async depbar waits with depbars pinned.
    std::vector<AsyncState> block_in_async(num_blocks);
    std::vector<uint8_t> wait_masks(inst_count, 0);
    if (num_blocks > 0) block_in_async[0].flag_pending = launch_flag_mask;

    for (bool changed = true; changed;) {
        changed = false;
        for (const auto bid : graph.rpo) {
            AsyncState cur = block_in_async[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const auto w = static_cast<uint8_t>(
                    pinned_wait[idx] | needed_wait_mask(inst, cur, program.named_flags[idx]));
                wait_masks[idx] = w;
                cur.release(w);
                record_async_effects(inst, cur);
            }
            for (const auto succ : block.succs) {
                if (block_in_async[succ].merge(cur)) changed = true;
            }
        }
    }

    // Strip any wait bit left stale by an earlier iteration once an upstream
    // instruction releases that counter on every path; accept only if verified.
    for (;;) {
        std::vector<AsyncState> clean_in(num_blocks);
        if (num_blocks > 0) clean_in[0].flag_pending = launch_flag_mask;
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto bid : graph.rpo) {
                AsyncState cur = clean_in[bid];
                const auto& block = cfg.blocks[bid];
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    cur.release(wait_masks[idx]);
                    record_async_effects(program.instructions[idx], cur);
                }
                for (const auto succ : block.succs) {
                    if (clean_in[succ].merge(cur)) changed = true;
                }
            }
        }
        std::vector<uint8_t> candidate(inst_count, 0);
        bool shrank = false;
        for (const auto bid : graph.rpo) {
            AsyncState cur = clean_in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const auto w = static_cast<uint8_t>(
                    pinned_wait[idx] | needed_wait_mask(inst, cur, program.named_flags[idx]));
                candidate[idx] = w;
                if (w != wait_masks[idx]) shrank = true;
                cur.release(wait_masks[idx]);
                record_async_effects(inst, cur);
            }
        }
        if (!shrank) break;
        // Verify candidate is closed and sound under its own waits.
        std::vector<AsyncState> verify_in(num_blocks);
        if (num_blocks > 0) verify_in[0].flag_pending = launch_flag_mask;
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto bid : graph.rpo) {
                AsyncState cur = verify_in[bid];
                const auto& block = cfg.blocks[bid];
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    cur.release(candidate[idx]);
                    record_async_effects(program.instructions[idx], cur);
                }
                for (const auto succ : block.succs) {
                    if (verify_in[succ].merge(cur)) changed = true;
                }
            }
        }
        bool sound = true;
        for (const auto bid : graph.rpo) {
            AsyncState cur = verify_in[bid];
            const auto& block = cfg.blocks[bid];
            for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                const auto& inst = program.instructions[idx];
                const auto need = static_cast<uint8_t>(
                    pinned_wait[idx] | needed_wait_mask(inst, cur, program.named_flags[idx]));
                if ((need & ~candidate[idx]) != 0) { sound = false; break; }
                cur.release(candidate[idx]);
                record_async_effects(inst, cur);
            }
            if (!sound) break;
        }
        if (!sound) break;
        wait_masks = std::move(candidate);
    }

    for (std::size_t idx = 0; idx < inst_count; ++idx) program.instructions[idx].control.wait_mask = wait_masks[idx];

    // Pass 2b: fixed-latency CFG scheduling.
    // Non-entry edges merge remaining times by element-wise max; loop-entry
    // edges stay out of the loop body's state and pay their own latency on
    // their predecessor instruction after the loop bodies converge.
    std::vector<uint8_t> stalls(inst_count, 0);
    std::vector<FixedState> block_in_fixed(num_blocks);
    std::vector<FixedState> block_out_fixed(num_blocks);

    const auto entry_depth_of = [&](std::size_t pred, std::size_t succ) -> uint32_t {
        const auto& succs = cfg.blocks[pred].succs;
        for (std::size_t k = 0; k < succs.size(); ++k) {
            if (succs[k] == succ) return graph.entry_depth[pred][k];
        }
        return 0;
    };
    const auto edge_interval = [&](std::size_t pred, std::size_t succ) -> int32_t {
        const auto u = cfg.blocks[pred].last;
        const auto v = cfg.blocks[succ].first;
        return std::max<int32_t>(min_edge_interval(program.instructions[u], u, v), stalls[u]);
    };
    const auto raise_stall = [&](std::size_t target_idx, int32_t need, uint32_t err_line, const char* msg) -> bool {
        if (need > static_cast<int32_t>(encoding::stall_mask)) {
            throw SimError("line " + std::to_string(err_line) + ": " + msg);
        }
        if (need > static_cast<int32_t>(stalls[target_idx])) {
            stalls[target_idx] = static_cast<uint8_t>(need);
            return true;
        }
        return false;
    };

    const auto edge_active = [&](std::size_t pred, std::size_t succ, bool include_back_edges) -> bool {
        if (!graph.reachable[pred] || entry_depth_of(pred, succ) > 0) return false;
        if (program.instructions[cfg.blocks[pred].last].opcode == Opcode::sync) return false;
        if (!include_back_edges && graph.rpo_pos[pred] >= graph.rpo_pos[succ]) return false;
        return true;
    };
    const auto compute_fixed_states = [&](bool include_back_edges) {
        for (auto& s : block_in_fixed) s = FixedState{};
        for (auto& s : block_out_fixed) s = FixedState{};
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto bid : graph.rpo) {
                FixedState in_s;
                const auto& block = cfg.blocks[bid];
                for (const auto p : block.preds) {
                    if (!edge_active(p, bid, include_back_edges)) continue;
                    in_s.merge_max(block_out_fixed[p].stepped(edge_interval(p, bid)));
                }
                block_in_fixed[bid] = in_s;
                FixedState cur = in_s;
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    const auto& inst = program.instructions[idx];
                    if (inst.opcode == Opcode::sync) {
                        cur = FixedState{};
                    } else {
                        cur.record(inst, profile);
                        if (idx < block.last) cur = cur.stepped(std::max<int32_t>(1, stalls[idx]));
                    }
                }
                if (!(cur == block_out_fixed[bid])) {
                    block_out_fixed[bid] = cur;
                    changed = true;
                }
            }
        }
    };

    const auto run_fixed_pass = [&](bool include_back_edges) {
        for (;;) {
            compute_fixed_states(include_back_edges);
            bool grew = false;
            // When back edges are enabled (in-body stalls already settled),
            // settle direct predecessor -> block-first stalls before intra-block
            // ones so a loop head's body sees the back-edge branch's stall first.
            if (include_back_edges) {
                for (const auto bid : graph.rpo) {
                    const auto first = cfg.blocks[bid].first;
                    for (const auto p : cfg.blocks[bid].preds) {
                        if (!edge_active(p, bid, include_back_edges)) continue;
                        const auto u = cfg.blocks[p].last;
                        const int32_t d = edge_interval(p, bid);
                        const int32_t extra =
                            block_out_fixed[p].stepped(d).fixed_wait(program.instructions[first], profile);
                        if (extra > 0 && raise_stall(u, d + extra, program.instructions[first].line,
                                "required stall exceeds the five-bit field (nop insertion not implemented)")) {
                            grew = true;
                        }
                    }
                }
                if (grew) continue;
            }

            for (const auto bid : graph.rpo) {
                const auto& block = cfg.blocks[bid];
                const auto first = block.first;
                for (const auto p : block.preds) {
                    if (!edge_active(p, bid, include_back_edges)) continue;
                    const auto u = cfg.blocks[p].last;
                    const int32_t d = edge_interval(p, bid);
                    const int32_t extra = block_out_fixed[p].stepped(d).fixed_wait(program.instructions[first], profile);
                    if (extra > 0 && raise_stall(u, d + extra, program.instructions[first].line,
                            "required stall exceeds the five-bit field (nop insertion not implemented)")) {
                        grew = true;
                    }
                }
                FixedState cur;
                for (const auto p : block.preds) {
                    if (!edge_active(p, bid, include_back_edges)) continue;
                    cur.merge_max(block_out_fixed[p].stepped(edge_interval(p, bid)));
                }
                for (std::size_t idx = block.first; idx <= block.last; ++idx) {
                    const auto& inst = program.instructions[idx];
                    if (idx > block.first) {
                        const int32_t d = std::max<int32_t>(1, stalls[idx - 1]);
                        const int32_t extra = cur.fixed_wait(inst, profile);
                        if (extra > 0) {
                            if (raise_stall(idx - 1, d + extra, inst.line,
                                    "required stall exceeds the five-bit field (nop insertion not implemented)")) {
                                grew = true;
                            }
                            cur = cur.stepped(extra);
                        }
                    }
                    if (inst.opcode == Opcode::sync) {
                        const int32_t need = cur.drained_rem(profile);
                        if (need > std::max<int32_t>(1, stalls[idx]) &&
                            raise_stall(idx, need, inst.line, "control-flow drain exceeds the five-bit stall field")) {
                            grew = true;
                        }
                        cur = FixedState{};
                    } else {
                        cur.record(inst, profile);
                        if (idx < block.last) cur = cur.stepped(std::max<int32_t>(1, stalls[idx]));
                    }
                }
                block_out_fixed[bid] = cur;
                // Once this block's own stalls are settled, raise a branch tail's
                // stall for every direct active successor before visiting either
                // successor's body, so both arms see the branch's full stall.
                const auto tail = block.last;
                if (is_branch(program.instructions[tail].opcode)) {
                    for (const auto succ : block.succs) {
                        if (!edge_active(bid, succ, include_back_edges)) continue;
                        const auto v = cfg.blocks[succ].first;
                        const int32_t d = edge_interval(bid, succ);
                        const int32_t extra = cur.stepped(d).fixed_wait(program.instructions[v], profile);
                        if (extra > 0 && raise_stall(tail, d + extra, program.instructions[v].line,
                                "required stall exceeds the five-bit field (nop insertion not implemented)")) {
                            grew = true;
                        }
                    }
                }
            }
            if (!grew) break;
        }
    };

    // Settle forward / intra-block stalls before back edges propagate so loop
    // bodies reflect their true length before checking wrap-around hazards.
    run_fixed_pass(false);
    run_fixed_pass(true);

    // Settle loop-entry edges deepest-loop first, later-predecessor first.
    struct EntryEdge {
        uint32_t depth = 0;
        std::size_t pred = 0;
        std::size_t succ = 0;
    };
    std::vector<EntryEdge> entry_edges;
    for (const auto bid : graph.rpo) {
        if (program.instructions[cfg.blocks[bid].last].opcode == Opcode::sync) continue;
        const auto& succs = cfg.blocks[bid].succs;
        for (std::size_t k = 0; k < succs.size(); ++k) {
            if (graph.entry_depth[bid][k] > 0) entry_edges.push_back({graph.entry_depth[bid][k], bid, succs[k]});
        }
    }
    std::sort(entry_edges.begin(), entry_edges.end(), [&](const EntryEdge& a, const EntryEdge& b) {
        if (a.depth != b.depth) return a.depth > b.depth;
        if (graph.rpo_pos[a.pred] != graph.rpo_pos[b.pred]) return graph.rpo_pos[a.pred] > graph.rpo_pos[b.pred];
        return a.succ < b.succ;
    });

    uint32_t current_depth = 0;
    bool depth_grew = false;
    for (const auto& edge : entry_edges) {
        if (edge.depth != current_depth) {
            if (depth_grew) {
                compute_fixed_states(true);
                depth_grew = false;
            }
            current_depth = edge.depth;
        }
        const auto u = cfg.blocks[edge.pred].last;
        const FixedState& F_u = block_out_fixed[edge.pred];
        const int32_t max_r = F_u.max_rem();
        if (max_r == 0) continue;
        const int32_t d0 = edge_interval(edge.pred, edge.succ);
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
                    const auto& inst = program.instructions[idx];
                    const auto F_t = F_u.stepped(t);
                    extra = std::max(extra, F_t.fixed_wait(inst, profile));
                    if (inst.opcode == Opcode::sync) {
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
                    const int32_t ndt = t + edge_interval(bid, next_bid);
                    if (ndt < max_r && ndt < min_dt[next_bid]) {
                        min_dt[next_bid] = ndt;
                        buckets[static_cast<std::size_t>(ndt)].push_back(next_bid);
                    }
                }
            }
        }
        if (extra > 0 && raise_stall(u, d0 + extra, program.instructions[u].line,
                "the stall before a loop head exceeds the five-bit field")) {
            depth_grew = true;
        }
    }

    for (std::size_t idx = 0; idx < inst_count; ++idx) program.instructions[idx].control.stall = stalls[idx];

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

    FixedScheduler sched;
    const auto set_stall = [](Instruction& inst, int64_t stall) {
        if (stall > static_cast<int64_t>(encoding::stall_mask)) {
            throw SimError("a fixed-latency dependency needs a stall beyond the five-bit field");
        }
        inst.control.stall = static_cast<uint8_t>(stall);
    };
    const auto set_dep = [&](Instruction& prev, const Instruction&, int64_t s) { set_stall(prev, s); };
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        auto& inst = instructions[index];
        if (cfg.loop_heads[index]) sched.enter_loop_head(instructions, profile, set_stall);
        sched.place(inst, instructions, profile, false, set_dep, set_stall);
        if (transfers_control(inst.opcode)) {
            sched.drain_control(inst, instructions, profile, set_stall, set_stall);
            continue;
        }
        sched.advance(index, std::max<int64_t>(inst.control.stall, 1));
    }
    if (sched.entry.has_value()) sched.settle(instructions, set_stall);
    for (std::size_t index = 0; index < instructions.size(); ++index) kernel.words[index] = encode(instructions[index]);
    return kernel;
}

} // namespace nanosm
