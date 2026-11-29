// Control-flow graph, block loop analysis, dataflow reachability, opcode
// classification, and physical register counting for src/qtxc/.

#include "qtxc/internal.hpp"

#include <algorithm>
#include <limits>

namespace nanosm {
namespace qtxc_internal {

bool is_branch(Opcode opcode) {
    return opcode == Opcode::bra || opcode == Opcode::bra_uni;
}

bool transfers_control(Opcode opcode) {
    return is_branch(opcode) || opcode == Opcode::sync;
}

bool has_displacement(Opcode opcode) {
    return is_branch(opcode) || opcode == Opcode::ssy;
}

uint16_t register_count(const std::vector<Instruction>& instructions) {
    uint16_t count = 0;
    for (const auto& inst : instructions) {
        for (const auto reg : vector_sources(inst)) {
            count = std::max<uint16_t>(count, static_cast<uint16_t>(reg) + 1);
        }
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            count = std::max<uint16_t>(count, static_cast<uint16_t>(*dst + register_span(inst.opcode)));
        }
    }
    return count;
}

namespace {

struct InstFlow {
    Opcode opcode{};
    bool masked = false;
    int64_t target = -1; // target instruction index for branches / ssy, else -1
    std::vector<std::size_t> exact_sync; // compiler-placed sync targets, else empty
};

template <typename Fetch>
Cfg build_cfg_impl(std::size_t count, const Fetch& fetch) {
    Cfg cfg;
    cfg.count = count;
    cfg.successors.resize(count);
    cfg.predecessors.resize(count);
    cfg.loop_heads.assign(count, false);
    cfg.loop_depths.assign(count, 0);
    cfg.innermost_loops.resize(count);
    if (count == 0) return cfg;

    std::vector<InstFlow> flows(count);
    std::vector<std::optional<std::size_t>> last_back_edge(count);
    std::vector<bool> leader(count, false);
    leader[0] = true;

    for (std::size_t i = 0; i < count; ++i) {
        flows[i] = fetch(i);
        const auto& f = flows[i];
        if (has_displacement(f.opcode) && f.target >= 0 && static_cast<std::size_t>(f.target) < count) {
            const auto t = static_cast<std::size_t>(f.target);
            leader[t] = true;
            if (f.opcode == Opcode::ssy || (f.opcode == Opcode::bra && f.masked)) {
                cfg.sync_targets.push_back(t);
            }
            if (is_branch(f.opcode) && t <= i) {
                cfg.loop_heads[t] = true;
                last_back_edge[t] = i;
                for (auto k = t; k <= i; ++k) ++cfg.loop_depths[k];
            }
        }
        if (f.opcode == Opcode::sync && !f.exact_sync.empty()) {
            for (const auto t : f.exact_sync) {
                if (t < count) leader[t] = true;
            }
        }
        if ((transfers_control(f.opcode) || f.opcode == Opcode::halt) && i + 1 < count) {
            leader[i + 1] = true;
        }
    }

    for (std::size_t first = 0; first < count; ++first) {
        if (!last_back_edge[first].has_value()) continue;
        const auto last = *last_back_edge[first];
        for (auto k = first; k <= last; ++k) {
            if (!cfg.innermost_loops[k].has_value() ||
                last - first < cfg.innermost_loops[k]->second - cfg.innermost_loops[k]->first) {
                cfg.innermost_loops[k] = {{first, last}};
            }
        }
    }

    for (std::size_t i = 0; i < count; ++i) {
        const auto& f = flows[i];
        auto& succs = cfg.successors[i];
        const bool has_next = i + 1 < count;
        if (f.opcode == Opcode::halt) continue;
        if (is_branch(f.opcode)) {
            if (f.target >= 0 && static_cast<std::size_t>(f.target) < count) {
                succs.push_back(static_cast<std::size_t>(f.target));
            }
            if (f.masked && has_next) succs.push_back(i + 1);
        } else if (f.opcode == Opcode::sync && !f.exact_sync.empty()) {
            for (const auto t : f.exact_sync) {
                if (t < count && std::find(succs.begin(), succs.end(), t) == succs.end()) {
                    succs.push_back(t);
                }
            }
        } else {
            if (f.opcode == Opcode::sync) succs = cfg.sync_targets;
            if (has_next) succs.push_back(i + 1);
        }
        for (const auto s : succs) {
            if (s < count) cfg.predecessors[s].push_back(i);
        }
    }

    cfg.block_of.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!leader[i]) continue;
        std::size_t end = i;
        while (end + 1 < count && !leader[end + 1]) ++end;
        const auto bid = cfg.blocks.size();
        cfg.blocks.push_back({i, end, {}, {}});
        for (auto k = i; k <= end; ++k) cfg.block_of[k] = bid;
        i = end;
    }
    for (std::size_t bid = 0; bid < cfg.blocks.size(); ++bid) {
        auto& block = cfg.blocks[bid];
        for (const auto succ_inst : cfg.successors[block.last]) {
            const auto target_bid = cfg.block_of[succ_inst];
            if (std::find(block.succs.begin(), block.succs.end(), target_bid) == block.succs.end()) {
                block.succs.push_back(target_bid);
                cfg.blocks[target_bid].preds.push_back(bid);
            }
        }
    }
    return cfg;
}

void mark_loop_entries(
    const Cfg& cfg, const std::vector<std::size_t>& nodes, uint32_t depth, uint32_t parent, BlockLoops& info) {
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

        const uint32_t lid = static_cast<uint32_t>(info.loops.size()) + 1;
        std::vector<bool> in_comp(num_blocks, false);
        for (const auto b : comp) {
            in_comp[b] = true;
            info.loop_id[b] = lid;
        }

        std::vector<bool> is_entry(num_blocks, false);
        std::vector<std::size_t> entries;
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
            if (is_entry[v]) entries.push_back(v);
        }
        info.loops.push_back({lid, depth, parent, comp, std::move(entries)});

        // Remove entry blocks to break outer cycles and find strictly nested loops.
        std::vector<std::size_t> inner;
        inner.reserve(comp.size());
        for (const auto b : comp) {
            if (!is_entry[b]) inner.push_back(b);
        }
        if (inner.size() < comp.size() && !inner.empty()) {
            mark_loop_entries(cfg, inner, depth + 1, lid, info);
        }
    }
}

} // namespace

Cfg build_cfg(const IrProgram& ir) {
    return build_cfg_impl(ir.insts.size(), [&](std::size_t i) -> InstFlow {
        const auto& inst = ir.insts[i];
        const int64_t target = has_displacement(inst.opcode) && inst.target_label >= 0
            ? static_cast<int64_t>(ir.target_of(inst)) : -1;
        std::vector<std::size_t> exact;
        if (inst.opcode == Opcode::sync && !inst.sync_labels.empty()) {
            exact.reserve(inst.sync_labels.size());
            for (const auto lbl : inst.sync_labels) {
                exact.push_back(ir.labels[static_cast<std::size_t>(lbl)].instruction_index);
            }
        }
        return {inst.opcode, ir_has_mask(inst), target, std::move(exact)};
    });
}

Cfg build_cfg(
    const std::vector<Instruction>& instructions,
    const std::vector<std::vector<std::size_t>>* exact_sync) {
    return build_cfg_impl(instructions.size(), [&](std::size_t i) -> InstFlow {
        const auto& inst = instructions[i];
        const int64_t target = has_displacement(inst.opcode)
            ? static_cast<int64_t>(i) + 1 + inst.imm / 8 : -1;
        std::vector<std::size_t> exact;
        if (inst.opcode == Opcode::sync && exact_sync != nullptr && i < exact_sync->size()) {
            exact = (*exact_sync)[i];
        }
        return {inst.opcode, has_write_mask(inst), target, std::move(exact)};
    });
}

BlockLoops analyze_loops(const Cfg& cfg) {
    BlockLoops info;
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

    mark_loop_entries(cfg, info.rpo, 1, 0, info);
    return info;
}

// Forward reachability and may-have-been-written analysis from instruction 0.
WrittenBefore written_before(const Cfg& cfg, const std::vector<BitSet>& writes, std::size_t places) {
    WrittenBefore result;
    result.reached.assign(cfg.count, false);
    result.in.assign(cfg.count, BitSet(places));
    if (cfg.count == 0) return result;
    std::vector<bool> queued(cfg.count, false);
    std::vector<std::size_t> work{0};
    result.reached[0] = true;
    queued[0] = true;
    while (!work.empty()) {
        const auto index = work.back();
        work.pop_back();
        queued[index] = false;
        BitSet after = result.in[index];
        after.merge(writes[index]);
        for (const auto successor : cfg.successors[index]) {
            if (successor >= cfg.count) continue;
            const bool first = !result.reached[successor];
            result.reached[successor] = true;
            const bool grew = result.in[successor].merge(after);
            if ((first || grew) && !queued[successor]) {
                queued[successor] = true;
                work.push_back(successor);
            }
        }
    }
    return result;
}

} // namespace qtxc_internal
} // namespace nanosm
