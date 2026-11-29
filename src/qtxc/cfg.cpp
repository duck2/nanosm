// Control-flow graph, dataflow reachability, opcode classification, and
// physical register counting for src/qtxc/.

#include "qtxc/internal.hpp"

#include <algorithm>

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

} // namespace

Cfg build_cfg(const IrProgram& ir) {
    return build_cfg_impl(ir.insts.size(), [&](std::size_t i) -> InstFlow {
        const auto& inst = ir.insts[i];
        const int64_t target = has_displacement(inst.opcode) && inst.target_label >= 0
            ? static_cast<int64_t>(ir.target_of(inst)) : -1;
        return {inst.opcode, ir_has_mask(inst), target};
    });
}

Cfg build_cfg(const std::vector<Instruction>& instructions) {
    return build_cfg_impl(instructions.size(), [&](std::size_t i) -> InstFlow {
        const auto& inst = instructions[i];
        const int64_t target = has_displacement(inst.opcode)
            ? static_cast<int64_t>(i) + 1 + inst.imm / 8 : -1;
        return {inst.opcode, has_write_mask(inst), target};
    });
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
