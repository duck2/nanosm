// Divergence lowering (src/qtxc/): rewrites per-lane branches (`@p bra`) in
// kernels without manual `ssy` / `sync` into structured `ssy` / `sync` pairs
// for the four supported shapes (one-sided if, if/else, bottom-tested loop,
// top/mid-exit loop), carrying exact `sync_labels` for CFG construction and
// enforcing stack-depth, `halt`, and uniform-mask compile-time checks.

#include "qtxc/internal.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nanosm {
namespace {

bool is_per_lane_bra(const IrInst& inst) {
    return inst.opcode == Opcode::bra && inst.predicate != pred_pt;
}

std::string format_written(const IrProgram& ir, const IrInst& inst) {
    if (!ir_has_mask(inst)) return inst.source;
    std::string pred;
    if (inst.predicate == pred_pt) pred = "PT";
    else if (inst.predicate < 7) pred = "p" + std::to_string(inst.predicate);
    else pred = "%" + ir.pred_regs.at(inst.predicate - pred_named_base).name;
    return std::string("@") + (inst.predicate_invert ? "!" : "") + pred + " " + inst.source;
}

std::vector<std::size_t> compute_idom(const Cfg& cfg, const BlockLoops& loops) {
    const auto n = cfg.blocks.size();
    constexpr auto undef = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> idom(n, undef);
    if (n == 0) return idom;
    idom[0] = 0;

    const auto intersect = [&](std::size_t b1, std::size_t b2) {
        while (b1 != b2) {
            while (loops.rpo_pos[b1] > loops.rpo_pos[b2]) b1 = idom[b1];
            while (loops.rpo_pos[b2] > loops.rpo_pos[b1]) b2 = idom[b2];
        }
        return b1;
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (const auto b : loops.rpo) {
            if (b == 0) continue;
            std::size_t next = undef;
            for (const auto p : cfg.blocks[b].preds) {
                if (!loops.reachable[p] || idom[p] == undef) continue;
                next = next == undef ? p : intersect(p, next);
            }
            if (next != idom[b]) {
                idom[b] = next;
                changed = true;
            }
        }
    }
    return idom;
}

bool dominates(const std::vector<std::size_t>& idom, std::size_t a, std::size_t b) {
    constexpr auto undef = std::numeric_limits<std::size_t>::max();
    if (idom[b] == undef) return false;
    while (b != a && b != 0) b = idom[b];
    return b == a;
}

struct Scope {
    int32_t id = 0;
    uint32_t depth = 0;
    std::optional<std::size_t> exit_inst; // outer arm's closing sync, if this scope is an arm
};

struct DivergenceLowerer {
    IrProgram& ir;
    const DeviceProfile& profile;
    std::vector<std::string> orig_text;
    std::vector<int32_t> inst_scope;
    std::vector<bool> inst_lowered;
    std::vector<uint32_t> inst_region; // 0 = author instruction; >0 = lowered region id
    std::vector<Scope*> open_scopes;
    std::unordered_set<std::string> taken_symbols;
    int32_t next_scope_id = 1;
    uint32_t next_region_id = 1;
    uint32_t label_counter = 0;

    DivergenceLowerer(IrProgram& program, const DeviceProfile& prof) : ir(program), profile(prof) {
        const auto n = ir.insts.size();
        orig_text.reserve(n);
        for (const auto& inst : ir.insts) orig_text.push_back(format_written(ir, inst));
        inst_scope.assign(n, 0);
        inst_lowered.assign(n, false);
        inst_region.assign(n, 0);
        for (const auto& l : ir.labels) taken_symbols.insert(l.name);
        for (const auto& [name, _] : ir.constants) taken_symbols.insert(name);
        for (const auto& s : ir.sections) taken_symbols.insert(s.name);
        for (const auto& o : ir.objects) taken_symbols.insert(o.name);
    }

    int32_t fresh_label(const char* prefix, std::size_t inst_index) {
        std::string name;
        do {
            name = std::string(prefix) + std::to_string(label_counter++);
        } while (taken_symbols.contains(name));
        taken_symbols.insert(name);
        const auto id = static_cast<int32_t>(ir.labels.size());
        ir.labels.push_back({std::move(name), inst_index});
        return id;
    }

    template <typename KeepPred>
    void insert_inst(
        std::size_t pos, IrInst inst, int32_t scope, bool lowered, uint32_t region, std::string text,
        const KeepPred& keep_at_pos) {
        ir.insts.insert(ir.insts.begin() + static_cast<std::ptrdiff_t>(pos), std::move(inst));
        orig_text.insert(orig_text.begin() + static_cast<std::ptrdiff_t>(pos), std::move(text));
        inst_scope.insert(inst_scope.begin() + static_cast<std::ptrdiff_t>(pos), scope);
        inst_lowered.insert(inst_lowered.begin() + static_cast<std::ptrdiff_t>(pos), lowered);
        inst_region.insert(inst_region.begin() + static_cast<std::ptrdiff_t>(pos), region);
        for (std::size_t k = 0; k < ir.labels.size(); ++k) {
            auto& idx = ir.labels[k].instruction_index;
            if (idx > pos || (idx == pos && !keep_at_pos(static_cast<int32_t>(k)))) ++idx;
        }
        for (auto* sc : open_scopes) {
            if (sc->exit_inst.has_value() && *sc->exit_inst >= pos) ++(*sc->exit_inst);
        }
    }

    IrInst make_ssy(std::size_t br, int32_t target_label) const {
        IrInst ssy;
        ssy.opcode = Opcode::ssy;
        ssy.target_label = target_label;
        ssy.line = ir.insts[br].line;
        ssy.source = ir.insts[br].source;
        ssy.note = "qtxc: reconverge branch on line " + std::to_string(ir.insts[br].line);
        return ssy;
    }

    IrInst make_sync(std::size_t br, std::vector<int32_t> targets) const {
        IrInst sync;
        sync.opcode = Opcode::sync;
        sync.sync_labels = std::move(targets);
        sync.line = ir.insts[br].line;
        sync.source = ir.insts[br].source;
        sync.note = "qtxc: sync for branch on line " + std::to_string(ir.insts[br].line);
        return sync;
    }

    [[noreturn]] void refuse_shape(std::size_t idx, const std::string& reason) const {
        throw SimError("line " + std::to_string(ir.insts[idx].line) + ": '" + orig_text[idx] + "' " + reason +
            "; write ssy / sync by hand for this shape (kernels/diverge.qtx)");
    }

    void check_split_instruction(std::size_t idx) const {
        const auto& inst = ir.insts[idx];
        if (inst.opcode == Opcode::halt) {
            if (inst.implicit_halt) {
                throw SimError("line " + std::to_string(inst.line) +
                    ": end of file (implicit halt) cannot be reached where lanes may be split");
            }
            throw SimError("line " + std::to_string(inst.line) + ": 'halt' cannot run where lanes may be split");
        }
        if (requires_uniform_mask(inst.opcode)) {
            throw SimError("line " + std::to_string(inst.line) + ": '" + orig_text[idx] +
                "' requires every lane active and cannot run where lanes may be split");
        }
    }

    void check_depth(std::size_t br, uint32_t needed) const {
        if (needed > profile.core_divergence_stack_entries) {
            throw SimError("line " + std::to_string(ir.insts[br].line) + ": '" + orig_text[br] +
                "' needs divergence stack depth " + std::to_string(needed) +
                ", past this device profile's " + std::to_string(profile.core_divergence_stack_entries) +
                " (core.divergence_stack_entries)");
        }
    }

    // Whether `lbl` is referenced by any instruction inside [first, last] (and nowhere outside).
    bool label_private_to_range(int32_t lbl, std::size_t first, std::size_t last) const {
        bool inside = false;
        for (std::size_t i = 0; i < ir.insts.size(); ++i) {
            const auto& inst = ir.insts[i];
            bool refs = has_displacement(inst.opcode) && inst.target_label == lbl;
            if (!refs && inst.opcode == Opcode::sync) {
                refs = std::find(inst.sync_labels.begin(), inst.sync_labels.end(), lbl) != inst.sync_labels.end();
            }
            if (!refs) continue;
            if (i >= first && i <= last) inside = true;
            else return false;
        }
        return inside;
    }

    bool in_scope_or_exit(const Scope& scope, std::size_t idx) const {
        return inst_scope[idx] == scope.id || (scope.exit_inst.has_value() && idx == *scope.exit_inst);
    }

    // Detect straight-line fall into an implicit EOF halt from `start` (for dangling split arms).
    void check_dangling_eof(std::size_t start) const {
        for (std::size_t i = start; i < ir.insts.size(); ++i) {
            const auto& inst = ir.insts[i];
            if (inst.opcode == Opcode::halt) {
                if (inst.implicit_halt) check_split_instruction(i);
                return;
            }
            if (transfers_control(inst.opcode)) return;
        }
    }

    void lower_loop(const Scope& scope, const Cfg& cfg, const BlockLoops& loops, const BlockLoop& loop) {
        const auto num_blocks = cfg.blocks.size();
        std::vector<bool> in_loop(num_blocks, false);
        std::size_t min_inst = ir.insts.size(), max_inst = 0;
        for (const auto b : loop.blocks) {
            in_loop[b] = true;
            min_inst = std::min(min_inst, cfg.blocks[b].first);
            max_inst = std::max(max_inst, cfg.blocks[b].last);
        }

        struct LoopExit {
            std::size_t br = 0;
            std::size_t exit_inst = 0;
            bool shape3 = false;
        };
        std::vector<LoopExit> exits;
        std::vector<std::pair<std::size_t, std::size_t>> other_exits;

        // Validate every instruction inside the loop body first so uniform-mask
        // and halt errors report directly rather than as malformed loop shapes.
        std::vector<std::size_t> sorted_blocks = loop.blocks;
        std::sort(sorted_blocks.begin(), sorted_blocks.end(), [&](std::size_t a, std::size_t b) {
            return cfg.blocks[a].first < cfg.blocks[b].first;
        });
        for (const auto b : sorted_blocks) {
            const auto& blk = cfg.blocks[b];
            for (std::size_t i = blk.first; i <= blk.last; ++i) check_split_instruction(i);
            const auto last = blk.last;
            const auto& term = ir.insts[last];
            for (const auto succ_inst : cfg.successors[last]) {
                if (in_loop[cfg.block_of[succ_inst]]) continue;
                if (is_per_lane_bra(term) && !inst_lowered[last]) {
                    const bool taken_in = in_loop[cfg.block_of[ir.target_of(term)]];
                    exits.push_back({last, succ_inst, taken_in});
                } else {
                    other_exits.emplace_back(last, succ_inst);
                }
            }
        }

        const std::size_t rep_br = exits.front().br;

        // An exit belonging to a strictly nested inner loop escapes two loops at once.
        for (const auto& ex : exits) {
            if (loops.loop_id[cfg.block_of[ex.br]] != loop.id) {
                refuse_shape(ex.br, "leaves more than one divergent region at once");
            }
        }

        // 1. Single entry dominating every block in the loop.
        if (loop.entries.size() != 1) refuse_shape(rep_br, "leaves a loop with more than one way in");
        const auto entry_blk = loop.entries[0];
        const auto idom = compute_idom(cfg, loops);
        for (const auto b : sorted_blocks) {
            if (!dominates(idom, entry_blk, b)) refuse_shape(rep_br, "leaves a loop with more than one way in");
        }

        // 2. Exactly one logical incoming edge from outside the loop.
        const bool kernel_entry = entry_blk == 0;
        std::vector<std::size_t> outside_preds;
        for (const auto p : cfg.blocks[entry_blk].preds) {
            if (loops.reachable[p] && !in_loop[p]) outside_preds.push_back(p);
        }
        std::unordered_set<uint32_t> pred_regions;
        std::size_t raw_pred_count = 0;
        for (const auto p : outside_preds) {
            const auto rid = inst_region[cfg.blocks[p].last];
            if (rid == 0) ++raw_pred_count;
            else pred_regions.insert(rid);
        }
        const std::size_t logical_entries = (kernel_entry ? 1 : 0) + raw_pred_count + pred_regions.size();
        if (logical_entries != 1) refuse_shape(rep_br, "leaves a loop with more than one way in");

        const auto entry_first = cfg.blocks[entry_blk].first;
        if (scope.id != 0 && raw_pred_count == 1) {
            const auto p_last = cfg.blocks[outside_preds[0]].last;
            if (inst_scope[p_last] != scope.id) refuse_shape(p_last, "branches into the middle of a divergent arm");
        }

        // 3. Every exit of the loop must leave to the exact same instruction DONE.
        const std::size_t done_inst = exits.front().exit_inst;
        for (std::size_t k = 1; k < exits.size(); ++k) {
            if (exits[k].exit_inst == done_inst) continue;
            // A halt placed inside an inner if of the loop sits outside the SCC;
            // report it as a halt in a divergent region rather than two loop exits.
            for (const auto& ex : exits) {
                if (ir.insts[ex.exit_inst].opcode == Opcode::halt &&
                    ex.exit_inst >= min_inst && ex.exit_inst <= max_inst) {
                    check_split_instruction(ex.exit_inst);
                }
            }
            refuse_shape(exits[k].br, "leaves a loop to a different target than line " +
                std::to_string(ir.insts[rep_br].line) + " ('" + orig_text[rep_br] + "')");
        }
        for (const auto& [inst_idx, target] : other_exits) {
            if (target != done_inst) {
                refuse_shape(inst_idx, "leaves a loop to a different target than line " +
                    std::to_string(ir.insts[rep_br].line) + " ('" + orig_text[rep_br] + "')");
            }
            refuse_shape(inst_idx, "is not one of the four per-lane branch shapes");
        }
        if (scope.id != 0 && !in_scope_or_exit(scope, done_inst)) {
            refuse_shape(rep_br, "leaves more than one divergent region at once");
        }

        // 4. Stack depth check (body at depth+1, exit split transiently at depth+2).
        check_depth(rep_br, scope.depth + 2);

        // 5. Determine where `ssy DONE` sits on the unique entry edge.
        enum class SsyPlace { kernel_start, before_jump, before_head_fall, before_head_redirect };
        SsyPlace ssy_place = SsyPlace::kernel_start;
        std::size_t jump_inst = 0;
        if (kernel_entry) {
            ssy_place = SsyPlace::kernel_start;
        } else if (raw_pred_count == 1) {
            const auto p_last = cfg.blocks[outside_preds[0]].last;
            const auto& p_inst = ir.insts[p_last];
            if (is_branch(p_inst.opcode) && !ir_has_mask(p_inst)) {
                ssy_place = SsyPlace::before_jump;
                jump_inst = p_last;
            } else if (p_last + 1 == entry_first && !(is_branch(p_inst.opcode) && ir.target_of(p_inst) == entry_first)) {
                ssy_place = SsyPlace::before_head_fall;
            } else {
                ssy_place = SsyPlace::before_head_redirect;
            }
        } else {
            ssy_place = SsyPlace::before_head_redirect;
        }

        if (ssy_place == SsyPlace::before_head_redirect && entry_first > 0) {
            const auto prev = entry_first - 1;
            const auto& prev_inst = ir.insts[prev];
            const bool prev_falls = in_loop[cfg.block_of[prev]] && prev_inst.opcode != Opcode::halt &&
                !(is_branch(prev_inst.opcode) && !ir_has_mask(prev_inst)) &&
                !(prev_inst.opcode == Opcode::sync && !prev_inst.sync_labels.empty());
            if (prev_falls) refuse_shape(rep_br, "leaves a loop whose entry cannot hold an ssy");
        }

        // 6. Pick or create DONE's symbolic label before mutating the IR.
        int32_t done_label = -1;
        for (const auto& ex : exits) {
            if (!ex.shape3 && ir.target_of(ir.insts[ex.br]) == done_inst) {
                done_label = ir.insts[ex.br].target_label;
                break;
            }
        }
        if (done_label < 0) {
            for (std::size_t k = 0; k < ir.labels.size(); ++k) {
                if (ir.labels[k].instruction_index == done_inst) {
                    done_label = static_cast<int32_t>(k);
                    break;
                }
            }
        }
        if (done_label < 0) done_label = fresh_label("_qtxc_d", done_inst);

        // 7. Assign all loop body instructions to the new child scope.
        const int32_t child_scope_id = next_scope_id++;
        const uint32_t rid = next_region_id++;
        std::vector<bool> in_loop_inst(ir.insts.size(), false);
        for (const auto b : sorted_blocks) {
            for (std::size_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) {
                inst_scope[i] = child_scope_id;
                in_loop_inst[i] = true;
            }
        }

        // 8. Insert `ssy DONE` on the loop's single entry edge.
        std::size_t ssy_pos = 0;
        if (ssy_place == SsyPlace::kernel_start) {
            ssy_pos = 0;
            insert_inst(ssy_pos, make_ssy(rep_br, done_label), scope.id, true, rid, orig_text[rep_br],
                [](int32_t) { return false; });
        } else if (ssy_place == SsyPlace::before_jump) {
            ssy_pos = jump_inst;
            insert_inst(ssy_pos, make_ssy(rep_br, done_label), scope.id, true, rid, orig_text[rep_br],
                [](int32_t) { return true; });
        } else if (ssy_place == SsyPlace::before_head_fall) {
            ssy_pos = entry_first;
            insert_inst(ssy_pos, make_ssy(rep_br, done_label), scope.id, true, rid, orig_text[rep_br],
                [](int32_t) { return false; });
        } else {
            ssy_pos = entry_first;
            // Separate any label at entry_first shared by outside entry edges and in-loop back-edges.
            std::vector<bool> ref_outside(ir.labels.size(), false);
            std::vector<bool> ref_inside(ir.labels.size(), false);
            const auto mark_refs = [&](std::size_t idx, int32_t lbl) {
                if (lbl < 0) return;
                (in_loop_inst[idx] ? ref_inside : ref_outside)[static_cast<std::size_t>(lbl)] = true;
            };
            for (std::size_t i = 0; i < ir.insts.size(); ++i) {
                const auto& inst = ir.insts[i];
                if (has_displacement(inst.opcode)) mark_refs(i, inst.target_label);
                if (inst.opcode == Opcode::sync) {
                    for (const auto lbl : inst.sync_labels) mark_refs(i, lbl);
                }
            }
            const auto original_labels = ir.labels.size();
            for (std::size_t k = 0; k < original_labels; ++k) {
                if (ir.labels[k].instruction_index != entry_first || !ref_outside[k] || !ref_inside[k]) continue;
                const auto entry_lbl = fresh_label("_qtxc_e", entry_first);
                for (std::size_t i = 0; i < ir.insts.size(); ++i) {
                    if (in_loop_inst[i]) continue;
                    auto& inst = ir.insts[i];
                    if (has_displacement(inst.opcode) && inst.target_label == static_cast<int32_t>(k)) {
                        inst.target_label = entry_lbl;
                    }
                    if (inst.opcode == Opcode::sync) {
                        for (auto& lbl : inst.sync_labels) {
                            if (lbl == static_cast<int32_t>(k)) lbl = entry_lbl;
                        }
                    }
                }
                ref_outside.push_back(true);
                ref_inside.push_back(false);
                ref_outside[k] = false;
            }
            insert_inst(ssy_pos, make_ssy(rep_br, done_label), scope.id, true, rid, orig_text[rep_br],
                [&](int32_t lbl) {
                    const auto u = static_cast<std::size_t>(lbl);
                    return u < ref_outside.size() && ref_outside[u] && !ref_inside[u];
                });
        }

        // Shift saved exit indices past the inserted `ssy`, then lower exits back-to-front.
        for (auto& ex : exits) {
            if (ex.br >= ssy_pos) ++ex.br;
        }
        std::sort(exits.begin(), exits.end(), [](const LoopExit& a, const LoopExit& b) { return a.br > b.br; });
        for (const auto& ex : exits) {
            inst_lowered[ex.br] = true;
            inst_region[ex.br] = rid;
            if (ex.shape3) {
                const int32_t stay_label = ir.insts[ex.br].target_label;
                insert_inst(ex.br + 1, make_sync(ex.br, {stay_label, done_label}), scope.id, true, rid,
                    orig_text[ex.br], [](int32_t) { return false; });
            } else {
                ir.insts[ex.br].predicate_invert = !ir.insts[ex.br].predicate_invert;
                insert_inst(ex.br + 1, make_sync(ex.br, {}), scope.id, true, rid, orig_text[ex.br],
                    [](int32_t) { return false; });
                const int32_t stay_label = fresh_label("_qtxc_b", ex.br + 2);
                ir.insts[ex.br].target_label = stay_label;
                ir.insts[ex.br + 1].sync_labels = {stay_label, done_label};
            }
        }

        Scope child{child_scope_id, scope.depth + 1, std::nullopt};
        lower_scope(child);
    }

    void lower_shape2(
        const Scope& scope, const Cfg& cfg, const BlockLoops& loops, std::size_t br, std::size_t t_idx,
        std::size_t j_idx) {
        const std::size_t arm1_first = br + 1;
        const std::size_t jump_idx = t_idx - 1;
        const std::size_t arm2_first = t_idx;
        const std::size_t arm2_last = j_idx - 1;
        const int32_t join_label = ir.insts[jump_idx].target_label;

        if (!in_scope_or_exit(scope, j_idx)) refuse_shape(jump_idx, "leaves more than one divergent region at once");
        for (std::size_t i = arm1_first; i <= arm2_last; ++i) {
            if (inst_scope[i] != scope.id) {
                if (ir.insts[i].opcode == Opcode::sync && inst_lowered[i]) {
                    refuse_shape(i, "leaves more than one divergent region at once");
                }
                refuse_shape(br, "is not one of the four per-lane branch shapes");
            }
        }
        for (std::size_t i = arm1_first; i < jump_idx; ++i) check_split_instruction(i);
        for (std::size_t i = arm2_first; i <= arm2_last; ++i) check_split_instruction(i);

        // Incoming edges: only `br` may enter Arm 1 (at arm1_first) and Arm 2 (at arm2_first).
        for (std::size_t v = arm1_first; v <= jump_idx; ++v) {
            for (const auto u : cfg.predecessors[v]) {
                if (!loops.reachable[cfg.block_of[u]]) continue;
                if ((u >= arm1_first && u <= jump_idx) || (u == br && v == arm1_first)) continue;
                refuse_shape(u, "branches into the middle of a divergent arm (for line " +
                    std::to_string(ir.insts[br].line) + ")");
            }
        }
        for (std::size_t v = arm2_first; v <= arm2_last; ++v) {
            for (const auto u : cfg.predecessors[v]) {
                if (!loops.reachable[cfg.block_of[u]]) continue;
                if ((u >= arm2_first && u <= arm2_last) || (u == br && v == arm2_first)) continue;
                refuse_shape(u, "branches into the middle of a divergent arm (for line " +
                    std::to_string(ir.insts[br].line) + ")");
            }
        }

        // Outgoing edges from Arm 1 (before jump_idx): must stay within [arm1_first, jump_idx].
        for (std::size_t u = arm1_first; u < jump_idx; ++u) {
            for (const auto s : cfg.successors[u]) {
                if (s >= arm1_first && s <= jump_idx) continue;
                refuse_shape(u, "leaves more than one divergent region at once");
            }
        }

        // Outgoing edges from Arm 2: must stay within [arm2_first, arm2_last], fall through at
        // arm2_last -> j_idx, or jump to a label at j_idx private to Arm 2 (not join_label).
        for (std::size_t u = arm2_first; u <= arm2_last; ++u) {
            const auto& u_inst = ir.insts[u];
            for (const auto s : cfg.successors[u]) {
                if (s >= arm2_first && s <= arm2_last) continue;
                if (s == j_idx) {
                    const bool taken_to_j = is_branch(u_inst.opcode) && ir.target_of(u_inst) == j_idx;
                    if (!taken_to_j && u == arm2_last && u_inst.opcode != Opcode::sync) continue;
                    if (taken_to_j && u_inst.target_label != join_label &&
                        label_private_to_range(u_inst.target_label, arm2_first, arm2_last)) {
                        continue;
                    }
                }
                refuse_shape(u, "leaves more than one divergent region at once");
            }
        }

        check_depth(br, scope.depth + 2);

        // Separate Arm 2's entry label from any inner back-edge sharing it.
        int32_t t_label = ir.insts[br].target_label;
        for (std::size_t i = arm2_first; i <= arm2_last; ++i) {
            if (has_displacement(ir.insts[i].opcode) && ir.insts[i].target_label == t_label) {
                t_label = fresh_label("_qtxc_e", arm2_first);
                ir.insts[br].target_label = t_label;
                break;
            }
        }

        const int32_t arm1_scope = next_scope_id++;
        const int32_t arm2_scope = next_scope_id++;
        const uint32_t rid = next_region_id++;
        for (std::size_t i = arm1_first; i < jump_idx; ++i) inst_scope[i] = arm1_scope;
        for (std::size_t i = arm2_first; i <= arm2_last; ++i) inst_scope[i] = arm2_scope;

        // Replace Arm 1's closing `bra JOIN` in place with `sync {T, JOIN}`.
        ir.insts[jump_idx] = make_sync(br, {t_label, join_label});
        orig_text[jump_idx] = orig_text[br];
        inst_scope[jump_idx] = scope.id;
        inst_lowered[jump_idx] = true;
        inst_region[jump_idx] = rid;

        // Insert Arm 2's closing `sync {JOIN}` right before JOIN:.
        std::vector<bool> private_to_arm2(ir.labels.size(), false);
        for (std::size_t k = 0; k < ir.labels.size(); ++k) {
            if (ir.labels[k].instruction_index == j_idx && static_cast<int32_t>(k) != join_label) {
                private_to_arm2[k] = label_private_to_range(static_cast<int32_t>(k), arm2_first, arm2_last);
            }
        }
        insert_inst(j_idx, make_sync(br, {join_label}), scope.id, true, rid, orig_text[br], [&](int32_t lbl) {
            const auto u = static_cast<std::size_t>(lbl);
            return u < private_to_arm2.size() && private_to_arm2[u];
        });

        // Insert `ssy JOIN` before `@p bra T` (existing labels at `br` stay at `ssy`).
        inst_lowered[br] = true;
        inst_region[br] = rid;
        insert_inst(br, make_ssy(br, join_label), scope.id, true, rid, orig_text[br],
            [](int32_t) { return true; });

        // Both jump_idx and j_idx shifted by +1 from inserting `ssy` at `br`.
        Scope s_arm1{arm1_scope, scope.depth + 2, jump_idx + 1};
        Scope s_arm2{arm2_scope, scope.depth + 1, j_idx + 1};
        open_scopes.push_back(&s_arm2);
        lower_scope(s_arm1);
        open_scopes.pop_back();
        lower_scope(s_arm2);
    }

    void lower_shape1(const Scope& scope, const Cfg& cfg, const BlockLoops& loops, std::size_t br, std::size_t j_idx) {
        const int32_t join_label = ir.insts[br].target_label;
        const bool empty_arm = j_idx == br + 1;
        const std::size_t arm_first = br + 1;
        const std::size_t arm_last = empty_arm ? br : j_idx - 1;

        if (!empty_arm) {
            for (std::size_t i = arm_first; i <= arm_last; ++i) {
                if (inst_scope[i] != scope.id) {
                    if (ir.insts[i].opcode == Opcode::sync && inst_lowered[i]) {
                        refuse_shape(i, "leaves more than one divergent region at once");
                    }
                    refuse_shape(br, "is not one of the four per-lane branch shapes");
                }
                check_split_instruction(i);
            }
            for (std::size_t v = arm_first; v <= arm_last; ++v) {
                for (const auto u : cfg.predecessors[v]) {
                    if (!loops.reachable[cfg.block_of[u]]) continue;
                    if ((u >= arm_first && u <= arm_last) || (u == br && v == arm_first)) continue;
                    refuse_shape(u, "branches into the middle of a divergent arm (for line " +
                        std::to_string(ir.insts[br].line) + ")");
                }
            }
            for (std::size_t u = arm_first; u <= arm_last; ++u) {
                const auto& u_inst = ir.insts[u];
                for (const auto s : cfg.successors[u]) {
                    if (s >= arm_first && s <= arm_last) continue;
                    if (s == j_idx) {
                        const bool taken_to_j = is_branch(u_inst.opcode) && ir.target_of(u_inst) == j_idx;
                        if (!taken_to_j && u == arm_last && u_inst.opcode != Opcode::sync) continue;
                        if (taken_to_j && u_inst.target_label != join_label &&
                            label_private_to_range(u_inst.target_label, arm_first, arm_last)) {
                            continue;
                        }
                    }
                    refuse_shape(u, "leaves more than one divergent region at once");
                }
            }
        }

        check_depth(br, scope.depth + 2);

        const int32_t arm_scope = next_scope_id++;
        const uint32_t rid = next_region_id++;
        if (!empty_arm) {
            for (std::size_t i = arm_first; i <= arm_last; ++i) inst_scope[i] = arm_scope;
        }

        // Insert `S: sync {JOIN}` right before JOIN:, keeping private arm labels at S:.
        std::vector<bool> private_to_arm(ir.labels.size(), false);
        if (!empty_arm) {
            for (std::size_t k = 0; k < ir.labels.size(); ++k) {
                if (ir.labels[k].instruction_index == j_idx && static_cast<int32_t>(k) != join_label) {
                    private_to_arm[k] = label_private_to_range(static_cast<int32_t>(k), arm_first, arm_last);
                }
            }
        }
        insert_inst(j_idx, make_sync(br, {join_label}), scope.id, true, rid, orig_text[br], [&](int32_t lbl) {
            const auto u = static_cast<std::size_t>(lbl);
            return u < private_to_arm.size() && private_to_arm[u];
        });
        const int32_t sync_label = fresh_label("_qtxc_s", j_idx);
        ir.insts[br].target_label = sync_label;
        inst_lowered[br] = true;
        inst_region[br] = rid;

        // Insert `ssy JOIN` before `@p bra S` (existing labels at `br` stay at `ssy`).
        insert_inst(br, make_ssy(br, join_label), scope.id, true, rid, orig_text[br],
            [](int32_t) { return true; });

        if (!empty_arm) {
            Scope s_arm{arm_scope, scope.depth + 2, j_idx + 1};
            lower_scope(s_arm);
        }
    }

    void lower_acyclic(const Scope& scope, const Cfg& cfg, const BlockLoops& loops, std::size_t br) {
        const std::size_t t_idx = ir.target_of(ir.insts[br]);
        if (t_idx <= br) {
            check_dangling_eof(br + 1);
            if (scope.id != 0 && !in_scope_or_exit(scope, t_idx)) {
                refuse_shape(br, "leaves more than one divergent region at once");
            }
            refuse_shape(br, "is not one of the four per-lane branch shapes");
        }
        if (!in_scope_or_exit(scope, t_idx)) {
            refuse_shape(br, "leaves more than one divergent region at once");
        }
        if (t_idx > br + 1 && ir.insts[t_idx - 1].opcode == Opcode::bra && !ir_has_mask(ir.insts[t_idx - 1])) {
            const std::size_t j_idx = ir.target_of(ir.insts[t_idx - 1]);
            if (j_idx > t_idx) {
                lower_shape2(scope, cfg, loops, br, t_idx, j_idx);
                return;
            }
            if (j_idx < br + 1) check_dangling_eof(t_idx);
        }
        lower_shape1(scope, cfg, loops, br, t_idx);
    }

    void lower_scope(Scope& scope) {
        open_scopes.push_back(&scope);
        for (;;) {
            const auto cfg = build_cfg(ir);
            const auto loops = analyze_loops(cfg);

            // Identify outermost unlowered divergent loops entirely inside `scope`.
            std::vector<int32_t> outermost_loop(cfg.blocks.size(), -1);
            std::vector<uint32_t> best_depth(cfg.blocks.size(), std::numeric_limits<uint32_t>::max());
            for (std::size_t li = 0; li < loops.loops.size(); ++li) {
                const auto& loop = loops.loops[li];
                std::vector<bool> in_loop(cfg.blocks.size(), false);
                bool all_in_scope = true;
                for (const auto b : loop.blocks) {
                    in_loop[b] = true;
                    for (std::size_t i = cfg.blocks[b].first; i <= cfg.blocks[b].last; ++i) {
                        if (inst_scope[i] != scope.id) { all_in_scope = false; break; }
                    }
                    if (!all_in_scope) break;
                }
                if (!all_in_scope) continue;
                bool has_per_lane_exit = false;
                for (const auto b : loop.blocks) {
                    const auto last = cfg.blocks[b].last;
                    if (!is_per_lane_bra(ir.insts[last]) || inst_lowered[last]) continue;
                    for (const auto succ_inst : cfg.successors[last]) {
                        if (!in_loop[cfg.block_of[succ_inst]]) { has_per_lane_exit = true; break; }
                    }
                    if (has_per_lane_exit) break;
                }
                if (!has_per_lane_exit) continue;
                for (const auto b : loop.blocks) {
                    if (loop.depth < best_depth[b]) {
                        best_depth[b] = loop.depth;
                        outermost_loop[b] = static_cast<int32_t>(li);
                    }
                }
            }

            bool progress = false;
            for (std::size_t i = 0; i < ir.insts.size(); ++i) {
                if (inst_scope[i] != scope.id) continue;
                const auto b = cfg.block_of[i];
                if (!loops.reachable[b]) continue;
                if (outermost_loop[b] >= 0) {
                    lower_loop(scope, cfg, loops, loops.loops[static_cast<std::size_t>(outermost_loop[b])]);
                    progress = true;
                    break;
                }
                if (is_per_lane_bra(ir.insts[i]) && !inst_lowered[i]) {
                    lower_acyclic(scope, cfg, loops, i);
                    progress = true;
                    break;
                }
            }
            if (!progress) break;
        }
        open_scopes.pop_back();
    }
};

} // namespace

namespace qtxc_internal {

void lower_divergence(IrProgram& ir, const DeviceProfile& profile) {
    if (profile.core_divergence_stack_entries == 0) return;
    bool has_per_lane_branch = false;
    for (const auto& inst : ir.insts) {
        if (inst.opcode == Opcode::ssy || inst.opcode == Opcode::sync) return;
        if (is_per_lane_bra(inst)) has_per_lane_branch = true;
    }
    if (!has_per_lane_branch) return;

    DivergenceLowerer lowerer(ir, profile);
    Scope root{0, 0, std::nullopt};
    lowerer.lower_scope(root);
}

} // namespace qtxc_internal
} // namespace nanosm
