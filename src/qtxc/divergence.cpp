// Divergence lowering (src/qtxc/). An author writes per-lane branches (`@p bra L`) and no
// `ssy` / `sync`; this pass finds the four shapes such branches may make and writes the
// stack operations (docs/qtx.md "Per-lane branches"; kernels/diverge.qtx is one by hand):
//
//   if                   @p bra JOIN / arm / JOIN:
//                        -> ssy JOIN / @p bra S / arm / S: sync / JOIN:
//   if / else            @p bra T / arm / bra JOIN / T: arm / JOIN:
//                        -> ssy JOIN / @p bra T / arm / sync / T: arm / sync / JOIN:
//   loop, bottom test    HEAD: body / @p bra HEAD / DONE:
//                        -> ssy DONE (on the way in) / HEAD: body / @p bra HEAD / sync / DONE:
//   loop, top or middle  HEAD: .. / @p bra DONE / .. / bra HEAD / DONE:
//                        -> ssy DONE (on the way in) / HEAD: .. / @!p bra B / sync / B: .. / bra HEAD / DONE:
//
// A loop may have several ways out, of both kinds, all to one place; it has one way in. The
// shapes nest. Anything else is refused with the author's line.
//
// Three steps: recognise a tree of regions on the author's instructions, which are not
// touched; check the divergence stack depth the tree needs; write the lowered instructions
// once. Every inserted `sync` carries the exact places it can go (IrInst::sync_labels).

#include "qtxc/internal.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nanosm {
namespace {

bool is_per_lane_bra(const IrInst& inst) { return inst.opcode == Opcode::bra && inst.predicate != pred_pt; }

bool is_jump(const IrInst& inst) { return is_branch(inst.opcode) && !ir_has_mask(inst); }

std::string format_written(const IrProgram& ir, const IrInst& inst) {
    if (!ir_has_mask(inst)) return inst.source;
    std::string pred = inst.predicate == pred_pt ? "PT"
        : inst.predicate < 7 ? "p" + std::to_string(inst.predicate)
        : "%" + ir.pred_regs.at(inst.predicate - pred_named_base).name;
    return std::string("@") + (inst.predicate_invert ? "!" : "") + pred + " " + inst.source;
}

[[noreturn]] void refuse_shape(const IrProgram& ir, std::size_t idx, const std::string& reason) {
    throw SimError("line " + std::to_string(ir.insts[idx].line) + ": '" + format_written(ir, ir.insts[idx]) + "' " +
        reason + "; write ssy / sync by hand for this shape (kernels/diverge.qtx)");
}

// Refuses an instruction that cannot run with only some lanes active.
void check_split_instruction(const IrProgram& ir, std::size_t idx) {
    const auto& inst = ir.insts[idx];
    if (inst.opcode == Opcode::halt) {
        if (inst.implicit_halt) {
            throw SimError("line " + std::to_string(inst.line) +
                ": end of file (implicit halt) cannot be reached where lanes may be split");
        }
        throw SimError("line " + std::to_string(inst.line) + ": 'halt' cannot run where lanes may be split");
    }
    if (requires_uniform_mask(inst.opcode)) {
        throw SimError("line " + std::to_string(inst.line) + ": '" + format_written(ir, inst) +
            "' requires every lane active and cannot run where lanes may be split");
    }
}

// For a branch about to be refused: if the code from `start` runs straight off the end of
// the file, saying that is plainer than naming a shape.
void check_dangling_eof(const IrProgram& ir, std::size_t start) {
    for (std::size_t i = start; i < ir.insts.size(); ++i) {
        if (ir.insts[i].opcode == Opcode::halt) {
            if (ir.insts[i].implicit_halt) check_split_instruction(ir, i);
            return;
        }
        if (transfers_control(ir.insts[i].opcode)) return;
    }
}

// True if some instruction in [first, last] refers to the label and none outside does.
bool label_private_to_range(const IrProgram& ir, int32_t lbl, std::size_t first, std::size_t last) {
    bool inside = false;
    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        if (!has_displacement(ir.insts[i].opcode) || ir.insts[i].target_label != lbl) continue;
        if (i >= first && i <= last) inside = true;
        else return false;
    }
    return inside;
}

// ---- The tree of regions. Instruction numbers are the author's throughout. ----

enum class Kind : uint8_t { kernel, if_then, if_else, loop };

// Where a region's ssy stands.
enum class Ssy : uint8_t {
    before,      // right before an instruction, after its labels, so whatever comes to that
                 // instruction runs the ssy first: an if's branch, or the one jump into a loop
    entry,       // at a loop's entry instruction, ahead of its labels: the line above (or the
                 // kernel's start) runs into the ssy, and the loop's own jumps to the entry
                 // pass it by (so does a branch to the entry in code that cannot be reached)
    entry_named, // the same, for a loop entered any other way (by a conditional jump; from a
                 // region that ends at the entry; by a branch of the region it sits in): what
                 // refers to the entry instruction from outside the loop is pointed at the ssy
};

struct LoopExit {
    std::size_t br = 0;       // a per-lane branch: one way stays in the loop, the other leaves
    bool taken_stays = false; // true: a bottom test, the taken lanes go round again
};

// A scope is a place regions sit in: the kernel (0), an if's arm, or a loop's body
// (region * 2), or the second arm of an if / else (region * 2 + 1).
uint32_t arm_scope(uint32_t region, bool second) { return region * 2 + (second ? 1u : 0u); }

struct Region {
    Kind kind = Kind::kernel;
    uint32_t scope = 0;                // the scope it sits in
    uint32_t depth = 0;                // divergence stack entries in use where it starts
    std::size_t br = 0;                // its per-lane branch (a loop's first way out); messages name it
    std::size_t jump = 0;              // if / else: the `bra JOIN` that closes the first arm
    std::size_t end = 0;               // where its lanes are together again: the join, or where a loop leaves to
    Ssy ssy = Ssy::before;
    std::size_t ssy_at = 0;            // the instruction the ssy goes in front of
    std::vector<LoopExit> exits = {};  // loop: its ways out
};

// ---- Step 1: recognise ----

struct Recognizer {
    const IrProgram& ir;
    const Cfg& cfg;
    const BlockLoops& loops;
    std::vector<Region> regions{Region{}};
    std::vector<uint32_t> scope; // per instruction: the innermost scope recognised around it so far
    std::vector<uint32_t> owner; // per instruction: the finished region it is inside, or the region it is a
                                 // branch of (an if's branch, a loop's way out); 0 if neither
    std::vector<bool> loop_exit; // per instruction: a way out of a recognised loop (in whose body scope it stays)

    Recognizer(const IrProgram& program, const Cfg& c, const BlockLoops& l)
        : ir(program), cfg(c), loops(l), scope(program.insts.size(), 0), owner(program.insts.size(), 0),
          loop_exit(program.insts.size(), false) {}

    // An if holds two stack entries while its first arm runs and one while its second does;
    // a loop holds one while its body runs.
    uint32_t add(Region r) {
        const auto& outer = regions[r.scope / 2];
        r.depth = outer.depth + (outer.kind == Kind::kernel ? 0 : outer.kind == Kind::loop || r.scope % 2 == 1 ? 1 : 2);
        regions.push_back(std::move(r));
        return static_cast<uint32_t>(regions.size() - 1);
    }

    // True if `t` is one of scope `s`'s own instructions (not inside a region already
    // recognised in it), or the instruction where the arm that is `s` ends.
    bool reaches(uint32_t s, std::optional<std::size_t> arm_end, std::size_t t) const {
        return scope[t] == s || arm_end == t;
    }

    bool in_loop(const BlockLoop& loop, std::size_t inst) const {
        for (auto id = loops.loop_id[cfg.block_of[inst]]; id != 0; id = loops.loops[id - 1].parent) {
            if (id == loop.id) return true;
        }
        return false;
    }

    std::vector<std::size_t> members(const BlockLoop& loop) const {
        std::vector<std::size_t> body;
        for (std::size_t i = 0; i < ir.insts.size(); ++i) {
            if (in_loop(loop, i)) body.push_back(i);
        }
        return body;
    }

    // A loop is lowered when lanes can leave it one by one: some way out of it is a per-lane
    // branch. It is lowered from the scope that holds all of it. (That scope may be its own
    // body, once it is recognised; its ways out are marked by then, and it is not taken again.)
    bool lowered_from(const BlockLoop& loop, uint32_t s) const {
        bool lanes_leave = false;
        for (const auto u : members(loop)) {
            if (scope[u] != s) return false;
            lanes_leave = lanes_leave || (is_per_lane_bra(ir.insts[u]) && !loop_exit[u] &&
                std::any_of(cfg.successors[u].begin(), cfg.successors[u].end(),
                    [&](std::size_t t) { return !in_loop(loop, t); }));
        }
        return lanes_leave;
    }

    void recognize_loop(uint32_t s, std::optional<std::size_t> arm_end, const BlockLoop& loop) {
        const auto body = members(loop);
        Region r{.kind = Kind::loop, .scope = s};

        // Lanes are split everywhere in the loop.
        for (const auto u : body) check_split_instruction(ir, u);

        // A way out is a per-lane branch: not `@!PT bra` (the one other instruction that can
        // go two ways here), and not a branch that leaves a loop within this one as well.
        for (const auto u : body) {
            for (const auto t : cfg.successors[u]) {
                if (in_loop(loop, t)) continue;
                if (!is_per_lane_bra(ir.insts[u])) refuse_shape(ir, u, "is not one of the four per-lane branch shapes");
                if (loops.loop_id[cfg.block_of[u]] != loop.id) {
                    refuse_shape(ir, u, "leaves more than one divergent region at once");
                }
                r.exits.push_back({u, in_loop(loop, ir.target_of(ir.insts[u]))});
            }
        }
        r.br = r.exits.front().br;

        // One way in: the kernel's start, one instruction outside the loop, or one region
        // (an if that ends at the loop's entry arrives by several edges and is one way in).
        const auto entry_block = loop.entries.front();
        const auto entry = cfg.blocks[entry_block].first;
        std::vector<std::size_t> ways_in;
        for (const auto p : cfg.blocks[entry_block].preds) {
            const auto u = cfg.blocks[p].last;
            if (!loops.reachable[p] || in_loop(loop, u)) continue;
            const bool counted = owner[u] != 0 && std::any_of(ways_in.begin(), ways_in.end(),
                [&](std::size_t w) { return owner[w] == owner[u]; });
            if (!counted) ways_in.push_back(u);
        }
        if (loop.entries.size() != 1 || ways_in.size() + (entry_block == 0 ? 1 : 0) != 1) {
            refuse_shape(ir, r.br, "leaves a loop with more than one way in");
        }

        // All the ways out leave to one place.
        const auto leaves_to = [&](const LoopExit& ex) {
            return ex.taken_stays ? ex.br + 1 : ir.target_of(ir.insts[ex.br]);
        };
        r.end = leaves_to(r.exits.front());
        for (const auto& ex : r.exits) {
            if (leaves_to(ex) == r.end) continue;
            // A halt among the loop's lines, reached by some lanes while others go round
            // again, is the plainer thing to name.
            for (const auto& other : r.exits) {
                const auto t = leaves_to(other);
                if (ir.insts[t].opcode == Opcode::halt && t >= body.front() && t <= body.back()) {
                    check_split_instruction(ir, t);
                }
            }
            refuse_shape(ir, ex.br, "leaves a loop to a different target than line " +
                std::to_string(ir.insts[r.br].line) + " ('" + format_written(ir, ir.insts[r.br]) + "')");
        }
        // Inside another region, that place is one of the region's own instructions or the
        // end of its arm. (Not asked at kernel level, where a loop may leave to the entry of
        // a loop recognised before it.)
        if (s != 0 && !reaches(s, arm_end, r.end)) {
            refuse_shape(ir, r.br, "leaves more than one divergent region at once");
        }

        // The ssy runs once, on the way in. `way_in`: the way in, when it is one instruction.
        const IrInst* way_in = !ways_in.empty() && owner[ways_in.front()] == 0 ? &ir.insts[ways_in.front()] : nullptr;
        if (way_in != nullptr && is_jump(*way_in)) {
            r.ssy_at = ways_in.front();
        } else {
            // At the entry, where the loop's own code must not fall into it.
            if (entry > 0 && in_loop(loop, entry - 1) && !is_jump(ir.insts[entry - 1])) {
                refuse_shape(ir, r.br, "leaves a loop whose entry cannot hold an ssy");
            }
            const bool falls_in = ways_in.empty() ||
                (way_in != nullptr && !(is_branch(way_in->opcode) && ir.target_of(*way_in) == entry));
            r.ssy = falls_in ? Ssy::entry : Ssy::entry_named;
            r.ssy_at = entry;
        }

        const uint32_t id = add(std::move(r));
        for (const auto u : body) scope[u] = arm_scope(id, false);
        for (const auto& ex : regions[id].exits) {
            loop_exit[ex.br] = true;
            owner[ex.br] = id;
        }
        recognize_scope(arm_scope(id, false), std::nullopt);
        for (const auto u : body) owner[u] = id;
    }

    // An arm is the instructions [first, stop) that one group of lanes runs alone; its lanes
    // stop at `stop`. For the first arm of an if / else that is the `bra JOIN`, which belongs
    // to the if and is reached only from the arm: [first, past) takes it in. For an arm
    // that stops at the join, past == stop.
    struct Arm {
        std::size_t first = 0;
        std::size_t stop = 0;
        std::size_t past = 0;
    };

    void check_arms(uint32_t s, std::size_t br, const std::vector<Arm>& arms) const {
        // Nothing in an arm is another region's already.
        for (const auto& arm : arms) {
            for (std::size_t i = arm.first; i < arm.past; ++i) {
                if (loop_exit[i]) refuse_shape(ir, i, "leaves more than one divergent region at once");
                if (scope[i] != s) refuse_shape(ir, br, "is not one of the four per-lane branch shapes");
            }
        }
        // Lanes are split everywhere in an arm.
        for (const auto& arm : arms) {
            for (std::size_t i = arm.first; i < arm.stop; ++i) check_split_instruction(ir, i);
        }
        // The way in is from the branch, at the top.
        for (const auto& arm : arms) {
            for (std::size_t i = arm.first; i < arm.past; ++i) {
                for (const auto u : cfg.predecessors[i]) {
                    if (!loops.reachable[cfg.block_of[u]] || (u >= arm.first && u < arm.past)) continue;
                    if (u == br && i == arm.first) continue;
                    refuse_shape(ir, u, "branches into the middle of a divergent arm (for line " +
                        std::to_string(ir.insts[br].line) + ")");
                }
            }
        }
        // The way out is at the bottom: into the closing jump; or to the join, by running off
        // the last line or by a branch to a label on the join that only this arm uses.
        for (const auto& arm : arms) {
            for (std::size_t u = arm.first; u < arm.stop; ++u) {
                const auto& inst = ir.insts[u];
                const bool branches_out = is_branch(inst.opcode) && ir.target_of(inst) == arm.stop;
                const bool may = arm.past > arm.stop || !branches_out ||
                    label_private_to_range(ir, inst.target_label, arm.first, arm.stop - 1);
                for (const auto t : cfg.successors[u]) {
                    if ((t >= arm.first && t < arm.stop) || (t == arm.stop && may)) continue;
                    refuse_shape(ir, u, "leaves more than one divergent region at once");
                }
            }
        }
    }

    void recognize_if(uint32_t s, std::optional<std::size_t> arm_end, std::size_t br) {
        Region r{.kind = Kind::if_then, .scope = s, .br = br, .end = ir.target_of(ir.insts[br]), .ssy_at = br};
        if (r.end <= br) { // backward, and not a loop's way out
            check_dangling_eof(ir, br + 1);
            refuse_shape(ir, br, "is not one of the four per-lane branch shapes");
        }
        if (!reaches(s, arm_end, r.end)) refuse_shape(ir, br, "leaves more than one divergent region at once");

        // An if / else: the instruction before the branch's target T is `bra JOIN`, JOIN past T.
        std::vector<Arm> arms{{br + 1, r.end, r.end}};
        const std::size_t else_at = r.end;
        if (else_at > br + 1 && ir.insts[else_at - 1].opcode == Opcode::bra && is_jump(ir.insts[else_at - 1])) {
            const std::size_t join = ir.target_of(ir.insts[else_at - 1]);
            if (join > else_at) {
                if (!reaches(s, arm_end, join)) {
                    refuse_shape(ir, else_at - 1, "leaves more than one divergent region at once");
                }
                r.kind = Kind::if_else;
                r.jump = else_at - 1;
                r.end = join;
                arms = {{br + 1, r.jump, r.jump + 1}, {else_at, join, join}};
            } else if (join <= br) {
                check_dangling_eof(ir, else_at);
            }
        }
        check_arms(s, br, arms);

        const uint32_t id = add(std::move(r));
        owner[br] = id;
        for (std::size_t k = 0; k < arms.size(); ++k) {
            std::fill(scope.begin() + arms[k].first, scope.begin() + arms[k].stop, arm_scope(id, k == 1));
        }
        for (std::size_t k = 0; k < arms.size(); ++k) recognize_scope(arm_scope(id, k == 1), arms[k].stop);
        std::fill(owner.begin() + br, owner.begin() + regions[id].end, id);
    }

    // Recognises the regions that sit directly in scope `s`, in the author's order; each
    // recognises what sits inside it. `arm_end`: where the arm ends, if `s` is an if's arm.
    void recognize_scope(uint32_t s, std::optional<std::size_t> arm_end) {
        for (std::size_t i = 0; i < ir.insts.size(); ++i) {
            if (scope[i] != s || !loops.reachable[cfg.block_of[i]]) continue;
            // `loops.loops` lists a loop before the loops inside it.
            const auto loop = std::find_if(loops.loops.begin(), loops.loops.end(),
                [&](const BlockLoop& l) { return in_loop(l, i) && lowered_from(l, s); });
            if (loop != loops.loops.end()) recognize_loop(s, arm_end, *loop);
            else if (is_per_lane_bra(ir.insts[i]) && !loop_exit[i]) recognize_if(s, arm_end, i);
        }
    }
};

// ---- Step 2: check the stack depth ----

// Every region needs two entries at its deepest: an if's ssy and its branch; a loop's ssy
// and, for a moment as lanes leave, a way out's branch.
void check_depth(const IrProgram& ir, const DeviceProfile& profile, const std::vector<Region>& regions) {
    for (std::size_t id = 1; id < regions.size(); ++id) {
        const auto& r = regions[id];
        if (r.depth + 2 <= profile.core_divergence_stack_entries) continue;
        throw SimError("line " + std::to_string(ir.insts[r.br].line) + ": '" + format_written(ir, ir.insts[r.br]) +
            "' needs divergence stack depth " + std::to_string(r.depth + 2) +
            ", past this device profile's " + std::to_string(profile.core_divergence_stack_entries) +
            " (core.divergence_stack_entries)");
    }
}

// ---- Step 3: write the lowered instructions ----
//
// In front of an author's instruction i there may now stand, in this order:
//     the closing sync of each if that ends at i, innermost first;
//     the ssy of a loop whose entry i is (Ssy::entry, Ssy::entry_named);
//     and, at i's labels, the ssy of an if whose branch i is, or of a loop that the jump i
//     enters (Ssy::before).
// A reference to i (an author's branch, an inserted ssy, a target of an inserted sync)
// means one of them, by where it is made from:
//     inside the last arm of an if that ends at i: that if's closing sync (the innermost);
//     else, outside a loop whose Ssy::entry_named stands at i: that ssy;
//     else i's labels.
// Author labels stay on their instructions. An inserted instruction that is referred to
// gets a label named after the author's label in the reference.

// An ssy or sync written for the per-lane branch `br`.
IrInst inserted(
    const IrProgram& ir, std::size_t br, Opcode opcode, int32_t target_label, std::vector<int32_t> sync_labels) {
    IrInst inst;
    inst.opcode = opcode;
    inst.target_label = target_label;
    inst.sync_labels = std::move(sync_labels);
    inst.line = ir.insts[br].line;
    inst.source = ir.insts[br].source;
    inst.note = (opcode == Opcode::ssy ? "qtxc: reconverge branch on line " : "qtxc: sync for branch on line ") +
        std::to_string(ir.insts[br].line);
    return inst;
}

void emit(IrProgram& ir, const std::vector<Region>& regions, const std::vector<uint32_t>& scope) {
    const std::size_t n = ir.insts.size();
    const auto label = [&](int32_t k) -> AssemblyLabel& { return ir.labels[static_cast<std::size_t>(k)]; };

    std::unordered_set<std::string> names;
    for (const auto& l : ir.labels) names.insert(l.name);
    for (const auto& [name, _] : ir.constants) names.insert(name);
    for (const auto& s : ir.sections) names.insert(s.name);
    for (const auto& o : ir.objects) names.insert(o.name);
    const auto invent = [&](int32_t after, const char* what, std::size_t at) {
        const std::string base = label(after).name + "_" + what;
        std::string name = base;
        for (uint32_t k = 1; !names.insert(name).second; ++k) name = base + "_" + std::to_string(k);
        ir.labels.push_back({std::move(name), at});
        return static_cast<int32_t>(ir.labels.size() - 1);
    };

    struct Site {
        std::vector<uint32_t> closes = {}; // ifs that end here, innermost first
        uint32_t enters = 0;               // loop whose ssy stands at this, its entry
        uint32_t opens = 0;                // region whose ssy goes right before this instruction
        uint32_t closes_first_arm = 0;     // if / else whose `bra JOIN` this is
        const LoopExit* way_out = nullptr; // set if this is a loop's way out
    };
    std::vector<Site> site(n);
    std::vector<int32_t> first_label(n + 1, -1); // the first of the author's labels on each instruction
    for (std::size_t k = ir.labels.size(); k-- > 0;) {
        first_label[ir.labels[k].instruction_index] = static_cast<int32_t>(k);
    }
    // A label on each region's end, for its ssy and syncs to name: the one its own branch
    // names; for a loop left only by falling out of bottom tests, any label there, or a new one.
    std::vector<int32_t> end_label(regions.size(), -1);
    for (auto id = static_cast<uint32_t>(regions.size()); id-- > 1;) {
        const auto& r = regions[id];
        (r.ssy == Ssy::before ? site[r.ssy_at].opens : site[r.ssy_at].enters) = id;
        if (r.kind == Kind::loop) {
            for (const auto& ex : r.exits) {
                site[ex.br].way_out = &ex;
                if (!ex.taken_stays && end_label[id] < 0) end_label[id] = ir.insts[ex.br].target_label;
            }
            if (end_label[id] < 0) end_label[id] = first_label[r.end];
            if (end_label[id] < 0) end_label[id] = invent(ir.insts[r.br].target_label, "done", r.end);
        } else {
            site[r.end].closes.push_back(id);
            if (r.kind == Kind::if_else) site[r.jump].closes_first_arm = id;
            end_label[id] = ir.insts[r.kind == Kind::if_else ? r.jump : r.br].target_label;
        }
    }
    // Labels below this are on an author's instruction, by its old number until the end.
    const std::size_t on_author_instructions = ir.labels.size();

    std::vector<IrInst> out;
    std::vector<uint32_t> from;                         // the scope each output instruction refers from
    std::vector<std::size_t> now(n + 1, 0);             // where each author instruction's labels are in `out`
    std::vector<std::size_t> stands(regions.size(), 0); // where an if's closing sync / a loop's entry ssy is in `out`
    const auto put = [&](IrInst inst, uint32_t s) {
        out.push_back(std::move(inst));
        from.push_back(s);
    };
    const auto put_ssy = [&](uint32_t id) {
        put(inserted(ir, regions[id].br, Opcode::ssy, end_label[id], {}), regions[id].scope);
    };
    for (std::size_t i = 0; i < n; ++i) {
        const auto& at = site[i];
        for (const auto id : at.closes) {
            stands[id] = out.size();
            put(inserted(ir, regions[id].br, Opcode::sync, -1, {end_label[id]}), regions[id].scope);
        }
        if (at.enters != 0) {
            stands[at.enters] = out.size();
            put_ssy(at.enters);
        }
        now[i] = out.size();
        if (at.opens != 0) put_ssy(at.opens);

        IrInst inst = ir.insts[i];
        if (at.closes_first_arm != 0) {
            // The first arm of an if / else is done: its sync goes on to the second arm, then the join.
            const auto& r = regions[at.closes_first_arm];
            put(inserted(ir, r.br, Opcode::sync, -1, {ir.insts[r.br].target_label, inst.target_label}), r.scope);
        } else if (at.way_out != nullptr) {
            // A way out of a loop: the lanes that stay branch on, the others wait in the sync.
            int32_t stay = inst.target_label;
            if (!at.way_out->taken_stays) {
                stay = invent(inst.target_label, "stay", 0);
                inst.predicate_invert = !inst.predicate_invert;
                inst.target_label = stay;
            }
            put(std::move(inst), scope[i]);
            put(inserted(ir, i, Opcode::sync, -1, {stay, end_label[scope[i] / 2]}), scope[i]);
            if (!at.way_out->taken_stays) label(stay).instruction_index = out.size();
        } else {
            // An if's branch goes to its closing sync: it refers to the join from inside the arm.
            const bool one_arm_if = at.opens != 0 && regions[at.opens].kind == Kind::if_then;
            put(std::move(inst), one_arm_if ? arm_scope(at.opens, false) : scope[i]);
        }
    }
    now[n] = out.size();

    // Point each reference at the right one of the instructions now standing at its target.
    const auto within = [&](uint32_t s, uint32_t outer) {
        while (s != outer && s / 2 != 0) s = regions[s / 2].scope;
        return s == outer;
    };
    std::vector<int32_t> label_on(regions.size(), -1); // the label invented for the instruction at stands[id]
    const auto landing = [&](uint32_t s, int32_t written) {
        if (written < 0 || static_cast<std::size_t>(written) >= on_author_instructions) return written;
        const auto& at = site[label(written).instruction_index];
        const auto on = [&](uint32_t id, int32_t after, const char* what) {
            if (label_on[id] < 0) label_on[id] = invent(after, what, stands[id]);
            return label_on[id];
        };
        for (const auto id : at.closes) {
            if (within(s, arm_scope(id, regions[id].kind == Kind::if_else))) return on(id, end_label[id], "sync");
        }
        if (at.enters != 0 && regions[at.enters].ssy == Ssy::entry_named && !within(s, arm_scope(at.enters, false))) {
            return on(at.enters, written, "entry");
        }
        return written;
    };
    for (std::size_t p = 0; p < out.size(); ++p) {
        if (has_displacement(out[p].opcode)) out[p].target_label = landing(from[p], out[p].target_label);
        for (auto& target : out[p].sync_labels) target = landing(from[p], target);
    }
    for (std::size_t k = 0; k < on_author_instructions; ++k) {
        ir.labels[k].instruction_index = now[ir.labels[k].instruction_index];
    }
    ir.insts = std::move(out);
}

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

    const auto cfg = build_cfg(ir);
    const auto loops = analyze_loops(cfg);
    Recognizer recognizer(ir, cfg, loops);
    recognizer.recognize_scope(0, std::nullopt);
    check_depth(ir, profile, recognizer.regions);
    emit(ir, recognizer.regions, recognizer.scope);
}

} // namespace qtxc_internal
} // namespace nanosm
