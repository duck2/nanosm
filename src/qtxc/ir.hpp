#pragma once

// Internal compiler IR and shared CFG / dataflow structures for src/qtxc/.
//
// QTX parses into IrProgram: register operands are 32-bit virtual IDs, branch
// and ssy targets are symbolic label indices into IrProgram::labels, and
// per-instruction metadata (source line, notes, written immediate text,
// launch-flag mask, constant-load marker) lives on IrInst. Register allocation
// operates on IrProgram, inserts bank-conflict copies as IR instructions, and
// lowers to AssemblyProgram with physical 8-bit registers, resolved byte
// displacements, and formatted assembly text.

#include "qtxc/qtxc.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdint.h>
#include <string>
#include <utility>
#include <vector>

namespace nanosm {
namespace qtxc_internal {

// Predicate operand encoding on IrInst:
//   0..6   physical p0..p6 (written p0..p6 or %p0..%p6)
//   7      PT (unmasked / always true)
//   8+id   named predicate ir.pred_regs[id]
inline constexpr uint32_t pred_pt = 7;
inline constexpr uint32_t pred_named_base = 8;

struct VReg {
    std::string name; // without the leading %
    uint32_t line = 0;
    std::string where; // instruction or directive that first named it
    int32_t group = -1;
    uint32_t member = 0;
    bool scratch = false; // inserted by qtxc for a bank-conflict copy
};

struct RegGroup {
    std::string stem;
    bool uniform = false;
    uint32_t first = 0; // first member's virtual ID in its file's list
    uint32_t size = 0;
    uint32_t line = 0;
};

struct IrInst {
    Opcode opcode{};
    uint32_t predicate = pred_pt;
    bool predicate_invert = false;
    std::array<uint32_t, 4> regs{}; // dst, src0, src1, src2 (virtual IDs)
    bool src1_uniform = false;
    int32_t imm = 0;
    int32_t target_label = -1; // index into IrProgram::labels for branches / ssy
    uint32_t line = 0;
    uint8_t named_flags = 0;   // launch-flag depbar mask for sections named on this line
    std::string source;        // line as written by the author (no mask), for diagnostics
    std::string note;          // assembly comment (bank copy or constant load)
    std::array<std::string, 2> imm_text{}; // written immediate(s) for asm emission (e.g. name, float, offset, mma A/B spacing)
    bool is_const_load = false;
    bool implicit_halt = false;            // true for the implicit halt appended at end of file
    bool global_fence = false;             // a nop written fence.g: it waits for the store counters only
    bool relaxed_arrival = false;          // an arrival written .relaxed: it waits for no stores or loads of the warp
    std::vector<int32_t> sync_labels;      // exact label targets for compiler-placed sync; empty for manual sync
};

struct IrProgram {
    uint32_t warps = 0;
    std::vector<std::pair<std::string, int32_t>> constants;
    std::vector<KernelSection> sections;
    std::vector<LaunchFlag> flags;
    std::vector<MemoryObject> objects;
    std::vector<AssemblyLabel> labels;
    std::vector<IrInst> insts;
    std::vector<VReg> vector_regs;
    std::vector<VReg> uniform_regs;
    std::vector<VReg> pred_regs;
    std::vector<RegGroup> groups;
    std::optional<uint32_t> const_reg; // virtual uniform ID of %qtxc_const, if used
    std::vector<std::string> warnings;
    uint32_t copies = 0;

    [[nodiscard]] std::size_t target_of(const IrInst& inst) const {
        return labels[static_cast<std::size_t>(inst.target_label)].instruction_index;
    }
};

inline bool ir_has_mask(const IrInst& inst) {
    return inst.predicate != pred_pt || inst.predicate_invert;
}

inline bool ir_is_divergent_branch(const IrInst& inst) {
    return inst.opcode == Opcode::bra && ir_has_mask(inst);
}

inline std::optional<uint32_t> ir_pred_destination(const IrInst& inst) {
    if (form_info(inst.opcode).operands[0].file == RegisterFile::predicate) return inst.regs[0];
    return std::nullopt;
}

// Compact bitset over virtual places / instructions for CFG dataflow.
struct BitSet {
    std::vector<uint64_t> words;
    explicit BitSet(std::size_t count = 0) : words((count + 63) / 64, 0) {}
    void set(std::size_t i) { words[i / 64] |= uint64_t{1} << (i % 64); }
    void clear(std::size_t i) { words[i / 64] &= ~(uint64_t{1} << (i % 64)); }
    [[nodiscard]] bool test(std::size_t i) const { return ((words[i / 64] >> (i % 64)) & 1) != 0; }
    bool merge(const BitSet& other) {
        bool changed = false;
        for (std::size_t w = 0; w < words.size(); ++w) {
            const auto next = words[w] | other.words[w];
            changed = changed || next != words[w];
            words[w] = next;
        }
        return changed;
    }
};

struct BasicBlock {
    std::size_t first = 0; // inclusive instruction index
    std::size_t last = 0;  // inclusive instruction index
    std::vector<std::size_t> succs;
    std::vector<std::size_t> preds;
};

// Shared control-flow graph over an instruction stream (IR or physical).
struct Cfg {
    std::size_t count = 0;
    std::vector<std::size_t> sync_targets;
    std::vector<std::vector<std::size_t>> successors;
    std::vector<std::vector<std::size_t>> predecessors;
    std::vector<bool> loop_heads;
    std::vector<uint32_t> loop_depths;
    std::vector<std::optional<std::pair<std::size_t, std::size_t>>> innermost_loops;
    std::vector<BasicBlock> blocks;
    std::vector<std::size_t> block_of;
};

struct BlockLoop {
    uint32_t id = 0;     // 1-based loop id (matches BlockLoops::loop_id)
    uint32_t depth = 0;  // nesting depth (1 = outermost)
    uint32_t parent = 0; // enclosing loop id, or 0 for outermost
    std::vector<std::size_t> blocks;  // basic blocks in this cyclic SCC
    std::vector<std::size_t> entries; // blocks in `blocks` entered from outside (or block 0)
};

// Reachability, reverse post-order, and nested cyclic-SCC loop analysis over Cfg::blocks.
struct BlockLoops {
    std::vector<bool> reachable;
    std::vector<std::size_t> rpo;
    std::vector<std::size_t> rpo_pos;
    // Innermost cyclic SCC containing each block (0 = outside all loops).
    std::vector<uint32_t> loop_id;
    std::vector<BlockLoop> loops;
    // Parallel to cfg.blocks[b].succs: greatest loop depth entered by this edge (0 = not a loop entry).
    std::vector<std::vector<uint32_t>> entry_depth;

    [[nodiscard]] uint32_t entry_depth_of(const Cfg& cfg, std::size_t pred, std::size_t succ) const {
        const auto& succs = cfg.blocks[pred].succs;
        for (std::size_t k = 0; k < succs.size(); ++k) {
            if (succs[k] == succ) return entry_depth[pred][k];
        }
        return 0;
    }
};

struct WrittenBefore {
    std::vector<bool> reached;
    std::vector<BitSet> in;
};

Cfg build_cfg(const IrProgram& ir);
Cfg build_cfg(
    const std::vector<Instruction>& instructions,
    const std::vector<std::vector<std::size_t>>* exact_sync = nullptr);
BlockLoops analyze_loops(const Cfg& cfg);
WrittenBefore written_before(const Cfg& cfg, const std::vector<BitSet>& writes, std::size_t places);

} // namespace qtxc_internal
} // namespace nanosm
