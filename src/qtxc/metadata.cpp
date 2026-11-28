// Instruction metadata for the toolchain (src/qtxc/): the opcode groups the
// scheduler, the assembler and the checks test for, where control may go
// from an instruction, and a program's register count. Which registers an instruction reads and writes is src/isa.hpp's, the
// timing of a read or a write src/timing.hpp's. Nothing here parses,
// schedules or refuses.

#include "qtxc/internal.hpp"

#include <algorithm>

namespace nanosm {
namespace qtxc_internal {

// bra and bra.uni: a target (a displacement) and a control transfer.
bool is_branch(Opcode opcode) {
    return opcode == Opcode::bra || opcode == Opcode::bra_uni;
}

// Where control may go somewhere other than the next instruction: the
// branches, and sync, whose implicit edge
// goes to the pc of the entry it pops: a divergent bra's target or an ssy's
// label (the instruction after the sync when that is the pc). The
// scheduler drains at each of them.
bool transfers_control(Opcode opcode) {
    return is_branch(opcode) || opcode == Opcode::sync;
}

// The instructions whose immediate is a displacement to a label: the
// branches and ssy (its label).
bool has_displacement(Opcode opcode) {
    return is_branch(opcode) || opcode == Opcode::ssy;
}

// The pcs a sync may go to: every label an ssy or a bra with a predicate
// names (it pops whichever entry is on top).
std::vector<std::size_t> sync_targets(const std::vector<Instruction>& instructions) {
    std::vector<std::size_t> targets;
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        const auto& inst = instructions[index];
        if (inst.opcode == Opcode::ssy || is_divergent_branch(inst)) {
            targets.push_back(static_cast<std::size_t>(static_cast<int64_t>(index) + 1 + inst.imm / 8));
        }
    }
    return targets;
}

// Where control may go from instruction `index` (`popped`: sync_targets).
// Every way a warp, or any of its lanes, goes on: a branch's target and,
// when a predicate makes it conditional (bra.uni) or a split (bra), the next
// instruction; a sync's every possible pop and the next instruction; halt
// nowhere; anything else the next.
std::vector<std::size_t> control_successors(
    const std::vector<Instruction>& instructions, std::size_t index, const std::vector<std::size_t>& popped) {
    const auto& inst = instructions[index];
    std::vector<std::size_t> result;
    const bool has_next = index + 1 < instructions.size();
    if (inst.opcode == Opcode::halt) return result;
    if (is_branch(inst.opcode)) {
        result.push_back(static_cast<std::size_t>(static_cast<int64_t>(index) + 1 + inst.imm / 8));
        if (has_write_mask(inst) && has_next) result.push_back(index + 1);
        return result;
    }
    if (inst.opcode == Opcode::sync) result = popped;
    if (has_next) result.push_back(index + 1);
    return result;
}

uint16_t register_count(const AssemblyProgram& program) {
    uint16_t count = 0;
    for (const auto& inst : program.instructions) {
        for (const auto reg : vector_sources(inst)) {
            count = std::max<uint16_t>(count, static_cast<uint16_t>(reg) + 1);
        }
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            count = std::max<uint16_t>(count, static_cast<uint16_t>(*dst + register_span(inst.opcode)));
        }
    }
    return count;
}

} // namespace qtxc_internal
} // namespace nanosm
