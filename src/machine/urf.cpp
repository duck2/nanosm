// The uniform register file: its read rounds and its write pipeline. Its cycle numbers and
// its edge convention are src/timing.hpp's.
// (Machine is one class, src/machine/machine.hpp. The list of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"
#include "machine/internal.hpp"

#include <algorithm>
#include <utility>

namespace nanosm {

// Whether the round counter's instruction has rounds still to start after the one it samples
// now. An instruction accepted now would sample its uniform registers in one of them.
bool Machine::urf_read_ports_held() const {
    const auto& rounds = urf_read_rounds_.cur();
    return rounds.has_value() && rounds->later_rounds != 0;
}

uint32_t Machine::uniform_at_next_sample(uint32_t warp, uint8_t reg) const {
    const auto& landing = urf_pipe_.cur().back();
    if (landing.has_value() && landing->warp == warp && !is_usetp(landing->instruction.opcode) &&
        landing->instruction.dst == reg && landing->value.has_value()) {
        return *landing->value;
    }
    return urf_.peek(0, urf_row(warp, reg))[0];
}

uint32_t Machine::read_urf(uint32_t warp, uint8_t reg, const char* tag) {
    if (reg >= config_.urf_registers) throw SimError("internal: uniform register " + std::to_string(reg) + " read");
    return urf_.read(0, urf_row(warp, reg), tag)[0];
}

// ===========================================================================
// The URF in the RF read stage
// ===========================================================================

// A round's uniform registers, in order, through the URF's read ports now. Counted for
// check_urf_round_reads.
std::vector<uint32_t> Machine::read_urf_round(Wires& w, uint32_t warp, const std::vector<uint8_t>& regs, const char* tag) {
    w.round_reads.urf += static_cast<uint32_t>(regs.size());
    std::vector<uint32_t> values;
    for (const auto reg : regs) values.push_back(read_urf(warp, reg, tag));
    return values;
}

// The URF write pipeline's stage 0 samples its operands: uniform arithmetic its uniform
// sources in operand order (a register named twice is one read). They latch in step_urf. An
// r2ur samples nothing here: its vector register is the RF read schedule's to read.
void Machine::sample_urf_pipe(Wires& w) {
    const auto& write = urf_pipe_.cur().front();
    if (!write.has_value()) return;
    const auto& inst = write->instruction;
    if (inst.opcode == Opcode::r2ur) return;
    const auto sources = uniform_sources(inst);
    w.round_reads.urf += static_cast<uint32_t>(rf_read_round(sources).size());
    std::vector<uint32_t> values;
    for (const auto reg : sources) values.push_back(read_urf(write->warp, reg, "URF read: uniform ALU sample"));
    w.urf_sample = std::move(values);
}

// The round counter's round now (src/timing.hpp uniform_read_rounds). A tma's words go to the
// TMA operand read (w.tma_sampled). An mma.async's later round joins its dispatch entry
// (w.dispatch_samples): its round 0 is the dispatch entry's own sample, not taken here.
void Machine::sample_urf_rounds(Wires& w) {
    const auto& rounds = urf_read_rounds_.cur();
    if (!rounds.has_value()) return;
    const auto& inst = rounds->header.instruction;
    const auto plan = uniform_read_rounds(inst);
    const auto& registers = plan.at(rounds->round);
    const auto warp = rounds->header.warp;
    if (is_tma_opcode(inst.opcode)) {
        TmaReadPair pair;
        pair.round = rounds->round;
        pair.last = rounds->later_rounds == 0;
        if (rounds->round == 0) pair.header = rounds->header;
        pair.words = read_urf_round(w, warp, registers, "URF read: a tma's round");
        w.tma_sampled = std::move(pair);
    } else if (rounds->round > 0) {
        std::size_t first = 0;
        for (uint32_t round = 0; round < rounds->round; ++round) first += plan[round].size();
        w.dispatch_samples.push_back(
            {rounds->round, first, warp, read_urf_round(w, warp, registers, "URF read: an mma.async's later round")});
    }
}

// After the read stage: the URF's samples this cycle, the memory queues' sample
// (sample_newest) included, fit its read ports.
void Machine::check_urf_round_reads(const Wires& w) const {
    auto reads = w.round_reads.urf;
    if (w.queue_sample.has_value()) reads += static_cast<uint32_t>(w.queue_sample->uniform_operands.size());
    if (reads > urf_read_ports) {
        throw SimError("internal: the URF sampled " + std::to_string(reads) + " uniform registers at cycle " +
            std::to_string(cycle_) + " (it has " + std::to_string(urf_read_ports) + " read ports)");
    }
}

// ===========================================================================
// The URF write pipeline (src/timing.hpp, UrfWrite in src/machine/machine.hpp)
// ===========================================================================

// The write in stage urf.issue_to_port_cycles - 1 is presented at the URF write port now. A
// usetp presents its predicate to the predicate file at the uniform ALU's output
// (src/timing.hpp issue_to_usetp_port), the same bit to each active lane. The write in the
// last stage is at the RAM now (land_urf_write).
void Machine::urf_ram_stage(Wires& w) {
    const auto& pipe = urf_pipe_.cur();
    if (const auto& usetp = pipe.at(issue_to_usetp_port(config_) - 1);
        usetp.has_value() && is_usetp(usetp->instruction.opcode)) {
        if (!usetp->value.has_value()) throw SimError("internal: a usetp left the uniform ALU without its value");
        w.predicate_writes.push_back(PredicateWrite{usetp->warp, usetp->instruction.dst,
            *usetp->value != 0 ? full_mask() : 0, usetp->active_mask});
    }
    const std::size_t port_stage = config_.urf_issue_to_port_cycles - 1;
    if (const auto& presented = pipe.at(port_stage); presented.has_value() && !is_usetp(presented->instruction.opcode)) {
        const auto value = urf_value_at(port_stage, *presented);
        if (!value.has_value()) throw SimError("internal: a uniform write reached the URF write port without its value");
        trace_->urf_write(cycle_, presented->warp, presented->instruction.dst, *value);
    }
    if (pipe.back().has_value()) w.urf_landing = pipe.back();
}

// The value of the write in `stage` now: the one it carries or, for an r2ur in the stage its
// read is at its unit (src/timing.hpp issue_to_operands), lane 0 of its register, taken from
// its bank's read pipeline (src/machine/rf.cpp booked_operand).
std::optional<uint32_t> Machine::urf_value_at(std::size_t stage, const UrfWrite& write) const {
    if (write.value.has_value()) return write.value;
    if (write.instruction.opcode != Opcode::r2ur || stage + 1 != issue_to_operands(config_)) return std::nullopt;
    return booked_operand(write.warp, write.instruction.src0, write.read_cycle).at(0);
}

// The pipeline's work this cycle, by stage. Stage 0's write latches the operands sampled now.
// Uniform arithmetic executes at stage urf.read_latency_cycles and carries its result as the
// write's value from there. An r2ur takes its value in the one stage its read is at its unit
// and carries it from there. A usetp leaves at the stage it presents its predicate from.
void Machine::step_urf(Wires& w) {
    const auto& pipe = urf_pipe_.cur();
    for (std::size_t stage = 0; stage + 1 < pipe.size(); ++stage) {
        if (!pipe[stage].has_value()) continue;
        if (is_usetp(pipe[stage]->instruction.opcode) && stage + 1 == issue_to_usetp_port(config_)) {
            w.urf_stage_work.emplace_back(stage, std::nullopt);
            continue;
        }
        const bool r2ur = pipe[stage]->instruction.opcode == Opcode::r2ur;
        const bool latches = !r2ur && stage == 0;
        const bool executes = !r2ur && stage == config_.urf_read_latency_cycles;
        const bool takes = r2ur && stage + 1 == issue_to_operands(config_);
        if (!latches && !executes && !takes) continue;
        auto write = *pipe[stage];
        if (latches) write.operands = w.urf_sample.value();
        if (executes) write.value = execute_uniform(write);
        if (takes) write.value = urf_value_at(stage, write);
        w.urf_stage_work.emplace_back(stage, std::move(write));
    }
}

// The uniform ALU: one 32-bit result from the write's latched operands and its immediate.
// Register shifts use the low 5 bits of the count. A usetp's result is its predicate, 0 or 1.
uint32_t Machine::execute_uniform(const UrfWrite& write) const {
    const auto& inst = write.instruction;
    const auto fail = [&](const std::string& reason) {
        throw_issue_panic(IssueSite{cycle_, write.warp, write.pc, inst, &config_.mma_shapes}, reason);
    };
    const auto a = [&] { return write.operands.at(0); };
    const auto b = [&] { return write.operands.at(1); };
    const auto imm = static_cast<uint32_t>(inst.imm);
    switch (inst.opcode) {
    case Opcode::umov: return a();
    case Opcode::umovi: return imm;
    case Opcode::uadd: return a() + b();
    case Opcode::uaddi: return a() + imm;
    case Opcode::usub: return a() - b();
    case Opcode::ushl: return a() << (b() & 31);
    case Opcode::ushr: return a() >> (b() & 31);
    case Opcode::ushli:
    case Opcode::ushri:
        if (inst.imm < 0 || inst.imm > 31) fail("shift outside 0..31");
        return inst.opcode == Opcode::ushli ? a() << inst.imm : a() >> inst.imm;
    case Opcode::uand: return a() & b();
    case Opcode::uor: return a() | b();
    case Opcode::uxor: return a() ^ b();
    case Opcode::uandi: return a() & imm;
    case Opcode::uori: return a() | imm;
    case Opcode::uxori: return a() ^ imm;
    case Opcode::usread:
        if (inst.imm == static_cast<int32_t>(SpecialReg::warp_id)) return write.warp;
        if (inst.imm == static_cast<int32_t>(SpecialReg::n_warps)) return static_cast<uint32_t>(warps_.size());
        fail("invalid special register for usread");
        break;
    default:
        if (is_usetp(inst.opcode)) {
            return compare_setp(inst.opcode, a(), is_usetp_immediate(inst.opcode) ? imm : b()) ? 1u : 0u;
        }
        break;
    }
    throw_issue_panic(IssueSite{cycle_, write.warp, write.pc, inst, &config_.mma_shapes}, "not uniform arithmetic");
}

// The URF write at its RAM now goes through the write port. It lands at the clock edge.
void Machine::land_urf_write(const Wires& w) {
    if (!w.urf_landing.has_value()) return;
    const auto& landing = *w.urf_landing;
    if (landing.instruction.dst >= config_.urf_registers) throw SimError("internal: a uniform write past the URF");
    const uint32_t value = landing.value.value();
    urf_.write(0, urf_row(landing.warp, landing.instruction.dst), std::span<const uint32_t>(&value, 1),
        Memory<uint32_t>::every_element, "URF write port");
}

// The URF write pipeline: each stage's work (step_urf) replaces its write, and issue's
// accepted writer enters stage 0.
void Machine::drive_urf_pipe(const Wires& w) {
    for (const auto& [stage, write] : w.urf_stage_work) urf_pipe_.replace(stage, write, "drive_urf_pipe: stage work");
    if (w.issue.urf_write.has_value()) urf_pipe_.push(*w.issue.urf_write, "drive_urf_pipe");
}

} // namespace nanosm
