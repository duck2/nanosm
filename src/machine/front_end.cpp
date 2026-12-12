// The front end: fetch, the instruction memory's output and its decoder, redirects.
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/internal.hpp"
#include "machine/machine.hpp"

namespace nanosm {

// ===========================================================================
// The front end (its cycles: src/timing.hpp)
// ===========================================================================

// The fetch granted this cycle: one 64-bit instruction for one warp. It goes to the warp that
// issued last (last_issued_) if that warp asks, else to the highest-numbered warp that asks:
// issue's pick order. A read in flight counts against its warp's buffer room, so a landing
// always finds room. Whether the warp could issue does not matter.
Machine::FetchGrant Machine::decide_fetch() const {
    const auto& front_end = front_end_.cur();
    const auto& read = fetch_read_.cur();
    const auto& branch = issue_branch_.cur();
    const auto asks = [&](uint32_t warp) {
        const auto& slot = front_end[warp];
        const std::size_t in_flight = read.has_value() && read->warp == warp ? 1 : 0;
        const bool branch_unresolved = branch.has_value() && branch->warp == warp && holds_its_warp(*branch);
        return !slot.halted && !branch_unresolved &&
            slot.buffer.size() + in_flight < config_.core_instruction_buffer_entries;
    };
    FetchGrant grant;
    const auto last = last_issued_.cur();
    if (asks(last)) {
        grant.warp = last;
    } else {
        for (auto warp = static_cast<uint32_t>(front_end.size()); warp-- > 0;) {
            if (asks(warp)) {
                grant.warp = warp;
                break;
            }
        }
    }
    if (grant.warp.has_value()) grant.pc = front_end[*grant.warp].fetch_pc;
    return grant;
}

// The instruction at the instruction memory's output now, for the read in flight, decoded
// (predecode). A word past the kernel's last leaves its entry empty; it has no effect unless
// it becomes a warp's next instruction, which head_entry reports.
std::optional<Machine::FetchedInstruction> Machine::instruction_memory_output() {
    const auto& read = fetch_read_.cur();
    if (!read.has_value()) return std::nullopt;
    FetchedInstruction fetched;
    fetched.warp = read->warp;
    if (read->pc % 8 != 0) throw SimError("internal: a fetch of an instruction at pc " + std::to_string(read->pc));
    const std::size_t row = read->pc / 8;
    if (row < instruction_memory_.rows()) {
        const auto words = instruction_memory_.read(0, row, "fetch: the instruction memory's output", 0);
        fetched.word = predecode(words[0]);
    }
    return fetched;
}

// The decoder between the instruction memory's output and the buffers: the word's fields and
// what issue will ask of the instruction (IssuePlan), from the word and the profile alone.
BufferedInstruction Machine::predecode(uint64_t word) const {
    const Instruction inst = decode(word);
    const auto opcode = inst.opcode;
    BufferedInstruction entry;
    entry.instruction = inst;
    auto& plan = entry.plan;
    plan.unit = opcode_info(opcode).unit;
    if (plan.unit == IssueUnit::none) {
        throw SimError("internal: an instruction with no path through issue (kernel load checks every word)");
    }
    plan.reads = rf_read_round(issue_sources(inst));
    for (const auto reg : plan.reads) plan.read_banks.push_back(static_cast<uint8_t>(reg % config_.rf_banks));
    // The issue round's uniform registers: round 0 (a tma's and an mma.async's later rounds
    // are the round counter's).
    const auto rounds = uniform_read_rounds(inst);
    if (!rounds.empty()) plan.uniform_reads = rounds.front();
    plan.later_uniform_rounds = rounds.size() > 1;
    plan.tma_store = is_tma_store(opcode);
    const auto destination = vector_destination(inst);
    if (is_arithmetic(opcode) && destination.has_value()) {
        plan.write_reg = destination;
        plan.write_bank = static_cast<uint8_t>(*destination % config_.rf_banks);
        plan.write_delay = issue_to_port(inst, config_);
    }
    return entry;
}

// Every warp's front end after this cycle, one calculation per warp: from Q, this cycle's
// front-end wires and issue's acceptance. A redirect or a halt clears the buffer and drops
// the word landing now. A redirect and a fetch grant never meet in one warp (decide_fetch).
// A halt and a grant may: that read is dropped as it lands. A word landing into a buffer that
// is empty after this cycle's pop sets landed, holding issue one cycle (strict landing).
void Machine::step_front_end(Wires& w) {
    const auto& cur = front_end_.cur();
    w.front_end_next = cur;
    uint64_t discarded = 0;
    for (uint32_t warp = 0; warp < cur.size(); ++warp) {
        auto& slot = w.front_end_next[warp];
        const bool issued = w.issue.popped == warp;
        const bool halting = issued && w.issue.halt;
        const bool redirect = w.branch.has_value() && w.branch->warp == warp && w.branch->taken;
        const bool landing = w.fetched.has_value() && w.fetched->warp == warp;
        slot.landed = false;
        if (issued) {
            slot.buffer.pop_head();
            slot.pc += 8;
        }
        if (halting || redirect) {
            discarded += slot.buffer.size() + (landing ? 1 : 0);
            slot.buffer.flush();
        } else if (landing && cur[warp].halted) {
            discarded += 1;
        } else if (landing) {
            slot.landed = slot.buffer.empty();
            slot.buffer.append(w.fetched->word);
        }
        if (halting) slot.halted = true;
        if (redirect) {
            slot.pc = w.branch->target;
            slot.fetch_pc = w.branch->target;
        }
        if (w.fetch.warp == warp) slot.fetch_pc += 8;
        if (slot.buffer.size() > config_.core_instruction_buffer_entries) {
            throw SimError("internal: warp " + std::to_string(warp) + "'s instruction FIFO overflowed at cycle " +
                std::to_string(cycle_));
        }
        if (!slot.halted) {
            const auto entries = static_cast<uint32_t>(slot.buffer.size()) + (w.fetch.warp == warp ? 1u : 0u);
            if (slot.fetch_pc != slot.pc + 8 * entries) {
                throw SimError("internal: warp " + std::to_string(warp) + "'s front end is inconsistent at cycle " +
                    std::to_string(cycle_) + ": fetch pc " + std::to_string(slot.fetch_pc) + ", pc " +
                    std::to_string(slot.pc) + ", " + std::to_string(entries) + " entries held or in flight");
            }
        }
    }
    if (w.fetch.warp.has_value()) trace_->fetch(cycle_, *w.fetch.warp, w.fetch.pc);
    if (discarded != 0) trace_->fetches_discarded(discarded);
}

// The front ends' next state (step_front_end).
void Machine::drive_front_end(const Wires& w) {
    const auto& cur = front_end_.cur();
    for (uint32_t warp = 0; warp < cur.size(); ++warp) {
        if (w.front_end_next[warp] != cur[warp]) front_end_.set_next(warp, w.front_end_next[warp], "drive_front_end");
    }
}

// The instruction memory's read register: the fetch granted now, else empty.
void Machine::drive_fetch(const Wires& w) {
    std::optional<FetchRead> next;
    if (w.fetch.warp.has_value()) next = FetchRead{*w.fetch.warp, w.fetch.pc};
    if (next != fetch_read_.cur()) fetch_read_.set_next(next, "drive_fetch");
}

// The warp's next instruction: the buffer's head entry.
const BufferedInstruction& Machine::head_entry(const Warp& warp) const {
    const auto& slot = front_end_.cur().at(warp.id);
    if (slot.pc % 8 != 0) throw SimError("unaligned PC in warp " + std::to_string(warp.id));
    if (slot.pc / 8 >= kernel_.words.size()) {
        throw SimError(
            "warp " + std::to_string(warp.id) + " fell off kernel at pc " +
            std::to_string(slot.pc));
    }
    return slot.buffer.head();
}

} // namespace nanosm
