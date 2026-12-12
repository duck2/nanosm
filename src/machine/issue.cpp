// Issue: admission, the scheduler, wait masks and depbar counters, accept, and the checks
// made when an instruction issues.
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/internal.hpp"
#include "machine/machine.hpp"

#include <algorithm>
#include <limits>
#include <ostream>
#include <utility>

namespace nanosm {

namespace {

// The first depbar in the instruction's wait mask whose nonzero bit is set (Q).
std::optional<uint8_t> depbar_wait(uint8_t wait_mask, uint8_t nonzero) {
    for (uint8_t bar = 0; bar < 6; ++bar) {
        if ((wait_mask & nonzero & (1u << bar)) != 0) return bar;
    }
    return std::nullopt;
}

} // namespace

// ===========================================================================
// Admission
// ===========================================================================

// Why the warp's head instruction cannot be accepted now, or nothing. It reads the plan
// (Machine::predecode) and registers only, never an operand's value. The order of the tests
// decides which reason is reported when several apply.
std::optional<Refusal> Machine::admission_refusal(const Warp& warp, const IssuePlan& plan) const {
    if (!reads_fit_window(plan)) return Refusal::rf_read_window;
    if (!plan.uniform_reads.empty() && urf_read_ports_held()) return Refusal::urf_read_ports_held;
    const auto credit = [this](Credit which, Refusal refusal) {
        return credit_free(which) ? std::nullopt : std::optional{refusal};
    };
    const auto& counts = shmem_counts_.cur().at(warp.id);
    // Whether a count's nonzero bit is clear. (The throw is a check of the model, not machine
    // logic: a clear bit is a zero count.)
    const auto clear = [&warp](bool nonzero, uint32_t count) {
        if (!nonzero && count != 0) {
            throw SimError("internal: warp " + std::to_string(warp.id) + "'s shmem count is " + std::to_string(count) +
                " under a clear nonzero bit");
        }
        return !nonzero;
    };
    switch (plan.unit) {
    case IssueUnit::alu:
    case IssueUnit::fpu:
    case IssueUnit::sfu:
        if (plan.unit == IssueUnit::sfu && sfu_busy_.cur() != 0) return Refusal::sfu_busy;
        if (plan.write_reg.has_value()) {
            if (!write_slot_free(plan.write_bank, plan.write_delay)) return Refusal::rf_write_booked;
            if (rf_write_policy_.cur()[plan.write_bank].inhibit != 0) return Refusal::rf_write_inhibited;
        }
        return std::nullopt;
    case IssueUnit::tma:
        if (!credit_free(Credit::tma_queue)) return Refusal::tma_queue_full;
        // A tma.store also takes a store record (tma_store_records_).
        return plan.tma_store ? credit(Credit::tma_store_record, Refusal::tma_store_records_full) : std::nullopt;
    case IssueUnit::mma: return credit(Credit::mma_queue, Refusal::mma_queue_full);
    case IssueUnit::acc_load: return credit(Credit::acc_ld, Refusal::acc_engine_busy);
    case IssueUnit::acc_store: return credit(Credit::acc_st, Refusal::acc_engine_busy);
    case IssueUnit::fence:
        return clear(counts.not_at_ram_nonzero, counts.not_at_ram) ? std::nullopt : std::optional{Refusal::shmem_fence};
    case IssueUnit::shared_read:
        if (!clear(counts.writes_nonzero, counts.writes)) return Refusal::shmem_ordered;
        return credit(Credit::read_queue, Refusal::read_queue_full);
    case IssueUnit::shared_write:
        if (!clear(counts.reads_nonzero, counts.reads)) return Refusal::shmem_ordered;
        return credit(Credit::write_queue, Refusal::write_queue_full);
    case IssueUnit::lsu: return credit(Credit::lsu_queue, Refusal::lsu_queue_full);
    case IssueUnit::uniform:
    case IssueUnit::control:
    case IssueUnit::nop:
    case IssueUnit::halt: return std::nullopt;
    case IssueUnit::none: break;
    }
    throw SimError("internal: issue was given a word that is no instruction");
}

// ---- the depbar counters ----

// One completion on a warp's depbar, recorded as it happens for drive_depbar to apply.
// `underflow` is the error's text when the counter has nothing left to complete.
void Machine::record_depbar_completion(
    Wires& w, uint32_t warp, uint8_t bar, const std::string& underflow) {
    const auto before = depbar_after_completions(w, warp, bar);
    if (before == 0) throw SimError(underflow);
    w.depbar_completions.push_back({warp, bar});
    trace_->depbar(cycle_, warp, bar, before - 1);
}

// The counter's Q less the completions recorded so far this cycle.
uint32_t Machine::depbar_after_completions(const Wires& w, uint32_t warp, uint8_t bar) const {
    uint32_t value = depbar_.cur().at(warp).at(bar);
    for (const auto& completion : w.depbar_completions) {
        if (completion.warp == warp && completion.bar == bar) --value;
    }
    return value;
}

// The instruction accepted now raises `bar`. Its trace value is written in drive_depbar, where
// the counter's next value is known.
void Machine::admit_depbar(Wires& w, uint32_t warp, uint8_t bar) {
    w.issue.depbar_admission = DepbarEvent{warp, bar};
}

void Machine::admit_read_depbar(Wires& w, uint32_t warp, const Instruction& inst) {
    const auto bar = inst.control.read_depbar;
    if (bar >= 6) return;
    if (w.issue.depbar_admission.has_value() && w.issue.depbar_admission->bar == bar) {
        throw SimError("internal: an instruction's read depbar is its set depbar (kernel load refuses it)");
    }
    w.issue.read_depbar_admission = DepbarEvent{warp, bar};
}

void Machine::lower_read_depbar(Wires& w, uint32_t warp, const Instruction& inst) {
    const auto bar = inst.control.read_depbar;
    if (bar >= 6) return;
    record_depbar_completion(w, warp, bar, "depbar underflow on sb" + std::to_string(bar) + " (a read depbar)");
}

// ===========================================================================
// Issue: the scheduler
// ===========================================================================

// The scheduler: at most one warp issues a cycle (the pick: docs/machine.md, "Issue's loop").
// It also gives every warp its trace state. A warp nothing tried because another has issued
// is "not examined", never shown as ready: nothing checked its depbars or resources.
void Machine::decide_issue(Wires& w) {
    struct State {
        WarpState state = WarpState::not_examined;
        std::string detail;
    };
    const auto& front_end = front_end_.cur();
    const auto& branch = issue_branch_.cur();
    std::vector<State> states(warps_.size());
    bool issued = false;
    uint64_t fifo_empty = 0;
    for (uint32_t warp = 0; warp < warps_.size(); ++warp) {
        if (!front_end[warp].halted && front_end[warp].buffer.empty()) ++fifo_empty;
    }
    trace_->instruction_fifo_empty(fifo_empty);
    uint64_t just_landed = 0;
    // The scan tries the warp that issued last, then every other warp from the
    // highest-numbered down. It keeps going past the winner (for the trace).
    const auto last = last_issued_.cur();
    const auto warp_count = static_cast<uint32_t>(warps_.size());
    for (uint32_t step = 0; step < warp_count; ++step) {
        // Step 0 is the last warp. Steps 1.. are warps W - 1, W - 2, ... with it left out.
        const uint32_t index = step == 0                 ? last
            : step < warp_count - last ? warp_count - step
                                       : warp_count - 1 - step;
        auto& warp = warps_[index];
        if (front_end[index].halted) {
            states[index].state = WarpState::halted;
            continue;
        }
        if (shmem_counts_.cur()[index].probe) {
            states[index] = {WarpState::mbar_wait, "mbar probe"};
            continue;
        }
        if (warp_waiting_in_slot(warp.id)) {
            states[index] = {WarpState::mbar_wait, "mbar phase"};
            continue;
        }
        if (stall_left_.cur()[index] != 0) {
            states[index] = {WarpState::stall_count, "stall count"};
            continue;
        }
        // Nothing after a branch or a sync issues until it resolves (no prediction). After
        // an ssy the warp goes on.
        if (branch.has_value() && branch->warp == index && holds_its_warp(*branch)) {
            states[index] = {WarpState::no_instruction, "branch unresolved"};
            continue;
        }
        if (front_end[index].buffer.empty()) {
            states[index] = {WarpState::no_instruction, "instruction FIFO empty"};
            continue;
        }
        if (front_end[index].landed) {
            states[index] = {WarpState::no_instruction, "instruction just landed"};
            ++just_landed;
            continue;
        }
        if (issued) {
            states[index] = {WarpState::not_examined, {}};
            continue;
        }
        const auto attempt = try_issue(warp, w);
        if (attempt.issued) {
            states[index] = {WarpState::issued, {}};
            issued = true;
            continue;
        }
        states[index] = {attempt.state, attempt.reason};
    }
    if (just_landed != 0) trace_->instruction_just_landed(just_landed);

    if (!issued) {
        const auto draining = std::all_of(front_end.begin(), front_end.end(), [](const WarpFrontEnd& warp) {
            return warp.halted;
        });
        trace_->scheduler_idle(draining);
    }
    for (uint32_t warp = 0; warp < warps_.size(); ++warp) {
        trace_->warp_state(cycle_, warp, states[warp].state, std::move(states[warp].detail));
    }
}

// One warp's issue attempt on its buffer's head entry: the panics, the depbar wait, the hazard
// checks, admission, then accept. The hazard checks come before admission, at every attempt:
// contention must not hide a missing stall. A refusal books nothing and reads nothing.
Machine::IssueAttempt Machine::try_issue(Warp& warp, Wires& w) {
    const auto& head = head_entry(warp);
    const Instruction inst = head.instruction;
    const auto& plan = head.plan;
    panic_if_malformed(warp, inst);
    if (const auto bar = depbar_wait(inst.control.wait_mask, depbar_nonzero_.cur().at(warp.id)); bar.has_value()) {
        return {false, WarpState::depbar, "sb" + std::to_string(*bar)};
    }
    // A check of the model, not machine logic: a clear bit is a zero counter.
    for (uint8_t bar = 0; bar < 6; ++bar) {
        if ((inst.control.wait_mask & (1u << bar)) != 0 && depbar_.cur().at(warp.id)[bar] != 0) {
            throw SimError("internal: warp " + std::to_string(warp.id) + " passed its wait on sb" + std::to_string(bar) +
                " with the counter at " + std::to_string(depbar_.cur().at(warp.id)[bar]));
        }
    }
    check_issue_hazards(warp, inst);
    if (const auto refusal = admission_refusal(warp, plan); refusal.has_value()) {
        return refuse(*refusal);
    }
    accept(warp, inst, plan, w);
    return {true, WarpState::issued, {}};
}

// Panics on the instruction word alone: register encodings that wrap and special registers
// read by the wrong instruction. (Kernel load refused a write mask on an instruction that
// cannot take one: check_kernel, src/qtxc/checks.cpp.)
void Machine::panic_if_malformed(const Warp& warp, const Instruction& inst) const {
    if ((inst.opcode == Opcode::ldg_v8 && static_cast<unsigned>(inst.dst) + 8 > 256) ||
        (inst.opcode == Opcode::stg_v8 && static_cast<unsigned>(inst.src1) + 8 > 256))
        panic(warp, inst, "global vector register encoding wraps");
    if (is_acc_transfer(inst.opcode)) {
        // (The pointer is a uniform register: check_issue_hazards checks it against the URF.)
        const auto base = is_acc_load(inst.opcode) ? inst.dst : inst.src1;
        if (base + register_span(inst.opcode) > 256) panic(warp, inst, "accumulator register encoding wraps");
    }
    if (inst.opcode == Opcode::sread && inst.imm != static_cast<int32_t>(SpecialReg::lane_id) &&
        inst.imm != static_cast<int32_t>(SpecialReg::thread_id)) {
        panic(warp, inst, "sread reads LANE_ID / THREAD_ID (WARP_ID / N_WARPS are read with usread)");
    }
    if (inst.opcode == Opcode::usread && inst.imm != static_cast<int32_t>(SpecialReg::warp_id) &&
        inst.imm != static_cast<int32_t>(SpecialReg::n_warps)) {
        panic(warp, inst, "usread reads WARP_ID / N_WARPS (LANE_ID / THREAD_ID are read with sread)");
    }
}

// Register and predicate ranges (the machine's own panics), then the sanitizer's hazard checks
// at the cycles src/timing.hpp gives. The machine looks at no operand value here. Only the
// sanitizer's transfer-versus-matmul check does (the tmem pointer).
void Machine::check_issue_hazards(const Warp& warp, const Instruction& inst) const {
    for (const auto reg : vector_sources(inst)) {
        if (reg >= kernel_.register_count) panic(warp, inst, "source register out of range");
    }
    const auto destination = vector_destination(inst);
    if (destination.has_value() && *destination >= kernel_.register_count) {
        panic(warp, inst, "destination register out of range");
    }
    // Uniform registers: in range, then RAW and WAW against the sanitizer's horizons.
    const auto uniform_sources_read = uniform_sources(inst);
    for (const auto reg : uniform_sources_read) {
        if (reg >= config_.urf_registers) panic(warp, inst, "uniform source register out of range");
    }
    const auto uniform_dst = uniform_destination(inst);
    if (uniform_dst.has_value() && *uniform_dst >= config_.urf_registers) {
        panic(warp, inst, "uniform destination register out of range");
    }
    // Each uniform register must be written by its own round's sample (a tma's and an
    // mma.async's later rounds sample later: src/timing.hpp uniform_read_rounds).
    const auto rounds = uniform_read_rounds(inst);
    for (uint32_t round = 0; round < rounds.size(); ++round) {
        sanitizer_.check_uniform_raw(site(warp, inst), rounds[round], cycle_ + issue_to_uniform_round_sample(round));
    }
    if (uniform_dst.has_value()) {
        sanitizer_.check_uniform_waw(site(warp, inst), *uniform_dst, cycle_ + issue_to_urf_visible(config_));
    }
    if (const auto predicate = predicate_destination(inst); predicate.has_value()) {
        if (*predicate >= 7) panic(warp, inst, "predicate destination is not p0..p6");
        sanitizer_.check_pred_waw(site(warp, inst), *predicate);
    }
    // A branch's predicate and any other instruction's write mask are sampled in the operand
    // round.
    if (inst.control.predicate != 7) {
        sanitizer_.check_pred_raw(site(warp, inst), inst.control.predicate, cycle_ + issue_to_predicate_sample);
    }
    check_register_hazards(warp, inst);
    if (is_acc_transfer(inst.opcode)) {
        // A transfer racing accepted MMA work is undefined: the machine has no ownership
        // hardware and the sanitizer diagnoses it, here at every attempt and again at
        // dispatch (src/machine/tensor_core.cpp). A region outside tmem is the dispatch
        // PANIC's.
        const auto pointer = uniform_at_next_sample(warp.id, inst.src0);
        if (const auto words = tmem_region_words(pointer, static_cast<uint32_t>(inst.imm), config_.lanes,
                register_span(inst.opcode));
            words.has_value()) {
            sanitizer_.check_acc_transfer_vs_mma(site(warp, inst), tmem_region(pointer, inst, *words));
        }
    }
}

// A refused attempt: the warp state and reason for the trace, and its counter.
Machine::IssueAttempt Machine::refuse(Refusal refusal) {
    switch (refusal) {
    case Refusal::rf_read_window:
        trace_->rf_window_refusal();
        return {false, WarpState::structural, "RF read window"};
    case Refusal::urf_read_ports_held:
        trace_->urf_read_ports_held();
        return {false, WarpState::structural, "uniform read ports held"};
    case Refusal::sfu_busy:
        trace_->sfu_unit_stall();
        return {false, WarpState::structural, "SFU unit busy"};
    case Refusal::rf_write_booked: return {false, WarpState::structural, "RF write reservation"};
    case Refusal::rf_write_inhibited:
        trace_->rf_simt_inhibited();
        return {false, WarpState::structural, "RF write inhibited"};
    case Refusal::tma_queue_full: return {false, WarpState::structural, "tma command queue full"};
    case Refusal::tma_store_records_full:
        return {false, WarpState::structural, "tma store records full (stores awaiting acknowledgement)"};
    case Refusal::mma_queue_full: return {false, WarpState::structural, "MMA command queue full"};
    case Refusal::acc_engine_busy: return {false, WarpState::structural, "acc transfer engine busy"};
    case Refusal::shmem_ordered:
        trace_->shmem_order_wait();
        return {false, WarpState::shmem_order, "ordered behind own access"};
    // The fence's wait is the same warp state, told apart by its detail. It is not counted
    // in the summary's shmem "ordered=".
    case Refusal::shmem_fence: return {false, WarpState::shmem_order, "fence.sh: own accesses not at the RAM"};
    case Refusal::read_queue_full:
        trace_->shmem_queue_full(false);
        return {false, WarpState::shmem_queue, "read queue full"};
    case Refusal::write_queue_full:
        trace_->shmem_queue_full(true);
        return {false, WarpState::shmem_queue, "write queue full"};
    case Refusal::lsu_queue_full:
        ++trace_->lsu_counters().lsu_queue_full_cycles;
        return {false, WarpState::structural, "LSU queue full"};
    }
    throw SimError("internal unknown issue refusal");
}

// Accepts the instruction, by its unit. Everything the acceptance changes goes into w.issue,
// which the drive_* functions and step_front_end apply.
void Machine::accept(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w) {
    w.issue.popped = warp.id;
    w.issue.credit = credit_for(plan.unit);
    switch (plan.unit) {
    case IssueUnit::alu:
    case IssueUnit::fpu:
    case IssueUnit::sfu:
        accept_arithmetic(warp, inst, plan, w);
        return;
    case IssueUnit::uniform:
        accept_uniform(warp, inst, plan, w);
        return;
    case IssueUnit::control:
        w.issue.branch = IssuedBranch{warp.id, head_pc(warp.id), inst};
        break;
    case IssueUnit::fence:
        break; // its admission was the whole of it
    case IssueUnit::nop:
        break; // its wait mask held it until now. Its stall is set below
    case IssueUnit::halt: {
        // Halting inside an arm is the sanitizer's PANIC. Its view counts the warp's own
        // control instruction resolving this cycle: a halt right behind an ssy issues in
        // the cycle the ssy's push resolves, one cycle before the registered depth shows it.
        const auto& divergence = divergence_.cur().at(warp.id);
        uint32_t depth = divergence.depth;
        uint64_t active = divergence.active;
        if (w.branch.has_value() && w.branch->warp == warp.id) {
            if (w.branch->push.has_value()) ++depth;
            if (w.branch->pop) --depth;
            if (w.branch->mask.has_value()) active = *w.branch->mask;
        }
        sanitizer_.check_halt_converged(site(warp, inst), depth, active, full_mask());
        w.issue.halt = true;
        break;
    }
    // A tma reaches its queue through the TMA operand read (load_urf_rounds), not the
    // dispatch pipeline. A tma.store raises its depbar and takes a store record's credit now.
    case IssueUnit::tma:
        if (!plan.later_uniform_rounds) throw SimError("internal: a tma whose operands fit one uniform round");
        if (plan.tma_store) {
            if (inst.control.set_depbar >= 6) panic(warp, inst, opcode_name(inst.opcode) + " has no depbar");
            admit_depbar(w, warp.id, inst.control.set_depbar);
            w.issue.tma_store_record = true;
        }
        load_urf_rounds(warp, inst, w);
        break;
    case IssueUnit::mma:
    case IssueUnit::acc_load:
    case IssueUnit::acc_store:
        if (plan.later_uniform_rounds) load_urf_rounds(warp, inst, w);
        accept_for_dispatch(warp, inst, plan, w);
        break;
    case IssueUnit::shared_read:
    case IssueUnit::shared_write:
    case IssueUnit::lsu:
        accept_queued(warp, inst, plan, w);
        break;
    case IssueUnit::none:
        throw SimError("internal: issue accepted a word that is no instruction");
    }
    w.issue.stall = inst.control.stall;
    trace_->issue(cycle_, warp.id, head_pc(warp.id), inst);
}

// Fixed-latency work accepted now: it books its result's write and its reads' cycles of the
// read window (src/machine/rf.cpp), and enters the arithmetic pipeline (src/machine/arith.cpp).
void Machine::accept_arithmetic(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w) {
    if (plan.write_reg.has_value()) {
        reserve_write(plan.write_bank, plan.write_delay, w);
        w.issue.rf_write_bank = plan.write_bank;
    }
    if (plan.unit == IssueUnit::sfu) {
        w.issue.sfu = true;
        trace_->sfu_accept(sfu_occupancy());
    }
    for (const auto reg : plan.reads) {
        sanitizer_.record_reg_read_until(warp.id, reg, cycle_ + issue_to_last_sample(config_) + 1);
    }
    if (plan.write_reg.has_value()) {
        sanitizer_.record_reg_ready(warp.id, *plan.write_reg, cycle_ + issue_to_visible(inst, config_));
    } else {
        sanitizer_.record_pred_ready(warp.id, inst.dst, cycle_ + issue_to_predicate_visible(inst, config_));
    }
    ArithmeticRead pending;
    pending.warp = warp.id;
    pending.pc = head_pc(warp.id);
    pending.active_mask = active_mask(warp.id);
    pending.instruction = inst;
    pending.reads = plan.reads;
    pending.read_cycles = book_reads(warp.id, plan, w);
    pending.uniform_reads = plan.uniform_reads;
    pending.uniform_operands.resize(plan.uniform_reads.size());
    w.issue.arithmetic = std::move(pending);
    w.issue.stall = inst.control.stall;
    trace_->issue(cycle_, warp.id, head_pc(warp.id), inst);
}

// Uniform arithmetic, r2ur and usetp accepted now: the write enters the URF write pipeline
// (a usetp's ends at the predicate file). No write calendar: one issue a cycle is one write a
// pipeline stage. r2ur books its vector register's read in the read window like any other.
// It reads lane 0, so under a partial active mask it is the sanitizer's PANIC.
void Machine::accept_uniform(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w) {
    if (inst.opcode == Opcode::r2ur) sanitizer_.check_uniform_mask(site(warp, inst), active_mask(warp.id), full_mask());
    for (const auto reg : plan.reads) {
        sanitizer_.record_reg_read_until(warp.id, reg, cycle_ + issue_to_last_sample(config_) + 1);
    }
    if (is_usetp(inst.opcode)) {
        sanitizer_.record_pred_ready(warp.id, inst.dst, cycle_ + issue_to_uniform_predicate_visible(config_));
    } else {
        sanitizer_.record_uniform_ready(warp.id, inst.dst, cycle_ + issue_to_urf_visible(config_));
    }
    UrfWrite write;
    write.warp = warp.id;
    write.pc = head_pc(warp.id);
    write.active_mask = active_mask(warp.id);
    write.instruction = inst;
    if (const auto cycles = book_reads(warp.id, plan, w); !cycles.empty()) write.read_cycle = cycles.front();
    w.issue.urf_write = std::move(write);
    w.issue.stall = inst.control.stall;
    trace_->issue(cycle_, warp.id, head_pc(warp.id), inst);
}

// An engine instruction (mma.async, mma.commit, acc.ld, acc.st and their v8 forms) accepted
// now enters the dispatch pipeline (src/machine/dispatch.cpp). An accumulator transfer's
// depbar rises now, so the warp's next instruction sees it. The mma forms set none. It reads
// no vector register at issue.
void Machine::accept_for_dispatch(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w) {
    const auto opcode = inst.opcode;
    if (sets_depbar(opcode) && inst.control.set_depbar >= 6) panic(warp, inst, "accumulator transfer has no depbar");
    if (sets_depbar(opcode)) admit_depbar(w, warp.id, inst.control.set_depbar);
    if (!plan.reads.empty()) throw SimError("internal: an engine instruction with an issue-round vector read");
    const auto not_ready = std::numeric_limits<uint64_t>::max();
    if (const auto dst = vector_destination(inst); dst.has_value()) {
        for (uint32_t j = 0; j < register_span(opcode); ++j) {
            sanitizer_.record_reg_ready(warp.id, *dst + j, not_ready); // until written
        }
    }
    // WAR protection: a source read beat by beat stays read-owned until its beat.
    if (opcode == Opcode::acc_st || opcode == Opcode::acc_st_v8) {
        for (uint32_t j = 0; j < register_span(opcode); ++j) sanitizer_.record_async_reader_add(warp.id, inst.src1 + j);
    }
    DispatchEntry entry;
    entry.warp = warp.id;
    entry.pc = head_pc(warp.id);
    entry.active_mask = active_mask(warp.id);
    entry.instruction = inst;
    // Every round's uniform registers, in read order.
    for (const auto& round : uniform_read_rounds(inst)) {
        entry.uniform_reads.insert(entry.uniform_reads.end(), round.begin(), round.end());
    }
    entry.uniform_operands.resize(entry.uniform_reads.size());
    w.issue.dispatch = std::move(entry);
}

// A shared or global memory instruction accepted now enters its queue at this edge
// (src/machine/dispatch.cpp). Its depbar and its read depbar rise now. It reads no vector
// register at issue (late_vector_reads). Slot w of the mbar wait slots is warp w's, so a
// try_wait by a warp past the last slot is a PANIC.
void Machine::accept_queued(Warp& warp, const Instruction& inst, const IssuePlan& plan, Wires& w) {
    const auto opcode = inst.opcode;
    const auto queue = plan.unit == IssueUnit::lsu ? MemoryQueue::lsu
        : plan.unit == IssueUnit::shared_write     ? MemoryQueue::shmem_write
                                                   : MemoryQueue::shmem_read;
    if (is_mbar_try_wait(opcode) && warp.id >= config_.mbar_wait_slots) {
        panic(warp, inst, "mbar.try_wait by warp " + std::to_string(warp.id) + ": the profile has " +
            std::to_string(config_.mbar_wait_slots) + " wait slots (sync.mbar_wait_slots), one for each of the first " +
            std::to_string(config_.mbar_wait_slots) + " warps");
    }
    if (sets_depbar(opcode) && inst.control.set_depbar >= 6) {
        panic(warp, inst, queue == MemoryQueue::lsu ? "global memory operation has no depbar" : opcode_name(opcode) + " has no depbar");
    }
    if (sets_depbar(opcode)) admit_depbar(w, warp.id, inst.control.set_depbar);
    admit_read_depbar(w, warp.id, inst);
    const auto not_ready = std::numeric_limits<uint64_t>::max();
    if (const auto dst = vector_destination(inst); dst.has_value()) {
        for (uint32_t j = 0; j < register_span(opcode); ++j) sanitizer_.record_reg_ready(warp.id, *dst + j, not_ready);
    }
    if (is_mbar_predicate_writer(opcode)) sanitizer_.record_pred_ready(warp.id, inst.dst, not_ready);
    for (const auto& [reg, reader] : late_vector_reads(inst)) sanitizer_.record_async_reader_add(warp.id, reg);
    w.issue.queued = IssueDecision::QueuePush{queue, queued_entry(warp, inst, plan)};
}

// A tma or an mma.async accepted now loads the URF's round counter: round 0 samples next
// cycle, the later rounds one a cycle after it (src/machine/urf.cpp).
void Machine::load_urf_rounds(Warp& warp, const Instruction& inst, Wires& w) {
    UrfReadRounds rounds;
    rounds.header.warp = warp.id;
    rounds.header.pc = head_pc(warp.id);
    rounds.header.active_mask = active_mask(warp.id);
    rounds.header.instruction = inst;
    rounds.later_rounds = static_cast<uint32_t>(uniform_read_rounds(inst).size() - 1);
    w.issue.urf_rounds = std::move(rounds);
}

// The scheduler's registers: the last issued warp, the warps' stall countdowns and the SFU's
// occupancy countdown. A countdown loads its count less one: the count includes the accept's
// own cycle (machine.hpp, beside the registers).
void Machine::drive_scheduler(const Wires& w) {
    if (w.issue.popped.has_value() && *w.issue.popped != last_issued_.cur()) {
        last_issued_.set_next(*w.issue.popped, "drive_scheduler");
    }
    const auto& stalls = stall_left_.cur();
    for (uint32_t warp = 0; warp < stalls.size(); ++warp) {
        const uint8_t left = w.issue.popped == warp ? w.issue.stall : stalls[warp];
        const uint8_t next = left == 0 ? 0 : static_cast<uint8_t>(left - 1);
        if (next != stalls[warp]) stall_left_.set_next(warp, next, "drive_scheduler");
    }
    const uint32_t busy = w.issue.sfu ? sfu_occupancy() : sfu_busy_.cur();
    const uint32_t next = busy == 0 ? 0 : busy - 1;
    if (next != sfu_busy_.cur()) sfu_busy_.set_next(next, "drive_scheduler");
}

uint32_t Machine::credit_capacity(Credit credit) const {
    switch (credit) {
    case Credit::tma_queue: return config_.tma_queue_commands;
    case Credit::mma_queue: return config_.mma_queue_commands;
    case Credit::acc_ld:
    case Credit::acc_st: return 1;
    case Credit::read_queue: return config_.shmem_read_queue_entries;
    case Credit::write_queue: return config_.shmem_write_queue_entries;
    case Credit::lsu_queue: return config_.lsu_queue_entries;
    case Credit::tma_store_record: return static_cast<uint32_t>(tma_store_records_.count());
    }
    throw SimError("internal: an unknown credit");
}

// The credits' next values: Q, less the entries their units free now, plus issue's accept.
// A credit is never taken and given back in one cycle.
void Machine::drive_credits(const Wires& w) {
    const auto& cur = credits_.cur();
    for (std::size_t k = 0; k < credit_kinds; ++k) {
        const auto credit = static_cast<Credit>(k);
        const uint32_t returned = w.credit_returns[k];
        const uint32_t taken = (w.issue.credit == credit ? 1 : 0) +
            (credit == Credit::tma_store_record && w.issue.tma_store_record ? 1 : 0);
        if (returned > cur[k]) throw SimError("internal: credit " + std::to_string(k) + " given back but not held");
        const uint32_t next = cur[k] - returned + taken;
        if (next > credit_capacity(credit)) throw SimError("internal: credit " + std::to_string(k) + " past its capacity");
        if (next != cur[k]) credits_.set_next(k, static_cast<uint8_t>(next), "drive_credits");
    }
}

// The depbar counters' next values (Q, less this cycle's completions, plus issue's
// admissions) and the nonzero bits issue tests. A bit is made from its counter's Q and
// issue's own admission, never from a completion of this cycle: a clear is a cycle late on
// purpose, and a bit is never clear over a nonzero counter (docs/machine.md, "Issue's loop").
void Machine::drive_depbar(const Wires& w) {
    const std::array<const std::optional<DepbarEvent>*, 2> admissions{
        &w.issue.depbar_admission, &w.issue.read_depbar_admission};
    for (uint32_t warp = 0; warp < depbar_.count(); ++warp) {
        uint8_t nonzero = 0;
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if (depbar_.cur()[warp][bar] != 0) nonzero = static_cast<uint8_t>(nonzero | 1u << bar);
        }
        for (const auto* admission : admissions) {
            if (admission->has_value() && (*admission)->warp == warp) {
                nonzero = static_cast<uint8_t>(nonzero | 1u << (*admission)->bar);
            }
        }
        if (nonzero != depbar_nonzero_.cur()[warp]) depbar_nonzero_.set_next(warp, nonzero, "drive_depbar");
    }
    if (w.depbar_completions.empty() && !admissions[0]->has_value() && !admissions[1]->has_value()) return;
    // One calculation per warp: its counters' next values together.
    std::vector<uint8_t> touched(depbar_.count(), 0);
    for (const auto& completion : w.depbar_completions) touched.at(completion.warp) = 1;
    for (const auto* admission : admissions) {
        if (admission->has_value()) touched.at((*admission)->warp) = 1;
    }
    for (uint32_t warp = 0; warp < touched.size(); ++warp) {
        if (touched[warp] == 0) continue;
        auto next = depbar_.cur()[warp];
        for (const auto& completion : w.depbar_completions) {
            if (completion.warp == warp) --next.at(completion.bar);
        }
        for (const auto* admission : admissions) {
            if (!admission->has_value() || (*admission)->warp != warp) continue;
            auto& counter = next.at((*admission)->bar);
            if (counter >= depbar_counter_max_) {
                throw SimError("internal: warp " + std::to_string(warp) + " depbar sb" +
                    std::to_string((*admission)->bar) + " would count past " + std::to_string(depbar_counter_max_) +
                    " (the counter's width) at cycle " + std::to_string(cycle_));
            }
            ++counter;
        }
        for (const auto* admission : admissions) {
            if (admission->has_value() && (*admission)->warp == warp) {
                trace_->depbar(cycle_, warp, (*admission)->bar, next.at((*admission)->bar));
            }
        }
        depbar_.set_next(warp, next, "drive_depbar");
    }
}

// The vector registers' hazard checks: the sanitizer's, at the cycles src/timing.hpp gives
// (the numbers qtxc schedules with). The destination range check is the machine's own PANIC.
void Machine::check_register_hazards(const Warp& warp, const Instruction& inst) const {
    std::vector<std::pair<uint8_t, uint64_t>> samples;
    for (const auto reg : vector_sources(inst)) samples.emplace_back(reg, cycle_ + issue_to_sample);
    sanitizer_.check_rf_raw(site(warp, inst), samples);
    if (const auto dst = vector_destination(inst); dst.has_value()) {
        const auto width = register_span(inst.opcode);
        if (*dst + width > kernel_.register_count) panic(warp, inst, "RF destination range out of bounds");
        sanitizer_.check_rf_waw_war(site(warp, inst), *dst, width, cycle_ + issue_to_visible_min(inst, config_));
    }
}

// Dumps what issue saw at its ports this cycle (Q inputs and same-cycle wires from other units)
// and its (grant, winner) for lockstep replay against rtl/issue.sv (rtl/issue_tb.sv).
void Machine::dump_issue_ports(const Wires& w, const RfWriteRequests& rf_writes) const {
    constexpr std::size_t rtl_warps = 16;
    if (config_.core_warps > rtl_warps || config_.rf_banks != 2 || config_.rf_read_window_cycles != 3 ||
        rf_writes.size() > 5) {
        throw SimError("issue port dump expects <= 16 warps, 2 RF banks, 3-cycle read window, <= 5 async RF writers");
    }
    static constexpr char hex_digits[] = "0123456789abcdef";
    const auto put_packed = [&](const std::array<uint32_t, rtl_warps>& vals, std::size_t elem_bits) {
        const std::size_t total_bits = rtl_warps * elem_bits;
        const std::size_t nibbles = (total_bits + 3) / 4;
        std::string out(nibbles, '0');
        for (std::size_t n = 0; n < nibbles; ++n) {
            uint32_t v = 0;
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t bit = 4 * n + k;
                if (bit >= total_bits) continue;
                const std::size_t warp = bit / elem_bits;
                const std::size_t off = bit % elem_bits;
                v |= ((vals[warp] >> off) & 1u) << k;
            }
            out[nibbles - 1 - n] = hex_digits[v];
        }
        *issue_port_dump_ << ' ' << out;
    };
    const auto put_hex = [&](uint32_t val, std::size_t nibbles) {
        std::string out(nibbles, '0');
        for (std::size_t n = 0; n < nibbles; ++n) out[nibbles - 1 - n] = hex_digits[(val >> (4 * n)) & 0xfu];
        *issue_port_dump_ << ' ' << out;
    };
    const auto encode_entry = [&](const BufferedInstruction& entry, uint32_t& stall, uint32_t& wait_mask,
                                  uint32_t& raise_mask, uint32_t& shmem_kind, uint32_t& write_cls,
                                  uint32_t& write_bank, uint32_t& reads_b0, uint32_t& reads_b1,
                                  uint32_t& needs, uint32_t& urf_later, uint32_t& is_halt,
                                  uint32_t& holds_branch, uint32_t& is_probe) {
        const auto& inst = entry.instruction;
        const auto& plan = entry.plan;
        if (plan.unit == IssueUnit::none) return;
        stall = inst.control.stall;
        wait_mask = inst.control.wait_mask;
        if (sets_depbar(inst.opcode) && inst.control.set_depbar < 6) raise_mask |= 1u << inst.control.set_depbar;
        if (inst.control.read_depbar < 6 &&
            (plan.unit == IssueUnit::shared_read || plan.unit == IssueUnit::shared_write || plan.unit == IssueUnit::lsu)) {
            raise_mask |= 1u << inst.control.read_depbar;
        }
        if (plan.unit == IssueUnit::shared_read) shmem_kind = 1;
        else if (plan.unit == IssueUnit::shared_write) shmem_kind = 2;
        else if (plan.unit == IssueUnit::fence) shmem_kind = 3;
        if (plan.write_reg.has_value()) {
            write_cls = plan.unit == IssueUnit::alu ? 1u : plan.unit == IssueUnit::fpu ? 2u : 3u;
            write_bank = plan.write_bank;
        }
        for (const auto bank : plan.read_banks) {
            if (bank == 0) ++reads_b0;
            else ++reads_b1;
        }
        if (plan.unit == IssueUnit::tma) needs |= 1u << 0;
        if (plan.unit == IssueUnit::mma) needs |= 1u << 1;
        if (plan.unit == IssueUnit::acc_load) needs |= 1u << 2;
        if (plan.unit == IssueUnit::acc_store) needs |= 1u << 3;
        if (plan.unit == IssueUnit::shared_read) needs |= 1u << 4;
        if (plan.unit == IssueUnit::shared_write) needs |= 1u << 5;
        if (plan.unit == IssueUnit::lsu) needs |= 1u << 6;
        if (plan.unit == IssueUnit::tma && plan.tma_store) needs |= 1u << 7;
        if (plan.unit == IssueUnit::sfu) needs |= 1u << 8;
        if (!plan.uniform_reads.empty()) needs |= 1u << 9;
        if (plan.later_uniform_rounds) urf_later = static_cast<uint32_t>(uniform_read_rounds(inst).size() - 1);
        is_halt = plan.unit == IssueUnit::halt ? 1u : 0u;
        holds_branch = (plan.unit == IssueUnit::control && inst.opcode != Opcode::ssy) ? 1u : 0u;
        is_probe = (plan.unit == IssueUnit::shared_read && is_mbar_predicate_writer(inst.opcode)) ? 1u : 0u;
    };

    std::array<uint32_t, rtl_warps> buf_has_head{}, buf_has_next{};
    std::array<uint32_t, rtl_warps> h_stall{}, h_wait{}, h_raise{}, h_sk{}, h_wc{}, h_wb{};
    std::array<uint32_t, rtl_warps> h_rb0{}, h_rb1{}, h_needs{}, h_urf{}, h_halt{}, h_hbr{}, h_prb{};
    std::array<uint32_t, rtl_warps> n_wait{}, n_sk{}, n_wc{}, n_wb{}, n_rb0{}, n_rb1{}, n_needs{};
    std::array<uint32_t, rtl_warps> depnz{}, sq_r{}, sq_w{}, sq_n{};
    std::array<uint32_t, rtl_warps> redir{}, prb_ret{}, sl_take{}, sl_clr{};

    const auto& front_end = front_end_.cur();
    const auto& depbars = depbar_.cur();
    const auto& shmem_counts = shmem_counts_.cur();
    for (std::size_t warp = 0; warp < front_end.size(); ++warp) {
        const auto& buf = front_end[warp].buffer.entries;
        if (buf.size() >= 1) {
            buf_has_head[warp] = 1;
            encode_entry(buf[0], h_stall[warp], h_wait[warp], h_raise[warp], h_sk[warp], h_wc[warp], h_wb[warp],
                h_rb0[warp], h_rb1[warp], h_needs[warp], h_urf[warp], h_halt[warp], h_hbr[warp], h_prb[warp]);
        }
        if (buf.size() >= 2) {
            buf_has_next[warp] = 1;
            uint32_t u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0;
            encode_entry(buf[1], u0, n_wait[warp], u1, n_sk[warp], n_wc[warp], n_wb[warp], n_rb0[warp], n_rb1[warp],
                n_needs[warp], u2, u3, u4, u5);
        }
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if (depbars[warp][bar] != 0) depnz[warp] |= 1u << bar;
        }
        sq_r[warp] = shmem_counts[warp].reads != 0 ? 1u : 0u;
        sq_w[warp] = shmem_counts[warp].writes != 0 ? 1u : 0u;
        sq_n[warp] = shmem_counts[warp].not_at_ram != 0 ? 1u : 0u;
        redir[warp] = (w.branch.has_value() && w.branch->warp == warp && w.branch->taken) ? 1u : 0u;
        prb_ret[warp] = (w.shmem.probe_returned == warp) ? 1u : 0u;
        sl_take[warp] = (w.shmem.wait_slot.has_value() && w.shmem.wait_slot->slot == warp) ? 1u : 0u;
        sl_clr[warp] = wait_slot_completed(w, static_cast<uint32_t>(warp)) ? 1u : 0u;
    }

    uint32_t rf_denied = 0;
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        if (rf_read_policy_.cur()[bank].denied != 0) rf_denied |= 1u << bank;
    }
    const uint32_t launch_tma = (cycle_ == 0 && launch_record_.cur().has_value()) ? 1u : 0u;
    uint32_t wr_valid = 0, wr_bank = 0;
    for (std::size_t i = 0; i < rf_writes.size(); ++i) {
        if (!rf_writes[i].has_value()) continue;
        wr_valid |= 1u << i;
        if (rf_writes[i]->reg % config_.rf_banks != 0) wr_bank |= 1u << i;
    }

    *issue_port_dump_ << cycle_;
    put_packed(buf_has_head, 1);
    put_packed(buf_has_next, 1);
    put_packed(h_stall, 5);
    put_packed(h_wait, 6);
    put_packed(h_raise, 6);
    put_packed(h_sk, 2);
    put_packed(h_wc, 2);
    put_packed(h_wb, 1);
    put_packed(h_rb0, 2);
    put_packed(h_rb1, 2);
    put_packed(h_needs, 10);
    put_packed(h_urf, 2);
    put_packed(h_halt, 1);
    put_packed(h_hbr, 1);
    put_packed(h_prb, 1);
    put_packed(n_wait, 6);
    put_packed(n_sk, 2);
    put_packed(n_wc, 2);
    put_packed(n_wb, 1);
    put_packed(n_rb0, 2);
    put_packed(n_rb1, 2);
    put_packed(n_needs, 10);
    put_packed(depnz, 6);
    put_packed(sq_r, 1);
    put_packed(sq_w, 1);
    put_packed(sq_n, 1);
    put_hex(rf_denied, 1);
    put_hex(launch_tma, 1);
    put_packed(redir, 1);
    put_packed(prb_ret, 1);
    put_packed(sl_take, 1);
    put_packed(sl_clr, 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::tma_queue)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::mma_queue)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::acc_ld)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::acc_st)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::read_queue)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::write_queue)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::lsu_queue)], 1);
    put_hex(w.credit_returns[static_cast<std::size_t>(Credit::tma_store_record)], 1);
    put_hex(wr_valid, 2);
    put_hex(wr_bank, 2);
    put_hex(w.issue.popped.has_value() ? 1u : 0u, 1);
    put_hex(w.issue.popped.value_or(0), 1);
    *issue_port_dump_ << '\n';
}

} // namespace nanosm
