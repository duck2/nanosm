// The vector register file: the write calendar, the read window (each bank's read schedule,
// bubbles and read pipeline), the read and write port decisions, the write ports' pipelines,
// the RAM stage and the predicate files. Its cycle numbers and its edge convention are
// src/timing.hpp's.
// (Machine is one class, src/machine/machine.hpp. The list of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"

#include <algorithm>
#include <utility>

namespace nanosm {

// ===========================================================================
// The RF ports
// ===========================================================================

// The read schedule's and the write calendar's bookings own their ports. The async writers
// and readers share the ports those leave free in each bank, round-robin from the bank's
// cursor. A denied writer can set its bank's inhibit bit, a denied reader asks for a bubble:
// both through a register, a cycle after the denial.

// The calendar's stage that holds the bookings for the cycle `delay` cycles from now. The
// last stage is this cycle's.
std::size_t Machine::write_calendar_stage(uint32_t delay) const {
    if (delay >= write_calendar_.stages()) throw SimError("internal RF write booking beyond the write calendar");
    return write_calendar_.stages() - 1 - delay;
}

bool Machine::write_slot_free(uint32_t bank, uint32_t delay) const {
    const auto& booked = write_calendar_.stage(write_calendar_stage(delay));
    return !booked.has_value() || booked->at(bank) < config_.rf_write_ports_per_bank;
}

// Issue's booking of a write port of `bank`, `delay` cycles from now. It enters the calendar
// at this edge (drive_write_calendar).
void Machine::reserve_write(uint32_t bank, uint32_t delay, Wires& w) {
    if (delay == 0) throw SimError("internal RF write booking for the current cycle");
    if (!write_slot_free(bank, delay)) throw SimError("internal RF write booking over a full port");
    w.issue.rf_write_stage = write_calendar_stage(delay);
}

// A bank's writes booked for this cycle: the calendar's last stage.
uint32_t Machine::writes_booked_now(uint32_t bank) const {
    const auto& now = write_calendar_.last();
    return now.has_value() ? now->at(bank) : 0;
}

// The RF write decision: each bank with a ready async writer and a port free of fixed bookings
// offers a port. At most one late write is granted per cycle across all banks, picking the first
// offering bank in rf_write_bank_order_ and round-robin from that bank's cursor. A booking is
// never displaced. The owed bit, inhibit bit, bank cursors and bank order: drive_rf_write_policy.
Machine::RfWriteDecision Machine::decide_rf_writes(const RfWriteRequests& requests) const {
    RfWriteDecision decision;
    decision.granted.writeback.assign(requests.writeback.size(), 0);
    const auto& policy = rf_write_policy_.cur();
    std::array<std::vector<uint8_t>, limits::rf_banks> ready_per_bank;
    uint32_t offering_banks = 0;
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        auto& ready = ready_per_bank[bank];
        ready.assign(requests.size(), 0);
        for (std::size_t line = 0; line < ready.size(); ++line) {
            const auto& write = requests[line];
            ready[line] = write.has_value() && write->reg % config_.rf_banks == bank ? 1 : 0;
        }
        auto& state = decision.banks[bank];
        state.fixed = writes_booked_now(bank);
        state.ready = std::find(ready.begin(), ready.end(), 1) != ready.end();
        state.offered = state.ready && state.fixed < config_.rf_write_ports_per_bank;
        state.cursor_after = policy.at(bank).cursor;
        if (state.offered) ++offering_banks;
    }
    decision.contested_offer = offering_banks >= 2;
    for (const uint8_t bank : rf_write_bank_order_.cur()) {
        if (!decision.banks[bank].offered) continue;
        decision.winning_bank = bank;
        auto& state = decision.banks[bank];
        const auto choice = round_robin_grant(ready_per_bank[bank], policy.at(bank).cursor, 1);
        for (const auto line : choice.granted) decision.granted[line] = 1;
        state.granted = !choice.granted.empty();
        state.ports = static_cast<uint32_t>(choice.granted.size());
        state.cursor_after = choice.cursor_after;
        break;
    }
    return decision;
}

// The RF write port this cycle: fixed results enter their banks' stage-0 registers, and the one
// granted async write enters the shared late-write stage-0 register through shmem's local select
// plus the load buffer and acc.ld inputs.
void Machine::rf_write_port(const FixedRfWrites& fixed, const RfWriteRequests& requests, Wires& w) {
    w.rf_fixed_stage0_writes.assign(rf_fixed_write_stage0_.count(), std::nullopt);
    w.rf_late_stage0_write.reset();
    std::vector<uint32_t> port_uses(config_.rf_banks, 0);
    for (const auto& write : fixed) {
        const auto bank = write.reg % config_.rf_banks;
        if (port_uses[bank] == config_.rf_write_ports_per_bank) {
            throw SimError("internal: more RF writes than write ports in bank " +
                std::to_string(bank) + " at cycle " + std::to_string(cycle_));
        }
        trace_->rf_write(cycle_, write.warp, write.reg, bank);
        w.rf_fixed_stage0_writes[std::size_t{bank} * config_.rf_write_ports_per_bank + port_uses[bank]++] = write;
    }
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        if (port_uses[bank] != w.rf_write.banks[bank].fixed) {
            throw SimError("internal: RF bank " + std::to_string(bank) + " was booked for " +
                std::to_string(w.rf_write.banks[bank].fixed) + " fixed writes and got " + std::to_string(port_uses[bank]) +
                " at cycle " + std::to_string(cycle_));
        }
    }
    // (T) The trace counts the async writes and the ready writers not written.
    for (std::size_t line = 0; line < requests.size(); ++line) {
        if (!requests[line].has_value()) continue;
        if (w.rf_write.granted[line] == 0) {
            trace_->rf_async_wait();
        } else {
            trace_->rf_async_write();
        }
    }
    const auto take_late = [&](std::optional<RfWrite> candidate, bool granted) {
        if (!granted) return;
        if (!candidate.has_value()) {
            throw SimError("internal: RF write granted to an empty late writer at cycle " + std::to_string(cycle_));
        }
        if (w.rf_late_stage0_write.has_value()) {
            throw SimError("internal: more than one late RF write granted at cycle " + std::to_string(cycle_));
        }
        const auto bank = candidate->reg % config_.rf_banks;
        if (port_uses[bank] >= config_.rf_write_ports_per_bank) {
            throw SimError("internal: more RF writes than write ports in bank " +
                std::to_string(bank) + " at cycle " + std::to_string(cycle_));
        }
        trace_->rf_write(cycle_, candidate->warp, candidate->reg, bank);
        ++port_uses[bank];
        w.rf_late_stage0_write = std::move(candidate);
    };
    const auto shmem_late = shmem_rf_write(requests, w.rf_write.granted);
    take_late(shmem_late, shmem_late.has_value());
    take_late(requests.load_buffer, w.rf_write.granted.load_buffer != 0);
    take_late(requests.acc_ld, w.rf_write.granted.acc_ld != 0);
}

// Stage-0 output for RF write port `port`: the fixed stage-0 register, merged 2:1 on each bank's
// last write port with the shared late stage-0 register when it targets that bank. Fixed and late
// writes on the same bank's last port are mutually exclusive by construction.
const std::optional<RfWrite>& Machine::rf_stage0_output(std::size_t port) const {
    const auto& fixed = rf_fixed_write_stage0_.cur()[port];
    const auto ports_per_bank = config_.rf_write_ports_per_bank;
    if (port % ports_per_bank != ports_per_bank - 1) return fixed;
    const auto& late = rf_late_write_stage0_.cur();
    const auto bank = port / ports_per_bank;
    if (!late.has_value() || late->reg % config_.rf_banks != bank) return fixed;
    if (fixed.has_value()) {
        throw SimError("internal: fixed and late RF writes collided at stage 0 in bank " +
            std::to_string(bank) + " at cycle " + std::to_string(cycle_));
    }
    return late;
}

// The write at the RAM stage of RF write port `port` now (from Q only). At rf.write_depth_cycles
// == 1 the stage-0 2:1 merge drives the RAM directly.
const std::optional<RfWrite>& Machine::rf_ram_write(std::size_t port) const {
    return config_.rf_write_depth_cycles == 1 ? rf_stage0_output(port) : rf_write_pipes_[port].last();
}

// The RAM stage: each write port's write at the RAM now lands at this cycle's edge
// (land_rf_writes). Its depbar completion is presented now, and the sanitizer takes its registers
// as readable from the next cycle.
void Machine::rf_ram_stage(Wires& w) {
    for (std::size_t port = 0; port < rf_write_pipes_.size(); ++port) {
        const auto& write = rf_ram_write(port);
        if (!write.has_value()) continue;
        if (write->clear_depbar.has_value()) {
            record_depbar_completion(w, write->warp, *write->clear_depbar,
                "depbar underflow on sb" + std::to_string(*write->clear_depbar));
        }
        for (const auto reg : write->visible_regs) sanitizer_.record_reg_ready(write->warp, reg, cycle_ + 1);
    }
}

// The RF writes at their RAM now: each goes through its own write port with its lane
// enables, and the memory lands it at the clock edge.
void Machine::land_rf_writes() {
    for (std::size_t port = 0; port < rf_write_pipes_.size(); ++port) {
        const auto& write = rf_ram_write(port);
        if (!write.has_value()) continue;
        if (write->values.size() != config_.lanes) throw SimError("internal: an RF write of the wrong lane count");
        const auto address = rf_address(write->warp, write->reg);
        rf_.write(address.bank, address.row, write->values, write->lane_enables, "RF write port",
            static_cast<uint32_t>(port % config_.rf_write_ports_per_bank));
    }
}

// The predicate files (flip-flops): a predicate presented now is in the file from the next
// cycle, in its enabled lanes. Each register takes at most one write a cycle because a
// kernel keeps one write per predicate in flight (Sanitizer::check_pred_waw).
void Machine::drive_predicates(const Wires& w) {
    for (const auto& write : w.predicate_writes) {
        if (write.predicate >= predicates_per_warp) throw SimError("internal: a write of predicate p" +
            std::to_string(write.predicate));
        const auto index = predicate_index(write.warp, write.predicate);
        const uint64_t next = (predicates_.cur()[index] & ~write.lane_enables) | (write.bits & write.lane_enables);
        predicates_.set_next(index, next, "drive_predicates");
    }
}

// ---- the read window ----

// The stage of a bank's read schedule (and of its bubbles) for the cycle `delay` cycles from
// now. The last stage is this cycle's.
std::size_t Machine::read_schedule_stage(uint32_t delay) const {
    if (delay > config_.rf_read_window_cycles) throw SimError("internal RF read booking beyond the read window");
    return config_.rf_read_window_cycles - delay;
}

// Whether `bank`'s read port is free for a booking `delay` cycles from now: no read booked
// there and no bubble.
bool Machine::read_cycle_free(uint32_t bank, uint32_t delay) const {
    const auto stage = read_schedule_stage(delay);
    return !rf_read_schedule_[bank].stage(stage).has_value() && !rf_read_bubbles_[bank].stage(stage).has_value();
}

// Issue's test of the read window, per bank the instruction reads: its distinct registers
// there and the window's cycles already taken (booked, or a bubble) are no more than the
// window. (Hardware keeps the taken count in a register beside the positions.)
bool Machine::reads_fit_window(const IssuePlan& plan) const {
    for (std::size_t i = 0; i < plan.reads.size(); ++i) {
        const auto bank = plan.read_banks[i];
        // Each bank once, at its first read.
        if (std::find(plan.read_banks.begin(), plan.read_banks.begin() + i, bank) != plan.read_banks.begin() + i) continue;
        auto needed = static_cast<uint32_t>(std::count(plan.read_banks.begin(), plan.read_banks.end(), bank));
        for (uint32_t delay = 1; delay <= config_.rf_read_window_cycles; ++delay) {
            if (!read_cycle_free(bank, delay)) ++needed;
        }
        if (needed > config_.rf_read_window_cycles) return false;
    }
    return true;
}

// Issue's bookings for the instruction accepted now: each read takes the earliest free cycle
// of its bank's window, in the order of its sources. They enter the schedule at this edge
// (drive_rf_read_schedule). Returns each read's cycle, counted from the issue.
Bounded<uint8_t, limits::round_reads> Machine::book_reads(uint32_t warp, const IssuePlan& plan, Wires& w) {
    Bounded<uint8_t, limits::round_reads> cycles;
    for (std::size_t i = 0; i < plan.reads.size(); ++i) {
        const auto bank = plan.read_banks[i];
        uint8_t cycle = 0;
        for (uint32_t delay = 1; delay <= config_.rf_read_window_cycles && cycle == 0; ++delay) {
            const bool taken_now = std::any_of(w.issue.rf_reads.begin(), w.issue.rf_reads.end(),
                [&](const RfReadBooking& booking) {
                    return booking.read.reg % config_.rf_banks == bank && booking.cycle == delay;
                });
            if (!taken_now && read_cycle_free(bank, delay)) cycle = static_cast<uint8_t>(delay);
        }
        if (cycle == 0) throw SimError("internal RF read booking with the bank's window full");
        w.issue.rf_reads.push_back(RfReadBooking{RfBookedRead{warp, plan.reads[i]}, cycle});
        cycles.push_back(cycle);
    }
    return cycles;
}

// The read schedule's reads now: each bank's booked read samples the RF through the bank's
// read port, whatever unit it is for. Its words enter the bank's read pipeline at this edge
// (drive_rf_read_pipes). Counted for check_round_reads.
void Machine::step_rf_window_reads(Wires& w) {
    w.rf_window_reads.assign(config_.rf_banks, std::nullopt);
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        const auto& booked = rf_read_schedule_[bank].last();
        if (!booked.has_value()) continue;
        ++w.round_reads.rf.at(bank);
        trace_->rf_read(cycle_, booked->warp, booked->reg, bank);
        w.rf_window_reads[bank] = RfReadWord{LaneWords(read_rf(booked->warp, booked->reg, "RF read: the read schedule")),
            booked->warp, booked->reg};
    }
}

// A booked read's words at its instruction's unit now, issue_to_operands after the issue:
// the stage of its bank's read pipeline that its cycle of the window implies. The last
// cycle's read is at the RF output, an earlier one in a holding stage.
const LaneWords& Machine::booked_operand(uint32_t warp, uint8_t reg, uint8_t cycle) const {
    if (cycle == 0 || cycle > config_.rf_read_window_cycles) throw SimError("internal: an RF read with no window cycle");
    const std::size_t stage = config_.rf_read_latency_cycles - 1 + (config_.rf_read_window_cycles - cycle);
    const auto& word = rf_read_pipes_[reg % config_.rf_banks].stage(stage);
    if (!word.has_value() || word->warp != warp || word->reg != reg) {
        throw SimError("internal: warp " + std::to_string(warp) + "'s read of r" + std::to_string(reg) +
            " is not in its bank's read pipeline at stage " + std::to_string(stage) + " at cycle " + std::to_string(cycle_));
    }
    return word->values;
}

// The async RF readers' decision, per bank: their requests share the read ports the read
// schedule leaves free now (a bubble is a free cycle), round-robin from the bank's cursor. A
// granted read samples the RF now. A pair's second register is outside the round-robin: it
// takes a port of its bank only if one is left, and asks for no bubble. The denied bit and
// the cursor: drive_rf_read_policy.
Machine::RfReadDecision Machine::decide_rf_reads(const RfReadRequests& requests) {
    static constexpr std::array<const char*, rf_readers> tags{"RF read: acc.st beat", "RF read: store data",
        "RF read: a shared-memory collect stage", "RF read: a shared-memory collect stage",
        "RF read: a load / store unit command slot"};
    RfReadDecision decision;
    std::array<bool, rf_readers> granted{};
    std::array<bool, rf_readers> pair_granted{};
    const auto& policy = rf_read_policy_.cur();
    std::vector<uint32_t> ports_used(config_.rf_banks, 0);
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        std::vector<uint8_t> ready(rf_readers, 0);
        for (std::size_t line = 0; line < ready.size(); ++line) {
            const auto& read = requests[line];
            ready[line] = read.has_value() && read->reg % config_.rf_banks == bank ? 1 : 0;
        }
        auto& state = decision.banks[bank];
        state.fixed = rf_read_schedule_[bank].last().has_value() ? 1 : 0;
        const auto choice = round_robin_grant(ready, policy.at(bank).cursor, config_.rf_read_ports_per_bank - state.fixed);
        for (const auto line : choice.granted) granted[line] = true;
        ports_used[bank] = state.fixed + static_cast<uint32_t>(choice.granted.size());
        state.ready = std::find(ready.begin(), ready.end(), 1) != ready.end();
        state.granted = !choice.granted.empty();
        state.denied = static_cast<std::size_t>(std::count(ready.begin(), ready.end(), 1)) > choice.granted.size();
        state.cursor_after = choice.cursor_after;
    }
    for (std::size_t line = 0; line < rf_readers; ++line) {
        const auto& read = requests[line];
        if (!granted[line] || !read->pair.has_value()) continue;
        const auto bank = *read->pair % config_.rf_banks;
        if (ports_used[bank] < config_.rf_read_ports_per_bank) {
            pair_granted[line] = true;
            decision.banks[bank].granted = true;
            ++ports_used[bank];
        }
    }
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) decision.banks[bank].ports = ports_used[bank] - decision.banks[bank].fixed;
    // The granted reads sample the RF now: every named read, then the pairs.
    const auto sample = [&](uint32_t warp, uint8_t reg, std::size_t line) {
        trace_->rf_read(cycle_, warp, reg, reg % config_.rf_banks);
        return LaneWords(read_rf(warp, reg, tags[line]));
    };
    for (std::size_t line = 0; line < rf_readers; ++line) {
        if (granted[line]) decision.granted[line].words = sample(requests[line]->warp, requests[line]->reg, line);
    }
    for (std::size_t line = 0; line < rf_readers; ++line) {
        if (pair_granted[line]) decision.granted[line].pair_words = sample(requests[line]->warp, *requests[line]->pair, line);
    }
    return decision;
}

// After the read stage: each bank's samples, the read schedule's and the async readers', fit
// its read ports, and the schedule's are what the read decision kept from the async readers.
void Machine::check_round_reads(const Wires& w) const {
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        const auto round = w.round_reads.rf[bank];
        const auto& decision = w.rf_read.banks[bank];
        if (round != decision.fixed || round + decision.ports > config_.rf_read_ports_per_bank) {
            throw SimError("internal: RF bank " + std::to_string(bank) + " sampled " + std::to_string(round) +
                " booked and " + std::to_string(decision.ports) + " async reads (read schedule: " +
                std::to_string(decision.fixed) + ") at cycle " + std::to_string(cycle_));
        }
    }
}

// The RF write decision's state, per bank, and the bank priority order across banks. owed: set
// by issue's booking to the bank, cleared by an offer (a ready writer with a port free of fixed
// bookings), and the set wins. inhibit: a writer is ready, fixed bookings fill the bank's write
// ports (no offer) and owed is set. Issue refuses bookings to the bank while it is set. The
// bank's cursor moves only on a grant, and the winning bank moves to the back of the priority
// order only on a contested (multi-bank) offer.
void Machine::drive_rf_write_policy(const Wires& w) {
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        const auto& cur = rf_write_policy_.cur()[bank];
        const auto& decision = w.rf_write.banks[bank];
        const bool booked = w.issue.rf_write_bank == bank;
        RfWritePolicy next;
        next.owed = booked || (cur.owed != 0 && !decision.offered) ? 1 : 0;
        next.inhibit = decision.ready && !decision.offered && cur.owed != 0 ? 1 : 0;
        next.cursor = decision.cursor_after;
        if (next != cur) rf_write_policy_.set_next(bank, next, "drive_rf_write_policy");
    }
    if (w.rf_write.contested_offer && w.rf_write.winning_bank.has_value()) {
        const auto& cur = rf_write_bank_order_.cur();
        const uint8_t winner = *w.rf_write.winning_bank;
        std::size_t pos = 0;
        while (pos < cur.size() && cur[pos] != winner) ++pos;
        if (pos == cur.size()) throw SimError("internal: winning RF bank missing from priority order");
        for (std::size_t i = pos; i + 1 < cur.size(); ++i) {
            if (cur[i + 1] != cur[i]) rf_write_bank_order_.set_next(i, cur[i + 1], "drive_rf_write_policy");
        }
        if (winner != cur.back()) rf_write_bank_order_.set_next(cur.size() - 1, winner, "drive_rf_write_policy");
    }
}

// The RF read decision's state, per bank. denied: a ready reader got no port (a booked read
// had it, or another reader). The cycle after, a bubble enters the bank's bubbles at the
// window's last cycle, rf.read_window_cycles + 2 cycles after the denial, only if a booked
// read also holds the bank's port that cycle and no bubble is already in flight.
void Machine::drive_rf_read_policy(const Wires& w) {
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        const auto& cur = rf_read_policy_.cur()[bank];
        const auto& decision = w.rf_read.banks[bank];
        RfReadPolicy next;
        next.denied = decision.denied ? 1 : 0;
        next.cursor = decision.cursor_after;
        if (next != cur) rf_read_policy_.set_next(bank, next, "drive_rf_read_policy");
        if (cur.denied != 0 && rf_read_schedule_[bank].last().has_value() && rf_read_bubbles_[bank].empty()) {
            rf_read_bubbles_[bank].push(RfReadBubble{}, "drive_rf_read_policy: a bubble");
            trace_->rf_read_bubble();
        }
    }
}

// The read schedules: each of issue's bookings enters its bank's schedule at the stage of
// its cycle.
void Machine::drive_rf_read_schedule(const Wires& w) {
    for (const auto& booking : w.issue.rf_reads) {
        rf_read_schedule_[booking.read.reg % config_.rf_banks].replace(
            read_schedule_stage(booking.cycle), booking.read, "drive_rf_read_schedule");
    }
}

// The read pipelines: each takes the read its bank's schedule sampled now.
void Machine::drive_rf_read_pipes(const Wires& w) {
    for (std::size_t bank = 0; bank < w.rf_window_reads.size(); ++bank) {
        if (w.rf_window_reads[bank].has_value()) rf_read_pipes_[bank].push(*w.rf_window_reads[bank], "drive_rf_read_pipes");
    }
}

// The RF write calendar: a booking made now enters at the stage of its cycle, added to the
// bank's count there.
void Machine::drive_write_calendar(const Wires& w) {
    if (!w.issue.rf_write_stage.has_value()) return;
    const auto stage = *w.issue.rf_write_stage;
    auto booked = write_calendar_.stage(stage).value_or(std::vector<uint32_t>(config_.rf_banks, 0));
    ++booked.at(w.issue.rf_write_bank.value());
    write_calendar_.replace(stage, std::move(booked), "drive_write_calendar");
}

// Split stage 0 (per-port fixed registers and the shared late register) and the downstream write
// pipelines (rf.write_depth_cycles - 1 stages per port, fed from stage 0's 2:1 merge).
void Machine::drive_rf_write_pipes(const Wires& w) {
    const bool has_downstream = config_.rf_write_depth_cycles > 1;
    for (std::size_t port = 0; port < rf_fixed_write_stage0_.count(); ++port) {
        if (has_downstream) {
            if (const auto& stage0 = rf_stage0_output(port); stage0.has_value()) {
                rf_write_pipes_[port].push(*stage0, "drive_rf_write_pipes");
            }
        }
        const auto& cur = rf_fixed_write_stage0_.cur()[port];
        const auto& next = w.rf_fixed_stage0_writes[port];
        if (cur.has_value() || next.has_value()) {
            rf_fixed_write_stage0_.set_next(port, next, "drive_rf_write_pipes");
        }
    }
    if (rf_late_write_stage0_.cur().has_value() || w.rf_late_stage0_write.has_value()) {
        rf_late_write_stage0_.set_next(w.rf_late_stage0_write, "drive_rf_write_pipes");
    }
}

// A masked instruction's write mask as lanes: the lanes whose predicate bit differs from the
// invert bit. PT is set in every lane, so @!PT is no lane.
uint64_t Machine::write_mask_lanes(const Warp& warp, const Instruction& inst) const {
    const uint64_t bits =
        inst.control.predicate == 7 ? full_mask() : predicates_.cur().at(predicate_index(warp.id, inst.control.predicate));
    return (inst.control.predicate_invert ? ~bits : bits) & full_mask();
}

// Where warp `warp`'s register `reg` is. Every warp takes rf_rows_per_warp_ rows of every
// bank, one warp after another from row 0.
Machine::RfAddress Machine::rf_address(uint32_t warp, uint32_t reg) const {
    return RfAddress{reg % config_.rf_banks, warp * rf_rows_per_warp_ + reg / config_.rf_banks};
}

// Every lane of one register, read through a read port of its bank now.
std::vector<uint32_t> Machine::read_rf(uint32_t warp, uint8_t reg, const char* tag) {
    const auto address = rf_address(warp, reg);
    const auto word = rf_.read(address.bank, address.row, tag);
    return std::vector<uint32_t>(word.begin(), word.end());
}

} // namespace nanosm
