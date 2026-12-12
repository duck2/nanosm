#pragma once

#include "profile.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

// The register files' timing: the offsets from an accepted issue that qtxc (its stall
// distances), the simulator (its bookings and pipelines) and the sanitizer (its horizons) all
// take from here.
//
// The convention: a depth counts the register stages from a request's presentation up to and
// including the RAM. A write at the RAM in cycle X lands at X's clock edge: a read sampled at X
// still sees the old word, one sampled from X + 1 the new one. Nothing is forwarded. The
// predicate file is flip-flops: a predicate presented at W is in the file from W + 1.

namespace nanosm {

// The issue register: one cycle from accepted issue to the RF address inputs.
inline constexpr uint32_t issue_register_stages = 1;

// The instruction memory's read, in cycles (fixed, not a profile field).
inline constexpr uint32_t instruction_read_cycles = 1;

// A fetch's grant to the first cycle its instruction can issue: the memory read, the landing
// cycle into an empty buffer, and the cycle it becomes readable.
inline constexpr uint32_t fetch_to_issue = instruction_read_cycles + 2;

// Accepted issue to the branch's resolve: its predicate is sampled, its next pc is chosen.
inline constexpr uint32_t issue_to_branch_resolve = issue_register_stages;

// Accepted issue to a conditional branch's predicate sample.
inline constexpr uint32_t issue_to_predicate_sample = issue_to_branch_resolve;

// A branch's accepted issue to the warp's next issue at the soonest: not taken, and taken
// (the target's fetch uncontended).
inline constexpr uint32_t branch_not_taken_interval = issue_to_branch_resolve + 1;
inline constexpr uint32_t branch_taken_interval = issue_to_branch_resolve + 1 + fetch_to_issue;

// A depbar counter zero in Q to the issue of an instruction that waits on it
// (src/machine/issue.cpp drive_depbar).
inline constexpr uint32_t depbar_zero_to_issue = 1;
// Minimum stall on an instruction that raises a depbar before an adjacent instruction
// waiting on it: a raise from zero enters depbar_nonzero_ one cycle after issue.
inline constexpr uint32_t depbar_raise_to_wait = 2;

// The same for a warp's shared-memory order counts (src/machine/shmem.cpp drive_shmem_counts).
inline constexpr uint32_t shmem_count_zero_to_issue = 1;

// Accepted issue to the first cycle of the read window: the soonest sample of a register
// the instruction reads, and the cycle every source must be written by. A register a memory
// unit reads later, after issue, counts as read from here too: the conservative answer for
// a RAW check.
inline constexpr uint32_t issue_to_sample = issue_register_stages;

// Accepted issue to the last cycle of the read window (rf.read_window_cycles cycles, the
// first at issue_to_sample). Each source is read in the cycle of the window issue booked for
// it (src/machine/rf.cpp), so it is read-owned through the last.
inline uint32_t issue_to_last_sample(const DeviceProfile& profile) {
    return issue_to_sample + profile.rf_read_window_cycles - 1;
}

// Whether the instruction is fixed-latency ALU, FPU or SFU work, which goes through the
// arithmetic pipeline. Everything else is dispatched to its unit.
inline bool uses_arithmetic_pipeline(const Instruction& inst) {
    return is_arithmetic(inst.opcode);
}

// Accepted issue to every operand at its unit: a read in the window's last cycle is at the
// RF output then.
inline uint32_t issue_to_operands(const DeviceProfile& profile) {
    return issue_to_last_sample(profile) + profile.rf_read_latency_cycles;
}

// The most uniform read rounds of an instruction that travels the dispatch pipeline (the
// mma.async's). A tma's later rounds feed its own holding register instead.
inline constexpr uint32_t dispatch_uniform_rounds = 2;

// Accepted issue to an engine instruction at its unit, its uniform operands read. One depth
// for every instruction: the dispatch pipeline keeps issue order.
inline uint32_t issue_to_dispatch(const DeviceProfile& profile) {
    return issue_to_sample + std::max(profile.rf_read_latency_cycles,
        profile.urf_read_latency_cycles + dispatch_uniform_rounds - 1);
}

// Accepted issue to a fixed result's presentation at the RF write port (or the predicate
// file's input).
inline uint32_t issue_to_port(const Instruction& inst, const DeviceProfile& profile) {
    return issue_to_operands(profile) + fixed_latency(inst, profile.timing);
}

// Accepted issue to the first cycle a read sample sees a fixed RF result.
inline uint32_t issue_to_visible(const Instruction& inst, const DeviceProfile& profile) {
    return issue_to_port(inst, profile) + profile.rf_write_depth_cycles + 1;
}

// Accepted issue to the first cycle a fixed predicate result is in the file.
inline uint32_t issue_to_predicate_visible(const Instruction& inst, const DeviceProfile& profile) {
    return issue_to_port(inst, profile) + 1;
}

// The floor under every RF write's visibility, fixed or not. No writer is faster: the read
// window is not in it.
inline uint32_t earliest_rf_visible(const DeviceProfile& profile) {
    return issue_to_sample + profile.rf_read_latency_cycles + 1 + profile.rf_write_depth_cycles + 1;
}

// Accepted issue to the earliest cycle this instruction's RF destination can become visible:
// exact for a fixed result, the floor for the others. WAW and WAR are judged on it.
inline uint32_t issue_to_visible_min(const Instruction& inst, const DeviceProfile& profile) {
    return uses_arithmetic_pipeline(inst) ? issue_to_visible(inst, profile) : earliest_rf_visible(profile);
}

// The URF's ports (fixed).
inline constexpr uint32_t urf_read_ports = 2;
inline constexpr uint32_t urf_write_ports = 1;

// Accepted issue to the sample of the uniform registers the instruction reads in its first
// round (the same cycle as its vector registers).
inline constexpr uint32_t issue_to_urf_sample = issue_register_stages;

// Accepted issue to the uniform ALU's output.
inline uint32_t issue_to_uniform_alu_output(const DeviceProfile& profile) {
    return issue_to_urf_sample + profile.urf_read_latency_cycles + profile.urf_alu_latency_cycles;
}

// The longest uniform writer's path to the URF write port: the least
// urf.issue_to_port_cycles the profile may declare. r2ur's vector register comes through the
// read window like any other.
inline uint32_t urf_longest_writer_path(const DeviceProfile& profile) {
    return std::max(issue_to_uniform_alu_output(profile), issue_to_operands(profile));
}

// Accepted issue to a uniform writer's presentation at the URF write port (the same for
// every writer).
inline uint32_t issue_to_urf_port(const DeviceProfile& profile) {
    return profile.urf_issue_to_port_cycles;
}

// Accepted issue to the first cycle a sample sees the written uniform register.
inline uint32_t issue_to_urf_visible(const DeviceProfile& profile) {
    return issue_to_urf_port(profile) + profile.urf_write_depth_cycles + 1;
}

// Accepted issue to a usetp's presentation at the predicate file's input. It writes no
// uniform register, so it is not padded to the URF write port.
inline uint32_t issue_to_usetp_port(const DeviceProfile& profile) {
    return issue_to_uniform_alu_output(profile);
}

// Accepted issue to the first cycle a usetp's predicate is in the file.
inline uint32_t issue_to_uniform_predicate_visible(const DeviceProfile& profile) {
    return issue_to_usetp_port(profile) + 1;
}

// The read rounds of a tma with this many coordinates: two uniform registers a round, the
// buffer and barrier registers first.
inline constexpr uint32_t tma_operand_rounds(uint32_t coordinates) {
    return 1 + (coordinates + 1) / 2;
}

// The registers round `round` of a tma samples, in operand order.
inline std::vector<uint8_t> tma_operand_round(const Instruction& inst, uint32_t round) {
    if (round == 0) return {inst.src0, inst.src2};
    std::vector<uint8_t> registers;
    const uint32_t coordinates = tma_coordinate_count(inst.opcode);
    for (uint32_t i = 2 * (round - 1); i < std::min(coordinates, 2 * round); ++i) {
        registers.push_back(static_cast<uint8_t>(inst.src1 + i));
    }
    return registers;
}

// Accepted issue to the sample of uniform read round `round`.
inline constexpr uint32_t issue_to_uniform_round_sample(uint32_t round) {
    return issue_to_urf_sample + round;
}

// Accepted issue to the sample of round `round` of a tma.
inline constexpr uint32_t issue_to_tma_round_sample(uint32_t round) {
    return issue_to_uniform_round_sample(round);
}

// Accepted issue to the cycle a tma's command is pushed into the TMA queue.
inline uint32_t issue_to_tma_command(uint32_t coordinates, const DeviceProfile& profile) {
    return issue_to_tma_round_sample(tma_operand_rounds(coordinates) - 1) + profile.urf_read_latency_cycles;
}

// The registers an instruction reads at issue (through the read window, or in a uniform
// round): each distinct source once.
inline std::vector<uint8_t> rf_read_round(const std::vector<uint8_t>& sources);

// An instruction's uniform reads as rounds of at most urf_read_ports registers. A tma and an
// mma.async take more than one round and read by operand position (a register named twice is
// read twice). Every other instruction reads each distinct register once, in one round.
inline std::vector<std::vector<uint8_t>> uniform_read_rounds(const Instruction& inst) {
    if (is_tma_opcode(inst.opcode)) {
        std::vector<std::vector<uint8_t>> rounds;
        for (uint32_t round = 0; round < tma_operand_rounds(tma_coordinate_count(inst.opcode)); ++round) {
            rounds.push_back(tma_operand_round(inst, round));
        }
        return rounds;
    }
    if (is_mma_async(inst.opcode)) return {{inst.src0, inst.src1}, {inst.src2}};
    const auto round = rf_read_round(uniform_sources(inst));
    if (round.empty()) return {};
    return {round};
}

inline std::vector<uint8_t> rf_read_round(const std::vector<uint8_t>& sources) {
    std::vector<uint8_t> round;
    for (const auto reg : sources) {
        if (std::find(round.begin(), round.end(), reg) == round.end()) round.push_back(reg);
    }
    return round;
}

// The message for an instruction that reads more distinct registers of one RF bank than the
// bank's read ports give in a read window (malformed for this machine: it could never
// issue), or none. Callers add the line or pc.
inline std::optional<std::string> rf_read_port_conflict(
    const Instruction& inst, const DeviceProfile& profile, const std::vector<uint8_t>& sources) {
    std::vector<std::vector<uint8_t>> banks(profile.rf_banks);
    for (const auto reg : rf_read_round(sources)) banks[reg % profile.rf_banks].push_back(reg);
    const auto reads = profile.rf_read_ports_per_bank * profile.rf_read_window_cycles;
    for (uint32_t bank = 0; bank < banks.size(); ++bank) {
        if (banks[bank].size() <= reads) continue;
        std::string registers;
        for (std::size_t i = 0; i < banks[bank].size(); ++i) {
            registers += (i == 0 ? "" : i + 1 == banks[bank].size() ? " and " : ", ") +
                ("r" + std::to_string(banks[bank][i]));
        }
        return "malformed instruction '" + format_instruction(inst, false, &profile.mma_shapes) +
            "': its distinct sources " +
            registers + " are in one RF bank (" + std::to_string(bank) + "), which reads " +
            std::to_string(reads) + " registers in a read window (rf.read_window_cycles)";
    }
    return std::nullopt;
}

} // namespace nanosm
