// The arithmetic pipeline: an instruction from its issue to its operands (taken from the RF
// banks' read pipelines, src/machine/rf.cpp), the ALU, the FPU and the special-function unit
// (black boxes), and their results at the RF write port (the writes booked for this cycle)
// and the predicate file (a setp's).
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"
#include "machine/internal.hpp"
#include "machine/sfu.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace nanosm {

namespace {

// A float's bits, a NaN as the machine's one NaN (0x7fc00000), so that the host's NaN
// payloads do not leak into the machine. fadd does not go through this: its NaN is the
// host's sum as it comes.
uint32_t canonical_float(float value) {
    if (std::isnan(value)) return 0x7fc00000u;
    return float_bits(value);
}

// IEEE maxNum: one NaN yields the other operand. +0 is preferred over -0.
uint32_t float_max_bits(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_float(a_bits);
    const float b = bits_float(b_bits);
    if (std::isnan(a) && std::isnan(b)) return 0x7fc00000u;
    if (std::isnan(a)) return b_bits;
    if (std::isnan(b)) return a_bits;
    if (a == 0.0f && b == 0.0f) {
        return (std::signbit(a) && std::signbit(b)) ? a_bits : float_bits(0.0f);
    }
    return a > b ? a_bits : b_bits;
}

// IEEE minNum: one NaN yields the other operand. -0 is preferred over +0.
uint32_t float_min_bits(uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_float(a_bits);
    const float b = bits_float(b_bits);
    if (std::isnan(a) && std::isnan(b)) return 0x7fc00000u;
    if (std::isnan(a)) return b_bits;
    if (std::isnan(b)) return a_bits;
    if (a == 0.0f && b == 0.0f) {
        return (std::signbit(a) || std::signbit(b)) ? float_bits(-0.0f) : a_bits;
    }
    return a < b ? a_bits : b_bits;
}

// A subnormal word as zero of its sign. The FPU and the special-function unit have no
// subnormals: every single-precision operation of the two takes its inputs and gives its
// result through this. NaNs and infinities pass.
uint32_t no_subnormal(uint32_t bits) { return (bits & 0x7f800000u) == 0 ? bits & 0x80000000u : bits; }

// setp.f32's comparisons, IEEE's: eq, lt, le, gt and ge are ordered (a NaN makes them false),
// ne is not (a NaN makes it true), and -0 equals +0. A subnormal input is zero of its sign,
// so it equals either zero.
bool float_compare(Comparison comparison, uint32_t a_bits, uint32_t b_bits) {
    const float a = bits_float(no_subnormal(a_bits));
    const float b = bits_float(no_subnormal(b_bits));
    switch (comparison) {
    case Comparison::eq_f: return a == b;
    case Comparison::ne_f: return a != b;
    case Comparison::lt_f: return a < b;
    case Comparison::le_f: return a <= b;
    case Comparison::gt_f: return a > b;
    case Comparison::ge_f: return a >= b;
    default: break;
    }
    throw SimError("internal: an integer comparison on the FPU");
}

__extension__ typedef unsigned __int128 Wide; // GCC's: 128 bits hold any exactly aligned sum below

// fma's a x b + c: exact, then rounded once to single precision, to nearest even. The
// simulator's own integer arithmetic, not the host's fmaf. It gives IEEE's result, a
// subnormal included (the caller flushes that). The smaller term is shifted down with one
// sticky bit, which sits far below the rounding point, so the rounding is the exact sum's.
uint32_t fused_multiply_add(uint32_t a, uint32_t b, uint32_t c) {
    constexpr uint32_t sign_bit = 0x80000000u;
    constexpr uint32_t infinity = 0x7f800000u;
    constexpr uint32_t nan = 0x7fc00000u;
    const auto is_nan = [](uint32_t x) { return (x & 0x7fffffffu) > infinity; };
    const auto is_inf = [](uint32_t x) { return (x & 0x7fffffffu) == infinity; };
    const auto is_zero = [](uint32_t x) { return (x & 0x7fffffffu) == 0; };
    if (is_nan(a) || is_nan(b) || is_nan(c)) return nan;
    const uint32_t product_sign = (a ^ b) & sign_bit;
    const uint32_t c_sign = c & sign_bit;
    if (is_inf(a) || is_inf(b)) {
        if (is_zero(a) || is_zero(b)) return nan;
        if (is_inf(c) && c_sign != product_sign) return nan;
        return product_sign | infinity;
    }
    if (is_inf(c)) return c;
    if (is_zero(a) || is_zero(b)) {
        if (!is_zero(c)) return c;
        return product_sign == c_sign ? product_sign : 0u;
    }
    // A finite word as significand x 2^exponent (a subnormal: no hidden bit).
    const auto significand = [](uint32_t x) -> uint64_t {
        const uint32_t field = (x >> 23) & 0xffu;
        return (x & 0x7fffffu) | (field != 0 ? 0x800000u : 0u);
    };
    const auto exponent = [](uint32_t x) -> int32_t {
        const auto field = static_cast<int32_t>((x >> 23) & 0xffu);
        return (field != 0 ? field : 1) - 150;
    };
    Wide product = static_cast<Wide>(significand(a) * significand(b)) << 64;
    int32_t product_exponent = exponent(a) + exponent(b) - 64;
    Wide addend = static_cast<Wide>(significand(c)) << 64;
    int32_t addend_exponent = is_zero(c) ? product_exponent : exponent(c) - 64;
    const auto shift_down = [](Wide x, int32_t distance) -> Wide {
        if (distance == 0) return x;
        if (distance >= 128) return x != 0 ? 1 : 0;
        const Wide lost = x & ((Wide{1} << distance) - 1);
        return (x >> distance) | (lost != 0 ? 1 : 0);
    };
    int32_t e = product_exponent;
    if (product_exponent >= addend_exponent) {
        addend = shift_down(addend, product_exponent - addend_exponent);
    } else {
        product = shift_down(product, addend_exponent - product_exponent);
        e = addend_exponent;
    }
    Wide magnitude = 0;
    uint32_t sign = product_sign;
    if (product_sign == c_sign) {
        magnitude = product + addend;
    } else if (product >= addend) {
        magnitude = product - addend;
    } else {
        magnitude = addend - product;
        sign = c_sign;
    }
    if (magnitude == 0) return 0u;
    const auto high = static_cast<uint64_t>(magnitude >> 64);
    const int32_t top = high != 0 ? 127 - std::countl_zero(high)
                                  : 63 - std::countl_zero(static_cast<uint64_t>(magnitude));
    // The exponent of the result's last bit: 24 bits from its top, at most down to 2^-149.
    int32_t last = std::max(top + e - 23, -149);
    const int32_t below = last - e;
    Wide kept = 0;
    if (below <= 0) {
        kept = magnitude << -below;
    } else if (below < 128) {
        kept = magnitude >> below;
        const Wide rest = magnitude & ((Wide{1} << below) - 1);
        const Wide half = Wide{1} << (below - 1);
        if (rest > half || (rest == half && (kept & 1) != 0)) ++kept;
    }
    if (kept == 0) return sign;
    if (kept == Wide{1} << 24) {
        kept >>= 1;
        ++last;
    }
    const auto bits = static_cast<uint32_t>(kept);
    if (bits < 0x800000u) return sign | bits; // subnormal (2^-149 units)
    const int32_t biased = last + 150;
    if (biased >= 255) return sign | infinity;
    return sign | static_cast<uint32_t>(biased) << 23 | (bits & 0x7fffffu);
}
template <typename Operation, typename... Words>
uint32_t single_precision(Operation operation, Words... words) {
    return no_subnormal(operation(no_subnormal(words)...));
}

// The operations src/isa.hpp's table gives `unit`, by name, each once (a register and an
// immediate form share one), in opcode order. With `uniform`, only those whose second source
// may be a uniform register.
std::string operations_of(IssueUnit unit, bool uniform) {
    std::vector<std::string> names;
    for (uint32_t value = 0; value < isa_tables::opcodes.size(); ++value) {
        const auto opcode = static_cast<Opcode>(value);
        if (opcode_info(opcode).unit != unit || (uniform && !takes_uniform_source(opcode))) continue;
        const auto name = opcode_name(opcode);
        if (std::find(names.begin(), names.end(), name) == names.end()) names.push_back(name);
    }
    std::string list;
    for (const auto& name : names) list += (list.empty() ? "" : ", ") + name;
    return list;
}

// Whether `unit` takes a setp: its results then carry a tag that sends a predicate to the
// predicate file instead of the RF write port.
bool takes_setp(IssueUnit unit) {
    for (uint32_t value = 0; value < isa_tables::opcodes.size(); ++value) {
        const auto opcode = static_cast<Opcode>(value);
        if (opcode_info(opcode).unit == unit && is_setp(opcode)) return true;
    }
    return false;
}

} // namespace

// ===========================================================================
// Arithmetic pipeline
// ===========================================================================

// The arithmetic pipeline in the RF read stage: the instruction in its last stage has its
// operands at its unit and executes. The one in stage 0 (accepted last cycle) samples its
// uniform registers, and its write mask with them: those lanes AND the issue cycle's active
// mask are the result's lane enables. Its vector registers are the read schedule's to read.
void Machine::step_arithmetic_reads(Wires& w) {
    if (const auto& ready = arithmetic_reads_.last(); ready.has_value()) execute_arithmetic(*ready);
    const auto& first = arithmetic_reads_.stage(0);
    if (!first.has_value()) return;
    auto sampled = *first;
    sampled.uniform_operands =
        read_urf_round(w, sampled.warp, sampled.uniform_reads, "URF read: the issue register's round");
    if (has_write_mask(sampled.instruction)) {
        sampled.active_mask &= write_mask_lanes(warps_[sampled.warp], sampled.instruction);
    }
    w.arithmetic_sampled = std::move(sampled);
}

// The arithmetic pipeline after this cycle: the instruction in stage 0 goes on with what it
// sampled now, and issue's accepted instruction enters stage 0.
void Machine::drive_arithmetic_reads(const Wires& w) {
    if (w.arithmetic_sampled.has_value()) {
        arithmetic_reads_.replace(0, w.arithmetic_sampled, "drive_arithmetic_reads: the sample");
    }
    if (w.issue.arithmetic.has_value()) arithmetic_reads_.push(*w.issue.arithmetic, "drive_arithmetic_reads");
}

void Machine::execute_arithmetic(const ArithmeticRead& pending) {
    auto& warp = warps_.at(pending.warp);
    const auto& inst = pending.instruction;
    // A panic names the instruction's own pc (the warp's has moved on).
    const auto fail = [&](const std::string& reason) {
        throw_issue_panic(IssueSite{cycle_, pending.warp, pending.pc, inst, &config_.mma_shapes}, reason);
    };
    LaneWords result(config_.lanes, 0);
    // Each distinct source register was read once and is in its bank's read pipeline now,
    // at the stage its booked cycle implies: an operand named twice is one read.
    Bounded<const LaneWords*, limits::round_reads> operands;
    for (std::size_t i = 0; i < pending.reads.size(); ++i) {
        operands.push_back(&booked_operand(pending.warp, pending.reads[i], pending.read_cycles.at(i)));
    }
    const auto operand = [&](uint8_t reg, uint32_t lane) {
        for (std::size_t i = 0; i < pending.reads.size(); ++i) {
            if (pending.reads[i] == reg) return (*operands[i])[lane];
        }
        throw SimError("internal arithmetic operand was not among its reads");
    };
    // The second source: a vector register's lane or, with the U bit, the instruction's one
    // uniform register, the same word in every lane.
    const auto source_b = [&](uint32_t lane) {
        return inst.src1_uniform ? pending.uniform_operands.at(0) : operand(inst.src1, lane);
    };
    switch (inst.opcode) {
    case Opcode::sread:
        // The per-lane special registers. WARP_ID / N_WARPS are usread's.
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            switch (static_cast<SpecialReg>(inst.imm)) {
            case SpecialReg::lane_id: result[lane] = lane; break;
            case SpecialReg::thread_id: result[lane] = warp.id * config_.lanes + lane; break;
            default: fail("invalid special register for sread (WARP_ID / N_WARPS are read with usread)");
            }
        }
        break;
    case Opcode::mov:
        std::fill(result.begin(), result.end(), static_cast<uint32_t>(inst.imm));
        break;
    case Opcode::ur2r:
        // The uniform operand latched at the sample, into every lane.
        std::fill(result.begin(), result.end(), pending.uniform_operands.at(0));
        break;
    case Opcode::add:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) + source_b(lane);
        }
        break;
    case Opcode::sub:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) - source_b(lane);
        }
        break;
    case Opcode::addi:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) + static_cast<uint32_t>(inst.imm);
        }
        break;
    case Opcode::shli:
        if (inst.imm < 0 || inst.imm > 31) fail("shift outside 0..31");
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) << inst.imm;
        }
        break;
    case Opcode::shri:
        if (inst.imm < 0 || inst.imm > 31) fail("shift outside 0..31");
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) >> inst.imm;
        }
        break;
    case Opcode::xori:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) ^ static_cast<uint32_t>(inst.imm);
        }
        break;
    case Opcode::andi:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) & static_cast<uint32_t>(inst.imm);
        }
        break;
    case Opcode::ori:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) | static_cast<uint32_t>(inst.imm);
        }
        break;
    case Opcode::and_:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) & source_b(lane);
        }
        break;
    case Opcode::or_:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) | source_b(lane);
        }
        break;
    case Opcode::xor_:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) ^ source_b(lane);
        }
        break;
    // Register shifts use the low 5 bits of the per-lane amount: the datapath is a 5-bit
    // shifter, so the masking is the hardware, not a silently repaired error.
    case Opcode::shl:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) << (source_b(lane) & 31);
        }
        break;
    case Opcode::shr:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = operand(inst.src0, lane) >> (source_b(lane) & 31);
        }
        break;
    case Opcode::fadd:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(
                [](uint32_t a, uint32_t b) { return float_bits(bits_float(a) + bits_float(b)); },
                operand(inst.src0, lane), source_b(lane));
        }
        break;
    case Opcode::fmul:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(
                [](uint32_t a, uint32_t b) { return canonical_float(bits_float(a) * bits_float(b)); },
                operand(inst.src0, lane), source_b(lane));
        }
        break;
    case Opcode::fsub:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(
                [](uint32_t a, uint32_t b) { return canonical_float(bits_float(a) - bits_float(b)); },
                operand(inst.src0, lane), source_b(lane));
        }
        break;
    case Opcode::fmax:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(float_max_bits, operand(inst.src0, lane), source_b(lane));
        }
        break;
    case Opcode::fmin:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(float_min_bits, operand(inst.src0, lane), source_b(lane));
        }
        break;
    case Opcode::mul24:
        // The low 24 bits of each source, unsigned: the low 32 bits of their 48-bit product.
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            const uint64_t a = operand(inst.src0, lane) & 0xffffffu;
            const uint64_t b = source_b(lane) & 0xffffffu;
            result[lane] = static_cast<uint32_t>(a * b);
        }
        break;
    case Opcode::setp_eq_f32:
    case Opcode::setp_ne_f32:
    case Opcode::setp_lt_f32:
    case Opcode::setp_le_f32:
    case Opcode::setp_gt_f32:
    case Opcode::setp_ge_f32:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] =
                float_compare(opcode_info(inst.opcode).compare, operand(inst.src0, lane), source_b(lane)) ? 1u : 0u;
        }
        break;
    case Opcode::fma:
        // One rounding of the exact a x b + c (fused_multiply_add above).
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(fused_multiply_add, operand(inst.src0, lane), source_b(lane),
                operand(inst.src2, lane));
        }
        break;
    case Opcode::cvt_pack:
        // Its inputs are single precision, so a subnormal is zero. Its results are halves,
        // whose subnormals are kept.
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = static_cast<uint32_t>(float_to_half_bits(no_subnormal(operand(inst.src0, lane)))) |
                static_cast<uint32_t>(float_to_half_bits(no_subnormal(source_b(lane)))) << 16;
        }
        break;
    case Opcode::ex2:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(sfu_ex2, operand(inst.src0, lane));
        }
        break;
    case Opcode::rcp:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(sfu_rcp, operand(inst.src0, lane));
        }
        break;
    case Opcode::lg2:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(sfu_lg2, operand(inst.src0, lane));
        }
        break;
    case Opcode::rsqrt:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            result[lane] = single_precision(sfu_rsqrt, operand(inst.src0, lane));
        }
        break;
    case Opcode::setp_eq:
    case Opcode::setp_ne:
    case Opcode::setp_lt:
    case Opcode::setp_le:
    case Opcode::setp_gt:
    case Opcode::setp_ge:
    case Opcode::setpi_eq:
    case Opcode::setpi_ne:
    case Opcode::setpi_lt:
    case Opcode::setpi_le:
    case Opcode::setpi_gt:
    case Opcode::setpi_ge:
    case Opcode::setp_lt_s32:
    case Opcode::setp_le_s32:
    case Opcode::setp_gt_s32:
    case Opcode::setp_ge_s32:
    case Opcode::setpi_lt_s32:
    case Opcode::setpi_le_s32:
    case Opcode::setpi_gt_s32:
    case Opcode::setpi_ge_s32:
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            const auto rhs = is_setp_immediate(inst.opcode)
                ? static_cast<uint32_t>(inst.imm)
                : source_b(lane);
            result[lane] = compare_setp(inst.opcode, operand(inst.src0, lane), rhs);
        }
        break;
    default: fail("non-arithmetic instruction in RF read pipeline");
    }
    // Into its unit's black box: at its output register the unit's latency from now, at
    // the write port it booked. Every lane computes whatever the lane enables: the port,
    // its cycle and the booking do not depend on the mask.
    arithmetic_black_boxes_[static_cast<std::size_t>(arithmetic_unit(inst))].deliver(
        ArithmeticResult{warp.id, inst.dst, is_setp(inst.opcode), result, pending.active_mask}, cycle_,
        "execute_arithmetic");
}

// The units' results at their output registers now, each the write it booked at the RF write
// port for this cycle, the slowest unit's first. No depbar: a fixed result's visibility is
// known at its issue. A setp's result goes to the predicate file instead.
Machine::FixedRfWrites Machine::arithmetic_rf_writes() const {
    FixedRfWrites writes;
    for (const auto unit : units_slowest_first_) {
        const auto& result = arithmetic_black_boxes_[static_cast<std::size_t>(unit)].output();
        if (!result.has_value() || result->predicate) continue;
        writes.push_back(RfWrite{result->warp, result->dst, result->values, result->lane_enables, std::nullopt, {}});
    }
    return writes;
}

// A setp's result at its unit's output now goes to the predicate file: a bit per lane, in its
// enabled lanes. Two units' setps may present in one cycle. They are then different
// predicates or different warps: one write per predicate is ever in flight.
void Machine::present_setp_predicate(Wires& w) const {
    for (const auto& black_box : arithmetic_black_boxes_) {
        const auto& result = black_box.output();
        if (!result.has_value() || !result->predicate) continue;
        uint64_t bits = 0;
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            if (result->values[lane] != 0) bits |= uint64_t{1} << lane;
        }
        w.predicate_writes.push_back(PredicateWrite{result->warp, result->dst, bits, result->lane_enables});
    }
}

// Which unit executes a fixed-latency instruction: the one src/isa.hpp's opcode table names.
Machine::ArithmeticUnit Machine::arithmetic_unit(const Instruction& inst) {
    if (is_alu_operation(inst.opcode)) return ArithmeticUnit::alu;
    if (is_fpu_operation(inst.opcode)) return ArithmeticUnit::fpu;
    if (is_sfu_operation(inst.opcode)) return ArithmeticUnit::sfu;
    throw SimError("internal: an instruction with no fixed-latency unit in the arithmetic pipeline");
}

// ===========================================================================
// The three units as black boxes (src/machine/blackbox.hpp)
// ===========================================================================
//
// A unit takes an instruction when it executes (the arithmetic pipeline's last stage): its
// vector operands, the one uniform word it read, the instruction, its warp and its lane
// enables. It computes the whole result then (execute_arithmetic) and holds it for its
// latency, to its output register. What a real unit holds in its stages is not simulated.
void Machine::declare_arithmetic_black_boxes() {
    const auto& c = config_;
    const uint64_t lanes = c.lanes;
    const uint64_t lane_bits = lanes * 32;
    // Each register is read in the cycle of the read window its instruction booked, and is
    // in its bank's read pipeline when the unit starts: at the RF output or a holding stage.
    const auto operands = [&](uint64_t words) {
        return BlackBoxPort{std::to_string(words) + " vector operand" + (words == 1 ? "" : "s"), words * lane_bits,
            "the RF banks' read pipelines (in the open): the RF output or a holding stage, by each read's booked cycle"};
    };
    const BlackBoxPort control{"instruction, warp, lane enables", 64 + bits_for(c.core_warps) + lanes,
        "the arithmetic pipeline's last stage (in the open)"};
    // The uniform word an instruction read (ur2r's source, or a second source with the U
    // bit). It is sampled in the cycle after issue and travels the arithmetic pipeline.
    const auto uniform_operand = [&](const std::string& name) {
        return BlackBoxPort{name, 32, "the arithmetic pipeline's last stage (in the open)"};
    };
    // Each unit's operations are the opcodes the table gives it. The warp and destination
    // travel with a result because the write port needs them: the write was booked ahead,
    // but a booking does not say where the result goes.
    const auto declare = [&](ArithmeticUnit unit, IssueUnit issue_unit, BlackBoxDeclaration black_box) {
        auto& at = arithmetic_black_boxes_[static_cast<std::size_t>(unit)];
        const bool setp = takes_setp(issue_unit);
        black_box.unit = Unit::arithmetic;
        black_box.operations = operations_of(issue_unit, false);
        black_box.outputs = {BlackBoxPort{
            std::string("result (warp, destination, lanes' words, lane enables") + (setp ? ", predicate tag)" : ")"),
            bits_for(c.core_warps) + 8 + lane_bits + lanes + (setp ? 1 : 0) + 1, at.name() + " (in the open)"}};
        at.build(black_box);
        black_boxes_.push_back(std::move(black_box));
    };

    // The ALU: the integer ops, mov, sread, ur2r, setp's integer compares.
    {
        BlackBoxDeclaration alu("ALU");
        alu.latency = c.timing.alu;
        alu.latency_from = "core.alu_latency_cycles";
        alu.inputs = {operands(2),
            uniform_operand("uniform operand (ur2r's; the second source of " + operations_of(IssueUnit::alu, true) + ")"),
            control};
        declare(ArithmeticUnit::alu, IssueUnit::alu, std::move(alu));
    }

    // The FPU: the float ops, setp.f32 and mul24, every lane each cycle. With a uniform
    // source an instruction's vector operands are one fewer.
    {
        BlackBoxDeclaration fpu("FPU");
        fpu.latency = c.timing.fadd;
        fpu.latency_from = "core.fadd_latency_cycles";
        fpu.inputs = {operands(3),
            uniform_operand("uniform operand (the second source of " + operations_of(IssueUnit::fpu, true) +
                "; fma's is its multiplicand b)"),
            control};
        declare(ArithmeticUnit::fpu, IssueUnit::fpu, std::move(fpu));
    }

    // The special-function unit (ex2, rcp, lg2, rsqrt). It serves sfu.lanes lanes a cycle,
    // so an instruction's lane groups start one a cycle: its latency counts them, and issue
    // keeps two of its instructions that many cycles apart (the interval). What it computes
    // is not opaque (src/machine/sfu.cpp). Its stages and its timing are the box.
    {
        const uint64_t groups = (lanes + c.sfu_lanes - 1) / c.sfu_lanes;
        BlackBoxDeclaration sfu("special-function unit");
        sfu.latency = c.timing.sfu;
        sfu.latency_from = "ceil(lanes / sfu.lanes) - 1 + sfu.latency_cycles";
        sfu.interval = static_cast<uint32_t>(groups);
        sfu.inputs = {operands(1), control};
        declare(ArithmeticUnit::sfu, IssueUnit::sfu, std::move(sfu));
    }
}

} // namespace nanosm
