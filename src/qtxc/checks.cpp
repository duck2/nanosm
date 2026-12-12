// The rules an instruction must pass whoever wrote it: check_instruction (qtxc's scheduler and the
// assembler, per source line) and the kernel-load checks (validate_kernel, check_kernel).

#include "qtxc/internal.hpp"
#include "timing.hpp"

#include <iomanip>
#include <optional>
#include <sstream>
#include <string>

namespace nanosm {
namespace qtxc_internal {

// Refuses an instruction whose distinct sources in one bank are more than a read window
// reads there (src/timing.hpp rf_read_port_conflict). `where` is "line N" or "pc N".
void check_rf_read_round(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (const auto conflict = rf_read_port_conflict(inst, profile, issue_sources(inst)); conflict.has_value()) {
        throw SimError(where + ": " + *conflict);
    }
}

namespace {

std::string cannot_be_masked(std::string_view name) {
    return std::string(name) + " cannot be masked (@p): only per-lane instructions can (arithmetic, mov, sread, ur2r, "
        "the special functions, cvt, setp, lds, sts, ldg, stg, ldg.v8, stg.v8)";
}

// An acc.ld / acc.st's words per row: a power of two, 4 or more (src/layout.hpp
// valid_tmem_row_words), and at most tmem's words.
void check_tmem_operand(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (inst.opcode != Opcode::acc_ld && inst.opcode != Opcode::acc_ld_v8 &&
        inst.opcode != Opcode::acc_st && inst.opcode != Opcode::acc_st_v8) {
        return;
    }
    const uint64_t tmem_words = uint64_t{profile.tmem_fine_banks} * profile.tmem_words_per_fine_bank;
    if (inst.imm <= 0 || !valid_tmem_row_words(static_cast<uint32_t>(inst.imm)) ||
        static_cast<uint64_t>(inst.imm) > tmem_words) {
        throw SimError(where + ": " + opcode_name(inst.opcode) + ": words per row " + std::to_string(inst.imm) +
            " must be a power of two, 4 or more and at most tmem's " + std::to_string(tmem_words) + " words");
    }
}

// Refuses a write mask (@p / @!p) on an instruction that cannot take one (src/isa.hpp
// can_be_masked). bra and bra.uni pass: their predicate is the condition. The refusal names the
// instruction as its source line wrote it, else its opcode.
void check_write_mask(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (!has_write_mask(inst) || inst.opcode == Opcode::bra || inst.opcode == Opcode::bra_uni ||
        can_be_masked(inst.opcode)) {
        return;
    }
    const auto written = inst.source.substr(0, inst.source.find_first_of(" \t"));
    throw SimError(where + ": " +
        cannot_be_masked(written.empty() ? opcode_name(inst.opcode, &profile.mma_shapes) : written));
}

// ldg.v8 / stg.v8 move a lane's eight words as one sector, so they need a profile whose sectors
// are 32 bytes. Scalar ldg / stg take any sector size.
void check_v8_sector(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (inst.opcode != Opcode::ldg_v8 && inst.opcode != Opcode::stg_v8) return;
    if (profile.gmem_sector_bytes == 32) return;
    throw SimError(where + ": " + opcode_name(inst.opcode) +
        " needs 32-byte sectors (a lane's eight words are one sector); this device profile has " +
        std::to_string(profile.gmem_sector_bytes) + "-byte sectors (gmem.sector_bytes)");
}

// The set depbar field of every form: a counter (sb0..sb5) or none (7). The six vector memory
// forms' own fields (src/isa.hpp has_read_depbar_field): the offset fits its immediate, and the
// read depbar is a counter or none and never the set field's counter.
void check_depbar_and_offset_fields(const Instruction& inst, const std::string& where) {
    if (inst.control.set_depbar == 6) {
        throw SimError(where + ": " + opcode_name(inst.opcode) + ": set depbar field 6 names no counter");
    }
    const auto read = inst.control.read_depbar;
    if (!has_read_depbar_field(inst.opcode)) {
        if (read != 7) throw SimError(where + ": " + opcode_name(inst.opcode) + " has no read depbar field");
        return;
    }
    if (inst.imm < encoding::vector_memory_immediate_min || inst.imm > encoding::vector_memory_immediate_max) {
        throw SimError(where + ": " + opcode_name(inst.opcode) + " offset " + std::to_string(inst.imm) +
            " does not fit its signed 19-bit immediate (" + std::to_string(encoding::vector_memory_immediate_min) +
            " .. " + std::to_string(encoding::vector_memory_immediate_max) + ")");
    }
    if (read == 6) throw SimError(where + ": " + opcode_name(inst.opcode) + ": read depbar field 6 names no counter");
    if (read != 7 && read == inst.control.set_depbar) {
        throw SimError(where + ": " + opcode_name(inst.opcode) + ": the read depbar and the set depbar both name sb" +
            std::to_string(read) + " (they must be different counters)");
    }
}

// ssy, sync and a predicated bra need a divergence stack, which a profile
// with core.divergence_stack_entries = 0 does not have.
void check_divergence_stack(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (profile.core_divergence_stack_entries == 0 && uses_divergence_stack(inst)) {
        throw SimError(where + ": " + (inst.opcode == Opcode::bra ? "a predicated bra" : opcode_name(inst.opcode)) +
            " needs the divergence stack, which this device profile does not have "
            "(core.divergence_stack_entries = 0)");
    }
}

// An mma.async names a shape the profile lists, with row spacings the profile's layout takes.
void check_mma_shape(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (!is_mma_async(inst.opcode)) return;
    const auto shape = mma_shape_of(profile, inst.opcode);
    const auto name = opcode_name(inst.opcode, &profile.mma_shapes);
    if (!shape.has_value()) {
        throw SimError(where + ": " + name + ": this device profile defines no mma shape for it (its list has " +
            std::to_string(profile.mma_shapes.size()) + " shapes)");
    }
    // The bytes the shape reads in a row: 16-byte pieces, k / 8 of them, rounded up. A swizzle64
    // spacing holds at least that. The dense layout takes no spacing.
    const uint32_t row_bytes = (shape->k + 7) / 8 * 16;
    for (const bool a_operand : {true, false}) {
        const auto spacing = mma_row_spacing(inst, a_operand);
        const std::string operand = a_operand ? "A" : "B";
        if (profile.mma_layout == TileLayout::dense) {
            if (spacing != mma_default_spacing) {
                throw SimError(where + ": " + name + ": the dense mma layout takes no row spacing (" + operand +
                    " names " + std::to_string(spacing) + ")");
            }
        } else if (!valid_swizzle64_spacing(spacing) || spacing < row_bytes) {
            throw SimError(where + ": " + name + ": " + operand + "'s row spacing " + std::to_string(spacing) +
                " must be a power of two bytes, 16 or more, and at least the " + std::to_string(row_bytes) +
                " bytes it reads per row");
        }
    }
}

// The refusal of an instruction this profile has no unit for: mbar.try_wait needs wait slots
// (sync.mbar_wait_slots), a tma the TMA queue (tma.queue_commands).
std::optional<std::string> unsupported_by_profile(const Instruction& inst, const DeviceProfile& profile) {
    if (is_mbar_try_wait(inst.opcode) && profile.mbar_wait_slots == 0) {
        return "mbar.try_wait is unsupported by this device profile";
    }
    if (is_tma_opcode(inst.opcode) && profile.tma_queue_commands == 0) {
        return "tma.load / tma.store are unsupported by this device profile";
    }
    return std::nullopt;
}

// Every rule but what the profile supports, in order.
void check_rules(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    check_write_mask(inst, profile, where);
    check_depbar_and_offset_fields(inst, where);
    check_divergence_stack(inst, profile, where);
    check_rf_read_round(inst, profile, where);
    check_mma_shape(inst, profile, where);
    check_tmem_operand(inst, profile, where);
    check_v8_sector(inst, profile, where);
}

} // namespace

// Every rule an instruction must pass on this profile: that the profile has its unit, check_rules,
// and the bounds of a TMA descriptor's address and the mbar immediates. Kernel load does not call
// it: check_kernel applies check_rules per pc.
void check_instruction(const Instruction& inst, const DeviceProfile& profile, const std::string& where) {
    if (const auto refusal = unsupported_by_profile(inst, profile); refusal.has_value()) {
        throw SimError(where + ": " + *refusal);
    }
    check_rules(inst, profile, where);
    if (is_tma_opcode(inst.opcode) &&
        (inst.imm < 0 || inst.imm % 64 != 0 || static_cast<uint64_t>(inst.imm) + 64 > profile.shmem_bytes)) {
        throw SimError(where + ": tma descriptor address must be 64-byte aligned and in shmem");
    }
    if (inst.opcode == Opcode::mbar_init_i && (inst.imm <= 0 || inst.imm > 0x7fff)) {
        throw SimError(where + ": mbar expected count must be 1..32767");
    }
    if (inst.opcode == Opcode::mbar_arrive_expect_tx_i && inst.imm < 0) {
        throw SimError(where + ": mbar tx byte count cannot be negative");
    }
    if ((inst.opcode == Opcode::mbar_test_wait_i || inst.opcode == Opcode::mbar_try_wait_i) &&
        inst.imm != 0 && inst.imm != 1) {
        throw SimError(where + ": mbar parity must be 0 or 1");
    }
}

} // namespace qtxc_internal

namespace {

// Refuses a word whose opcode the instruction set does not have, or that sets a bit its form does
// not define (src/isa.hpp reserved_bit). It runs before anything reads the word's fields.
void check_words(const Kernel& kernel) {
    for (std::size_t index = 0; index < kernel.words.size(); ++index) {
        const auto word = kernel.words[index];
        std::ostringstream hex;
        hex << std::hex << std::setw(16) << std::setfill('0') << word;
        const auto opcode = static_cast<unsigned>((word >> encoding::opcode_shift) & encoding::opcode_mask);
        if (!is_known_opcode(static_cast<Opcode>(opcode))) {
            std::ostringstream value;
            value << std::hex << std::setw(2) << std::setfill('0') << opcode;
            throw SimError("kernel pc " + std::to_string(8 * index) + ": word 0x" + hex.str() + " has opcode 0x" +
                value.str() + ", which instruction-set revision " + std::to_string(isa_revision) + " does not have");
        }
        const auto bit = reserved_bit(word);
        if (!bit.has_value()) continue;
        throw SimError("kernel pc " + std::to_string(8 * index) + ": word 0x" + hex.str() + " ('" +
            format_instruction(decode(word), false) + "') sets bit " + std::to_string(*bit) +
            ", which its form does not define; a reserved bit must be zero (this reader is instruction-set "
            "revision " + std::to_string(isa_revision) + ")");
    }
}

} // namespace

bool requires_uniform_mask(Opcode opcode) {
    if (!is_known_opcode(opcode)) return false;
    if (opcode == Opcode::bra_uni || opcode == Opcode::r2ur) return true;
    const auto unit = opcode_info(opcode).unit;
    if (unit == IssueUnit::tma || unit == IssueUnit::mma ||
        unit == IssueUnit::acc_load || unit == IssueUnit::acc_store) {
        return true;
    }
    if (unit == IssueUnit::shared_read || unit == IssueUnit::shared_write || unit == IssueUnit::lsu) {
        const auto& form = form_info(opcode);
        for (std::size_t slot = 1; slot < 4; ++slot) {
            if (form.operands[slot].file == RegisterFile::uniform) return true;
        }
    }
    return false;
}

void validate_kernel(const Kernel& kernel) {
    if (kernel.profile_name.empty()) throw SimError("kernel has no profile name");
    if (kernel.register_count > 256) throw SimError("kernel register count exceeds 256");
    if (kernel.words.empty()) throw SimError("kernel contains no instructions");
    check_words(kernel);
    std::vector<Instruction> decoded;
    decoded.reserve(kernel.words.size());
    for (const auto word : kernel.words) decoded.push_back(decode(word));
    if (kernel.register_count != register_count(decoded)) {
        throw SimError("kernel register count does not match its instructions");
    }
}

void check_kernel(const Kernel& kernel, const DeviceProfile& profile) {
    check_words(kernel);
    // What the profile has no unit for is refused for the kernel as a whole.
    for (const auto word : kernel.words) {
        if (const auto refusal = unsupported_by_profile(decode(word), profile); refusal.has_value()) {
            throw SimError(*refusal);
        }
    }
    std::optional<Instruction> prev;
    for (std::size_t index = 0; index < kernel.words.size(); ++index) {
        const auto inst = decode(kernel.words[index]);
        check_rules(inst, profile, "kernel pc " + std::to_string(8 * index));
        if (prev.has_value()) {
            const uint8_t overlap = static_cast<uint8_t>(depbar_raise_mask(*prev) & inst.control.wait_mask);
            if (overlap != 0 && prev->control.stall < depbar_raise_to_wait) {
                uint8_t bar = 0;
                while ((overlap & (1u << bar)) == 0) ++bar;
                throw SimError("kernel pc " + std::to_string(8 * (index - 1)) + ": '" +
                    format_instruction(*prev, false, &profile.mma_shapes) + "' raises sb" + std::to_string(bar) +
                    " with stall=" + std::to_string(prev->control.stall) + " before pc " +
                    std::to_string(8 * index) + " waits on it (stall >= " + std::to_string(depbar_raise_to_wait) +
                    " is required)");
            }
        }
        prev = inst;
        // Every uniform register it names is one the profile's URF has.
        if (is_tma_opcode(inst.opcode) &&
            uint32_t{inst.src1} + tma_coordinate_count(inst.opcode) > profile.urf_registers) {
            throw SimError("kernel pc " + std::to_string(8 * index) + ": '" + format_instruction(inst, false) +
                "' names coordinates past this profile's last uniform register, ur" +
                std::to_string(profile.urf_registers - 1));
        }
        auto named = uniform_sources(inst);
        if (const auto dst = uniform_destination(inst); dst.has_value()) named.push_back(*dst);
        for (const auto reg : named) {
            if (reg < profile.urf_registers) continue;
            throw SimError("kernel pc " + std::to_string(8 * index) + ": '" +
                format_instruction(inst, false, &profile.mma_shapes) + "' names uniform register ur" +
                std::to_string(reg) + ", outside this profile's " + std::to_string(profile.urf_registers) +
                " (urf.registers)");
        }
    }
}

} // namespace nanosm
