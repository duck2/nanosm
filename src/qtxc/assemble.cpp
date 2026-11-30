// Hand-assembly parser, emitter, and assembler (src/qtxc/): emit_asm formats
// a scheduled AssemblyProgram; assemble_asm parses assembly text (physical
// registers and explicit {control} blocks), validates it against the profile,
// and encodes it into a Kernel.

#include "qtxc/internal.hpp"

#include <limits>
#include <regex>
#include <sstream>
#include <tuple>
#include <unordered_map>

namespace nanosm {
namespace {

std::optional<uint32_t> parse_reg_index(std::string_view digits) {
    uint32_t value = 0;
    for (const char c : digits) {
        if (value > (std::numeric_limits<uint32_t>::max() - 9u) / 10u) return std::nullopt;
        value = value * 10u + static_cast<uint32_t>(c - '0');
    }
    return value;
}

std::pair<uint8_t, bool> parse_phys_pred(const std::string& text, uint32_t line) {
    auto value = text;
    bool invert = !value.empty() && value.front() == '!';
    if (invert) value.erase(value.begin());
    if (value == "PT") return {7, invert};
    if (value.size() == 2 && value[0] == 'p' && value[1] >= '0' && value[1] <= '6') {
        return {static_cast<uint8_t>(value[1] - '0'), invert};
    }
    throw SimError("line " + std::to_string(line) + ": bad predicate '" + text + "'");
}

uint8_t parse_bar(const std::string& value, uint32_t line) {
    if (value.size() == 3 && value[0] == 's' && value[1] == 'b' && value[2] >= '0' && value[2] <= '5') {
        return static_cast<uint8_t>(value[2] - '0');
    }
    throw SimError("line " + std::to_string(line) + ": expected sb0..sb5, got '" + value + "'");
}

Control parse_control(const std::string& text, uint32_t line) {
    Control control;
    if (text.empty()) return control;
    if (text.front() != '{' || text.back() != '}') {
        throw SimError("line " + std::to_string(line) + ": malformed control block '" + text + "'");
    }
    for (const auto& item : split(text.substr(1, text.size() - 2), ',')) {
        const auto equals = item.find('=');
        if (equals == std::string::npos) {
            throw SimError("line " + std::to_string(line) + ": malformed control item '" + item + "'");
        }
        const auto name = trim(item.substr(0, equals)), value = trim(item.substr(equals + 1));
        if (name == "pred") {
            std::tie(control.predicate, control.predicate_invert) = parse_phys_pred(value, line);
        } else if (name == "stall") {
            const auto stall = parse_value(value, {}, line);
            if (stall < 0 || stall > 31) throw SimError("line " + std::to_string(line) + ": stall must be 0..31");
            control.stall = static_cast<uint8_t>(stall);
        } else if (name == "set") {
            control.set_depbar = value == "-" ? 7 : parse_bar(value, line);
        } else if (name == "read") {
            control.read_depbar = value == "-" ? 7 : parse_bar(value, line);
        } else if (name == "wait") {
            control.wait_mask = 0;
            if (value != "-") {
                for (const auto& bar : split(value, '|')) control.wait_mask |= static_cast<uint8_t>(1u << parse_bar(bar, line));
            }
        } else {
            throw SimError("line " + std::to_string(line) + ": unknown control field '" + name + "'");
        }
    }
    return control;
}

struct PhysBinder final : RegBinder {
    const DeviceProfile& profile;
    explicit PhysBinder(const DeviceProfile& p) : profile(p) {}

    uint32_t vreg(const std::string& text, uint32_t line) override {
        if (!is_phys_reg(text)) throw SimError("line " + std::to_string(line) + ": expected register, got '" + text + "'");
        const auto value = parse_reg_index(std::string_view(text).substr(1));
        if (!value.has_value() || *value > 255) throw SimError("line " + std::to_string(line) + ": register must fit eight bits");
        return *value;
    }

    uint32_t ureg(const std::string& text, uint32_t line) override {
        if (!is_phys_ureg(text)) {
            throw SimError("line " + std::to_string(line) + ": expected uniform register (ur0..ur" +
                std::to_string(profile.urf_registers - 1) + "), got '" + text + "'");
        }
        const auto value = parse_reg_index(std::string_view(text).substr(2));
        if (!value.has_value() || *value >= profile.urf_registers) {
            throw SimError("line " + std::to_string(line) + ": uniform register '" + text +
                "' is outside this profile's " + std::to_string(profile.urf_registers) + " (urf.registers)");
        }
        return *value;
    }

    uint32_t pred_dst(const std::string& text, const std::string& what, uint32_t line) override {
        const auto [pred, invert] = parse_phys_pred(text, line);
        if (pred == 7 || invert) throw SimError("line " + std::to_string(line) + ": " + what + " destination must be p0..p6");
        return pred;
    }

    bool is_reg_like(std::string_view text) const override { return is_phys_ureg(text) || is_phys_reg(text); }
    bool is_ureg_like(std::string_view text) const override { return is_phys_ureg(text); }
    bool valid_addr_base(std::string_view text, bool uniform) const override {
        if (!uniform) return is_phys_reg(text);
        static const std::regex raw(R"(^[A-Za-z]+[0-9]+$)");
        return std::regex_match(text.begin(), text.end(), raw);
    }

    void check_span(uint32_t first, bool uniform, uint32_t count, uint32_t line, const std::string& what) const override {
        if (count < 2) return;
        if (uniform) {
            if (first + count > profile.urf_registers) {
                throw SimError("line " + std::to_string(line) + ": the coordinates ur" + std::to_string(first) +
                    " .. ur" + std::to_string(first + count - 1) + " pass this profile's last uniform register, ur" +
                    std::to_string(profile.urf_registers - 1));
            }
            return;
        }
        if (first + count > 256) {
            throw SimError("line " + std::to_string(line) + ": " +
                (what.starts_with("acc.") ? "accumulator" : "global vector") + " register range wraps");
        }
    }

    void check_shift(Opcode, int32_t, const std::string&, const std::string&, uint32_t) const override {}
    bool is_qtx() const override { return false; }

    void place_sources(Instruction& inst, const std::vector<std::string>& srcs) {
        std::vector<UniformSrc> parsed;
        for (const auto& s : srcs) {
            if (is_phys_ureg(s)) parsed.push_back({s, 1, ureg(s, inst.line), false});
            else parsed.push_back({s, 0, vreg(s, inst.line), false});
        }
        std::array<uint32_t, 4> regs{};
        place_uniform_sources(inst.opcode, inst.line, inst.source, parsed,
            inst.opcode == Opcode::fma, regs, inst.src1_uniform);
        inst.src0 = static_cast<uint8_t>(regs[1]);
        inst.src1 = static_cast<uint8_t>(regs[2]);
        if (inst.opcode == Opcode::fma) inst.src2 = static_cast<uint8_t>(regs[3]);
    }
};

AssemblyProgram parse_asm(std::string_view written, const DeviceProfile& profile) {
    const std::string source(written);
    auto scan = scan_layout(source, profile, true);
    AssemblyProgram program;
    program.sections = std::move(scan.sections);
    program.objects = std::move(scan.objects);
    auto constants = std::move(scan.constants);

    ExpressionNames expr_names{&program.objects, &program.sections, true};
    ExpressionScope expr_scope(&expr_names);

    PhysBinder binder(profile);
    std::unordered_map<std::string, std::size_t> label_index;
    std::vector<PendingBranch> pending_branches;
    std::istringstream input{source};
    std::string raw;
    uint32_t line = 0;
    std::size_t next_section = 0;

    while (std::getline(input, raw)) {
        ++line;
        auto clean = trim(raw.substr(0, raw.find(';')));
        if (clean.empty()) continue;
        peel_labels(clean, line, program.instructions.size(), constants, label_index, program.labels);
        if (clean.empty()) continue;

        if (is_directive(clean, ".equ")) {
            handle_equ_directive(trim(clean.substr(4)), line, constants, label_index, program.constants);
            continue;
        }
        if (clean.starts_with(".profile")) {
            if (!program.profile_name.empty()) throw SimError("line " + std::to_string(line) + ": duplicate .profile");
            std::tie(program.profile_name, program.profile_fingerprint) = parse_profile_directive(trim(clean.substr(8)), line);
            continue;
        }
        if (is_directive(clean, ".flag")) { program.flags.push_back(parse_flag_directive(trim(clean.substr(5)), line)); continue; }
        if (is_directive(clean, ".name")) { program.register_names.push_back(parse_name_directive(trim(clean.substr(5)), line)); continue; }
        if (handle_common_directive(clean, line, profile, constants, program.sections, next_section, program.warps)) continue;
        if (clean.front() == '.') throw SimError("line " + std::to_string(line) + ": unsupported directive '" + clean + "'");

        std::string control_text;
        if (const auto brace = clean.find('{'); brace != std::string::npos) {
            control_text = trim(clean.substr(brace));
            clean = trim(clean.substr(0, brace));
        }
        std::optional<std::pair<uint8_t, bool>> prefix_pred;
        if (!clean.empty() && clean.front() == '@') {
            const auto end = clean.find_first_of(" \t");
            if (end == std::string::npos) throw SimError("line " + std::to_string(line) + ": predicate has no instruction");
            prefix_pred = parse_phys_pred(clean.substr(1, end - 1), line);
            clean = trim(clean.substr(end + 1));
        }

        const auto space = clean.find_first_of(" \t");
        const auto op = clean.substr(0, space);
        const auto tail = space == std::string::npos ? std::string{} : trim(clean.substr(space + 1));
        const auto args = tail.empty() ? std::vector<std::string>{} : operands(tail);

        Instruction inst;
        inst.line = line;
        inst.source = clean;
        inst.control = parse_control(control_text, line);
        if (prefix_pred.has_value()) {
            if ((inst.control.predicate != 7 || inst.control.predicate_invert) &&
                (inst.control.predicate != prefix_pred->first || inst.control.predicate_invert != prefix_pred->second)) {
                throw SimError("line " + std::to_string(line) + ": conflicting predicate controls");
            }
            inst.control.predicate = prefix_pred->first;
            inst.control.predicate_invert = prefix_pred->second;
        }

        ParsedOp parsed;
        const auto mnemonic_op = opcode_for_mnemonic(op);
        const auto form = mnemonic_op.has_value() ? opcode_info(*mnemonic_op).form : Form::no_operands;

        if (op == "ld.param.u32" || op == "ld.param.f32") {
            throw SimError("line " + std::to_string(line) +
                ": ld.param is qtx; assembly writes the umov and the lds.uni it stands for");
        } else if (op == "wait") {
            throw SimError("line " + std::to_string(line) + ": wait is qtx; assembly writes nop {wait=sb0|...}");
        } else if (op == "fence.g") {
            throw SimError("line " + std::to_string(line) + ": fence.g is qtx; assembly writes nop {wait=sb0|...}");
        } else if (op == "mbar.arrive.release" || op == "mbar.arrive.relaxed" ||
                   op == "mbar.arrive.expect_tx.release" || op == "mbar.arrive.expect_tx.relaxed") {
            const auto bare = op.substr(0, op.rfind('.'));
            throw SimError("line " + std::to_string(line) + ": " + op + " is qtx; assembly writes " + bare +
                " with the counters it waits for, {wait=sb0|...}");
        } else if (op == "mov") {
            expect_count(args, 2, line);
            inst.dst = static_cast<uint8_t>(binder.vreg(args[0], line));
            if (is_phys_reg(args[1])) { inst.opcode = Opcode::addi; inst.src0 = static_cast<uint8_t>(binder.vreg(args[1], line)); }
            else { inst.opcode = Opcode::mov; inst.imm = parse_value(args[1], constants, line); }
        } else if (op.starts_with("setp.")) {
            expect_count(args, 3, line);
            inst.dst = static_cast<uint8_t>(binder.pred_dst(args[0], "setp", line));
            const bool immediate = !binder.is_reg_like(args[2]);
            inst.opcode = parse_setp_opcode(op, false, immediate, false, line);
            if (immediate) { inst.src0 = static_cast<uint8_t>(binder.vreg(args[1], line)); inst.imm = parse_value(args[2], constants, line); }
            else binder.place_sources(inst, {args[1], args[2]});
        } else if (form == Form::uniform_binary) {
            expect_count(args, 3, line);
            inst.opcode = *mnemonic_op;
            inst.dst = static_cast<uint8_t>(binder.ureg(args[0], line));
            inst.src0 = static_cast<uint8_t>(binder.ureg(args[1], line));
            inst.src1 = static_cast<uint8_t>(binder.ureg(args[2], line));
        } else if (form == Form::vector_binary || form == Form::vector_ternary) {
            const bool ternary = form == Form::vector_ternary;
            expect_count(args, ternary ? 4u : 3u, line);
            inst.opcode = *mnemonic_op;
            inst.dst = static_cast<uint8_t>(binder.vreg(args[0], line));
            binder.place_sources(inst, ternary ? std::vector{args[1], args[2], args[3]} : std::vector{args[1], args[2]});
        } else if (parse_standard_op(binder, op, args, clean, constants, profile, line, parsed)) {
            inst.opcode = parsed.opcode;
            inst.dst = static_cast<uint8_t>(parsed.regs[0]);
            inst.src0 = static_cast<uint8_t>(parsed.regs[1]);
            inst.src1 = static_cast<uint8_t>(parsed.regs[2]);
            inst.src2 = static_cast<uint8_t>(parsed.regs[3]);
            inst.imm = parsed.imm;
            if (!parsed.branch_target.empty()) pending_branches.push_back({program.instructions.size(), parsed.branch_target, line});
        } else {
            throw SimError("line " + std::to_string(line) + ": unknown opcode '" + op + "'");
        }
        program.instructions.push_back(std::move(inst));
    }

    if (program.instructions.empty()) throw SimError("kernel contains no instructions");
    for (const auto& branch : pending_branches) {
        const auto [_, displacement] = resolve_branch(branch, program.instructions.size(), label_index, program.labels);
        program.instructions[branch.inst].imm = displacement;
    }
    return program;
}

} // namespace

std::string emit_asm(const AssemblyProgram& program) {
    std::ostringstream out;
    out << "; scheduled qtx assembly: controls are part of the instruction word\n";
    out << "; {pred, stall, set, read, wait}; six warp-local depbar counters sb0..sb5\n\n";
    out << ".profile " << program.profile_name << ", 0x"
        << format_profile_fingerprint(program.profile_fingerprint) << "\n\n";
    if (program.warps != 0) out << ".warps " << program.warps << '\n';
    for (const auto& section : program.sections) out << format_section_directive(section, false) << '\n';
    for (const auto& flag : program.flags) out << format_flag_directive(flag) << '\n';
    for (const auto& object : program.objects) out << format_object_directive(object) << '\n';
    for (const auto& [name, value] : program.constants) out << ".equ " << name << ", " << value << '\n';
    if (program.warps != 0 || !program.sections.empty() || !program.constants.empty() || !program.objects.empty()) out << '\n';
    for (const auto& entry : program.register_names) out << format_name_directive(entry) << '\n';
    if (!program.register_names.empty()) out << '\n';
    for (std::size_t index = 0; index < program.instructions.size(); ++index) {
        for (const auto& label : program.labels) {
            if (label.instruction_index == index) out << label.name << ":\n";
        }
        const auto& inst = program.instructions[index];
        out << "        " << inst.text << ' ' << format_control(inst.control);
        if (index < program.notes.size() && !program.notes[index].empty()) out << " ; " << program.notes[index];
        out << '\n';
    }
    return out.str();
}

Kernel assemble_asm(std::string_view source, const DeviceProfile& profile) {
    validate_device_profile(profile);
    const auto program = parse_asm(source, profile);
    const auto expected = device_profile_fingerprint(profile);
    if (program.profile_name.empty()) throw SimError("assembly has no .profile directive");
    if (program.profile_name != profile.name || program.profile_fingerprint != expected) {
        throw SimError(
            "assembly profile '" + program.profile_name + "@" +
            format_profile_fingerprint(program.profile_fingerprint) + "' does not match '" +
            profile.name + "@" + format_profile_fingerprint(expected) + "' (the fingerprint stamps the device "
            "profile and the instruction-set revision, " + std::to_string(isa_revision) + " here)");
    }
    Kernel kernel;
    kernel.register_count = register_count(program.instructions);
    kernel.profile_name = program.profile_name;
    kernel.profile_fingerprint = program.profile_fingerprint;
    kernel.warps = program.warps;
    kernel.sections = program.sections;
    kernel.flags = program.flags;
    kernel.symbols = program.constants;
    for (const auto& section : program.sections) kernel.symbols.emplace_back(section.name, static_cast<int32_t>(section.address));
    for (const auto& object : program.objects) kernel.symbols.emplace_back(object.name, static_cast<int32_t>(object.address));
    kernel.objects = program.objects;
    kernel.register_names = program.register_names;
    check_kernel_image(kernel, profile);
    kernel.words.reserve(program.instructions.size());
    for (std::size_t index = 0; index < program.instructions.size(); ++index) {
        const auto& inst = program.instructions[index];
        const auto at = "line " + std::to_string(inst.line);
        if (sets_depbar(inst.opcode) && inst.control.set_depbar >= 6) throw SimError(at + ": memory operation requires set=sb0..sb5");
        if (!sets_depbar(inst.opcode) && inst.control.set_depbar != 7) throw SimError(at + ": this opcode cannot set a depbar");
        if ((is_setp(inst.opcode) || is_usetp(inst.opcode)) && inst.dst >= 7) {
            throw SimError(at + ": " + opcode_name(inst.opcode) + " destination must be p0..p6");
        }
        if (is_mbar_predicate_writer(inst.opcode) && inst.dst >= 7) throw SimError(at + ": mbar wait predicate destination must be p0..p6");
        check_instruction(inst, profile, at);
        if (has_displacement(inst.opcode)) {
            const auto target = static_cast<int64_t>(index + 1) * 8 + inst.imm;
            if (inst.imm % 8 != 0 || target < 0 || static_cast<uint64_t>(target / 8) >= program.instructions.size()) {
                throw SimError(at + ": invalid branch displacement");
            }
        }
        kernel.words.push_back(encode(inst));
    }
    return kernel;
}

Kernel assemble_asm_file(const std::string& path, const DeviceProfile& profile) { return assemble_asm(read_file(path), profile); }

Kernel compile_and_assemble(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads) {
    const auto program = compile_qtx(source, profile, check_unwritten_reads);
    auto kernel = assemble_asm(emit_asm(program), profile);
    kernel.warnings = program.warnings;
    return kernel;
}

Kernel compile_and_assemble_file(const std::string& path, const DeviceProfile& profile) {
    return compile_and_assemble(read_file(path), profile);
}

} // namespace nanosm
