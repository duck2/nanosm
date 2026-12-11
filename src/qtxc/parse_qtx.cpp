// The qtx front end: parses qtx source into an IrProgram with virtual register IDs and symbolic
// branch targets. It lowers what only qtx has (ld.param, wait, fence.g, not, fneg, fabs, constant
// operands, an arrival's .release / .relaxed) and records the launch flags each line names. The
// forms assembly shares go through parse_standard_op (parse_common.cpp).

#include "qtxc/internal.hpp"

#include <algorithm>
#include <regex>
#include <sstream>
#include <unordered_map>

namespace nanosm {
namespace {

const char* kind_name(int k) { return k == 0 ? "vector register" : k == 1 ? "uniform register" : "predicate"; }
bool is_percent_name(std::string_view t) { return t.size() >= 2 && t.front() == '%' && is_identifier(t.substr(1)); }
bool is_phys_pred_name(std::string_view n) { return n.size() == 2 && n[0] == 'p' && n[1] >= '0' && n[1] <= '6'; }

bool sources_commute(Opcode op) {
    switch (op) {
    case Opcode::add: case Opcode::and_: case Opcode::or_: case Opcode::xor_:
    case Opcode::fmul: case Opcode::fmax: case Opcode::fmin:
    case Opcode::uadd: case Opcode::uand: case Opcode::uor: case Opcode::uxor:
        return true;
    default: return false;
    }
}

std::optional<Opcode> immediate_form(Opcode op) {
    switch (op) {
    case Opcode::add: case Opcode::sub: return Opcode::addi;
    case Opcode::and_: return Opcode::andi;
    case Opcode::or_: return Opcode::ori;
    case Opcode::xor_: return Opcode::xori;
    case Opcode::shl: return Opcode::shli;
    case Opcode::shr: return Opcode::shri;
    case Opcode::uadd: case Opcode::usub: return Opcode::uaddi;
    case Opcode::uand: return Opcode::uandi;
    case Opcode::uor: return Opcode::uori;
    case Opcode::uxor: return Opcode::uxori;
    case Opcode::ushl: return Opcode::ushli;
    case Opcode::ushr: return Opcode::ushri;
    default: return std::nullopt;
    }
}

bool is_shift(Opcode op) {
    switch (op) {
    case Opcode::shl: case Opcode::shr: case Opcode::shli: case Opcode::shri:
    case Opcode::ushl: case Opcode::ushr: case Opcode::ushli: case Opcode::ushri:
        return true;
    default: return false;
    }
}

// An arrival is mbar.arrive or mbar.arrive.expect_tx, bare or with `.release` (the same: an
// arrival is a release) or `.relaxed`. Returns the instruction an arrival's spelling names and
// sets `relaxed`. Any other op comes back as written.
std::string arrival_instruction(const std::string& op, uint32_t line, bool& relaxed) {
    if (!op.starts_with("mbar.arrive.")) return op;
    for (const std::string base : {"mbar.arrive.expect_tx", "mbar.arrive"}) {
        if (op == base) return op;
        if (op == base + ".release") return base;
        if (op == base + ".relaxed") { relaxed = true; return base; }
    }
    throw SimError("line " + std::to_string(line) + ": unknown opcode '" + op +
        "': an arrival is mbar.arrive or mbar.arrive.expect_tx, bare, .release or .relaxed");
}

void check_shift_count(int64_t count, const std::string& text, const std::string& source, uint32_t line) {
    if (count < 0 || count > 31) {
        throw SimError("line " + std::to_string(line) + ": '" + source + "' shifts by " + text +
            ", and a constant shift count is 0 .. 31");
    }
}

std::string without_slash_comments(std::string_view source) {
    std::string text(source);
    uint32_t line = 1;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\n') {
            ++line;
        } else if (text[i] == ';') {
            while (i + 1 < text.size() && text[i + 1] != '\n') ++i;
        } else if (text.compare(i, 2, "//") == 0) {
            while (i < text.size() && text[i] != '\n') text[i++] = ' ';
            --i;
        } else if (text.compare(i, 2, "/*") == 0) {
            const auto end = text.find("*/", i + 2);
            if (end == std::string::npos) throw SimError("line " + std::to_string(line) + ": a /* comment has no */");
            for (; i < end + 2; ++i) {
                if (text[i] == '\n') ++line;
                else text[i] = ' ';
            }
            --i;
        }
    }
    return text;
}

struct QtxFrontend final : RegBinder {
    IrProgram ir;
    std::unordered_map<std::string, int32_t> constants;
    std::unordered_map<std::string, std::size_t> label_index;
    std::unordered_map<std::string, uint8_t> section_flags;
    // name -> (0 vector, 1 uniform or 2 predicate, id)
    std::unordered_map<std::string, std::pair<int, uint32_t>> index;
    std::unordered_map<std::string, bool> fixed_vector_source;
    std::string current_text;

    SimError kind_conflict(const std::string& where, const std::string& name, int here, std::pair<int, uint32_t> there) const {
        const auto& other = (there.first == 0 ? ir.vector_regs : there.first == 1 ? ir.uniform_regs : ir.pred_regs)[there.second];
        const std::string advice = here == 2 || there.first == 2
            ? "a name is a register or a predicate, not both"
            : "a name is one register, in one file (ur2r and r2ur carry a value from one file to the other)";
        return SimError(where + "%" + name + " is used here as a " + kind_name(here) + " and on line " +
            std::to_string(other.line) + " as a " + kind_name(there.first) + " ('" + other.where + "'); " + advice);
    }

    void refuse_reserved(std::string_view name, const std::string& where) const {
        if (!name.starts_with("qtxc_")) return;
        throw SimError(where + "%" + std::string(name) + ": names beginning %qtxc_ are qtxc's own (the register an "
            "ld.param reads through, the copies and constants it inserts); choose another name");
    }

    uint32_t intern_reg(const std::string& name, bool uniform, uint32_t line, bool compiler_own) {
        const auto where = "line " + std::to_string(line) + ": ";
        if (!compiler_own) refuse_reserved(name, where);
        const int kind = uniform ? 1 : 0;
        if (const auto found = index.find(name); found != index.end()) {
            if (found->second.first != kind) {
                auto error = kind_conflict(where, name, kind, found->second);
                if (kind == 1 && found->second.first == 0 && fixed_vector_source.contains(name)) {
                    throw SimError(std::string(error.what()) + "; a per-lane instruction takes a uniform register only "
                        "as its second source (fma: as a multiplicand)");
                }
                throw error;
            }
            return found->second.second;
        }
        auto& list = uniform ? ir.uniform_regs : ir.vector_regs;
        const auto id = static_cast<uint32_t>(list.size());
        list.push_back({name, line, current_text, -1, 0, false});
        index[name] = {kind, id};
        return id;
    }

    uint32_t parse_named_reg(const std::string& text, bool uniform, uint32_t line) {
        const auto where = "line " + std::to_string(line) + ": ";
        if (is_phys_reg(text) || is_phys_ureg(text)) {
            throw SimError(where + "qtx names its registers: write a name such as %x instead of '" + text +
                "' (qtxc picks the number)");
        }
        if (!is_percent_name(text)) {
            throw SimError(where + "expected a " + (uniform ? std::string("uniform ") : std::string()) +
                "register name (%name), got '" + text + "'");
        }
        const auto name = text.substr(1);
        if (is_phys_pred_name(name)) throw SimError(where + "%" + name + " is the predicate " + name + ", not a register");
        return intern_reg(name, uniform, line, false);
    }

    uint32_t vreg(const std::string& text, uint32_t line) override { return parse_named_reg(text, false, line); }
    uint32_t ureg(const std::string& text, uint32_t line) override { return parse_named_reg(text, true, line); }

    std::pair<uint32_t, bool> parse_pred(const std::string& text, uint32_t line) {
        auto value = text;
        bool invert = !value.empty() && value.front() == '!';
        if (invert) value.erase(value.begin());
        if (value == "PT") return {pred_pt, invert};
        if (is_phys_pred_name(value)) return {static_cast<uint32_t>(value[1] - '0'), invert};
        if (is_percent_name(value)) {
            const auto name = value.substr(1);
            const auto where = "line " + std::to_string(line) + ": ";
            if (is_phys_pred_name(name)) return {static_cast<uint32_t>(name[1] - '0'), invert};
            refuse_reserved(name, where);
            if (const auto found = index.find(name); found != index.end()) {
                if (found->second.first != 2) throw kind_conflict(where, name, 2, found->second);
                return {pred_named_base + found->second.second, invert};
            }
            const auto id = static_cast<uint32_t>(ir.pred_regs.size());
            ir.pred_regs.push_back({name, line, current_text, -1, 0, false});
            index[name] = {2, id};
            return {pred_named_base + id, invert};
        }
        throw SimError("line " + std::to_string(line) + ": bad predicate '" + text + "'");
    }

    uint32_t pred_dst(const std::string& text, const std::string& what, uint32_t line) override {
        const auto [pred, invert] = parse_pred(text, line);
        if (pred == pred_pt || invert) throw SimError("line " + std::to_string(line) + ": " + what + " destination must be p0..p6");
        return pred;
    }

    bool is_reg_like(std::string_view text) const override {
        return (!text.empty() && text.front() == '%') || is_phys_reg(text) || is_phys_ureg(text);
    }
    bool is_ureg_like(std::string_view text) const override {
        return (!text.empty() && text.front() == '%') || is_phys_ureg(text);
    }
    bool valid_addr_base(std::string_view text, bool uniform) const override {
        if (is_percent_name(text)) return true;
        if (!uniform) return is_phys_reg(text);
        static const std::regex raw(R"(^[A-Za-z]+[0-9]+$)");
        return std::regex_match(text.begin(), text.end(), raw);
    }

    void check_span(uint32_t place, bool uniform, uint32_t count, uint32_t line, const std::string& what) const override {
        if (count < 2) return;
        const auto& entry = (uniform ? ir.uniform_regs : ir.vector_regs)[place];
        const std::string directive = uniform ? ".ureg" : ".reg";
        const auto where = "line " + std::to_string(line) + ": " + what + " " + std::to_string(count) +
            " neighbouring registers starting at %" + entry.name;
        if (entry.group < 0) {
            throw SimError(where + ", which is a single register: declare a group, `" + directive + " %" + entry.name +
                "<" + std::to_string(count) + ">`, and name its first member, %" + entry.name + "0");
        }
        const auto& group = ir.groups[static_cast<std::size_t>(entry.group)];
        if (entry.member + count > group.size) {
            throw SimError(where + ", and `" + directive + " %" + group.stem + "<" + std::to_string(group.size) +
                ">` (line " + std::to_string(group.line) + ") has only " + std::to_string(group.size - entry.member) +
                " from there on");
        }
    }

    void check_shift(Opcode op, int32_t amount, const std::string& text, const std::string& src, uint32_t line) const override {
        if (is_shift(op)) check_shift_count(amount, text, src, line);
    }
    bool is_qtx() const override { return true; }

    void declare_groups(const std::string& tail, bool uniform, uint32_t line,
                        const std::unordered_map<std::string, int32_t>& known) {
        static const std::regex pattern(R"(^%([A-Za-z_][A-Za-z0-9_]*)<(.+)>$)");
        const std::string directive = uniform ? ".ureg" : ".reg";
        const auto where = "line " + std::to_string(line) + ": ";
        if (tail.empty()) throw SimError(where + directive + " needs a group: " + directive + " %name<count>");
        for (const auto& item : operands(tail)) {
            std::smatch match;
            if (!std::regex_match(item, match, pattern)) {
                throw SimError(where + "expected " + directive + " %name<count> (count neighbouring " +
                    (uniform ? "uniform" : "vector") + " registers, %name0 .. ), got '" + item + "'");
            }
            const auto stem = match[1].str(), digits = trim(match[2].str());
            refuse_reserved(stem, where + directive + " " + item + ": ");
            std::string problem;
            const auto wide = evaluate_expression(digits, known, problem);
            if (!wide.has_value()) {
                throw SimError(where + directive + " %" + stem + "<" + digits + ">: bad count (" + problem + ")");
            }
            if (*wide < 2 || *wide > 256) {
                throw SimError(where + directive + " %" + stem + "<" + digits + ">: a group has 2 or more registers, and at most 256");
            }
            const auto count = static_cast<uint32_t>(*wide);
            auto& list = uniform ? ir.uniform_regs : ir.vector_regs;
            const auto group_id = static_cast<int32_t>(ir.groups.size());
            ir.groups.push_back({stem, uniform, static_cast<uint32_t>(list.size()), count, line});
            for (uint32_t member = 0; member < count; ++member) {
                const auto name = stem + std::to_string(member);
                if (index.contains(name)) {
                    throw SimError(where + directive + " " + item + ": %" + name + " is already a member of another group");
                }
                index[name] = {uniform ? 1 : 0, static_cast<uint32_t>(list.size())};
                list.push_back({name, line, directive + " " + item, group_id, member, false});
            }
        }
    }

    std::optional<int64_t> integer_constant(const std::string& text) const {
        if (text.empty() || text.front() == '%') return std::nullopt;
        std::string problem;
        return evaluate_expression(text, constants, problem);
    }

    std::optional<int32_t> immediate_field(const IrInst& inst, const std::string& text) const {
        const int64_t word = parse_word(text, constants, inst.line);
        if (is_shift(inst.opcode)) {
            check_shift_count(word, text, inst.source, inst.line);
            return static_cast<int32_t>(word);
        }
        const int64_t field = inst.opcode == Opcode::sub || inst.opcode == Opcode::usub ? -word : word;
        if (field < encoding::immediate_min || field > encoding::immediate_max) return std::nullopt;
        return static_cast<int32_t>(field);
    }

    UniformSrc scratch_constant(const std::string& text, uint32_t line) {
        const auto place = intern_reg("qtxc_const", true, line, true);
        ir.const_reg = place;
        IrInst load;
        load.line = line;
        load.opcode = Opcode::umovi;
        load.imm = parse_word(text, constants, line);
        load.regs[0] = place;
        load.source = current_text;
        load.note = "qtxc: the constant line " + std::to_string(line) + " reads, in a uniform register";
        load.imm_text[0] = text;
        load.is_const_load = true;
        ir.insts.push_back(std::move(load));
        return {text, 1, place, true};
    }

    UniformSrc read_source(const std::string& text, bool either, uint32_t line) {
        UniformSrc source{text, 0, 0, false};
        if (is_percent_name(text)) {
            const auto name = text.substr(1);
            refuse_reserved(name, "line " + std::to_string(line) + ": ");
            const auto found = index.find(name);
            if (found != index.end() && found->second.first != 2) {
                source.kind = found->second.first;
                source.place = found->second.second;
                return source;
            }
            const bool pred = is_phys_pred_name(name);
            if (either && found == index.end() && !pred) {
                source.kind = -1;
                return source;
            }
            if (found == index.end() && !pred) fixed_vector_source[name] = true;
        }
        source.place = vreg(text, line);
        return source;
    }

    uint8_t flags_named(const std::string& text) const {
        uint8_t named = 0;
        if (section_flags.empty()) return named;
        static const std::regex word(R"([A-Za-z_][A-Za-z0-9_]*)");
        for (std::sregex_iterator it(text.begin(), text.end(), word), end; it != end; ++it) {
            const auto before = it->position() > 0 ? text[static_cast<std::size_t>(it->position()) - 1] : ' ';
            if (before == '%' || before == '.') continue;
            if (const auto found = section_flags.find(it->str()); found != section_flags.end()) named |= found->second;
        }
        return named;
    }
};

} // namespace

namespace qtxc_internal {

IrProgram parse_qtx(std::string_view written, const DeviceProfile& profile) {
    const std::string source = without_slash_comments(written);
    QtxFrontend fe;

    auto scan = scan_layout(source, profile, false,
        [&](const std::string& clean, uint32_t line, const std::unordered_map<std::string, int32_t>& early) {
            if (!is_directive(clean, ".reg") && !is_directive(clean, ".ureg")) return false;
            const bool uniform = is_directive(clean, ".ureg");
            fe.declare_groups(trim(clean.substr(uniform ? 5 : 4)), uniform, line, early);
            return true;
        });
    fe.ir.sections = std::move(scan.sections);
    fe.ir.objects = std::move(scan.objects);
    fe.constants = std::move(scan.constants);
    fe.ir.flags = default_launch_flags(fe.ir.sections, scan.block, profile.core_launch_flags);
    for (const auto& section : fe.ir.sections) {
        const auto end = section.address - scan.block.start + section_bytes(section);
        if (const auto bar = launch_flag_covering(fe.ir.flags, end); bar.has_value()) {
            fe.section_flags[section.name] = static_cast<uint8_t>(1u << *bar);
        }
    }

    ExpressionNames expr_names{&fe.ir.objects, &fe.ir.sections, true};
    ExpressionScope expr_scope(&expr_names);

    std::vector<PendingBranch> pending_branches;
    struct PendingSources { std::size_t inst; std::vector<UniformSrc> sources; };
    std::vector<PendingSources> pending_sources;
    const auto with_uniform_source = [&](IrInst& inst, std::vector<UniformSrc> sources) {
        if (std::all_of(sources.begin(), sources.end(), [](const UniformSrc& s) { return s.kind >= 0; })) {
            place_uniform_sources(inst.opcode, inst.line, inst.source, sources,
                inst.opcode == Opcode::fma || sources_commute(inst.opcode), inst.regs, inst.src1_uniform);
        } else {
            pending_sources.push_back({fe.ir.insts.size(), std::move(sources)});
        }
    };

    std::istringstream input{source};
    std::string raw;
    uint32_t line = 0;
    std::size_t next_section = 0;

    while (std::getline(input, raw)) {
        ++line;
        auto clean = trim(raw.substr(0, raw.find(';')));
        if (clean.empty()) continue;
        peel_labels(clean, line, fe.ir.insts.size(), fe.constants, fe.label_index, fe.ir.labels);
        if (clean.empty()) continue;

        if (is_directive(clean, ".equ")) {
            const auto expr = handle_equ_directive(
                trim(clean.substr(4)), line, fe.constants, fe.label_index, fe.ir.constants);
            if (const auto flags = fe.flags_named(expr); flags != 0) fe.section_flags[fe.ir.constants.back().first] = flags;
            continue;
        }
        if (clean.starts_with(".profile")) throw SimError("line " + std::to_string(line) + ": qtx cannot select a profile");
        if (is_directive(clean, ".flag")) throw SimError("line " + std::to_string(line) + ": qtx has no .flag line (qtxc chooses the launch flags)");
        if (is_directive(clean, ".name")) throw SimError("line " + std::to_string(line) + ": qtx has no .name line (a register is a name there already: %x)");
        if (is_directive(clean, ".reg") || is_directive(clean, ".ureg")) continue;
        if (handle_common_directive(clean, line, profile, fe.constants, fe.ir.sections, next_section, fe.ir.warps)) continue;
        if (clean.front() == '.') throw SimError("line " + std::to_string(line) + ": unsupported directive '" + clean + "'");
        if (clean.find('{') != std::string::npos) throw SimError("line " + std::to_string(line) + ": qtx cannot contain control bits");

        IrInst inst;
        inst.line = line;
        fe.current_text = clean;
        bool has_prefix = false;
        if (clean.front() == '@') {
            const auto end = clean.find_first_of(" \t");
            if (end == std::string::npos) throw SimError("line " + std::to_string(line) + ": predicate has no instruction");
            has_prefix = true;
            std::tie(inst.predicate, inst.predicate_invert) = fe.parse_pred(clean.substr(1, end - 1), line);
            clean = trim(clean.substr(end + 1));
        }

        const auto space = clean.find_first_of(" \t");
        const auto op = clean.substr(0, space);
        const auto tail = space == std::string::npos ? std::string{} : trim(clean.substr(space + 1));
        const auto args = tail.empty() ? std::vector<std::string>{} : operands(tail);
        std::string names_text = tail;
        inst.source = clean;
        fe.current_text = clean;

        bool relaxed = false;
        const auto standard_op = arrival_instruction(op, line, relaxed);
        if (standard_op != op && ir_has_mask(inst)) {
            throw SimError("line " + std::to_string(line) + ": " + cannot_be_masked(op));
        }
        inst.relaxed_arrival = relaxed;

        ParsedOp parsed;
        const auto mnemonic_op = opcode_for_mnemonic(standard_op);
        const auto form = mnemonic_op.has_value() ? opcode_info(*mnemonic_op).form : Form::no_operands;

        if (op == "nop") {
            throw SimError("line " + std::to_string(line) +
                ": qtx has no nop; wait waits for the warp's outstanding asynchronous work");
        } else if (op == "wait") {
            expect_count(args, 0, line);
            if (ir_has_mask(inst)) throw SimError("line " + std::to_string(line) + ": " + cannot_be_masked(op));
            inst.opcode = Opcode::nop;
        } else if (op == "fence.g") {
            expect_count(args, 0, line);
            if (ir_has_mask(inst)) throw SimError("line " + std::to_string(line) + ": " + cannot_be_masked(op));
            inst.opcode = Opcode::nop;
            inst.global_fence = true;
        } else if (op == "not") {
            expect_count(args, 2, line);
            inst.opcode = Opcode::xori;
            inst.regs[0] = fe.vreg(args[0], line);
            inst.regs[1] = fe.vreg(args[1], line);
            inst.imm = -1;
        } else if (op == "fneg" || op == "fabs") {
            expect_count(args, 2, line);
            const bool negate = op == "fneg";
            inst.opcode = negate ? Opcode::xor_ : Opcode::and_;
            inst.regs[0] = fe.vreg(args[0], line);
            inst.regs[1] = fe.vreg(args[1], line);
            inst.regs[2] = fe.scratch_constant(negate ? "0x80000000" : "0x7fffffff", line).place;
            inst.src1_uniform = true;
        } else if (op == "ld.param.u32" || op == "ld.param.f32") {
            expect_count(args, 2, line);
            if (has_prefix) throw SimError("line " + std::to_string(line) + ": ld.param cannot be masked (@p)");
            const auto inner = split_brackets(args[1]);
            const KernelSection* param = nullptr;
            if (inner.size() == 1 && is_identifier(inner[0])) {
                for (const auto& s : fe.ir.sections) {
                    if (s.name == inner[0] && s.kind == SectionKind::param) param = &s;
                }
            }
            if (param == nullptr) {
                throw SimError("line " + std::to_string(line) + ": " + op + " reads a parameter: expected " + op +
                    " %x, [NAME] with NAME a .param of this kernel, got '" + args[1] + "'");
            }
            const bool wants_float = op == "ld.param.f32";
            if (param->type == ParamType::desc || (param->type == ParamType::f32) != wants_float) {
                throw SimError("line " + std::to_string(line) + ": " + op + " [" + param->name + "]: " +
                    param->name + " is a .param " + param_type_name(param->type) +
                    (param->type == ParamType::desc
                        ? " (a descriptor is named in a tma instruction's tile operand, not read)"
                        : param->type == ParamType::f32 ? " (read it with ld.param.f32)"
                        : " (read it with ld.param.u32; of a ptr that is its low 32 bits)"));
            }
            const auto param_reg = fe.intern_reg("qtxc_param", true, line, true);
            IrInst address;
            address.line = line;
            address.opcode = Opcode::umovi;
            address.regs[0] = param_reg;
            address.imm = static_cast<int32_t>(param->address);
            address.imm_text[0] = param->name;
            address.source = clean;
            fe.ir.insts.push_back(std::move(address));
            inst.opcode = Opcode::lds_uni;
            inst.regs[0] = fe.vreg(args[0], line);
            inst.regs[1] = param_reg;
            names_text = param->name;
        } else if (op == "mov") {
            expect_count(args, 2, line);
            inst.regs[0] = fe.vreg(args[0], line);
            const auto value = fe.integer_constant(args[1]);
            const bool fits = value.has_value() && *value >= encoding::immediate_min && *value <= encoding::immediate_max;
            if ((!args[1].empty() && args[1].front() == '%') || is_phys_reg(args[1])) {
                inst.opcode = Opcode::addi;
                inst.regs[1] = fe.vreg(args[1], line);
            } else if (fits) {
                inst.opcode = Opcode::mov;
                inst.imm = parse_value(args[1], fe.constants, line);
                inst.imm_text[0] = args[1];
            } else if (const auto bits = parse_word(args[1], fe.constants, line);
                       bits >= encoding::immediate_min && bits <= encoding::immediate_max) {
                inst.opcode = Opcode::mov;
                inst.imm = bits;
            } else {
                inst.opcode = Opcode::ur2r;
                inst.regs[1] = fe.scratch_constant(args[1], line).place;
            }
        } else if (op.starts_with("setp.")) {
            expect_count(args, 3, line);
            inst.regs[0] = fe.pred_dst(args[0], "setp", line);
            const auto literal = [&](const std::string& t) {
                return op.ends_with(".f32") && is_float_literal(t, fe.constants);
            };
            const bool immediate = !literal(args[2]) && !fe.is_reg_like(args[2]);
            inst.opcode = parse_setp_opcode(op, false, immediate, true, line);
            if (literal(args[1])) throw constant_refusal(inst.opcode, line, clean, args[1], literal(args[2]) ? args[2] : "");
            if (immediate) {
                inst.regs[1] = fe.vreg(args[1], line);
                inst.imm = parse_value(args[2], fe.constants, line);
                inst.imm_text[0] = args[2];
            } else if (literal(args[2])) {
                auto first = fe.read_source(args[1], false, line);
                with_uniform_source(inst, {std::move(first), fe.scratch_constant(args[2], line)});
            } else {
                with_uniform_source(inst, {fe.read_source(args[1], false, line), fe.read_source(args[2], true, line)});
            }
        } else if (form == Form::uniform_binary || form == Form::vector_binary) {
            expect_count(args, 3, line);
            const bool uniform = form == Form::uniform_binary;
            inst.opcode = *mnemonic_op;
            inst.regs[0] = uniform ? fe.ureg(args[0], line) : fe.vreg(args[0], line);
            const auto imm_op = immediate_form(inst.opcode);
            const bool floats = !uniform && is_fpu_operation(inst.opcode) && inst.opcode != Opcode::mul24;
            const auto is_const = [&](const std::string& t) {
                return floats ? is_float_literal(t, fe.constants)
                              : imm_op.has_value() && fe.integer_constant(t).has_value();
            };
            auto first = args[1], second = args[2];
            if (is_const(first)) {
                if (is_const(second)) throw constant_refusal(inst.opcode, line, clean, first, second);
                if (!sources_commute(inst.opcode)) throw constant_refusal(inst.opcode, line, clean, first, "");
                std::swap(first, second);
            }
            const bool const_second = is_const(second);
            const auto field = imm_op.has_value() && const_second ? fe.immediate_field(inst, second) : std::nullopt;
            const auto imm_text_if_plain = [&]() -> std::string {
                const auto raw_val = fe.integer_constant(second);
                return raw_val.has_value() && *raw_val == *field ? second : std::string{};
            };
            if (uniform) {
                inst.regs[1] = fe.ureg(first, line);
                if (!const_second) inst.regs[2] = fe.ureg(second, line);
                else if (field.has_value()) { inst.opcode = *imm_op; inst.imm = *field; inst.imm_text[0] = imm_text_if_plain(); }
                else inst.regs[2] = fe.scratch_constant(second, line).place;
            } else if (field.has_value()) {
                inst.opcode = *imm_op;
                inst.regs[1] = fe.vreg(first, line);
                inst.imm = *field;
                inst.imm_text[0] = imm_text_if_plain();
            } else if (const_second) {
                auto read = fe.read_source(first, false, line);
                with_uniform_source(inst, {std::move(read), fe.scratch_constant(second, line)});
            } else {
                with_uniform_source(inst, {fe.read_source(first, sources_commute(inst.opcode), line),
                    fe.read_source(second, true, line)});
            }
        } else if (form == Form::vector_ternary) {
            expect_count(args, 4, line);
            inst.opcode = *mnemonic_op;
            inst.regs[0] = fe.vreg(args[0], line);
            const auto read_fma = [&](const std::string& t, bool either) {
                return is_float_literal(t, fe.constants) ? fe.scratch_constant(t, line) : fe.read_source(t, either, line);
            };
            with_uniform_source(inst, {read_fma(args[1], true), read_fma(args[2], true), read_fma(args[3], false)});
        } else if (parse_standard_op(fe, standard_op, args, clean, fe.constants, profile, line, parsed)) {
            inst.opcode = parsed.opcode;
            inst.regs = parsed.regs;
            inst.imm = parsed.imm;
            inst.imm_text = std::move(parsed.imm_text);
            if (!parsed.branch_target.empty()) pending_branches.push_back({fe.ir.insts.size(), parsed.branch_target, line});
        } else {
            throw SimError("line " + std::to_string(line) + ": unknown opcode '" + op + "'");
        }

        inst.named_flags = fe.flags_named(names_text);
        fe.ir.insts.push_back(std::move(inst));
    }

    if (fe.ir.insts.empty()) throw SimError("kernel contains no instructions");

    // End of file is an implicit halt when control can reach past the last instruction.
    {
        const auto& last = fe.ir.insts.back();
        bool past_end = last.opcode != Opcode::halt && !(is_branch(last.opcode) && !ir_has_mask(last));
        for (const auto& b : pending_branches) {
            const auto found = fe.label_index.find(b.target);
            if (found != fe.label_index.end() && fe.ir.labels[found->second].instruction_index == fe.ir.insts.size()) {
                past_end = true;
            }
        }
        if (past_end) {
            IrInst halt;
            halt.opcode = Opcode::halt;
            halt.line = line;
            halt.source = "halt";
            halt.implicit_halt = true;
            fe.ir.insts.push_back(std::move(halt));
        }
    }

    for (auto& pending : pending_sources) {
        auto& inst = fe.ir.insts[pending.inst];
        for (auto& s : pending.sources) {
            if (s.kind >= 0) continue;
            const auto name = s.text.substr(1);
            const auto found = fe.index.find(name);
            const auto where = "line " + std::to_string(inst.line) + ": ";
            if (found == fe.index.end()) {
                throw SimError(where + "'" + inst.source + "' reads " + s.text + " where a vector or a uniform "
                    "register may go, and nothing else in the kernel says which it is: a write to it or a use where "
                    "only one of them can go decides (umov makes a uniform register, mov a vector register)");
            }
            if (found->second.first == 2) throw fe.kind_conflict(where, name, 0, found->second);
            s.kind = found->second.first;
            s.place = found->second.second;
        }
        place_uniform_sources(inst.opcode, inst.line, inst.source, pending.sources,
            inst.opcode == Opcode::fma || sources_commute(inst.opcode), inst.regs, inst.src1_uniform);
    }

    for (const auto& branch : pending_branches) {
        const auto [label_idx, _] = resolve_branch(branch, fe.ir.insts.size(), fe.label_index, fe.ir.labels);
        fe.ir.insts[branch.inst].target_label = static_cast<int32_t>(label_idx);
    }

    return fe.ir;
}

} // namespace qtxc_internal
} // namespace nanosm
