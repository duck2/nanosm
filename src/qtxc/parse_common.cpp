// Shared text, operand, directive, layout-scan, and standard instruction-form
// helpers for QTX (parse_qtx.cpp), hand assembly (assemble.cpp), and hex (hex.cpp).

#include "qtxc/internal.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <tuple>

namespace nanosm {
namespace qtxc_internal {

namespace {

bool all_digits(std::string_view text) {
    return !text.empty() && std::all_of(text.begin(), text.end(), [](char c) { return c >= '0' && c <= '9'; });
}

struct SplitAddr {
    std::string base;
    int32_t offset = 0;
    std::string offset_text; // normalized "+ expr" / "- expr", empty when omitted
};

std::optional<SplitAddr> split_address(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line) {
    if (text.size() < 2 || text.front() != '[' || text.back() != ']') return std::nullopt;
    const auto inner = trim(text.substr(1, text.size() - 2));
    std::size_t end = 0;
    while (end < inner.size() &&
           (std::isalnum(static_cast<unsigned char>(inner[end])) != 0 || inner[end] == '_' || inner[end] == '%')) {
        ++end;
    }
    if (end == 0) return std::nullopt;
    const auto rest = trim(inner.substr(end));
    if (rest.empty()) return SplitAddr{inner.substr(0, end), 0, {}};
    if (rest.front() != '+' && rest.front() != '-') return std::nullopt;
    const auto offset = parse_value("0 " + rest, constants, line);
    return SplitAddr{inner.substr(0, end), offset, std::string(1, rest.front()) + " " + trim(rest.substr(1))};
}

struct BoundAddr {
    uint32_t base = 0;
    int32_t offset = 0;
    std::string offset_text;
};

BoundAddr parse_bound_addr(
    RegBinder& binder, const std::string& text, bool uniform,
    const std::unordered_map<std::string, int32_t>& constants, uint32_t line) {
    const auto parts = split_address(text, constants, line);
    if (!parts.has_value() || !binder.valid_addr_base(parts->base, uniform)) {
        throw SimError("line " + std::to_string(line) + ": bad address '" + text + "'");
    }
    return {uniform ? binder.ureg(parts->base, line) : binder.vreg(parts->base, line), parts->offset, parts->offset_text};
}

uint32_t parse_no_offset_uaddr(RegBinder& binder, const std::string& text, const char* error, uint32_t line) {
    const auto addr = parse_bound_addr(binder, text, true, {}, line);
    if (addr.offset != 0) throw SimError("line " + std::to_string(line) + ": " + error);
    return addr.base;
}

int32_t parse_special_reg(const std::string& arg, bool uniform, uint32_t line) {
    const auto name = upper(arg);
    if (!uniform && name == "LANE_ID") return static_cast<int32_t>(SpecialReg::lane_id);
    if (!uniform && name == "THREAD_ID") return static_cast<int32_t>(SpecialReg::thread_id);
    if (uniform && name == "WARP_ID") return static_cast<int32_t>(SpecialReg::warp_id);
    if (uniform && name == "N_WARPS") return static_cast<int32_t>(SpecialReg::n_warps);
    if (!uniform && (name == "WARP_ID" || name == "N_WARPS")) {
        throw SimError("line " + std::to_string(line) + ": " + name +
            " is warp-uniform: read it with usread into a uniform register (ur2r for a vector copy)");
    }
    if (uniform && (name == "LANE_ID" || name == "THREAD_ID")) {
        throw SimError("line " + std::to_string(line) + ": " + name +
            " differs across lanes: read it with sread into a vector register");
    }
    throw SimError("line " + std::to_string(line) + ": unknown special register '" + arg + "'");
}

std::optional<Opcode> mma_async_opcode(const std::string& op, const DeviceProfile& profile, uint32_t line) {
    static const std::string plain = "mma.async.", init = "mma.async.init.";
    const bool is_init = op.starts_with(init);
    if (!is_init && !op.starts_with(plain)) return std::nullopt;
    const auto suffix = op.substr(is_init ? init.size() : plain.size());
    const auto shape = parse_mma_shape_name(suffix);
    if (!shape.has_value()) return std::nullopt;
    const auto found = std::find(profile.mma_shapes.begin(), profile.mma_shapes.end(), *shape);
    if (found == profile.mma_shapes.end()) {
        throw SimError("line " + std::to_string(line) + ": " + op + ": shape " + suffix +
            " is not one of this device profile's mma shapes");
    }
    return mma_opcode(static_cast<uint32_t>(found - profile.mma_shapes.begin()), is_init);
}

std::optional<std::pair<bool, uint32_t>> tma_mnemonic(const std::string& op) {
    static const std::regex pattern(R"(^tma\.(load|store)\.([1-4])d$)");
    std::smatch match;
    if (!std::regex_match(op, match, pattern)) return std::nullopt;
    return std::pair{match[1].str() == "store", static_cast<uint32_t>(match[2].str()[0] - '0')};
}

} // namespace

std::string trim(std::string value) {
    const auto first = std::find_if_not(value.begin(), value.end(), [](unsigned char c) { return std::isspace(c) != 0; });
    const auto last = std::find_if_not(value.rbegin(), value.rend(), [](unsigned char c) { return std::isspace(c) != 0; }).base();
    return first >= last ? std::string{} : std::string(first, last);
}

std::string upper(std::string value) {
    for (char& c : value) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return value;
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> result;
    std::size_t begin = 0;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == separator) {
            result.push_back(trim(text.substr(begin, i - begin)));
            begin = i + 1;
        }
    }
    return result;
}

std::vector<std::string> operands(const std::string& text) {
    std::vector<std::string> result;
    std::size_t begin = 0;
    int brackets = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        brackets += (text[i] == '[') - (text[i] == ']');
        if (text[i] == ',' && brackets == 0) {
            result.push_back(trim(text.substr(begin, i - begin)));
            begin = i + 1;
        }
    }
    result.push_back(trim(text.substr(begin)));
    return result;
}

void expect_count(const std::vector<std::string>& args, std::size_t count, uint32_t line) {
    if (args.size() != count) {
        throw SimError("line " + std::to_string(line) + ": expected " + std::to_string(count) +
            " operands, got " + std::to_string(args.size()));
    }
}

std::string read_file(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw SimError("cannot open '" + path + "'");
    std::ostringstream contents;
    contents << input.rdbuf();
    return contents.str();
}

bool is_identifier(std::string_view text) {
    if (text.empty()) return false;
    const auto first = static_cast<unsigned char>(text[0]);
    if (std::isalpha(first) == 0 && text[0] != '_') return false;
    return std::all_of(text.begin() + 1, text.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_';
    });
}

bool is_phys_reg(std::string_view text) {
    return text.size() >= 2 && (text[0] == 'r' || text[0] == 'R') && all_digits(text.substr(1));
}

bool is_phys_ureg(std::string_view text) {
    return text.size() >= 3 && (text[0] == 'u' || text[0] == 'U') &&
        (text[1] == 'r' || text[1] == 'R') && all_digits(text.substr(2));
}

bool is_phys_pred(std::string_view text) {
    return (text.size() == 2 && text[0] == 'p' && text[1] >= '0' && text[1] <= '6') || text == "PT";
}

void check_not_register_name(std::string_view name, uint32_t line, const char* what) {
    if (is_phys_reg(name) || is_phys_ureg(name)) {
        throw SimError("line " + std::to_string(line) + ": bad " + what + " name '" + std::string(name) +
            "': the name reads as a register");
    }
    if (is_phys_pred(name)) {
        throw SimError("line " + std::to_string(line) + ": bad " + what + " name '" + std::string(name) +
            "': the name reads as a predicate");
    }
}

int32_t parse_value(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line) {
    std::string problem;
    const auto value = evaluate_expression(text, constants, problem);
    if (!value.has_value()) {
        throw SimError("line " + std::to_string(line) + ": bad or unknown immediate '" + text + "'" +
            (problem.empty() ? std::string() : " (" + problem + ")"));
    }
    if (*value < encoding::immediate_min || *value > encoding::immediate_max) {
        throw SimError("line " + std::to_string(line) + ": bad or unknown immediate '" + text + "' (its value " +
            std::to_string(*value) + " does not fit the immediate field, " + std::to_string(encoding::immediate_min) +
            " .. " + std::to_string(encoding::immediate_max) + ")");
    }
    return static_cast<int32_t>(*value);
}

bool is_float_literal(const std::string& text, const std::unordered_map<std::string, int32_t>& constants) {
    static const std::regex float_literal(
        R"(^[+-]?(([0-9]+\.[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+|inf|nan)$)");
    return std::regex_match(text, float_literal) && !constants.contains(text);
}

int32_t parse_word(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line) {
    const auto bad = [&](const std::string& why) -> SimError {
        return SimError("line " + std::to_string(line) + ": bad or unknown 32-bit immediate '" + text +
            "' (a constant expression from -2147483648 to 4294967295, or a float such as 1.5, -inf)" +
            (why.empty() ? std::string() : ": " + why));
    };
    if (text.empty()) throw bad("");
    if (is_float_literal(text, constants)) {
        char* end = nullptr;
        const float value = std::strtof(text.c_str(), &end);
        if (end != text.c_str() + text.size()) throw bad("");
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<int32_t>(bits);
    }
    std::string problem;
    const auto value = evaluate_expression(text.front() == '+' ? text.substr(1) : text, constants, problem);
    if (!value.has_value()) throw bad(problem);
    if (*value < -(int64_t{1} << 31) || *value > (int64_t{1} << 32) - 1) throw bad("the value is out of range");
    return static_cast<int32_t>(static_cast<uint32_t>(static_cast<uint64_t>(*value)));
}

std::vector<std::string> split_brackets(const std::string& text) {
    return text.size() >= 2 && text.front() == '[' && text.back() == ']'
        ? split(text.substr(1, text.size() - 2), ',') : std::vector<std::string>{};
}

Opcode parse_setp_opcode(const std::string& written, bool uniform, bool immediate, bool qtx, uint32_t line) {
    const std::string family = uniform ? "usetp" : "setp";
    const auto where = "line " + std::to_string(line) + ": ";
    static const std::array<std::string, 6> comparisons = {"eq", "ne", "lt", "le", "gt", "ge"};
    const auto parts = split(written, '.');
    const auto found = parts.size() >= 2 ? std::find(comparisons.begin(), comparisons.end(), parts[1]) : comparisons.end();
    if (found == comparisons.end() || parts.size() > 3) {
        throw SimError(where + "unknown " + family + " comparison '" + written + "'");
    }
    const auto untyped = family + "." + parts[1];
    if (!uniform && parts.size() == 3 && parts[2] == "f32") {
        if (immediate) {
            throw SimError(where + "'" + written + "' compares two registers" +
                (qtx ? ", or a register and a float written with a point (1.0)"
                     : ": umov the float constant into a uniform register and compare against that"));
        }
        return *opcode_for_mnemonic(written);
    }
    if (parts.size() == 2 || (parts[2] != "u32" && parts[2] != "s32")) {
        const auto floats = uniform ? "; the uniform ALU has no float compare (setp." + parts[1] + ".f32 compares "
                                      "per lane, a uniform register may be its second source)"
                                    : "; " + untyped + ".f32 compares floats";
        throw SimError(where + "'" + written + "' needs its type: " + untyped + ".u32 (unsigned) or " + untyped +
            ".s32 (signed)" + floats);
    }
    const auto i = static_cast<uint8_t>(found - comparisons.begin());
    if (parts[2] == "s32" && i >= 2) {
        const auto first = uniform ? (immediate ? Opcode::usetpi_lt_s32 : Opcode::usetp_lt_s32)
                                   : (immediate ? Opcode::setpi_lt_s32 : Opcode::setp_lt_s32);
        return static_cast<Opcode>(static_cast<uint8_t>(first) + i - 2);
    }
    const auto first = uniform ? (immediate ? Opcode::usetpi_eq : Opcode::usetp_eq)
                               : (immediate ? Opcode::setpi_eq : Opcode::setp_eq);
    return static_cast<Opcode>(static_cast<uint8_t>(first) + i);
}

std::pair<std::string, uint64_t> parse_profile_directive(const std::string& tail, uint32_t line) {
    const auto args = operands(tail);
    expect_count(args, 2, line);
    std::size_t consumed = 0;
    try {
        const auto fingerprint = std::stoull(args[1], &consumed, 0);
        if (consumed != args[1].size()) throw std::invalid_argument("suffix");
        return {args[0], fingerprint};
    } catch (const std::exception&) {
        throw SimError("line " + std::to_string(line) + ": bad profile fingerprint");
    }
}

SimError constant_refusal(
    Opcode opcode, uint32_t line, const std::string& source_line,
    const std::string& first, const std::string& second) {
    const auto name = opcode_name(opcode);
    const auto where = "line " + std::to_string(line) + ": '" + source_line + "' reads ";
    const std::string advice = opcode_info(opcode).unit == IssueUnit::uniform
        ? "; umov puts a constant in a uniform register for every other place"
        : "; mov puts a constant in a vector register for every other place";
    if (!second.empty()) {
        return SimError(where + "two constants, " + first + " and " + second + "; " + name +
            " takes one constant, beside a register" + advice);
    }
    return SimError(where + "the constant " + first + " as its first source; " + name +
        " takes a constant only as its second source (" + name + (is_setp(opcode) ? " p, x, " : " d, x, ") +
        first + ")" + advice);
}

void place_uniform_sources(
    Opcode opcode, uint32_t line, const std::string& source_line,
    const std::vector<UniformSrc>& sources, bool allow_commute,
    std::array<uint32_t, 4>& regs, bool& src1_uniform) {
    const auto where = "line " + std::to_string(line) + ": '" + source_line + "' reads ";
    const auto name = opcode_name(opcode);
    const auto form = name + (is_setp(opcode) ? " p, x, U" : " d, x, U");
    const bool fma = opcode == Opcode::fma;
    const std::string copy = "; ur2r copies a uniform register into a vector register for every other place";
    if (fma && sources[2].kind == 1) {
        if (sources[2].constant) {
            throw SimError(where + "the constant " + sources[2].text + " as its addend; fma takes a constant only as "
                "a multiplicand (fma d, a, " + sources[2].text + ", c or fma d, " + sources[2].text + ", b, c); mov "
                "puts a constant in a vector register for every other place");
        }
        throw SimError(where + "the uniform register " + sources[2].text + " as its addend; fma takes a uniform "
            "register only as a multiplicand (fma d, a, U, c or fma d, U, b, c)" + copy);
    }
    std::vector<const UniformSrc*> uniform;
    for (std::size_t i = 0; i < (fma ? 2u : sources.size()); ++i) {
        if (sources[i].kind == 1) uniform.push_back(&sources[i]);
    }
    if (uniform.size() > 1) {
        if (uniform[0]->constant && uniform[1]->constant) {
            throw constant_refusal(opcode, line, source_line, uniform[0]->text, uniform[1]->text);
        }
        if (uniform[0]->constant || uniform[1]->constant) {
            const auto& c = uniform[0]->constant ? *uniform[0] : *uniform[1];
            const auto& o = uniform[0]->constant ? *uniform[1] : *uniform[0];
            throw SimError(where + "the uniform register " + o.text + " and the constant " + c.text +
                "; a per-lane instruction takes one of them, as its second source (" +
                (fma ? std::string("fma: a multiplicand") : form) + ")" + copy);
        }
        throw SimError(where + "two uniform registers, " + uniform[0]->text + " and " + uniform[1]->text + "; a "
            "per-lane instruction takes one, as its second source (" + (fma ? std::string("fma: a multiplicand") : form) +
            ")" + copy);
    }
    if (!allow_commute && sources[0].kind == 1) {
        if (sources[0].constant) throw constant_refusal(opcode, line, source_line, sources[0].text, "");
        throw SimError(where + "the uniform register " + sources[0].text + " as its first source; " + name +
            " takes a uniform register only as its second source (" + form +
            (opcode == Opcode::fsub || opcode == Opcode::sub ? ": x minus U" : "") + ")" + copy);
    }
    std::size_t a = 0, b = 1;
    if (allow_commute && sources[0].kind == 1) std::swap(a, b);
    regs[1] = sources[a].place;
    regs[2] = sources[b].place;
    src1_uniform = sources[b].kind == 1;
    if (fma) regs[3] = sources[2].place;
}

bool parse_standard_op(
    RegBinder& binder, const std::string& op, const std::vector<std::string>& args,
    const std::string& source_line, const std::unordered_map<std::string, int32_t>& constants,
    const DeviceProfile& profile, uint32_t line, ParsedOp& out) {
    if (op == "sread" || op == "usread") {
        expect_count(args, 2, line);
        const bool uniform = op == "usread";
        out.opcode = uniform ? Opcode::usread : Opcode::sread;
        out.regs[0] = uniform ? binder.ureg(args[0], line) : binder.vreg(args[0], line);
        out.imm = parse_special_reg(args[1], uniform, line);
        return true;
    }
    if (op == "umov") {
        expect_count(args, 2, line);
        out.regs[0] = binder.ureg(args[0], line);
        if (binder.is_ureg_like(args[1])) {
            out.opcode = Opcode::umov;
            out.regs[1] = binder.ureg(args[1], line);
        } else if (is_phys_reg(args[1])) {
            throw SimError("line " + std::to_string(line) +
                ": umov takes a uniform register or an immediate (r2ur moves lane 0 of a vector register)");
        } else {
            out.opcode = Opcode::umovi;
            out.imm = parse_word(args[1], constants, line);
            out.imm_text[0] = args[1];
        }
        return true;
    }
    if (op.starts_with("usetp.")) {
        expect_count(args, 3, line);
        out.regs[0] = binder.pred_dst(args[0], "usetp", line);
        out.regs[1] = binder.ureg(args[1], line);
        const bool immediate = !binder.is_reg_like(args[2]);
        out.opcode = parse_setp_opcode(op, true, immediate, binder.is_qtx(), line);
        if (immediate) { out.imm = parse_value(args[2], constants, line); out.imm_text[0] = args[2]; }
        else out.regs[2] = binder.ureg(args[2], line);
        return true;
    }
    if (op == "tma.load" || op == "tma.store") {
        throw SimError("line " + std::to_string(line) + ": " + op +
            " needs its coordinate count: " + op + ".1d .. " + op + ".4d");
    }
    if (const auto tma = tma_mnemonic(op); tma.has_value()) {
        expect_count(args, 3, line);
        const auto [store, coords] = *tma;
        out.opcode = tma_opcode(store, coords);
        const auto& tile = store ? args[0] : args[1];
        const auto inner = split_brackets(tile);
        if (inner.size() != 2) {
            throw SimError("line " + std::to_string(line) + ": bad tma tile operand '" + tile + "' (expected [DESC, urC])");
        }
        const auto desc = parse_value(inner[0], constants, line);
        if (desc < 0 || desc % encoding::tma_descriptor_field_unit != 0 ||
            static_cast<uint64_t>(desc) / encoding::tma_descriptor_field_unit > encoding::tma_descriptor_field_mask) {
            throw SimError("line " + std::to_string(line) + ": tma descriptor address " + std::to_string(desc) +
                " must be 64-byte aligned and below 1 MiB");
        }
        out.imm = desc;
        out.imm_text[0] = inner[0];
        out.regs[2] = binder.ureg(inner[1], line);
        out.regs[1] = parse_no_offset_uaddr(binder, store ? args[1] : args[0], "the tma buffer is [uniform register] without an offset", line);
        out.regs[3] = parse_no_offset_uaddr(binder, args[2], "the tma barrier is [uniform register] without an offset", line);
        binder.check_span(out.regs[2], true, coords, line, op + " reads its coordinates from");
        return true;
    }
    if (const auto mma = mma_async_opcode(op, profile, line); mma.has_value()) {
        expect_count(args, 3, line);
        out.opcode = *mma;
        const auto dst_inner = split_brackets(args[0]);
        if (dst_inner.size() == 2) {
            throw SimError("line " + std::to_string(line) + ": mma.async result '" + args[0] +
                "': its rows are the shape's n words; write [urC] without a row length");
        }
        if (dst_inner.size() != 1 || !binder.is_ureg_like(dst_inner[0])) {
            throw SimError("line " + std::to_string(line) + ": bad mma.async result '" + args[0] +
                "' (expected [urC], a uniform register holding its tmem pointer)");
        }
        out.regs[3] = binder.ureg(dst_inner[0], line);
        const auto parse_mma_op = [&](const std::string& arg, std::string& spacing_text) -> std::pair<uint32_t, uint32_t> {
            const auto inner = split_brackets(arg);
            if (inner.empty() || inner.size() > 2) {
                throw SimError("line " + std::to_string(line) + ": bad mma operand '" + arg +
                    "' (expected [urA] or [urA, row spacing])");
            }
            const auto base = binder.ureg(inner[0], line);
            if (inner.size() == 1) return {base, mma_default_spacing};
            const auto sp = parse_value(inner[1], constants, line);
            if (sp <= 0 || sp % static_cast<int32_t>(mma_spacing_unit) != 0 || static_cast<uint32_t>(sp) > mma_max_spacing) {
                throw SimError("line " + std::to_string(line) + ": mma operand row spacing " + std::to_string(sp) +
                    " must be a multiple of 16 bytes in 16.." + std::to_string(mma_max_spacing));
            }
            spacing_text = inner[1];
            return {base, static_cast<uint32_t>(sp)};
        };
        const auto [a, a_sp] = parse_mma_op(args[1], out.imm_text[0]);
        const auto [b, b_sp] = parse_mma_op(args[2], out.imm_text[1]);
        out.regs[1] = a;
        out.regs[2] = b;
        out.imm = mma_spacing_immediate(a_sp, b_sp);
        return true;
    }

    const auto mnemonic_op = opcode_for_mnemonic(op);
    if (!mnemonic_op.has_value()) return false;
    out.opcode = *mnemonic_op;
    const auto form = opcode_info(out.opcode).form;
    switch (form) {
    case Form::no_operands:
        expect_count(args, 0, line);
        return true;
    case Form::vector_unary:
    case Form::vector_to_uniform:
    case Form::uniform_to_vector: {
        expect_count(args, 2, line);
        const auto& fi = form_info(out.opcode);
        out.regs[0] = fi.operands[0].file == RegisterFile::uniform ? binder.ureg(args[0], line) : binder.vreg(args[0], line);
        out.regs[1] = fi.operands[1].file == RegisterFile::uniform ? binder.ureg(args[1], line) : binder.vreg(args[1], line);
        return true;
    }
    case Form::uniform_binary_imm:
    case Form::vector_binary_imm: {
        expect_count(args, 3, line);
        const bool u = form == Form::uniform_binary_imm;
        out.regs[0] = u ? binder.ureg(args[0], line) : binder.vreg(args[0], line);
        out.regs[1] = u ? binder.ureg(args[1], line) : binder.vreg(args[1], line);
        out.imm = parse_value(args[2], constants, line);
        out.imm_text[0] = args[2];
        binder.check_shift(out.opcode, out.imm, args[2], source_line, line);
        return true;
    }
    case Form::load:
    case Form::uniform_load: {
        expect_count(args, 2, line);
        out.regs[0] = binder.vreg(args[0], line);
        const auto addr = parse_bound_addr(binder, args[1], form == Form::uniform_load, constants, line);
        out.regs[1] = addr.base;
        out.imm = addr.offset;
        out.imm_text[0] = addr.offset_text;
        binder.check_span(out.regs[0], false, register_span(out.opcode), line, op + " writes");
        return true;
    }
    case Form::store: {
        expect_count(args, 2, line);
        const auto addr = parse_bound_addr(binder, args[0], false, constants, line);
        out.regs[1] = addr.base;
        out.imm = addr.offset;
        out.imm_text[0] = addr.offset_text;
        out.regs[2] = binder.vreg(args[1], line);
        binder.check_span(out.regs[2], false, register_span(out.opcode), line, op + " stores");
        return true;
    }
    case Form::atomic: {
        expect_count(args, 3, line);
        out.regs[0] = binder.vreg(args[0], line);
        const auto addr = parse_bound_addr(binder, args[1], true, constants, line);
        out.regs[1] = addr.base;
        out.imm = addr.offset;
        out.imm_text[0] = addr.offset_text;
        out.regs[2] = binder.ureg(args[2], line);
        if (out.imm < encoding::atomic_immediate_min || out.imm > encoding::atomic_immediate_max) {
            throw SimError("line " + std::to_string(line) + ": atom offset must fit a signed 14-bit immediate");
        }
        return true;
    }
    case Form::acc_load:
    case Form::acc_store: {
        expect_count(args, 2, line);
        const bool load = form == Form::acc_load;
        const auto& tmem = load ? args[1] : args[0];
        const auto inner = split_brackets(tmem);
        if (inner.size() != 2) {
            throw SimError("line " + std::to_string(line) + ": bad tmem operand '" + tmem + "' (expected [urT, words per row])");
        }
        if (load) out.regs[0] = binder.vreg(args[0], line);
        out.regs[1] = binder.ureg(inner[0], line);
        out.imm = parse_value(inner[1], constants, line);
        out.imm_text[0] = inner[1];
        if (!load) out.regs[2] = binder.vreg(args[1], line);
        binder.check_span(load ? out.regs[0] : out.regs[2], false, register_span(out.opcode), line,
            load ? "acc.ld.v8 writes" : "acc.st.v8 stores");
        return true;
    }
    case Form::barrier:
        expect_count(args, 1, line);
        out.regs[1] = parse_no_offset_uaddr(binder, args[0], "mbar v0 address must be [uniform register] without an encoded offset", line);
        return true;
    case Form::barrier_imm:
    case Form::probe_imm: {
        const bool probe = form == Form::probe_imm;
        expect_count(args, probe ? 3u : 2u, line);
        if (probe) out.regs[0] = binder.pred_dst(args[0], op, line);
        out.regs[1] = parse_no_offset_uaddr(binder, args[probe ? 1 : 0], "mbar v0 address must be [uniform register] without an encoded offset", line);
        const auto& val = args[probe ? 2 : 1];
        if (binder.is_reg_like(val)) {
            out.opcode = static_cast<Opcode>(static_cast<uint8_t>(out.opcode) + 1);
            out.regs[2] = binder.ureg(val, line);
        } else {
            out.imm = parse_value(val, constants, line);
            out.imm_text[0] = val;
        }
        return true;
    }
    case Form::branch:
        expect_count(args, 1, line);
        if (!is_identifier(args[0])) throw SimError("line " + std::to_string(line) + ": bad branch target '" + args[0] + "'");
        out.branch_target = args[0];
        return true;
    default:
        return false;
    }
}

LayoutScan scan_layout(
    const std::string& source, const DeviceProfile& profile, bool allow_at, const PreScanHook& hook) {
    LayoutScan scan;
    ExpressionNames names{&scan.objects, &scan.sections, false};
    ExpressionScope scope(&names);

    std::istringstream input{source};
    std::string raw;
    uint32_t line = 0, last_section_line = 0;
    std::unordered_map<std::string, int32_t> early;
    std::vector<std::vector<OverTarget>> overs; // beside scan.objects

    while (std::getline(input, raw)) {
        ++line;
        const auto clean = trim(raw.substr(0, raw.find(';')));
        if (hook && hook(clean, line, early)) continue;
        if (is_directive(clean, ".equ")) {
            const auto args = operands(trim(clean.substr(4)));
            std::string problem;
            if (args.size() == 2) {
                check_not_register_name(args[0], line, "constant");
                if (const auto v = evaluate_expression(args[1], early, problem);
                    v.has_value() && *v >= -(int64_t{1} << 31) && *v < (int64_t{1} << 31)) {
                    early.emplace(args[0], static_cast<int32_t>(*v));
                }
            }
            continue;
        }
        if (is_directive(clean, ".shmem") || is_directive(clean, ".tmem")) {
            const bool tmem = is_directive(clean, ".tmem");
            parse_object_directive(trim(clean.substr(tmem ? 5 : 6)), tmem, early, line, allow_at, scan.objects, overs);
            continue;
        }
        KernelSection section;
        if (is_directive(clean, ".param")) {
            section = parse_param_directive(trim(clean.substr(6)), line, false);
        } else if (is_directive(clean, ".mbar")) {
            const auto args = operands(trim(clean.substr(5)));
            section.kind = SectionKind::mbar;
            std::tie(section.name, section.count) = mbar_name_and_count(args.empty() ? std::string() : args[0], early, line);
        } else if (is_directive(clean, ".data")) {
            const auto args = operands(trim(clean.substr(5)));
            section.kind = SectionKind::data;
            section.name = section_name(args.empty() ? std::string() : args[0], line, "data");
            section.bytes.assign(args.size() < 2 ? 0 : 4 * (args.size() - 1), 0);
        } else {
            continue;
        }
        for (const auto& earlier : scan.sections) {
            if (earlier.name == section.name) throw SimError("line " + std::to_string(line) + ": duplicate symbol '" + section.name + "'");
        }
        scan.sections.push_back(std::move(section));
        last_section_line = line;
    }

    const auto block = launch_block(scan.sections, profile.shmem_bytes);
    if (!block.has_value()) {
        throw SimError("line " + std::to_string(last_section_line) +
            ": the launch block (.param, .mbar, .data) does not fit shared memory (" +
            std::to_string(profile.shmem_bytes) + " bytes)");
    }
    scan.block = *block;
    for (std::size_t i = 0; i < scan.sections.size(); ++i) {
        scan.sections[i].address = block->addresses[i];
        scan.constants[scan.sections[i].name] = static_cast<int32_t>(scan.sections[i].address);
    }
    place_objects(scan.objects, overs, scan.sections.empty() ? profile.shmem_bytes : block->start,
        uint64_t{profile.tmem_fine_banks} * profile.tmem_words_per_fine_bank);
    for (const auto& object : scan.objects) {
        if (scan.constants.contains(object.name)) {
            throw SimError("line " + std::to_string(object.line) + ": duplicate symbol '" + object.name + "'");
        }
        scan.constants[object.name] = static_cast<int32_t>(object.address);
    }
    return scan;
}

void peel_labels(
    std::string& clean, uint32_t line, std::size_t inst_index,
    const std::unordered_map<std::string, int32_t>& constants,
    std::unordered_map<std::string, std::size_t>& label_index,
    std::vector<AssemblyLabel>& labels) {
    for (;;) {
        const auto colon = clean.find(':');
        if (colon == std::string::npos) break;
        const auto name = clean.substr(0, colon);
        if (!is_identifier(name)) break;
        check_not_register_name(name, line, "label");
        if (label_index.contains(name) || constants.contains(name)) {
            throw SimError("line " + std::to_string(line) + ": duplicate symbol '" + name + "'");
        }
        label_index[name] = labels.size();
        labels.push_back({name, inst_index});
        clean = trim(clean.substr(colon + 1));
        if (clean.empty()) break;
    }
}

std::pair<std::size_t, int32_t> resolve_branch(
    const PendingBranch& branch, std::size_t inst_count,
    const std::unordered_map<std::string, std::size_t>& label_index,
    const std::vector<AssemblyLabel>& labels) {
    const auto found = label_index.find(branch.target);
    if (found == label_index.end()) {
        throw SimError("line " + std::to_string(branch.line) + ": unknown label '" + branch.target + "'");
    }
    const auto target_index = labels[found->second].instruction_index;
    if (target_index >= inst_count) {
        throw SimError("line " + std::to_string(branch.line) + ": branch target falls off kernel");
    }
    const auto displacement = (static_cast<int64_t>(target_index) - static_cast<int64_t>(branch.inst + 1)) * 8;
    if (displacement < encoding::immediate_min || displacement > encoding::immediate_max) {
        throw SimError("line " + std::to_string(branch.line) + ": branch target is out of range");
    }
    return {found->second, static_cast<int32_t>(displacement)};
}

bool handle_common_directive(
    const std::string& clean, uint32_t line, const DeviceProfile& profile,
    const std::unordered_map<std::string, int32_t>& constants,
    std::vector<KernelSection>& sections, std::size_t& next_section, uint32_t& warps) {
    if (is_directive(clean, ".param")) { ++next_section; return true; }
    if (is_directive(clean, ".shmem") || is_directive(clean, ".tmem")) return true;
    if (is_directive(clean, ".warps")) {
        if (warps != 0) throw SimError("line " + std::to_string(line) + ": duplicate .warps");
        warps = parse_warps_directive(trim(clean.substr(6)), line);
        if (warps > profile.core_warps) {
            throw SimError("line " + std::to_string(line) + ": .warps " + std::to_string(warps) +
                " exceeds this profile's " + std::to_string(profile.core_warps) + " warp slots (core.warps)");
        }
        return true;
    }
    if (is_directive(clean, ".mbar") || is_directive(clean, ".data")) {
        auto& section = sections.at(next_section++);
        auto read = is_directive(clean, ".mbar")
            ? parse_mbar_directive(trim(clean.substr(5)), constants, line, false)
            : parse_data_directive(trim(clean.substr(5)), constants, line, false);
        if (read.name != section.name || section_bytes(read) != section_bytes(section)) {
            throw SimError("internal: line " + std::to_string(line) + " is not the section the first pass saw");
        }
        section.expected = read.expected;
        section.bytes = std::move(read.bytes);
        return true;
    }
    return false;
}

std::string handle_equ_directive(
    const std::string& tail, uint32_t line,
    std::unordered_map<std::string, int32_t>& constants,
    const std::unordered_map<std::string, std::size_t>& labels,
    std::vector<std::pair<std::string, int32_t>>& list) {
    const auto args = operands(tail);
    expect_count(args, 2, line);
    check_not_register_name(args[0], line, "constant");
    std::string problem;
    const auto wide = evaluate_expression(args[1], constants, problem);
    if (!wide.has_value() || *wide < -(int64_t{1} << 31) || *wide >= (int64_t{1} << 31)) {
        throw SimError("line " + std::to_string(line) + ": bad or unknown immediate '" + args[1] + "'" +
            (problem.empty() ? std::string(wide.has_value() ? " (out of range)" : "") : " (" + problem + ")"));
    }
    if (constants.contains(args[0]) || labels.contains(args[0])) {
        throw SimError("line " + std::to_string(line) + ": duplicate constant '" + args[0] + "'");
    }
    constants[args[0]] = static_cast<int32_t>(*wide);
    list.emplace_back(args[0], static_cast<int32_t>(*wide));
    return args[1];
}

} // namespace qtxc_internal
} // namespace nanosm
