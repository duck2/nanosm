#pragma once

// Shared declarations between src/qtxc/*.cpp. Not part of the public interface
// (qtxc.hpp).

#include "qtxc/ir.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <stdint.h>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace nanosm {
namespace qtxc_internal {

// Text, token, constant, and opcode helpers (parse_common.cpp).
std::string trim(std::string value);
std::string upper(std::string value);
std::vector<std::string> split(const std::string& text, char separator);
std::vector<std::string> operands(const std::string& text);
void expect_count(const std::vector<std::string>& args, std::size_t count, uint32_t line);
std::string read_file(const std::string& path);
bool is_identifier(std::string_view text);
bool is_phys_reg(std::string_view text);
bool is_phys_ureg(std::string_view text);
bool is_phys_pred(std::string_view text);
void check_not_register_name(std::string_view name, uint32_t line, const char* what);
int32_t parse_value(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line);
bool is_float_literal(const std::string& text, const std::unordered_map<std::string, int32_t>& constants);
int32_t parse_word(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line);
std::vector<std::string> split_brackets(const std::string& text);
Opcode parse_setp_opcode(const std::string& written, bool uniform, bool immediate, bool qtx, uint32_t line);
std::pair<std::string, uint64_t> parse_profile_directive(const std::string& tail, uint32_t line);

// Uniform-source placement for per-lane ALU / FPU instructions (parse_common.cpp).
struct UniformSrc {
    std::string text;
    int kind = 0; // 0 vector, 1 uniform, -1 undecided (QTX deferred inference)
    uint32_t place = 0;
    bool constant = false;
};
SimError constant_refusal(
    Opcode opcode, uint32_t line, const std::string& source_line,
    const std::string& first, const std::string& second);
void place_uniform_sources(
    Opcode opcode, uint32_t line, const std::string& source_line,
    const std::vector<UniformSrc>& sources, bool allow_commute,
    std::array<uint32_t, 4>& regs, bool& src1_uniform);

// Operand-binding policy separating QTX virtual registers from hand-assembly
// physical registers across shared standard instruction forms (parse_common.cpp).
struct ParsedOp {
    Opcode opcode{};
    std::array<uint32_t, 4> regs{};
    int32_t imm = 0;
    std::array<std::string, 2> imm_text{};
    std::string branch_target;
};

struct RegBinder {
    virtual ~RegBinder() = default;
    virtual uint32_t vreg(const std::string& text, uint32_t line) = 0;
    virtual uint32_t ureg(const std::string& text, uint32_t line) = 0;
    virtual uint32_t pred_dst(const std::string& text, const std::string& what, uint32_t line) = 0;
    [[nodiscard]] virtual bool is_reg_like(std::string_view text) const = 0;
    [[nodiscard]] virtual bool is_ureg_like(std::string_view text) const = 0;
    [[nodiscard]] virtual bool valid_addr_base(std::string_view text, bool uniform) const = 0;
    virtual void check_span(
        uint32_t first, bool uniform, uint32_t count, uint32_t line, const std::string& what) const = 0;
    virtual void check_shift(
        Opcode opcode, int32_t amount, const std::string& text, const std::string& source, uint32_t line) const = 0;
    [[nodiscard]] virtual bool is_qtx() const = 0;
};

bool parse_standard_op(
    RegBinder& binder, const std::string& op, const std::vector<std::string>& args,
    const std::string& source_line, const std::unordered_map<std::string, int32_t>& constants,
    const DeviceProfile& profile, uint32_t line, ParsedOp& out);

// Shared layout pre-pass, label handling, branch resolution, and common directives.
struct LayoutScan {
    std::vector<KernelSection> sections;
    std::vector<MemoryObject> objects;
    std::unordered_map<std::string, int32_t> constants;
    LaunchBlock block;
};
struct PendingBranch {
    std::size_t inst = 0;
    std::string target;
    uint32_t line = 0;
};
using PreScanHook = std::function<bool(
    const std::string& clean, uint32_t line, const std::unordered_map<std::string, int32_t>& early_constants)>;
LayoutScan scan_layout(
    const std::string& source, const DeviceProfile& profile, bool allow_at, const PreScanHook& hook = {});
void peel_labels(
    std::string& clean, uint32_t line, std::size_t inst_index,
    const std::unordered_map<std::string, int32_t>& constants,
    std::unordered_map<std::string, std::size_t>& label_index,
    std::vector<AssemblyLabel>& labels);
std::pair<std::size_t, int32_t> resolve_branch(
    const PendingBranch& branch, std::size_t inst_count,
    const std::unordered_map<std::string, std::size_t>& label_index,
    const std::vector<AssemblyLabel>& labels);
bool handle_common_directive(
    const std::string& clean, uint32_t line, const DeviceProfile& profile,
    const std::unordered_map<std::string, int32_t>& constants,
    std::vector<KernelSection>& sections, std::size_t& next_section, uint32_t& warps);
std::string handle_equ_directive(
    const std::string& tail, uint32_t line,
    std::unordered_map<std::string, int32_t>& constants,
    const std::unordered_map<std::string, std::size_t>& labels,
    std::vector<std::pair<std::string, int32_t>>& list);

// Frontends, CFG, directives, expressions, objects, registers, checks.
IrProgram parse_qtx(std::string_view source, const DeviceProfile& profile);

bool is_branch(Opcode opcode);
bool transfers_control(Opcode opcode);
bool has_displacement(Opcode opcode);
uint16_t register_count(const std::vector<Instruction>& instructions);

bool is_directive(const std::string& clean, std::string_view name);
std::string section_name(const std::string& name, uint32_t line, const char* what);
std::pair<std::string, uint32_t> mbar_name_and_count(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, uint32_t line);
uint32_t parse_warps_directive(const std::string& tail, uint32_t line);
KernelSection parse_param_directive(const std::string& tail, uint32_t line, bool with_address);
KernelSection parse_mbar_directive(
    const std::string& tail, const std::unordered_map<std::string, int32_t>& constants, uint32_t line,
    bool with_address);
KernelSection parse_data_directive(
    const std::string& tail, const std::unordered_map<std::string, int32_t>& constants, uint32_t line,
    bool with_address);
LaunchFlag parse_flag_directive(const std::string& tail, uint32_t line);
std::string format_section_directive(const KernelSection& section, bool with_address);
std::string format_flag_directive(const LaunchFlag& flag);
RegisterName parse_name_directive(const std::string& tail, uint32_t line);
std::string format_name_directive(const RegisterName& entry);

struct ExpressionNames {
    const std::vector<MemoryObject>* objects = nullptr;
    const std::vector<KernelSection>* sections = nullptr;
    bool addresses_known = false;
};
class ExpressionScope {
public:
    explicit ExpressionScope(const ExpressionNames* names);
    ~ExpressionScope();
    ExpressionScope(const ExpressionScope&) = delete;
    ExpressionScope& operator=(const ExpressionScope&) = delete;
private:
    const ExpressionNames* previous_;
};
std::optional<int64_t> evaluate_expression(
    const std::string& text, const std::unordered_map<std::string, int32_t>& constants, std::string& problem);

// One `over=` target: the object it names and, for NAME[i], the element. MemoryObject::over
// holds the same target as written.
struct OverTarget {
    std::string name;
    std::optional<uint64_t> element;
};
void parse_object_directive(
    const std::string& tail, bool tmem, const std::unordered_map<std::string, int32_t>& constants, uint32_t line,
    bool allow_at, std::vector<MemoryObject>& objects, std::vector<std::vector<OverTarget>>& overs);
void place_objects(
    std::vector<MemoryObject>& objects, const std::vector<std::vector<OverTarget>>& overs, uint32_t shmem_limit,
    uint64_t tmem_words);
std::string format_object_directive(const MemoryObject& object);

std::optional<std::string> unwritten_read(const IrProgram& ir, const Cfg& cfg);
void lower_divergence(IrProgram& ir, const DeviceProfile& profile);
AssemblyProgram allocate_and_lower(IrProgram& ir, const DeviceProfile& profile);

void check_instruction(const Instruction& inst, const DeviceProfile& profile, const std::string& where);
void check_rf_read_round(const Instruction& inst, const DeviceProfile& profile, const std::string& where);

} // namespace qtxc_internal

using namespace qtxc_internal;

} // namespace nanosm
