#pragma once

// The toolchain's public interface: qtx to scheduled assembly (compile_qtx), assembly to a Kernel
// (assemble_asm), the hex text both ways, and the checks a kernel passes at load. The simulator
// includes it for those checks and for SimError. ir.hpp and internal.hpp are the .cpp files' own,
// not part of this interface. What the three texts are: docs/isa.md "The three texts".

#include "isa.hpp"
#include "profile.hpp"

#include <cstddef>
#include <stdint.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace nanosm {

class SimError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct AssemblyLabel {
    std::string name;
    std::size_t instruction_index = 0;
};

struct AssemblyProgram {
    std::string profile_name;
    uint64_t profile_fingerprint = 0;
    uint16_t register_count = 0;
    std::vector<std::pair<std::string, int32_t>> constants;
    std::vector<AssemblyLabel> labels;
    std::vector<Instruction> instructions;
    // What the source declares beside the code (src/isa.hpp Kernel): `.warps`, the launch block's
    // sections in declaration order, each with its shared-memory address, and the launch flags.
    uint32_t warps = 0;
    std::vector<KernelSection> sections;
    std::vector<LaunchFlag> flags;
    // qtx only, one per instruction: the launch flags (a depbar mask) of the sections the
    // instruction's source named. The scheduler turns them into waits (schedule.cpp).
    std::vector<uint8_t> named_flags;
    // qtx only, one per instruction: true for a nop written `fence.g`, false for one written
    // `wait`. The two wait for different counters (schedule.cpp).
    std::vector<bool> global_fences;
    // qtx only, one per instruction: true for an mbar.arrive or mbar.arrive.expect_tx written
    // `.relaxed`, which does not wait for the warp's stores and loads.
    std::vector<bool> relaxed_arrivals;
    // After allocation (qtx), or as an assembly's `.name` lines say: each name and its physical
    // number. `notes`: one per instruction, a comment the assembly carries. `copies`: the
    // bank-conflict copies register allocation inserted.
    std::vector<RegisterName> register_names;
    std::vector<std::string> notes;
    std::vector<std::string> warnings;
    uint32_t copies = 0;
    // The kernel's own memory by name (`.shmem` / `.tmem`, objects.cpp), in declaration order,
    // each with its address.
    std::vector<MemoryObject> objects;
    // Parallel to instructions: the instruction indices a sync qtxc placed can go to. Empty for
    // any other instruction and for a sync the author wrote.
    std::vector<std::vector<std::size_t>> sync_targets;
};

// True for an instruction that requires every lane active: bra.uni, r2ur, the TMA's, the tensor
// core's and the accumulator engines', and a memory, barrier or atomic instruction that reads a
// uniform register.
bool requires_uniform_mask(Opcode opcode);

// check_unwritten_reads is false only for the unit tests' bare kernels in physical registers,
// which read registers nothing wrote on purpose.
AssemblyProgram compile_qtx(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads = true);
AssemblyProgram compile_qtx_file(const std::string& path, const DeviceProfile& profile);
std::string emit_asm(const AssemblyProgram& program);

Kernel assemble_asm(std::string_view source, const DeviceProfile& profile);
Kernel assemble_asm_file(const std::string& path, const DeviceProfile& profile);
// The hex text. Each word's comment names its instruction, an mma.async by its shape when the
// profile's shape list is given.
std::string emit_hex(const Kernel& kernel, const std::vector<MmaShape>* mma_shapes = nullptr);
Kernel load_hex(std::string_view source);
Kernel load_hex_file(const std::string& path);
void validate_kernel(const Kernel& kernel);
// Kernel load: the profile has a unit for every instruction, every instruction passes the rules
// of checks.cpp (check_rules), every uniform register named is below the profile's
// urf.registers, and every adjacent depbar raise + wait carries stall >= 2, else a SimError.
void check_kernel(const Kernel& kernel, const DeviceProfile& profile);
// Kernel load and assembly: `.warps`, sections, and `.flag` fit the profile and match
// launch_block.
void check_kernel_image(const Kernel& kernel, const DeviceProfile& profile);

Kernel compile_and_assemble(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads = true);
Kernel compile_and_assemble_file(const std::string& path, const DeviceProfile& profile);

// Hand assembly: raises each stall to what the kernel's fixed-latency register and predicate
// dependencies and adjacent depbar raises need under `profile` (src/timing.hpp). Depbars and
// waits stay the author's.
Kernel schedule_fixed_stalls(Kernel kernel, const DeviceProfile& profile);

} // namespace nanosm
