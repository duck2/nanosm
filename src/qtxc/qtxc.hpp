#pragma once

// The toolchain's public interface (src/qtxc/): qtx -> scheduled assembly
// (compile_qtx), assembly -> Kernel (assemble_asm), the hex text both ways,
// and the checks a kernel passes at load. The simulator includes it for those
// checks and for SimError, which lives here for now. How each step works is in
// the .cpp files next to it; ir.hpp and internal.hpp are theirs, not part of
// this interface.
//
// The three layers. qtx has semantic instructions and no control bits.
// Assembly is scheduled qtx: every instruction with its register numbers and
// its explicit control fields (predicate, stall, the depbar it sets and the
// ones it waits on); it is the layer a person edits by hand. Hex is one
// annotated 64-bit instruction word per line, what the simulator fetches,
// with the register count the assembler derived. One device profile serves
// all three: assembly and hex carry its name and fingerprint (a hash of its
// fields, src/profile.cpp profile_json), and the assembler and kernel load
// refuse a kernel whose name or fingerprint is not the profile's, so a
// schedule cannot run under timings it was not made for.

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
    // What the source declares beside the code (src/isa.hpp Kernel): `.warps`,
    // the sections of the launch block in declaration order (`.param`,
    // `.mbar`, `.data`, each with its shared-memory address) and the launch
    // flags over them. Assembly text carries the same directives and `.flag`.
    uint32_t warps = 0;
    std::vector<KernelSection> sections;
    std::vector<LaunchFlag> flags;
    // qtx only, one per instruction: the launch flags (a depbar mask) of the
    // sections the instruction's source named. The scheduler turns them into
    // waits (schedule.cpp); assembly's waits are the author's.
    std::vector<uint8_t> named_flags;
    // qtx only, one per instruction: true for a nop written `fence.g`, which
    // waits for the counters of the warp's sts / stg / stg.v8 and of its
    // tma.stores; a nop written `wait` waits for every live counter.
    std::vector<bool> global_fences;
    // qtx only, one per instruction: true for an mbar.arrive or
    // mbar.arrive.expect_tx written `.relaxed`, which does not wait for the
    // warp's stores and loads; one written bare or `.release` does.
    std::vector<bool> relaxed_arrivals;
    // After allocation (qtx), or as an assembly's `.name` lines say: each
    // name and its physical number. `notes`: one per instruction, a comment
    // the assembly carries; `warnings`: diagnostics emitted during compilation;
    // `copies`: bank-conflict copies inserted by register allocation.
    std::vector<RegisterName> register_names;
    std::vector<std::string> notes;
    std::vector<std::string> warnings;
    uint32_t copies = 0;
    // The kernel's own memory by name (`.shmem` / `.tmem`, objects.cpp), in
    // declaration order, each with its address.
    std::vector<MemoryObject> objects;
    // Exact instruction-index targets for compiler-placed sync instructions
    // (parallel to instructions; empty for non-sync or author-written sync).
    std::vector<std::vector<std::size_t>> sync_targets;
};

// Instructions that require every lane active (the sanitizer's
// check_uniform_mask set: bra.uni, r2ur, TMA, tensor-core/accumulator engine
// ops, and queued memory/barrier/atomic instructions reading a uniform
// register).
bool requires_uniform_mask(Opcode opcode);

// The unit tests' bare kernels in physical registers read registers nothing
// wrote on purpose; they compile with check_unwritten_reads false. Every other
// caller leaves it on.
AssemblyProgram compile_qtx(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads = true);
AssemblyProgram compile_qtx_file(const std::string& path, const DeviceProfile& profile);
std::string emit_asm(const AssemblyProgram& program);

Kernel assemble_asm(std::string_view source, const DeviceProfile& profile);
Kernel assemble_asm_file(const std::string& path, const DeviceProfile& profile);
// The hex text; each word's comment names its instruction, an mma.async by
// its shape when the profile's shape list is given.
std::string emit_hex(const Kernel& kernel, const std::vector<MmaShape>* mma_shapes = nullptr);
Kernel load_hex(std::string_view source);
Kernel load_hex_file(const std::string& path);
void validate_kernel(const Kernel& kernel);
// Kernel load: every instruction passes the rules qtxc and the assembler apply
// per source line (checks.cpp check_instruction) and every uniform register
// named is below the profile's urf.registers, else a SimError naming the pc.
void check_kernel(const Kernel& kernel, const DeviceProfile& profile);
// Kernel load and assembly: `.warps`, sections, and `.flag` fit the profile
// and match launch_block.
void check_kernel_image(const Kernel& kernel, const DeviceProfile& profile);

Kernel compile_and_assemble(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads = true);
Kernel compile_and_assemble_file(const std::string& path, const DeviceProfile& profile);

// Hand assembly: raise each stall to what the kernel's fixed-latency register
// and predicate dependencies need under `profile` (src/timing.hpp); depbars
// and waits stay the author's.
Kernel schedule_fixed_stalls(Kernel kernel, const DeviceProfile& profile);

} // namespace nanosm
