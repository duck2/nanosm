#pragma once

#include "isa.hpp"

#include <optional>
#include <stdint.h>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace nanosm {

struct DeviceProfile;

struct ImageSegment {
    uint64_t address = 0;
    std::vector<uint8_t> bytes;
};

// One argument of a launch (docs/qtx.md "Launch"): the value for the kernel's `.param` of that
// name. The parameter's type says what fits: an unsigned integer for ptr and u32, a number for
// f32, 64 bytes for desc.
struct LaunchArgument {
    std::string name;
    std::variant<uint64_t, double, std::vector<uint8_t>> value;
};

// The launch record: the few registers the host writes to start a kernel, in place before the
// first cycle like the warp count. They say where the kernel's launch block is in global
// memory, where it goes in shared memory, how long it is, and after how many delivered bytes
// each launch flag comes down. bind_launch fills it. A kernel with no sections has none.
struct LaunchRecord {
    uint64_t global_address = 0;
    uint32_t shared_address = 0;
    uint32_t bytes = 0;
    std::vector<LaunchFlag> flags;
};

// What the host gives a kernel: how many warps (0: as many as the kernel's `.warps` says), one
// argument per parameter, and global memory. test_shmem and mbars are a test's access: bytes
// written into shared memory before the first cycle, untimed, and barriers declared live. A
// launch that uses test_shmem says so in its run summary (`test_preload:`).
struct Launch {
    uint32_t active_warps = 0;
    std::vector<ImageSegment> test_shmem;
    std::vector<ImageSegment> gmem_image;
    // Barriers the test_shmem image initializes by hand (byte addresses, 8-aligned). Declared,
    // not detected: the sanitizer treats them as live from launch. bind_launch adds the
    // kernel's `.mbar` barriers.
    std::vector<uint32_t> mbars;
    // Last, so that tests written as Launch{warps, shmem, gmem, mbars} stand.
    std::vector<LaunchArgument> args;
    // Where in global memory the host puts the kernel's launch block (a multiple of 4).
    // Absent: the top of global memory, rounded down to a sector.
    std::optional<uint64_t> block_address;
    // The launch record, written by bind_launch (not by the host's caller).
    std::optional<LaunchRecord> record;
};

// The host's part of a launch, done once when a machine is built. It settles the warp count
// against the kernel's `.warps`, makes the launch block's bytes, writes them into GLOBAL memory
// at block_address and fills the launch record: the machine copies the block into shared memory
// (src/machine/launch_copy.cpp). A wrong argument is refused by name. The result has no args.
Launch bind_launch(const Kernel& kernel, Launch launch, const DeviceProfile& profile);

// What a kernel declares, as JSON, for a host and for a test that looks inside (the C API's
// nanosm_qtx_kernel_info): its warps (0: it does not say), params (the signature, in order),
// sections (the launch block, in order), block (its place in shared memory), flags, symbols,
// objects, registers (the qtx's names and qtxc's numbers) and warnings.
std::string emit_kernel_info(const Kernel& kernel);

// A launch image (a `.launch.json` file, "format": "nanosm-launch-v0"): the complete cycle-0
// input, a profile-stamped kernel and its launch. nanosm.launch's write_image writes one and
// nanosm_run replays it. Bytes and 64-bit words are hexadecimal strings, addresses JSON
// integers. Segments are applied in array order, later overlapping bytes winning.
struct LaunchImage {
    Kernel kernel;
    Launch launch;
};

std::string emit_launch_image(const LaunchImage& image);
LaunchImage load_launch_image(std::string_view source);
LaunchImage load_launch_image_file(const std::string& path);
std::string emit_launch_state(const Launch& launch);
Launch load_launch_state(std::string_view source);

} // namespace nanosm
