// The TMA's instruction form, its operand read and its descriptor: uniform-register operands
// and a tile cut from a tensor of up to four dimensions. The data, and the timing of the read.
#include "test_support.hpp"

namespace {

using namespace nanosm_test;

// A dense four-dimensional tensor of 32-bit words in global memory (channel, head, sequence,
// batch). Each word holds a constant plus its element index.
constexpr std::array<uint32_t, 4> tensor_dims{8, 3, 6, 2};
constexpr std::array<uint32_t, 3> tensor_strides{8, 24, 144};
constexpr uint32_t tensor_elements = 288;
constexpr uint32_t descriptor_4d = 4096;
constexpr uint32_t descriptor_2d = 4160; // the same words as a two-dimensional tensor
constexpr uint32_t barrier = 4352;

uint32_t tensor_word(const std::array<int64_t, 4>& at) {
    int64_t index = at[0];
    for (uint32_t dimension = 0; dimension < 4; ++dimension) {
        if (at[dimension] < 0 || at[dimension] >= tensor_dims[dimension]) return 0; // zero-filled
        if (dimension > 0) index += at[dimension] * tensor_strides[dimension - 1];
    }
    return 1000u + static_cast<uint32_t>(index);
}

// Tiles whose rows step along the sequence. rows_of_8 is the two-dimensional view.
nanosm::TmaDescriptor sequence_tiles(uint16_t rows) {
    nanosm::TmaDescriptor descriptor;
    descriptor.dimensions = tensor_dims;
    descriptor.strides = tensor_strides;
    descriptor.tile_length = 8;
    descriptor.tile_rows = rows;
    descriptor.row_dimension = 2;
    return descriptor;
}

nanosm::TmaDescriptor rows_of_8(uint16_t rows) {
    nanosm::TmaDescriptor descriptor;
    descriptor.dimensions = {8, tensor_elements / 8, 1, 1};
    descriptor.strides = {8, 0, 0};
    descriptor.tile_length = 8;
    descriptor.tile_rows = rows;
    return descriptor;
}

// The launch: the tensor in global memory, both descriptors, `barriers` barriers from `barrier`
// on, each expecting `tx` bytes, and the shared memory below the descriptors poisoned so that a
// zero fill shows.
nanosm::Launch tensor_launch(uint32_t warps, uint16_t tile_rows, uint32_t barriers, uint32_t tx) {
    auto launch = launch_warps(warps);
    auto& gmem = image_bytes(launch.gmem_image, tensor_elements * 4);
    for (uint32_t i = 0; i < tensor_elements; ++i) write_u32(gmem, 4 * i, 1000u + i);
    auto& shmem = image_bytes(launch.test_shmem, 8192);
    for (uint32_t address = 0; address < descriptor_4d; address += 4) write_u32(shmem, address, 0xdeadbeefu);
    write_tma_descriptor(shmem, descriptor_4d, sequence_tiles(tile_rows));
    write_tma_descriptor(shmem, descriptor_2d, rows_of_8(tile_rows));
    for (uint32_t i = 0; i < barriers; ++i) write_mbar(shmem, barrier + 8 * i, mbar_state(1, 0, static_cast<int32_t>(tx)));
    return launch;
}

// The tile of `rows` rows at `buffer` holds the tensor's elements from `origin` on, its rows
// stepping along `row_dimension`.
void require_tile(const nanosm::Machine& machine, uint32_t buffer, std::array<int64_t, 4> origin, uint32_t rows,
    uint32_t row_dimension, const std::string& what) {
    for (uint32_t y = 0; y < rows; ++y) {
        for (uint32_t x = 0; x < 8; ++x) {
            auto at = origin;
            at[0] += x;
            at[row_dimension] += y;
            require_eq(machine.read_shmem_u32(buffer + 4 * (8 * y + x)), tensor_word(at),
                what + ": element (" + std::to_string(x) + ", " + std::to_string(y) + ")");
        }
    }
}

// The two-dimensional view: `rows` rows from `first_row` on lie at `buffer`, row after row.
void require_rows(const nanosm::Machine& machine, uint32_t buffer, uint32_t first_row, uint32_t rows,
    const std::string& what) {
    for (uint32_t word = 0; word < 8 * rows; ++word) {
        require(machine.read_shmem_u32(buffer + 4 * word) == 1000u + 8 * first_row + word,
            what + ": word " + std::to_string(word));
    }
}

// The issue cycles of the instructions named `name`. command_pushes: the cycle each TMA
// command was pushed into the queue.
std::vector<uint64_t> issues_named(const nanosm::Machine& machine, const std::string& name) {
    std::vector<uint64_t> cycles;
    for (const auto& event : machine.trace().events()) {
        if (is_issue_event(event) && event.name == name) cycles.push_back(event.start_cycle);
    }
    return cycles;
}

std::vector<uint64_t> command_pushes(const nanosm::Machine& machine) {
    std::vector<uint64_t> cycles;
    for (const auto& event : events_named(machine, "tma command")) cycles.push_back(event.start_cycle);
    std::sort(cycles.begin(), cycles.end());
    return cycles;
}

} // namespace

// tma.load.1d to .4d on one descriptor: each reads as many coordinates as its name says and
// takes the rest as zero.
TEST(TmaOperands, four_coordinate_counts) {
    nanosm::Machine machine(canonical_profile(), compile(R"(
        umov ur0, 0
        umov ur1, 256
        umov ur2, 512
        umov ur12, 768
        umov ur3, 4352
        umov ur8, 0
        umov ur9, 1
        umov ur10, 2
        umov ur11, 1
        tma.load.1d [ur0], [4096, ur8], [ur3]
        tma.load.2d [ur1], [4096, ur8], [ur3]
        tma.load.3d [ur2], [4096, ur8], [ur3]
        tma.load.4d [ur12], [4096, ur8], [ur3]
    )" + wait_on("ur3", "loaded") + "halt\n"), tensor_launch(1, 2, 1, 4 * 64));
    machine.run(20000);
    require_tile(machine, 0, {0, 0, 0, 0}, 2, 2, ".1d (c0 only)");
    require_tile(machine, 256, {0, 1, 0, 0}, 2, 2, ".2d (c0, c1)");
    require_tile(machine, 512, {0, 1, 2, 0}, 2, 2, ".3d (c0 .. c2)");
    require_tile(machine, 768, {0, 1, 2, 1}, 2, 2, ".4d (c0 .. c3)");
    require(machine.trace().summary().tma_command_completions == 4, "four commands completed");
}

// A tile cut from the four-dimensional tensor with some of its columns and rows outside,
// which load as zero. A second tile is outside the tensor in a dimension it does not walk
// and is all zero.
TEST(TmaOperands, tile_from_a_four_dimensional_tensor) {
    nanosm::Machine machine(canonical_profile(), compile(R"(
        umov ur0, 0
        umov ur1, 512
        umov ur3, 4352
        umov ur8, -2
        umov ur9, 2
        umov ur10, 4
        umov ur11, 1
        tma.load.4d [ur0], [4096, ur8], [ur3]
        umov ur9, 3
        tma.load.4d [ur1], [4096, ur8], [ur3]
    )" + wait_on("ur3", "loaded") + "halt\n"), tensor_launch(1, 4, 1, 2 * 128));
    machine.run(20000);
    require_tile(machine, 0, {-2, 2, 4, 1}, 4, 2, "tile at (-2, 2, 4, 1)");
    require_tile(machine, 512, {-2, 3, 4, 1}, 4, 2, "tile at head 3 (outside)");
    const auto& summary = machine.trace().summary();
    require(summary.tma_logical_bytes == 256 && summary.tma_useful_bytes == 6 * 2 * 4,
        "logical / useful bytes: two 128-byte tiles, 12 elements in the tensor");
}

// The cycles of the operand read: when a command is pushed into the queue, which instructions
// behind a tma are refused while it holds the uniform read ports and which are not, and two
// warps' commands that each keep their own operands.
TEST(TmaOperands, uniform_reader_refused_during_the_rounds) {
    const auto& profile = canonical_profile();
    require(nanosm::tma_operand_rounds(1) == 2 && nanosm::tma_operand_rounds(2) == 2 &&
            nanosm::tma_operand_rounds(3) == 3 && nanosm::tma_operand_rounds(4) == 3,
        "rounds for N = 1 .. 4");
    require(nanosm::issue_to_tma_command(2, profile) == 3 && nanosm::issue_to_tma_command(4, profile) == 4,
        "a .2d is pushed at issue + 3, a .4d at issue + 4");
    const std::string setup = R"(
        umov ur0, 0
        umov ur4, 256
        umov ur1, 4352
        umov ur2, 5
        umov ur8, 0
        umov ur9, 0
        umov ur10, 0
        umov ur11, 0
    )";
    nanosm::Machine refused(profile, compile(setup + R"(
        tma.load.4d [ur0], [4096, ur8], [ur1]
        uaddi ur3, ur2, 1
        tma.load.2d [ur4], [4096, ur8], [ur1]
        uaddi ur5, ur2, 2
    )" + wait_on("ur1", "loaded") + "halt\n"), tensor_launch(1, 2, 1, 2 * 64), {.timeline = true});
    refused.run(20000);
    const auto four = issues_named(refused, "tma.load.4d");
    const auto two = issues_named(refused, "tma.load.2d");
    const auto readers = issues_named(refused, "uaddi");
    const auto pushes = command_pushes(refused);
    require(four.size() == 1 && two.size() == 1 && readers.size() == 2 && pushes.size() == 2, "the run's issues");
    require_eq(readers[0], four[0] + 3, "the issue of the reader behind the .4d (T + 3)");
    require_eq(readers[1], two[0] + 2, "the issue of the reader behind the .2d (T + 2)");
    require(pushes[0] == four[0] + 4 && pushes[1] == two[0] + 3, "the commands were pushed at the wrong cycles");
    require(refused.trace().summary().urf_read_ports_held == 3, "three refused warp-cycles");
    require(refused.trace().summary_text().find("urf: writes=10 read_ports_held=3\n") != std::string::npos,
        "the summary's urf line");
    require(refused.read_ureg(0, 3) == 6 && refused.read_ureg(0, 5) == 7, "the readers' results");
    require_tile(refused, 0, {0, 0, 0, 0}, 2, 2, ".4d");
    require_tile(refused, 256, {0, 0, 0, 0}, 2, 2, ".2d");

    nanosm::Machine free_ports(profile, compile(setup + R"(
        tma.load.4d [ur0], [4096, ur8], [ur1]
        mov  r1, 7
        umov ur6, 9
    )" + wait_on("ur1", "loaded") + "halt\n"), tensor_launch(1, 2, 1, 64), {.timeline = true});
    free_ports.run(20000);
    const auto tma = issues_named(free_ports, "tma.load.4d");
    require(issues_named(free_ports, "mov") == std::vector<uint64_t>{tma.at(0) + 1}, "the vector mov waited");
    const auto umovs = issues_named(free_ports, "umov");
    require(!umovs.empty() && umovs.back() == tma.at(0) + 2, "the uniform write that reads nothing waited");
    require(free_ports.trace().summary().urf_read_ports_held == 0, "nothing was refused");

    nanosm::Machine per_lane(profile, compile("mov r1, 2\n" + setup + R"(
        tma.load.4d [ur0], [4096, ur8], [ur1]
        add  r3, r1, ur2
    )" + wait_on("ur1", "loaded") + "halt\n"), tensor_launch(1, 2, 1, 64), {.timeline = true});
    per_lane.run(20000);
    const auto behind = issues_named(per_lane, "tma.load.4d");
    require(issues_named(per_lane, "add") == std::vector<uint64_t>{behind.at(0) + 3},
        "the add with a uniform source behind the .4d did not issue at T + 3");
    require(per_lane.trace().summary().urf_read_ports_held == 2, "two refused warp-cycles for the add");
    require_lanes(per_lane, 3, 7, "the add's result");

    nanosm::Machine two_warps(profile, compile(R"(
        usread ur0, WARP_ID
        ushli ur1, ur0, 8
        uaddi ur2, ur1, 128
        ushli ur3, ur0, 3
        uaddi ur3, ur3, 4352
        umov  ur8, 0
        umov  ur9, ur0
        umov  ur10, 3
        tma.load.2d [ur1], [4096, ur8], [ur3]
        tma.load.3d [ur2], [4096, ur8], [ur3]
    )" + wait_on("ur3", "loaded") + "halt\n"), tensor_launch(2, 2, 2, 2 * 64), {.timeline = true});
    two_warps.run(20000);
    for (uint32_t warp = 0; warp < 2; ++warp) {
        const auto where = "warp " + std::to_string(warp);
        require_tile(two_warps, 256 * warp, {0, warp, 0, 0}, 2, 2, where + " .2d");
        require_tile(two_warps, 256 * warp + 128, {0, warp, 3, 0}, 2, 2, where + " .3d");
    }
    std::vector<std::pair<uint64_t, uint64_t>> issues; // (cycle, rounds)
    for (const auto cycle : issues_named(two_warps, "tma.load.2d")) issues.emplace_back(cycle, 2);
    for (const auto cycle : issues_named(two_warps, "tma.load.3d")) issues.emplace_back(cycle, 3);
    std::sort(issues.begin(), issues.end());
    require(issues.size() == 4, "four tma issues");
    for (std::size_t i = 1; i < issues.size(); ++i) {
        require(issues[i].first >= issues[i - 1].first + issues[i - 1].second,
            "a tma was accepted while the previous one still had rounds to start");
    }
}

// The instruction right after a tma rewrites its operand registers: the first command still
// uses the old buffer, barrier and row, the second the new ones.
TEST(TmaOperands, operand_registers_rewritten_on_the_next_instruction) {
    nanosm::Machine machine(canonical_profile(), compile(R"(
        umov ur0, 0
        umov ur1, 4352
        umov ur8, 0
        umov ur9, 1
        tma.load.2d [ur0], [4160, ur8], [ur1]
        umov ur9, 5
        umov ur0, 256
        umov ur1, 4360
        tma.load.2d [ur0], [4160, ur8], [ur1]
        umov ur2, 4352
    )" + wait_on("ur2", "first") + wait_on("ur1", "second") + "halt\n"), tensor_launch(1, 2, 2, 64),
        {.timeline = true});
    machine.run(20000);
    const auto tma = issues_named(machine, "tma.load.2d");
    const auto writes = issues_named(machine, "umov");
    require(tma.size() == 2 && std::find(writes.begin(), writes.end(), tma[0] + 1) != writes.end(),
        "the row coordinate was not rewritten the cycle after the tma");
    require_rows(machine, 0, 1, 2, "the first command (rows 1, 2)");
    require_rows(machine, 256, 5, 2, "the second command (rows 5, 6)");
    require(machine.read_mbar_state(4352).phase && machine.read_mbar_state(4360).phase, "both barriers completed");
}

// A buffer or a barrier address that is not aligned as the TMA needs: the sanitizer's PANIC.
TEST(TmaOperands, unwired_low_bits_panic) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    for (const auto& [buffer, mbar, needle] : {
             std::tuple{4u, 4352u, std::string("tma buffer address 4 is not 64-byte aligned")},
             std::tuple{0u, 4356u, std::string("tma barrier address 4356 is not 8-byte aligned")},
         }) {
        nanosm::Machine machine(canonical_profile(), compile(tma_operands_asm(0, buffer, 1, mbar, 8, {0, 0}) +
            "tma.load.2d [ur0], [4160, ur8], [ur1]\n" + wait_on("ur1", "loaded") + "halt\n"),
            tensor_launch(1, 2, 1, 64));
        expect_panic(machine, {needle}, needle);
    }
}

// The descriptor's encoding round-trips, and reserved element sizes, reserved bytes and an
// unknown layout are refused. The assembler prints and parses the tma forms, and refuses an
// unaligned descriptor address and coordinates past the last uniform register.
TEST(TmaOperands, descriptor_and_toolchain) {
    nanosm::TmaDescriptor descriptor = sequence_tiles(4);
    descriptor.base = 0x123456780ull;
    descriptor.element_bytes = 2;
    descriptor.layout = nanosm::TileLayout::swizzle64;
    descriptor.transposed = true;
    descriptor.tile_length = 64;
    descriptor.tile_rows = 16;
    descriptor.dimensions = {64, 3, 100, 2};
    descriptor.strides = {64, 192, 19200};
    auto bytes = nanosm::encode_tma_descriptor(descriptor);
    const auto decoded = nanosm::decode_tma_descriptor(bytes.data(), bytes.size());
    require(nanosm::encode_tma_descriptor(decoded) == bytes && decoded.base == descriptor.base &&
            decoded.dimensions == descriptor.dimensions && decoded.strides == descriptor.strides &&
            decoded.tile_length == 64 && decoded.tile_rows == 16 && decoded.row_dimension == 2 &&
            decoded.layout == nanosm::TileLayout::swizzle64 && decoded.transposed,
        "the descriptor does not round-trip");
    for (const uint8_t reserved_size : {8, 16}) {
        auto wide = rows_of_8(1);
        wide.element_bytes = reserved_size;
        expect_error<nanosm::SimError>([&] { (void)nanosm::encode_tma_descriptor(wide); }, {"is reserved"},
            "element size " + std::to_string(reserved_size));
    }
    bytes[50] = 1;
    expect_error<nanosm::SimError>([&] { (void)nanosm::decode_tma_descriptor(bytes.data(), bytes.size()); },
        {"reserved bytes"}, "a nonzero reserved byte");
    bytes[50] = 0;
    bytes[nanosm::tma_encoding::layout] = 2;
    expect_error<nanosm::SimError>([&] { (void)nanosm::decode_tma_descriptor(bytes.data(), bytes.size()); },
        {"layout must be"}, "layout byte 2");

    const auto kernel = compile("tma.store.3d [4096, ur4], [ur1], [ur2]\ntma.load.1d [ur0], [512, ur15], [ur3]\nhalt\n");
    const auto store = nanosm::decode(kernel.words.at(0));
    const auto load = nanosm::decode(kernel.words.at(1));
    require(store.opcode == nanosm::Opcode::tma_store_3d && load.opcode == nanosm::Opcode::tma_load_1d,
        "the opcodes");
    require(nanosm::format_instruction(store, false) == "tma.store.3d [4096, ur4], [ur1], [ur2]" &&
            nanosm::format_instruction(load, false) == "tma.load.1d [ur0], [512, ur15], [ur3]",
        "the printed forms: " + nanosm::format_instruction(store, false));
    expect_error<nanosm::SimError>([] { (void)compile("tma.load.1d [ur0], [4100, ur4], [ur1]\nhalt\n"); },
        {"must be 64-byte aligned"}, "an unaligned descriptor address");
    // Four coordinates from three below the last uniform register pass it by one.
    const auto registers = canonical_profile().urf_registers;
    const auto from = "ur" + std::to_string(registers - 3);
    expect_error<nanosm::SimError>([&] { (void)compile("tma.load.4d [ur0], [4096, " + from + "], [ur1]\nhalt\n"); },
        {"has only 3 from there on"}, "qtx coordinates " + from + " .. ur" + std::to_string(registers));
    expect_error<nanosm::SimError>(
        [&] {
            (void)nanosm::assemble_asm(
                hand_asm(canonical_profile(), "tma.load.4d [ur0], [4096, " + from + "], [ur1] {set=-}\nhalt"),
                canonical_profile());
        },
        {"pass this profile's last uniform register"}, "assembly coordinates " + from + " .. ur" + std::to_string(registers));
    (void)compile("tma.load.1d [ur0], [4096, ur" + std::to_string(registers - 1) + "], [ur1]\nhalt\n");
}
