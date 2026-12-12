// Encoding, the compiler's controls, branches, mbar basics, launch images.
#include "test_support.hpp"

using namespace nanosm_test;

namespace {

// Hand assembly: controls default, fixed stalls raised.
nanosm::Kernel assemble(const std::string& body) {
    return hand_assemble(hand_asm(canonical_profile(), body), canonical_profile());
}

// A kernel with a launch block (docs/qtx.md "Launch"): it reads its parameters and its constants
// and stores them to the global address it was given.
const char* const argument_kernel = R"(
.warps 1
.param ptr  OUT
.param u32  N
.param f32  X
.param desc D
.equ SEVEN, 7
.mbar BAR, expect 3
.data K, f32 1.5, -inf
.data T, u32 SEVEN, 9
        umov  ur1, OUT
        umov  ur2, N
        umov  ur3, X
        umov  ur4, K
        umov  ur5, T
        lds.uni r1, [ur1]
        lds.uni r2, [ur2]
        lds.uni r4, [ur3]
        lds.uni r5, [ur4]
        lds.uni r7, [ur5]
        sread r6, LANE_ID
        shli  r6, r6, 2
        add   r9, r1, r6
        stg   [r9], r2
        stg   [r9 + 64], r4
        stg   [r9 + 128], r5
        stg   [r9 + 192], r7
        halt
)";

nanosm::Launch argument_launch() {
    nanosm::TmaDescriptor descriptor;
    descriptor.base = 0x1122334455667788ull;
    descriptor.element_bytes = 4;
    descriptor.dimensions = {16, 1, 1, 1};
    descriptor.tile_length = 16;
    descriptor.tile_rows = 1;
    const auto encoded = nanosm::encode_tma_descriptor(descriptor);
    nanosm::Launch launch; // no warp count: the kernel says .warps 1
    launch.args = {
        {"X", 2.5},
        {"OUT", uint64_t{4096}},
        {"D", std::vector<uint8_t>(encoded.begin(), encoded.end())},
        {"N", uint64_t{41}},
    };
    return launch;
}

} // namespace

TEST(Basics, encoding_round_trip) {
    nanosm::Instruction inst;
    inst.opcode = nanosm::Opcode::add;
    inst.control.stall = 21; // needs the fifth stall bit
    inst.control.set_depbar = 4;
    inst.control.wait_mask = 0b100101;
    inst.dst = 200;
    inst.src0 = 129;
    inst.src1 = 255;
    const auto decoded = nanosm::decode(nanosm::encode(inst));
    require(decoded.opcode == inst.opcode, "opcode encoding mismatch");
    require(decoded.control.stall == 21, "stall encoding mismatch");
    require(decoded.control.set_depbar == 4, "set-depbar encoding mismatch");
    require(decoded.control.wait_mask == 0b100101, "wait-mask encoding mismatch");
    require(
        decoded.dst == 200 && decoded.src0 == 129 && decoded.src1 == 255,
        "eight-bit register encoding mismatch");

    inst.opcode = nanosm::Opcode::addi;
    inst.imm = -1234567;
    const auto immediate_decoded = nanosm::decode(nanosm::encode(inst));
    require(immediate_decoded.dst == 200 && immediate_decoded.src0 == 129, "RRI register mismatch");
    require(immediate_decoded.imm == -1234567, "signed 22-bit immediate mismatch");

    // A high register: the kernel's register count reaches up to it and survives the hex text.
    const auto high = compile("mov r128, 7\nhalt");
    require(high.register_count == 129, "qtxas did not derive the contiguous RF allocation");
    require(nanosm::decode(high.words.front()).dst == 128, "r128 did not survive assembly");
    require(nanosm::load_hex(nanosm::emit_hex(high)).register_count == 129, "hex lost the kernel register count");

    // The divergence forms parse, encode and print. An ssy's label may name any instruction.
    const auto kernel = compile("sread %lane, LANE_ID\nsetp.eq.u32 p3, %lane, 0\nssy J\n@!p3 bra J\nJ: sync\nhalt\n");
    const auto ssy = nanosm::decode(kernel.words.at(2));
    const auto bra = nanosm::decode(kernel.words.at(3));
    const auto sync = nanosm::decode(kernel.words.at(4));
    require(ssy.opcode == nanosm::Opcode::ssy && ssy.imm == 8 && nanosm::format_instruction(ssy, false) == "ssy +8",
        "ssy: " + nanosm::format_instruction(ssy));
    require(bra.opcode == nanosm::Opcode::bra && bra.control.predicate == 3 && bra.control.predicate_invert &&
            bra.imm == 0 && nanosm::is_divergent_branch(bra), "@!p3 bra: " + nanosm::format_instruction(bra));
    require(sync.opcode == nanosm::Opcode::sync && nanosm::format_instruction(sync, false) == "sync",
        "sync: " + nanosm::format_instruction(sync));
    require(static_cast<unsigned>(nanosm::Opcode::ssy) == 0x2e && static_cast<unsigned>(nanosm::Opcode::sync) == 0x2f,
        "opcodes");
    const auto any = compile("ssy J\nJ: mov r1, 1\nhalt\n");
    require(nanosm::decode(any.words.at(0)).opcode == nanosm::Opcode::ssy, "ssy naming a mov");
}

// The read depbar field of the six vector memory forms, beside their offset: it round-trips
// through the word, the assembly text and hex, and every other form keeps its fields. Too wide
// an offset, and a read depbar on the set depbar's counter, are refused wherever they can occur.
TEST(Basics, read_depbar_field) {
    const auto& profile = canonical_profile();
    using nanosm::Opcode;
    namespace enc = nanosm::encoding;
    for (const auto opcode : {Opcode::lds, Opcode::sts, Opcode::ldg, Opcode::stg, Opcode::ldg_v8, Opcode::stg_v8}) {
        const bool store = opcode == Opcode::sts || opcode == Opcode::stg || opcode == Opcode::stg_v8;
        const auto name = nanosm::opcode_name(opcode);
        for (const uint8_t read : {uint8_t{7}, uint8_t{3}}) {
            for (const int32_t imm : {enc::vector_memory_immediate_min, -4, 0, enc::vector_memory_immediate_max}) {
                nanosm::Instruction inst;
                inst.opcode = opcode;
                inst.dst = store ? 0 : 200;
                inst.src0 = 129;
                inst.src1 = store ? 8 : 0;
                inst.imm = imm;
                inst.control.set_depbar = 2;
                inst.control.read_depbar = read;
                const auto word = nanosm::encode(inst);
                const auto back = nanosm::decode(word);
                require(back.control.read_depbar == read && back.control.set_depbar == 2 && back.imm == imm &&
                        back.dst == inst.dst && back.src0 == 129 && back.src1 == inst.src1,
                    name + " did not round-trip (read " + std::to_string(read) + ", offset " + std::to_string(imm) + ")");
                require((word >> 19 & 7) == read, name + ": the read depbar is not bits 21..19");
                require(!nanosm::reserved_bit(word).has_value(), name + ": a defined bit taken for reserved");
                const auto text = nanosm::format_instruction(back);
                require((text.find(", read=sb3,") != std::string::npos) == (read == 3), name + " prints as " + text);
            }
        }
        nanosm::Instruction wide;
        wide.opcode = opcode;
        wide.control.set_depbar = 0;
        wide.imm = enc::vector_memory_immediate_max + 1;
        expect_error([&] { (void)nanosm::encode(wide); }, {"19-bit"}, name + " with a 20-bit offset");
    }
    // Every other form keeps its own fields: addi its wider immediate, and none has a read depbar.
    nanosm::Instruction addi;
    addi.opcode = Opcode::addi;
    addi.imm = 0x40000;
    require(nanosm::decode(nanosm::encode(addi)).imm == 0x40000, "addi lost its 22-bit immediate");
    addi.control.read_depbar = 1;
    expect_error([&] { (void)nanosm::encode(addi); }, {"no read depbar field"}, "a read depbar on addi");

    // Assembly, disassembly and hex.
    const auto kernel = nanosm::assemble_asm(hand_asm(profile, R"(
        sread r0, LANE_ID
        shli r0, r0, 2 {pred=PT, stall=2, set=-, wait=-}
        mov r5, 7
        lds r1, [r0 + 64] {pred=PT, stall=0, set=sb0, read=sb1, wait=-}
        sts [r0 - 4 + 260], r5 {pred=PT, stall=0, set=sb2, read=sb1, wait=-}
        ldg r2, [r0 + 262143] {pred=PT, stall=0, set=sb3, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2|sb3}
    )"), profile);
    const auto lds = nanosm::decode(kernel.words.at(3));
    const auto sts = nanosm::decode(kernel.words.at(4));
    const auto ldg = nanosm::decode(kernel.words.at(5));
    require(lds.control.read_depbar == 1 && sts.control.read_depbar == 1 && sts.imm == 256 &&
            ldg.control.read_depbar == 7 && ldg.imm == 262143,
        "the assembler lost a read depbar or an offset");
    std::string disassembly;
    for (const auto word : kernel.words) disassembly += nanosm::format_instruction(nanosm::decode(word)) + "\n";
    require(disassembly.find("lds r1, [r0 + 64] {pred=PT, stall=0, set=sb0, read=sb1, wait=-}") != std::string::npos,
        "disassembly: " + disassembly);
    require(nanosm::assemble_asm(hand_asm(profile, disassembly), profile).words == kernel.words,
        "the disassembly did not assemble back to the same words");
    require(nanosm::load_hex(nanosm::emit_hex(kernel)).words == kernel.words, "hex lost the read depbar");

    // The refusals: by line at qtxc and the assembler, by pc at kernel load.
    qtx_refused("mov %p, 0\nlds %x, [%p + 262144]\nhalt\n", "line 2: lds offset 262144 does not fit its signed 19-bit",
        "qtxc: an lds offset of 0x40000");
    qtx_refused("mov %p, 0\nmov %v, 1\nstg [%p - 262145], %v\nhalt\n", "line 3: stg offset -262145",
        "qtxc: a stg offset below -2^18");
    const auto assembler_refuses = [&](const std::string& line, const std::string& needle, const std::string& what) {
        expect_error([&] { (void)nanosm::assemble_asm(hand_asm(profile, "mov r0, 0\n" + line + "\nhalt\n"), profile); },
            {"line 3", needle}, what);
    };
    assembler_refuses("ldg.v8 r8, [r0 + 262144] {pred=PT, stall=0, set=sb0, wait=-}", "does not fit its signed 19-bit",
        "assembler: an ldg.v8 offset of 0x40000");
    assembler_refuses("lds r1, [r0] {pred=PT, stall=0, set=sb2, read=sb2, wait=-}", "both name sb2",
        "assembler: lds with read = set");
    assembler_refuses("add r1, r0, r0 {pred=PT, stall=0, set=-, read=sb1, wait=-}", "add has no read depbar field",
        "assembler: a read depbar on add");
    auto same = kernel;
    same.words.at(3) = (same.words.at(3) & ~(uint64_t{7} << 19)) | (uint64_t{0} << 19); // lds: read sb0 = set sb0
    expect_error([&] { nanosm::Machine machine(profile, same, launch_warps(1)); }, {"kernel pc 24", "both name sb0"},
        "kernel load: lds with read = set");
    auto six = kernel;
    six.words.at(4) |= uint64_t{7} << 19;
    six.words.at(4) &= ~(uint64_t{1} << 19); // sts: read field 6
    expect_error([&] { nanosm::Machine machine(profile, six, launch_warps(1)); }, {"kernel pc 32", "names no counter"},
        "kernel load: a read depbar field of 6");
    // The set field's 6, neither a counter nor none, is refused the same way on every form.
    assembler_refuses("lds r1, [r0] {pred=PT, stall=0, set=sb6, wait=-}", "expected sb0..sb5",
        "assembler: set=sb6");
    for (const auto pc : {uint32_t{2}, uint32_t{3}}) { // the mov (no depbar of its own) and the lds
        auto set_six = kernel;
        set_six.words.at(pc) = (set_six.words.at(pc) & ~(uint64_t{7} << enc::set_depbar_shift)) |
            (uint64_t{6} << enc::set_depbar_shift);
        expect_error([&] { nanosm::Machine machine(profile, set_six, launch_warps(1)); },
            {"kernel pc " + std::to_string(8 * pc), "set depbar field 6 names no counter"},
            "kernel load: a set depbar field of 6 at pc " + std::to_string(8 * pc));
    }
}

// Kernel load refuses an adjacent depbar raise and wait with insufficient stall for set and
// read depbars (including across a label), and accepts the minimum stall.
TEST(Basics, check_kernel_refuses_adjacent_depbar_raise_and_wait) {
    const auto& profile = canonical_profile();
    const auto check_case = [&](const std::string& body_prefix, const std::string& raiser_head,
                                const std::string& raiser_tail, const std::string& waiter,
                                const std::string& bar_name, const std::string& what) {
        const auto build_kernel = [&](uint32_t stall) {
            return nanosm::assemble_asm(hand_asm(profile, body_prefix + raiser_head + "stall=" +
                std::to_string(stall) + raiser_tail + "\n" + waiter + "\nhalt\n"), profile);
        };
        for (const uint32_t stall : {0u, 1u}) {
            const auto bad = build_kernel(stall);
            expect_error([&] { nanosm::check_kernel(bad, profile); }, {"raises " + bar_name, "stall="},
                what + " check_kernel");
            expect_error([&] { nanosm::Machine m(profile, bad, launch_warps(1)); }, {"raises " + bar_name},
                what + " machine load");
        }
        const auto good = build_kernel(nanosm::depbar_raise_to_wait);
        nanosm::check_kernel(good, profile);
    };
    check_case("umov ur0, 0 {stall=6}\n", "lds.uni r1, [ur0] {", ", set=sb0}", "nop {wait=sb0}", "sb0", "set depbar");
    check_case("mov r0, 0\nmov r1, 1 {stall=8}\n", "sts [r0], r1 {", ", set=sb0, read=sb1}", "nop {wait=sb1}", "sb1",
        "read depbar");
    check_case("umov ur0, 0 {stall=6}\n", "lds.uni r1, [ur0] {", ", set=sb2}", "TARGET: nop {wait=sb2}", "sb2",
        "across label");
}

TEST(Basics, fnv1a_64_vectors) {
    require(nanosm::fnv1a_64("") == 0xcbf29ce484222325ull, "FNV-1a empty vector mismatch");
    require(nanosm::fnv1a_64("hello") == 0xa430d84680aabd0bull, "FNV-1a hello vector mismatch");
}

TEST(Basics, mbar_word_encoding) {
    nanosm::MbarState state;
    state.phase = true;
    state.valid = true;
    state.expected = 0x1234;
    state.remaining = 0x2345;
    // The tx field is a signed count: this one is negative.
    state.tx_bytes = static_cast<int32_t>(0x89abcdefu);
    const auto word = nanosm::encode_mbar_state(state);
    require(
        word == 0x89abcdef468a48d3ull,
        "mbar word layout changed without updating its architectural encoding test");
    const auto decoded = nanosm::decode_mbar_state(word);
    require(
        decoded.phase == state.phase && decoded.valid == state.valid &&
            decoded.expected == state.expected && decoded.remaining == state.remaining &&
            decoded.tx_bytes == state.tx_bytes && decoded.tx_bytes < 0,
        "mbar word encoding did not round trip");
    state.tx_bytes = -128; // complete_tx ran 128 bytes ahead of its expect_tx
    require(nanosm::encode_mbar_state(state) >> 32 == 0xffffff80u &&
            nanosm::decode_mbar_state(nanosm::encode_mbar_state(state)).tx_bytes == -128,
        "a negative tx count did not round trip");
}

TEST(Basics, rf_capacity_determines_residency) {
    auto profile = canonical_profile();
    profile.rf_rows_per_bank = 1;
    const auto kernel = compile("mov r0, 1\nhalt", profile);
    expect_error<nanosm::SimError>([&] { nanosm::Machine machine(profile, kernel, launch_warps(2)); },
        {"RF allocation cannot fit"}, "two warps in one RF row per bank");
}

TEST(Basics, compiler_controls) {
    const auto& profile = canonical_profile();
    // From a producer's issue to the issue of the instruction that reads its result.
    const auto distance = [&](const nanosm::Instruction& producer) {
        return nanosm::issue_to_visible(producer, profile) - nanosm::issue_register_stages;
    };

    // Two loads, their reader, a store and a halt: the depbars each sets, names and waits for.
    const auto program = qtx_program(R"(
        mov  r0, 0
        lds  r1, [r0]
        lds  r2, [r0 + 64]
        fadd r4, r1, r2
        sts  [r0 + 128], r4
        halt
    )", profile);
    require(program.instructions[0].control.stall == distance(program.instructions[0]),
        "mov did not cover the lds right after it");
    require(program.instructions[1].control.set_depbar == 0, "first load did not allocate sb0");
    require(program.instructions[1].control.read_depbar == 1, "first load did not name the read depbar sb1");
    require(program.instructions[2].control.set_depbar == 2, "second load did not allocate sb2");
    require(program.instructions[2].control.read_depbar == 1, "second load did not share the read depbar");
    require(program.instructions[3].control.wait_mask == 0b000101, "fadd did not wait for both loads");
    require(program.instructions[3].control.stall == distance(program.instructions[3]),
        "fadd did not cover its one-away consumer");
    require(program.instructions[4].control.set_depbar == 0, "store did not reuse a released depbar");
    require(program.instructions[4].control.read_depbar == 1, "store did not share the read depbar");
    require(program.instructions[5].control.wait_mask == 0b000011, "halt did not wait for the store and the reads");

    // Seven loads: with every depbar live, a load that needs one waits for the oldest and takes it.
    const auto seven = qtx_program(R"(
        mov r0, 0
        lds r1, [r0]
        lds r2, [r0+4]
        lds r3, [r0+8]
        lds r4, [r0+12]
        lds r5, [r0+16]
        lds r6, [r0+20]
        lds r7, [r0+24]
        halt
    )", profile);
    const std::array<uint8_t, 5> first_five = {0, 2, 3, 4, 5};
    for (unsigned load = 0; load < 5; ++load) {
        const auto& control = seven.instructions[1 + load].control;
        require(control.set_depbar == first_five[load] && control.read_depbar == 1,
            "the first five loads take sb0, sb2..sb5 and the read depbar sb1");
        require(control.wait_mask == 0, "the first five loads wait for nothing");
    }
    require(seven.instructions[6].control.wait_mask == 0b000001, "the sixth load did not wait for the oldest depbar");
    require(seven.instructions[6].control.set_depbar == 0 && seven.instructions[6].control.read_depbar == 1,
        "the sixth load did not reuse the oldest depbar");
    require(seven.instructions[7].control.wait_mask == 0b000110 && seven.instructions[7].control.set_depbar == 1 &&
            seven.instructions[7].control.read_depbar == 2,
        "the seventh load did not take the two oldest depbars");
    require(seven.instructions[8].control.wait_mask == 0b111111, "halt did not wait for every live depbar");

    // A result read three instructions later: the stall left over sits just before the reader.
    const auto spaced = qtx_program(R"(
        mov  r0, 1
        fadd r1, r0, r0
        mov  r2, 5
        mov  r3, 6
        add  r4, r1, r2
        halt
    )", profile);
    require(spaced.instructions[0].control.stall == distance(spaced.instructions[0]),
        "mov did not cover the fadd right after it");
    require(spaced.instructions[1].control.stall == 0, "fadd stalled its own latency");
    require(spaced.instructions[2].control.stall == 0, "independent mov stalled");
    require(spaced.instructions[3].control.stall == distance(spaced.instructions[1]) - 2, "pre-consumer stall wrong");
    auto launch = launch_warps(1);
    image_bytes(launch.test_shmem, 4);
    nanosm::Machine machine(profile, nanosm::assemble_asm(nanosm::emit_asm(spaced), profile), std::move(launch));
    machine.run();
}

// An ex2 before a loop whose body reads it: qtxc and the hand assembler's stall pass put its
// stall before the loop's head and none on the head, and both kernels run clean under the
// sanitizer.
TEST(Basics, loop_head_pays_the_entry_once) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
            umov ur1, 0
            ex2 r2, r1
        LOOP:
        @p3 bra.uni SKIP
            fadd r3, r2, r2
        SKIP:
            uaddi ur1, ur1, 1
            usetp.lt.u32 p2, ur1, 4
        @p2 bra.uni LOOP
            halt
    )";
    const auto qtx = qtx_program(source, profile);
    // fadd runs branch_not_taken_interval cycles after the head's branch.
    const auto ex2_dist = nanosm::issue_to_visible(qtx.instructions[1], profile) - nanosm::issue_register_stages;
    require_eq(qtx.instructions[1].control.stall, static_cast<uint8_t>(ex2_dist - nanosm::branch_not_taken_interval),
        "qtxc did not pay the ex2 before the loop head");
    require(qtx.instructions[2].control.stall == 0, "qtxc's branch at the loop head still carries the ex2");
    const auto hand = hand_assemble(hand_asm(profile, R"(
            umov ur1, 0
            ex2 r2, r1
        loop: bra.uni skip {pred=p3, stall=0, set=-, wait=-}
            fadd r3, r2, r2
        skip: uaddi ur1, ur1, 1
            usetp.lt.u32 p2, ur1, 4
            bra.uni loop {pred=p2, stall=0, set=-, wait=-}
            halt
    )"), profile);
    require(nanosm::decode(hand.words[1]).control.stall == ex2_dist - 1 &&
            nanosm::decode(hand.words[2]).control.stall == 0,
        "the hand assembler's stall scheduling does not pay the ex2 before the loop head");
    for (const auto& kernel : {compile(source, profile), hand}) {
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        require(machine.read_reg(0, 0, 3) == 0x40000000u, "the loop did not compute ex2(0) + ex2(0) = 2");
    }
}

TEST(Basics, counted_loop_and_label_relocation) {
    const auto program = qtx_program(R"(
        mov r0, 0
        mov r1, 4
    loop:
        addi r0, r0, 1
        setp.lt.u32 p0, r0, r1
        @p0 bra.uni loop
        halt
    )", canonical_profile());
    require(program.instructions[4].imm == -24, "backedge relocation is not relative to the next PC");
    require(program.instructions[4].control.predicate == 0, "branch lost its qtx predicate");
    const auto assembly = nanosm::emit_asm(program);
    require(assembly.find("loop:") != std::string::npos, "scheduled assembly lost its label");

    nanosm::Machine machine(canonical_profile(), nanosm::assemble_asm(assembly, canonical_profile()), launch_warps(1));
    machine.run();
    require_lanes(machine, 0, 4, "the counted loop's trip count");
}

// A bra.uni whose predicate differs across lanes is the sanitizer's PANIC. With the sanitizer
// compiled out, every lane follows lane 0, which takes the branch here.
TEST(Basics, nonuniform_bra_uni_panics) {
    nanosm::Machine machine(canonical_profile(), compile(
        "sread r0, LANE_ID\nsetp.lt.u32 p0, r0, 8\n@p0 bra.uni taken\nmov r5, 1\nhalt\ntaken:\nmov r5, 2\nhalt\n"),
        launch_warps(1));
#if NANOSM_SANITIZER
    expect_panic(machine, {"bra.uni predicate is not warp-uniform"}, "a non-uniform bra.uni predicate");
#else
    machine.run();
    require_lanes(machine, 5, 2, "bra.uni (lane 0 takes it)");
#endif
}

// What qtxc makes a branch wait for: a bra waits for no load in flight and carries no stall for
// a fixed-latency result nothing reads, and the halt behind it waits for the load. A sync the
// kernel wrote waits for both.
TEST(Basics, branch_boundary_drains_async_work) {
    const auto& profile = canonical_profile();
    const auto program = qtx_program(R"(
        mov r0, 0
        ldg r1, [r0]
        bra done
    done:
        halt
    )", profile);
    require(program.instructions[2].control.wait_mask == 0,
        "branch waited on a load it does not read");
    require(program.instructions[3].control.wait_mask == 0b000011,
        "halt did not drain the load depbar and read depbar carried across bra");

    const auto fixed = qtx_program(R"(
        mov r0, 1
        fadd r1, r0, r0
        bra done
    done:
        halt
    )", profile);
    require(fixed.instructions[2].control.stall == 0,
        "branch stalled for a live fadd that nothing reads");

    const auto synced = qtx_program(R"(
        mov r0, 0
        ssy done
        ldg r1, [r0]
        fadd r2, r0, r0
        sync
    done:
        halt
    )", profile);
    require(synced.instructions[4].control.wait_mask == 0b000011,
        "sync did not drain its live load depbar and read depbar");
    require(synced.instructions[4].control.stall ==
            nanosm::issue_to_visible(synced.instructions[3], profile) - nanosm::issue_register_stages - 1,
        "sync did not drain a live fadd writeback");
}

// qtx's wait is a nop that waits for every live depbar. Here a load's: the load's register is
// read right after the wait with no second wait, and a fixed-latency result still in flight
// (the fadd) puts no stall on the nop.
TEST(Basics, wait_on_a_load) {
    const auto& profile = canonical_profile();
    const std::string load_source = R"(
        mov r0, 0
        ldg r1, [r0]
        fadd r2, r0, r0
        wait
        add r3, r1, r1
        halt
    )";
    const auto loads = qtx_program(load_source, profile);
    const auto& load = loads.instructions.at(1);
    const auto& load_wait = loads.instructions.at(3);
    require(load_wait.text == "nop", "wait was not emitted as a nop");
    require(nanosm::emit_asm(loads).find("        nop {pred=PT, stall=0, set=-, wait=sb") != std::string::npos,
        "the scheduled asm does not show the nop");
    require(load.control.read_depbar < 6 && load_wait.opcode == nanosm::Opcode::nop &&
            load_wait.control.wait_mask == ((1u << load.control.set_depbar) | (1u << load.control.read_depbar)),
        "wait does not wait for the load's depbar and its read depbar");
    require(loads.instructions.at(4).control.wait_mask == 0, "the use after wait waited again");
    require(load_wait.control.stall == 0, "wait's nop carries a stall for the fadd");
    auto load_launch = launch_warps(1);
    write_u32(image_bytes(load_launch.gmem_image, 64), 0, 21);
    nanosm::Machine load_machine(profile, compile(load_source, profile), std::move(load_launch));
    load_machine.run(20000);
    require_lanes(load_machine, 3, 42, "the sum after the wait");
}

// nop in hand assembly: it carries a wait and a stall and nothing else, its word round-trips,
// and a load's register is read after the nop's wait for it. qtx's wait and assembly's nop are
// each refused on the other side.
TEST(Basics, nop_in_hand_assembly) {
    const auto& profile = canonical_profile();
    const auto kernel = nanosm::assemble_asm(hand_asm(profile, R"(
        mov r0, 0
        ldg r1, [r0] {pred=PT, stall=0, set=sb2, wait=-}
        nop {pred=PT, stall=3, set=-, wait=sb2}
        add r3, r1, r1
        halt
    )"), profile);
    const auto nop = nanosm::decode(kernel.words.at(2));
    require(nop.opcode == nanosm::Opcode::nop && static_cast<uint8_t>(nop.opcode) == 0xfe, "nop is not opcode 0xfe");
    require(nanosm::format_instruction(nop) == "nop {pred=PT, stall=3, set=-, wait=sb2}",
        "nop formats as '" + nanosm::format_instruction(nop) + "'");
    require(nanosm::encode(nop) == kernel.words.at(2), "nop encode / decode");
    require(nanosm::load_hex(nanosm::emit_hex(kernel)).words == kernel.words, "nop hex round trip");

    auto launch = launch_warps(1);
    write_u32(image_bytes(launch.gmem_image, 64), 0, 5);
    nanosm::Machine machine(profile, nanosm::schedule_fixed_stalls(kernel, profile), std::move(launch));
    machine.run(20000);
    require(machine.read_reg(0, 0, 3) == 10, "wrong sum after the nop's wait");

    expect_error([&] { (void)nanosm::assemble_asm(hand_asm(profile, "nop r1\nhalt"), profile); },
        {"expected 0 operands"}, "nop with an operand");
    expect_error(
        [&] { (void)nanosm::assemble_asm(hand_asm(profile, "nop {pred=PT, stall=0, set=sb0, wait=-}\nhalt"), profile); },
        {"cannot set a depbar"}, "nop setting a depbar");
    expect_error([&] { (void)nanosm::assemble_asm(hand_asm(profile, "wait\nhalt"), profile); }, {"nop {wait="},
        "wait in assembly");
    expect_error([&] { (void)qtx_program("nop\nhalt\n", profile); }, {"qtx has no nop"}, "nop in qtx");
}

// fence.g's refusals: an operand and a mask, as on `wait`, the message naming fence.g as
// written. And in hand assembly, where one writes the nop.
TEST(Basics, fence_g_refusals) {
    const auto& profile = canonical_profile();
    expect_error([&] { (void)qtx_program("mov r1, 0\nfence.g r1\nhalt\n", profile); },
        {"line 2: expected 0 operands, got 1"}, "fence.g with an operand");
    const auto masked = error_of([&] { (void)qtx_program("setp.eq.u32 p0, r0, 0\n@p0 fence.g\nhalt\n", profile); },
        "fence.g with a mask");
    require_mentions(masked, {"line 2: fence.g cannot be masked (@p)"}, "fence.g with a mask");
    require(masked.find("nop") == std::string::npos, "the refusal names qtxc's nop: " + masked);
    expect_error([&] { (void)nanosm::assemble_asm(hand_asm(profile, "fence.g\nhalt"), profile); },
        {"line 2: fence.g is qtx", "nop {wait="}, "fence.g in assembly");
}

// An arrival's .release / .relaxed are qtx's: hand assembly, which writes the plain arrival and
// its wait, refuses them. In qtx another suffix, the two in the wrong order, and a mask on a
// suffixed arrival are refused as written.
TEST(Basics, arrival_suffix_refusals) {
    const auto& profile = canonical_profile();
    for (const std::string arrival : {"mbar.arrive.release [ur0]", "mbar.arrive.relaxed [ur0]",
             "mbar.arrive.expect_tx.release [ur0], 64", "mbar.arrive.expect_tx.relaxed [ur0], 64"}) {
        const auto op = arrival.substr(0, arrival.find(' '));
        const auto bare = op.substr(0, op.rfind('.'));
        expect_error([&] { (void)nanosm::assemble_asm(hand_asm(profile, "umov ur0, 64\n" + arrival + "\nhalt"), profile); },
            {"line 3: " + op + " is qtx", "assembly writes " + bare + " ", "{wait="}, arrival + " in assembly");
        (void)qtx_program("umov ur0, 64\nmbar.init [ur0], 1\n" + arrival + "\nhalt\n", profile);
    }
    for (const std::string arrival : {"mbar.arrive.acquire [ur0]", "mbar.arrive.relaxed.expect_tx [ur0], 64",
             "mbar.arrive.expect_tx.release.relaxed [ur0], 64", "mbar.arrive. [ur0]"}) {
        const auto op = arrival.substr(0, arrival.find(' '));
        expect_error([&] { (void)qtx_program("umov ur0, 64\n" + arrival + "\nhalt\n", profile); },
            {"line 2: unknown opcode '" + op + "'", "bare, .release or .relaxed"}, arrival + " in qtx");
    }
    const auto masked = error_of([&] {
        (void)qtx_program("umov ur0, 64\nsetp.eq.u32 p0, r0, 0\n@p0 mbar.arrive.relaxed [ur0]\nhalt\n", profile);
    }, "a masked relaxed arrival");
    require_mentions(masked, {"line 3: mbar.arrive.relaxed cannot be masked (@p)"}, "a masked relaxed arrival");
}

// A mask on wait or on any suffixed arrival is refused by the name as written, with its line.
TEST(Basics, masked_qtx_spellings_refused_as_written) {
    const auto& profile = canonical_profile();
    for (const std::string op : {"wait", "mbar.arrive.release [ur0]", "mbar.arrive.relaxed [ur0]",
             "mbar.arrive.expect_tx.release [ur0], 64", "mbar.arrive.expect_tx.relaxed [ur0], 64"}) {
        const auto name = op.substr(0, op.find(' '));
        expect_error([&] { (void)qtx_program("umov ur0, 64\nsetp.eq.u32 p0, r0, 0\n@!p0 " + op + "\nhalt\n", profile); },
            {"line 3: " + name + " cannot be masked (@p): only per-lane instructions can ("}, op);
    }
}

TEST(Basics, mbar_try_wait_sleeps_and_engine_completion_wakes) {
    auto launch = launch_warps(1);
    image_bytes(launch.test_shmem, 128);
    nanosm::Machine machine(canonical_profile(), compile(R"(
        umov ur0, 64
        mbar.init [ur0], 1
        mbar.arrive.expect_tx [ur0], 8
    wait:
        mbar.try_wait p0, [ur0], 0
        @!p0 bra.uni wait
        mov r1, 9
        halt
    )"), std::move(launch), {.timeline = true});

    // The cycle limit is a bound only: the warp parks once its init, arrive and probe are through.
    while (machine.trace().summary().mbar_sleeps == 0 && machine.cycle() < 200) machine.tick();
    require(machine.trace().summary().mbar_sleeps == 1, "mbar.try_wait never parked the warp");
    machine.complete_mbar_tx(64, 8, 0);
    machine.run();

    const auto state = machine.read_mbar_state(64);
    require(state.valid, "mbar lost its valid bit");
    require(state.phase, "complete_tx did not flip the mbar phase");
    require(state.expected == 1 && state.remaining == 1, "mbar did not reload its arrival count");
    require(state.tx_bytes == 0, "complete_tx did not consume transaction bytes");
    require(machine.read_reg(0, 0, 1) == 9, "woken warp did not resume after mbar.try_wait");
    const auto& summary = machine.trace().summary();
    require(summary.mbar_rmw_requests == 3, "wrong number of mbar RMW requests");
    require(summary.mbar_phase_changes == 1, "phase transition was not traced");
    require(summary.mbar_wakes == 1, "phase broadcast did not wake the warp");
    require(summary.mbar_timeouts == 0, "exact wake incorrectly timed out");
    const auto services = events_named(machine, "mbar RMW");
    require(services.size() == 3, "trace did not contain every mbar RMW service interval");
    for (const auto& event : services) {
        require(event.duration_cycles == rmw_busy_cycles(), "an mbar RMW's service did not last the engine's busy cycles");
    }
}

// Probes of a barrier with one arrival pending: a test_wait or try_wait for a phase that has
// completed answers true at once in every lane, a try_wait on a phase that never completes times
// out false, two warps time out in their own wait slots, and a try_wait with no slot is a PANIC.
TEST(Basics, mbar_try_wait_immediate_success) {
    struct Row {
        std::string name;
        bool phase;
        uint32_t warps;
        uint32_t timeout;    // 0: the canonical profile's
        std::string probe;
        bool answer;
        int64_t probes, immediate, sleeps, timeouts, wakes; // the trace summary's counts; -1: not checked
    };
    const std::vector<Row> rows = {
        {"test_wait on a completed phase", true, 1, 0, "mbar.test_wait p0, [ur0], 0", true, -1, -1, -1, -1, -1},
        {"try_wait on a completed phase", true, 1, 0, "umov ur2, 0\nmbar.try_wait p0, [ur0], ur2", true, 1, 1, 0,
            -1, -1},
        {"try_wait timing out", false, 1, 3, "mbar.try_wait p0, [ur0], 0", false, -1, -1, -1, 1, 0},
        {"two warps, two wait slots", false, 2, 4, "mbar.try_wait p0, [ur0], 0", false, 2, -1, -1, 2, -1},
    };
    {
        auto profile = canonical_profile();
        profile.mbar_wait_slots = 1;
        auto launch = launch_warps(2);
        write_mbar(image_bytes(launch.test_shmem, 128), 64, mbar_state(1, 1, 0, false));
        nanosm::Machine machine(profile, compile("umov ur0, 64\nmbar.try_wait p0, [ur0], 0\nhalt\n", profile),
            std::move(launch));
        expect_panic(machine, {"mbar.try_wait by warp 1", "sync.mbar_wait_slots"}, "a try_wait past the last slot");
    }
    for (const auto& row : rows) {
        auto profile = canonical_profile();
        if (row.timeout != 0) profile.mbar_try_wait_timeout_cycles = row.timeout;
        auto launch = launch_warps(row.warps);
        write_mbar(image_bytes(launch.test_shmem, 128), 64, mbar_state(1, 1, 0, row.phase));
        nanosm::Machine machine(profile, compile("umov ur0, 64\n" + row.probe +
            "\n@p0 bra.uni complete\nmov r1, 1\nhalt\ncomplete:\nmov r1, 2\nhalt\n", profile), std::move(launch));
        machine.run();
        for (uint32_t warp = 0; warp < row.warps; ++warp) {
            require_lanes(machine, 1, row.answer ? 2u : 1u,
                row.name + ": warp " + std::to_string(warp) + " seeing " + (row.answer ? "true" : "false"), warp);
        }
        const auto& summary = machine.trace().summary();
        const auto pin = [&](int64_t want, uint64_t got, const std::string& what) {
            if (want >= 0) require_eq(got, static_cast<uint64_t>(want), row.name + ": " + what);
        };
        pin(row.probes, summary.mbar_initial_probes, "initial probes");
        pin(row.immediate, summary.mbar_immediate_successes, "immediate successes");
        pin(row.sleeps, summary.mbar_sleeps, "sleeps");
        pin(row.timeouts, summary.mbar_timeouts, "timeouts");
        pin(row.wakes, summary.mbar_wakes, "exact wakes");
    }
}

// A phase flip that lands in the cycle of a try_wait's deadline wins: the probe answers true, an
// exact wake and not a timeout. The profile's timeout is set so that the deadline falls there.
TEST(Basics, mbar_phase_flip_wins_on_try_wait_deadline) {
    auto profile = canonical_profile();
    profile.mbar_try_wait_timeout_cycles = 2 * profile.shmem_port_a_depth + profile.shmem_read_latency_cycles +
        profile.shmem_rmw_compute_cycles + 1;
    auto launch = launch_warps(1);
    write_mbar(image_bytes(launch.test_shmem, 128), 64, mbar_state(1, 0, 8));
    nanosm::Machine machine(profile, compile(R"(
        umov ur0, 64
        mbar.try_wait p0, [ur0], 0
        @p0 bra.uni complete
        mov r1, 1
        halt
    complete:
        mov r1, 2
        halt
    )", profile), std::move(launch));

    while (machine.trace().summary().mbar_sleeps == 0 && machine.cycle() < 32) machine.tick();
    require(machine.trace().summary().mbar_sleeps == 1, "deadline test never parked");
    machine.complete_mbar_tx(64, 8, 0);
    machine.run();
    require(machine.read_reg(0, 0, 1) == 2, "phase flip on deadline did not return true");
    require(machine.trace().summary().mbar_wakes == 1, "deadline phase flip was not an exact wake");
    require(machine.trace().summary().mbar_timeouts == 0, "deadline phase flip lost to timeout");
}

TEST(Basics, mbar_arrival_underflow_panics) {
    auto launch = launch_warps(1);
    image_bytes(launch.test_shmem, 128);
    nanosm::Machine machine(canonical_profile(), compile(R"(
        umov ur0, 64
        mbar.init [ur0], 1
        mbar.arrive.expect_tx [ur0], 8
        mbar.arrive [ur0]
        halt
    )"), std::move(launch));
    expect_panic(machine, {"arrival count underflow"}, "mbar arrival underflow");
}

TEST(Basics, launch_arguments_reach_the_kernel) {
    const auto& profile = canonical_profile();
    const auto kernel = compile(argument_kernel);
    // Where the block starts and each section's offset in it, in declaration order.
    const uint32_t start = (profile.shmem_bytes - 152) / 64 * 64;
    const std::vector<uint32_t> offsets{0, 8, 12, 64, 128, 136, 144};
    require(kernel.warps == 1 && kernel.sections.size() == offsets.size(), "the kernel lost a section");
    for (std::size_t index = 0; index < offsets.size(); ++index) {
        require(kernel.sections[index].address == start + offsets[index],
            "section " + kernel.sections[index].name + " is not where the block rule puts it");
    }
    // One launch flag each for OUT, N and X, the last for everything after them.
    require(kernel.flags.size() == 4 && kernel.flags[0].bar == 5 && kernel.flags[0].bytes == 8 &&
            kernel.flags[1].bar == 4 && kernel.flags[1].bytes == 12 && kernel.flags[2].bar == 3 &&
            kernel.flags[2].bytes == 16 && kernel.flags[3].bar == 2 && kernel.flags[3].bytes == 152,
        "the launch flags are not the first policy's");
    require(nanosm::emit_hex(nanosm::load_hex(nanosm::emit_hex(kernel))) == nanosm::emit_hex(kernel) &&
            nanosm::load_hex(nanosm::emit_hex(kernel)).sections.size() == 7 &&
            nanosm::load_hex(nanosm::emit_hex(kernel)).flags.size() == 4,
        "the hex text lost what the kernel declares");

    nanosm::LaunchImage input{kernel, argument_launch()};
    const auto serialized = nanosm::emit_launch_image(input);
    auto loaded = nanosm::load_launch_image(serialized);
    require(nanosm::emit_launch_image(loaded) == serialized, "a launch image with arguments does not round-trip");
    nanosm::Machine machine(profile, std::move(loaded.kernel), std::move(loaded.launch));
    // At the first cycle the block is in global memory only, by default at its top.
    require(machine.read_shmem_u32(start + 8) == 0 && machine.read_shmem_u32(start + 136) == 0,
        "launch bytes were in shared memory before the first cycle");
    const uint32_t global = (static_cast<uint32_t>(profile.gmem_bytes) - 152) / profile.gmem_sector_bytes *
        profile.gmem_sector_bytes;
    require(machine.read_gmem_u32(global + 8) == 41, "the host did not write the block into global memory");
    machine.run();
    require_lanes(gmem_lanes(machine, 4096), 41, "the u32 argument as the kernel saw it");
    require_lanes(gmem_lanes(machine, 4160), nanosm::float_bits(2.5f), "the f32 argument as the kernel saw it");
    require_lanes(gmem_lanes(machine, 4224), nanosm::float_bits(1.5f), "the kernel's .data as it saw it");
    require_lanes(gmem_lanes(machine, 4288), 7, "a .data word named by an .equ");
    require(machine.read_shmem_u32(start + 140) == 0xff800000u && machine.read_shmem_u32(start + 148) == 9,
        ".data words are not where the block puts them");
    const auto barrier = nanosm::decode_mbar_state(machine.read_shmem_u32(start + 128) |
        (static_cast<uint64_t>(machine.read_shmem_u32(start + 132)) << 32));
    require(barrier.valid && !barrier.phase && barrier.expected == 3 && barrier.remaining == 3,
        "the kernel's .mbar did not start in phase 0 expecting 3");
    // The copy pays global memory's latency, and the flags clear as the block's sectors land.
    const auto& summary = machine.trace().summary();
    const uint64_t latency = uint64_t{profile.gmem_latency_dram_ticks} * profile.core_clock_hz / profile.dram_clock_hz;
    require(summary.launch_block_bytes == 152 && summary.launch_flags.size() == 4, "the launch copy was not traced");
    require(summary.launch_flags[0].cycle > latency, "the first launch flag cleared before global memory could answer");
    require(summary.launch_flags[0].cycle == summary.launch_flags[2].cycle &&
            summary.launch_flags[3].cycle > summary.launch_flags[0].cycle,
        "the flags did not clear with their sectors");
    require(machine.cycle() > summary.launch_flags[3].cycle, "the kernel ended before its launch block landed");

    // A profile must reserve at least one launch flag.
    auto untimed = profile;
    untimed.core_launch_flags = 0;
    expect_error<nanosm::ProfileError>([&] { nanosm::validate_device_profile(untimed); },
        {"launch_flags must be in 1..6"}, "a profile with no launch flags");

    // The block's order and flags survive scheduled assembly, the hex text and a saved image.
    const auto same_block = [&](const nanosm::Kernel& other, const std::string& what) {
        require(other.sections.size() == kernel.sections.size() && other.flags.size() == kernel.flags.size(),
            what + " lost sections or flags");
        for (std::size_t index = 0; index < kernel.sections.size(); ++index) {
            require(other.sections[index].name == kernel.sections[index].name &&
                    other.sections[index].address == kernel.sections[index].address,
                what + " changed the order of the launch block at " + kernel.sections[index].name);
        }
        for (std::size_t index = 0; index < kernel.flags.size(); ++index) {
            require(other.flags[index].bar == kernel.flags[index].bar &&
                    other.flags[index].bytes == kernel.flags[index].bytes, what + " changed a launch flag");
        }
    };
    same_block(nanosm::assemble_asm(nanosm::emit_asm(qtx_program(argument_kernel, profile)), profile),
        "scheduled assembly");
    same_block(nanosm::load_hex(nanosm::emit_hex(kernel)), "the hex text");
    same_block(nanosm::load_launch_image(serialized).kernel, "a saved image");
}

TEST(Basics, launch_refusals) {
    const auto refused = [](const std::function<void()>& attempt, const std::string& needle) {
        expect_error(attempt, {needle}, "a refusal with '" + needle + "'");
    };
    const auto launch_with = [](const char* source, uint32_t warps, std::vector<nanosm::LaunchArgument> args) {
        return [=] {
            auto launch = launch_warps(warps);
            launch.args = args;
            nanosm::Machine machine(canonical_profile(), compile(source), std::move(launch));
        };
    };
    const char* const two = ".param ptr P\n.param u32 N\nhalt\n";
    refused(launch_with(two, 1, {{"N", uint64_t{2}}}), "'P' (ptr) is missing");
    refused(launch_with(two, 1, {{"P", uint64_t{0}}, {"N", uint64_t{2}}, {"Z", uint64_t{3}}}),
        "'Z' names no parameter of the kernel (its signature: ptr P, u32 N)");
    refused(launch_with(two, 1, {{"P", 1.5}, {"N", uint64_t{2}}}), "'P' (ptr) must be an unsigned integer");
    refused(launch_with(two, 1, {{"P", uint64_t{1} << 32}, {"N", uint64_t{2}}}), "does not fit 32 bits");
    refused(launch_with(two, 1, {{"P", uint64_t{0}}, {"N", uint64_t{1} << 32}}), "'N' (u32) must be");
    refused(launch_with(".param desc D\nhalt\n", 1, {{"D", std::vector<uint8_t>(8, 0)}}), "64 bytes");
    refused(launch_with(".warps 2\nhalt\n", 1, {}), "the kernel is written for 2");
    refused(launch_with("halt\n", 0, {}), "gives no warp count");
    // The launch block's global address may not lie over the launch's own global bytes.
    refused([] {
        auto launch = launch_warps(1);
        launch.args = {{"P", uint64_t{0}}, {"N", uint64_t{2}}};
        launch.block_address = 64;
        launch.gmem_image.push_back({64, {1, 2, 3, 4}});
        nanosm::Machine machine(canonical_profile(), compile(".param ptr P\n.param u32 N\nhalt\n"), std::move(launch));
    }, "overlaps the launch's own global memory");
    // What the kernel declares: named sections, each name once.
    refused([] { compile(".mbar 4, expect 1\nhalt\n"); }, "bad mbar name '4'");
    refused([] { compile(".equ B, 64\n.mbar B, expect 1\nhalt\n"); }, "duplicate constant 'B'");
    refused([] { compile(".param ptr A\n.param u32 A\nhalt\n"); }, "duplicate symbol 'A'");
    refused([] { compile(".param u64 A\nhalt\n"); }, "unknown parameter type 'u64'");
    refused([] { compile(".param ptr A\n.flag sb5, 8\nhalt\n"); }, "qtx has no .flag line");
    refused([] { compile(".warps 17\nhalt\n"); }, "warp slots");
    // Hand assembly states its own launch flags, and they must cover the block.
    refused([] { assemble(".param ptr A\nhalt\n"); }, "do not cover its launch block");
    refused([] { assemble(".param ptr A\n.param ptr B\n.flag sb5, 8\nhalt\n"); }, "do not cover its launch block");
    refused([] { assemble(".param ptr A\n.flag sb5, 8\n.flag sb5, 8\nhalt\n"); }, "given twice");
    // A profile with no TMA cannot make the copy.
    refused([] {
        auto profile = canonical_profile();
        profile.tma_queue_commands = 0;
        profile.tma_sector_credits = 0;
        nanosm::validate_device_profile(profile);
        nanosm::compile_and_assemble(".param ptr A\nhalt\n", profile);
    }, "no TMA to copy");

    // The launch formats carry the mbars a test initialized in its shmem image (Launch::mbars).
    nanosm::LaunchImage input;
    input.kernel = compile("halt");
    input.launch = launch_warps(1);
    input.launch.test_shmem.push_back({4160, std::vector<uint8_t>(8, 0)});
    require(nanosm::emit_launch_image(input).find("mbars") == std::string::npos,
        "a launch with no declared mbar emitted an mbars field");
    input.launch.mbars = {4160, 4168};
    const auto declared = nanosm::emit_launch_image(input);
    const auto state_text = nanosm::emit_launch_state(input.launch);
    require(nanosm::load_launch_image(declared).launch.mbars == input.launch.mbars &&
            nanosm::load_launch_state(state_text).mbars == input.launch.mbars,
        "the launch formats lost the declared mbars");
    for (const uint32_t bad : {4161u, 65536u}) {
        refused([&] {
            auto launch = input.launch;
            launch.mbars = {bad};
            nanosm::Machine machine(canonical_profile(), input.kernel, std::move(launch));
        }, "launch declares an mbar at " + std::to_string(bad));
    }
    // A number that is not what its field holds is refused before it is narrowed.
    const auto reload = [](bool image, const std::string& text) {
        return [=] {
            if (image) {
                (void)nanosm::emit_launch_image(nanosm::load_launch_image(text));
            } else {
                (void)nanosm::emit_launch_state(nanosm::load_launch_state(text));
            }
        };
    };
    for (const auto& bad : {nlohmann::json(4294967296ull), nlohmann::json(4160.9), nlohmann::json(-8),
             nlohmann::json("64")}) {
        for (const bool image : {false, true}) {
            auto document = nlohmann::json::parse(image ? declared : state_text);
            document["mbars"] = {4160, bad};
            refused(reload(image, document.dump()), "launch: mbars[1] is not a shmem address");
        }
    }
    for (const auto& bad : {nlohmann::json(4294967297ull), nlohmann::json(1.5), nlohmann::json(-1)}) {
        for (const bool image : {false, true}) {
            auto document = nlohmann::json::parse(image ? declared : state_text);
            document["active_warps"] = bad;
            refused(reload(image, document.dump()), std::string(image ? "launch image" : "launch state") +
                ": active warp count is not an unsigned 32-bit integer");
        }
    }
    for (const auto& bad : {nlohmann::json(1.5), nlohmann::json(-1)}) {
        auto document = nlohmann::json::parse(declared);
        document["kernel"]["register_count"] = bad;
        refused(reload(true, document.dump()), "launch image: kernel.register_count is not an unsigned 32-bit integer");
        document = nlohmann::json::parse(declared);
        document["test_shmem"][0]["address"] = bad;
        refused(reload(true, document.dump()), "launch image: test_shmem[0].address is not an unsigned integer");
    }
    // A segment's bytes are hex.
    nanosm::LaunchImage segment;
    segment.kernel = compile("halt");
    segment.launch = launch_warps(1);
    segment.launch.test_shmem.push_back({0, {0xab}});
    auto serialized = nanosm::emit_launch_image(segment);
    const auto byte = serialized.find("ab", serialized.find("\"bytes\": \"ab\""));
    require(byte != std::string::npos, "launch test could not find its byte payload");
    serialized[byte] = 'z';
    refused([&] { (void)nanosm::load_launch_image(serialized); }, "non-hex");
}

// umov of a constant takes any 32-bit word, a float literal as its bits: it survives the
// encoding, scheduled assembly and the hex text, and an immediate that does not fit is refused.
TEST(Basics, umov_takes_a_32_bit_word) {
    const auto& profile = canonical_profile();
    const char* const source =
        "umov ur1, 0.180336878\numov ur2, -inf\numov ur3, 0xdeadbeef\numov ur4, -1\numov ur5, 4294967295\n"
        "umov ur31, 1e-3\numov ur6, 70000\numov ur7, 2147483648\nur2r r1, ur1\nhalt\n";
    const std::vector<std::pair<uint32_t, uint32_t>> expected{
        {1, nanosm::float_bits(0.180336878f)}, {2, 0xff800000u}, {3, 0xdeadbeefu}, {4, 0xffffffffu},
        {5, 0xffffffffu}, {31, nanosm::float_bits(1e-3f)}, {6, 70000u}, {7, 0x80000000u}};
    const auto check = [&](const nanosm::Kernel& kernel, const std::string& what) {
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        for (const auto& [reg, value] : expected) {
            require(machine.read_ureg(0, reg) == value, what + ": umov did not write its 32-bit word to ur" +
                std::to_string(reg));
        }
        require(machine.read_reg(0, 9, 1) == nanosm::float_bits(0.180336878f), what + ": ur2r lost the constant");
    };
    const auto kernel = compile(source);
    check(kernel, "qtx");
    const auto scheduled = nanosm::emit_asm(qtx_program(source, profile));
    check(nanosm::assemble_asm(scheduled, profile), "scheduled assembly");
    check(nanosm::load_hex(nanosm::emit_hex(kernel)), "the hex text");
    // A large word prints as its 32 bits in hex, a small one as a number.
    nanosm::Instruction inst;
    inst.opcode = nanosm::Opcode::umovi;
    inst.dst = 63;
    inst.imm = static_cast<int32_t>(0xff800000u);
    const auto decoded = nanosm::decode(nanosm::encode(inst));
    require(decoded.dst == 63 && static_cast<uint32_t>(decoded.imm) == 0xff800000u,
        "umov's dst[6] imm[32] payload does not round-trip");
    require(nanosm::format_instruction(decoded, false) == "umov ur63, 0xff800000",
        "a large umov word is not printed as hex: " + nanosm::format_instruction(decoded, false));
    inst.imm = -4;
    require(nanosm::format_instruction(nanosm::decode(nanosm::encode(inst)), false) == "umov ur63, -4",
        "a small umov word is not printed as a number");
    for (const char* bad : {"umov ur1, 4294967296\nhalt\n", "umov ur1, -2147483649\nhalt\n", "umov ur1, 1.5f\nhalt\n",
                            "umov ur1, 0x1p3\nhalt\n", "uaddi ur1, ur1, 1.5\nhalt\n", "addi r1, r1, 4194304\nhalt\n"}) {
        expect_error([&] { (void)compile(bad); }, {"immediate"}, std::string("a bad immediate: ") + bad);
    }
}

// A test's untimed preload of shared memory (Launch::test_shmem) is reported
// in the run's summary and may not stand in for the launch block.
TEST(Basics, test_preload_is_reported_and_kept_off_the_block) {
    const auto& profile = canonical_profile();
    const auto preloaded_bytes = [&](bool preload) {
        auto launch = launch_warps(1);
        if (preload) launch.test_shmem.push_back({64, std::vector<uint8_t>(12, 0xa5)});
        nanosm::Machine machine(profile, compile("halt\n"), std::move(launch));
        machine.run();
        return machine.trace().summary().test_preload_bytes;
    };
    require(preloaded_bytes(true) == 12, "a test's preload is not in the run summary");
    require(preloaded_bytes(false) == 0, "a launch with no preload reports one");
    const auto kernel = compile(".param u32 A\nhalt\n");
    expect_error([&] {
        auto launch = launch_warps(1);
        launch.args = {{"A", uint64_t{7}}};
        launch.test_shmem.push_back({kernel.sections[0].address, {7, 0, 0, 0}});
        nanosm::Machine machine(profile, kernel, std::move(launch));
    }, {"touches the kernel's launch block"}, "a test preload over the launch block");
}

// A hand-written kernel that reads its parameter, or probes a barrier of the launch block,
// without waiting on the launch flag: the sanitizer's PANIC names the launch copy. With the wait
// on the flag the probe runs.
TEST(Basics, early_launch_read_panics) {
    const auto probe = [](const std::string& wait) {
        return assemble(".mbar B, expect 1\n.flag sb5, 8\numov ur1, B " + wait +
            "\nmbar.test_wait p0, [ur1], 1\nhalt\n");
    };
    nanosm::Machine waiting(canonical_profile(), probe("{wait=sb5}"), launch_warps(1));
    waiting.run();
#if NANOSM_SANITIZER
    auto launch = launch_warps(1);
    launch.args = {{"OUT", uint64_t{4096}}};
    nanosm::Machine machine(canonical_profile(), assemble(R"(
        .param ptr OUT
        .flag sb5, 8
        umov ur1, OUT
        lds.uni r1, [ur1] {set=sb0}
        halt {wait=sb0}
    )"), std::move(launch));
    expect_panic(machine, {"the launch copy"}, "an early launch read");
    nanosm::Machine probing(canonical_profile(), probe(""), launch_warps(1));
    expect_panic(probing, {"the launch copy"}, "an early barrier probe");
#endif
}

// Hand assembly: a register index too long for any integer is refused with its line, as r256
// and ur32 are.
TEST(Basics, assembler_rejects_overflowing_register_index) {
    const auto& profile = canonical_profile();
    const auto check = [&](const std::string& inst, std::initializer_list<std::string_view> needles,
                           const std::string& what) {
        const auto text = hand_asm(profile, "mov r0, 0\n" + inst + "\nhalt\n");
        const auto message = error_of<nanosm::SimError>([&] { (void)nanosm::assemble_asm(text, profile); }, what);
        require_mentions(message, needles, what);
        require(message.find("stoul") == std::string::npos, what + " leaked stoul: " + message);
    };
    check("mov r999999999999999999999, 1", {"line 3:", "register must fit eight bits"}, "overflowing vector register");
    check("umov ur999999999999999999999, 1", {"line 3:", "ur999999999999999999999", "outside this profile's"},
        "overflowing uniform register");
}

// qtxc refuses an mbar constant out of range (a negative byte count, written or named, a zero
// arrival count, a bad parity) and names the qtx line.
TEST(Basics, qtxc_refuses_negative_mbar_tx_count_at_source_line) {
    const auto& profile = canonical_profile();
    const std::string direct =
        ".mbar GATE, expect 1\n"
        "; pad line 2\n"
        "umov %bar, GATE\n"
        "mbar.arrive.expect_tx [%bar], -64\n"
        "halt\n";
    expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(direct, profile); },
        {"line 4:", "mbar tx byte count cannot be negative"}, "negative literal mbar.arrive.expect_tx in compile_qtx");

    const std::string named =
        ".mbar GATE, expect 1\n"
        ".equ NEG, -8\n"
        "; pad line 3\n"
        "umov %bar, GATE\n"
        "mbar.arrive.expect_tx [%bar], NEG\n"
        "halt\n";
    expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(named, profile); },
        {"line 5:", "mbar tx byte count cannot be negative"}, "negative .equ mbar.arrive.expect_tx in compile_qtx");

    const std::string bad_init =
        ".mbar GATE, expect 1\n"
        "umov %bar, GATE\n"
        "mbar.init [%bar], 0\n"
        "halt\n";
    expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(bad_init, profile); },
        {"line 3:", "mbar expected count must be 1..32767"}, "zero mbar.init in compile_qtx");

    const std::string bad_parity =
        ".mbar GATE, expect 1\n"
        "umov %bar, GATE\n"
        "mbar.try_wait p0, [%bar], 2\n"
        "halt\n";
    expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(bad_parity, profile); },
        {"line 3:", "mbar parity must be 0 or 1"}, "out-of-range mbar.try_wait parity in compile_qtx");
}
