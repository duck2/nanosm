// Shared memory: bank rounds and lds.uni, the encodings of its own opcodes, port A's services
// and the read-modify-write engine against the warps' accesses, fence.sh, the two sides, and
// the sanitizer's checks (a missing fence, races, live barriers).
#include "test_support.hpp"

namespace {

using namespace nanosm_test;

// ---- Bank rounds and lds.uni ----

// The image of table_launch: below table_base every word holds table_word of its address, and
// from table_base on there is a table of one address per lane.
constexpr uint32_t table_base = 4096;

uint32_t table_word(uint32_t address) {
    return 0xb3000000u | address;
}

nanosm::Launch table_launch(const std::vector<uint32_t>& lane_addresses = {}) {
    auto launch = launch_warps(1);
    auto& shmem = image_bytes(launch.test_shmem, table_base + 64);
    for (uint32_t address = 0; address < table_base; address += 4) write_u32(shmem, address, table_word(address));
    for (uint32_t lane = 0; lane < lane_addresses.size(); ++lane) {
        write_u32(shmem, table_base + 4 * lane, lane_addresses[lane]);
    }
    return launch;
}

// A qtx machine over table_launch's image, with a timeline (no debug trace).
std::unique_ptr<nanosm::Machine> table_machine(const std::string& program, nanosm::Launch launch,
    const nanosm::DeviceProfile& profile = canonical_profile()) {
    return std::make_unique<nanosm::Machine>(
        profile, compile(program, profile), std::move(launch), nanosm::TraceOptions{.timeline = true});
}

// Loads lane l's address from the table into r0, then runs `operation` on [r0].
std::string table_program(const std::string& operation) {
    return "sread r2, LANE_ID\nshli r2, r2, 2\nlds r0, [r2 + " + std::to_string(table_base) + "]\n" +
        operation + "\nhalt\n";
}

// Every write of warp 0's register `reg`, seen tick by tick: the cycle that
// wrote it, how many lanes changed, and the lane values after it.
struct RegisterWrite {
    uint64_t cycle = 0;
    uint32_t lanes_changed = 0;
    std::vector<uint32_t> values;
};

std::vector<RegisterWrite> watch_register(nanosm::Machine& machine, uint32_t reg) {
    const auto lanes = [&] {
        std::vector<uint32_t> values(canonical_profile().lanes);
        for (uint32_t lane = 0; lane < values.size(); ++lane) values[lane] = machine.read_reg(0, lane, reg);
        return values;
    };
    std::vector<RegisterWrite> writes;
    auto before = lanes();
    while (!machine.done()) {
        const auto cycle = machine.cycle();
        tick_capped(machine);
        const auto after = lanes();
        uint32_t changed = 0;
        for (uint32_t lane = 0; lane < after.size(); ++lane) changed += after[lane] != before[lane] ? 1 : 0;
        if (changed != 0) writes.push_back({cycle, changed, after});
        before = after;
    }
    return writes;
}

// The prologue that splits the warps by role, in qtx and hand assembly alike: every warp but
// warp 0 branches to `label`. ur15, r29 and `predicate` are the prologue's.
std::string by_warp(const std::string& label, const std::string& predicate = "p6") {
    return "usread ur15, WARP_ID\nur2r r29, ur15\nsetp.ne.u32 " + predicate + ", r29, 0\n@" + predicate +
        " bra.uni " + label + "\n";
}

// Warp 1 runs one long sts with every lane on one bank, and warp 0 runs `body` (hand assembly:
// r20 and r21 are warp 1's). A host event placed during that store (hold_a_read) starts a
// barrier update that waits for its read, and nothing new starts on A-read meanwhile.
std::string with_blocker(const std::string& body) {
    return by_warp("blocker") + body + R"(
    blocker: sread r20, LANE_ID
        shli r20, r20, 6
        mov r21, 0x66
        sts [r20 + 6144], r21 {pred=PT, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )";
}

// Runs until warp 1's blocking store has its first round granted, then places the host's event.
// Returns that round's cycle.
uint64_t hold_a_read(nanosm::Machine& machine) {
    while (grants_of(machine, "A-write").empty()) tick_capped(machine);
    host_rmw_event(machine);
    return machine.cycle() - 1;
}

// Stores two fp16 halves of 2.0 into every lane's own word. On the one-bank profile that is a
// round per lane.
const std::string two_halves_sts = "sread r20, LANE_ID\nshli r20, r20, 2\n"
                                   "mov r21, 16384\nshli r22, r21, 16\nor r21, r21, r22\nsts [r20], r21\n";

// One matmul on dense_one_bank_profile over operands of 1.0, committed into an mbar and waited
// for, under a debug trace. `before` runs between the operand umovs and the mma.async.init,
// acc.ld brings row 0 of the result into r10, and `mbars` go into the image as well.
std::unique_ptr<nanosm::Machine> dense_mma_machine(const nanosm::DeviceProfile& dense, const std::string& before,
    const std::vector<std::pair<uint32_t, nanosm::MbarState>>& mbars = {}) {
    auto launch = launch_warps(1);
    auto& shmem = image_bytes(launch.test_shmem, 2048);
    for (uint32_t i = 0; i < 256; ++i) write_u16(shmem, 2 * i, 0x3c00);        // A: 1.0
    for (uint32_t i = 0; i < 512; ++i) write_u16(shmem, 1024 + 2 * i, 0x3c00); // B: 1.0
    write_mbar(shmem, 896, mbar_state(1, 1));
    for (const auto& [address, state] : mbars) write_mbar(shmem, address, state);
    const std::string text = "umov ur0, 0\numov ur1, 1024\numov ur4, 896\numov ur2, 0\n" + before +
        "mma.async.init.m32n64k8 [ur2], [ur0], [ur1]\nmma.commit [ur4]\n" + wait_on("ur4") +
        "umov ur8, 0\nacc.ld r10, [ur8, 64]\nhalt\n";
    return std::make_unique<nanosm::Machine>(dense, compile(text, dense), std::move(launch),
        nanosm::TraceOptions{.timeline = true, .debug = true});
}

const std::string fence_wait = "fence.sh: own accesses not at the RAM";

} // namespace

// lds.uni takes one round and a plain lds of the same word a round per lane, each with one
// register-file write of every lane. The cycle that write lands after the load's issue, also
// at a longer read latency.
TEST(Shmem, lds_uni_one_round_one_write) {
    auto slow = canonical_profile();
    slow.shmem_read_latency_cycles = 7;
    const std::vector<std::pair<std::string, nanosm::DeviceProfile>> rows = {
        {"lds.uni", canonical_profile()}, {"lds", canonical_profile()}, {"lds.uni", slow}};
    for (const auto& row : rows) {
        const auto& operation = row.first;
        const auto& profile = row.second;
        const bool uniform = operation == "lds.uni";
        const uint32_t rounds = uniform ? 1 : 16;
        const std::string base = uniform ? "ur0" : "r0";
        const auto what = operation + " Lb=" + std::to_string(profile.shmem_read_latency_cycles);
        // r1 differs in every lane before the load, so the load's one write changes every lane.
        auto machine = table_machine("sread r1, LANE_ID\n" + std::string(uniform ? "umov" : "mov") + " " + base +
            ", 60\n" + operation + " r1, [" + base + " + 16]\nhalt\n", table_launch(), profile);
        const auto writes = watch_register(*machine, 1);
        require_eq(writes.size(), 2, what + ": writes of r1 (the sread, the load)");
        const auto& load = writes[1];
        require_eq(load.lanes_changed, 16, what + ": lanes the load wrote at once");
        require_lanes([&](uint32_t lane) { return load.values[lane]; }, table_word(76), what + ": the load's word");
        require_eq(shmem_request_rounds(*machine), std::vector<uint32_t>{rounds}, what + ": round counts");
        require_eq(machine->trace().summary().shmem_rounds, rounds, what + ": rounds port A served");
        const auto issue = issued_at(*machine, 16);
        require(issue.size() == 1 && load.cycle == issue[0] + issue_to_shmem_grant(profile, !uniform) + rounds +
                profile.shmem_port_a_depth + profile.shmem_read_latency_cycles + profile.rf_write_depth_cycles,
            what + ": the RF write did not land D + Lb + 1 + Wd cycles after the last round");
    }
}

// Lanes spread over the banks: an access takes as many rounds as its fullest bank has lanes,
// counting lanes and not words.
TEST(Shmem, rounds_are_max_lanes_per_bank) {
    std::vector<uint32_t> stride4(16), stride8(16), stride64(16), two_per_word(16), one_word(16, 0);
    // Lanes 0..3 on one word and lanes 4..7 on another of the same bank, 8..15 each alone.
    std::vector<uint32_t> two_words(16);
    // Lanes 0..2 on three words of one bank, lanes 3..7 on one word of another, 8..15 each alone.
    std::vector<uint32_t> mixed(16);
    for (uint32_t lane = 0; lane < 16; ++lane) {
        stride4[lane] = 4 * lane;
        stride8[lane] = 8 * lane;
        stride64[lane] = 64 * lane;
        two_per_word[lane] = 8 * (lane / 2);
        two_words[lane] = lane < 4 ? 0 : lane < 8 ? 64 : 4 * lane;
        mixed[lane] = lane < 3 ? 4 + 64 * lane : lane < 8 ? 8 : 4 * lane;
    }
    struct Case {
        std::string what;
        std::vector<uint32_t> addresses;
        uint32_t rounds;
        bool distinct_words; // run as sts too (two lanes on one word is a store PANIC)
    };
    const std::vector<Case> cases = {
        {"stride 4 B, one lane per bank", stride4, 1, true},
        {"stride 8 B, two lanes per even bank", stride8, 2, true},
        {"stride 64 B, sixteen lanes on bank 0", stride64, 16, true},
        {"two lanes on each word, one word per even bank", two_per_word, 2, false},
        {"sixteen lanes on one word", one_word, 16, false},
        {"two bank-0 words, four lanes each", two_words, 8, false},
        {"five lanes on one bank-2 word, three on bank 1", mixed, 5, false},
    };
    for (const auto& c : cases) {
        auto load = table_machine(table_program("lds r1, [r0]"), table_launch(c.addresses));
        load->run();
        require_eq(shmem_request_rounds(*load), std::vector<uint32_t>{1, c.rounds}, c.what + ": lds rounds");
        require_lanes(*load, 1, [&](uint32_t lane) { return table_word(c.addresses[lane]); }, c.what + ": lds lane value");
        if (!c.distinct_words) continue;
        auto store = table_machine(table_program("addi r1, r2, 500\nsts [r0], r1"), table_launch(c.addresses));
        store->run();
        require_eq(shmem_request_rounds(*store), std::vector<uint32_t>{1, c.rounds}, c.what + ": sts rounds");
        require_lanes([&](uint32_t lane) { return store->read_shmem_u32(c.addresses[lane]); },
            [](uint32_t lane) { return 500 + 4 * lane; }, c.what + ": sts lane value");
    }
}

// A bank serves its lanes in ascending lane order: two lanes share a bank, the lower lane on
// the higher word, and the lower lane's word is written a round before the other's.
TEST(Shmem, sts_bank_serves_lanes_in_order) {
    std::vector<uint32_t> addresses(16);
    for (uint32_t lane = 0; lane < 16; ++lane) addresses[lane] = 4 * lane;
    addresses[0] = 64;
    addresses[1] = 0;
    auto machine = table_machine(table_program("addi r1, r2, 1000\nsts [r0], r1"), table_launch(addresses));
    std::map<uint32_t, uint64_t> written; // byte address -> the cycle whose clock edge wrote it
    while (!machine->done()) {
        const auto cycle = machine->cycle();
        tick_capped(*machine);
        for (const auto address : addresses) {
            if (!written.contains(address) && machine->read_shmem_u32(address) != table_word(address)) {
                written[address] = cycle;
            }
        }
    }
    require_eq(shmem_request_rounds(*machine), std::vector<uint32_t>{1, 2}, "sts rounds (lanes 0 and 1 share bank 0)");
    require_lanes([&](uint32_t lane) { return machine->read_shmem_u32(addresses[lane]); },
        [](uint32_t lane) { return 1000 + 4 * lane; }, "sts: lane value");
    require_eq(written.at(0), written.at(64) + 1, "the write of lane 1's word (the cycle after lane 0's on bank 0)");
    for (uint32_t lane = 2; lane < 16; ++lane) {
        require_eq(written.at(addresses[lane]), written.at(64),
            "the write of lane " + std::to_string(lane) + "'s word (alone on its bank: round 0)");
    }
}

// Alignment and bounds: the machine's own panics, as for lds, in both builds.
TEST(Shmem, lds_uni_alignment_and_bounds) {
    struct Case {
        std::string program;
        std::string needle;
        std::string what;
    };
    const std::vector<Case> cases = {
        {"umov ur0, 6\nlds.uni r1, [ur0]\nhalt\n", "unaligned 32-bit shmem access", "2-byte aligned lds.uni"},
        {"umov ur0, 65532\nlds.uni r1, [ur0 + 4]\nhalt\n", "shmem access out of bounds", "lds.uni past shmem"},
        {"umov ur0, 0\nlds.uni r1, [ur0 - 4]\nhalt\n", "shmem address arithmetic overflow", "negative lds.uni address"},
    };
    for (const auto& c : cases) {
        auto machine = table_machine(c.program, table_launch());
        expect_panic(*machine, {c.needle}, c.what);
    }
    auto last_word = table_machine("umov ur0, 65532\nlds.uni r1, [ur0]\nhalt\n", table_launch());
    last_word->run();
    require(last_word->read_reg(0, 9, 1) == 0, "lds.uni of the last shmem word");
}

// The instruction-set side of shared memory's own opcodes (lds.uni, fence.sh, the atomics): each
// encodes, decodes and prints back, and goes through qtxc, the assembler and hex. What qtxc and
// the hand assembler refuse, and that qtxc never inserts a fence.sh.
TEST(Shmem, fence_encoding_qtxc_and_assembly) {
    const auto& profile = canonical_profile();
    using nanosm::Opcode;
    struct Row {
        std::string what;
        Opcode opcode;
        uint32_t code; // the top byte
        uint8_t dst, src0, src1;
        int32_t imm;
        uint8_t stall, set_depbar;
        bool async;       // no fixed latency
        std::string text; // how it prints ("": not checked)
    };
    const std::vector<Row> rows = {
        {"lds.uni", Opcode::lds_uni, 0x26, 5, 3, 0, 8, 0, 0, false, "lds.uni r5, [ur3 + 8]"},
        {"lds.uni, negative offset", Opcode::lds_uni, 0x26, 5, 3, 0, -2048, 0, 0, false, ""},
        {"fence.sh", Opcode::fence_sh, 0x27, 0, 0, 0, 0, 3, 7, true, "fence.sh"},
        {"atom.add.uni", Opcode::atom_add_uni, 0x39, 7, 1, 5, 64, 0, 3, true, "atom.add.uni r7, [ur1 + 64], ur5"},
        {"atom.and.uni", Opcode::atom_and_uni, 0x3a, 7, 1, 5, 64, 0, 3, true, "atom.and.uni r7, [ur1 + 64], ur5"},
        {"atom.xor.uni", Opcode::atom_xor_uni, 0x3b, 7, 1, 5, 64, 0, 3, true, "atom.xor.uni r7, [ur1 + 64], ur5"},
        {"atom.exch.uni", Opcode::atom_exch_uni, 0x3c, 7, 1, 5, 64, 0, 3, true, "atom.exch.uni r7, [ur1 + 64], ur5"},
        {"atom.add.uni, lowest offset, widest fields", Opcode::atom_add_uni, 0x39, 200, 129, 255, -8192, 0, 3, true, ""},
        {"atom.exch.uni, highest offset, widest fields", Opcode::atom_exch_uni, 0x3c, 200, 129, 255, 8191, 0, 3, true,
            ""},
    };
    for (const auto& row : rows) {
        nanosm::Instruction inst;
        inst.opcode = row.opcode;
        inst.dst = row.dst;
        inst.src0 = row.src0;
        inst.src1 = row.src1;
        inst.imm = row.imm;
        inst.control.stall = row.stall;
        inst.control.set_depbar = row.set_depbar;
        const auto word = nanosm::encode(inst);
        const auto decoded = nanosm::decode(word);
        require(word >> 56 == row.code && decoded.opcode == row.opcode && decoded.dst == row.dst &&
                decoded.src0 == row.src0 && decoded.src1 == row.src1 && decoded.imm == row.imm &&
                decoded.control.stall == row.stall && decoded.control.set_depbar == row.set_depbar,
            row.what + " did not round-trip");
        if (row.opcode == Opcode::fence_sh) {
            require((word & ((1ull << 38) - 1)) == 0, "fence.sh has a payload");
        }
        if (row.async) require(nanosm::fixed_latency(decoded, profile.timing) == 0, row.what + " has a fixed latency");
        if (!row.text.empty()) {
            require(nanosm::format_instruction(decoded, false) == row.text,
                row.what + " prints as " + nanosm::format_instruction(decoded, false));
        }
    }
    nanosm::Instruction wide;
    wide.opcode = Opcode::atom_add_uni;
    wide.imm = 8192;
    expect_error([&] { (void)nanosm::encode(wide); }, {"signed 14-bit"}, "atom.add.uni with a 15-bit offset");

    const auto lds_uni = nanosm::decode(compile("umov ur3, 0\nlds.uni r5, [ur3 + 8]\nhalt\n").words[1]);
    require(lds_uni.opcode == Opcode::lds_uni && lds_uni.dst == 5 && lds_uni.src0 == 3 && lds_uni.imm == 8 &&
            lds_uni.control.set_depbar < 6,
        "lds.uni did not survive qtxc + qtxas");
    (void)nanosm::assemble_asm(hand_asm(profile, "umov ur0, 0 {pred=PT, stall=1, set=-, wait=-}\n"
                                                 "lds.uni r1, [ur0] {pred=PT, stall=0, set=sb0, wait=-}\n"
                                                 "halt {pred=PT, stall=0, set=-, wait=sb0}\n"),
        profile);
    const auto fenced = qtx_program("mov r0, 0\nsts [r0], r0\nfence.sh\nhalt\n", profile);
    require(fenced.instructions.size() == 4 && fenced.instructions[2].opcode == Opcode::fence_sh &&
            fenced.instructions[2].control.set_depbar == 7,
        "qtxc did not schedule the written fence.sh in place");
    const auto atomic =
        qtx_program("umov ur1, 0\numov ur2, 5\natom.xor.uni r3, [ur1 - 64], ur2\nadd r4, r3, r3\nhalt\n", profile);
    const auto& atom = atomic.instructions.at(2);
    const auto& consumer = atomic.instructions.at(3);
    require(atom.opcode == Opcode::atom_xor_uni && atom.imm == -64 && atom.control.set_depbar < 6 &&
            (consumer.control.wait_mask >> atom.control.set_depbar & 1) != 0,
        "qtxc did not give the atomic a depbar its rD consumer waits on");
    for (const auto* program : {&fenced, &atomic}) {
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(*program), profile);
        require(nanosm::load_hex(nanosm::emit_hex(kernel)).words == kernel.words, "a memory operation did not survive hex");
    }
    // No auto-insertion: an sts the TMA then stores, with no fence written, gets none.
    const auto unfenced = qtx_program(
        "mov r8, 0\n" + one_tma_operands(0) + "sts [r8], r8\ntma.store.1d [5120, ur8], [ur10], [ur11]\nhalt\n", profile);
    require(std::none_of(unfenced.instructions.begin(), unfenced.instructions.end(),
                [](const auto& inst) { return inst.opcode == Opcode::fence_sh; }) &&
            unfenced.instructions.size() == 7,
        "qtxc inserted a fence.sh");

    struct Refused {
        std::string source;
        bool hand; // the hand assembler, else qtxc
        std::string needle;
    };
    const std::vector<Refused> refused = {
        {"fence.sh r1\nhalt\n", false, "expected 0 operands"},
        {"fence.sh [r0]\nhalt\n", false, "expected 0 operands"},
        {"fence.sh {pred=PT, stall=0, set=sb0, wait=-}\nhalt\n", true, "this opcode cannot set a depbar"},
        {"lds.uni r1, [ur0] {pred=PT, stall=0, set=-, wait=-}\nhalt\n", true, "memory operation requires set=sb0..sb5"},
        {"atom.exch.uni r3, [ur1], ur2\nhalt\n", true, "memory operation requires set=sb0..sb5"},
        {"atom.add.uni r3, [r1], r2\nhalt\n", true,
            "expected uniform register (ur0..ur" + std::to_string(profile.urf_registers - 1) + "), got 'r1'"},
        {"atom.add.uni r3, [ur1 + 8192], ur2\nhalt\n", false, "atom offset must fit a signed 14-bit immediate"},
        {"atom.add.uni r3, [ur1 - 8193], ur2\nhalt\n", false, "atom offset must fit a signed 14-bit immediate"},
        {"atom.add.uni r3, [ur1]\nhalt\n", false, "expected 3 operands"},
        {"atom.min.uni r3, [ur1], ur2\nhalt\n", false, "unknown opcode 'atom.min.uni'"},
        {"atom.add r3, [r1], r2\nhalt\n", false, "unknown opcode 'atom.add'"},
        {"atom.add.uni r3, [r1], r2\nhalt\n", false, "%r1 is used here as a uniform register"},
    };
    for (const auto& row : refused) {
        expect_error(
            [&] {
                if (row.hand) (void)hand_assemble(hand_asm(profile, row.source), profile);
                else (void)qtx_program(row.source, profile);
            },
            {row.needle}, std::string(row.hand ? "hand assembly '" : "qtxc '") + row.source + "'");
    }
}

// In a divergent region only the active lanes make an access and count toward the rounds. A
// masked lane's word, and its lane of an lds's destination, stay untouched.
TEST(Shmem, divergence) {
    auto machine = debug_machine(canonical_profile(), R"(
        sread r0, LANE_ID
        shli r0, r0, 6
        mov r3, 0x77
        mov r5, 0x55
    )" + masked_region(0x00f0, R"(
        sts [r0], r5 {pred=PT, stall=0, set=sb0, wait=-}
        lds r3, [r0 + 4] {pred=PT, stall=0, set=sb1, wait=-}
    )") + R"(
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
    )");
    machine->run();
    require_eq(shmem_request_rounds(*machine), std::vector<uint32_t>{4, 4}, "rounds (one for each active lane)");
    const auto active = [](uint32_t lane) { return lane >= 4 && lane < 8; };
    require_lanes(shmem_lanes(*machine, 0, 64), [&](uint32_t lane) { return active(lane) ? 0x55 : 0x100 + 16 * lane; },
        "sts lane");
    require_lanes(*machine, 3, [&](uint32_t lane) { return active(lane) ? 0x100 + 16 * lane + 1 : 0x77; }, "lds lane");
}

// Two stores issued back to back: the cycle each is granted and reaches the RAM, and that the
// machine is not done before the second store's write edge although the halt has issued.
TEST(Shmem, stores_back_to_back_and_done) {
    const auto& profile = canonical_profile();
    const auto d = profile.shmem_port_a_depth;
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        shli r0, r0, 2
        mov r5, 0xa1
        sts [r0 + 512], r5 {pred=PT, stall=0, set=sb0, wait=-}
        sts [r0 + 576], r5 {pred=PT, stall=0, set=sb1, wait=-}
        halt
    )");
    struct After {
        bool x_landed = false;
        bool y_landed = false;
        bool done = false;
    };
    std::map<uint64_t, After> after; // the state after each cycle's clock edge
    while (!machine->done()) {
        const auto cycle = machine->cycle();
        tick_capped(*machine);
        after[cycle] = {machine->read_shmem_u32(512) == 0xa1, machine->read_shmem_u32(576) == 0xa1, machine->done()};
    }
    const auto x = issued_at(*machine, 3 * 8).at(0);
    const auto gx = x + issue_to_shmem_grant(profile, true) + 1;
    const auto gy = gx + profile.rf_read_latency_cycles + 3;
    require(grants_of(*machine, "A-write") == std::vector<Grant>{{gx, "A-write", "simt", 0}, {gy, "A-write", "simt", 0}},
        "the two stores were not granted at gx and gy:" + describe(grants_of(*machine)) + " | issues" +
            issue_log(*machine));
    require_eq(issued_at(*machine, 4 * 8), std::vector<uint64_t>{x + 1}, "Y's issue (right after X)");
    require(!after.at(gx + d - 1).x_landed && after.at(gx + d).x_landed, "X did not reach the RAM at gx + D");
    require(!after.at(gy + d - 1).y_landed && after.at(gy + d).y_landed, "Y did not reach the RAM at gy + D");
    require_eq(issued_at(*machine, 5 * 8), std::vector<uint64_t>{x + 2}, "halt's issue");
    require(!after.at(gy + d - 1).done && after.at(gy + d).done,
        "done() did not cover the store travelling to its write edge");
    require_lanes(shmem_lanes(*machine, 576), 0xa1, "Y's data");
}

// A-read and A-write grant in the same cycle: one warp's long lds and another warp's long sts
// are both granted in every cycle their windows share. The distance between the two issues is
// pinned.
TEST(Shmem, a_read_and_a_write_same_cycle) {
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, compile(R"(
        usread ur15, WARP_ID
        ur2r r29, ur15
        sread r0, LANE_ID
        mov r5, 0x44
        shli r0, r0, 6
        setp.ne.u32 p0, r29, 0
        @p0 bra.uni writer
        lds r3, [r0]
        halt
    writer:
        sts [r0 + 32], r5
        halt
    )", profile), 2);
    machine->run();
    std::set<uint64_t> read_cycles;
    for (const auto& grant : grants_of(*machine, "A-read")) read_cycles.insert(grant.cycle);
    uint32_t together = 0;
    for (const auto& grant : grants_of(*machine, "A-write")) together += read_cycles.contains(grant.cycle) ? 1 : 0;
    const auto apart = 3 + nanosm::branch_taken_interval;
    require_eq(issued_at(*machine, 9 * 8).at(0), issued_at(*machine, 7 * 8).at(0) + apart,
        "the sts's issue after the lds", ":" + issue_log(*machine));
    require_eq(read_cycles.size(), 16, "A-read grant cycles");
    require_eq(together, 16 - apart - 1, "cycles both A-read and A-write granted");
    require_lanes(*machine, 3, [](uint32_t lane) { return 0x100 + 16 * lane; }, "the load's words");
    require_lanes(shmem_lanes(*machine, 32, 64), 0x44, "the store's words");
}

// The one round-robin pointer over the read side and the TMA's reads. A tma.load and two
// lds.uni become ready while a waiting barrier update holds A-read (with_blocker). The order
// they are granted in afterwards, with the pointer at its start and with it past the read side.
TEST(Shmem, round_robin_tma_reads_and_loads) {
    const auto& profile = canonical_profile();
    require(read_return(profile) == 4, "the stalls are tuned for the canonical depths");
    const auto run = [&](bool primed) {
        const std::string priming = primed ? "lds.uni r5, [ur1 + 8] {pred=PT, stall=0, set=sb3, wait=-}\n"
                                             "lds.uni r6, [ur1 + 12] {pred=PT, stall=0, set=sb4, wait=-}\n"
                                           : "";
        const std::string stall = "28";
        // The TMA's operands: its buffer in ur10, its mbar in ur11, its coordinate in ur8.
        auto machine = gmem_debug_machine(profile, with_blocker(priming +
            "umov ur10, 1024\numov ur11, 4104\numov ur8, 0 {pred=PT, stall=" + stall + ", set=-, wait=-}\n" + R"(
            tma.load.1d [ur10], [5120, ur8], [ur11]
            lds.uni r3, [ur1] {pred=PT, stall=0, set=sb0, wait=-}
            lds.uni r4, [ur1 + 4] {pred=PT, stall=0, set=sb1, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
        )"), 2, [](std::vector<uint8_t>& shmem) {
            write_mbar(shmem, event_mbar, mbar_state(1, 0, 64));
            write_rank1_tma(shmem, 5120, 0, 16, 4104);
        });
        const auto blocker = hold_a_read(*machine);
        machine->run();
        const uint64_t r = blocker + 16; // the RMW's read
        // Warp 0's tma.load and two lds.uni are its last three instructions before the halt.
        const uint32_t tma_pc = (primed ? 9 : 7) * 8;
        const auto ready = [&](uint32_t pc) {
            return issued_at(*machine, pc).front() +
                (pc == tma_pc ? nanosm::issue_to_tma_command(1, profile) + 1 : issue_to_shmem_grant(profile));
        };
        for (const uint32_t pc : {tma_pc, tma_pc + 8, tma_pc + 16}) {
            require(issued_at(*machine, pc).size() == 1 && ready(pc) < r && ready(pc) > blocker,
                "a request did not become ready inside the hold (blocker c" + std::to_string(blocker) + "):" +
                    describe(grants_of(*machine)) + " | issues" + issue_log(*machine));
        }
        auto reads = grants_of(*machine, "A-read");
        reads.resize(std::min<std::size_t>(reads.size(), primed ? 6 : 4));
        return std::pair{reads, r};
    };
    const auto [plain, r0] = run(false);
    require(plain == std::vector<Grant>{{r0, "A-read", "rmw", 0}, {r0 + 1, "A-read", "simt", 0},
                         {r0 + 2, "A-read", "tma", 0}, {r0 + 3, "A-read", "simt", 0}},
        "pointer at 0: not lds.uni, TMA, lds.uni:" + describe(plain));
    const auto [primed, r1] = run(true);
    require(primed.size() == 6 && primed[1].cycle < r1 - 16 &&
            std::vector<Grant>(primed.begin() + 2, primed.end()) ==
                std::vector<Grant>{{r1, "A-read", "rmw", 0}, {r1 + 1, "A-read", "tma", 0},
                    {r1 + 2, "A-read", "simt", 0}, {r1 + 3, "A-read", "simt", 0}},
        "pointer past the read side: not TMA, lds.uni, lds.uni:" + describe(primed));
}

// Read-first between the tensor core's port-B read and a store on port A: a barrier update
// holds a long sts while pads move the matmul's fetch across it, a tie included. Checks row 0
// against the words sampled, or with the sanitizer the missing-fence PANIC against the timing.
TEST(ShmemSlow, read_first_across_services) {
    auto dense = dense_one_bank_profile(5);
    dense.shmem_read_latency_cycles = 43;
    nanosm::validate_device_profile(dense);
    const uint64_t depth = dense.shmem_port_a_depth;
    // The host's event mbar: its update pauses the sts.
    constexpr uint32_t pause_mbar = 960;
#if NANOSM_SANITIZER
    uint32_t panicked = 0;
    uint32_t clean = 0;
#else
    const uint64_t paused_until = depth + dense.shmem_read_latency_cycles + dense.shmem_rmw_compute_cycles;
    std::set<uint32_t> outcomes;
    bool tie = false;
#endif
    // Enough pads for the sanitizer build to see the paused sts reach the RAM before an accept.
    for (uint32_t pad = 0; pad <= 42; ++pad) {
        std::string pads;
        for (uint32_t i = 0; i < pad; ++i) pads += "mov r22, 1\n";
        auto mma = dense_mma_machine(dense, two_halves_sts + pads, {{pause_mbar, mbar_state(1, 0, 64)}});
        mma->complete_mbar_tx(pause_mbar, 64, 0);
        std::optional<std::string> panic;
        try {
            mma->run(10000);
        } catch (const nanosm::SimError& error) {
            panic = error.what();
        }
        std::vector<Grant> stores;
        for (const auto& grant : grants_of(*mma, "A-write")) {
            if (grant.client == "simt") stores.push_back(grant);
        }
        const auto what = "pad " + std::to_string(pad) + ":" + describe(stores);
#if NANOSM_SANITIZER
        // The matmul's accept: its dispatch, or the cycle of the PANIC it raised there.
        const uint64_t accept = panic.has_value()
            ? std::stoull(panic->substr(panic->find("cycle=") + 6))
            : issued_at(*mma, 8 * (10 + pad)).at(0) + nanosm::issue_to_dispatch(dense);
        const bool in_flight = stores.size() < 16 || stores.back().cycle + depth > accept;
        require(panic.has_value() == in_flight, what + ": accepted at c" + std::to_string(accept) +
            (panic.has_value() ? " with every store round at the RAM, yet: " + *panic
                               : " with a store round still travelling, and no missing-fence PANIC"));
        if (panic.has_value()) {
            require_mentions(*panic, {"missing fence.sh: mma.async #1 A operand bytes"}, what);
            ++panicked;
        } else {
            require(nanosm::bits_float(mma->read_reg(0, 0, 10)) == 16.0f, what + ": not every word was new");
            ++clean;
        }
#else
        require(!panic.has_value(), what + ": " + panic.value_or(""));
        std::map<int64_t, uint64_t> step_start;
        for (const auto& event : events_named(*mma, "MMA input step")) step_start[event.value] = event.start_cycle;
        // Row 0's four A words are read in the first two rounds of each k block's first step.
        const std::array<uint64_t, 4> sampled{step_start.at(0) + depth, step_start.at(0) + 1 + depth,
            step_start.at(128) + depth, step_start.at(128) + 1 + depth};
        require(stores.size() == 16 && stores[0].cycle == paused_until + 1,
            what + ": the sts was not a round per lane, granted from the cycle after the pause");
        float expected = 0.0f;
        for (uint32_t word = 0; word < 4; ++word) {
            const auto landed = stores[word].cycle + depth; // its bytes land at this cycle's edge
            tie |= landed == sampled[word];
            expected += 2.0f * (landed < sampled[word] ? 2.0f : 1.0f); // two halves a word, B = 1.0
        }
        const auto row0 = nanosm::bits_float(mma->read_reg(0, 0, 10));
        require_eq(row0, expected, what + ": row 0 (the sum of the words the fetch sampled)");
        outcomes.insert(mma->read_reg(0, 0, 10));
#endif
    }
#if NANOSM_SANITIZER
    require(panicked != 0 && clean != 0, "the sweep did not cross the missing-fence boundary (" +
        std::to_string(panicked) + " PANICs, " + std::to_string(clean) + " clean)");
#else
    require(outcomes.size() >= 2 && tie, "the sweep did not cross the READ_FIRST boundary (a tie included)");
#endif
}

// The read-modify-write engine's compute stages, swept: the cycles of an mbar.arrive's read
// grant and write grant, the cycle the new phase lands, and how long the engine is busy.
TEST(Shmem, rmw_compute_stage) {
    for (const uint32_t c : {1u, 2u, 3u}) {
        auto profile = canonical_profile();
        profile.shmem_rmw_compute_cycles = c;
        const uint64_t d = profile.shmem_port_a_depth;
        const uint64_t lb = profile.shmem_read_latency_cycles;
        auto machine = debug_machine(profile, R"(
            umov ur4, 4160
            mbar.arrive [ur4]
            halt
        )", 1, {{4160, mbar_state(1, 1)}});
        std::optional<uint64_t> flipped; // the cycle whose clock edge landed the new phase
        while (!machine->done()) {
            const auto cycle = machine->cycle();
            tick_capped(*machine);
            if (!flipped.has_value() && machine->read_mbar_state(4160).phase) flipped = cycle;
        }
        const auto what = "C = " + std::to_string(c) + ": ";
        const auto grants = grants_of(*machine);
        const auto arrive = issued_at(*machine, 8);
        require_eq(arrive.size(), 1, what + "the arrive's issues");
        const auto r = arrive[0] + issue_to_shmem_grant(profile);
        require(grants == std::vector<Grant>{{r, "A-read", "rmw", 0}, {r + d + lb + c, "A-write", "rmw", 0}},
            what + "the read was not granted as the arrive entered serve, or the write D + Lb + C after "
            "it:" + describe(grants));
        require_eq(flipped, r + d + lb + c + d, what + "the update's landing (D cycles after its write grant)");
        const auto slices = events_named(*machine, "mbar RMW");
        require(slices.size() == 1 && slices[0].duration_cycles == d + lb + c + 1,
            what + "not one RMW busy D + Lb + C + 1 cycles");
        const auto state = machine->read_mbar_state(4160);
        require(state.phase && state.remaining == 1, what + "the arrive's update was lost");
    }
}

// A test_wait behind its own warp's long sts, whose last round flips the barrier's phase: the
// probe is held at issue until the store's last grant and sees the new phase. Also at another
// port depth and read latency.
TEST(Shmem, probe_behind_own_sts) {
    const auto new_low = static_cast<uint32_t>(nanosm::encode_mbar_state(mbar_state(1, 1, 0, true)));
    for (const auto& [d, lb] : std::vector<std::pair<uint32_t, uint32_t>>{{2, 2}, {3, 1}}) {
        auto profile = canonical_profile();
        profile.shmem_port_a_depth = d;
        profile.shmem_read_latency_cycles = lb;
        const auto what = "D=" + std::to_string(d) + " Lb=" + std::to_string(lb) + ": ";
        auto machine = debug_machine(profile, R"(
            sread r1, LANE_ID
            xori r2, r1, 15
            shli r2, r2, 6
            mov r7, )" + std::to_string(new_low) + R"(
            umov ur4, 6144
            mov r9, 0
            sts [r2 + 6144], r7 {pred=PT, stall=0, set=sb0, wait=-}
            mbar.test_wait p0, [ur4], 0
            bra.uni done {pred=!p0, stall=0, set=-, wait=-}
            mov r9, 1
        done: halt {pred=PT, stall=0, set=-, wait=sb0}
        )", 1, {{6144, mbar_state(1, 1)}});
        machine->run();
        const auto s = nanosm::fetch_to_issue + 3 * alu_distance(profile) + 1; // the sts needs r6
        const auto g = s + issue_to_shmem_grant(profile, true) + 1;
        require_eq(issued_at(*machine, 6 * 8), std::vector<uint64_t>{s}, what + "the sts's issue (s)",
            ":" + issue_log(*machine));
        const auto probe = g + 16 + nanosm::shmem_count_zero_to_issue;
        require_eq(issued_at(*machine, 7 * 8), std::vector<uint64_t>{probe},
            what + "the probe's admission (after the sts's last grant)");
        require_eq(refusals(*machine, 0, "ordered behind own access"),
            std::vector<std::pair<uint64_t, uint64_t>>{{s + 1, probe - s - 1}},
            what + "the probe ordered behind the sts (start, cycles: from the sts's issue to its own)");
        const auto reads = grants_of(*machine, "A-read");
        require(reads == std::vector<Grant>{{probe + issue_to_shmem_grant(profile), "A-read", "probe", 0}},
            what + "probe grant:" + describe(reads));
        require_lanes(*machine, 9, 1, what + "the probe's view of its own sts's last round");
    }
}

// A wake that arrives while a try_wait's probe is in flight ends the wait, and the probe is
// stale when it returns. It does nothing, also when a second warp's try_wait on another mbar
// has taken its own wait slot in between: that warp times out.
TEST(ShmemSlow, stale_probe_after_wake) {
    const auto& profile = canonical_profile();
    const uint64_t d = profile.shmem_port_a_depth;
    const uint64_t lb = profile.shmem_read_latency_cycles;
    const uint64_t c = profile.shmem_rmw_compute_cycles;
    const uint64_t t = nanosm::issue_to_dispatch(profile);
    const auto program = [](uint32_t warp1_stall) {
        return by_warp("w1", "p1") + R"(
            umov ur4, 4096
            mov r9, 0 {pred=PT, stall=12, set=-, wait=-}
            mbar.try_wait p0, [ur4], 0
            bra.uni w0done {pred=!p0, stall=0, set=-, wait=-}
            mov r9, 1
        w0done: halt
        w1: umov ur5, 4176
            mov r10, 0 {pred=PT, stall=)" + std::to_string(warp1_stall) + R"(, set=-, wait=-}
            mbar.try_wait p2, [ur5], 0
            bra.uni w1done {pred=!p2, stall=0, set=-, wait=-}
            mov r10, 1
        w1done: halt
        )";
    };
    const std::vector<std::pair<uint32_t, nanosm::MbarState>> mbars{
        {event_mbar, mbar_state(1, 0, 64)}, {4176, mbar_state(1, 1)}};
    constexpr uint32_t warp0_try_wait = 6 * 8;
    constexpr uint32_t warp1_try_wait = 12 * 8;
    // When warp 0's try_wait issues (independent of the host's event).
    const auto try_wait_issue = [&](uint32_t warps, uint32_t warp1_stall) {
        auto dry = debug_machine(profile, program(warp1_stall), warps, mbars);
        dry->run();
        return issued_at(*dry, warp0_try_wait).front();
    };
    struct Seen {
        uint64_t warp0_issue = 0;
        uint64_t warp1_issue = 0;
        std::vector<Grant> reads;
        std::vector<Grant> writes;
        nanosm::TraceSummary summary;
        uint32_t r9 = 0;
        uint32_t r10 = 0;
    };
    const auto run = [&](uint32_t warps, uint32_t warp1_stall) {
        const auto t0 = try_wait_issue(warps, warp1_stall);
        require(t0 + t + 1 >= d + lb + c, "warp 0's try_wait issues too early to place the event before it");
        auto machine = debug_machine(profile, program(warp1_stall), warps, mbars);
        // Place the event so that the update's write is granted in the probe's grant cycle.
        run_until(*machine, t0 + t + 1 - (d + lb + c));
        host_rmw_event(*machine);
        machine->run();
        Seen seen;
        seen.warp0_issue = issued_at(*machine, warp0_try_wait).front();
        if (warps == 2) {
            const auto issues = issued_at(*machine, warp1_try_wait);
            require(issues.size() == 1, "warp 1's try_wait did not issue once");
            seen.warp1_issue = issues.front();
        }
        seen.reads = grants_of(*machine, "A-read");
        seen.writes = grants_of(*machine, "A-write");
        seen.summary = machine->trace().summary();
        seen.r9 = machine->read_reg(0, 0, 9);
        if (warps == 2) seen.r10 = machine->read_reg(1, 0, 10);
        return seen;
    };
    // One warp: the slot is gone when the probe returns.
    const auto alone = run(1, 0);
    const auto w = alone.warp0_issue + t + 1; // the probe's grant and the RMW's write grant
    require(alone.reads.size() >= 2 && alone.reads[0] == Grant{w - (d + lb + c), "A-read", "rmw", 0} &&
            alone.reads[1] == Grant{w, "A-read", "probe", 0} &&
            alone.writes == std::vector<Grant>{{w, "A-write", "rmw", 0}},
        "the probe was not granted in the RMW's write-grant cycle:" + describe(alone.reads) + describe(alone.writes));
    require(alone.summary.mbar_wakes == 1 && alone.summary.mbar_initial_probes == 0 && alone.summary.mbar_sleeps == 0 &&
            alone.summary.mbar_timeouts == 0, "the stale probe was acted on (or the wake was lost)");
    require(alone.r9 == 1, "the woken try_wait did not return true");
    // Two warps, warp 1's stall swept: its try_wait takes its slot between the wake and the return.
    uint32_t overlapped = 0;
    std::string schedules;
    for (uint32_t stall = 0; stall < 32; ++stall) {
        const auto seen = run(2, stall);
        const auto grant = seen.warp0_issue + t + 1;
        const auto wake = grant + d;
        const auto probe_return = grant + d + lb;
        schedules += " stall " + std::to_string(stall) + ": warp 0 c" + std::to_string(seen.warp0_issue) +
            ", warp 1 c" + std::to_string(seen.warp1_issue) + ";";
        const auto warp1_slot = seen.warp1_issue + t; // about when its slot is taken
        if (warp1_slot < wake || warp1_slot >= probe_return) continue;
        ++overlapped;
        const auto what = "warp 1 try_wait at c" + std::to_string(seen.warp1_issue) + ": ";
        require(seen.r9 == 1, what + "warp 0's woken try_wait did not return true");
        require(seen.r10 == 0, what + "warp 0's stale probe completed warp 1's wait");
        require(seen.summary.mbar_initial_probes == 1 && seen.summary.mbar_wakes == 1 &&
                seen.summary.mbar_sleeps == 1 && seen.summary.mbar_timeouts == 1,
            what + "only warp 1's probe should act (it parks, then times out)");
    }
    require(overlapped != 0, "no warp-1 schedule took its slot while warp 0's probe travelled:" + schedules);
}

// A barrier update waiting for its read does not preempt a long lds under way: it starts at
// once, and its read is granted after the load's last round. Also at other depths.
TEST(Shmem, rmw_read_behind_a_read_transaction) {
    for (const auto& [d, lb, c] : std::vector<std::tuple<uint32_t, uint32_t, uint32_t>>{{2, 2, 2}, {3, 1, 1}}) {
        auto profile = canonical_profile();
        profile.shmem_port_a_depth = d;
        profile.shmem_read_latency_cycles = lb;
        profile.shmem_rmw_compute_cycles = c;
        const auto what = "D=" + std::to_string(d) + " Lb=" + std::to_string(lb) + " C=" + std::to_string(c) + ": ";
        auto machine = debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 6
            lds r6, [r0 + 12] {pred=PT, stall=0, set=sb0, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )", 1, event_mbars());
        const auto g = nanosm::fetch_to_issue + 2 * alu_distance(profile) + issue_to_shmem_grant(profile, true);
        run_until(*machine, g + 2);
        host_rmw_event(*machine);
        machine->run();
        std::vector<Grant> expected;
        for (uint64_t round = 0; round < 16; ++round) expected.push_back({g + round, "A-read", "simt", 0});
        expected.push_back({g + 16, "A-read", "rmw", 0});
        expected.push_back({g + 16 + d + lb + c, "A-write", "rmw", 0});
        const auto grants = grants_of(*machine);
        require(grants == expected, what + "the RMW's read preempted the lds or waited too long:" + describe(grants));
        require_eq(mbar_rmw_services(*machine).front().first, g + 2, what + "the RMW's start (the cycle of the event)");
        require_lanes(*machine, 6, [](uint32_t lane) { return 0x100 + 16 * lane + 3; }, what + "lds data");
    }
}

// ---- fence.sh, the sanitizer's missing-fence and race checks, live barriers ----

// fence.sh is admitted once its warp's last earlier access has reached the RAM: behind an sts
// of one round and one of more, behind an lds (before its register write), and with a TMA
// store of the stored words right after the fence. Also at a deeper port A.
TEST(Shmem, fence_waits_until_own_accesses_reach_ram) {
    for (const uint32_t d : {2u, 3u}) {
        auto profile = canonical_profile();
        profile.shmem_port_a_depth = d;
        const auto what = "D=" + std::to_string(d) + ": ";
        using Slices = std::vector<std::pair<uint64_t, uint64_t>>;
        const uint64_t t = issue_to_shmem_grant(profile, true);
        const uint64_t t_sts = t + 1;
        const uint64_t distance = alu_distance(profile);
        const uint64_t first = nanosm::fetch_to_issue; // the first instruction's issue
        // From an access's last grant to the fence's admission: at the RAM, then its count seen at zero.
        const uint64_t fence = d + 1 + nanosm::shmem_count_zero_to_issue;

        auto one = gmem_debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            mov r5, 0x777
            sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
            fence.sh
            mov r9, 1
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        one->run();
        const uint64_t s1 = first + 2 * distance + 1; // sread, shli, mov r5: the sts needs r5
        const uint64_t g1 = s1 + t_sts;
        require(issued_at(*one, 3 * 8) == std::vector<uint64_t>{s1} &&
                grants_of(*one) == std::vector<Grant>{{g1, "A-write", "simt", 0}},
            what + "one-round sts:" + describe(grants_of(*one)) + " | issues" + issue_log(*one));
        require(issued_at(*one, 4 * 8) == std::vector<uint64_t>{g1 + fence} &&
                issued_at(*one, 5 * 8) == std::vector<uint64_t>{g1 + fence + 1} &&
                refusals(*one, 0, fence_wait) == Slices{{s1 + 1, t_sts + fence - 1}},
            what + "one-round sts: fence.sh not admitted at c" +
                std::to_string(g1 + fence) + ", waits:" + describe(refusals(*one, 0, fence_wait)));

        auto two = gmem_debug_machine(profile, R"(
            sread r0, LANE_ID
            andi r1, r0, 7
            shri r2, r0, 3
            shli r1, r1, 2
            shli r2, r2, 6
            add r1, r1, r2
            mov r6, 0x222
            sts [r1 + 3072], r6 {pred=PT, stall=0, set=sb0, wait=-}
            fence.sh
            mov r9, 1
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        two->run();
        // sread, andi / shri, shli / shli, add (needs the second shli), mov r5: the sts needs r5.
        const uint64_t s2 = first + 4 * distance + 2;
        const uint64_t g2 = s2 + t_sts;
        require(issued_at(*two, 7 * 8) == std::vector<uint64_t>{s2} &&
                grants_of(*two) == std::vector<Grant>{{g2, "A-write", "simt", 0}, {g2 + 1, "A-write", "simt", 0}},
            what + "two-round sts:" + describe(grants_of(*two)) + " | issues" + issue_log(*two));
        require(issued_at(*two, 8 * 8) == std::vector<uint64_t>{g2 + 1 + fence} &&
                refusals(*two, 0, fence_wait) == Slices{{s2 + 1, t_sts + fence}},
            what + "two-round sts: fence.sh not admitted after its LAST round reached the RAM (c" +
                std::to_string(g2 + 1 + fence) + "), waits:" + describe(refusals(*two, 0, fence_wait)));

        auto load = gmem_debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            lds r6, [r0 + 256] {pred=PT, stall=0, set=sb0, wait=-}
            fence.sh
            mov r9, 1
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        const auto written = watch_registers(*load, {6});
        const uint64_t l = first + 2 * distance; // sread, shli: the lds needs r0
        const uint64_t gl = l + t;
        require(issued_at(*load, 2 * 8) == std::vector<uint64_t>{l} &&
                grants_of(*load) == std::vector<Grant>{{gl, "A-read", "simt", 0}},
            what + "lds:" + describe(grants_of(*load)) + " | issues" + issue_log(*load));
        require(issued_at(*load, 3 * 8) == std::vector<uint64_t>{gl + fence} &&
                refusals(*load, 0, fence_wait) == Slices{{l + 1, t + fence - 1}},
            what + "lds: fence.sh not admitted after its sample (c" + std::to_string(gl + fence) + ")");
        require(written.at(6).size() == 1 && written.at(6).front() > gl + d && load->read_reg(0, 5, 6) == 0x100 + 64 + 5,
            what + "lds: the fence waited for the RF write, or the lds read the wrong word");

        // The TMA's operand registers are written first, long before the TMA follows the fence.
        auto engine = gmem_debug_machine(profile, one_tma_operands(0) + R"(
            umov ur12, 4104
            sread r0, LANE_ID
            shli r0, r0, 2
            mov r5, 0x777
            sts [r0], r5 {pred=PT, stall=0, set=sb0, wait=-}
            fence.sh
            tma.store.1d [5120, ur8], [ur10], [ur11] {pred=PT, stall=0, set=sb1, wait=-}
        wait: mbar.try_wait p0, [ur12], 0
            bra.uni wait {pred=!p0, stall=0, set=-, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )", 1, one_tma_image(1024));
        engine->run(); // the sanitizer build: no missing-fence PANIC
        const uint64_t ge = first + 4 + 2 * distance + 1 + t_sts; // four umovs, then as in `one`
        const auto engine_stores = grants_of(*engine, "A-write");
        require(!engine_stores.empty() && engine_stores.front().cycle == ge &&
                issued_at(*engine, 8 * 8) == std::vector<uint64_t>{ge + fence} &&
                issued_at(*engine, 9 * 8) == std::vector<uint64_t>{ge + fence + 1},
            what + "the TMA store did not issue right behind the fence:" + describe(grants_of(*engine)) +
                " | issues" + issue_log(*engine));
        for (uint32_t i = 0; i < 256; ++i) {
            require(engine->read_gmem_u32(4 * i) == (i < 16 ? 0x777u : 0x100 + i), what + "TMA store word " + std::to_string(i));
        }
    }
}

// Sanitizer: an engine command accepted over bytes that the warp's own sts or lds has not yet
// taken to the RAM is a "missing fence.sh" PANIC, and the same program with fence.sh runs right.
// The bytes: a TMA store's source, a TMA's descriptor, a matmul's operand, a TMA load's target.
TEST(Shmem, missing_fence_panics) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    const auto machine = [&](const std::string& before, bool fenced, const std::string& command,
                             const std::function<void(std::vector<uint8_t>&)>& setup) {
        return gmem_debug_machine(profile, compile(before + (fenced ? "fence.sh\n" : "") + command + wait_on("ur4") +
            "halt\n", profile), 1, setup);
    };
    // The TMA's operands: ur10 (its buffer, at `shared`), ur11, ur8. ur4 is the mbar to wait on.
    const auto prologue = [](uint32_t shared) {
        return one_tma_operands(shared) + "umov ur4, 4104\nsread r20, LANE_ID\nshli r20, r20, 2\n";
    };
    const std::string tma_store = "tma.store.1d [5120, ur8], [ur10], [ur11]\n";
    const std::string tma_load = "tma.load.1d [ur10], [5120, ur8], [ur11]\n";

    // sts -> TMA store source.
    const auto store_source = prologue(0) + "mov r21, 7\nsts [r20], r21\n";
    expect_panic(*machine(store_source, false, tma_store, one_tma_image(1024)),
        {"reason=missing fence.sh: tma store #0 source bytes [0, 64) overlap this warp's earlier "
         "sts [r20], r21 (pc 56, issued cycle", "whose write has not reached the RAM; issue fence.sh between them",
            "inst='tma.store.1d [5120, ur8], [ur10], [ur11]"},
        "sts -> TMA store source");
    auto fenced = machine(store_source, true, tma_store, one_tma_image(1024));
    fenced->run();
    for (uint32_t i = 0; i < 256; ++i) {
        require(fenced->read_gmem_u32(4 * i) == (i < 16 ? 7u : 0x100 + i), "fenced TMA store word " + std::to_string(i));
    }

    // sts -> the descriptor, copied over one of zeros (invalid).
    const auto descriptor_copy = [](std::vector<uint8_t>& shmem) {
        write_tma_descriptor(shmem, 6144, plain_tma_1d(16));
        for (uint32_t i = 0; i < 16; ++i) write_u32(shmem, 5120 + 4 * i, 0);
        write_mbar(shmem, 4104, mbar_state(1, 0, 64));
    };
    const auto copy = prologue(1024) + "lds r21, [r20 + 6144]\nsts [r20 + 5120], r21\n";
    expect_panic(*machine(copy, false, tma_load, descriptor_copy),
        {"reason=missing fence.sh: tma #0 descriptor bytes [5120, 5184) overlap this warp's earlier "
         "sts [r20 + 5120], r21", "whose write has not reached the RAM"},
        "sts -> TMA descriptor");
    fenced = machine(copy, true, tma_load, descriptor_copy);
    fenced->run();
    for (uint32_t i = 0; i < 16; ++i) {
        require(fenced->read_shmem_u32(1024 + 4 * i) == 5 * i + 2, "the TMA with the copied descriptor, word " + std::to_string(i));
    }

    // sts -> mma.async on that tile.
    const auto dense = dense_one_bank_profile(5);
    expect_panic(*dense_mma_machine(dense, two_halves_sts),
        {"reason=missing fence.sh: mma.async #1 A operand bytes [0, 64) overlap this warp's earlier "
         "sts [r20], r21", "inst='mma.async.init.m32n64k8 [ur2], [ur0], [ur1]"},
        "sts -> mma.async");
    auto mma = dense_mma_machine(dense, two_halves_sts + "fence.sh\n");
    mma->run(10000);
    require(nanosm::bits_float(mma->read_reg(0, 0, 10)) == 16.0f, "the fenced MMA did not read the stored 2.0 halves");

    // lds -> TMA load over the words it reads.
    const auto read_then_load = prologue(0) + "lds r21, [r20]\n";
    expect_panic(*machine(read_then_load, false, tma_load, one_tma_image(1024)),
        {"reason=missing fence.sh: tma load #0 destination bytes [0, 64) overlap this warp's earlier "
         "lds r21, [r20] (pc 48, issued cycle", "whose read has not sampled the RAM; issue fence.sh between them"},
        "lds -> TMA load");
    fenced = machine(read_then_load, true, tma_load, one_tma_image(1024));
    fenced->run();
    require_lanes(*fenced, 21, [](uint32_t lane) { return 0x100 + lane; }, "the fenced lds (the old word)");
    for (uint32_t i = 0; i < 256; ++i) require(fenced->read_shmem_u32(4 * i) == 5 * i + 2, "the fenced TMA load");
}

// Sanitizer: another warp's sts or lds still on its way to the RAM when a TMA command over the
// same bytes is accepted is a race PANIC, not a missing fence. The control hands the words over
// through a barrier and runs clean.
TEST(Shmem, cross_warp_race) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    // The last of the TMA's operand umovs stalls, which places the accept inside warp 1's rounds.
    const auto two_warps = [](const std::string& access, const std::string& command) {
        return by_warp("other") + R"(
            umov ur10, 1024
            umov ur11, 4104
            umov ur8, 0 {pred=PT, stall=30, set=-, wait=-}
            )" + command + R"(
            umov ur4, 4104
        wait: mbar.try_wait p0, [ur4], 0
            bra.uni wait {pred=!p0, stall=0, set=-, wait=-}
            halt
        other: sread r20, LANE_ID
            shli r20, r20, 6
            mov r21, 0x66
        )" + access + R"(
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )";
    };
    // The TMA's accept lies between the rounds' first grant and the last round's landing.
    const auto under_way = [&](nanosm::Machine& machine, const std::string& message, const std::string& service) {
        const auto rounds = grants_of(machine, service);
        const auto accept = std::stoull(message.substr(message.find("cycle=") + 6));
        require(!rounds.empty() && rounds.front().cycle <= accept &&
                accept < rounds.back().cycle + profile.shmem_port_a_depth,
            "the TMA was not accepted while warp 1's access was under way (c" + std::to_string(accept) + "):" +
                describe(rounds));
    };
    auto machine = gmem_debug_machine(profile, two_warps("sts [r20 + 1024], r21 {pred=PT, stall=0, set=sb0, wait=-}",
        "tma.store.1d [5120, ur8], [ur10], [ur11] {pred=PT, stall=0, set=sb1, wait=-}"), 2, one_tma_image(1024));
    auto message = panic_of(*machine, "warp 1 sts vs warp 0 TMA store");
    require_mentions(message, {"warp=0", "reason=shmem race: tma store #0 source bytes [",
        "overlap warp 1's sts [r20 + 1024], r21 (pc", "whose write has not reached the RAM; order them with an mbar"},
        "cross-warp sts vs TMA store");
    under_way(*machine, message, "A-write");
    machine = gmem_debug_machine(profile, two_warps("lds r22, [r20 + 1024] {pred=PT, stall=0, set=sb0, wait=-}",
        "tma.load.1d [ur10], [5120, ur8], [ur11]"), 2, one_tma_image(1024));
    message = panic_of(*machine, "warp 1 lds vs warp 0 TMA load");
    require_mentions(message, {"warp=0", "reason=shmem race: tma load #0 destination bytes [",
        "overlap warp 1's lds r22, [r20 + 1024] (pc", "whose read has not sampled the RAM; order them with an mbar"},
        "cross-warp lds vs TMA load");
    under_way(*machine, message, "A-read");

    auto handoff = gmem_debug_machine(profile, by_warp("producer") + one_tma_operands(1024) + R"(
            umov ur4, 4104
            umov ur5, 4112
        ready: mbar.try_wait p0, [ur5], 0
            bra.uni ready {pred=!p0, stall=0, set=-, wait=-}
            tma.store.1d [5120, ur8], [ur10], [ur11] {pred=PT, stall=0, set=sb1, wait=-}
        stored: mbar.try_wait p0, [ur4], 0
            bra.uni stored {pred=!p0, stall=0, set=-, wait=-}
            halt
        producer: sread r20, LANE_ID
            shli r20, r20, 6
            mov r21, 0x66
            umov ur5, 4112
            sts [r20 + 1024], r21 {pred=PT, stall=0, set=sb0, wait=-}
            mbar.arrive [ur5]
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )", 2, [](std::vector<uint8_t>& shmem) {
            one_tma_image(1024)(shmem);
            write_mbar(shmem, 4112, mbar_state(1, 1));
        });
    handoff->run();
    for (uint32_t i = 0; i < 256; ++i) {
        require(handoff->read_gmem_u32(4 * i) == (i % 16 == 0 ? 0x66u : 0x100 + 256 + i), "handoff word " + std::to_string(i));
    }
}

// A read over a read never PANICs: an lds still in flight when a matmul reading the same words
// is accepted, and an lds that has not sampled when a TMA store of its words is accepted. Both
// run, and the timing shows that the lds was in flight at the accept.
TEST(Shmem, read_read_overlap_is_clean) {
    const auto dense = dense_one_bank_profile(5);
    auto mma = dense_mma_machine(dense, "sread r20, LANE_ID\nshli r20, r20, 2\nlds r21, [r20]\n");
    mma->run(10000);
    const auto reads = grants_of(*mma, "A-read");
    const auto accept = issued_at(*mma, 7 * 8);
    require(reads.size() >= 16 && accept.size() == 1 && reads[15].cycle + dense.shmem_port_a_depth > accept.front(),
        "the lds was not still in flight when the MMA was accepted:" + describe(reads));
    require(nanosm::bits_float(mma->read_reg(0, 0, 10)) == 8.0f && mma->read_reg(0, 3, 21) == 0x3c003c00u,
        "lds + MMA read/read results");

    const auto& profile = canonical_profile();
    auto store = gmem_debug_machine(profile, one_tma_operands(0) + R"(
        umov ur4, 4104
        sread r20, LANE_ID
        shli r20, r20, 2
        lds r21, [r20] {pred=PT, stall=0, set=sb0, wait=-}
        tma.store.1d [5120, ur8], [ur10], [ur11] {pred=PT, stall=0, set=sb1, wait=-}
    wait: mbar.try_wait p0, [ur4], 0
        bra.uni wait {pred=!p0, stall=0, set=-, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )", 1, one_tma_image(1024));
    store->run();
    const auto lds = grant_cycles(*store, "A-read", "simt");
    require(lds.size() == 1 && lds[0] + profile.shmem_port_a_depth > issued_at(*store, 7 * 8).at(0),
        "the lds had sampled before the TMA store's accept:" + describe(grants_of(*store, "A-read")));
    for (uint32_t i = 0; i < 256; ++i) require(store->read_gmem_u32(4 * i) == 0x100 + i, "lds + TMA store word");
    require(store->read_reg(0, 7, 21) == 0x100 + 7, "lds + TMA store: the lds");
}

// Sanitizer: a live barrier's bytes are for barrier instructions only. An sts onto one, a TMA
// load placed over one (made by mbar.init or declared by the launch) and a second mbar.init of
// one PANIC. An sts before the mbar.init is legal.
TEST(Shmem, live_mbar_opacity) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    // The mbar's address is ur4, and ur2r copies it into r4 for the lanes' addresses.
    const std::string lanes = R"(
        sread r20, LANE_ID
        shli r20, r20, 2
        ur2r r4, ur4
        add r20, r20, r4
        mov r21, 9
    )";
    const std::string placement = one_tma_operands(1024) + "umov ur4, 4104\numov ur5, 1032\nmbar.init [ur5], 1\n";
    const std::string load = "tma.load.1d [ur10], [5120, ur8], [ur11]\n" + wait_on("ur4") + "halt\n";
    // Warp 0 loads over the declared mbar after a delay, while warp 1 spins on it.
    std::string declared_load = by_warp("waiter") + "mov r20, 0\n";
    for (int i = 0; i < 8; ++i) declared_load += "addi r20, r20, 1\n";
    declared_load += one_tma_operands(1024) + "umov ur4, 4104\ntma.load.1d [ur10], [5120, ur8], [ur11]\n" +
        wait_on("ur4", "loaded") + "halt\nwaiter:\numov ur1, 1032\n" + wait_on("ur1", "spin") + "halt\n";
    struct Case {
        std::string what;
        std::string program;
        uint32_t warps;
        std::function<void(std::vector<uint8_t>&)> setup;
        std::vector<uint32_t> declared;
        std::vector<std::string> needles;
    };
    const std::vector<Case> cases = {
        {"sts onto a live mbar", "umov ur4, 4160\nmbar.init [ur4], 1\n" + lanes + "sts [r20], r21\nhalt\n", 1, {}, {},
            {"reason=live mbar opacity: sts writes bytes [4160, 4168) of the live mbar [4160, 4168) "
             "(mbar.init by warp 0 pc 8 at cycle ",
                "until kernel end only mbar operations may touch it", "inst='sts [r20], r21"}},
        {"TMA placement over a live mbar", placement + "fence.sh\n" + load, 1, one_tma_image(64), {},
            {"mbar address=1032 reason=live mbar opacity: tma load #0 placement writes bytes "
             "[1032, 1040) of the live mbar [1032, 1040) (mbar.init by warp 0 pc 40 at cycle "}},
        {"TMA load over an mbar.init in flight", placement + load, 1, one_tma_image(64), {},
            {"reason=missing fence.sh: tma load #0 destination bytes [1032, 1040) overlap this warp's "
             "earlier mbar.init [ur5], 1 (pc 40"}},
        {"TMA load over a launch-declared mbar with a live waiter", declared_load, 2,
            [](std::vector<uint8_t>& shmem) {
                write_mbar(shmem, 1032, mbar_state(1, 1));
                one_tma_image(64)(shmem);
            },
            {1032},
            {"reason=live mbar opacity: tma load #0 placement writes bytes [1032, 1040) of the live mbar [1032, 1040) "
             "(declared by the launch image)"}},
        {"mbar.init over a live mbar", "umov ur4, 4160\nmbar.init [ur4], 1\nmbar.init [ur4], 2\nhalt\n", 1, {}, {},
            {"reason=mbar.init over the live mbar [4160, 4168) (mbar.init by warp 0 pc 8 at cycle ",
                "(v0 has no mbar.inval: an mbar is initialized once per kernel)", "inst='mbar.init [ur4], 2"}},
    };
    for (const auto& c : cases) {
        auto machine = gmem_debug_machine(profile, compile(c.program, profile), c.warps, c.setup, c.declared);
        const auto message = panic_of(*machine, c.what);
        for (const auto& needle : c.needles) require_mentions(message, {needle}, c.what);
    }
    auto repurpose = gmem_debug_machine(
        profile, compile("umov ur4, 4160\n" + lanes + "sts [r20], r21\nmbar.init [ur4], 1\nhalt\n", profile));
    repurpose->run();
    const auto state = repurpose->read_mbar_state(4160);
    require(state.valid && state.expected == 1 && repurpose->read_shmem_u32(4168) == 9,
        "an sts before the mbar.init did not land, or the init did not land after it");
}

// ---- The two sides: queues, collect and serve stages ----

// A warp's stores and an mbar.arrive issued back to back, with no wait at issue, reach the
// memory in issue order: the stores' rounds, then the arrival's update.
TEST(Shmem, write_side_keeps_a_warps_order) {
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        mov r5, 1
        mov r7, 2
        mov r8, 3
        umov ur4, 4160
        shli r0, r0, 2
        sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
        sts [r0 + 256], r7 {pred=PT, stall=0, set=sb0, wait=-}
        sts [r0 + 256], r8 {pred=PT, stall=0, set=sb0, wait=-}
        mbar.arrive [ur4]
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )", 1, {{4160, mbar_state(1, 1)}});
    machine->run();
    const auto log = " | issues" + issue_log(*machine);
    const auto s = issued_at(*machine, 6 * 8).at(0);
    for (uint32_t k = 1; k < 4; ++k) {
        require_eq(issued_at(*machine, (6 + k) * 8), std::vector<uint64_t>{s + k},
            "the issue of instruction " + std::to_string(k) + " after the first sts (back to back)", log);
    }
    require(refusals(*machine, 0, "ordered behind own access").empty(), "a write waited behind the warp's writes" + log);
    const auto writes = grants_of(*machine, "A-write");
    const auto reads = grants_of(*machine, "A-read");
    require(writes.size() == 4 && writes[0].client == "simt" && writes[1].client == "simt" &&
            writes[2].client == "simt" && writes[3].client == "rmw" && writes[0].cycle < writes[1].cycle &&
            writes[1].cycle < writes[2].cycle && reads.size() == 1 && reads[0].client == "rmw" &&
            reads[0].cycle > writes[2].cycle,
        "the stores and the arrive did not reach the memory in issue order:" + describe(grants_of(*machine)) + log);
    require_lanes(shmem_lanes(*machine, 256), 3, "the last store's word");
    const auto state = machine->read_mbar_state(4160);
    require(state.phase && state.remaining == 1, "the arrive did not complete the phase");
}

// An sts whose address and data registers share a register-file bank: qtxc inserts no copy,
// the collect stage reads the two on consecutive cycles, and the store completes cleanly.
TEST(Shmem, sts_registers_in_one_bank) {
    const auto& profile = canonical_profile();
    const auto program = qtx_program("sts [r0 + 64], r6\nhalt\n", profile);
    require(program.copies == 0 && program.warnings.empty(), "qtxc copied an sts's register into another bank");
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        mov r6, 9
        shli r0, r0, 2
        sts [r0 + 64], r6 {pred=PT, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )");
    machine->run();
    const auto i = issued_at(*machine, 3 * 8).at(0);
    const auto address = rf_events(*machine, "RF read", 0);
    const auto data = rf_events(*machine, "RF read", 6);
    require(std::count(address.begin(), address.end(), i + 3) == 1 && std::count(data.begin(), data.end(), i + 4) == 1,
        "the collect stage did not read the address and the data one after the other" + issue_log(*machine));
    const auto writes = grants_of(*machine, "A-write");
    require(writes.size() == 1 && writes[0].cycle == i + issue_to_shmem_grant(profile, true) + 1,
        "the store was not granted after both staged reads:" + describe(writes));
    require_lanes(shmem_lanes(*machine, 64), 9, "sts data");
}

// A later writer of an sts's data or of an lds's address waits on the access's read depbar
// alone (qtxc). On the machine it issues before the access is granted, and the access still
// uses the old value.
TEST(Shmem, writer_of_a_queued_source_waits) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread %a, LANE_ID
        shli %a, %a, 2
        mov %v, 7
        sts [%a + 256], %v
        mov %v, 8
        lds %x, [%a + 512]
        addi %a, %a, 64
        halt
    )";
    const auto program = qtx_program(source, profile);
    const auto& code = program.instructions;
    require(code.size() == 8 && code[3].opcode == nanosm::Opcode::sts && code[5].opcode == nanosm::Opcode::lds,
        "unexpected code from qtxc");
    for (const auto index : {3, 5}) {
        const auto& control = code[index].control;
        require(control.read_depbar < 6 && control.set_depbar < 6 && control.read_depbar != control.set_depbar,
            "the sts / lds does not name a read depbar beside its own");
    }
    require(code[4].control.wait_mask == 1u << code[3].control.read_depbar,
        "the writer of the sts's data does not wait on the read depbar alone");
    require(code[6].control.wait_mask == 1u << code[5].control.read_depbar,
        "the writer of the lds's address does not wait on the read depbar alone");

    const auto kernel = compile(source, profile);
    auto machine = debug_machine(profile, kernel);
    machine->run();
    const auto log = issue_log(*machine);
    const auto store = grant_cycles(*machine, "A-write", "simt");
    const auto load = grant_cycles(*machine, "A-read", "simt");
    require(store.size() == 1 && issued_at(*machine, 4 * 8).at(0) < store[0],
        "the writer of the sts's data did not issue before the store was granted" + log);
    require(load.size() == 1 && issued_at(*machine, 6 * 8).at(0) < load[0],
        "the writer of the lds's address did not issue before the load was granted" + log);
    const auto x = number_of(kernel.register_names, "x");
    const auto a = number_of(kernel.register_names, "a");
    require_lanes(shmem_lanes(*machine, 256), 7, "the store's data (as issued)");
    require_lanes(*machine, x, [](uint32_t lane) { return 0x100 + 128 + lane; }, "the load's word (from its address as issued)");
    require_lanes(*machine, a, [](uint32_t lane) { return 4 * lane + 64; }, "the addi");
}

// Sanitizer: a write to a queued sts's data register before the collect stage has read it is
// a PANIC.
TEST(Shmem, write_before_the_collect_read_panics) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        mov r5, 7
        shli r0, r0, 2
        sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
        mov r5, 8 {pred=PT, stall=0, set=-, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )");
    expect_panic(*machine, {"RF WAR hazard: pending reader of r5"}, "a write before the collect stage's read");
}

// A queued sts or lds whose lanes are all off makes no register read and no access, and gives
// back what it took at issue: its queue entry, its depbar and read depbar, and its warp's
// counts for the order of its accesses and for fence.sh.
TEST(Shmem, masked_off_queued_instruction_gives_back) {
    auto one_entry = canonical_profile();
    one_entry.shmem_write_queue_entries = 1;
    const std::string head = R"(
        sread r0, LANE_ID
        mov r5, 7
        shli r0, r0, 2
        sts [r0 + 256], r5 {pred=!PT, stall=0, set=sb0, read=sb2, wait=-}
    )";
    {
        auto machine = debug_machine(one_entry, head + R"(
            sts [r0 + 512], r5 {pred=PT, stall=0, set=sb1, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2}
        )");
        std::map<uint64_t, std::pair<uint32_t, uint32_t>> bars; // depbars sb0 and sb2 in each cycle
        while (!machine->done()) {
            tick_capped(*machine);
            bars[machine->cycle()] = {machine->depbar_value(0, 0), machine->depbar_value(0, 2)};
        }
        const auto s = issued_at(*machine, 3 * 8).at(0);
        require_eq(issued_at(*machine, 4 * 8), std::vector<uint64_t>{s + 2},
            "the next sts's issue (the masked-off sts's queue entry given back at its issue + 1)", issue_log(*machine));
        require_eq(refusals(*machine, 0, "write queue full"), std::vector<std::pair<uint64_t, uint64_t>>{{s + 1, 1}},
            "the next sts refused for the write queue (start, cycles)", issue_log(*machine));
        require_eq(bars.at(s + 1), std::pair<uint32_t, uint32_t>{1, 1}, "the masked-off sts's sb0 and sb2 at issue + 1");
        require_eq(bars.at(s + 2), std::pair<uint32_t, uint32_t>{0, 0},
            "the masked-off sts's sb0 and sb2 at issue + 2 (given back at issue + 1)");
        const auto writes = grants_of(*machine, "A-write");
        require(writes.size() == 1 && writes[0].cycle > s + 2, "the masked-off sts made an access:" + describe(writes));
        // (the image's word w holds 0x100 + w)
        require_lanes(shmem_lanes(*machine, 256), [](uint32_t lane) { return 0x100 + 64 + lane; },
            "the masked-off sts's words, unwritten");
        require_lanes(shmem_lanes(*machine, 512), 7, "the next sts's data");
    }
    for (const std::string& behind : {std::string("lds r6, [r0 + 512] {pred=PT, stall=0, set=sb1, wait=-}"),
             std::string("fence.sh")}) {
        auto machine = debug_machine(canonical_profile(), head + behind + "\nhalt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2}\n");
        machine->run();
        const auto s = issued_at(*machine, 3 * 8).at(0);
        require_eq(issued_at(*machine, 4 * 8), std::vector<uint64_t>{s + 2 + nanosm::shmem_count_zero_to_issue},
            "the issue of '" + behind + "' (once the masked-off sts's counts are seen at zero)", ":" + issue_log(*machine));
        require(grant_cycles(*machine, "A-write", "simt").empty(), "the masked-off sts made an access");
    }
    {
        auto machine = debug_machine(canonical_profile(), R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            lds r6, [r0 + 512] {pred=!PT, stall=0, set=sb0, read=sb2, wait=-}
            mov r0, 1 {pred=PT, stall=0, set=-, wait=sb2}
            halt {pred=PT, stall=0, set=-, wait=sb0|sb2}
        )");
        std::map<uint64_t, std::pair<uint32_t, uint32_t>> bars;
        while (!machine->done()) {
            tick_capped(*machine);
            bars[machine->cycle()] = {machine->depbar_value(0, 0), machine->depbar_value(0, 2)};
        }
        const auto s = issued_at(*machine, 2 * 8).at(0);
        require_eq(bars.at(s + 1), std::pair<uint32_t, uint32_t>{1, 1}, "the masked-off lds's sb0 and sb2 at issue + 1");
        require_eq(bars.at(s + 2), std::pair<uint32_t, uint32_t>{0, 0},
            "the masked-off lds's sb0 and sb2 at issue + 2 (given back at issue + 1)");
        require_eq(issued_at(*machine, 3 * 8), std::vector<uint64_t>{s + 2 + nanosm::depbar_zero_to_issue},
            "the issue of the writer of the masked-off lds's address (the cycle after sb2 is zero)", issue_log(*machine));
        require(grant_cycles(*machine, "A-read", "simt").empty(), "the masked-off lds made an access");
    }
}

// Trace only: a masked-off sts dropped while the collect stage is busy is not counted as a
// queue head waiting, and a depbar lowered by a drop and raised by an issue in one cycle is
// traced last with its next value.
TEST(Shmem, trace_of_a_dropped_entry) {
    const auto& profile = canonical_profile();
    for (const std::string pred : {"!PT", "PT"}) {
        auto machine = debug_machine(profile, R"(
            sread r0, LANE_ID
            mov r5, 7
            shli r0, r0, 2
            sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 512], r5 {pred=)" + pred + R"(, stall=0, set=sb0, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        machine->run();
        const auto s = issued_at(*machine, 3 * 8).at(0);
        require_eq(issued_at(*machine, 4 * 8), std::vector<uint64_t>{s + 1}, "the second store's issue (back to back)");
        const auto waits = machine->trace().summary().shmem_write_head_waits;
        require(pred == "PT" ? waits != 0 : waits == 0,
            "write head waits " + std::to_string(waits) + " with the second store's pred=" + pred);
    }
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        shli r0, r0, 2
        lds r6, [r0 + 512] {pred=!PT, stall=0, set=sb0, wait=-}
        lds r7, [r0 + 516] {pred=PT, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )");
    std::map<uint64_t, uint32_t> sb0;
    while (!machine->done()) {
        tick_capped(*machine);
        sb0[machine->cycle()] = machine->depbar_value(0, 0);
    }
    const auto s = issued_at(*machine, 2 * 8).at(0);
    require_eq(issued_at(*machine, 3 * 8), std::vector<uint64_t>{s + 1}, "the second lds's issue (the drop's cycle)",
        issue_log(*machine));
    require_eq(sb0.at(s + 2), 1, "sb0 after the drop's cycle");
    std::optional<std::string> last;
    for (const auto& event : events_named(*machine, "depbar sb0")) {
        if (event.start_cycle == s + 1) last = event.detail;
    }
    require_eq(last, "value=1", "the trace's last sb0 value in the drop's cycle");
}

// A read depbar counts every access that names it, as a set depbar does: stores issued back
// to back raise both counters past one, and both are zero when the run ends. The writer of the
// stores' data waits on the read depbar and issues before the last store completes.
TEST(Shmem, read_depbar_counts_each_queued_access) {
    const auto& profile = canonical_profile();
    std::string body = R"(
        sread r0, LANE_ID
        mov r5, 7
        shli r0, r0, 2
    )";
    for (uint32_t k = 0; k < 6; ++k) {
        body += "sts [r0 + " + std::to_string(256 + 64 * k) + "], r5 {pred=PT, stall=0, set=sb0, read=sb1, wait=-}\n";
    }
    body += "mov r5, 8 {pred=PT, stall=0, set=-, wait=sb1}\nhalt {pred=PT, stall=0, set=-, wait=sb0|sb1}\n";
    auto machine = debug_machine(profile, body);
    uint32_t most_set = 0;
    uint32_t most_read = 0;
    while (!machine->done()) {
        tick_capped(*machine);
        most_set = std::max(most_set, machine->depbar_value(0, 0));
        most_read = std::max(most_read, machine->depbar_value(0, 1));
    }
    require(most_set > 1 && most_read > 1, "the counters did not count each queued store (sb0 " +
        std::to_string(most_set) + ", sb1 " + std::to_string(most_read) + ")");
    require(machine->depbar_value(0, 0) == 0 && machine->depbar_value(0, 1) == 0, "a counter left raised");
    const auto stores = grant_cycles(*machine, "A-write", "simt");
    require(stores.size() == 6 && issued_at(*machine, 9 * 8).at(0) < stores.back() + profile.shmem_port_a_depth,
        "the writer of the stores' data did not issue before the last store completed:" + describe(grants_of(*machine)) +
            issue_log(*machine));
    for (uint32_t k = 0; k < 6; ++k) require_lanes(shmem_lanes(*machine, 256 + 64 * k), 7, "store data");
}

// A masked sts samples its predicate the cycle after its issue: a setp at qtxc's distance
// before it takes effect, so the odd lanes store and the even lanes do not.
TEST(Shmem, predicate_sampled_at_issue_plus_one) {
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, R"(
        sread r1, LANE_ID
        mov r5, 7
        andi r2, r1, 1
        shli r1, r1, 2
        setp.ne.u32 p1, r2, 0 {pred=PT, stall=6, set=-, wait=-}
        sts [r1 + 256], r5 {pred=p1, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )");
    machine->run();
    require_eq(issued_at(*machine, 5 * 8).at(0), issued_at(*machine, 4 * 8).at(0) + 6,
        "the masked sts's issue (the setp's stall count after the setp)", issue_log(*machine));
    // (the image's word w holds 0x100 + w)
    require_lanes(shmem_lanes(*machine, 256), [](uint32_t lane) { return lane % 2 == 1 ? 7u : 0x100 + 64 + lane; },
        "the sts under the setp's predicate");
}

// fence.sh behind a store that still waits in the write queue behind a long one: the fence is
// admitted once the queued store's round has reached the RAM.
TEST(Shmem, fence_with_a_queued_store) {
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, R"(
        sread r0, LANE_ID
        mov r5, 7
        shli r1, r0, 6
        shli r0, r0, 2
        sts [r1 + 8], r5 {pred=PT, stall=0, set=sb0, wait=-}
        sts [r0 + 2048], r5 {pred=PT, stall=0, set=sb0, wait=-}
        fence.sh
        mov r9, 1
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )");
    machine->run();
    const auto stores = grant_cycles(*machine, "A-write", "simt");
    require_eq(stores.size(), 17, "store rounds (X's and Y's)", ":" + describe(grants_of(*machine)));
    const auto gy = stores.back();
    const auto y = issued_at(*machine, 5 * 8).at(0);
    require(gy == stores.front() + 16 && gy > y + issue_to_shmem_grant(profile, true),
        "Y was not granted after X's last round, or did not wait:" + describe(grants_of(*machine)));
    require_eq(issued_at(*machine, 6 * 8),
        std::vector<uint64_t>{gy + profile.shmem_port_a_depth + 1 + nanosm::shmem_count_zero_to_issue},
        "fence.sh's admission (after the queued store reached the RAM)", issue_log(*machine));
    require_lanes(shmem_lanes(*machine, 8, 64), 7, "X's store data");
    require_lanes(shmem_lanes(*machine, 2048), 7, "Y's store data");
}

// A store serviced in the cycle the warp's next store issues: the load behind the two is held
// until the second store is serviced.
TEST(Shmem, load_waits_through_a_one_to_one_write_count) {
    const auto& profile = canonical_profile();
    const auto t = issue_to_shmem_grant(profile, true) + 1;
    std::string body = R"(
        sread r0, LANE_ID
        mov r5, 7
        shli r0, r0, 2
        sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
    )";
    for (uint32_t i = 1; i < t; ++i) body += "mov r" + std::to_string(8 + i) + ", 1\n";
    body += R"(
        sts [r0 + 512], r5 {pred=PT, stall=0, set=sb1, wait=-}
        lds r6, [r0 + 512] {pred=PT, stall=0, set=sb2, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2}
    )";
    auto machine = debug_machine(profile, body);
    machine->run();
    const auto stores = grant_cycles(*machine, "A-write", "simt");
    const uint32_t second = 8 * (3 + t); // the second sts's pc
    require(stores.size() == 2 && issued_at(*machine, second) == std::vector<uint64_t>{stores[0]},
        "the second sts did not issue in the cycle the first was serviced; re-derive the test" + issue_log(*machine));
    require_eq(issued_at(*machine, second + 8),
        std::vector<uint64_t>{stores[1] + 1 + nanosm::shmem_count_zero_to_issue},
        "the lds's admission (after the second sts's grant)", issue_log(*machine));
    require_lanes(*machine, 6, 7, "the lds after the second sts");
}

// A try_wait behind its own warp's mbar.arrive is admitted after the arrival's write grant,
// and its probe sees the completed phase: it succeeds at once, with no sleep.
TEST(Shmem, try_wait_behind_its_warps_arrive) {
    const auto& profile = canonical_profile();
    auto machine = debug_machine(profile, R"(
        umov ur4, 4160
        mbar.arrive [ur4]
        mbar.try_wait p0, [ur4], 0
        halt
    )", 1, {{4160, mbar_state(1, 1)}});
    machine->run();
    const auto rmws = grant_cycles(*machine, "A-write", "rmw");
    require(rmws.size() == 1 &&
            issued_at(*machine, 2 * 8) == std::vector<uint64_t>{rmws[0] + 1 + nanosm::shmem_count_zero_to_issue},
        "the try_wait was not admitted once the arrive's write grant was seen" + issue_log(*machine));
    const auto probes = grant_cycles(*machine, "A-read", "probe");
    require(probes.size() == 1 && probes[0] + profile.shmem_port_a_depth > rmws[0] + profile.shmem_port_a_depth,
        "the probe sampled before the arrive's write reached the RAM");
    const auto& summary = machine->trace().summary();
    require(summary.mbar_immediate_successes == 1 && summary.mbar_sleeps == 0, "the try_wait did not succeed at once");
}

// A full queue refuses issue, and only that warp: warp 0's loads fill a short
// shared-memory read queue or LSU queue, and warp 1's arithmetic (held back
// by a stall count until then) issues in a cycle warp 0 is refused in.
namespace {

struct FullQueueCase {
    std::string unit;
    uint32_t nanosm::DeviceProfile::*queue_entries;
    uint32_t entries;
    std::string load; // the opcode
    uint32_t shift;   // load k of lane l reads 2^shift x l + 4 (k + 1)
    std::string reason;
    uint64_t nanosm::TraceSummary::*counter;
    uint32_t (*word)(uint32_t lane, uint32_t k); // what load k gives lane l
};

void PrintTo(const FullQueueCase& c, std::ostream* out) {
    *out << c.unit;
}

class FullQueue : public ::testing::TestWithParam<FullQueueCase> {};

} // namespace

TEST_P(FullQueue, refuses_only_its_warp) {
    const auto& c = GetParam();
    auto profile = canonical_profile();
    profile.*c.queue_entries = c.entries;
    std::string loads;
    for (uint32_t k = 0; k < 5; ++k) {
        loads += c.load + " r" + std::to_string(3 + k) + ", [r0 + " + std::to_string(4 * (k + 1)) +
            "] {pred=PT, stall=0, set=sb" + std::to_string(k) + ", wait=-}\n";
    }
    std::string movs = "math: mov r22, 0 {pred=PT, stall=20, set=-, wait=-}\n";
    for (uint32_t k = 0; k < 40; ++k) movs += "mov r" + std::to_string(10 + k % 12) + ", " + std::to_string(k) + "\n";
    const auto text = R"(
        usread ur9, WARP_ID
        ur2r r29, ur9
        setp.eq.u32 p6, r29, 1
        bra.uni math {pred=p6, stall=0, set=-, wait=-}
        sread r0, LANE_ID
        shli r0, r0, )" + std::to_string(c.shift) + "\n" + loads +
        "halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2|sb3|sb4}\n" + movs + "halt\n";
    auto machine = c.unit == "lsu" ? gmem_debug_machine(profile, text, 2) : debug_machine(profile, text, 2);
    machine->run();
    const auto refused = refusals(*machine, 0, c.reason);
    require(!refused.empty() && machine->trace().summary().*c.counter != 0,
        "warp 0 was never refused for '" + c.reason + "'" + issue_log(*machine));
    uint64_t during = 0; // issues of warp 1's movs (only warp 1 runs them) while warp 0 is refused
    for (uint32_t k = 0; k < 40; ++k) {
        for (const auto cycle : issued_at(*machine, 104 + 8 * k)) {
            for (const auto& [first, cycles] : refused) {
                if (cycle >= first && cycle < first + cycles) ++during;
            }
        }
    }
    require(during != 0, "warp 1 issued nothing while warp 0 was refused:" + describe(refused) + issue_log(*machine));
    for (uint32_t k = 0; k < 5; ++k) {
        require_lanes(*machine, 3 + k, [&](uint32_t lane) { return c.word(lane, k); }, c.load + " data");
    }
}

INSTANTIATE_TEST_SUITE_P(Unit, FullQueue,
    ::testing::Values(
        FullQueueCase{"shmem", &nanosm::DeviceProfile::shmem_read_queue_entries, 2, "lds", 6, "read queue full",
            &nanosm::TraceSummary::shmem_read_queue_full,
            [](uint32_t lane, uint32_t k) { return 0x100 + 16 * lane + 1 + k; }},
        FullQueueCase{"lsu", &nanosm::DeviceProfile::lsu_queue_entries, 1, "ldg", 2, "LSU queue full",
            &nanosm::TraceSummary::lsu_queue_full_cycles,
            [](uint32_t lane, uint32_t k) { return 5 * (lane + 1 + k) + 2; }}),
    [](const auto& info) { return info.param.unit; });

// What qtxc's arrival rule leans on: the machine takes a warp's shared reads before its
// arrival. One warp loads and arrives at once, the other wakes and stores over the words, and
// the loaded registers hold the old words. Swept over read latency, bank spread and probe.
TEST(Shmem, an_arrival_after_an_lds_lets_another_warp_overwrite_what_it_read) {
    for (const auto& [latency, stride, probe] : std::vector<std::tuple<uint32_t, uint32_t, std::string>>{
             {2, 4, "try_wait"}, {32, 4, "try_wait"}, {2, 64, "try_wait"}, {32, 64, "try_wait"},
             {2, 4, "test_wait"}, {32, 4, "test_wait"}, {2, 64, "test_wait"}, {32, 64, "test_wait"}}) {
        const std::string source = R"(
        usread ur0, WARP_ID
        sread r0, LANE_ID
        shli r1, r0, 2
        shli r5, r0, )" + std::to_string(stride == 4 ? 2 : 6) + R"(
        umov ur1, 192
        usetp.ne.u32 p1, ur0, 0
@p1     bra.uni WRITER
        lds r2, [r5 + 1024]
        mbar.arrive [ur1]
        addi r3, r1, 8192
        stg [r3], r2
        halt
WRITER:
        mov r4, 77
FREE:   mbar.)" + probe + R"( p0, [ur1], 0
@!p0    bra.uni FREE
        sts [r5 + 1024], r4
        halt
)";
        auto profile = canonical_profile();
        profile.shmem_read_latency_cycles = latency;
        nanosm::validate_device_profile(profile);
        const auto what = "shmem.read_latency_cycles " + std::to_string(latency) + ", stride " +
            std::to_string(stride) + ", " + probe + ": ";
        const auto kernel = compile(source, profile);
        const auto pc_of = [&](nanosm::Opcode opcode) {
            for (std::size_t index = 0; index < kernel.words.size(); ++index) {
                if (nanosm::decode(kernel.words[index]).opcode == opcode) return static_cast<uint32_t>(8 * index);
            }
            throw std::runtime_error("no " + opcode_name(opcode) + " in the kernel");
        };
        const auto lds_pc = pc_of(nanosm::Opcode::lds);
        const auto arrive_pc = pc_of(nanosm::Opcode::mbar_arrive);
        const auto sts_pc = pc_of(nanosm::Opcode::sts);
        const auto lds = nanosm::decode(kernel.words[lds_pc / 8]).control;
        require(lds.set_depbar < 6 && (nanosm::decode(kernel.words[arrive_pc / 8]).control.wait_mask >> lds.set_depbar & 1) == 0,
            what + "the arrival waits for the lds's counter");

        auto launch = launch_warps(2);
        auto& shmem = image_bytes(launch.test_shmem, 2048);
        write_mbar(shmem, 192, mbar_state(1, 1));
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(shmem, 1024 + stride * lane, 7);
        image_bytes(launch.gmem_image, 8192 + 64);
        nanosm::Machine machine(profile, kernel, std::move(launch), nanosm::TraceOptions{.timeline = true});
        std::optional<uint64_t> landed;
        bool raised = false;
        while (!machine.done()) {
            tick_capped(machine);
            const auto value = machine.depbar_value(0, lds.set_depbar);
            if (value != 0) raised = true;
            if (raised && value == 0 && !landed.has_value()) landed = machine.cycle();
        }
        require(landed.has_value(), what + "the lds's counter never came down");
        const auto lds_issue = warp_issue_cycles(machine, 0, lds_pc);
        const auto arrive_issue = warp_issue_cycles(machine, 0, arrive_pc);
        const auto sts_issue = warp_issue_cycles(machine, 1, sts_pc);
        require(lds_issue.size() == 1 && arrive_issue.size() == 1 && sts_issue.size() == 1,
            what + "the lds, the arrival and the sts issue once each");
        require_lanes(gmem_lanes(machine, 8192), 7u, what + "the words warp 0 loaded");
        require_lanes(shmem_lanes(machine, 1024, stride), 77u, what + "the words at the end");
        require(arrive_issue[0] < *landed, what + "the arrival issued at c" + std::to_string(arrive_issue[0]) +
            ", after the lds's counter came down at c" + std::to_string(*landed));
    }
}
