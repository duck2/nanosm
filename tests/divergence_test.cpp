// Divergence: ssy, the divergent bra (@p bra), sync, the active mask and the divergence stack,
// in the machine and as qtxc writes them for a kernel's per-lane branches. Also masked
// instructions (@p / @!p) and every kind of writer under a partial active mask.
#include "test_support.hpp"

using namespace nanosm_test;

namespace {

// One warp's run, ticked by hand: the divergence stack's peak depth and the
// warp's active mask each time it changed (starting with the launch's).
struct DivergentRun {
    std::unique_ptr<nanosm::Machine> machine;
    uint32_t peak_depth = 0;
    std::vector<uint64_t> masks;
};

DivergentRun run_divergent(const nanosm::Kernel& kernel, const std::function<void(nanosm::Launch&)>& setup = {}) {
    auto launch = launch_warps(1);
    image_bytes(launch.gmem_image, 4096);
    image_bytes(launch.test_shmem, 8192);
    if (setup) setup(launch);
    DivergentRun run;
    run.machine = std::make_unique<nanosm::Machine>(canonical_profile(), kernel, std::move(launch),
        nanosm::TraceOptions{.timeline = true});
    run.masks.push_back(run.machine->active_mask(0));
    while (!run.machine->done()) {
        tick_capped(*run.machine);
        run.peak_depth = std::max(run.peak_depth, run.machine->divergence_depth(0));
        if (run.machine->active_mask(0) != run.masks.back()) run.masks.push_back(run.machine->active_mask(0));
    }
    return run;
}

DivergentRun run_divergent(const std::string& qtx, const std::function<void(nanosm::Launch&)>& setup = {}) {
    return run_divergent(compile(qtx), setup);
}

// Each lane's global and shared words: a value of its own to load, and a word for a store to
// replace.
void fill_lane_words(nanosm::Launch& launch) {
    auto& gmem = launch.gmem_image.at(0).bytes;
    auto& shmem = launch.test_shmem.at(0).bytes;
    for (uint32_t lane = 0; lane < 16; ++lane) {
        write_u32(gmem, 4 * lane, 100 + lane);
        write_u32(gmem, 256 + 4 * lane, 0xdead);
        write_u32(shmem, 4 * lane, 200 + lane);
        write_u32(shmem, 512 + 4 * lane, 0xbeef);
    }
}

std::string describe_masks(const std::vector<uint64_t>& masks) {
    std::string text;
    for (const auto mask : masks) {
        std::ostringstream out;
        out << " 0x" << std::hex << mask;
        text += out.str();
    }
    return text;
}

// Issue cycles of every instruction named `name`, in order.
std::vector<uint64_t> issues_named(const nanosm::Machine& machine, const std::string& name) {
    std::vector<uint64_t> cycles;
    for (const auto& event : machine.trace().events()) {
        if (is_issue_event(event) && event.name == name) cycles.push_back(event.start_cycle);
    }
    return cycles;
}

std::string lane_name(uint32_t lane, bool on, const char* yes, const char* no) {
    return "lane " + std::to_string(lane) + (on ? yes : no);
}

} // namespace

// A per-lane if / else written with ssy / sync: each lane's value, the active masks in order, the
// stack's peak depth, and the cycles from the ssy, the pushing bra and each sync to what follows.
// Then with every lane falling through, where the first arm's sync goes past the empty second arm.
TEST(Divergence, if_else_per_lane) {
    const auto if_else = [](const std::string& predicate) {
        return compile(R"(
        sread r0, LANE_ID
        andi r1, r0, 1
        )" + predicate + R"(
        shli r3, r0, 2
        ssy JOIN
        @p0 bra EVEN
        mov r2, 22
        sync
EVEN:   mov r2, 11
        sync
JOIN:   stg [r3 + 0], r2
        halt
    )");
    };
    // `pc` issues `interval` (or the stall of `from`, if longer) after `from`.
    const auto expect = [](const nanosm::Kernel& kernel, const nanosm::Machine& machine, const std::string& what,
                            uint32_t pc, uint32_t from, uint64_t interval) {
        const auto got = issued_at(machine, pc).at(0);
        const auto want = issued_at(machine, from).at(0) +
            std::max(interval, uint64_t{nanosm::decode(kernel.words.at(from / 8)).control.stall});
        require_eq(got, want, what + ": issue cycle", ":" + issue_log(machine));
    };

    const auto kernel = if_else("setp.eq.u32 p0, r1, 0");
    const auto run = run_divergent(kernel);
    const auto& machine = *run.machine;
    require_lanes(gmem_lanes(machine, 0), [](uint32_t lane) { return lane % 2 == 0 ? 11u : 22u; }, "each lane's word");
    require(run.masks == std::vector<uint64_t>{0xffff, 0xaaaa, 0x5555, 0xffff},
        "active masks:" + describe_masks(run.masks) + " (want full, odd, even, full)");
    require_eq(run.peak_depth, 2, "peak depth");
    require(issued_at(machine, 80).size() == 1, "the joined stg did not issue exactly once:" + issue_log(machine));
    require(issued_at(machine, 56).size() == 1 && issued_at(machine, 72).size() == 1, "each arm's sync issues once");
    expect(kernel, machine, "after ssy (no hold)", 40, 32, 1);
    expect(kernel, machine, "fall-through after a pushing bra", 48, 40, nanosm::branch_not_taken_interval);
    expect(kernel, machine, "the even arm after the odd arm's sync (next pc)", 64, 56, nanosm::branch_not_taken_interval);
    expect(kernel, machine, "the joined code after the even arm's sync (next pc)", 80, 72,
        nanosm::branch_not_taken_interval);

    const auto falling = if_else("setp.lt.u32 p0, r1, 0");
    const auto all_fall = run_divergent(falling);
    require_lanes(gmem_lanes(*all_fall.machine, 0), 22, "every lane falling");
    require(issued_at(*all_fall.machine, 64).empty(), "the empty even arm ran");
    expect(falling, *all_fall.machine, "the joined code after the odd arm's sync (past the even arm)", 80, 56,
        nanosm::branch_taken_interval);
}

// A divergent bra that every lane takes, and one that no lane takes: nothing is pushed, only the
// ssys' entries reach the stack, the mask never changes and the arm no lane takes does not run.
TEST(Divergence, one_sided_branch_pushes_nothing) {
    const auto run = run_divergent(R"(
        sread r0, LANE_ID
        shli r3, r0, 2
        setp.lt.u32 p0, r0, 16
        mov r2, 1
        ssy J
        @p0 bra T
        mov r2, 2
        sync
T:      mov r2, 3
        sync
J:      ssy K
        @!p0 bra U
        addi r2, r2, 10
        sync
U:      mov r2, 99
        sync
K:      stg [r3 + 0], r2
        halt
    )");
    require_lanes(gmem_lanes(*run.machine, 0), 13, "lane result");
    require_eq(run.peak_depth, 1, "peak depth (the ssys' entries only)");
    require(run.masks == std::vector<uint64_t>{0xffff}, "the mask changed:" + describe_masks(run.masks));
    for (const uint32_t pc : {48u, 56u, 112u, 120u}) {
        require(issued_at(*run.machine, pc).empty(), "an arm no lane takes ran (pc " + std::to_string(pc) + ")");
    }
}

// The sanitizer's PANICs in an arm: a uniform operation (bra.uni included) and a halt, also a
// halt directly behind an ssy.
TEST(Divergence, uniform_operation_or_halt_in_an_arm_panics) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    for (const auto& [body, needle] : std::vector<std::pair<std::string, std::string>>{
             {"umov ur1, 0\nlds.uni r1, [ur1]", "lds.uni is a uniform operation under a partial active mask"},
             {"bra.uni NEXT\nNEXT: mov r1, 1", "bra.uni is a uniform operation under a partial active mask"},
             {"halt", "halt inside a divergent region (2 divergence stack entries left, active mask 0xff)"}}) {
        auto launch = launch_warps(1);
        image_bytes(launch.test_shmem, 64);
        nanosm::Machine machine(canonical_profile(), compile(masked_region(0x00ff, body) + "halt\n"), std::move(launch));
        expect_panic(machine, {needle}, body);
    }
    nanosm::Machine machine(canonical_profile(), compile("ssy JOIN\nhalt\nJOIN: halt\n"), launch_warps(1));
    expect_panic(machine, {"halt inside a divergent region (1 divergence stack entries left, active mask 0xffff)"},
        "halt directly behind an ssy");
}

// The machine's own PANICs: a push onto a full divergence stack and a sync on an empty one.
TEST(Divergence, stack_overflow_and_empty_sync_panic) {
    auto small = canonical_profile();
    small.core_divergence_stack_entries = 2;
    nanosm::Machine overflow(small, compile("ssy A\nssy A\nssy A\nA: sync\nhalt\n", small), launch_warps(1));
    expect_panic(overflow, {"divergence stack overflow: warp 0 already holds 2 entries"}, "overflow");
    nanosm::Machine empty(canonical_profile(), compile("sync\nhalt\n"), launch_warps(1));
    expect_panic(empty, {"sync with an empty divergence stack"}, "empty sync");
}

// Masked instructions write (or send) only the lanes their predicate names: arithmetic, sread,
// the special-function unit, setp, ldg / stg and lds / sts, also inside a divergent region.
// And the active mask alone is a write enable for every per-lane writer, registers and memory.
TEST(Divergence, write_masks_are_lane_write_enables) {
    {
        const auto run = run_divergent(R"(
            sread r0, LANE_ID
            andi r1, r0, 1
            shli r3, r0, 2
            setp.ne.u32 p0, r1, 0
            setp.eq.u32 p1, r0, r0
            mov r10, 0x77
            mov r11, 0x77
            mov r12, 0x77
            mov r13, 0x77
            mov r14, 0x77
            mov r15, 0
            mov r5, 0x55
            mov r20, 0
            mov r21, 0
            mov r22, 0
            @p0 addi r10, r0, 1000
            @!p0 sread r11, LANE_ID
            @p0 ex2 r12, r15
            @p0 setp.ne.u32 p1, r0, r0
            setp.eq.u32 p2, r1, 0
            @!p2 setp.eq.u32 p2, r0, r0
            @p2 mov r22, 1
            @p0 ldg r13, [r3 + 0]
            @p0 stg [r3 + 256], r5
            @!p0 lds r14, [r3 + 0]
            @!p0 sts [r3 + 512], r5
            @p1 mov r20, 1
        )" + masked_region(0x00ff, "@p0 mov r21, 1") + "halt\n", fill_lane_words);
        const auto& machine = *run.machine;
        for (uint32_t lane = 0; lane < 16; ++lane) {
            const bool odd = (lane & 1) != 0;
            const auto what = lane_name(lane, odd, " (odd)", " (even)");
            require(machine.read_reg(0, lane, 10) == (odd ? 1000 + lane : 0x77), what + ": @p0 addi");
            require(machine.read_reg(0, lane, 11) == (odd ? 0x77 : lane), what + ": @!p0 sread");
            require(machine.read_reg(0, lane, 12) == (odd ? 0x3f800000u : 0x77u), what + ": @p0 ex2");
            require(machine.read_reg(0, lane, 20) == (odd ? 0u : 1u), what + ": @p0 setp (even lanes keep p1 true)");
            require(machine.read_reg(0, lane, 22) == 1u,
                what + ": @!p2 setp p2 (an inverted write mask writing its own predicate)");
            require(machine.read_reg(0, lane, 13) == (odd ? 100 + lane : 0x77), what + ": @p0 ldg");
            require(machine.read_gmem_u32(256 + 4 * lane) == (odd ? 0x55u : 0xdeadu), what + ": @p0 stg");
            require(machine.read_reg(0, lane, 14) == (odd ? 0x77 : 200 + lane), what + ": @!p0 lds");
            require(machine.read_shmem_u32(512 + 4 * lane) == (odd ? 0xbeefu : 0x55u), what + ": @!p0 sts");
            require(machine.read_reg(0, lane, 21) == (odd && lane < 8 ? 1u : 0u), what + ": mask 0xff AND @p0");
        }
        require_eq(machine.trace().summary().lsu_sectors, 16, "gmem requests (the odd lanes of the load and of the store)");
    }
    {
        // Register and predicate writers under a partial mask. Branches bring the predicates out.
        constexpr uint64_t mask = 0x0f0f;
        const auto run = run_divergent(R"(
            sread r0, LANE_ID
            mov r10, 0x77
            mov r11, 0x77
            mov r12, 0x77
            mov r13, 0x77
            mov r14, 0x77
            mov r15, 0
            umov ur1, 0x55
            setp.eq.u32 p1, r0, r0
            usetp.eq.u32 p3, ur1, 0
        )" + masked_region(mask, R"(
            addi r10, r0, 1000
            sread r11, LANE_ID
            ur2r r12, ur1
            ex2 r13, r15
            cvt.pack.f16x2 r14, r15, r15
            setp.ne.u32 p1, r0, r0
            usetp.eq.u32 p3, ur1, 0x55
        )") + R"(
            mov r20, 0
            mov r21, 0
            ssy A
            @!p1 bra A1
            mov r20, 1
            sync
A1:         sync
A:          ssy B
            @!p3 bra B1
            mov r21, 1
            sync
B1:         sync
B:          halt
        )");
        const auto& machine = *run.machine;
        for (uint32_t lane = 0; lane < 16; ++lane) {
            const bool active = (mask >> lane & 1) != 0;
            const auto what = lane_name(lane, active, " (active)", " (inactive)");
            require(machine.read_reg(0, lane, 10) == (active ? 1000 + lane : 0x77), what + ": addi");
            require(machine.read_reg(0, lane, 11) == (active ? lane : 0x77), what + ": sread");
            require(machine.read_reg(0, lane, 12) == (active ? 0x55u : 0x77u), what + ": ur2r");
            require(machine.read_reg(0, lane, 13) == (active ? 0x3f800000u : 0x77u), what + ": ex2");
            require(machine.read_reg(0, lane, 14) == (active ? 0u : 0x77u), what + ": cvt.pack");
            require(machine.read_reg(0, lane, 20) == (active ? 0u : 1u), what + ": setp (p1 kept true when inactive)");
            require(machine.read_reg(0, lane, 21) == (active ? 1u : 0u), what + ": usetp (p3 set only when active)");
        }
        require(run.masks.back() == 0xffff && run.peak_depth == 2, "the region did not rejoin");
    }
    {
        // Loads and stores under a partial active mask: only the active lanes are requested.
        constexpr uint64_t mask = 0x00f0;
        const auto run = run_divergent(R"(
            sread r0, LANE_ID
            shli r3, r0, 2
            mov r4, 0x77
            mov r6, 0x77
            mov r5, 0x55
        )" + masked_region(mask, R"(
            ldg r4, [r3 + 0]
            stg [r3 + 256], r5
            lds r6, [r3 + 0]
            sts [r3 + 512], r5
        )") + "halt\n", fill_lane_words);
        const auto& machine = *run.machine;
        for (uint32_t lane = 0; lane < 16; ++lane) {
            const bool active = (mask >> lane & 1) != 0;
            const auto what = lane_name(lane, active, " (active)", " (inactive)");
            require(machine.read_reg(0, lane, 4) == (active ? 100 + lane : 0x77), what + ": ldg");
            require(machine.read_gmem_u32(256 + 4 * lane) == (active ? 0x55u : 0xdeadu), what + ": stg");
            require(machine.read_reg(0, lane, 6) == (active ? 200 + lane : 0x77), what + ": lds");
            require(machine.read_shmem_u32(512 + 4 * lane) == (active ? 0x55u : 0xbeefu), what + ": sts");
        }
        const auto& summary = machine.trace().summary();
        require_eq(summary.lsu_sectors, 8, "gmem requests (the active lanes of the load and of the store)");
        require_eq(summary.lsu_useful_bytes, 32, "useful bytes");
    }
}

// The same program with its write mask on in every lane and in none: the fixed instructions
// issue at the same cycles, and with no lane on the loads and stores request nothing, change
// nothing and give their depbars back. Nor does the active mask move an issue cycle.
TEST(Divergence, timing_ignores_the_write_mask) {
    std::vector<std::vector<uint64_t>> issues;
    for (const bool on : {true, false}) {
        const auto run = run_divergent(std::string(R"(
            sread r0, LANE_ID
            shli r3, r0, 2
            mov r4, 0x77
            mov r5, 0x77
            mov r15, 0
        )") + (on ? "setp.eq.u32 p0, r0, r0\n" : "setp.ne.u32 p0, r0, r0\n") + R"(
            @p0 ex2 r13, r15
            @p0 ex2 r14, r15
            @p0 addi r10, r13, 1
            @p0 ldg r4, [r3 + 0]
            addi r7, r4, 1
            @p0 lds r5, [r3 + 0]
            @p0 sts [r3 + 512], r5
            @p0 stg [r3 + 256], r7
            addi r8, r5, 1
            halt
        )", fill_lane_words);
        const auto& machine = *run.machine;
        std::vector<uint64_t> fixed;
        for (const auto* name : {"ex2", "addi"}) {
            for (const auto cycle : issues_named(machine, name)) fixed.push_back(cycle);
        }
        issues.push_back(fixed);
        if (on) continue;
        const auto& summary = machine.trace().summary();
        require(summary.lsu_sectors == 0 && summary.shmem_requests == 0,
            "a write mask with no lane on made requests: " + std::to_string(summary.lsu_sectors) + " gmem, " +
            std::to_string(summary.shmem_requests) + " shmem");
        for (uint32_t lane = 0; lane < 16; ++lane) {
            require(machine.read_reg(0, lane, 4) == 0x77 && machine.read_reg(0, lane, 5) == 0x77 &&
                    machine.read_reg(0, lane, 7) == 0x78 && machine.read_gmem_u32(256 + 4 * lane) == 0xdead &&
                    machine.read_shmem_u32(512 + 4 * lane) == 0xbeef,
                "lane " + std::to_string(lane) + ": a write mask with no lane on changed something");
        }
        const auto ldg = issues_named(machine, "ldg");
        const auto addi = issues_named(machine, "addi");
        require(ldg.size() == 1 && addi.size() == 3, "the ldg and the addis did not issue once each");
        require(addi[1] == ldg[0] + 2 + nanosm::depbar_zero_to_issue,
            "the ldg's consumer issued " + std::to_string(addi[1] - ldg[0]) + " cycles after it");
    }
    // Only the first three are compared: the two addis after them wait for depbars.
    require(issues[0].size() >= 3 && issues[1].size() >= 3 &&
            std::equal(issues[0].begin(), issues[0].begin() + 3, issues[1].begin()),
        "fixed issue cycles depend on the write mask");

    // A real store still in flight and one with no lane on, both on one depbar, then a wait.
    const auto shared = run_divergent(R"(
        sread r0, LANE_ID
        shli r3, r0, 2
        mov r5, 0x55
        setp.ne.u32 p0, r0, r0
        stg [r3 + 256], r5
        @p0 stg [r3 + 512], r5
        wait
        ldg r7, [r3 + 256]
        halt
    )", [](nanosm::Launch& launch) {
        auto& gmem = launch.gmem_image.at(0).bytes;
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 512 + 4 * lane, 0xdead);
    });
    for (uint32_t lane = 0; lane < 16; ++lane) {
        require(shared.machine->read_gmem_u32(256 + 4 * lane) == 0x55 &&
                shared.machine->read_reg(0, lane, 7) == 0x55 &&
                shared.machine->read_gmem_u32(512 + 4 * lane) == 0xdead,
            "lane " + std::to_string(lane) + ": a real and an empty store on one depbar");
    }

    // The active mask: one lane against sixteen.
    std::vector<std::vector<uint64_t>> distances;
    for (const uint64_t mask : {uint64_t{0x0001}, uint64_t{0xffff}}) {
        const auto run = run_divergent("mov r15, 0\n" + masked_region(mask, R"(
            ex2 r13, r15
            ex2 r14, r15
            addi r10, r13, 1
            addi r11, r10, 1
        )") + "halt\n");
        const auto ex2 = issues_named(*run.machine, "ex2");
        const auto addi = issues_named(*run.machine, "addi");
        require(ex2.size() == 2 && addi.size() == 2, "the region's instructions did not issue once each");
        distances.push_back({ex2[1] - ex2[0], addi[0] - ex2[1], addi[1] - addi[0]});
    }
    require_eq(distances[0], distances[1], "issue distances under one active lane, against every lane");
}

// A masked uniform instruction with a constant is refused by the name its line wrote, not by the
// immediate form qtxc makes of it.
TEST(Divergence, write_mask_refusal_names_what_was_written) {
    for (const std::string op : {"uadd", "usub", "uand", "uor", "uxor", "ushl", "ushr"}) {
        expect_error([&] { (void)compile("umov %u, 3\n@p0 " + op + " %u, %u, 1\nhalt\n"); },
            {"line 2: " + op + " cannot be masked (@p)"}, op + " with a constant");
    }
}

// What refuses to be masked, at qtxc, the assembler and kernel load. A masked mov of a register
// runs on a profile with no divergence stack, where ssy, sync and a predicated bra are refused.
TEST(Divergence, write_mask_refusals) {
    for (const auto& masked : std::vector<std::pair<std::string, std::string>>{
             {"@p0 uadd ur1, ur1, ur1", "uadd"}, {"@p0 usetp.eq.u32 p1, ur1, 0", "usetp.eq.u32"},
             {"@p0 r2ur ur1, r1", "r2ur"}, {"@!p0 lds.uni r1, [ur1]", "lds.uni"},
             {"@p0 mbar.arrive [ur1]", "mbar.arrive"},
             {"@p0 halt", "halt"}, {"@p0 sync", "sync"}, {"@p0 ssy L", "ssy"}, {"@p0 fence.sh", "fence.sh"},
             {"@p0 wait", "wait"}}) {
        expect_error([&] { (void)compile(masked.first + "\nL: halt\n"); },
            {masked.second + " cannot be masked (@p)"}, masked.first);
    }
    const auto& profile = canonical_profile();
    expect_error([&] {
        (void)nanosm::assemble_asm(hand_asm(profile, "uadd ur1, ur1, ur1 {pred=!p2, stall=0, set=-, wait=-}\nhalt\n"),
            profile);
    }, {"uadd cannot be masked (@p)"}, "the assembler");
    auto kernel = compile("uadd ur1, ur1, ur1\nhalt\n");
    auto word = nanosm::decode(kernel.words.at(0));
    word.control.predicate = 2;
    kernel.words.at(0) = nanosm::encode(word);
    expect_error([&] { nanosm::Machine machine(profile, kernel, launch_warps(1)); },
        {"kernel pc 0: uadd cannot be masked (@p)"}, "kernel load");
    // mov of a register is an addi and prints as one. mov of a constant stays mov.
    const auto moves = compile("mov r1, r2\nmov r1, 2\nhalt\n");
    const auto move = nanosm::decode(moves.words.at(0));
    require(move.opcode == nanosm::Opcode::addi && move.dst == 1 && move.src0 == 2 && move.imm == 0 &&
            nanosm::format_instruction(move, false) == "addi r1, r2, 0",
        "mov r1, r2: " + nanosm::format_instruction(move));
    require(nanosm::decode(moves.words.at(1)).opcode == nanosm::Opcode::mov, "mov r1, 2 is not mov");
    // A masked instruction needs no divergence stack.
    auto zero = profile;
    zero.core_divergence_stack_entries = 0;
    nanosm::validate_device_profile(zero);
    nanosm::Machine machine(zero, compile(R"(
        sread r0, LANE_ID
        andi r1, r0, 1
        mov r2, 7
        mov r3, 9
        setp.ne.u32 p0, r1, 0
        @p0 mov r2, r3
        halt
    )", zero), launch_warps(1));
    machine.run();
    require_lanes(machine, 2, [](uint32_t lane) { return (lane & 1) != 0 ? 9u : 7u; },
        "a masked mov on a profile with no divergence stack");
    // For kernel load, each is assembled under the canonical profile and restamped for this one.
    struct NeedsStack {
        std::string qtx;
        std::string assembly;
        std::string needle;
    };
    for (const auto& row : std::vector<NeedsStack>{
             {"ssy L\nL: halt\n", "ssy L\nL: halt\n", "ssy needs the divergence stack"},
             {"setp.eq.u32 p0, r0, 0\n@p0 bra L\nL: halt\n",
                 "setp.eq.u32 p0, r0, 0\nbra L {pred=p0, stall=0, set=-, wait=-}\nL: halt\n",
                 "a predicated bra needs the divergence stack"},
             {"sync\nhalt\n", "sync\nhalt\n", "sync needs the divergence stack"}}) {
        expect_error([&] { (void)compile(row.qtx, zero); }, {row.needle}, "qtxc: " + row.needle);
        expect_error([&] { (void)nanosm::assemble_asm(hand_asm(zero, row.assembly), zero); }, {row.needle},
            "the assembler: " + row.needle);
        auto restamped = nanosm::assemble_asm(hand_asm(profile, row.assembly), profile);
        restamped.profile_fingerprint = nanosm::device_profile_fingerprint(zero);
        expect_error([&] { nanosm::Machine refused(zero, restamped, launch_warps(1)); },
            {"kernel pc", row.needle}, "kernel load: " + row.needle);
    }
    // With a stack, a per-lane bra in a kernel without ssy lowers into ssy / sync.
    const auto lowered = run_divergent("sread %lane, LANE_ID\nmov %x, 0\nsetp.lt.u32 p0, %lane, 8\n@p0 bra L\nmov %x, 1\nL: shli %off, %lane, 2\nstg [%off], %x\nhalt\n");
    require_lanes(gmem_lanes(*lowered.machine, 0), [](uint32_t lane) { return lane < 8 ? 0u : 1u; }, "a lowered one-sided if");
}

// A masked instruction issued before its predicate is in the file is the sanitizer's PANIC, as
// for a branch. At the scheduled distance it sees the compare's predicate.
TEST(Divergence, early_write_mask_panics) {
    const auto& profile = canonical_profile();
    const auto machine = [&](uint32_t stall) {
        const auto program = "setp.eq.u32 p0, r0, r0 {pred=PT, stall=" + std::to_string(stall) +
            ", set=-, wait=-}\nmov r1, 5 {pred=p0, stall=0, set=-, wait=-}\nhalt\n";
        return std::make_unique<nanosm::Machine>(
            profile, nanosm::assemble_asm(hand_asm(profile, program), profile), launch_warps(1));
    };
    const auto at = machine(6);
    at->run(20000);
    require(at->read_reg(0, 3, 1) == 5, "at the scheduled distance the write mask did not see the compare's predicate");
#if NANOSM_SANITIZER
    const auto early = machine(5);
    expect_panic(*early, {"predicate RAW hazard: missing stall for p0"}, "a masked instruction one cycle early");
#endif
}

// diverge written without ssy / sync: the syncs qtxc writes wait for no depbar, and the answers
// are the shipped kernel's. On one warp it takes fewer cycles than the shipped kernel, whose
// four-warp cycle count is pinned.
TEST(Divergence, plain_diverge_skips_sync_drains) {
    const auto& profile = canonical_profile();
    const auto shipped_prog = nanosm::compile_qtx_file("kernels/diverge.qtx", profile);
    const std::string plain_source = R"(
.param ptr IN
.param ptr OUT

        usread %warp_offset, WARP_ID
        ushli  %warp_offset, %warp_offset, 6
        ur2r   %offset, %warp_offset
        sread  %lane, LANE_ID
        shli   %lane, %lane, 2
        add    %offset, %offset, %lane
        ld.param.u32 %in_base, [IN]
        ld.param.u32 %out_base, [OUT]
        add    %in_ptr, %offset, %in_base
        add    %out_ptr, %offset, %out_base
        ldg    %n, [%in_ptr]
        mov    %steps, 0
        bra    TEST
STEP:   andi   %low_bit, %n, 1
        setp.eq.u32 p1, %low_bit, 0
        @p1 bra EVEN
        shli   %twice, %n, 1
        add    %n, %n, %twice
        addi   %n, %n, 1
        bra    NEXT
EVEN:   shri   %n, %n, 1
NEXT:   addi   %steps, %steps, 1
TEST:   setp.ne.u32 p0, %n, 1
        @p0 bra STEP
DONE:   stg    [%out_ptr], %steps
        halt
)";
    const auto plain_prog = nanosm::compile_qtx(plain_source, profile);
    uint32_t plain_syncs = 0, shipped_syncs = 0;
    for (std::size_t i = 0; i < plain_prog.instructions.size(); ++i) {
        if (plain_prog.instructions[i].opcode != nanosm::Opcode::sync) continue;
        ++plain_syncs;
        require(!plain_prog.sync_targets[i].empty(), "lowered diverge sync lacks exact sync_targets");
        require_eq(plain_prog.instructions[i].control.wait_mask, uint8_t{0}, "lowered diverge sync drained depbars");
    }
    for (std::size_t i = 0; i < shipped_prog.instructions.size(); ++i) {
        if (shipped_prog.instructions[i].opcode != nanosm::Opcode::sync) continue;
        ++shipped_syncs;
        require(shipped_prog.sync_targets[i].empty(), "manual diverge sync got exact sync_targets");
    }
    require_eq(plain_syncs, 3u, "plain diverge sync count");
    require_eq(shipped_syncs, 3u, "shipped diverge sync count");

    const auto make_launch = [](uint32_t warps = 4) {
        auto launch = launch_warps(warps);
        auto& gmem = image_bytes(launch.gmem_image, 2048);
        for (uint32_t i = 0; i < 16 * warps; ++i) write_u32(gmem, 4 * i, 1u + (37u * i) % 64u);
        launch.args = {{"IN", uint64_t{0}}, {"OUT", uint64_t{1024}}};
        return launch;
    };
    const auto collatz = [](uint32_t i) {
        uint32_t n = 1u + (37u * i) % 64u, steps = 0;
        while (n != 1) { n = (n & 1u) ? 3u * n + 1u : n / 2u; ++steps; }
        return steps;
    };
    const auto check_run = [&](const nanosm::Machine& machine, const std::string& what, uint32_t warps = 4) {
        for (uint32_t w = 0; w < warps; ++w) {
            require_eq(machine.divergence_depth(w), 0u, what + ": stack depth at halt");
            require_eq(machine.active_mask(w), uint64_t{0xffff}, what + ": active mask at halt");
        }
        for (uint32_t i = 0; i < 16 * warps; ++i) {
            require_eq(machine.read_gmem_u32(1024 + 4 * i), collatz(i), what + ": lane " + std::to_string(i));
        }
    };

    nanosm::Machine shipped_machine(profile, nanosm::assemble_asm(nanosm::emit_asm(shipped_prog), profile), make_launch());
    shipped_machine.run(1000000);
    check_run(shipped_machine, "shipped diverge.qtx");
    require_eq(shipped_machine.cycle(), uint64_t{8319}, "shipped kernels/diverge.qtx cycle count moved");

    nanosm::Machine plain_machine(profile, nanosm::assemble_asm(nanosm::emit_asm(plain_prog), profile), make_launch());
    plain_machine.run(1000000);
    check_run(plain_machine, "plain diverge.qtx");

    nanosm::Machine shipped_alone(profile, nanosm::assemble_asm(nanosm::emit_asm(shipped_prog), profile), make_launch(1));
    shipped_alone.run(1000000);
    check_run(shipped_alone, "shipped diverge.qtx, one warp", 1);
    nanosm::Machine plain_alone(profile, nanosm::assemble_asm(nanosm::emit_asm(plain_prog), profile), make_launch(1));
    plain_alone.run(1000000);
    check_run(plain_alone, "plain diverge.qtx, one warp", 1);
    require(plain_alone.cycle() < shipped_alone.cycle(),
        "plain diverge.qtx on one warp did not beat shipped cycles: " + std::to_string(plain_alone.cycle()) +
        " vs " + std::to_string(shipped_alone.cycle()));
}

// The four shapes of per-lane branch qtxc accepts, each with lanes split, all taken and none
// taken: the stored answers, a run clean under the sanitizer, the stack's peak depth and an
// empty stack at halt.
TEST(Divergence, lowered_four_shapes_three_outcomes) {
    const auto check_clean = [](const DivergentRun& run, uint32_t max_peak, const std::string& what) {
        require_eq(run.machine->divergence_depth(0), 0u, what + ": stack depth at halt");
        require_eq(run.machine->active_mask(0), uint64_t{0xffff}, what + ": active mask at halt");
        require(run.peak_depth <= max_peak, what + ": peak depth " + std::to_string(run.peak_depth) +
            " exceeded " + std::to_string(max_peak));
    };

    // Shape 1: an if, on a named predicate.
    for (const auto& [limit, label] : std::vector<std::pair<uint32_t, std::string>>{
             {8u, "shape1 split"}, {16u, "shape1 all taken"}, {0u, "shape1 none taken"}}) {
        const auto run = run_divergent(
            "sread %lane, LANE_ID\n"
            "shli  %off, %lane, 2\n"
            "mov   %x, 10\n"
            "setp.lt.u32 %skip, %lane, " + std::to_string(limit) + "\n"
            "@%skip bra JOIN\n"
            "addi  %x, %x, 5\n"
            "JOIN:\n"
            "stg   [%off], %x\n"
            "halt\n");
        check_clean(run, 2, label);
        require_lanes(gmem_lanes(*run.machine, 0), [&](uint32_t lane) { return lane < limit ? 10u : 15u; }, label);
    }

    // An if whose join a bra.uni also reaches, a label named like qtxc's own, a join at the end.
    {
        const auto ext = run_divergent(R"(
            usread %w, WARP_ID
            usetp.eq.u32 p1, %w, 0
            sread %lane, LANE_ID
            shli %off, %lane, 2
            mov %x, 7
            @p1 bra.uni JOIN
            setp.lt.u32 p0, %lane, 8
            @p0 bra JOIN
        _qtxc_s0:
            mov %x, 99
        JOIN:
            stg [%off], %x
            halt
        )");
        check_clean(ext, 0, "shape1 external jump to JOIN skips sync");
        require_lanes(gmem_lanes(*ext.machine, 0), 7u, "shape1 external jump result");

        const auto eof = run_divergent(R"(
            sread %lane, LANE_ID
            shli %off, %lane, 2
            mov %x, 1
            setp.lt.u32 p0, %lane, 8
            @p0 bra JOIN
            mov %x, 2
            stg [%off], %x
        JOIN:
        )");
        check_clean(eof, 2, "shape1 with JOIN at EOF");
        require_lanes(gmem_lanes(*eof.machine, 0), [](uint32_t lane) { return lane < 8 ? 0u : 2u; }, "shape1 EOF");
    }

    // Shape 2: an if / else, then one with an empty first arm and one with its join at the end.
    for (const auto& [limit, label] : std::vector<std::pair<uint32_t, std::string>>{
             {8u, "shape2 split"}, {16u, "shape2 all taken"}, {0u, "shape2 none taken"}}) {
        const auto run = run_divergent(
            "sread %lane, LANE_ID\n"
            "shli  %off, %lane, 2\n"
            "setp.lt.u32 p0, %lane, " + std::to_string(limit) + "\n"
            "@p0 bra ELSE\n"
            "mov   %x, 22\n"
            "bra   JOIN\n"
            "ELSE:\n"
            "mov   %x, 11\n"
            "JOIN:\n"
            "stg   [%off], %x\n"
            "halt\n");
        check_clean(run, 2, label);
        require_lanes(gmem_lanes(*run.machine, 0), [&](uint32_t lane) { return lane < limit ? 11u : 22u; }, label);
    }
    {
        const auto empty_arm1 = run_divergent(R"(
            sread %lane, LANE_ID
            shli %off, %lane, 2
            mov %x, 5
            setp.lt.u32 p0, %lane, 8
            @p0 bra ELSE
            bra JOIN
        ELSE:
            mov %x, 9
        JOIN:
            stg [%off], %x
            halt
        )");
        check_clean(empty_arm1, 2, "shape2 empty arm1");
        require_lanes(gmem_lanes(*empty_arm1.machine, 0), [](uint32_t lane) { return lane < 8 ? 9u : 5u; },
            "shape2 empty arm1");

        const auto eof = run_divergent(R"(
            sread %lane, LANE_ID
            shli %off, %lane, 2
            setp.lt.u32 p0, %lane, 8
            @p0 bra ELSE
            mov %x, 1
            stg [%off], %x
            bra JOIN
        ELSE:
            mov %x, 2
            stg [%off], %x
        JOIN:
        )");
        check_clean(eof, 2, "shape2 with JOIN at EOF");
        require_lanes(gmem_lanes(*eof.machine, 0), [](uint32_t lane) { return lane < 8 ? 2u : 1u; }, "shape2 EOF");
    }

    // Shape 3: a loop tested at the bottom.
    for (const auto& [setup_target, expect_fn, label] : std::vector<std::tuple<std::string, std::function<uint32_t(uint32_t)>, std::string>>{
             {"andi %lim, %lane, 3\naddi %lim, %lim, 1", [](uint32_t l) { return (l & 3u) + 1u; }, "shape3 split"},
             {"andi %lim, %lane, 3\naddi %lim, %lim, 2", [](uint32_t l) { return (l & 3u) + 2u; }, "shape3 all taken trip 1"},
             {"mov %lim, 1", [](uint32_t) { return 1u; }, "shape3 none taken"}}) {
        const auto run = run_divergent(
            "sread %lane, LANE_ID\n"
            "shli  %off, %lane, 2\n" +
            setup_target + "\n"
            "mov   %i, 0\n"
            "HEAD:\n"
            "addi  %i, %i, 1\n"
            "setp.lt.u32 p0, %i, %lim\n"
            "@p0 bra HEAD\n"
            "DONE:\n"
            "stg   [%off], %i\n"
            "halt\n");
        check_clean(run, 2, label);
        require_lanes(gmem_lanes(*run.machine, 0), expect_fn, label);
    }
    // The same with the end of the file right after the branch, and with the loop at instruction 0.
    {
        const auto eof = run_divergent(R"(
            sread %lane, LANE_ID
            shli %off, %lane, 2
            andi %lim, %lane, 3
            mov %i, 0
        HEAD:
            addi %i, %i, 1
            stg [%off], %i
            setp.le.u32 p0, %i, %lim
            @p0 bra HEAD
        )");
        check_clean(eof, 2, "shape3 implicit EOF DONE");
        require_lanes(gmem_lanes(*eof.machine, 0), [](uint32_t l) { return (l & 3u) + 1u; }, "shape3 EOF");

        const auto at_zero = run_divergent(R"(
        HEAD:
            sread %lane, LANE_ID
            setp.lt.u32 p0, %lane, 0
            @p0 bra HEAD
            shli %off, %lane, 2
            mov %x, 42
            stg [%off], %x
            halt
        )");
        check_clean(at_zero, 2, "shape3 header at instruction 0");
        require_lanes(gmem_lanes(*at_zero.machine, 0), 42u, "shape3 at instruction 0");
    }

    // Shape 4: a loop with a way out at the top, and a label named like qtxc's own.
    for (const auto& [setup_target, expect_fn, label] : std::vector<std::tuple<std::string, std::function<uint32_t(uint32_t)>, std::string>>{
             {"andi %lim, %lane, 3", [](uint32_t l) { return l & 3u; }, "shape4 split"},
             {"mov %lim, 0", [](uint32_t) { return 0u; }, "shape4 all taken"},
             {"mov %lim, 3", [](uint32_t) { return 3u; }, "shape4 none taken trip 1"}}) {
        const auto run = run_divergent(
            "sread %lane, LANE_ID\n"
            "shli  %off, %lane, 2\n" +
            setup_target + "\n"
            "mov   %i, 0\n"
            "HEAD:\n"
            "setp.ge.u32 p0, %i, %lim\n"
            "@p0 bra DONE\n"
            "_qtxc_b0:\n"
            "addi  %i, %i, 1\n"
            "bra   HEAD\n"
            "DONE:\n"
            "stg   [%off], %i\n"
            "halt\n");
        check_clean(run, 2, label);
        require_lanes(gmem_lanes(*run.machine, 0), expect_fn, label);
    }
}

// The shapes inside one another (ifs and loops in the arms of an if / else, an if / else and a
// loop in a loop, a loop in an if), a loop with two ways out and a bottom test, and divergent
// code inside a uniform loop.
TEST(Divergence, lowered_nesting_and_multi_exit_loop) {
    const auto check_converged = [](const DivergentRun& run, const std::string& what) {
        require_eq(run.machine->divergence_depth(0), 0u, what + ": stack depth at halt");
        require_eq(run.machine->active_mask(0), uint64_t{0xffff}, what + ": active mask at halt");
    };

    // An if in both arms of an if / else, the second one ending where the if / else does.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            setp.lt.u32 p0, %lane, 8
            @p0 bra ARM2
            mov   %x, 100
            setp.lt.u32 p1, %lane, 12
            @p1 bra SKIP1
            addi  %x, %x, 5
        SKIP1:
            bra   JOIN
        ARM2:
            mov   %x, 200
            setp.lt.u32 p2, %lane, 4
            @p2 bra SKIP2
            addi  %x, %x, 7
        SKIP2:
        JOIN:
            stg   [%off], %x
            halt
        )");
        check_converged(run, "shape 1 inside both arms of shape 2");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) {
            if (l < 4) return 200u;
            if (l < 8) return 207u;
            if (l < 12) return 100u;
            return 105u;
        }, "shape 1 inside shape 2");
    }

    // An if / else in a loop tested at the bottom.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            andi  %lim, %lane, 3
            addi  %lim, %lim, 1
            mov   %acc, 0
            mov   %i, 0
        LOOP:
            andi  %bit, %i, 1
            setp.eq.u32 p1, %bit, 0
            @p1 bra EVEN
            addi  %acc, %acc, 10
            bra   NEXT
        EVEN:
            addi  %acc, %acc, 1
        NEXT:
            addi  %i, %i, 1
            setp.lt.u32 p0, %i, %lim
            @p0 bra LOOP
        DONE:
            stg   [%off], %acc
            halt
        )");
        check_converged(run, "shape 2 inside shape 3");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) {
            uint32_t acc = 0, lim = (l & 3u) + 1u;
            for (uint32_t i = 0; i < lim; ++i) acc += (i & 1u) ? 10u : 1u;
            return acc;
        }, "shape 2 inside shape 3");
    }

    // A loop in both arms of an if / else, the second arm's loop starting at the arm's label.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            andi  %lim, %lane, 3
            addi  %lim, %lim, 1
            mov   %sum, 0
            mov   %i, 0
            setp.lt.u32 p0, %lane, 8
            @p0 bra LOOP2
        LOOP1:
            addi  %sum, %sum, 3
            addi  %i, %i, 1
            setp.lt.u32 p1, %i, %lim
            @p1 bra LOOP1
            bra   JOIN
        LOOP2:
            addi  %sum, %sum, 7
            addi  %i, %i, 1
            setp.lt.u32 p2, %i, %lim
            @p2 bra LOOP2
        JOIN:
            stg   [%off], %sum
            halt
        )");
        check_converged(run, "shape 3 inside both arms of shape 2");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) {
            const uint32_t lim = (l & 3u) + 1u;
            return l < 8 ? 7u * lim : 3u * lim;
        }, "shape 3 inside shape 2");
    }

    // A loop entered at its test in the first arm, a loop with a way out at the top in the second.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            andi  %lim, %lane, 3
            mov   %i, 0
            setp.lt.u32 p0, %lane, 8
            @p0 bra ARM2
            bra   TEST1
        BODY1:
            addi  %i, %i, 1
        TEST1:
            setp.lt.u32 p1, %i, %lim
            @p1 bra BODY1
            bra   JOIN
        ARM2:
        LOOP2:
            setp.ge.u32 p2, %i, %lim
            @p2 bra LOOP_DONE
            addi  %i, %i, 1
            bra   LOOP2
        LOOP_DONE:
        JOIN:
            stg   [%off], %i
            halt
        )");
        check_converged(run, "mid-entry shape 3 and shape 4 inside shape 2");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) { return l & 3u; }, "mid-entry 3 & 4 inside 2");
    }

    // A loop that is the whole arm of an if, with another loop starting at the if's join.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            mov   %x, 0
            setp.lt.u32 p0, %lane, 8
            @p0 bra JOIN
        LOOP1:
            addi  %x, %x, 2
            setp.lt.u32 p1, %x, 6
            @p1 bra LOOP1
        JOIN:
        LOOP2:
            addi  %x, %x, 1
            setp.lt.u32 p2, %x, 10
            @p2 bra LOOP2
            stg   [%off], %x
            halt
        )");
        check_converged(run, "shape 3 inside shape 1 followed by shape 3");
        require_lanes(gmem_lanes(*run.machine, 0), 10u, "shape 3 inside shape 1 followed by shape 3");
    }

    // A loop with two ways out and a bottom test, all leaving to DONE.
    for (const auto& [init_code, expect_fn, label] : std::vector<std::tuple<std::string, std::function<uint32_t(uint32_t)>, std::string>>{
             {"mov %a, %lane",
              [](uint32_t l) {
                  uint32_t i = 0;
                  for (;;) {
                      if (l < 4) return 100u + i;
                      if (l < 10 && i == 2) return 200u + i;
                      ++i;
                      if (i >= 4) return 300u + i;
                  }
              }, "two shape4 + shape3 split"},
             {"mov %a, 0", [](uint32_t) { return 100u; }, "two shape4 + shape3 all exit 1"},
             {"mov %a, 15", [](uint32_t) { return 304u; }, "two shape4 + shape3 bottom test only"}}) {
        const auto run = run_divergent(
            "sread %lane, LANE_ID\n"
            "shli  %off, %lane, 2\n" +
            init_code + "\n"
            "mov   %i, 0\n"
            "mov   %res, 0\n"
            "HEAD:\n"
            "addi  %res, %i, 100\n"
            "setp.lt.u32 p0, %a, 4\n"
            "@p0 bra DONE\n"
            "addi  %res, %i, 200\n"
            "setp.lt.u32 p1, %a, 10\n"
            "setp.eq.u32 p2, %i, 2\n"
            "mov   %m, 0\n"
            "@p1 addi %m, %m, 1\n"
            "@p2 addi %m, %m, 1\n"
            "setp.eq.u32 p1, %m, 2\n"
            "@p1 bra DONE\n"
            "addi  %i, %i, 1\n"
            "addi  %res, %i, 300\n"
            "setp.lt.u32 p3, %i, 4\n"
            "@p3 bra HEAD\n"
            "DONE:\n"
            "stg   [%off], %res\n"
            "halt\n");
        check_converged(run, label);
        require_lanes(gmem_lanes(*run.machine, 0), expect_fn, label);
    }

    // A loop with a way out at the top inside a loop tested at the bottom.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            andi  %outer_lim, %lane, 3
            addi  %outer_lim, %outer_lim, 1
            shri  %inner_lim, %lane, 2
            mov   %total, 0
            mov   %i, 0
        OUTER:
            mov   %j, 0
        INNER:
            setp.ge.u32 p1, %j, %inner_lim
            @p1 bra INNER_DONE
            addi  %total, %total, 1
            addi  %j, %j, 1
            bra   INNER
        INNER_DONE:
            addi  %i, %i, 1
            setp.lt.u32 p0, %i, %outer_lim
            @p0 bra OUTER
        DONE:
            stg   [%off], %total
            halt
        )");
        check_converged(run, "shape 4 inside shape 3");
        require_eq(run.peak_depth, 3u, "shape 4 inside shape 3 peak depth");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) { return ((l & 3u) + 1u) * (l >> 2); },
            "shape 4 inside shape 3");
    }

    // An if / else inside a uniform loop, with uniform arithmetic and ur2r in its arms.
    {
        const auto run = run_divergent(R"(
            sread %lane, LANE_ID
            shli  %off, %lane, 2
            mov   %acc, 0
            umov  %k, 0
        OUTER:
            setp.lt.u32 p0, %lane, 8
            @p0 bra LO
            umov  %u1, 10
            uaddi %u2, %u1, 1
            add   %acc, %acc, %u2
            bra   JOIN
        LO:
            umov  %u3, 3
            ur2r  %v3, %u3
            add   %acc, %acc, %v3
        JOIN:
            uaddi %k, %k, 1
            usetp.lt.u32 p1, %k, 4
            @p1 bra.uni OUTER
            stg   [%off], %acc
            halt
        )");
        check_converged(run, "divergent if/else inside uniform loop");
        require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t l) { return l < 8 ? 12u : 44u; },
            "divergent if/else inside uniform loop");
    }
}

// A branch from an arm to the join the arm runs into anyway: a closing `bra JOIN`, a per-lane
// branch (an if inside, ending at the same join), a loop's way out. Each with lanes split, all
// taken and none taken.
TEST(Divergence, branch_from_an_arm_to_its_own_join) {
    const auto check_clean = [](const DivergentRun& run, uint32_t max_peak, const std::string& what) {
        require_eq(run.machine->divergence_depth(0), 0u, what + ": stack depth at halt");
        require_eq(run.machine->active_mask(0), uint64_t{0xffff}, what + ": active mask at halt");
        require(run.peak_depth <= max_peak, what + ": peak depth " + std::to_string(run.peak_depth) +
            " exceeded " + std::to_string(max_peak));
    };
    const std::string head =
        "sread %lane, LANE_ID\n"
        "shli  %off, %lane, 2\n";
    const std::string tail =
        "JOIN:\n"
        "stg   [%off], %v\n"
        "halt\n";

    for (const uint32_t limit : {8u, 16u, 0u}) {
        const std::string n = std::to_string(limit);

        // Both arms of an if / else end in `bra JOIN`.
        const auto both = run_divergent(head +
            "setp.lt.u32 p0, %lane, " + n + "\n"
            "@p0 bra THEN\n"
            "mov   %v, 10\n"
            "bra   JOIN\n"
            "THEN:\n"
            "mov   %v, 20\n"
            "bra   JOIN\n" + tail);
        check_clean(both, 2, "if / else, second arm ends in bra JOIN, limit " + n);
        require_lanes(gmem_lanes(*both.machine, 0), [&](uint32_t lane) { return lane < limit ? 20u : 10u; },
            "if / else, second arm ends in bra JOIN, limit " + n);

        // The arm of a one-sided if ends in `bra JOIN`.
        const auto one = run_divergent(head +
            "mov   %v, 10\n"
            "setp.lt.u32 p0, %lane, " + n + "\n"
            "@p0 bra JOIN\n"
            "addi  %v, %v, 5\n"
            "bra   JOIN\n" + tail);
        check_clean(one, 2, "if, arm ends in bra JOIN, limit " + n);
        require_lanes(gmem_lanes(*one.machine, 0), [&](uint32_t lane) { return lane < limit ? 10u : 15u; },
            "if, arm ends in bra JOIN, limit " + n);

        // A jump to the join from the middle of the arm, over a line that then never runs.
        const auto early = run_divergent(head +
            "mov   %v, 10\n"
            "setp.lt.u32 p0, %lane, " + n + "\n"
            "@p0 bra JOIN\n"
            "addi  %v, %v, 5\n"
            "bra   JOIN\n"
            "addi  %v, %v, 100\n" + tail);
        check_clean(early, 2, "if, bra JOIN mid-arm, limit " + n);
        require_lanes(gmem_lanes(*early.machine, 0), [&](uint32_t lane) { return lane < limit ? 10u : 15u; },
            "if, bra JOIN mid-arm, limit " + n);
    }

    // An if inside the arm that ends where the arm does: outer taken below `a`, inner below `b`.
    for (const auto& [a, b] : std::vector<std::pair<uint32_t, uint32_t>>{{4u, 8u}, {16u, 0u}, {0u, 16u}, {0u, 0u}}) {
        const std::string what = "outer below " + std::to_string(a) + ", inner below " + std::to_string(b);
        const std::string preds =
            "setp.lt.u32 p0, %lane, " + std::to_string(a) + "\n"
            "setp.lt.u32 p1, %lane, " + std::to_string(b) + "\n";

        const auto in_if = run_divergent(head + preds +
            "mov   %v, 0\n"
            "@p0 bra JOIN\n"
            "mov   %v, 1\n"
            "@p1 bra JOIN\n"
            "mov   %v, 2\n" + tail);
        check_clean(in_if, 4, "per-lane bra JOIN in an if's arm, " + what);
        require_lanes(gmem_lanes(*in_if.machine, 0), [&](uint32_t lane) { return lane < a ? 0u : lane < b ? 1u : 2u; },
            "per-lane bra JOIN in an if's arm, " + what);

        const auto in_else = run_divergent(head + preds +
            "@p0 bra THEN\n"
            "mov   %v, 1\n"
            "bra   JOIN\n"
            "THEN:\n"
            "mov   %v, 2\n"
            "@p1 bra JOIN\n"
            "mov   %v, 3\n"
            "bra   JOIN\n" + tail);
        check_clean(in_else, 4, "per-lane bra JOIN in a second arm, " + what);
        require_lanes(gmem_lanes(*in_else.machine, 0),
            [&](uint32_t lane) { return lane >= a ? 1u : lane < b ? 2u : 3u; },
            "per-lane bra JOIN in a second arm, " + what);

        // An if / else inside the arm whose own `bra JOIN` names the outer join: both end there.
        const auto if_else_in_if = run_divergent(head + preds +
            "mov   %v, 0\n"
            "@p0 bra JOIN\n"
            "mov   %v, 1\n"
            "@p1 bra INNER\n"
            "bra   JOIN\n"
            "INNER:\n"
            "mov   %v, 2\n" + tail);
        check_clean(if_else_in_if, 4, "if / else in an if's arm, one join, " + what);
        require_lanes(gmem_lanes(*if_else_in_if.machine, 0),
            [&](uint32_t lane) { return lane < a ? 0u : lane < b ? 2u : 1u; },
            "if / else in an if's arm, one join, " + what);

        // A loop in the arm, left at the top to the same join (lanes leave after lane & 3 trips).
        const auto loop = run_divergent(head + preds +
            "andi  %lim, %lane, 3\n"
            "mov   %v, 0\n"
            "@p0 bra JOIN\n"
            "HEAD:\n"
            "setp.ge.u32 p2, %v, %lim\n"
            "@p2 bra JOIN\n"
            "addi  %v, %v, 1\n"
            "bra   HEAD\n" + tail);
        check_clean(loop, 4, "loop in an if's arm leaving to JOIN, " + what);
        require_lanes(gmem_lanes(*loop.machine, 0), [&](uint32_t lane) { return lane < a ? 0u : lane & 3u; },
            "loop in an if's arm leaving to JOIN, " + what);
    }
}

// Sixteen lanes leaving a loop by its way out at the top, one per trip: the stack's peak depth
// does not grow with the lanes that have left.
TEST(Divergence, sixteen_lanes_leave_shape4_one_per_trip) {
    const auto run = run_divergent(R"(
        sread %lane, LANE_ID
        shli  %off, %lane, 2
        mov   %trip, 0
    HEAD:
        setp.eq.u32 p0, %trip, %lane
        @p0 bra DONE
        addi  %trip, %trip, 1
        bra   HEAD
    DONE:
        stg   [%off], %trip
        halt
    )");
    require_eq(run.machine->divergence_depth(0), 0u, "stack depth at halt");
    require_eq(run.machine->active_mask(0), uint64_t{0xffff}, "active mask at halt");
    require_eq(run.peak_depth, 2u, "peak stack depth for lanes leaving one per trip");
    require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t lane) { return lane; }, "each lane's exit trip");
}

// Which opcodes need every lane active (requires_uniform_mask), and qtxc's errors where lanes
// may be split: each such instruction, a halt (written or the end of the file), and nesting
// deeper than the divergence stack.
TEST(Divergence, requires_uniform_mask_and_compile_errors) {
    using nanosm::Opcode;
    for (const auto op : {Opcode::bra_uni, Opcode::r2ur, Opcode::ldg_uni, Opcode::lds_uni,
             Opcode::atom_add_uni, Opcode::atom_and_uni, Opcode::atom_xor_uni, Opcode::atom_exch_uni,
             Opcode::mbar_init_i, Opcode::mbar_init_r, Opcode::mbar_arrive,
             Opcode::mbar_arrive_expect_tx_i, Opcode::mbar_arrive_expect_tx_r,
             Opcode::mbar_test_wait_i, Opcode::mbar_test_wait_r, Opcode::mbar_try_wait_i, Opcode::mbar_try_wait_r,
             Opcode::tma_load_1d, Opcode::tma_load_4d, Opcode::tma_store_1d, Opcode::tma_store_4d,
             Opcode::mma_commit, Opcode::acc_ld, Opcode::acc_ld_v8, Opcode::acc_st, Opcode::acc_st_v8,
             nanosm::mma_opcode(0, false), nanosm::mma_opcode(0, true)}) {
        require(nanosm::requires_uniform_mask(op), "expected requires_uniform_mask for " + nanosm::opcode_name(op));
    }
    for (const auto op : {Opcode::umov, Opcode::umovi, Opcode::uadd, Opcode::uaddi, Opcode::usub,
             Opcode::ushl, Opcode::ushr, Opcode::uand, Opcode::uor, Opcode::uxor, Opcode::usread,
             Opcode::usetp_eq, Opcode::usetpi_lt, Opcode::ur2r, Opcode::add, Opcode::fadd, Opcode::fma,
             Opcode::lds, Opcode::sts, Opcode::ldg, Opcode::stg, Opcode::ldg_v8, Opcode::stg_v8,
             Opcode::bra, Opcode::ssy, Opcode::sync, Opcode::fence_sh, Opcode::nop, Opcode::halt}) {
        require(!nanosm::requires_uniform_mask(op), "unexpected requires_uniform_mask for " + nanosm::opcode_name(op));
    }

    const auto& profile = canonical_profile();
    const auto expect_no_internal = [](const std::string& msg, const std::string& what) {
        require(msg.find("_qtxc_") == std::string::npos && msg.find("%qtxc_") == std::string::npos,
            what + ": diagnostic leaked internal name: " + msg);
    };

    // Each instruction that needs every lane active, as the last line of an if's arm.
    const std::string arm_prefix =
        ".param u32 P\n"
        ".param desc D\n"
        ".mbar MB, expect 1\n"
        ".shmem BUF, bytes=64\n"
        ".tmem ACC, rows=64, cols=64\n"
        "sread %lane, LANE_ID\n"
        "umov %u0, 0\n"
        "umov %u1, 1024\n"
        "umov %um, MB\n"
        "umov %ub, BUF\n"
        "umov %ua, ACC\n"
        "setp.lt.u32 p0, %lane, 8\n"
        "@p0 bra JOIN\n";
    for (const auto& [stmt, needle] : std::vector<std::pair<std::string, std::string>>{
             {"bra.uni JOIN", "bra.uni JOIN"},
             {"r2ur %ur, %lane", "r2ur %ur, %lane"},
             {"ld.param.u32 %x, [P]", "ld.param.u32 %x, [P]"},
             {"lds.uni %x, [%u0]", "lds.uni %x, [%u0]"},
             {"ldg.uni %x, [%u0]", "ldg.uni %x, [%u0]"},
             {"atom.add.uni %x, [%u0], %u1", "atom.add.uni %x, [%u0], %u1"},
             {"mbar.arrive [%um]", "mbar.arrive [%um]"},
             {"mbar.try_wait p1, [%um], 0", "mbar.try_wait p1, [%um], 0"},
             {"tma.load.1d [%ub], [D, %u0], [%um]", "tma.load.1d [%ub], [D, %u0], [%um]"},
             {"mma.async.init.m64n64k8 [%ua], [%u0], [%u1]", "mma.async.init.m64n64k8 [%ua], [%u0], [%u1]"},
             {"mma.commit [%um]", "mma.commit [%um]"},
             {"acc.ld %x, [%ua, 64]", "acc.ld %x, [%ua, 64]"},
             {"acc.st [%ua, 64], %lane", "acc.st [%ua, 64], %lane"}}) {
        const auto msg = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(arm_prefix + stmt + "\nJOIN: halt\n", profile);
        }, "uniform op in arm: " + stmt);
        require_mentions(msg, {"line 14:", needle, "requires every lane active"}, stmt);
        expect_no_internal(msg, stmt);
    }

    // The same inside a per-lane loop, in its body and before its test.
    {
        const auto msg = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(
                "sread %lane, LANE_ID\n"
                "mov %i, 0\n"
                "LOOP:\n"
                "r2ur %u, %i\n"
                "addi %i, %i, 1\n"
                "setp.lt.u32 p0, %i, %lane\n"
                "@p0 bra LOOP\n"
                "halt\n", profile);
        }, "r2ur in divergent loop");
        require_mentions(msg, {"line 4:", "r2ur %u, %i", "requires every lane active"}, "r2ur in loop");
        expect_no_internal(msg, "r2ur in loop");

        const auto bra_uni_loop = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(
                "sread %lane, LANE_ID\n"
                "mov %i, 0\n"
                "LOOP:\n"
                "usread %w, WARP_ID\n"
                "usetp.eq.u32 p1, %w, 99\n"
                "@p1 bra.uni DONE\n"
                "addi %i, %i, 1\n"
                "setp.lt.u32 p0, %i, %lane\n"
                "@p0 bra LOOP\n"
                "DONE: halt\n", profile);
        }, "bra.uni in divergent loop");
        require_mentions(bra_uni_loop, {"line 6:", "@p1 bra.uni DONE", "requires every lane active"}, "bra.uni in loop");
    }

    // A written halt in an if's arm, in each arm of an if / else, and in an if inside a loop.
    for (const auto& [src, expected_line, what] : std::vector<std::tuple<std::string, std::string, std::string>>{
             {"sread %l, LANE_ID\nsetp.lt.u32 p0, %l, 8\n@p0 bra J\nhalt\nJ: halt\n", "line 4:", "halt in shape 1"},
             {"sread %l, LANE_ID\nsetp.lt.u32 p0, %l, 8\n@p0 bra E\nmov %x, 1\nhalt\nE: mov %x, 2\nJ: halt\n",
              "line 5:", "halt in shape 2 arm 1"},
             {"sread %l, LANE_ID\nsetp.lt.u32 p0, %l, 8\n@p0 bra E\nmov %x, 1\nbra J\nE: mov %x, 2\nhalt\nJ: halt\n",
              "line 7:", "halt in shape 2 arm 2"},
             {"sread %l, LANE_ID\nmov %i, 0\nLOOP:\nsetp.eq.u32 p1, %l, 0\n@p1 bra SKIP\nhalt\nSKIP:\naddi %i, %i, 1\nsetp.lt.u32 p0, %i, %l\n@p0 bra LOOP\nDONE: halt\n",
              "line 6:", "halt inside if inside loop"}}) {
        const auto msg = error_of<nanosm::SimError>([&] { (void)nanosm::compile_qtx(src, profile); }, what);
        require_mentions(msg, {expected_line, "'halt' cannot run where lanes may be split"}, what);
        expect_no_internal(msg, what);
    }

    // The end of the file inside an arm.
    {
        const auto msg = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(
                "bra START\n"
                "JOIN: halt\n"
                "START:\n"
                "sread %l, LANE_ID\n"
                "setp.lt.u32 p0, %l, 8\n"
                "@p0 bra ELSE\n"
                "mov %x, 1\n"
                "bra JOIN\n"
                "ELSE:\n"
                "mov %x, 2\n", profile);
        }, "implicit EOF halt inside arm");
        require_mentions(msg, {"line 10:", "end of file (implicit halt)", "where lanes may be split"}, "EOF halt");
        expect_no_internal(msg, "EOF halt");
    }

    // Nesting deeper than the profile's divergence stack, on small stacks and on the canonical one.
    {
        auto depth2 = profile;
        depth2.core_divergence_stack_entries = 2;
        const auto msg = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(
                "sread %l, LANE_ID\n"
                "mov %i, 0\n"
                "LOOP:\n"
                "setp.lt.u32 p1, %l, 8\n"
                "@p1 bra ELSE\n"
                "addi %i, %i, 1\n"
                "bra NEXT\n"
                "ELSE:\n"
                "addi %i, %i, 2\n"
                "NEXT:\n"
                "setp.lt.u32 p0, %i, 4\n"
                "@p0 bra LOOP\n"
                "halt\n", depth2);
        }, "depth 3 under stack 2");
        require_mentions(msg, {"line 5:", "@p1 bra ELSE", "depth 3", "core.divergence_stack_entries"}, "depth 3");

        auto depth1 = profile;
        depth1.core_divergence_stack_entries = 1;
        const auto msg1 = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx("sread %l, LANE_ID\nsetp.lt.u32 p0, %l, 8\n@p0 bra J\nmov %x, 1\nJ: halt\n", depth1);
        }, "depth 2 under stack 1");
        require_mentions(msg1, {"line 3:", "@p0 bra J", "depth 2", "core.divergence_stack_entries"}, "depth 2");

        const auto msg10 = error_of<nanosm::SimError>([&] {
            (void)nanosm::compile_qtx(
                "sread %l, LANE_ID\n"
                "setp.lt.u32 p0, %l, 8\n"
                "@p0 bra J1\n"
                "@p0 bra J2\n"
                "@p0 bra J3\n"
                "@p0 bra J4\n"
                "@p0 bra J5\n"
                "mov %x, 1\n"
                "J5: mov %x, 2\n"
                "J4: mov %x, 3\n"
                "J3: mov %x, 4\n"
                "J2: mov %x, 5\n"
                "J1: halt\n", profile);
        }, "5 nested shape 1 under the canonical stack depth");
        require_mentions(msg10, {"line 7:", "@p0 bra J5", "depth 10", "core.divergence_stack_entries"}, "depth 10");
    }
}

// A per-lane branch that makes none of the four shapes is refused with its line and a pointer
// to kernels/diverge.qtx, in the author's names only.
TEST(Divergence, lowered_shape_refusals) {
    const auto& profile = canonical_profile();
    const auto expect_refusal = [&](const std::string& src, std::initializer_list<std::string_view> needles,
                                    const std::string& what) {
        const auto msg = error_of<nanosm::SimError>([&] { (void)nanosm::compile_qtx(src, profile); }, what);
        require_mentions(msg, needles, what);
        require_mentions(msg, {"kernels/diverge.qtx"}, what);
        require(msg.find("_qtxc_") == std::string::npos && msg.find("%qtxc_") == std::string::npos,
            what + ": leaked internal name: " + msg);
    };

    // 1. A branch into the middle of an arm: a bra.uni from outside, and one from the other arm.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "usread %w, WARP_ID\n"
        "usetp.eq.u32 p1, %w, 0\n"
        "@p1 bra.uni MID\n"
        "setp.lt.u32 p0, %l, 8\n"
        "@p0 bra JOIN\n"
        "mov %x, 1\n"
        "MID: mov %x, 2\n"
        "JOIN: halt\n",
        {"line 4:", "@p1 bra.uni MID", "middle of a divergent arm"}, "external jump into middle of arm");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 8\n"
        "@p0 bra ELSE\n"
        "mov %x, 1\n"
        "bra MID\n"
        "bra JOIN\n"
        "ELSE: mov %x, 2\n"
        "MID: mov %x, 3\n"
        "JOIN: halt\n",
        {"line 5:", "bra MID"}, "jump from arm 1 into middle of arm 2");

    // 2. From the first arm of an if / else to the join, other than by the arm's closing jump.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 8\n"
        "setp.lt.u32 p1, %l, 4\n"
        "@p0 bra ELSE\n"
        "@p1 bra JOIN\n"
        "mov %x, 1\n"
        "bra JOIN\n"
        "ELSE: mov %x, 2\n"
        "JOIN: halt\n",
        {"line 5:", "@p1 bra JOIN", "leaves the first arm of an if / else for the join"},
        "per-lane bra from the first arm to the join");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 8\n"
        "@p0 bra ELSE\n"
        "mov %x, 1\n"
        "bra JOIN\n"
        "mov %x, 3\n"
        "bra JOIN\n"
        "ELSE: mov %x, 2\n"
        "JOIN: halt\n",
        {"line 5:", "bra JOIN", "leaves the first arm of an if / else for the join", "closing jump"},
        "jump from the middle of the first arm to the join");

    // 3. A branch out of two regions at once: two ifs, an if and the loop round it, two loops.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 12\n"
        "setp.lt.u32 p1, %l, 8\n"
        "setp.lt.u32 p2, %l, 4\n"
        "@p0 bra OUTER\n"
        "@p1 bra INNER\n"
        "@p2 bra OUTER\n"
        "mov %x, 1\n"
        "INNER: mov %x, 2\n"
        "OUTER: halt\n",
        {"line 7:", "@p2 bra OUTER", "leaves more than one divergent region"}, "per-lane bra out of nested if to outer join");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 12\n"
        "setp.lt.u32 p1, %l, 8\n"
        "@p0 bra OUTER\n"
        "@p1 bra INNER\n"
        "mov %x, 1\n"
        "bra OUTER\n"
        "mov %x, 3\n"
        "INNER: mov %x, 2\n"
        "OUTER: halt\n",
        {"line 7:", "bra OUTER", "leaves more than one divergent region"}, "unconditional bra out of two ifs");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "LOOP:\n"
        "setp.eq.u32 p1, %l, 0\n"
        "@p1 bra SKIP\n"
        "setp.eq.u32 p2, %i, 2\n"
        "@p2 bra DONE\n"
        "mov %x, 1\n"
        "SKIP:\n"
        "addi %i, %i, 1\n"
        "setp.lt.u32 p0, %i, 4\n"
        "@p0 bra LOOP\n"
        "DONE: halt\n",
        {"line 7:", "@p2 bra DONE", "leaves more than one divergent region"}, "per-lane loop exit inside inner if");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "OUTER:\n"
        "mov %j, 0\n"
        "INNER:\n"
        "setp.eq.u32 p1, %l, 3\n"
        "@p1 bra DONE\n"
        "addi %j, %j, 1\n"
        "setp.lt.u32 p2, %j, 3\n"
        "@p2 bra INNER\n"
        "addi %i, %i, 1\n"
        "setp.lt.u32 p0, %i, 3\n"
        "@p0 bra OUTER\n"
        "DONE: halt\n",
        {"line 7:", "@p1 bra DONE", "leaves more than one divergent region"}, "multi-level loop exit");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "LOOP:\n"
        "addi %i, %i, 1\n"
        "setp.eq.u32 p1, %l, 0\n"
        "@p1 bra SKIP\n"
        "bra LOOP\n"
        "SKIP:\n"
        "setp.lt.u32 p0, %i, 4\n"
        "@p0 bra LOOP\n"
        "DONE: halt\n",
        {"line 7:", "bra LOOP", "leaves more than one divergent region"}, "per-lane continue out of if");

    // 4. A loop with two ways in.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "usread %w, WARP_ID\n"
        "usetp.eq.u32 p1, %w, 0\n"
        "mov %i, 0\n"
        "@p1 bra.uni MID\n"
        "HEAD: addi %i, %i, 1\n"
        "MID: addi %i, %i, 1\n"
        "setp.lt.u32 p0, %i, %l\n"
        "@p0 bra HEAD\n"
        "DONE: halt\n",
        {"line 9:", "@p0 bra HEAD", "more than one way in"}, "multi-entry loop");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "usread %w, WARP_ID\n"
        "usetp.eq.u32 p1, %w, 0\n"
        "@p1 bra.uni ALT\n"
        "mov %i, 0\n"
        "bra HEAD\n"
        "ALT: mov %i, 1\n"
        "HEAD: addi %i, %i, 1\n"
        "setp.lt.u32 p0, %i, %l\n"
        "@p0 bra HEAD\n"
        "DONE: halt\n",
        {"line 10:", "@p0 bra HEAD", "more than one way in"}, "single header with two outside incoming edges");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "usread %w, WARP_ID\n"
        "usetp.eq.u32 p1, %w, 0\n"
        "mov %i, 0\n"
        "@p1 bra.uni TEST\n"
        "halt\n"
        "STEP: addi %i, %i, 1\n"
        "TEST: setp.lt.u32 p0, %i, %l\n"
        "@p0 bra STEP\n"
        "DONE: halt\n",
        {"line 9:", "@p0 bra STEP", "entry cannot hold an ssy"}, "conditional jump into mid-entry loop");

    // 5. Ways out of one loop that go to different places.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "HEAD:\n"
        "setp.eq.u32 p1, %l, 0\n"
        "@p1 bra EARLY\n"
        "addi %i, %i, 1\n"
        "setp.lt.u32 p0, %i, 4\n"
        "@p0 bra HEAD\n"
        "DONE: mov %x, 1\n"
        "halt\n"
        "EARLY: mov %x, 2\n"
        "halt\n",
        {"line 8:", "@p0 bra HEAD", "different target than line 5"}, "loop exits to different places");

    // 6. Two per-lane branches back to one loop head.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "HEAD:\n"
        "addi %i, %i, 1\n"
        "setp.eq.u32 p1, %i, 2\n"
        "@p1 bra HEAD\n"
        "setp.lt.u32 p0, %i, %l\n"
        "@p0 bra HEAD\n"
        "DONE: halt\n",
        {"line 6:", "@p1 bra HEAD", "not one of the four divergent branch shapes"}, "inner back-edge to shared header");

    // 7. A loop closed by `@!PT bra HEAD`, which no lane takes.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "HEAD:\n"
        "setp.eq.u32 p0, %i, %l\n"
        "@p0 bra DONE\n"
        "addi %i, %i, 1\n"
        "@!PT bra HEAD\n"
        "DONE: halt\n",
        {"line 7:", "@!PT bra HEAD", "not one of the four divergent branch shapes"}, "@!PT bra loop exit to DONE");
}

// A kernel that writes its own ssy / sync beside plain per-lane branches is left as written.
// Where qtxc writes them, every sync carries the places it can go (sync_targets), and registers
// can then be shared across two regions in a row.
TEST(Divergence, manual_ssy_sync_untouched_and_exact_sync_edges) {
    const auto& profile = canonical_profile();

    // The kernel's own ssy / sync around two plain per-lane branches.
    const std::string manual_src = R"(
        sread %lane, LANE_ID
        shli  %off, %lane, 2
        mov   %x, 0
        setp.lt.u32 p0, %lane, 8
        setp.lt.u32 p1, %lane, 4
        ssy   DONE
        @p0 bra HALF
        mov   %x, 10
        sync
    HALF:
        @p1 bra LOW
        mov   %x, 20
        sync
    LOW:
        mov   %x, 30
        sync
    DONE:
        stg   [%off], %x
        halt
    )";
    const auto manual_prog = nanosm::compile_qtx(manual_src, profile);
    uint32_t ssy_count = 0, sync_count = 0;
    for (std::size_t i = 0; i < manual_prog.instructions.size(); ++i) {
        if (manual_prog.instructions[i].opcode == nanosm::Opcode::ssy) ++ssy_count;
        if (manual_prog.instructions[i].opcode == nanosm::Opcode::sync) ++sync_count;
        require(manual_prog.sync_targets[i].empty(), "manual kernel got exact sync_targets");
    }
    require_eq(ssy_count, 1u, "manual ssy count unchanged");
    require_eq(sync_count, 3u, "manual sync count unchanged");
    const auto manual_run = run_divergent(nanosm::assemble_asm(nanosm::emit_asm(manual_prog), profile));
    require_lanes(gmem_lanes(*manual_run.machine, 0), [](uint32_t l) { return l < 4 ? 30u : l < 8 ? 20u : 10u; },
        "manual ssy/sync beside two per-lane branches");

    // Where each sync qtxc writes can go, for the four shapes.
    const auto label_pc = [](const nanosm::AssemblyProgram& prog, const std::string& name) -> std::size_t {
        for (const auto& l : prog.labels) {
            if (l.name == name) return l.instruction_index;
        }
        throw std::runtime_error("label not found: " + name);
    };
    const auto sync_edges = [](const nanosm::AssemblyProgram& prog) {
        std::vector<std::vector<std::size_t>> edges;
        for (std::size_t i = 0; i < prog.instructions.size(); ++i) {
            if (prog.instructions[i].opcode == nanosm::Opcode::sync) edges.push_back(prog.sync_targets[i]);
        }
        return edges;
    };

    // Shape 1: S: sync -> {JOIN}.
    const auto s1 = nanosm::compile_qtx(
        "sread %l, LANE_ID\nmov %x, 0\nsetp.lt.u32 p0, %l, 8\n@p0 bra JOIN\nmov %x, 1\nJOIN: halt\n", profile);
    require_eq(sync_edges(s1), std::vector<std::vector<std::size_t>>{{label_pc(s1, "JOIN")}}, "shape 1 sync_targets");

    // Shape 2: the first arm's sync -> {ELSE, JOIN}, the second's -> {JOIN}.
    const auto s2 = nanosm::compile_qtx(
        "sread %l, LANE_ID\nsetp.lt.u32 p0, %l, 8\n@p0 bra ELSE\nmov %x, 1\nbra JOIN\nELSE: mov %x, 2\nJOIN: halt\n",
        profile);
    require_eq(sync_edges(s2),
        std::vector<std::vector<std::size_t>>{{label_pc(s2, "ELSE"), label_pc(s2, "JOIN")}, {label_pc(s2, "JOIN")}},
        "shape 2 sync_targets");

    // Shape 3: sync -> {HEAD, DONE}.
    const auto s3 = nanosm::compile_qtx(
        "sread %l, LANE_ID\nmov %i, 0\nHEAD: addi %i, %i, 1\nsetp.lt.u32 p0, %i, %l\n@p0 bra HEAD\nDONE: halt\n",
        profile);
    require_eq(sync_edges(s3),
        std::vector<std::vector<std::size_t>>{{label_pc(s3, "HEAD"), label_pc(s3, "DONE")}},
        "shape 3 sync_targets");

    // Shape 4: sync -> {B, DONE}.
    const auto s4 = nanosm::compile_qtx(
        "sread %l, LANE_ID\nmov %i, 0\nHEAD: setp.ge.u32 p0, %i, %l\n@p0 bra DONE\naddi %i, %i, 1\nbra HEAD\nDONE: halt\n",
        profile);
    const auto s4_edges = sync_edges(s4);
    require_eq(s4_edges.size(), std::size_t{1}, "shape 4 sync count");
    require_eq(s4_edges[0].size(), std::size_t{2}, "shape 4 sync edge count");
    require_eq(s4_edges[0][1], label_pc(s4, "DONE"), "shape 4 sync DONE target");
    require(s4.instructions[s4_edges[0][0]].opcode == nanosm::Opcode::addi, "shape 4 sync B target");

    // Two if / else in a row on a small register file, plain and with their own ssy / sync.
    auto small_rf = profile;
    small_rf.rf_rows_per_bank = 9;
    std::string reuse_lowered = ".warps 1\nsread %l, LANE_ID\nshli %off, %l, 2\nsetp.lt.u32 p0, %l, 8\n";
    std::string reuse_manual = reuse_lowered;
    for (int region = 0; region < 2; ++region) {
        const std::string r = std::to_string(region);
        std::string defs, arm2;
        for (int k = 0; k < 10; ++k) {
            defs += "addi %v" + r + "_" + std::to_string(k) + ", %l, " + std::to_string(k + 1) + "\n";
        }
        arm2 += "E" + r + ":\n";
        for (int k = 0; k < 10; ++k) {
            arm2 += "addi %s" + r + ", %v" + r + "_" + std::to_string(k) + ", 1\n";
        }
        const std::string post = "J" + r + ":\nstg [%off + " + std::to_string(64 * region) + "], %s" + r + "\n";
        reuse_lowered += defs + "@p0 bra E" + r + "\nmov %s" + r + ", 1\nbra J" + r + "\n" + arm2 + post;
        reuse_manual += defs + "ssy J" + r + "\n@p0 bra E" + r + "\nmov %s" + r + ", 1\nsync\n" + arm2 + "sync\n" + post;
    }
    reuse_lowered += "halt\n";
    reuse_manual += "halt\n";
    const auto tight = nanosm::compile_qtx(reuse_lowered, small_rf);
    require(tight.register_count <= 18, "exact sync edges did not allow register reuse across sequential if/else: got " +
        std::to_string(tight.register_count));
    expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(reuse_manual, small_rf); },
        {".warps 1 leaves each warp"}, "manual over-approximate sync edges exceed the small register file");
}

// Per-lane if / else with a global load issued before the branch and read after
// the join: neither the branch nor either compiler-placed sync waits on the
// load, and the reader waits. Checked under split, all taken, and none taken.
TEST(Divergence, sync_schedule_load_before_if_else_read_after_join) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
.param u32 LIMIT
        sread  %lane, LANE_ID
        shli   %addr, %lane, 2
        ld.param.u32 %lim, [LIMIT]
        setp.lt.u32 p0, %lane, %lim
        ldg    %val, [%addr]
@p0     bra    ELSE
        mov    %acc, 10
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        bra    JOIN
ELSE:
        mov    %acc, 20
        addi   %acc, %acc, 2
        addi   %acc, %acc, 2
        addi   %acc, %acc, 2
        addi   %acc, %acc, 2
        addi   %acc, %acc, 2
JOIN:
        addi   %acc, %acc, 100
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        add    %out, %val, %acc
        stg    [%addr + 64], %out
        halt
)";
    const auto program = nanosm::compile_qtx(source, profile);
    std::size_t ldg_idx = program.instructions.size(), bra_idx = ldg_idx, add_idx = ldg_idx;
    std::vector<std::size_t> syncs;
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
        const auto op = program.instructions[i].opcode;
        if (op == nanosm::Opcode::ldg) ldg_idx = i;
        else if (op == nanosm::Opcode::bra) bra_idx = i;
        else if (op == nanosm::Opcode::sync) syncs.push_back(i);
        else if (op == nanosm::Opcode::add) add_idx = i;
    }
    require(ldg_idx < program.instructions.size() && bra_idx < program.instructions.size() &&
            add_idx < program.instructions.size() && syncs.size() == 2,
        "unexpected instruction layout in if/else pre-branch load test");
    const auto load_bit = static_cast<uint8_t>(1u << program.instructions[ldg_idx].control.set_depbar);
    require_eq(program.instructions[bra_idx].control.wait_mask, uint8_t{0}, "per-lane bra waited on in-flight load");
    for (const auto s : syncs) {
        require(!program.sync_targets[s].empty(), "if/else sync lacks exact targets");
        require_eq(program.instructions[s].control.wait_mask, uint8_t{0}, "if/else sync waited on in-flight load");
    }
    require_eq(program.instructions[add_idx].control.wait_mask, load_bit,
        "post-join reader did not wait on the load's depbar");

    auto drained = program;
    const auto drain_mask = static_cast<uint8_t>(load_bit | (1u << program.instructions[ldg_idx].control.read_depbar));
    for (const auto s : syncs) drained.instructions[s].control.wait_mask = drain_mask;
    drained.instructions[add_idx].control.wait_mask = 0;
    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
    const auto drained_kernel = nanosm::assemble_asm(nanosm::emit_asm(drained), profile);

    for (const auto& [limit, raw_label] : std::array<std::pair<uint32_t, const char*>, 3>{
             {{8u, "split"}, {16u, "all taken"}, {0u, "none taken"}}}) {
        const std::string label(raw_label);
        auto make_launch = [&] {
            auto launch = launch_warps(1);
            auto& gmem = image_bytes(launch.gmem_image, 128);
            for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 100 + lane);
            launch.args = {{"LIMIT", uint64_t{limit}}};
            return launch;
        };
        nanosm::Machine machine(profile, kernel, make_launch());
        machine.run();
        require_eq(machine.divergence_depth(0), 0u, label + ": stack depth");
        require_eq(machine.active_mask(0), uint64_t{0xffff}, label + ": active mask");
        require_lanes(gmem_lanes(machine, 64), [&](uint32_t lane) {
            return (lane < limit ? 232u : 217u) + lane;
        }, "pre-branch load across if/else (" + label + ")");

        nanosm::Machine drained_machine(profile, drained_kernel, make_launch());
        drained_machine.run();
        require(machine.cycle() < drained_machine.cycle(),
            label + ": non-draining sync did not beat drained baseline (" +
            std::to_string(machine.cycle()) + " vs " + std::to_string(drained_machine.cycle()) + ")");
    }

#if NANOSM_SANITIZER
    auto missing = program;
    missing.instructions[add_idx].control.wait_mask = 0;
    auto launch = launch_warps(1);
    auto& gmem = image_bytes(launch.gmem_image, 128);
    for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 100 + lane);
    launch.args = {{"LIMIT", uint64_t{8}}};
    nanosm::Machine bad(profile, nanosm::assemble_asm(nanosm::emit_asm(missing), profile), std::move(launch));
    expect_panic(bad, {"RAW"}, "dropping the post-join reader wait");
#endif
}

// A global load issued inside the first arm of a per-lane if / else and read after the join
// stays in flight across both arms' syncs. Exact answers with lanes split, all taken and none
// taken.
TEST(Divergence, sync_schedule_load_in_arm1_read_after_join) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
.param u32 LIMIT
        sread  %lane, LANE_ID
        shli   %addr, %lane, 2
        ld.param.u32 %lim, [LIMIT]
        setp.lt.u32 p0, %lane, %lim
        mov    %val, 500
        mov    %acc, 0
@p0     bra    ELSE
        ldg    %val, [%addr]
        mov    %acc, 10
        bra    JOIN
ELSE:
        mov    %acc, 20
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
JOIN:
        addi   %acc, %acc, 100
        addi   %acc, %acc, 1
        add    %out, %val, %acc
        stg    [%addr + 64], %out
        halt
)";
    const auto program = nanosm::compile_qtx(source, profile);
    std::size_t ldg_idx = program.instructions.size(), add_idx = ldg_idx;
    std::vector<std::size_t> syncs;
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
        const auto op = program.instructions[i].opcode;
        if (op == nanosm::Opcode::ldg) ldg_idx = i;
        else if (op == nanosm::Opcode::sync) syncs.push_back(i);
        else if (op == nanosm::Opcode::add) add_idx = i;
    }
    require(ldg_idx < program.instructions.size() && add_idx < program.instructions.size() && syncs.size() == 2,
        "unexpected instruction layout in arm1 load test");
    for (const auto s : syncs) {
        require_eq(program.instructions[s].control.wait_mask, uint8_t{0}, "sync drained arm1 load");
    }
    require_eq(program.instructions[add_idx].control.wait_mask,
        static_cast<uint8_t>(1u << program.instructions[ldg_idx].control.set_depbar),
        "post-join reader did not wait on arm1 load depbar");

    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
    for (const auto& [limit, raw_label] : std::array<std::pair<uint32_t, const char*>, 3>{
             {{8u, "split"}, {16u, "all taken"}, {0u, "none taken"}}}) {
        const std::string label(raw_label);
        auto launch = launch_warps(1);
        auto& gmem = image_bytes(launch.gmem_image, 128);
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 100 + lane);
        launch.args = {{"LIMIT", uint64_t{limit}}};
        nanosm::Machine machine(profile, kernel, std::move(launch));
        machine.run();
        require_eq(machine.divergence_depth(0), 0u, label + ": stack depth");
        require_eq(machine.active_mask(0), uint64_t{0xffff}, label + ": active mask");
        require_lanes(gmem_lanes(machine, 64), [&](uint32_t lane) {
            return lane < limit ? 626u : 211u + lane;
        }, "arm1 load read after join (" + label + ")");
    }
}

// A per-lane loop keeping a load in flight across its sync, two registers in turn: the loads
// of %a before and inside the loop share one depbar, %b takes another, and the branch and the
// sync wait for neither. Exact lane sums with lanes split, all taken and none taken.
TEST(Divergence, sync_schedule_per_lane_loop_load_in_flight) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
.param u32 MASK
.param u32 BASE
        sread  %lane, LANE_ID
        ld.param.u32 %mask, [MASK]
        ld.param.u32 %base, [BASE]
        and    %trips, %lane, %mask
        add    %trips, %trips, %base
        shli   %ptr, %lane, 2
        mov    %sum, 0
        mov    %i, 0
        ldg    %a, [%ptr]
        addi   %ptr, %ptr, 64
HEAD:
        ldg    %b, [%ptr]
        addi   %ptr, %ptr, 64
        add    %sum, %sum, %a
        ldg    %a, [%ptr]
        addi   %ptr, %ptr, 64
        add    %sum, %sum, %b
        addi   %i, %i, 1
        setp.lt.u32 p0, %i, %trips
@p0     bra    HEAD
DONE:
        add    %sum, %sum, %a
        shli   %out, %lane, 2
        stg    [%out + 1024], %sum
        halt
)";
    const auto program = nanosm::compile_qtx(source, profile);
    std::vector<std::size_t> loads, sum_adds;
    std::size_t bra_idx = program.instructions.size(), sync_idx = bra_idx;
    const auto sum_reg = number_of(program.register_names, "sum");
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
        const auto& inst = program.instructions[i];
        if (inst.opcode == nanosm::Opcode::ldg) loads.push_back(i);
        else if (inst.opcode == nanosm::Opcode::add && inst.dst == sum_reg) sum_adds.push_back(i);
        else if (inst.opcode == nanosm::Opcode::bra) bra_idx = i;
        else if (inst.opcode == nanosm::Opcode::sync) sync_idx = i;
    }
    require(loads.size() == 3 && sum_adds.size() == 3 &&
            bra_idx < program.instructions.size() && sync_idx < program.instructions.size(),
        "unexpected instruction layout in per-lane pipelined loop test");
    const auto bar_a_pro = program.instructions[loads[0]].control.set_depbar;
    const auto bar_b_loop = program.instructions[loads[1]].control.set_depbar;
    const auto bar_a_loop = program.instructions[loads[2]].control.set_depbar;
    require_eq(bar_a_loop, bar_a_pro, "loop load of %a did not reuse prologue %a depbar");
    require(bar_b_loop != bar_a_pro, "in-flight %b load collided with %a depbar");
    require_eq(program.instructions[bra_idx].control.wait_mask, uint8_t{0}, "loop branch drained in-flight load");
    require_eq(program.instructions[sync_idx].control.wait_mask, uint8_t{0}, "loop sync drained in-flight load");
    require_eq(program.instructions[sum_adds[0]].control.wait_mask, static_cast<uint8_t>(1u << bar_a_pro),
        "loop %a consumer wait mask");
    require_eq(program.instructions[sum_adds[1]].control.wait_mask, static_cast<uint8_t>(1u << bar_b_loop),
        "loop %b consumer wait mask");
    require_eq(program.instructions[sum_adds[2]].control.wait_mask, static_cast<uint8_t>(1u << bar_a_pro),
        "post-loop %a consumer wait mask");

    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
    auto drained = program;
    drained.instructions[sync_idx].control.wait_mask |= static_cast<uint8_t>(1u << bar_a_loop);
    const auto drained_kernel = nanosm::assemble_asm(nanosm::emit_asm(drained), profile);

    for (const auto& [mask, base, raw_label] : std::array<std::tuple<uint32_t, uint32_t, const char*>, 3>{
             {{3u, 1u, "split"}, {0u, 3u, "all taken"}, {0u, 1u, "none taken"}}}) {
        const std::string label(raw_label);
        auto make_launch = [&] {
            auto launch = launch_warps(1);
            auto& gmem = image_bytes(launch.gmem_image, 2048);
            for (uint32_t step = 0; step < 12; ++step) {
                for (uint32_t lane = 0; lane < 16; ++lane) {
                    write_u32(gmem, 64 * step + 4 * lane, (step + 1) * 10 + lane);
                }
            }
            launch.args = {{"MASK", uint64_t{mask}}, {"BASE", uint64_t{base}}};
            return launch;
        };
        nanosm::Machine machine(profile, kernel, make_launch());
        machine.run();
        require_eq(machine.divergence_depth(0), 0u, label + ": stack depth");
        require_eq(machine.active_mask(0), uint64_t{0xffff}, label + ": active mask");
        require_lanes(gmem_lanes(machine, 1024), [&](uint32_t lane) {
            const uint32_t trips = (lane & mask) + base;
            uint32_t total = 0;
            for (uint32_t step = 0; step <= 2 * trips; ++step) total += (step + 1) * 10 + lane;
            return total;
        }, "per-lane pipelined loop sums (" + label + ")");

        if (mask != 0) {
            nanosm::Machine drained_machine(profile, drained_kernel, make_launch());
            drained_machine.run();
            require(machine.cycle() < drained_machine.cycle(),
                "split per-lane pipelined loop did not beat drained sync (" +
                std::to_string(machine.cycle()) + " vs " + std::to_string(drained_machine.cycle()) + ")");
        }
    }
}

// An ex2 before a per-lane loop pays its stall once, on the ssy at the loop's entry, and not
// inside the loop. Read after a one-trip loop, the ssy's stall counts the cycles through the
// loop's sync and the sync carries none.
TEST(Divergence, sync_schedule_pre_loop_ex2_paid_outside_per_lane_loop) {
    const auto& profile = canonical_profile();

    // (a) The ex2 is read inside the loop.
    {
        const std::string source = R"(
.param u32 MASK
.param u32 BASE
        sread  %lane, LANE_ID
        shli   %off, %lane, 2
        ld.param.u32 %mask, [MASK]
        ld.param.u32 %base, [BASE]
        and    %lim, %lane, %mask
        add    %lim, %lim, %base
        mov    %in, 1.0
        mov    %acc, 1.0
        mov    %i, 0
        ex2    %scale, %in
HEAD:
        mov    %pad, 0
        fmul   %acc, %acc, %scale
        addi   %i, %i, 1
        setp.lt.u32 p0, %i, %lim
@p0     bra    HEAD
DONE:
        stg    [%off], %acc
        halt
)";
        const auto program = nanosm::compile_qtx(source, profile);
        const auto ex2 = std::find_if(program.instructions.begin(), program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::ex2; });
        require(ex2 != program.instructions.end() && ex2 + 2 < program.instructions.end(),
            "missing ex2 in per-lane loop test");
        const auto ssy = ex2 + 1;
        const auto head_mov = ex2 + 2;
        const auto bra = std::find_if(head_mov, program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::bra; });
        const auto sync = std::find_if(bra, program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::sync; });
        require(ssy->opcode == nanosm::Opcode::ssy && head_mov->opcode == nanosm::Opcode::mov &&
                bra != program.instructions.end() && sync != program.instructions.end(),
            "unexpected instruction layout in pre-loop ex2 test");
        const auto ex2_dist = nanosm::issue_to_visible(*ex2, profile) - nanosm::issue_register_stages;
        require_eq(ssy->control.stall, static_cast<uint8_t>(ex2_dist - 2),
            "entry ssy did not pay the pre-loop ex2 stall");
        require_eq(head_mov->control.stall, uint8_t{0}, "loop head carried pre-loop ex2 stall");
        require_eq(bra->control.stall, uint8_t{0}, "loop back-edge branch carried pre-loop ex2 stall");
        require_eq(sync->control.stall, uint8_t{0}, "loop sync carried pre-loop ex2 stall");

        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
        for (const auto& [mask, base, raw_label] : std::array<std::tuple<uint32_t, uint32_t, const char*>, 3>{
                 {{3u, 1u, "split"}, {0u, 4u, "all taken"}, {0u, 1u, "none taken"}}}) {
            const std::string label(raw_label);
            auto launch = launch_warps(1);
            (void)image_bytes(launch.gmem_image, 64);
            launch.args = {{"MASK", uint64_t{mask}}, {"BASE", uint64_t{base}}};
            nanosm::Machine machine(profile, kernel, std::move(launch));
            machine.run();
            require_eq(machine.divergence_depth(0), 0u, label + ": stack depth");
            require_eq(machine.active_mask(0), uint64_t{0xffff}, label + ": active mask");
            require_lanes(gmem_lanes(machine, 0), [&](uint32_t lane) {
                const uint32_t trips = (lane & mask) + base;
                return nanosm::float_bits(static_cast<float>(1u << trips));
            }, "pre-loop ex2 result (" + label + ")");
        }
    }

    // (b) The ex2 is read after a one-trip loop's sync and three independent instructions.
    {
        const std::string source = R"(
        sread  %lane, LANE_ID
        shli   %off, %lane, 2
        setp.lt.u32 p0, %lane, 0
        mov    %in, 1.0
        mov    %acc, 3.0
        ex2    %scale, %in
HEAD:
@p0     bra    HEAD
DONE:
        mov    %pad0, 0
        mov    %pad1, 0
        mov    %pad2, 0
        fmul   %out, %acc, %scale
        stg    [%off], %out
        halt
)";
        const auto program = nanosm::compile_qtx(source, profile);
        const auto ex2 = std::find_if(program.instructions.begin(), program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::ex2; });
        const auto sync = std::find_if(program.instructions.begin(), program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::sync; });
        require(ex2 != program.instructions.end() && ex2 + 1 < program.instructions.end() &&
                sync != program.instructions.end(), "missing instructions in post-sync ex2 test");
        const auto ssy = ex2 + 1;
        require(ssy->opcode == nanosm::Opcode::ssy, "ssy does not immediately follow ex2");
        const auto ex2_dist = nanosm::issue_to_visible(*ex2, profile) - nanosm::issue_register_stages;
        const auto expected_stall = static_cast<uint8_t>(
            ex2_dist - 1 - 2 * nanosm::branch_not_taken_interval - 3);
        require_eq(ssy->control.stall, expected_stall, "entry ssy stall walking through exact sync");
        require_eq(sync->control.stall, uint8_t{0}, "exact sync drained pre-loop ex2");

        auto launch = launch_warps(1);
        (void)image_bytes(launch.gmem_image, 64);
        nanosm::Machine machine(profile, nanosm::assemble_asm(nanosm::emit_asm(program), profile), launch);
        machine.run();
        require_lanes(gmem_lanes(machine, 0), nanosm::float_bits(6.0f), "post-sync ex2 result");

#if NANOSM_SANITIZER
        auto short_prog = program;
        const auto ssy_idx = static_cast<std::size_t>(ssy - program.instructions.begin());
        short_prog.instructions[ssy_idx].control.stall = static_cast<uint8_t>(expected_stall - 1);
        nanosm::Machine bad(profile, nanosm::assemble_asm(nanosm::emit_asm(short_prog), profile), launch);
        expect_panic(bad, {"RF RAW hazard"}, "under-stalled entry ssy across exact sync");
#endif
    }
}

// Forced register reuse across a per-lane if / else on a small register file: the first arm's
// load destination and the second arm's writer share one register, the first arm's sync waits
// for nothing, and the second arm's writer waits for the first arm's load.
TEST(Divergence, sync_schedule_forced_reuse_in_arm2_waits_for_arm1_load) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 3;
    const std::string source = R"(
.warps 1
.param u32 LIMIT
        sread  %lane, LANE_ID
        shli   %addr, %lane, 2
        ld.param.u32 %lim, [LIMIT]
        setp.lt.u32 p0, %lane, %lim
        mov    %a, 10
        mov    %b, 20
        mov    %c, 30
        mov    %d, 40
@p0     bra    ARM2
        ldg    %tmp, [%addr]
        bra    JOIN
ARM2:
        mov    %fresh, 77
        add    %a, %a, %fresh
JOIN:
        add    %s0, %a, %b
        add    %s1, %c, %d
        add    %sum, %s0, %s1
        stg    [%addr + 64], %sum
        halt
)";
    const auto program = nanosm::compile_qtx(source, small);
    require(program.register_count <= 6, "small profile did not constrain the register count");
    const auto tmp_reg = number_of(program.register_names, "tmp");
    const auto fresh_reg = number_of(program.register_names, "fresh");
    require_eq(fresh_reg, tmp_reg, "expected Arm 2's %fresh to share Arm 1's %tmp physical register");

    const auto ldg = std::find_if(program.instructions.begin(), program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::ldg; });
    const auto sync1 = std::find_if(ldg, program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::sync; });
    const auto fresh_write = std::find_if(sync1, program.instructions.end(),
        [&](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::mov && inst.dst == fresh_reg; });
    require(ldg != program.instructions.end() && sync1 != program.instructions.end() &&
            fresh_write != program.instructions.end(), "missing instructions in Arm 2 reuse test");
    require_eq(sync1->control.wait_mask, uint8_t{0}, "Arm 1 sync drained in-flight load");
    require((fresh_write->control.wait_mask & (1u << ldg->control.set_depbar)) != 0,
        "Arm 2 writer of shared physical register did not wait on Arm 1 load depbar");

    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), small);
    for (const auto& [limit, raw_label] : std::array<std::pair<uint32_t, const char*>, 3>{
             {{8u, "split"}, {16u, "all taken"}, {0u, "none taken"}}}) {
        const std::string label(raw_label);
        auto launch = launch_warps(1);
        auto& gmem = image_bytes(launch.gmem_image, 128);
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 999 + lane);
        launch.args = {{"LIMIT", uint64_t{limit}}};
        nanosm::Machine machine(small, kernel, std::move(launch));
        machine.run();
        require_eq(machine.divergence_depth(0), 0u, label + ": stack depth");
        require_eq(machine.active_mask(0), uint64_t{0xffff}, label + ": active mask");
        require_lanes(gmem_lanes(machine, 64), [&](uint32_t lane) {
            return lane < limit ? 177u : 100u;
        }, "Arm 2 register reuse result (" + label + ")");
    }

#if NANOSM_SANITIZER
    auto missing = program;
    const auto write_idx = static_cast<std::size_t>(fresh_write - program.instructions.begin());
    missing.instructions[write_idx].control.wait_mask = 0;
    auto launch = launch_warps(1);
    auto& gmem = image_bytes(launch.gmem_image, 128);
    for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 999 + lane);
    launch.args = {{"LIMIT", uint64_t{8}}};
    nanosm::Machine bad(small, nanosm::assemble_asm(nanosm::emit_asm(missing), small), std::move(launch));
    expect_panic(bad, {"RF W"}, "dropping Arm 2 writer wait for Arm 1 load");
#endif
}
