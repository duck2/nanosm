// Divergence: ssy, the divergent bra
// (@p bra), sync, the per-warp active mask and the SM's divergence stack.
// Every entry is a (mask, pc) pair; a sync always pops one and switches to
// it. Each arm ends in its own sync; the label after the last arm is an
// ordinary instruction. Smoke tests: per-lane if / else, an arm no lane
// takes, the timing facts the design rests on, and the refusals and PANICs.
// Then masked instructions (@p / @!p on the per-lane instructions) and every
// writer class under a partial active mask.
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

// Lane l's global words 0 and 256 hold 100 + l and 0xdead, its shared words
// 0 and 512 hold 200 + l and 0xbeef.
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

// A per-lane if / else: even lanes write 11, odd lanes 22, into the same
// register; one stg after the join stores all sixteen. The fall-through arm
// (odd) runs first and ends in a sync that pops the even lanes (EVEN, the
// next instruction); theirs pops the ssy's entry (JOIN, the next instruction
// again). The stack holds two entries; the joined stg issues once, under the
// full mask. The timing: a divergent bra that pushes falls through like a
// not-taken branch, a sync that pops its own pc + 8 goes on like a not-taken
// one (both syncs here), an ssy holds nothing, each at least its own stall.
// With every lane falling, the odd arm's sync pops the ssy's entry, JOIN, past
// the empty even arm: a redirect like a taken branch.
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

// An arm no lane takes pushes nothing: every lane taken is a jump, no lane
// taken a fall-through; only the ssys' entries reach the stack. The arm
// that runs alone ends in a sync that pops the ssy's entry: past the other
// arm (a redirect) or, for the last arm, the next instruction.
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
    require_eq(run.peak_depth, 1, "peak depth (1: the ssys' only)");
    require(run.masks == std::vector<uint64_t>{0xffff}, "the mask changed:" + describe_masks(run.masks));
    for (const uint32_t pc : {48u, 56u, 112u, 120u}) {
        require(issued_at(*run.machine, pc).empty(), "an arm no lane takes ran (pc " + std::to_string(pc) + ")");
    }
}

// A uniform operation in an arm is the sanitizer's PANIC (bra.uni included:
// it is a promise about the whole warp), and so is a halt inside an arm.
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
    // A halt directly behind an ssy issues in the cycle the ssy's push
    // resolves (an ssy does not hold its warp); the check counts that push.
    nanosm::Machine machine(canonical_profile(), compile("ssy JOIN\nhalt\nJOIN: halt\n"), launch_warps(1));
    expect_panic(machine, {"halt inside a divergent region (1 divergence stack entries left, active mask 0xffff)"},
        "halt directly behind an ssy");
}

// The machine's own PANICs: a push onto a full stack (two entries here) and
// a sync on an empty one.
TEST(Divergence, stack_overflow_and_empty_sync_panic) {
    auto small = canonical_profile();
    small.core_divergence_stack_entries = 2;
    nanosm::Machine overflow(small, compile("ssy A\nssy A\nssy A\nA: sync\nhalt\n", small), launch_warps(1));
    expect_panic(overflow, {"divergence stack overflow: warp 0 already holds 2 entries"}, "overflow");
    nanosm::Machine empty(canonical_profile(), compile("sync\nhalt\n"), launch_warps(1));
    expect_panic(empty, {"sync with an empty divergence stack"}, "empty sync");
}

// Masked instructions: the operation runs and its result is written with a
// mask, the predicate's lanes. p0 holds the odd lanes. Masked arithmetic,
// sread, the special-function unit, setp (its predicate bit kept where the
// write mask is off), ldg / stg and lds / sts write (or send) only the lanes
// their write mask names; inside a divergent region the lanes are the active
// mask AND the write mask. And the active mask alone is a write enable for
// every per-lane writer: register writers under 0x0f0f, memory under 0x00f0.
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
        require_eq(machine.trace().summary().lsu_sectors, 16, "gmem requests (8 + 8)");
    }
    {
        // An arithmetic write, a special register, ur2r, the special-function
        // unit, a conversion, a vector compare and a uniform compare under
        // 0x0f0f; the predicates come back out through divergent branches.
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
        // A scalar global load and store and a shared load and store under
        // 0x00f0: only the active lanes are requested (four sectors each way).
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
        require_eq(summary.lsu_sectors, 8, "gmem requests (4 for the load and 4 for the store)");
        require_eq(summary.lsu_useful_bytes, 32, "useful bytes");
    }
}

// Timing never depends on the write mask. The same program with p0 set in every
// lane and in none: every instruction issues at the same cycle (the
// special-function unit takes its full cycles, depbars are set and waited
// for alike). With no lane on, the ldg / lds / stg / sts make no request and
// leave memory and registers alone; each leaves its queue at its issue + 1
// (its predicate's sample), giving back its depbars, so the consumer waiting
// for the ldg's depbar issues 2 cycles after it. Nor on the active mask: two
// back-to-back SFU operations, and an arithmetic write and its consumer, are
// as far apart under one active lane as under sixteen.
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
        require(ldg.size() == 1 && addi.size() == 3, "the ldg and the three addis did not issue once each");
        require(addi[1] == ldg[0] + 2,
            "the ldg's consumer issued " + std::to_string(addi[1] - ldg[0]) + " cycles after it (want 2)");
    }
    // The fixed instructions (ex2, ex2, addi, then the two consumers, which
    // wait for depbars) at the same cycles both ways: only the first three.
    require(issues[0].size() >= 3 && issues[1].size() >= 3 &&
            std::equal(issues[0].begin(), issues[0].begin() + 3, issues[1].begin()),
        "fixed issue cycles depend on the write mask");

    // A real store still in flight and an empty one on the same depbar (qtxc
    // gives every store one), then a wait. The empty store owes exactly one
    // decrement (an extra one would underflow, a missing one would never let
    // the wait go) and the real write still lands.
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
    require_eq(distances[0], distances[1], "issue distances under one lane, against sixteen");
}

// What refuses to be masked: qtxc, the assembler and kernel load, by name.
// And mov rD, rS: the register form is addi rD, rS, 0, so it can be masked.
TEST(Divergence, write_mask_refusals) {
    for (const auto& masked : std::vector<std::pair<std::string, std::string>>{
             {"@p0 uadd ur1, ur1, ur1", "uadd"}, {"@p0 usetp.eq.u32 p1, ur1, 0", "usetp.eq.u32"},
             {"@p0 r2ur ur1, r1", "r2ur"}, {"@!p0 lds.uni r1, [ur1]", "lds.uni"},
             {"@p0 mbar.arrive [ur1]", "mbar.arrive"},
             {"@p0 halt", "halt"}, {"@p0 sync", "sync"}, {"@p0 ssy L", "ssy"}, {"@p0 fence.sh", "fence.sh"}}) {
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
    // mov rD, rS is addi rD, rS, 0 (and prints as that); mov rD, IMM stays mov.
    const auto moves = compile("mov r1, r2\nmov r1, 2\nhalt\n");
    const auto move = nanosm::decode(moves.words.at(0));
    require(move.opcode == nanosm::Opcode::addi && move.dst == 1 && move.src0 == 2 && move.imm == 0 &&
            nanosm::format_instruction(move, false) == "addi r1, r2, 0",
        "mov r1, r2: " + nanosm::format_instruction(move));
    require(nanosm::decode(moves.words.at(1)).opcode == nanosm::Opcode::mov, "mov r1, 2 is not mov");
    // A masked instruction needs no divergence stack: a profile without one
    // runs it (here the register form of mov, masked).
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
    // What does need the divergence stack (ssy, a predicated bra, sync) is
    // refused on that profile by qtxc, the assembler and kernel load. The
    // kernel for the load is assembled under the canonical profile and stamped
    // with this one's fingerprint, the two profiles differing in nothing else.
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

// A write mask read before its predicate is in the file is the sanitizer's
// PANIC, as for a branch (setp's predicate is in the file 5 cycles after its
// issue; the write mask is sampled 1 cycle after the masked instruction's).
TEST(Divergence, early_write_mask_panics) {
    const auto& profile = canonical_profile();
    const auto machine = [&](uint32_t stall) {
        const auto program = "setp.eq.u32 p0, r0, r0 {pred=PT, stall=" + std::to_string(stall) +
            ", set=-, wait=-}\nmov r1, 5 {pred=p0, stall=0, set=-, wait=-}\nhalt\n";
        return std::make_unique<nanosm::Machine>(
            profile, nanosm::assemble_asm(hand_asm(profile, program), profile), launch_warps(1));
    };
    const auto at = machine(4);
    at->run(20000);
    require(at->read_reg(0, 3, 1) == 5, "at 4 cycles the write mask did not see the compare's predicate");
#if NANOSM_SANITIZER
    const auto early = machine(3);
    expect_panic(*early, {"predicate RAW hazard: missing stall for p0"}, "a masked instruction three cycles after its setp");
#endif
}

// Plain kernels/diverge.qtx (no ssy/sync, bra NEXT in odd arm) lowers to the
// exact same instruction words as the shipped manual kernel and computes
// Collatz step counts cleanly.
TEST(Divergence, plain_diverge_matches_shipped_words) {
    const auto& profile = canonical_profile();
    const auto shipped = nanosm::compile_and_assemble_file("kernels/diverge.qtx", profile);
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
    const auto plain = nanosm::compile_and_assemble(plain_source, profile);
    require_eq(plain.words, shipped.words, "plain diverge.qtx words vs shipped kernels/diverge.qtx");

    auto launch = launch_warps(1);
    auto& gmem = image_bytes(launch.gmem_image, 4096);
    for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, lane + 1);
    launch.args = {{"IN", uint64_t{0}}, {"OUT", uint64_t{256}}};
    nanosm::Machine machine(profile, plain, std::move(launch));
    machine.run();
    require_eq(machine.divergence_depth(0), 0u, "stack depth at halt");
    require_eq(machine.active_mask(0), uint64_t{0xffff}, "active mask at halt");
    const auto collatz = [](uint32_t lane) {
        uint32_t n = lane + 1, steps = 0;
        while (n != 1) { n = (n & 1u) ? 3u * n + 1u : n / 2u; ++steps; }
        return steps;
    };
    require_lanes(gmem_lanes(machine, 256), collatz, "Collatz step counts");
}

// All four lowered shapes, each exercised with lanes split, all taken and none
// taken, checking stored memory answers, clean sanitizer execution, peak stack
// depth and empty stack at halt.
TEST(Divergence, lowered_four_shapes_three_outcomes) {
    const auto check_clean = [](const DivergentRun& run, uint32_t max_peak, const std::string& what) {
        require_eq(run.machine->divergence_depth(0), 0u, what + ": stack depth at halt");
        require_eq(run.machine->active_mask(0), uint64_t{0xffff}, what + ": active mask at halt");
        require(run.peak_depth <= max_peak, what + ": peak depth " + std::to_string(run.peak_depth) +
            " exceeded " + std::to_string(max_peak));
    };

    // Shape 1: one-sided if (split, all taken, none taken; named predicate).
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

    // Shape 1 extras: external bra.uni to JOIN skips S: sync; label collision with _qtxc_s0; EOF JOIN:.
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

    // Shape 2: if / else (split, all taken, none taken, plus empty Arm 1 and EOF JOIN).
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

    // Shape 3: loop tested at the bottom (split, all taken on trip 1, none taken on trip 1).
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
    // Shape 3 with no DONE label (implicit EOF halt right after @p0 bra HEAD) and loop at instruction 0.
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

    // Shape 4: loop with a top/mid exit (split, all taken on trip 1, none taken on trip 1; collision with _qtxc_b0).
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

// Nesting combinations: 1 inside 2 (both arms, including shared instruction
// SKIP: JOIN:), 2 inside 3, 3 inside 2 (both arms, separate and shared labels,
// mid-entry), 4 inside 2, 3 inside 1, sequential if/else into loop, a loop
// with two Shape 4 exits and a Shape 3 bottom test, and divergent code inside
// a uniform loop.
TEST(Divergence, lowered_nesting_and_multi_exit_loop) {
    const auto check_converged = [](const DivergentRun& run, const std::string& what) {
        require_eq(run.machine->divergence_depth(0), 0u, what + ": stack depth at halt");
        require_eq(run.machine->active_mask(0), uint64_t{0xffff}, what + ": active mask at halt");
    };

    // 1 inside 2 (both Arm 1 and Arm 2, with SKIP: JOIN: at the tail of Arm 2).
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

    // 2 inside 3 (top-entry loop).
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

    // 3 inside both arms of 2 (Arm 1 top-entry, Arm 2 sharing one LOOP label with @p0 bra).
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

    // 3 (mid-entry) inside Arm 1 of 2, and 4 inside Arm 2 of 2 (LOOP_DONE: JOIN:).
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

    // 3 inside 1 (spanning the full arm), immediately followed by another 3 (JOIN: LOOP2:).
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

    // Loop with TWO Shape 4 exits AND a Shape 3 bottom test (all leaving to DONE),
    // tested with split across all three exits, all leaving at exit 1, and none leaving early.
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

    // Nested divergent loops: Shape 4 inside Shape 3 (peak stack depth 3).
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

    // Divergent if/else inside a uniform loop, plus allowed uniform ALU & ur2r inside an arm.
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

// Sixteen lanes leaving a Shape 4 loop one per trip: peak stack depth stays 2
// (well within the canonical profile's 8-entry stack).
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
    require_eq(run.peak_depth, 2u, "peak stack depth for 16 lanes leaving one per trip");
    require_lanes(gmem_lanes(*run.machine, 0), [](uint32_t lane) { return lane; }, "each lane's exit trip");
}

// Single source of truth for requires_uniform_mask, plus compile errors for
// every uniform-mask instruction, halt (explicit and EOF), and stack overflow.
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

    // Uniform-mask instructions inside a lowered Shape 1 arm (line 6 in each snippet).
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

    // Uniform-mask instruction inside a divergent loop body (including header/test).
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

    // Explicit halt in Shape 1, Shape 2 Arm 1, Shape 2 Arm 2, and inside an if in a loop.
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

    // Implicit EOF halt inside a dangling split arm.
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

    // Stack depth checks: depth 3 under stack=2, depth 10 under stack=8, depth 2 under stack=1.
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

        // 5 nested Shape 1 ifs need depth 10 (> canonical 8).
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
        }, "5 nested shape 1 under canonical depth 8");
        require_mentions(msg10, {"line 7:", "@p0 bra J5", "depth 10", "core.divergence_stack_entries"}, "depth 10");
    }
}

// Unsupported shapes are refused with the offending line and a pointer to
// kernels/diverge.qtx, without leaking internal names.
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

    // 1. Branch into the middle of an arm (external bra.uni, and Arm 1 -> Arm 2).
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

    // 2. Jump out of two regions at once (per-lane bra to outer join, unconditional bra, loop break inside if, multi-loop break, continue).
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
        {"line 5:", "@p1 bra JOIN", "leaves more than one divergent region"}, "per-lane bra from arm 1 to outer join");

    expect_refusal(
        "sread %l, LANE_ID\n"
        "setp.lt.u32 p0, %l, 8\n"
        "setp.lt.u32 p1, %l, 4\n"
        "@p0 bra JOIN\n"
        "mov %x, 1\n"
        "@p1 bra JOIN\n"
        "mov %x, 2\n"
        "JOIN: halt\n",
        {"line 6:", "@p1 bra JOIN", "leaves more than one divergent region"}, "per-lane bra from shape 1 arm to outer join");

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
        "bra OUTER\n"
        "INNER: mov %x, 2\n"
        "OUTER: halt\n",
        {"line 6:", "bra OUTER", "leaves more than one divergent region"}, "unconditional bra out of two ifs");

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

    // 3. Loop with two ways in (multi-entry, two outside edges into one entry, conditional jump into mid-entry).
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

    // 4. Ways out of one loop leaving to different places.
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

    // 5. Backward per-lane branch not exiting a loop (two back-edges to one header).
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
        {"line 6:", "@p1 bra HEAD", "not one of the four per-lane branch shapes"}, "inner back-edge to shared header");

    // 6. Non-per-lane loop exit (@!PT bra HEAD falling through to DONE) cannot bypass sync.
    expect_refusal(
        "sread %l, LANE_ID\n"
        "mov %i, 0\n"
        "HEAD:\n"
        "setp.eq.u32 p0, %i, %l\n"
        "@p0 bra DONE\n"
        "addi %i, %i, 1\n"
        "@!PT bra HEAD\n"
        "DONE: halt\n",
        {"line 7:", "@!PT bra HEAD", "not one of the four per-lane branch shapes"}, "@!PT bra loop exit to DONE");
}

// A kernel with manual ssy/sync beside a plain per-lane bra is left completely
// as written (no lowering, empty sync_targets); lowered kernels carry exact
// sync_targets on every inserted sync.
TEST(Divergence, manual_ssy_sync_untouched_and_exact_sync_edges) {
    const auto& profile = canonical_profile();

    // Manual ssy/sync around two plain per-lane branches: untouched by lowering.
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

    // Exact sync_targets on lowered shapes 1, 2, 3 and 4.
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

    // Shape 2: arm1 sync -> {ELSE, JOIN}; arm2 sync -> {JOIN}.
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

    // Exact sync edges let registers live in an earlier region's taken arm (E0)
    // die before a later region (E1): under an 18-register RF budget (6 rows x 3
    // banks), lowered code reuses them, whereas manual over-approximate sync
    // edges send Region 1's syncs back to E0 and keep Region 0's values live.
    auto small_rf = profile;
    small_rf.rf_rows_per_bank = 6; // 3 banks x 6 rows = 18 vector registers for 1 warp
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
        {".warps 1 leaves each warp"}, "manual over-approximate sync edges exceed 18 registers");
}
