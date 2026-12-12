// The front end: the warps' instruction FIFOs, fetch, branch redirects, and words
// that are fetched and never issued.
#include "test_support.hpp"

namespace {

using namespace nanosm_test;

// The fetches granted (debug traces): (cycle, warp, pc).
std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> fetch_records(const nanosm::Machine& machine) {
    std::vector<std::tuple<uint64_t, uint32_t, uint32_t>> fetches;
    for (const auto& event : machine.trace().events()) {
        if (event.category == nanosm::TraceCategory::warp && event.name == "fetch") {
            fetches.emplace_back(event.start_cycle, event.track - 100, static_cast<uint32_t>(event.id));
        }
    }
    return fetches;
}

// Hand assembly run as written, with no stall scheduling: every stall is the one in the text.
std::unique_ptr<nanosm::Machine> machine_as_written(
    const nanosm::DeviceProfile& profile, const std::string& body, uint32_t warps = 1) {
    return debug_machine(profile, nanosm::assemble_asm(hand_asm(profile, body), profile), warps);
}

std::string independent_movs(uint32_t count) {
    std::string body;
    for (uint32_t i = 0; i < count; ++i) body += "mov r" + std::to_string(i % 16) + ", " + std::to_string(i) + "\n";
    return body;
}

} // namespace

// A lone warp of straight-line instructions from launch at buffer depths up to the full-rate
// depth: exact issue cycles, steady rates, empty-FIFO waits and strict-landing waits.
TEST(FrontEnd, lone_warp_issue_rate) {
    constexpr uint32_t movs = 24;
    constexpr uint64_t words = movs + 1;
    const uint64_t round_trip = nanosm::fetch_to_issue + 1;
    for (const uint32_t entries : {1u, 2u, 3u, 4u}) {
        auto profile = canonical_profile();
        profile.core_instruction_buffer_entries = entries;
        auto machine = machine_as_written(profile, independent_movs(movs) + "halt\n");
        machine->run();
        const auto issues = issue_records(*machine);
        const uint64_t words_per_trip = std::min<uint64_t>(entries, round_trip);
        const auto what = std::to_string(entries) + " entries: ";
        require_eq(issues.size(), words, what + "issue count");
        for (uint64_t k = 0; k < issues.size(); ++k) {
            const auto expected = nanosm::fetch_to_issue + k / words_per_trip * round_trip + k % words_per_trip;
            require(issues[k].cycle == expected && issues[k].pc == 8 * k,
                what + "instruction " + std::to_string(k) + " issued at the wrong cycle:" + issue_log(*machine));
        }
        require_eq(issues[16].cycle - issues[4].cycle, 12 * round_trip / words_per_trip, what + "steady issue span");
        const auto& summary = machine->trace().summary();
        const uint64_t stall_trips = entries < round_trip ? (words - 1) / entries : 0;
        const uint64_t expected_empty = (nanosm::fetch_to_issue - 1) + stall_trips * (round_trip - entries - 1);
        const uint64_t expected_landed = 1 + stall_trips;
        const auto supply = summary.warp_cycles[static_cast<std::size_t>(nanosm::WarpState::no_instruction)];
        require_eq(summary.instruction_fifo_empty, expected_empty, what + "FIFO empty count");
        require_eq(summary.instruction_just_landed, expected_landed, what + "just-landed count");
        require_eq(supply, expected_empty + expected_landed, what + "waiting-for-instruction total");
        require_eq(summary.fetches - summary.fetches_discarded, summary.instructions, what + "fetch conservation");
        if (entries == 3) {
            require(summary.instruction_fifo_empty == nanosm::fetch_to_issue - 1 &&
                    summary.instruction_just_landed > summary.instruction_fifo_empty,
                "depth below full rate should lose steady cycles to strict landing rather than an empty FIFO");
        }
        for (uint32_t reg = 0; reg < 16; ++reg) {
            require(machine->read_reg(0, 3, reg) == (reg < movs - 16 ? reg + 16 : reg), what + "mov data");
        }
    }
}

// Strict landing tests emptiness after the cycle's pop: a word landing into a just-emptied
// buffer holds issue for one cycle, while a word landing behind a buffered entry does not.
TEST(FrontEnd, strict_landing_after_pop) {
    const auto wait_slices = [](const nanosm::Machine& machine) {
        std::vector<std::tuple<uint64_t, uint64_t, std::string>> waits;
        for (const auto& event : machine.trace().events()) {
            if (event.category == nanosm::TraceCategory::warp && event.kind == nanosm::TraceEventKind::slice &&
                event.name == "waiting for instruction") {
                waits.emplace_back(event.start_cycle, event.duration_cycles, event.detail);
            }
        }
        return waits;
    };
    const std::string body = independent_movs(4) + "halt\n";
    {
        auto profile = canonical_profile();
        profile.core_instruction_buffer_entries = 3;
        auto machine = machine_as_written(profile, body);
        machine->run();
        const std::vector<std::tuple<uint64_t, uint64_t, std::string>> expected{
            {0, nanosm::fetch_to_issue - 1, "instruction FIFO empty"},
            {nanosm::fetch_to_issue - 1, 1, "instruction just landed"},
            {nanosm::fetch_to_issue + 3, 1, "instruction just landed"}};
        require(wait_slices(*machine) == expected, "landing into a just-emptied buffer did not hold issue");
        require_eq(issued_at(*machine, 3 * 8), std::vector<uint64_t>{nanosm::fetch_to_issue + 4},
            "the word after a pop-to-empty landing did not wait one cycle", ":" + issue_log(*machine));
        require_eq(machine->trace().summary().instruction_fifo_empty, uint64_t{2}, "empty count");
        require_eq(machine->trace().summary().instruction_just_landed, uint64_t{2}, "just-landed count");
    }
    {
        const auto& profile = canonical_profile();
        auto machine = machine_as_written(profile, body);
        machine->run();
        const std::vector<std::tuple<uint64_t, uint64_t, std::string>> expected{
            {0, nanosm::fetch_to_issue - 1, "instruction FIFO empty"},
            {nanosm::fetch_to_issue - 1, 1, "instruction just landed"}};
        require(wait_slices(*machine) == expected, "landing behind a buffered entry held issue");
        require_eq(issued_at(*machine, 3 * 8), std::vector<uint64_t>{nanosm::fetch_to_issue + 3},
            "the word behind a buffered entry did not issue without a bubble", ":" + issue_log(*machine));
        require_eq(machine->trace().summary().instruction_fifo_empty, uint64_t{2}, "empty count");
        require_eq(machine->trace().summary().instruction_just_landed, uint64_t{1}, "just-landed count");
    }
}

// Several cold warps of independent instructions: each warp runs to halt before the next
// starts (warp 0, then highest down), with a cold-refill gap between warps.
TEST(FrontEnd, several_warps_issue_and_fetch) {
    for (const uint32_t warps : {2u, 16u}) {
        const auto& profile = canonical_profile();
        constexpr uint32_t movs = 8;
        auto machine = machine_as_written(profile, independent_movs(movs) + "halt\n", warps);
        machine->run();
        const auto issues = issue_records(*machine);
        const auto what = std::to_string(warps) + " warps: ";
        const auto log = ":" + issue_log(*machine);
        constexpr std::size_t words = movs + 1;
        const std::size_t stride = words + nanosm::fetch_to_issue;
        require_eq(issues.size(), words * warps, what + "issue count");
        for (std::size_t i = 0; i < issues.size(); ++i) {
            const auto& [cycle, warp, pc, opcode] = issues[i];
            const auto turn = static_cast<uint32_t>(i / words);
            const auto step = i % words;
            const auto expected_cycle = turn * stride + nanosm::fetch_to_issue + step;
            require(cycle == expected_cycle && warp == (turn == 0 ? 0 : warps - turn) && pc == 8 * step,
                what + "warp order or cold-refill cadence was broken" + log);
        }
        const auto fetches = fetch_records(*machine);
        for (std::size_t i = 0; i < 2 * stride; ++i) {
            const auto [cycle, warp, pc] = fetches.at(i);
            const uint32_t expected_warp = i < stride ? 0 : warps - 1;
            require(cycle == i && warp == expected_warp && pc == 8 * (i % stride),
                what + "fetches did not stay on warp 0 until halt, then move to the highest warp");
        }
        for (uint32_t warp = 0; warp < warps; ++warp) require(machine->read_reg(warp, 0, 7) == 7, "mov data");
    }
}

// Fetch goes to the warp that issued last while it has room, ahead of warps with empty
// buffers, and falls back to the highest-numbered warp with room once its buffer is full.
TEST(FrontEnd, fetch_follows_issue) {
    const auto& profile = canonical_profile();
    require(profile.core_instruction_buffer_entries == 4, "this test is written for another FIFO size");
    auto machine = machine_as_written(profile,
        "mov r0, 0 {pred=PT, stall=10, set=-, wait=-}\n" + independent_movs(6) + "halt\n", 4);
    machine->run();
    const auto fetches = fetch_records(*machine);
    require(fetches.size() >= 16, "too few fetches");
    using Fetch = std::tuple<uint64_t, uint32_t, uint32_t>;
    const std::vector<Fetch> expected{
        {0, 0, 0}, {1, 0, 8}, {2, 0, 16}, {3, 0, 24}, {4, 0, 32},
        {5, 3, 0}, {6, 3, 8}, {7, 3, 16}, {8, 3, 24}, {9, 3, 32},
        {10, 2, 0}, {11, 2, 8}, {12, 2, 16}, {13, 2, 24}, {14, 2, 32},
        {15, 0, 40}};
    const auto log = ":" + issue_log(*machine);
    for (const auto& fetch : expected) {
        require(fetches.at(std::get<0>(fetch)) == fetch,
            "cycle " + std::to_string(std::get<0>(fetch)) + ": fetch did not follow issue then highest with room" + log);
    }
}

// Cold independent warps at canonical depth run greedily to halt rather than alternating:
// one full run per warp in greedy-then-highest order, separated by cold-refill gaps.
TEST(FrontEnd, cold_four_warp_greedy_runs) {
    const auto& profile = canonical_profile();
    constexpr uint32_t warps = 4;
    constexpr uint32_t movs = 32;
    constexpr uint32_t run_words = movs + 1;
    auto machine = machine_as_written(profile, independent_movs(movs) + "halt\n", warps);
    machine->run();
    const auto issues = issue_records(*machine);
    require_eq(issues.size(), std::size_t{warps} * run_words, "issue count");
    std::vector<std::pair<uint32_t, uint32_t>> runs;
    uint64_t gaps = 0;
    for (std::size_t i = 0; i < issues.size(); ++i) {
        if (i != 0) gaps += issues[i].cycle - issues[i - 1].cycle - 1;
        if (runs.empty() || runs.back().first != issues[i].warp) {
            runs.emplace_back(issues[i].warp, 1u);
        } else {
            ++runs.back().second;
        }
    }
    const std::vector<std::pair<uint32_t, uint32_t>> expected_runs{
        {0, run_words}, {3, run_words}, {2, run_words}, {1, run_words}};
    require(runs == expected_runs, "cold warps did not execute full greedy runs:" + issue_log(*machine));
    require_eq(gaps, uint64_t{warps - 1} * nanosm::fetch_to_issue, "cold-switch gap cycles");
    const auto& summary = machine->trace().summary();
    require_eq(summary.fetches - summary.fetches_discarded, summary.instructions, "fetch conservation");
}

// A conditional bra.uni, taken and not taken: the cycle the next instruction issues, which
// words are fetched again, that no old-path word has an effect, and the trace's supply waits
// and front-end counters. The other branch forms resolve at the same point.
TEST(FrontEnd, conditional_branch) {
    const auto& profile = canonical_profile();
    for (const bool taken : {true, false}) {
        const auto what = std::string(taken ? "taken: " : "not taken: ");
        auto machine = machine_as_written(profile, std::string("setp.eq.u32 p0, r0, ") + (taken ? "0" : "1") + R"(
            mov r1, 1
            mov r2, 2
            mov r3, 3
            mov r4, 4
            mov r5, 5
            bra.uni target {pred=p0, stall=0, set=-, wait=-}
            mov r6, 6
            mov r7, 7
        target: mov r8, 8
            halt
        )");
        constexpr uint32_t bra_pc = 6 * 8, target_pc = 9 * 8;
        // The movs keep the warp busy until the bra.uni can sample p0 after the setp wrote it.
        const uint64_t t = nanosm::fetch_to_issue + 6;
        require(t + nanosm::issue_to_predicate_sample >=
                    nanosm::fetch_to_issue + nanosm::issue_to_predicate_visible(
                        nanosm::decode(nanosm::assemble_asm(hand_asm(profile, "setp.eq.u32 p0, r0, 0\nhalt"), profile).words[0]),
                        profile),
            "the scenario's bra.uni would sample p0 before the setp wrote it");
        machine->run();
        require(issued_at(*machine, bra_pc) == std::vector<uint64_t>{t}, what + "bra.uni issue:" + issue_log(*machine));
        const auto fetched = fetch_records(*machine);
        const auto fetches_of = [&](uint32_t pc) {
            std::vector<uint64_t> cycles;
            for (const auto& [cycle, warp, fetched_pc] : fetched) if (fetched_pc == pc) cycles.push_back(cycle);
            return cycles;
        };
        for (const auto& [cycle, warp, pc] : fetched) {
            require(cycle != t + nanosm::issue_to_branch_resolve, what + "a fetch was granted while the branch was unresolved");
        }
        if (taken) {
            require(issued_at(*machine, target_pc) == std::vector<uint64_t>{t + nanosm::branch_taken_interval} &&
                    fetches_of(target_pc) ==
                        std::vector<uint64_t>{t, t + nanosm::branch_taken_interval - nanosm::fetch_to_issue},
                what + "the target was not dropped at resolve and fetched again right after:" + issue_log(*machine));
            require(issued_at(*machine, bra_pc + 8).empty() && issued_at(*machine, bra_pc + 16).empty() &&
                    machine->read_reg(0, 0, 6) == 0 && machine->read_reg(0, 0, 7) == 0,
                what + "an old-path word had an effect");

            std::vector<std::tuple<uint64_t, uint64_t, std::string>> waits;
            for (const auto& event : machine->trace().events()) {
                if (event.category == nanosm::TraceCategory::warp && event.kind == nanosm::TraceEventKind::slice &&
                    event.name == "waiting for instruction") {
                    waits.emplace_back(event.start_cycle, event.duration_cycles, event.detail);
                }
            }
            const std::vector<std::tuple<uint64_t, uint64_t, std::string>> expected_waits{
                {0, nanosm::fetch_to_issue - 1, "instruction FIFO empty"},
                {nanosm::fetch_to_issue - 1, 1, "instruction just landed"},
                {t + 1, 1, "branch unresolved"},
                {t + 2, nanosm::fetch_to_issue - 1, "instruction FIFO empty"},
                {t + 1 + nanosm::fetch_to_issue, 1, "instruction just landed"}};
            require(waits == expected_waits, what + "the supply waits were not traced as launch, branch, refill");
            const auto& summary = machine->trace().summary();
            const auto supply = summary.warp_cycles[static_cast<std::size_t>(nanosm::WarpState::no_instruction)];
            require_eq(supply, 7, what + "cycles waiting for an instruction");
            require_eq(summary.instruction_fifo_empty, 4, what + "FIFO empty");
            require_eq(summary.instruction_just_landed, 2, what + "just landed");
            require_eq(summary.fetches_discarded, 6, what + "fetches discarded");
            require_eq(summary.fetches, 15, what + "fetches");
            require_eq(summary.instructions, 9, what + "instructions issued");
            const auto text = machine->trace().summary_text();
            require(text.find("  waiting for instruction    7\n") != std::string::npos &&
                    text.find("front end: fetches=15 discarded=6 waiting_for_instruction=7 fifo_empty=4 just_landed=2\n") !=
                        std::string::npos,
                what + "the summary text lacks the supply state or the front-end line:\n" + text);
        } else {
            require(issued_at(*machine, bra_pc + 8) == std::vector<uint64_t>{t + nanosm::branch_not_taken_interval} &&
                    issued_at(*machine, bra_pc + 16) == std::vector<uint64_t>{t + nanosm::branch_not_taken_interval + 1},
                what + "the fall-through did not issue the not-taken interval after the branch:" + issue_log(*machine));
            require(fetches_of(bra_pc).size() == 1 && fetches_of(bra_pc + 8).size() == 1 && fetches_of(target_pc).size() == 1,
                what + "a kept fall-through word was fetched again");
            require(machine->read_reg(0, 0, 6) == 6 && machine->read_reg(0, 0, 7) == 7, what + "fall-through data");
        }
        require(machine->read_reg(0, 0, 8) == 8, what + "target data");
    }

    for (const auto& [form, taken] : std::vector<std::pair<std::string, bool>>{
             {"bra target", true}, {"bra.uni target", true}, {"bra.uni target {pred=!PT, stall=0, set=-, wait=-}", false}}) {
        auto machine = machine_as_written(profile, R"(
            mov r1, 1
            mov r2, 2
            mov r3, 3
        )" + form + R"(
            mov r4, 4
        target: mov r5, 5
            halt
        )");
        machine->run();
        const uint64_t t = nanosm::fetch_to_issue + 3;
        require(issued_at(*machine, 3 * 8) == std::vector<uint64_t>{t}, form + ": the branch did not issue at t");
        const uint32_t next_pc = taken ? 5 * 8 : 4 * 8;
        const auto interval = taken ? nanosm::branch_taken_interval : nanosm::branch_not_taken_interval;
        require_eq(issued_at(*machine, next_pc), std::vector<uint64_t>{t + interval},
            form + ": the next instruction's issue (t + " + std::to_string(interval) + ")", ":" + issue_log(*machine));
        require(machine->read_reg(0, 0, 4) == (taken ? 0u : 4u) && machine->read_reg(0, 0, 5) == 5, form + ": data");
    }
}

// Words fetched past a taken branch and past the kernel's end have no effect unless one reaches
// issue. A warp that does run past its last word is reported when that word reaches issue.
TEST(FrontEnd, words_past_the_end) {
    const auto& profile = canonical_profile();
    auto machine = machine_as_written(profile, R"(
            mov r1, 7
            bra skip
        done: halt
        skip: mov r2, 5
            bra done
    )");
    machine->run();
    require(machine->read_reg(0, 0, 1) == 7 && machine->read_reg(0, 0, 2) == 5, "a cleared word had an effect");
    bool past_the_end = false;
    for (const auto& [cycle, warp, pc] : fetch_records(*machine)) past_the_end = past_the_end || pc >= 5 * 8;
    require(past_the_end, "no word past the kernel's end was fetched; the test proves little");
    require(issued_at(*machine, 2 * 8).size() == 1, "the halt did not issue exactly once (from the second branch)");
    require(machine->trace().summary().fetches_discarded >= 3, "the cleared words were not counted");

    auto falls = machine_as_written(profile, "mov r1, 7\nmov r2, 8\n");
    require_mentions(panic_of(*falls, "a warp running past its last word"), {"warp 0 fell off kernel at pc 16"},
        "the fall-off report");
    require(falls->cycle() == nanosm::fetch_to_issue + 2, "the fall-off was not reported as the word reached issue");
}

// Fetch goes on while the warp waits on a stall count, a depbar or a refused head: when the
// wait ends, the waiting instruction and the next two issue on consecutive cycles, and the warp
// never waits for an instruction after launch.
TEST(FrontEnd, prefetch_through_waits) {
    const auto check = [](nanosm::Machine& machine, uint32_t waiting_pc, uint64_t release, const std::string& what) {
        machine.run();
        for (uint32_t i = 0; i < 3; ++i) {
            require_eq(issued_at(machine, waiting_pc + 8 * i), std::vector<uint64_t>{release + i},
                what + ": instruction " + std::to_string(i) + " after the wait (release + " + std::to_string(i) + ")",
                ":" + issue_log(machine));
        }
        require(machine.trace().summary().warp_cycles[static_cast<std::size_t>(nanosm::WarpState::no_instruction)] ==
                nanosm::fetch_to_issue,
            what + ": the warp waited for an instruction after launch");
    };
    const auto& profile = canonical_profile();
    {   // A stall count on the first mov.
        auto machine = machine_as_written(profile, "mov r1, 1 {pred=PT, stall=12, set=-, wait=-}\n" +
            independent_movs(4) + "halt\n");
        check(*machine, 8, nanosm::fetch_to_issue + 12, "stall count");
    }
    {   // A depbar: the mov waits for the lds.uni's register write to land.
        auto machine = machine_as_written(profile, R"(
            lds.uni r20, [ur1] {pred=PT, stall=2, set=sb0, wait=-}
            mov r1, 1 {pred=PT, stall=0, set=-, wait=sb0}
        )" + independent_movs(3) + "halt\n");
        const auto release = nanosm::fetch_to_issue + issue_to_shmem_grant(profile) +
            profile.shmem_port_a_depth + profile.shmem_read_latency_cycles + 1 + profile.rf_write_depth_cycles + 1;
        check(*machine, 8, release + nanosm::depbar_zero_to_issue, "depbar");
    }
    {   // A refused head: with one read queue entry the second lds.uni waits for the first.
        auto one = profile;
        one.shmem_read_queue_entries = 1;
        auto machine = machine_as_written(one, R"(
            lds.uni r20, [ur1] {pred=PT, stall=0, set=sb0, wait=-}
            lds.uni r22, [ur1 + 4] {pred=PT, stall=0, set=sb1, wait=-}
        )" + independent_movs(3) + "halt {pred=PT, stall=0, set=-, wait=sb0|sb1}\n");
        check(*machine, 8, nanosm::fetch_to_issue + 2, "refused head");
    }
}

// The distance from a setp to a conditional branch on its predicate: qtxc and the hand
// assembler's stall scheduling place the branch at it, at it the branch sees the new predicate,
// and one cycle less is a sanitizer PANIC (without the sanitizer, the old predicate is read).
TEST(FrontEnd, setp_to_branch_distance) {
    const auto& profile = canonical_profile();
    const auto setp = nanosm::decode(nanosm::assemble_asm(hand_asm(profile, "setp.eq.u32 p0, r0, r0\nhalt"), profile).words[0]);
    const auto distance = nanosm::issue_to_predicate_visible(setp, profile) - nanosm::issue_to_predicate_sample;
    require(distance == 6, "the canonical setp -> bra.uni distance");
    const auto qtx = qtx_program("setp.eq.u32 p0, r0, r0\n@p0 bra.uni target\nmov r5, 1\ntarget: halt\n", profile);
    require(qtx.instructions[0].control.stall == distance, "qtxc did not place the bra.uni at the distance");
    const auto program = [&](uint32_t stall) {
        return "setp.eq.u32 p0, r0, r0 {pred=PT, stall=" + std::to_string(stall) + R"(, set=-, wait=-}
            bra.uni target {pred=p0, stall=0, set=-, wait=-}
            mov r5, 1
            halt
        target: mov r5, 2
            halt
        )";
    };
    const auto scheduled = hand_assemble(hand_asm(profile, program(0)), profile);
    require(nanosm::decode(scheduled.words[0]).control.stall == distance,
        "the hand assembler's stall scheduling did not raise the setp's stall to the distance");
    auto at = machine_as_written(profile, program(static_cast<uint32_t>(distance)));
    at->run();
    require(at->read_reg(0, 0, 5) == 2, "at the distance the bra.uni did not see the new predicate");
    auto early = machine_as_written(profile, program(static_cast<uint32_t>(distance - 1)));
#if NANOSM_SANITIZER
    expect_panic(*early, {"predicate RAW hazard: missing stall for p0"}, "one cycle early");
#else
    early->run();
    require(early->read_reg(0, 0, 5) == 1, "one cycle early, the machine did not read the old predicate");
#endif
}

// core.warps is the SM's warp slots and is enforced at launch: a kernel that the register file
// alone would let launch with more warps is refused past it.
TEST(FrontEnd, warp_slots_and_profile_fields) {
    const auto& profile = canonical_profile();
    require(profile.core_warps == 16, "this test is written for another core.warps");
    const auto kernel = compile("mov r0, 1\nhalt", profile);
    nanosm::Machine(profile, kernel, launch_warps(16)).run();
    for (const uint32_t warps : {17u, 32u}) {
        expect_error([&] { nanosm::Machine machine(profile, kernel, launch_warps(warps)); },
            {"launch of " + std::to_string(warps) + " warps exceeds the SM's 16 warp slots (core.warps)"},
            std::to_string(warps) + " warps, more than the SM's warp slots");
    }
}

// Every warp starts on a taken branch: warp 0's target is fetched right after resolve ahead of
// cold peers, and every warp's target issues fetch_to_issue cycles after its refill (at the
// taken interval whenever no other warp took last-issued on the resolve cycle).
TEST(FrontEnd, redirect_among_many_fetchers) {
    const auto& profile = canonical_profile();
    auto machine = machine_as_written(profile, R"(
            bra target
            mov r1, 1
        target: mov r2, 2
            halt
    )", 16);
    machine->run();
    const auto fetches = fetch_records(*machine);
    const auto issues = issue_records(*machine);
    const auto log = ":" + issue_log(*machine);
    constexpr uint32_t target_pc = 16;
    uint64_t warp0_refill = 0;
    for (uint32_t warp = 0; warp < 16; ++warp) {
        const auto what = "warp " + std::to_string(warp) + ": ";
        const auto branch = warp_issue_cycles(*machine, warp, 0);
        require(branch.size() == 1, what + "the branch did not issue once" + log);
        const auto earliest = branch.front() + nanosm::branch_taken_interval - nanosm::fetch_to_issue;
        std::vector<uint64_t> refills;
        for (const auto& [cycle, w, pc] : fetches) {
            if (w == warp && pc == target_pc && cycle >= earliest) refills.push_back(cycle);
        }
        require(refills.size() == 1, what + "the target was not fetched once after resolve" + log);
        const bool preempted = std::any_of(issues.begin(), issues.end(), [&](const IssueRecord& record) {
            return record.cycle == branch.front() + nanosm::issue_to_branch_resolve;
        });
        if (!preempted) {
            require_eq(refills.front(), earliest, what + "unpreempted target was not fetched right after resolve", log);
        }
        require(warp_issue_cycles(*machine, warp, target_pc) ==
                    std::vector<uint64_t>{refills.front() + nanosm::fetch_to_issue},
            what + "the target did not issue after its refill" + log);
        if (warp == 0) warp0_refill = refills.front();
    }
    for (const auto& [cycle, warp, pc] : fetches) {
        require(cycle > warp0_refill || warp == 0 || warp == 15,
            "warp " + std::to_string(warp) + " was fetched for ahead of warp 0's target" + log);
    }
    for (uint32_t warp = 0; warp < 16; ++warp) {
        require(machine->read_reg(warp, 0, 1) == 0 && machine->read_reg(warp, 0, 2) == 2,
            "warp " + std::to_string(warp) + ": data");
    }
}
