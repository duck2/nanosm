// The front end: the warps' instruction FIFOs, round-robin fetch, branch redirects, and words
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

// A lone warp of independent instructions from launch, at several FIFO sizes: the cycle each
// instruction issues.
TEST(FrontEnd, lone_warp_issue_rate) {
    for (const uint32_t packets : {1u, 2u, 3u, 4u}) {
        auto profile = canonical_profile();
        profile.core_instruction_buffer_packets = packets;
        auto machine = machine_as_written(profile, independent_movs(12) + "halt\n");
        machine->run();
        const auto issues = issue_records(*machine);
        const uint64_t round_trip = nanosm::fetch_to_issue + 2;
        const uint64_t words_per_trip = 2 * std::min<uint64_t>(packets, round_trip / 2);
        require_eq(issues.size(), 13, std::to_string(packets) + " packets: issues");
        for (uint64_t k = 0; k < issues.size(); ++k) {
            const auto expected = nanosm::fetch_to_issue + k / words_per_trip * round_trip + k % words_per_trip;
            require(issues[k].cycle == expected && issues[k].pc == 8 * k,
                std::to_string(packets) + " packets: instruction " + std::to_string(k) + " did not issue at " +
                    std::to_string(expected) + ":" + issue_log(*machine));
        }
        for (uint32_t reg = 0; reg < 12; ++reg) require(machine->read_reg(0, 3, reg) == reg, "mov data");
    }
}

// Several warps of independent instructions: one issue every cycle, a warp
// left only when its FIFO is empty or it has halted, the order issue takes
// the warps in, and the first fetches going round the warps.
TEST(FrontEnd, several_warps_issue_and_fetch) {
    for (const uint32_t warps : {2u, 16u}) {
        const auto& profile = canonical_profile();
        auto machine = machine_as_written(profile, independent_movs(8) + "halt\n", warps);
        machine->run();
        const auto issues = issue_records(*machine);
        const auto what = std::to_string(warps) + " warps: ";
        const auto log = ":" + issue_log(*machine);
        require_eq(issues.size(), 9u * warps, what + "issue count");
        std::size_t upper_last = 0; // the last issue of a warp of the upper half (its halt)
        for (std::size_t i = 0; i < issues.size(); ++i) {
            if (issues[i].warp >= warps / 2) upper_last = i;
        }
        for (std::size_t i = 0; i < issues.size(); ++i) {
            const auto& [cycle, warp, pc, opcode] = issues[i];
            const auto at = what + "issue " + std::to_string(i) + " at c" + std::to_string(cycle) + " warp " +
                std::to_string(warp) + " pc " + std::to_string(pc);
            require(cycle == nanosm::fetch_to_issue + i, at + ": not one issue in every cycle" + log);
            if (i + 1 < issues.size() && issues[i + 1].warp != warp) {
                require(pc % 16 == 8 || opcode == "halt",
                    at + ": the warp that issued last was left with an instruction in its FIFO" + log);
            }
            if (warps == 2) {
                require(warp == i / 9 && pc == 8 * (i % 9), at + ": not warp 0's words, then warp 1's" + log);
            } else if (i < 16) {
                require(warp == 2 * (i / 2) && pc == 8 * (i % 2),
                    at + ": not the even warps' first packets, each the highest landed" + log);
            } else if (i < 24) {
                require(warp == 15 - 2 * ((i - 16) / 2) && pc == 8 * (i % 2),
                    at + ": not the first packets of warps 15, 13, 11 and 9, the highest waiting" + log);
            } else if (i < 26) {
                require(warp == 8 && pc == 8 * (i - 22), at + ": not warp 8's second packet ahead of warp 7's first" + log);
            }
            if (warps == 16 && warp < 8 && i >= 8) {
                require(i > upper_last, at + ": a lower warp issued before the upper warps had halted" + log);
                require(warp <= issues[i - 1].warp,
                    at + ": the lower warps did not run to their halts from warp 7 down" + log);
            }
        }
        const auto fetches = fetch_records(*machine);
        for (std::size_t i = 0; i < 2u * warps; ++i) {
            const auto [cycle, warp, pc] = fetches.at(i);
            require(cycle == i && warp == i % warps && pc == 16 * (i / warps),
                std::to_string(warps) + " warps: fetch " + std::to_string(i) + " was not round-robin");
        }
        for (uint32_t warp = 0; warp < warps; ++warp) require(machine->read_reg(warp, 0, 7) == 7, "mov data");
    }
}

// A conditional bra.uni, taken and not taken: the cycle the next instruction issues, which
// packets are fetched again, that no old-path word has an effect, and the trace's supply waits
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
        constexpr uint32_t bra_pc = 6 * 8, target_pc = 9 * 8, target_packet = target_pc / 16 * 16;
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
        const auto fetches_of = [&](uint32_t packet) {
            std::vector<uint64_t> cycles;
            for (const auto& [cycle, warp, fetched_pc] : fetched) if (fetched_pc == packet) cycles.push_back(cycle);
            return cycles;
        };
        for (const auto& [cycle, warp, pc] : fetched) {
            require(cycle != t + nanosm::issue_to_branch_resolve, what + "a fetch was granted while the branch was unresolved");
        }
        if (taken) {
            require(issued_at(*machine, target_pc) == std::vector<uint64_t>{t + nanosm::branch_taken_interval} &&
                    fetches_of(target_packet) ==
                        std::vector<uint64_t>{t, t + nanosm::branch_taken_interval - nanosm::fetch_to_issue},
                what + "the target's packet was not dropped at the resolve and read again right after, its second half "
                       "issuing the taken interval after the branch:" + issue_log(*machine));
            require(issued_at(*machine, bra_pc + 8).empty() && issued_at(*machine, bra_pc + 16).empty() &&
                    machine->read_reg(0, 0, 6) == 0 && machine->read_reg(0, 0, 7) == 0,
                what + "an old-path word, or the first half of the target's packet, had an effect");

            std::vector<std::tuple<uint64_t, uint64_t, std::string>> waits;
            for (const auto& event : machine->trace().events()) {
                if (event.category == nanosm::TraceCategory::warp && event.kind == nanosm::TraceEventKind::slice &&
                    event.name == "waiting for instruction") {
                    waits.emplace_back(event.start_cycle, event.duration_cycles, event.detail);
                }
            }
            const std::vector<std::tuple<uint64_t, uint64_t, std::string>> expected_waits{
                {0, nanosm::fetch_to_issue, "instruction FIFO empty"},
                {t + 1, 1, "branch unresolved"},
                {t + 2, nanosm::fetch_to_issue, "instruction FIFO empty"}};
            require(waits == expected_waits, what + "the supply waits were not traced as launch, branch, refill");
            const auto& summary = machine->trace().summary();
            const auto supply = summary.warp_cycles[static_cast<std::size_t>(nanosm::WarpState::no_instruction)];
            require_eq(supply, 5, what + "cycles waiting for an instruction");
            require_eq(summary.instruction_fifo_empty, 4, what + "FIFO empty");
            require_eq(summary.fetches_discarded, 7, what + "fetches discarded");
            require_eq(summary.fetches, 8, what + "fetches");
            require_eq(summary.instructions, 9, what + "instructions issued");
            const auto text = machine->trace().summary_text();
            require(text.find("  waiting for instruction    5\n") != std::string::npos &&
                    text.find("front end: fetches=8 discarded=7 waiting_for_instruction=5 fifo_empty=4\n") !=
                        std::string::npos,
                what + "the summary text lacks the supply state or the front-end line:\n" + text);
        } else {
            require(issued_at(*machine, bra_pc + 8) == std::vector<uint64_t>{t + nanosm::branch_not_taken_interval} &&
                    issued_at(*machine, bra_pc + 16) == std::vector<uint64_t>{t + nanosm::branch_not_taken_interval + 1},
                what + "the fall-through did not issue the not-taken interval after the branch:" + issue_log(*machine));
            require(fetches_of(bra_pc).size() == 1 && fetches_of(target_packet).size() == 1,
                what + "a kept fall-through packet was fetched again");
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
            lds.uni r20, [ur1] {pred=PT, stall=0, set=sb0, wait=-}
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

// A redirected warp refills behind the warps already asking for a fetch: with every warp
// starting on a taken branch, warp 0's target packet is read only when the round-robin comes
// back to warp 0.
TEST(FrontEnd, redirect_behind_many_fetchers) {
    const auto& profile = canonical_profile();
    auto machine = machine_as_written(profile, R"(
            bra target
            mov r1, 1
        target: mov r2, 2
            halt
    )", 16);
    machine->run();
    const auto fetches = fetch_records(*machine);
    for (uint32_t warp = 0; warp < 16; ++warp) {
        const auto [cycle, w, pc] = fetches.at(warp);
        require(cycle == warp && w == warp && pc == 0, "packet 0 fetches were not one a cycle, in warp order");
    }
    const auto [cycle16, warp16, pc16] = fetches.at(16);
    require(cycle16 == 16 && warp16 == 0 && pc16 == 16,
        "warp 0's target packet was not read when the round-robin came back to it");
    require(warp_issue_cycles(*machine, 0, 16) == std::vector<uint64_t>{16 + nanosm::fetch_to_issue},
        "warp 0's target did not issue fetch_to_issue after its read:" + issue_log(*machine));
    for (uint32_t warp = 0; warp < 16; ++warp) {
        require(machine->read_reg(warp, 0, 1) == 0 && machine->read_reg(warp, 0, 2) == 2,
            "warp " + std::to_string(warp) + ": data");
    }
}
