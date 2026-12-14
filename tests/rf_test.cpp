// The register file: the read window, the write decision, read and write depths, async readers and
// writers under contention, and a launch that fills every warp slot.
#include "test_support.hpp"

namespace {

using namespace nanosm_test;

using Slices = std::vector<std::pair<uint64_t, uint64_t>>;

// The part of an lds.uni's issue-to-RF-write time that moves with the shmem depths.
uint32_t lds_shift(const nanosm::DeviceProfile& profile) {
    return profile.shmem_port_a_depth + profile.shmem_read_latency_cycles + issue_to_shmem_grant(profile) - 1;
}

void check_read_capacity(const nanosm::Machine& machine, const nanosm::DeviceProfile& profile) {
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> counts;
    require(!machine.trace().truncated(), "RF capacity check needs an untruncated trace");
    for (const auto& event : machine.trace().events()) {
        if (event.name != "RF read") continue;
        const auto bank = static_cast<uint32_t>(event.value);
        require(bank == event.id % profile.rf_banks, "read trace has the wrong bank");
        require(++counts[{event.start_cycle, bank}] <= profile.rf_read_ports_per_bank,
            "actual RF captures exceeded per-bank read capacity");
    }
}

// The fadd latency that keeps a write-decision scenario's fadd bookings against an lds.uni's result
// at any shmem depths.
uint8_t shifted_fadd_latency(const nanosm::DeviceProfile& profile, uint32_t base) {
    return static_cast<uint8_t>(base + profile.shmem_port_a_depth + profile.shmem_read_latency_cycles +
        issue_to_shmem_grant(profile) - nanosm::issue_to_operands(profile) - 1);
}

// The canonical profile at the given RF read latency, write depth and read window, with a uniform
// write path long enough for them.
nanosm::DeviceProfile rf_depth_profile(uint32_t lr, uint32_t wd, uint32_t window) {
    auto profile = canonical_profile();
    profile.rf_read_latency_cycles = lr;
    profile.rf_write_depth_cycles = wd;
    profile.rf_read_window_cycles = window;
    profile.urf_issue_to_port_cycles =
        std::max(profile.urf_issue_to_port_cycles, nanosm::urf_longest_writer_path(profile));
    nanosm::validate_device_profile(profile);
    return profile;
}

// Read latency, write depth, read window.
const std::vector<std::array<uint32_t, 3>> rf_depths = {{1, 1, 3}, {2, 2, 3}, {3, 1, 3}, {2, 2, 2}};

std::string depth_what(const nanosm::DeviceProfile& profile) {
    return "Lr/Wd/window " + std::to_string(profile.rf_read_latency_cycles) + "/" +
        std::to_string(profile.rf_write_depth_cycles) + "/" + std::to_string(profile.rf_read_window_cycles) + ": ";
}

// Every debug "RF read" sample of warp 0, by cycle: (register, bank).
std::map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> warp0_reads(const nanosm::Machine& machine) {
    std::map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> reads;
    for (const auto& event : machine.trace().events()) {
        if (event.name == "RF read" && event.track == 100) {
            reads[event.start_cycle].emplace_back(static_cast<uint32_t>(event.id), static_cast<uint32_t>(event.value));
        }
    }
    return reads;
}

// The last cycle warp 0 sampled `reg`.
uint64_t last_rf_read(const nanosm::Machine& machine, uint8_t reg) {
    const auto reads = rf_events(machine, "RF read", reg);
    require(!reads.empty(), "r" + std::to_string(reg) + " was never sampled");
    return reads.back();
}

// The canonical profile with this many RF banks and this read window.
nanosm::DeviceProfile window_profile(uint32_t banks, uint32_t window) {
    auto profile = canonical_profile();
    if (banks == 3) profile.rf_rows_per_bank = 352;
    profile.rf_banks = banks;
    profile.rf_read_window_cycles = window;
    nanosm::validate_device_profile(profile);
    return profile;
}

// Hand assembly that puts a float whose low bits are zero into every lane of a register.
std::string float_reg(uint32_t reg, float value) {
    const auto bits = nanosm::float_bits(value);
    require((bits & 0xfffffu) == 0, "float_reg: a float with low bits");
    const auto r = "r" + std::to_string(reg);
    return "mov " + r + ", " + std::to_string(bits >> 20) + "\nshli " + r + ", " + r + ", 20\n";
}

// One warp's debug RF events of one register: the cycles of its "RF read" or "RF write".
std::vector<uint64_t> warp_rf_events(const nanosm::Machine& machine, uint32_t warp, const std::string& name, uint32_t reg) {
    std::vector<uint64_t> cycles;
    for (const auto& event : machine.trace().events()) {
        if (event.name == name && event.id == reg && event.track == 100 + warp) cycles.push_back(event.start_cycle);
    }
    return cycles;
}

// A stream of instructions that each read `reg` once, issued at `issues`: every one's read is
// in its own read window, none is missing and none is made twice.
void require_reads_in_windows(const nanosm::Machine& machine, const nanosm::DeviceProfile& profile, uint8_t reg,
    const std::vector<uint64_t>& issues, const std::string& log) {
    const auto reads = rf_events(machine, "RF read", reg);
    require_eq(reads.size(), issues.size(), "reads of r" + std::to_string(reg), log);
    for (std::size_t i = 0; i < issues.size(); ++i) {
        require(reads[i] >= issues[i] + nanosm::issue_to_sample && reads[i] <= issues[i] + nanosm::issue_to_last_sample(profile),
            "read " + std::to_string(i) + " of r" + std::to_string(reg) + " at c" + std::to_string(reads[i]) +
                " is outside the window of its issue at c" + std::to_string(issues[i]) + log);
    }
}

} // namespace

// qtxc puts no stall between a reader and a later writer of its register, fixed or async, and the
// reader gets the old value. A counted loop in several warps ends with the right count.
TEST(Rf, rf_one_round_war_and_branch) {
    const auto& profile = canonical_profile();
    require(nanosm::issue_to_last_sample(profile) + 1 < nanosm::earliest_rf_visible(profile),
        "a younger write could land first");
    const auto fixed_writer = qtx_program("add r2, r0, r1\nmov r1, 7\nhalt", profile);
    require_eq(fixed_writer.instructions[0].control.stall, 0, "qtxc's WAR stall before a fixed writer (none needed)");
    const auto source = "add r2, r0, r1\nlds r1, [r5]\nhalt";
    const auto async_writer = qtx_program(source, profile);
    require_eq(async_writer.instructions[0].control.stall, 0, "qtxc's WAR stall before an async writer (none needed)");
    auto launch = launch_warps(1);
    write_u32(image_bytes(launch.test_shmem, 64), 0, 7);
    nanosm::Machine war(profile, compile(source, profile), std::move(launch));
    war.run();
    require(war.read_reg(0, 0, 2) == 0 && war.read_reg(0, 0, 1) == 7,
        "the reader did not capture the old r1, or the lds did not land");

    nanosm::Machine loop(profile, compile(R"(
        mov r0, 0
        mov r4, 9
    loop:
        addi r0, r0, 1
        setp.lt.u32 p0, r0, r4
        @p0 bra.uni loop
        halt
    )", profile), launch_warps(4), {.timeline = true, .debug = true});
    loop.run();
    for (uint32_t warp = 0; warp < 4; ++warp)
        require(loop.read_reg(warp, 0, 0) == 9, "the counted loop ended with the wrong count in a warp");
    check_read_capacity(loop, profile);
}

// Seeded random adds and xoris in every warp at once: each warp ends with the sequential result,
// and no cycle samples a bank more than its read ports allow.
TEST(RfSlow, rf_seeded_competing_warps) {
    const auto& profile = canonical_profile();
    const uint32_t warps = 16;
    std::string source;
    std::array<uint32_t, 12> expected{};
    for (uint32_t r = 0; r < expected.size(); ++r) {
        expected[r] = r + 1;
        source += "mov r" + std::to_string(r) + ", " + std::to_string(r + 1) + "\n";
    }
    uint32_t seed = profile.rf_banks * 100 + warps;
    const auto random = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (uint32_t i = 0; i < 400; ++i) {
        const auto dst = random() % expected.size();
        const auto a = random() % expected.size();
        std::vector<uint32_t> other_banks;
        for (uint32_t r = 0; r < expected.size(); ++r) {
            if (r % profile.rf_banks != a % profile.rf_banks) other_banks.push_back(r);
        }
        const auto b = i % 3 == 0 ? a : other_banks[random() % other_banks.size()];
        if (i % 5 == 0) {
            const auto immediate = random() % 1024;
            source += "xori r" + std::to_string(dst) + ", r" + std::to_string(a) + ", " + std::to_string(immediate) + "\n";
            expected[dst] = expected[a] ^ immediate;
        } else {
            source += "add r" + std::to_string(dst) + ", r" + std::to_string(a) + ", r" + std::to_string(b) + "\n";
            expected[dst] = expected[a] + expected[b];
        }
    }
    source += "halt\n";
    nanosm::Machine machine(profile, compile(source, profile), launch_warps(warps), {.timeline = true, .debug = true});
    machine.run(50000);
    for (uint32_t warp = 0; warp < warps; ++warp) {
        for (uint32_t r = 0; r < expected.size(); ++r) {
            require_lanes(machine, r, expected[r], "the sequential result under seeded RF contention", warp);
        }
    }
    check_read_capacity(machine, profile);
}

// Seeded random adds in every warp at once, their two sources from any bank and often from one:
// each warp ends with the sequential result, the window refused some, and no cycle samples a
// bank more than its read port allows. On two banks and on three.
TEST(RfSlow, read_window_seeded_same_bank_sources) {
    for (const uint32_t banks : {2u, 3u}) {
        const auto profile = window_profile(banks, 3);
        const uint32_t warps = 16;
        std::string source;
        std::array<uint32_t, 12> expected{};
        for (uint32_t r = 0; r < expected.size(); ++r) {
            expected[r] = r + 1;
            source += "mov r" + std::to_string(r) + ", " + std::to_string(r + 1) + "\n";
        }
        uint32_t seed = banks * 1000 + warps;
        const auto random = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
        for (uint32_t i = 0; i < 400; ++i) {
            const auto dst = random() % expected.size();
            const auto a = random() % expected.size();
            const auto b = random() % expected.size();
            source += "add r" + std::to_string(dst) + ", r" + std::to_string(a) + ", r" + std::to_string(b) + "\n";
            expected[dst] = expected[a] + expected[b];
        }
        auto machine = debug_machine(profile, source + "halt\n", warps);
        machine->run(50000);
        const auto what = std::to_string(banks) + " banks: ";
        for (uint32_t warp = 0; warp < warps; ++warp) {
            for (uint32_t r = 0; r < expected.size(); ++r) {
                require_lanes(*machine, r, expected[r], what + "the sequential result under seeded RF contention", warp);
            }
        }
        require(machine->trace().summary().rf_window_refusals > 0, what + "the window never refused an instruction");
        check_read_capacity(*machine, profile);
    }
}

// An lds issues in the same cycle whether its addresses take one bank round or two: only its result
// moves, and a fixed booking of its bank's write port delays the two-round result once more.
TEST(Rf, lds_issue_ignores_its_rounds) {
    auto profile = canonical_profile();
    const auto one_round_port =
        issue_to_shmem_grant(profile, true) + profile.shmem_port_a_depth + profile.shmem_read_latency_cycles + 1;
    const auto fadd_before_lds = alu_distance(profile) - 1; // shli, fadd, (stall), lds
    profile.timing.fadd =
        static_cast<uint8_t>(fadd_before_lds + one_round_port + 1 - nanosm::issue_to_operands(profile));
    const std::string body = R"(
        sread r0, LANE_ID
        umov ur4, 0
        lds.uni r2, [ur4] {pred=PT, stall=0, set=sb1, wait=-}
        and r0, r0, r2 {pred=PT, stall=0, set=-, wait=sb1}
        shli r0, r0, 2
        fadd r12, r1, r1
        lds r6, [r0] {pred=PT, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0}
    )";
    struct Outcome {
        uint64_t issue = 0;
        uint64_t written = 0;
        std::vector<uint32_t> rounds;
    };
    const auto run = [&](uint32_t mask) {
        auto launch = launch_warps(1);
        auto& shmem = image_bytes(launch.test_shmem, 256);
        write_u32(shmem, 0, mask);
        for (uint32_t word = 1; word < 64; ++word) write_u32(shmem, 4 * word, 0x100 + word);
        nanosm::Machine machine(profile, hand_assemble(hand_asm(profile, body), profile), std::move(launch),
            nanosm::TraceOptions{.timeline = true});
        const auto written = watch_registers(machine, {6});
        require_lanes(machine, 6, [&](uint32_t lane) {
            const auto word = lane & mask;
            return word == 0 ? mask : 0x100 + word;
        }, "lds lane value");
        const auto issue = issued_at(machine, 6 * 8);
        require(issue.size() == 1 && written.at(6).size() == 1, "the lds issued or wrote more than once");
        return Outcome{issue[0], written.at(6)[0], shmem_request_rounds(machine)};
    };
    const auto one_round = run(15);
    const auto two_rounds = run(7);
    require(one_round.rounds == std::vector<uint32_t>{1, 1} && two_rounds.rounds == std::vector<uint32_t>{1, 2},
        "the masks did not give one and two bank rounds");
    require_eq(one_round.issue, two_rounds.issue,
        "the lds's issue cycle at one round, against two (it does not depend on its own addresses)");
    const auto wd = profile.rf_write_depth_cycles;
    require_eq(one_round.written, one_round.issue + one_round_port + wd,
        "one round: the result's landing (issue + one_round_port + Wd)");
    require_eq(two_rounds.written, two_rounds.issue + one_round_port + 2 + wd,
        "two rounds: the result's landing (a cycle behind the fadd's booking)");
}

// The RF write decision against fixed bookings: an async result denied its bank's port with and
// without service owed, a booking refused for its port, which instructions an inhibited bank
// refuses, and a run with no async writer.
TEST(Rf, rf_owed_inhibits_after_denial) {
    auto profile = canonical_profile();
    const auto x = lds_shift(profile);
    const auto wd = profile.rf_write_depth_cycles;
    const auto s = nanosm::fetch_to_issue;
    const auto stall = std::to_string(1 + x);
    using Counter = std::tuple<const char*, uint64_t nanosm::TraceSummary::*, uint64_t>;
    struct Case {
        std::string what;
        uint32_t fadd = 0;
        std::string body;
        std::vector<std::pair<uint32_t, std::vector<uint64_t>>> issues; // index -> issue cycles
        std::vector<std::pair<uint32_t, std::vector<uint64_t>>> writes; // register -> landings
        std::optional<Slices> inhibited;                                // "RF write inhibited"
        std::optional<Slices> reserved;                                 // "RF write reservation"
        std::vector<Counter> counters;
    };
    const std::vector<Case> cases{
        {"owed inhibits after a denial", shifted_fadd_latency(profile, 4), R"(
            mov r61, 0
            fadd r12, r4, r4
            fadd r18, r4, r4
            lds.uni r6, [ur1] {pred=PT, stall=)" + stall + R"(, set=sb0, wait=-}
            fadd r24, r4, r4
            fadd r30, r4, r4
            fadd r36, r4, r4
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )",
            {{3, {s + 3}}, {5, {s + 5 + x}}, {6, {s + 8 + x}}}, {{6, {s + 7 + x + wd}}}, Slices{{s + 6 + x, 2}},
            std::nullopt,
            {{"async waits", &nanosm::TraceSummary::rf_async_waits, 2},
                {"SIMT inhibited", &nanosm::TraceSummary::rf_simt_inhibited, 2},
                {"async writes", &nanosm::TraceSummary::rf_async_writes, 1}}},
        {"nothing owed lets one more booking through", shifted_fadd_latency(profile, 5), R"(
            mov r61, 0
            fadd r12, r4, r4
            fadd r18, r4, r4
            lds.uni r6, [ur1] {pred=PT, stall=0, set=sb0, wait=-}
            lds.uni r24, [ur1] {pred=PT, stall=)" + stall + R"(, set=sb1, wait=-}
            mov r5, 1
            fadd r30, r4, r4
            fadd r36, r4, r4
            fadd r42, r4, r4
            halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
        )",
            {{6, {s + 6 + x}}, {7, {s + 7 + x}}, {8, {s + 9 + x}}}, {{6, {s + 5 + x + wd}}, {24, {s + 8 + x + wd}}},
            Slices{{s + 8 + x, 1}}, std::nullopt, {}},
        // This fadd latency puts the fadd's write port cycle on the add's.
        {"a booking refused for its port", static_cast<uint32_t>(5 + x), R"(
            mov r61, 0
            fadd r12, r4, r4
            lds.uni r6, [ur1] {pred=PT, stall=)" + stall + R"(, set=sb0, wait=-}
            mov r5, 1
            mov r7, 1
            add r18, r4, r4
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )",
            {}, {}, std::nullopt, Slices{{s + 5 + x, 1}}, {}},
        // The second lds.uni and the bank-1 mov after it issue while bank 0 is inhibited.
        {"inhibition is bank- and booking-local", shifted_fadd_latency(profile, 4), R"(
            mov r61, 0
            fadd r12, r4, r4
            fadd r18, r4, r4
            lds.uni r6, [ur1] {pred=PT, stall=)" + stall + R"(, set=sb0, wait=-}
            fadd r24, r4, r4
            mov r13, 1
            lds.uni r30, [ur1] {pred=PT, stall=0, set=sb1, wait=-}
            mov r19, 1
            fadd r36, r4, r4
            halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
        )",
            {{5, {s + 5 + x}}, {6, {s + 6 + x}}, {7, {s + 7 + x}}, {8, {s + 8 + x}}},
            {{6, {s + 7 + x + wd}}, {30, {s + 9 + 2 * x + wd}}},
            std::nullopt, std::nullopt, {{"SIMT inhibited", &nanosm::TraceSummary::rf_simt_inhibited, 0}}},
        {"no async writer ready", profile.timing.fadd, R"(
            mov r1, 0
            fadd r12, r4, r4
            fadd r18, r4, r4
            fadd r24, r4, r4
            fadd r30, r4, r4
            fadd r36, r4, r4
            halt
        )",
            {{1, {s + 1}}, {2, {s + 2}}, {3, {s + 3}}, {4, {s + 4}}, {5, {s + 5}}}, {}, std::nullopt, std::nullopt,
            {{"SIMT inhibited", &nanosm::TraceSummary::rf_simt_inhibited, 0}}},
    };
    for (const auto& c : cases) {
        auto config = profile;
        config.timing.fadd = static_cast<uint8_t>(c.fadd);
        auto machine = debug_machine(config, c.body);
        std::vector<uint32_t> regs;
        for (const auto& [reg, cycles] : c.writes) regs.push_back(reg);
        const auto written = watch_registers(*machine, regs);
        const auto where = c.what + ": ";
        const auto log = " | issues" + issue_log(*machine);
        for (const auto& [index, cycles] : c.issues) {
            require_eq(issued_at(*machine, index * 8), cycles,
                where + "instruction " + std::to_string(index) + "'s issue cycles", log);
        }
        for (const auto& [reg, cycles] : c.writes) {
            const auto landed = written.find(reg);
            require(landed != written.end(), where + "r" + std::to_string(reg) + " never landed" + log);
            require_eq(landed->second, cycles, where + "r" + std::to_string(reg) + "'s landing cycles", log);
        }
        if (c.inhibited) {
            require_eq(refusals(*machine, 0, "RF write inhibited"), *c.inhibited, where + "inhibited (start, cycles)", log);
        }
        if (c.reserved) {
            require_eq(refusals(*machine, 0, "RF write reservation"), *c.reserved,
                where + "refused for the port (start, cycles)", log);
        }
        for (const auto& [name, member, value] : c.counters) {
            require_eq(machine->trace().summary().*member, value, where + "the counter of " + name);
        }
    }
}

// The round-robin grant function alone, for one bank: where it starts, whom it skips, how many it
// grants and where it leaves the cursor.
TEST(Rf, round_robin_grant) {
    using RoundRobin = nanosm::RoundRobinGrant;
    const auto grant = [](std::vector<uint8_t> ready, uint32_t cursor, uint32_t ports) {
        return nanosm::round_robin_grant(ready, cursor, ports);
    };
    const auto same = [](const RoundRobin& got, std::vector<uint32_t> granted, uint32_t cursor) {
        return got.granted == granted && got.cursor_after == cursor;
    };
    require(same(grant({1, 0, 1, 0}, 0, 1), {0}, 1), "from cursor 0");
    require(same(grant({1, 0, 1, 0}, 1, 1), {2}, 3), "skips a holder that is not ready");
    require(same(grant({1, 0, 1, 0}, 3, 1), {0}, 1), "wraps around");
    require(same(grant({1, 0, 1, 0}, 2, 0), {}, 2), "no free port: nobody granted, the cursor stays");
    require(same(grant({0, 0, 0, 0}, 2, 1), {}, 2), "nobody ready: the cursor stays");
    require(same(grant({1, 1, 1, 0}, 1, 2), {1, 2}, 3), "two ports: two grants, past the last");
    uint32_t cursor = 0;
    std::vector<uint32_t> turns;
    for (int i = 0; i < 6; ++i) {
        const auto result = grant({0, 1, 0, 1}, cursor, 1);
        turns.push_back(result.granted.at(0));
        cursor = result.cursor_after;
    }
    require(turns == std::vector<uint32_t>{1, 3, 1, 3, 1, 3}, "two persistently ready holders did not alternate");
}

// An acc.ld whose first beat is denied its bank's write port by fixed bookings: the whole transfer
// pipeline holds and then resumes with no bubble, two later beats are denied once more each, and
// the depbar clears as the last beat lands.
TEST(Rf, acc_ld_pipeline_freeze) {
    auto profile = canonical_profile();
    const auto t = nanosm::issue_to_dispatch(profile);
    const auto dt = profile.tmem_port_depth;
    const auto lt = profile.tmem_read_latency_cycles;
    // The acc.ld's stall: the add r47 issues the cycle after beat 0 is at the pipeline's output.
    const auto r47_after = t + 1 + dt + lt + 1;
    const std::string body = R"(
        sread r0, LANE_ID
        addi r0, r0, 1
        addi r1, r0, 100
        addi r2, r0, 200
        addi r3, r0, 300
        addi r4, r0, 400
        addi r5, r0, 500
        addi r6, r0, 600
        addi r7, r0, 700
        umov ur8, 0
        umov ur9, 0
        acc.st.v8 [ur8, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}
        add r44, r10, r10 {pred=PT, stall=0, set=-, wait=sb0}
        fadd r24, r10, r10
        fadd r26, r10, r10
        fadd r28, r10, r10
        fadd r30, r10, r10
        fadd r32, r10, r10
        fadd r34, r10, r10
        acc.ld.v8 r16, [ur8, 64] {pred=PT, stall=)" + std::to_string(r47_after) + R"(, set=sb1, wait=-}
        add r47, r10, r10 {pred=PT, stall=1, set=-, wait=-}
        add r46, r10, r10
        halt {pred=PT, stall=0, set=-, wait=sb1}
    )";
    profile.timing.fadd = 1;
    uint64_t acc_ld_issue = 0;
    uint64_t first_fadd = 0;
    {
        auto calibration = debug_machine(profile, body);
        calibration->run();
        acc_ld_issue = issued_at(*calibration, 19 * 8).at(0);
        first_fadd = issued_at(*calibration, 13 * 8).at(0);
    }
    const auto p = acc_ld_issue + t + 1 + dt + lt;
    profile.timing.fadd = static_cast<uint8_t>(p - first_fadd - nanosm::issue_to_operands(profile));
    auto machine = debug_machine(profile, body);
    struct Seen {
        uint64_t tmem_reads = 0;
        uint32_t sb1 = 0;
        bool done = false;
    };
    std::map<uint64_t, Seen> seen; // after each cycle's tick
    std::vector<uint32_t> regs;
    for (uint32_t reg = 16; reg < 24; ++reg) regs.push_back(reg);
    const auto written = watch_registers(*machine, regs, [&](uint64_t cycle) {
        seen[cycle] = {machine->trace().summary().tmem_load_beats, machine->depbar_value(0, 1), machine->done()};
    });
    const auto log = " | issues" + issue_log(*machine);
    require_eq(issued_at(*machine, 19 * 8), std::vector<uint64_t>{acc_ld_issue},
        "acc.ld's issue (the calibration: it does not move with the fadd latency)");
    // The first Lt beats sample tmem before the hold, and the next one as it begins.
    require_eq(seen.at(p - 1).tmem_reads, lt, "tmem samples before the hold");
    for (uint64_t cycle = p - 1; cycle <= p + 5; ++cycle) {
        const auto& at = seen.at(cycle);
        if (cycle >= p) {
            require_eq(at.tmem_reads, lt + 1,
                "tmem samples at c" + std::to_string(cycle) + " (none launched or sampled while the output is held)");
        }
        require(at.sb1 == 1 && !at.done, "the depbar or done() moved while a beat was held");
    }
    const auto wd = profile.rf_write_depth_cycles;
    // The add r47's booking meets beat 1 in its bank, and the add r46's (issued as its bank's
    // inhibition ends) meets beat 6.
    const std::vector<uint64_t> port{p + 6, p + 8, p + 9, p + 10, p + 11, p + 12, p + 14, p + 15};
    for (uint32_t beat = 0; beat < 8; ++beat) {
        const auto reg = 16 + beat;
        require_eq(written.at(reg), std::vector<uint64_t>{port[beat] + wd},
            "beat " + std::to_string(beat) + "'s landing (written once at P + " + std::to_string(port[beat] - p) +
                ", landing Wd later)", log);
        require_lanes(*machine, reg, [&](uint32_t lane) { return lane + 1 + 100 * beat; },
            "beat " + std::to_string(beat) + " data");
    }
    require(seen.at(port[7] + wd - 1).sb1 == 1 && seen.at(port[7] + wd).sb1 == 0,
        "the depbar did not clear exactly as the last beat's write landed");
    require_eq(refusals(*machine, 0, "RF write inhibited"), Slices{{p + 2, 5}},
        "the add's inhibition while beat 0 was denied with service owed (start, cycles)", log);
    require(machine->trace().summary().tmem_load_beats == 8 && machine->trace().summary().rf_async_writes == 8,
        "beats launched or written more than once");
}

// Loads' words fill the write-back buffer while fixed bookings hold their bank's RF write port: the
// next load's round is granted the cycle after an entry's RF write, and port A serves a store
// meanwhile.
TEST(Rf, writeback_buffer) {
    auto profile = canonical_profile();
    const auto wd = profile.rf_write_depth_cycles;
    profile.timing.fadd = shifted_fadd_latency(profile, 12);
    auto machine = debug_machine(profile, R"(
        sread r20, LANE_ID
        mov r21, 7
        shli r20, r20, 2
        fadd r30, r4, r4
        fadd r32, r4, r4
        fadd r34, r4, r4
        fadd r36, r4, r4
        fadd r38, r4, r4
        fadd r40, r4, r4
        fadd r42, r4, r4
        fadd r44, r4, r4
        fadd r46, r4, r4
        fadd r48, r4, r4
        lds.uni r2, [ur1] {pred=PT, stall=0, set=sb0, wait=-}
        lds.uni r6, [ur1 + 4] {pred=PT, stall=0, set=sb1, wait=-}
        sts [r20 + 1024], r21 {pred=PT, stall=0, set=sb2, wait=-}
        lds.uni r8, [ur1 + 8] {pred=PT, stall=0, set=sb3, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2|sb3}
    )");
    std::optional<uint64_t> store_cycle; // the cycle whose edge put lane 0's stored word in the RAM
    const auto written = watch_registers(*machine, {2, 6, 8}, [&](uint64_t cycle) {
        if (!store_cycle.has_value() && machine->read_shmem_u32(1024) == 7) store_cycle = cycle;
    });
    const auto log = " | issues" + issue_log(*machine);
    const auto reads = grant_cycles(*machine, "A-read", "simt");
    require_eq(reads.size(), 3, "A-read rounds", log);
    const auto g0 = written.at(2).at(0) - wd; // entry 0's RF write grant
    require_eq(written.at(6).at(0), g0 + 1 + wd, "the second load's landing (the cycle after the first's)", log);
    require_eq(reads[2], g0 + 1, "the third load's round grant (the cycle after entry 0's RF write grant)", log);
    require(reads[2] > issued_at(*machine, 16 * 8).at(0) + issue_to_shmem_grant(profile),
        "the third load did not have to wait for an entry" + log);
    require(store_cycle.has_value() && *store_cycle < g0, "port A did not serve the sts while both entries held words" + log);
    require(machine->read_reg(0, 7, 8) == 0x102, "the third load's word");
    require_lanes(shmem_lanes(*machine, 1024), 7, "sts data");
}


// The cycles the trace shows for an add, an fadd, an SFU op, an lds, an sts and an acc.ld are those
// of src/timing.hpp, at several RF depths, with no port or issue slot contested. Then a compare of
// a register with itself: one read, and the halt behind it waits for the predicate.
TEST(Rf, helper_contract) {
    for (const auto& [lr, wd, window] : rf_depths) {
        const auto profile = rf_depth_profile(lr, wd, window);
        const auto what = depth_what(profile);
        const auto kernel = hand_assemble(hand_asm(profile, R"(
            mov r1, 7
            mov r2, 0x3f8
            shli r2, r2, 20
            mov r11, 77
            umov ur8, 0
            umov ur9, 0
            sread r0, LANE_ID
            add r3, r0, r1
            fadd r4, r2, r2
            ex2 r5, r2
            shli r9, r0, 2 {pred=PT, stall=16, set=-, wait=-}
            acc.ld r11, [ur8, 64] {pred=PT, stall=0, set=sb2, wait=-}
            add r14, r11, r11 {pred=PT, stall=0, set=-, wait=sb2}
            lds r7, [r9 + 256] {pred=PT, stall=0, set=sb0, wait=-}
            add r12, r7, r7 {pred=PT, stall=0, set=-, wait=sb0}
            sts [r9 + 512], r4 {pred=PT, stall=0, set=sb1, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb1}
        )"), profile);
        auto machine = debug_machine(profile, kernel);
        std::optional<uint64_t> stored; // the cycle whose edge put the sts's lane-0 word in the RAM
        std::map<uint64_t, uint32_t> sb0;  // depbar sb0 (Q) during each cycle
        const auto landed = watch_registers(*machine, {3, 4, 5, 7, 11}, [&](uint64_t cycle) {
            if (!stored.has_value() && machine->read_shmem_u32(512) == nanosm::float_bits(2.0f)) stored = cycle;
            sb0[cycle + 1] = machine->depbar_value(0, 0);
        });
        const auto issue = [&](uint32_t index) {
            const auto cycles = issued_at(*machine, index * 8);
            require_eq(cycles.size(), 1, what + "issues of instruction " + std::to_string(index));
            return cycles[0];
        };
        const auto inst = [&](uint32_t index) { return nanosm::decode(kernel.words.at(index)); };
        const auto t = nanosm::issue_to_dispatch(profile);
        const auto floor = nanosm::earliest_rf_visible(profile);
        const auto log = " | issues" + issue_log(*machine);
        const auto sampled_once = [&](uint8_t reg, uint64_t cycle) {
            const auto samples = rf_events(*machine, "RF read", reg);
            return std::count(samples.begin(), samples.end(), cycle) == 1;
        };

        // Fixed results: the add, the fadd and the ex2, as (instruction, destination, sources).
        for (const auto& [index, dst, sources] : std::vector<std::tuple<uint32_t, uint8_t, std::vector<uint8_t>>>{
                 {7, 3, {0, 1}}, {8, 4, {2}}, {9, 5, {2}}}) {
            const auto i = issue(index);
            const auto op = inst(index);
            const auto name = what + nanosm::opcode_name(op.opcode) + ": ";
            for (const auto reg : nanosm::rf_read_round(sources)) {
                require(sampled_once(reg, i + nanosm::issue_to_sample),
                    name + "r" + std::to_string(reg) + " was not sampled at issue + issue_to_sample" + log);
            }
            const auto port = i + nanosm::issue_to_port(op, profile);
            require_eq(rf_events(*machine, "RF write", dst), std::vector<uint64_t>{port},
                name + "presented at the RF write port (issue + issue_to_port)", log);
            require_eq(landed.at(dst), std::vector<uint64_t>{port + wd}, name + "landed (port + Wd)");
        }

        // lds r7, [r9 + 256]: one round. Its depbar waiter is the add r12.
        {
            const auto i = issue(13);
            const auto name = what + "lds: ";
            require(sampled_once(9, i + 3), name + "the address was not sampled by the collect stage in its cycle" + log);
            const auto reads = grants_of(*machine, "A-read");
            require(reads.size() == 1 && reads[0].cycle == i + issue_to_shmem_grant(profile, true),
                name + "A-read grant:" + describe(reads));
            const auto port = reads[0].cycle + read_return(profile) + 1;
            require_eq(rf_events(*machine, "RF write", 7), std::vector<uint64_t>{port},
                name + "presented at the RF port (the cycle after its words)", log);
            require_eq(landed.at(7), std::vector<uint64_t>{port + wd}, name + "landed (port + Wd)");
            require(sb0.at(port + wd) == 1 && sb0.at(port + wd + 1) == 0,
                name + "the depbar did not clear at the visibility (W + Wd + 1)");
            require_eq(issue(14), port + wd + 1 + nanosm::depbar_zero_to_issue,
                name + "the waiting add's issue (the cycle after the visibility)", log);
            require(port + wd + 1 - i >= floor, name + "visible before the floor");
        }

        // sts [r9 + 512], r4: one round.
        {
            const auto i = issue(15);
            const auto name = what + "sts: ";
            require(sampled_once(9, i + 3) && sampled_once(4, i + 4),
                name + "the address and data were not sampled on consecutive cycles by the collect stage" + log);
            const auto writes = grants_of(*machine, "A-write");
            require(writes.size() == 1 && writes[0].cycle == i + issue_to_shmem_grant(profile, true) + 1,
                name + "A-write grant:" + describe(writes));
            require_eq(stored, writes[0].cycle + profile.shmem_port_a_depth, name + "the word reached the RAM (D after the grant)");
        }

        // acc.ld r11, [ur8, 64]: one beat. Its depbar waiter is the add r14.
        {
            const auto i = issue(11);
            const auto name = what + "acc.ld: ";
            // Nothing else reads in that cycle, so an RF read there would be the acc.ld's.
            for (const auto& event : machine->trace().events()) {
                if (event.name == "RF read" && event.start_cycle == i + nanosm::issue_register_stages) {
                    require(false, name + "the read round sampled the RF (r" + std::to_string(event.id) + ")" + log);
                }
            }
            std::vector<uint64_t> beats;
            for (const auto& event : events_named(*machine, "acc.ld beat")) beats.push_back(event.start_cycle);
            const auto launch = i + t + 1;
            require_eq(beats, std::vector<uint64_t>{launch + profile.tmem_port_depth},
                name + "the tmem sample (the launch, dispatch + 1, + tmem port depth)");
            const auto port = launch + profile.tmem_port_depth + profile.tmem_read_latency_cycles;
            const auto presented = rf_events(*machine, "RF write", 11); // the mov, then the beat
            require(presented.size() == 2 && presented.back() == port,
                name + "not presented at the RF port after the pipeline stage" + log);
            require(landed.at(11).size() == 2 && landed.at(11).back() == port + wd,
                name + "did not land at port + Wd (after the mov's 77)");
            require_eq(issue(12), port + wd + 1 + nanosm::depbar_zero_to_issue,
                name + "the waiting add's issue (the cycle after the visibility)", log);
            require(port + wd + 1 - i >= floor, name + "visible before the floor");
        }
        require(machine->read_reg(0, 5, 3) == 12 && machine->read_reg(0, 5, 7) == 0x100 + 64 + 5 &&
                machine->read_reg(0, 5, 11) == 0 && machine->read_reg(0, 0, 5) == nanosm::float_bits(2.0f),
            what + "data");
    }

    const auto& profile = canonical_profile();
    nanosm::Machine predicate(profile, compile("setp.eq.u32 p0, r0, r0\nhalt", profile), launch_warps(1),
        {.timeline = true, .debug = true});
    predicate.run();
    require(predicate.cycle() == nanosm::fetch_to_issue + nanosm::issue_to_operands(profile) + profile.timing.alu + 1,
        "the run did not end as the setp's predicate landed");
    const auto reads = events_named(predicate, "RF read");
    require(reads.size() == 1 && reads[0].start_cycle == nanosm::fetch_to_issue + nanosm::issue_to_sample,
        "the repeated operand was not one RF read at issue + issue_to_sample");
}

// A dependent add at qtxc's distance from its producer reads the new value, at several RF depths.
// One cycle earlier the sanitizer panics, and without the sanitizer the add reads the old value.
TEST(Rf, dependent_add_distance) {
    for (const auto& [lr, wd, window] : rf_depths) {
        const auto profile = rf_depth_profile(lr, wd, window);
        const auto what = depth_what(profile);
        const auto scheduled = qtx_program("add r1, r0, r0\nadd r2, r1, r1\nhalt\n", profile);
        const auto distance = nanosm::issue_to_visible(scheduled.instructions[0], profile) - nanosm::issue_register_stages;
        require_eq(scheduled.instructions[0].control.stall, distance, what + "qtxc's stall (the helper's distance)");
        const auto run = [&](uint64_t stall) {
            const auto text = hand_asm(profile, "sread r0, LANE_ID {pred=PT, stall=" +
                std::to_string(alu_distance(profile)) + ", set=-, wait=-}\nadd r1, r0, r0 {pred=PT, stall=" +
                std::to_string(stall) + ", set=-, wait=-}\nadd r2, r1, r1\nhalt\n");
            return debug_machine(profile, nanosm::assemble_asm(text, profile));
        };
        auto exact = run(distance);
        exact->run();
        require_eq(issued_at(*exact, 16).at(0) - issued_at(*exact, 8).at(0), distance,
            what + "the consumer's distance from its producer");
        require(exact->read_reg(0, 5, 2) == 20, what + "at the qtxc distance the add did not read the new r1");
        auto early = run(distance - 1);
#if NANOSM_SANITIZER
        expect_panic(*early, {"RF RAW hazard: missing stall or depbar wait for r1", "inst='add r2, r1, r1"},
            what + "one cycle early");
#else
        early->run();
        require(early->read_reg(0, 5, 1) == 10 && early->read_reg(0, 5, 2) == 0,
            what + "one cycle early, the sample at the landing edge did not see the OLD r1 (write-first forwarding?)");
#endif
    }
}

// An add after an fadd to the same register, at several RF depths: qtxc's stall makes the younger
// write land last. With a shorter stall the sanitizer panics, and without the sanitizer the older
// value stays.
TEST(Rf, waw_order) {
    for (const auto& [lr, wd, window] : rf_depths) {
        const auto profile = rf_depth_profile(lr, wd, window);
        const auto what = depth_what(profile);
        const auto scheduled = qtx_program("fadd r3, r1, r1\nadd r3, r2, r2\nhalt\n", profile);
        const uint64_t stall = profile.timing.fadd - profile.timing.alu + 1;
        require_eq(scheduled.instructions[0].control.stall, stall, what + "qtxc's WAW stall");
        // assemble_asm takes the stalls as written: the one under test is not raised.
        const auto run = [&](uint64_t fadd_stall) {
            const auto distance = std::to_string(alu_distance(profile));
            const auto text = hand_asm(profile, "mov r1, 0x3f8 {pred=PT, stall=" + distance + ", set=-, wait=-}\n"
                "shli r1, r1, 20\nmov r2, 3 {pred=PT, stall=" + distance + ", set=-, wait=-}\n"
                "fadd r3, r1, r1 {pred=PT, stall=" + std::to_string(fadd_stall) + ", set=-, wait=-}\n"
                "add r3, r2, r2\nhalt\n");
            return debug_machine(profile, nanosm::assemble_asm(text, profile));
        };
        auto ordered = run(stall);
        ordered->run();
        require(ordered->read_reg(0, 0, 3) == 6, what + "the younger add's value did not land last");
        auto early = run(stall - 2);
#if NANOSM_SANITIZER
        expect_panic(*early, {"RF WAW hazard: missing stall or depbar wait for r3"}, what + "WAW");
#else
        early->run();
        require(early->read_reg(0, 0, 3) == nanosm::float_bits(2.0f), what + "the add did not land before the fadd");
#endif
    }
}

// An lds.uni's result and an earlier add's booking meet at one bank's write port, at several RF
// depths: the booking keeps its cycle and the load's result is written the cycle after.
TEST(Rf, async_writer_vs_fixed_booking) {
    for (const auto& [lr, wd, window] : rf_depths) {
        const auto profile = rf_depth_profile(lr, wd, window);
        const auto what = depth_what(profile);
        nanosm::Instruction add;
        add.opcode = nanosm::Opcode::add;
        const auto lds_issue = nanosm::fetch_to_issue;
        const auto p = lds_issue + lds_shift(profile) + 2;
        const auto add_issue = p - nanosm::issue_to_port(add, profile);
        auto machine = debug_machine(profile,
            "lds.uni r0, [ur1] {pred=PT, stall=" + std::to_string(add_issue - lds_issue) + ", set=sb0, wait=-}\n"
            "add r6, r1, r1\n"
            "halt {pred=PT, stall=0, set=-, wait=sb0}\n");
        const auto landed = watch_registers(*machine, {0});
        require_eq(issued_at(*machine, 8), std::vector<uint64_t>{add_issue}, what + "the add's issue", issue_log(*machine));
        require_eq(rf_events(*machine, "RF write", 6), std::vector<uint64_t>{p}, what + "the booked add's port cycle (P)");
        require_eq(rf_events(*machine, "RF write", 0), std::vector<uint64_t>{p + 1}, what + "the lds's port cycle (P + 1)");
        require_eq(landed.at(0), std::vector<uint64_t>{p + 1 + wd}, what + "the lds's landing (P + 1 + Wd)");
        require_eq(machine->trace().summary().rf_async_waits, 1, what + "the lds's waits");
        require(machine->read_reg(0, 0, 0) == 0x100, what + "lds data");
    }
}

// A profile whose longest fixed dependency just fits the stall field is accepted, and one cycle
// more is refused.
TEST(Rf, profile_fields) {
    auto profile = canonical_profile();
    profile.rf_read_latency_cycles = 8;
    profile.rf_write_depth_cycles = 8;
    profile.urf_issue_to_port_cycles = nanosm::urf_longest_writer_path(profile);
    profile.timing.sfu = static_cast<uint8_t>(31 - (profile.rf_read_window_cycles - 1 + 8 + 8 + 1));
    nanosm::validate_device_profile(profile);
    ++profile.timing.sfu;
    expect_error<nanosm::ProfileError>([&] { nanosm::validate_device_profile(profile); }, {"five-bit stall field"},
        "a fixed dependency longer than the stall field");
}

// The read window as timing: each unit's write port and its dependent's distance at the canonical
// window, a window of 2 one cycle sooner, and the profiles the window refuses.
TEST(Rf, read_window_distances) {
    const auto& canonical = canonical_profile();
    auto narrow = canonical;
    narrow.rf_read_window_cycles = 2;
    nanosm::validate_device_profile(narrow);
    struct Row {
        std::string line;
        uint32_t port;   // issue to the write port (a setp: the predicate file's input)
        uint32_t reader; // issue to a dependent instruction's issue
    };
    for (const auto& row : std::vector<Row>{{"add r1, r0, r0", 6, 8}, {"fadd r1, r0, r0", 9, 11},
             {"ex2 r1, r0", 16, 18}, {"setp.eq.u32 p0, r0, r0", 6, 6}, {"setp.eq.f32 p0, r0, r0", 9, 9}}) {
        const auto op = nanosm::decode(nanosm::assemble_asm(hand_asm(canonical, row.line + "\nhalt"), canonical).words[0]);
        const auto reader = nanosm::is_setp(op.opcode)
            ? nanosm::issue_to_predicate_visible(op, canonical) - nanosm::issue_to_predicate_sample
            : nanosm::issue_to_visible(op, canonical) - nanosm::issue_to_sample;
        require(nanosm::issue_to_port(op, canonical) == row.port && reader == row.reader, row.line + ": its distances");
        require(nanosm::issue_to_port(op, narrow) + 1 == row.port, row.line + ": a narrower window is not a cycle sooner");
    }
    const auto refused = [&](const std::function<void(nanosm::DeviceProfile&)>& change, const std::string& needle,
                             const std::string& what) {
        auto profile = canonical;
        change(profile);
        expect_error<nanosm::ProfileError>([&] { nanosm::validate_device_profile(profile); }, {needle}, what);
    };
    refused([](auto& p) { p.rf_read_window_cycles = 1; }, "rf read_window_cycles must be in", "a window of one cycle");
    refused([](auto& p) { p.rf_read_window_cycles = 4; }, "rf read_window_cycles must be in", "a window past the limit");
    refused([](auto& p) { p.rf_read_ports_per_bank = 2; }, "1 read port a bank", "two read ports a bank");
}

// Two of the ALU's, FPU's and SFU's fixed write delays may be equal or two or more apart, never
// exactly one: the refusal names the two units, their profile fields and values.
TEST(Rf, write_delays_one_apart_are_refused) {
    auto equal = canonical_profile();
    equal.timing.fadd = equal.timing.alu;
    nanosm::validate_device_profile(equal);
    auto two_apart = canonical_profile();
    two_apart.timing.fadd = static_cast<uint8_t>(two_apart.timing.sfu - 2);
    nanosm::validate_device_profile(two_apart);
    auto fpu = canonical_profile();
    fpu.timing.fadd = static_cast<uint8_t>(fpu.timing.alu + 1);
    expect_error<nanosm::ProfileError>([&] { nanosm::validate_device_profile(fpu); },
        {"the ALU's and the FPU's fixed RF write delays differ by exactly one cycle",
            "issue + 6 from core.alu_latency_cycles = 1", "issue + 7 from core.fadd_latency_cycles = 2",
            "equal or at least two cycles apart"},
        "an FPU one cycle behind the ALU");
    auto sfu = canonical_profile();
    sfu.timing.fadd = static_cast<uint8_t>(sfu.timing.sfu + 1);
    expect_error<nanosm::ProfileError>([&] { nanosm::validate_device_profile(sfu); },
        {"the FPU's and the special-function unit's fixed RF write delays differ by exactly one cycle",
            "issue + 17 from core.fadd_latency_cycles = 12",
            "issue + 16 from sfu.latency_cycles = 8 with sfu.lanes = 4 of 16 lanes (11 cycles)"},
        "an FPU one cycle behind the SFU");
}

// Independent instructions that read one RF bank issue in consecutive cycles with no refusal, each
// sampled the cycle after, among memory instructions that read later. One warp, then several.
TEST(Rf, back_to_back_same_bank_reads) {
    const std::string setup = R"(
        sread r8, LANE_ID
        usread ur4, WARP_ID
        ur2r r4, ur4
        shli r8, r8, 2
        shli r4, r4, 6
        add r8, r8, r4
        mov r0, 4
        umov ur0, 4
        mov r2, 8
        mov r6, 12
        mov r1, 100
        mov r3, 200
    )";
    // Each instruction's distinct vector sources, for the run that follows the setup.
    const std::vector<std::vector<uint32_t>> mixed_sources{
        {0, 1}, {2, 3}, {6}, {8}, {}, {}, {6}, {}, {8}};
    const std::string mixed = setup + R"(
        add r10, r0, r1
        add r11, r2, r3
        xori r13, r6, 5
        addi r14, r8, 1
        lds.uni r16, [ur0 + 512] {pred=PT, stall=0, set=sb0, wait=-}
        stg [r8 + 4096], r1 {pred=PT, stall=0, set=sb1, wait=-}
        add r17, r6, r6
        lds r19, [r8 + 2048] {pred=PT, stall=0, set=sb2, wait=-}
        setp.ne.u32 p0, r8, 0
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1|sb2}
    )";
    const std::vector<std::vector<uint32_t>> arithmetic_sources{{0, 1}, {2, 3}, {6}, {8}, {6}, {8}};
    const std::string arithmetic = setup + R"(
        add r10, r0, r1
        add r11, r2, r3
        xori r13, r6, 5
        addi r14, r8, 1
        add r17, r6, r6
        setp.ne.u32 p0, r8, 0
        halt
    )";
    const auto& profile = canonical_profile();
    for (const auto& [warps, body, sources] : std::vector<std::tuple<uint32_t, std::string,
             std::vector<std::vector<uint32_t>>>>{{1, mixed, mixed_sources}, {4, arithmetic, arithmetic_sources}}) {
        const auto what = std::to_string(warps) + " warp(s): ";
        auto machine = debug_machine(profile, body, warps);
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        require_eq(machine->trace().summary().rf_window_refusals, 0, what + "window refusals");
        std::set<uint64_t> bank0_rounds;            // read rounds of instructions that read bank 0
        std::map<uint64_t, uint32_t> bank0_samples; // SIMT samples of bank 0 by cycle
        for (const auto& event : machine->trace().events()) {
            if (event.name == "RF read" && event.value == 0) ++bank0_samples[event.start_cycle];
            if (event.category == nanosm::TraceCategory::warp && event.detail.rfind("RF", 0) == 0) {
                require(false, what + "an RF refusal: " + event.detail + log);
            }
        }
        for (uint32_t warp = 0; warp < warps; ++warp) {
            std::vector<uint64_t> issues;
            for (std::size_t index = 0; index < sources.size(); ++index) {
                const auto cycles = warp_issue_cycles(*machine, warp, static_cast<uint32_t>(96 + 8 * index));
                require_eq(cycles.size(), 1, what + "issues of run instruction " + std::to_string(index), log);
                const auto cycle = cycles[0];
                issues.push_back(cycle);
                if (std::any_of(sources[index].begin(), sources[index].end(),
                        [&](uint32_t reg) { return reg % profile.rf_banks == 0; })) {
                    bank0_rounds.insert(cycle + 1);
                }
                for (const auto reg : sources[index]) {
                    uint32_t samples = 0;
                    for (const auto& event : machine->trace().events()) {
                        if (event.name == "RF read" && event.id == reg && event.start_cycle == cycle + 1 &&
                            event.track == 100 + warp) {
                            ++samples;
                        }
                    }
                    require_eq(samples, 1, what + "samples of r" + std::to_string(reg) + " of run instruction " +
                        std::to_string(index) + " at issue + issue_to_sample", log);
                }
            }
            for (std::size_t i = 1; i < issues.size(); ++i) {
                require_eq(issues[i], issues[0] + i, what + "warp " + std::to_string(warp) + "'s run instruction " +
                    std::to_string(i) + "'s issue (back to back)", log);
            }
            // The stg's command slot reads r9 in the lds's round.
            if (warps == 1) bank0_rounds.insert(issues[7] + 1);
            // Bank 0 is sampled once a cycle through the run, but not in the lds.uni's round.
            for (auto cycle = issues.front() + 1; cycle <= issues.back() + 1; ++cycle) {
                const auto expected = static_cast<uint32_t>(bank0_rounds.count(cycle));
                require_eq(bank0_samples[cycle], expected, what + "bank 0 samples at c" + std::to_string(cycle), log);
            }
            const auto base = [warp](uint32_t lane) { return 4 * lane + 64 * warp; };
            require_lanes(*machine, 10, 104, what + "arithmetic data", warp);
            require_lanes(*machine, 11, 208, what + "arithmetic data", warp);
            require_lanes(*machine, 13, 12u ^ 5u, what + "arithmetic data", warp);
            require_lanes(*machine, 14, [&](uint32_t lane) { return base(lane) + 1; }, what + "arithmetic data", warp);
            require_lanes(*machine, 17, 24, what + "arithmetic data", warp);
            if (warps == 1) {
                require_lanes(*machine, 16, 0x100 + 516 / 4, what + "memory data", warp);
                require_lanes(*machine, 19, [&](uint32_t lane) { return 0x100 + (2048 + base(lane)) / 4; },
                    what + "memory data", warp);
                require_lanes([&](uint32_t lane) { return machine->read_gmem_u32(4096 + base(lane)); }, 100,
                    what + "memory data (the stg)");
            }
        }
        check_read_capacity(*machine, profile);
    }
}

// Distinct sources of one instruction in one RF bank: qtxc leaves them alone while they fit the
// read window and parts them with a copy and a warning only past it, as the assembler and kernel
// load refuse them. Uniform operands and a register named twice are no more reads.
TEST(Rf, same_bank_sources) {
    const auto& profile = canonical_profile();
    const std::vector<std::tuple<std::string, std::string, uint32_t>> cases{
        {"add r1, r0, r2", "r0 and r2", 2},
        {"fma r1, r0, r2, r4", "r0, r2 and r4", 3},
        {"setp.eq.u32 p0, r0, r2", "r0 and r2", 2},
    };
    const auto mentions = [](const std::string& message, const std::string& where, const std::string& registers) {
        return message.rfind(where, 0) == 0 && message.find(": malformed instruction '") != std::string::npos &&
            message.find("its distinct sources " + registers + " are in one RF bank") != std::string::npos;
    };
    for (const auto& [line, registers, in_one_bank] : cases) {
        const auto source = line + "\nhalt\n";
        for (const uint32_t window : {3u, 2u}) {
            const auto what = "'" + line + "' at a window of " + std::to_string(window);
            const auto tight = window_profile(profile.rf_banks, window);
            const auto compiled = qtx_program(source, tight);
            if (in_one_bank <= window) {
                require(compiled.copies == 0 && compiled.warnings.empty() && compiled.instructions.size() == 2,
                    "qtxc on " + what + ": unexpected copy or warning");
            } else {
                require(compiled.copies == 1 && compiled.warnings.size() == 1 &&
                        compiled.warnings.front().rfind("line 1: '", 0) == 0 &&
                        compiled.warnings.front().find("from one register-file bank; qtxc inserted a copy of %r") !=
                            std::string::npos &&
                        compiled.instructions.size() == 3 &&
                        compiled.instructions.front().opcode == nanosm::Opcode::addi,
                    "qtxc's repair of " + what + ": " +
                        (compiled.warnings.empty() ? std::string("no warning") : compiled.warnings.front()));
            }
            (void)nanosm::assemble_asm(nanosm::emit_asm(compiled), tight);
            // The same line compiled for a profile whose banks part its sources, restamped for one
            // whose banks do not, at each read window.
            auto loose = tight;
            loose.rf_banks = 6;
            auto program = qtx_program(source, loose);
            program.profile_fingerprint = nanosm::device_profile_fingerprint(tight);
            auto kernel = nanosm::assemble_asm(nanosm::emit_asm(qtx_program(source, loose)), loose);
            kernel.profile_fingerprint = nanosm::device_profile_fingerprint(tight);
            if (in_one_bank <= window) {
                (void)nanosm::assemble_asm(nanosm::emit_asm(program), tight);
                nanosm::Machine machine(tight, kernel, launch_warps(1));
                machine.run();
                continue;
            }
            const auto assembler = error_of<nanosm::SimError>(
                [&] { (void)nanosm::assemble_asm(nanosm::emit_asm(program), tight); }, "the assembler on " + what);
            require(mentions(assembler, "line ", registers), "the assembler's refusal of " + what + ": " + assembler);
            const auto load = error_of<nanosm::SimError>(
                [&] { nanosm::Machine machine(tight, kernel, launch_warps(1)); }, "kernel load of " + what);
            require(mentions(load, "kernel pc 0", registers), "kernel load's refusal of " + what + ": " + load);
        }
    }
    // Uniform operands are no RF reads: these numbers would share a bank as vector registers.
    for (const std::string line : {"atom.add.uni r1, [ur2], ur4", "mbar.init [ur2], ur4",
             "mbar.arrive.expect_tx [ur2], ur4", "mbar.test_wait p0, [ur2], ur4", "mbar.try_wait p0, [ur2], ur4",
             "mma.async.m64n64k8 [ur0], [ur2], [ur4]", "acc.st [ur0, 64], r2"}) {
        (void)nanosm::assemble_asm(nanosm::emit_asm(qtx_program(line + "\nhalt\n", profile)), profile);
    }
    // The same register in several operand slots is one read.
    auto launch = launch_warps(1);
    image_bytes(launch.test_shmem, 256);
    nanosm::Machine machine(profile, compile(R"(
        sread r3, LANE_ID
        shli r3, r3, 2
        add r2, r3, r3
        mov r4, 0x3f8
        shli r4, r4, 20
        fma r5, r4, r4, r4
        setp.eq.u32 p0, r3, r3
        sts [r3 + 64], r3
        halt
    )", profile), std::move(launch), {.timeline = true, .debug = true});
    machine.run();
    require_lanes(machine, 2, [](uint32_t lane) { return 8 * lane; }, "add with a repeated source register");
    require_lanes(machine, 5, nanosm::float_bits(2.0f), "fma with a repeated source register");
    require_lanes(shmem_lanes(machine, 64), [](uint32_t lane) { return 4 * lane; }, "sts with a repeated source register");
    check_read_capacity(machine, profile);
}

// At a full read window, qtxc leaves same-bank sources of an add or a three-source fma uncopied
// and unwarned on both bank counts, and the compiled kernel runs to the lane values.
TEST(Rf, qtxc_window_three_same_bank) {
    for (const uint32_t banks : {2u, 3u}) {
        const auto profile = window_profile(banks, 3);
        const auto b1 = std::to_string(banks);
        const auto b2 = std::to_string(2 * banks);
        const std::string source =
            ".reg %g<8>\n"
            "sread %lane, LANE_ID\n"
            "addi %g0, %lane, 1\n"
            "addi %g" + b1 + ", %lane, 2\n"
            "add  %sum, %g0, %g" + b1 + "\n"
            "shl  %t, %lane, 19\n"
            "or   %g0, 0x3F800000, %t\n"
            "fadd %g" + b1 + ", %g0, 1.0\n"
            "fadd %g" + b2 + ", %g0, 2.0\n"
            "fma  %prod, %g0, %g" + b1 + ", %g" + b2 + "\n"
            "halt\n";
        const auto what = std::to_string(banks) + " banks: ";
        const auto program = nanosm::compile_qtx(source, profile);
        require(program.copies == 0 && program.warnings.empty(), what + "unexpected copy or warning");
        const auto g0 = number_of(program.register_names, "g0");
        require(g0 % banks == number_of(program.register_names, "g" + b1) % banks &&
                g0 % banks == number_of(program.register_names, "g" + b2) % banks,
            what + "the group's sources did not share a bank");
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
        nanosm::Machine machine(profile, kernel, launch_warps(1), {.timeline = true, .debug = true});
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "sum"),
            [](uint32_t lane) { return 2 * lane + 3; }, what + "same-bank add");
        require_lanes(machine, number_of(kernel.register_names, "prod"),
            [](uint32_t lane) {
                const float x = 1.0f + static_cast<float>(lane) / 16.0f;
                return nanosm::float_bits(x * (x + 1.0f) + (x + 2.0f));
            },
            what + "same-bank three-source fma");
        check_read_capacity(machine, profile);
    }
}

// Bank spreading stays active with the read window: on two banks, qtxc puts binary sources in
// different banks and steers a three-source fma to two-and-one rather than all three in one.
TEST(Rf, qtxc_spreads_on_two_banks) {
    const auto profile = window_profile(2, 3);
    const auto binary = nanosm::compile_qtx(
        "sread %lane, LANE_ID\naddi %a, %lane, 1\naddi %b, %lane, 2\nadd %c, %a, %b\nhalt\n", profile);
    require(binary.copies == 0 && binary.warnings.empty(), "free binary sources got a copy or warning");
    require(number_of(binary.register_names, "a") % 2 != number_of(binary.register_names, "b") % 2,
        "free binary sources were not spread across the banks");

    std::string groups = ".reg %x<8>, %y<8>\n";
    for (int j = 0; j < 8; ++j) groups += "mov %x" + std::to_string(j) + ", 0\nmov %y" + std::to_string(j) + ", 0\n";
    for (int j = 0; j < 8; ++j) {
        groups += "fadd %x" + std::to_string(j) + ", %x" + std::to_string(j) + ", %y" + std::to_string(j) + "\n";
    }
    const auto paired = nanosm::compile_qtx(groups + "halt\n", profile);
    require(paired.copies == 0 &&
            number_of(paired.register_names, "x0") % 2 != number_of(paired.register_names, "y0") % 2,
        "paired groups were not spread across two banks");

    const auto free_fma = nanosm::compile_qtx(
        "mov %a, 2.0\nmov %b, 3.0\nmov %c, 4.0\nfma %d, %a, %b, %c\nhalt\n", profile);
    require(free_fma.copies == 0 && free_fma.warnings.empty(), "free fma got a copy or warning");
    const uint32_t ba = number_of(free_fma.register_names, "a") % 2;
    const uint32_t bb = number_of(free_fma.register_names, "b") % 2;
    const uint32_t bc = number_of(free_fma.register_names, "c") % 2;
    require(!(ba == bb && bb == bc), "free three-source fma landed all in one bank");

    const std::string pinned_src =
        ".reg %g<8>\nmov %g0, 2.0\nmov %g2, 3.0\nmov %c, 4.0\nfma %d, %g0, %g2, %c\nhalt\n";
    const auto pinned = nanosm::compile_qtx(pinned_src, profile);
    require(pinned.copies == 0 && pinned.warnings.empty(), "pinned fma got a copy or warning");
    require(number_of(pinned.register_names, "c") % 2 != number_of(pinned.register_names, "g0") % 2,
        "third source of an fma was not steered to the other bank");
    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(pinned), profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    require_lanes(machine, number_of(kernel.register_names, "d"), nanosm::float_bits(10.0f), "steered fma result");
}

// At the narrower read window, two same-bank sources need no copy, a three-source fma is steered
// away from one bank where possible and copied when forced, and one bank refuses three sources.
TEST(Rf, qtxc_window_two_copies_and_refusal) {
    const auto two = window_profile(2, 2);
    const std::string pair_src =
        ".reg %g<8>\nsread %lane, LANE_ID\naddi %g0, %lane, 1\naddi %g2, %lane, 3\nadd %out, %g0, %g2\nhalt\n";
    const auto pair = nanosm::compile_qtx(pair_src, two);
    require(pair.copies == 0 && pair.warnings.empty(), "two same-bank sources got a copy at the narrower window");
    {
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(pair), two);
        nanosm::Machine machine(two, kernel, launch_warps(1));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "out"),
            [](uint32_t lane) { return 2 * lane + 4; }, "same-bank add at the narrower window");
    }

    // Two adds pull %c toward %g0's bank, while the fma must keep %c out of it to avoid a copy.
    const auto steered = nanosm::compile_qtx(
        ".reg %g<8>\nmov %g0, 2.0\nmov %g1, 1\nmov %g2, 3.0\nmov %g3, 5\nmov %c, 4.0\n"
        "add %t1, %c, %g1\nadd %t2, %c, %g3\nfma %d, %g0, %g2, %c\nhalt\n",
        two);
    require(steered.copies == 0 && steered.warnings.empty(),
        "bank choice did not prefer avoiding a copy over spreading binary adds");
    require(number_of(steered.register_names, "c") % 2 != number_of(steered.register_names, "g0") % 2,
        "third fma source landed in the crowded bank");

    const std::string forced_src =
        ".reg %g<8>\nsread %lane, LANE_ID\nshl %t, %lane, 19\nor %g0, 0x3F800000, %t\n"
        "fadd %g2, %g0, 1.0\nfadd %g4, %g0, 2.0\nfma %d, %g0, %g2, %g4\nhalt\n";
    const auto forced = nanosm::compile_qtx(forced_src, two);
    require(forced.copies == 1 && forced.warnings.size() == 1, "forced same-bank fma got the wrong copy count");
    {
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(forced), two);
        nanosm::Machine machine(two, kernel, launch_warps(1), {.timeline = true, .debug = true});
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "d"),
            [](uint32_t lane) {
                const float x = 1.0f + static_cast<float>(lane) / 16.0f;
                return nanosm::float_bits(x * (x + 1.0f) + (x + 2.0f));
            },
            "forced same-bank fma after copy");
        check_read_capacity(machine, two);
    }

    const auto one_narrow = window_profile(1, 2);
    expect_error<nanosm::SimError>(
        [&] { (void)nanosm::compile_qtx("mov %a, 2.0\nmov %b, 3.0\nmov %c, 4.0\nfma %d, %a, %b, %c\nhalt\n", one_narrow); },
        {"line 4:", "fma %d, %a, %b, %c", "distinct vector registers", "read window"},
        "three distinct sources on one bank at the narrower window");
    const auto repeated = nanosm::compile_qtx("mov %a, 2.0\nmov %b, 3.0\nfma %d, %a, %a, %b\nhalt\n", one_narrow);
    require(repeated.copies == 0 && repeated.warnings.empty(), "two distinct sources on one bank got a copy");
    const auto one_full = window_profile(1, 3);
    const auto full_fma = nanosm::compile_qtx("mov %a, 2.0\nmov %b, 3.0\nmov %c, 4.0\nfma %d, %a, %b, %c\nhalt\n", one_full);
    require(full_fma.copies == 0 && full_fma.warnings.empty(), "three sources on one bank at the full window got a copy");
}

// RFC21's picture of one instruction alone: its sources of one bank are read in the window's
// cycles from the first, and its result is at the write port its unit's distance after its
// issue, however many it reads there. On two and three banks, and at a window of 2.
TEST(Rf, read_window_one_instruction) {
    struct Case {
        std::string name;
        nanosm::Opcode opcode;
        std::vector<uint32_t> sources; // 0, 1, 2: the registers of bank 0. 3: the one of bank 1
        uint32_t value = 0;
    };
    const auto f = [](float value) { return nanosm::float_bits(value); };
    const std::vector<Case> cases{
        {"add", nanosm::Opcode::add, {0, 3}, f(2.0f) + f(5.0f)},
        {"fmul", nanosm::Opcode::fmul, {0, 1}, f(6.0f)},
        {"fma", nanosm::Opcode::fma, {0, 1, 2}, f(10.0f)},
        {"fma", nanosm::Opcode::fma, {0, 0, 0}, f(6.0f)},
    };
    for (const auto& [banks, window] : std::vector<std::pair<uint32_t, uint32_t>>{{2, 3}, {3, 3}, {2, 2}, {3, 2}}) {
        const auto profile = window_profile(banks, window);
        const std::array<uint32_t, 4> regs{0, banks, 2 * banks, 1};
        std::string text = float_reg(regs[0], 2.0f) + float_reg(regs[1], 3.0f) + float_reg(regs[2], 4.0f) +
            float_reg(regs[3], 5.0f);
        const uint32_t setup = 8; // instructions before the first case
        std::vector<const Case*> run;
        for (const auto& c : cases) {
            if (std::set<uint32_t>(c.sources.begin(), c.sources.end()).size() > window) continue; // malformed here
            text += "nop {pred=PT, stall=16, set=-, wait=-}\n" + c.name + " r" + std::to_string(40 + run.size());
            for (const auto source : c.sources) text += ", r" + std::to_string(regs[source]);
            text += "\n";
            run.push_back(&c);
        }
        auto machine = debug_machine(profile, text + "halt\n");
        machine->run();
        const auto reads = warp0_reads(*machine);
        for (std::size_t i = 0; i < run.size(); ++i) {
            const auto& c = *run[i];
            const auto what = std::to_string(banks) + " banks, window " + std::to_string(window) + ", " + c.name + " " +
                std::to_string(i) + ": ";
            const auto issue = issued_at(*machine, static_cast<uint32_t>(8 * (setup + 2 * i + 1))).at(0);
            // Each distinct source at the next cycle of its bank's window.
            std::map<uint64_t, std::set<uint32_t>> expected;
            std::array<uint32_t, 2> next{1, 1};
            std::set<uint32_t> booked;
            for (const auto source : c.sources) {
                if (booked.insert(source).second) expected[issue + next[source == 3 ? 1 : 0]++].insert(regs[source]);
            }
            for (uint64_t cycle = issue + 1; cycle <= issue + window; ++cycle) {
                std::set<uint32_t> sampled;
                if (const auto at = reads.find(cycle); at != reads.end()) {
                    for (const auto& [reg, bank] : at->second) sampled.insert(reg);
                }
                require_eq(sampled, expected[cycle], what + "the registers read in window cycle " + std::to_string(cycle - issue));
            }
            nanosm::Instruction inst;
            inst.opcode = c.opcode;
            const auto dst = static_cast<uint8_t>(40 + i);
            require_eq(rf_events(*machine, "RF write", dst), std::vector<uint64_t>{issue + nanosm::issue_to_port(inst, profile)},
                what + "its result at the write port");
            require_lanes(*machine, dst, c.value, what + "its result");
        }
        check_read_capacity(*machine, profile);
    }
}

// RFC21's picture of two instructions and one bank: the second is refused while its reads do not
// fit the bank's free cycles, another warp issues in that cycle, and neither result is late.
// With one source in the other bank the second issues at once.
TEST(Rf, read_window_two_instructions) {
    const auto profile = window_profile(2, 3);
    nanosm::Instruction fma;
    fma.opcode = nanosm::Opcode::fma;
    nanosm::Instruction add;
    add.opcode = nanosm::Opcode::add;
    std::string stream;
    for (uint32_t i = 0; i < 30; ++i) stream += "umov ur5, 1 {pred=PT, stall=2, set=-, wait=-}\n";
    for (const bool spread : {false, true}) {
        const auto what = std::string(spread ? "one source in each bank: " : "both sources in the fma's bank: ");
        // Warp 1 is the picture's warp A. Warp 0 issues a umov every other cycle.
        const uint32_t second = spread ? 19 : 18;
        auto machine = debug_machine(profile,
            "usread ur0, WARP_ID\nusetp.eq.u32 p0, ur0, 1\n" + float_reg(10, 2.0f) + float_reg(12, 3.0f) +
            float_reg(14, 4.0f) + "mov r16, 7\nmov r18, 9\nmov r19, 11\n" +
            "bra.uni a_path {pred=p0, stall=0, set=-, wait=-}\n" + stream + "halt\n" +
            "a_path: nop {pred=PT, stall=24, set=-, wait=-}\n"
            "fma r11, r10, r12, r14\n"
            "add r4, r16, r" + std::to_string(second) + "\nhalt\n", 2);
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto issues = issue_records(*machine);
        const auto issue_of = [&](const std::string& opcode) {
            const auto at = std::find_if(issues.begin(), issues.end(),
                [&](const auto& issue) { return issue.warp == 1 && issue.opcode == opcode; });
            require(at != issues.end(), what + "warp 1 issued no " + opcode + log);
            return at->cycle;
        };
        const auto t = issue_of("fma");
        const uint64_t waited = spread ? 0 : 1;
        require_eq(issue_of("add"), t + 1 + waited, what + "the add's issue", log);
        require_eq(refusals(*machine, 1, "RF read window"), spread ? Slices{} : Slices{{t + 1, 1}},
            what + "the add's refusals (start, cycles)", log);
        require_eq(machine->trace().summary().rf_window_refusals, waited, what + "the summary's window refusals");
        if (!spread) {
            require(std::any_of(issues.begin(), issues.end(),
                        [&](const auto& issue) { return issue.warp == 0 && issue.cycle == t + 1 && issue.opcode == "umov"; }),
                what + "warp 0 did not issue in the cycle the add was refused" + log);
        }
        // A register's reads from the fma's issue on (its setup read it before).
        const auto read_at = [&](uint32_t reg) {
            auto cycles = warp_rf_events(*machine, 1, "RF read", reg);
            cycles.erase(std::remove_if(cycles.begin(), cycles.end(), [&](uint64_t cycle) { return cycle <= t; }), cycles.end());
            return cycles;
        };
        const auto one = [](uint64_t cycle) { return std::vector<uint64_t>{cycle}; };
        require(read_at(10) == one(t + 1) && read_at(12) == one(t + 2) && read_at(14) == one(t + 3),
            what + "the fma's reads are not in its window's three cycles" + log);
        // The add's bank-0 reads take the cycles the fma left, the bank-1 read its window's first.
        require_eq(read_at(16), one(t + 4), what + "the add's read of r16", log);
        require_eq(read_at(second), one(spread ? t + 2 : t + 5), what + "the add's read of its second source", log);
        require_eq(warp_rf_events(*machine, 1, "RF write", 11), one(t + nanosm::issue_to_port(fma, profile)),
            what + "the fma's result at the write port", log);
        require_eq(warp_rf_events(*machine, 1, "RF write", 4), one(t + 1 + waited + nanosm::issue_to_port(add, profile)),
            what + "the add's result at the write port", log);
        require_lanes(*machine, 11, nanosm::float_bits(10.0f), what + "the fma", 1);
        require_lanes(*machine, 4, spread ? 18 : 16, what + "the add", 1);
        check_read_capacity(*machine, profile);
    }
}

// The listing Huerta et al. timed, as RFC21 gives it: two fmas between two markers, the second
// with one, two or three sources in the first one's bank. Each source more there is one cycle
// more between the markers. The same with two fmuls at a window of 2.
TEST(Rf, read_window_huerta_listing) {
    struct Case {
        uint32_t window = 0;
        std::string first;
        std::string second;
        uint32_t more_in_first_bank = 0; // the second's sources there, beyond one
        float value = 0;
    };
    const std::vector<Case> cases{
        {3, "fma r11, r10, r12, r14", "fma r13, r16, r17, r19", 0, 6.0f},
        {3, "fma r11, r10, r12, r14", "fma r13, r16, r17, r18", 1, 6.0f},
        {3, "fma r11, r10, r12, r14", "fma r13, r16, r18, r20", 2, 6.0f},
        {2, "fmul r11, r10, r12", "fmul r13, r16, r17", 0, 4.0f},
        {2, "fmul r11, r10, r12", "fmul r13, r16, r18", 1, 4.0f},
    };
    const uint32_t between = 4; // instructions between the markers
    for (const auto& c : cases) {
        const auto profile = window_profile(2, c.window);
        const auto what = "window " + std::to_string(c.window) + ", " + c.second + ": ";
        std::string text;
        const std::vector<uint32_t> sources{10, 12, 14, 16, 17, 18, 19, 20};
        for (const auto reg : sources) text += float_reg(reg, 2.0f);
        const auto first_marker = static_cast<uint32_t>(2 * sources.size() + 1);
        auto machine = debug_machine(profile, text + "nop {pred=PT, stall=16, set=-, wait=-}\n"
            "nop\nnop\n" + c.first + "\n" + c.second + "\nnop\nnop\nhalt\n");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        require_eq(issued_at(*machine, 8 * (first_marker + between + 1)).at(0) - issued_at(*machine, 8 * first_marker).at(0),
            between + 1 + c.more_in_first_bank, what + "cycles between the markers", log);
        require_eq(machine->trace().summary().rf_window_refusals, c.more_in_first_bank, what + "window refusals");
        require_lanes(*machine, 11, nanosm::float_bits(c.value), what + "the first");
        require_lanes(*machine, 13, nanosm::float_bits(c.value), what + "the second");
        check_read_capacity(*machine, profile);
    }
}

// RFC21's picture of the bubble: an acc.st beat is denied its bank's port under a stream that
// reads the bank every cycle, and reads in the one cycle then kept from the stream. No
// instruction of the stream is refused: the later ones read a cycle further into their windows.
TEST(Rf, async_reader_gets_a_bubble) {
    const auto& profile = canonical_profile();
    const uint32_t stream = 12;
    std::string addis;
    for (uint32_t i = 0; i < stream; ++i) addis += "addi r1, r24, " + std::to_string(i) + "\n";
    auto machine = debug_machine(profile, R"(
        umov ur2, 0
        umov ur3, 0
        mov r25, 7
        sread r0, LANE_ID
        mov r24, 5 {pred=PT, stall=8, set=-, wait=-}
        acc.st [ur2, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}
    )" + addis + R"(
        add r4, r24, r25
        acc.ld r10, [ur2, 64] {pred=PT, stall=0, set=sb1, wait=sb0}
        halt {pred=PT, stall=0, set=-, wait=sb1}
    )");
    machine->run();
    const auto log = " | issues" + issue_log(*machine);
    const auto a = issued_at(*machine, 5 * 8).at(0);
    for (uint32_t i = 0; i <= stream; ++i) {
        require_eq(issued_at(*machine, (6 + i) * 8), std::vector<uint64_t>{a + 1 + i},
            "stream instruction " + std::to_string(i) + "'s issue (back to back)", log);
    }
    // The beat stages the cycle after dispatch and is denied on bank 0 the cycle after that.
    const auto denied = a + nanosm::issue_to_dispatch(profile) + 2;
    const auto bubble = denied + profile.rf_read_window_cycles + 2;
    require_eq(rf_events(*machine, "RF read", 0), std::vector<uint64_t>{bubble}, "the beat's read (the bubble)", log);
    std::vector<uint64_t> stream_reads;
    for (uint32_t i = 0; i <= stream; ++i) {
        const auto first_cycle = a + 1 + i + nanosm::issue_to_sample;
        stream_reads.push_back(first_cycle < bubble ? first_cycle : first_cycle + 1);
    }
    require_eq(rf_events(*machine, "RF read", 24), stream_reads, "the stream's reads of its bank (none in the bubble)", log);
    require_eq(rf_events(*machine, "RF read", 25), std::vector<uint64_t>{a + 1 + stream + nanosm::issue_to_sample},
        "the add's read of the other bank (its window's first cycle)", log);
    nanosm::Instruction add;
    add.opcode = nanosm::Opcode::add;
    require_eq(rf_events(*machine, "RF write", 4), std::vector<uint64_t>{a + 1 + stream + nanosm::issue_to_port(add, profile)},
        "the add's result at the write port (not late)", log);
    require_eq(machine->trace().summary().rf_read_bubbles, 1, "bubbles");
    require_eq(machine->trace().summary().rf_window_refusals, 0, "window refusals");
    require_lanes(*machine, 1, 5 + stream - 1, "the last addi");
    require_lanes(*machine, 4, 12, "the add");
    require_lanes(*machine, 10, [](uint32_t lane) { return lane; }, "the acc.st -> acc.ld round trip");
    check_read_capacity(*machine, profile);
}

// Two async readers of one bank, an acc.st's beat and an stg.v8's store data, take the bubbles in
// a stream of reads of that bank in round-robin order, one bubble at a time. Then a long stream
// against acc.st.v8 and stg.v8: every accepted read is in its window and every beat's wait is bounded.
TEST(Rf, async_readers_round_robin) {
    const auto stg_data = [](const nanosm::Machine& machine) {
        for (uint32_t j = 0; j < 8; ++j) {
            require_lanes(gmem_lanes(machine, 4 * j, 32), [&](uint32_t lane) { return lane + 200 + 10 * j; }, "stg.v8 data");
        }
    };
    {
        // One lane group per stg.v8: it reads each of r18 .. r25 once.
        auto profile = canonical_profile();
        profile.lsu_store_group_lanes = 16;
        std::string setup = "sread r0, LANE_ID\naddi r9, r0, 100\n";
        for (uint32_t j = 0; j < 8; ++j) setup += "addi r" + std::to_string(18 + j) + ", r0, " + std::to_string(200 + 10 * j) + "\n";
        setup += "shli r43, r0, 5\n"; // the stg.v8's per-lane sectors: 32 x lane
        std::string stream;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            for (const auto& [reg, imm] : std::vector<std::pair<uint32_t, uint32_t>>{{1, 1}, {2, 2}, {4, 3}, {5, 4},
                     {7, 5}, {8, 6}, {10, 7}, {11, 8}, {13, 9}, {14, 10}, {16, 11}, {17, 12}}) {
                stream += "addi r" + std::to_string(reg) + ", r30, " + std::to_string(imm) + "\n";
            }
        }
        auto machine = debug_machine(profile, R"(
            umov ur2, 0
            umov ur3, 0
        )" + setup + R"(
            mov r30, 5 {pred=PT, stall=8, set=-, wait=-}
            acc.st [ur2, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}
            stg.v8 [r43], r18 {pred=PT, stall=0, set=sb2, wait=-}
        )" + stream + R"(
            acc.ld r50, [ur2, 64] {pred=PT, stall=0, set=sb3, wait=sb0}
            halt {pred=PT, stall=0, set=-, wait=sb2|sb3}
        )");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto a = issued_at(*machine, 14 * 8).at(0);
        // The beat stages at dispatch + 1 and is denied at dispatch + 2. The LSU enters the
        // stage as the beat samples in bubble 1, is denied the next cycle, and takes bubble 2.
        const auto denied = a + nanosm::issue_to_dispatch(profile) + 2;
        const auto lead = profile.rf_read_window_cycles + 2;
        require_eq(last_rf_read(*machine, 0), denied + lead, "the acc.st's read (the first bubble)", log);
        require_eq(last_rf_read(*machine, 18), denied + 2 * lead + 1, "the LSU's read (the next bubble)", log);
        std::vector<uint64_t> issues;
        for (uint32_t i = 0; i < 24; ++i) issues.push_back(issued_at(*machine, (16 + i) * 8).at(0));
        require_reads_in_windows(*machine, profile, 30, issues, log);
        require_lanes(*machine, 50, [](uint32_t lane) { return lane; }, "tmem data (acc.st -> acc.ld)");
        stg_data(*machine);
        check_read_capacity(*machine, profile);
    }
    {
        const auto& profile = canonical_profile();
        std::string setup = "sread r0, LANE_ID\n";
        for (uint32_t j = 1; j < 8; ++j) setup += "addi r" + std::to_string(j) + ", r0, " + std::to_string(10 * j) + "\n";
        for (uint32_t j = 0; j < 8; ++j) setup += "addi r" + std::to_string(9 + j) + ", r0, " + std::to_string(100 + 10 * j) + "\n";
        for (uint32_t j = 0; j < 8; ++j) setup += "addi r" + std::to_string(18 + j) + ", r0, " + std::to_string(200 + 10 * j) + "\n";
        setup += "shli r43, r0, 5\n"; // the stg.v8's per-lane sectors: 32 x lane
        std::string pressure;
        for (uint32_t i = 0; i < 60; ++i) pressure += "addi r41, r30, " + std::to_string(i) + "\n";
        auto machine = debug_machine(profile, R"(
            umov ur2, 0
            umov ur3, 0
        )" + setup + R"(
            mov r30, 5 {pred=PT, stall=8, set=-, wait=-}
            acc.st.v8 [ur2, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}
            stg.v8 [r43], r18 {pred=PT, stall=0, set=sb2, wait=-}
        )" + pressure + R"(
            acc.ld.v8 r50, [ur2, 64] {pred=PT, stall=0, set=sb3, wait=sb0}
            halt {pred=PT, stall=0, set=-, wait=sb2|sb3}
        )");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const uint32_t acc_st = 28; // the acc.st.v8's instruction index
        const auto a = issued_at(*machine, acc_st * 8).at(0);
        const auto t = nanosm::issue_to_dispatch(profile);
        std::vector<uint64_t> issues;
        for (uint32_t i = 0; i < 60; ++i) issues.push_back(issued_at(*machine, (acc_st + 2 + i) * 8).at(0));
        require_reads_in_windows(*machine, profile, 30, issues, log);
        nanosm::Instruction addi;
        addi.opcode = nanosm::Opcode::addi;
        auto results = issues;
        for (auto& cycle : results) cycle += nanosm::issue_to_port(addi, profile);
        require_eq(rf_events(*machine, "RF write", 41), results, "the addis' results at the write port (none late)", log);
        // Beat 0 tries its bank from dispatch + 2, beat j from the cycle after beat j - 1's grant.
        // Two readers alternate through the single late-read stage, one bubble at a time.
        uint32_t longest = 0;
        auto ready = a + t + 2;
        for (uint32_t j = 0; j < 8; ++j) {
            const auto grant = last_rf_read(*machine, static_cast<uint8_t>(j));
            require(grant >= ready, "a beat was read before it was wanted");
            longest = std::max(longest, static_cast<uint32_t>(grant - ready));
            ready = grant + 1;
        }
        require(longest <= 2 * (profile.rf_read_window_cycles + 3),
            "an acc.st beat waited " + std::to_string(longest) + " cycles" + log);
        const auto& summary = machine->trace().summary();
        require(summary.rf_read_bubbles > 0 && summary.rf_window_refusals > 0,
            "the pressure needed no bubble, or no bubble ever filled a window" + log);
        for (const auto& [start, length] : refusals(*machine, 0, "RF read window")) {
            require(length == 1, "a window refusal of more than one cycle at c" + std::to_string(start) + log);
        }
        for (uint32_t j = 0; j < 8; ++j) {
            require_lanes(*machine, 50 + j, [&](uint32_t lane) { return lane + 10 * j; }, "tmem data (acc.st.v8 -> acc.ld.v8)");
        }
        stg_data(*machine);
        check_read_capacity(*machine, profile);
    }
}

// An lds.uni's result reaches a bank's write port amid a stream of movs that book it every cycle:
// the stream is refused from the cycle after the denial, the result's wait is bounded, and the
// stream goes on after the write.
TEST(Rf, async_writer_under_a_booking_stream) {
    const auto& profile = canonical_profile();
    nanosm::Instruction mov;
    mov.opcode = nanosm::Opcode::mov;
    const auto d = nanosm::issue_to_port(mov, profile);
    const auto b = profile.rf_banks;
    std::string stream;
    for (uint32_t i = 0; i < 40; ++i) stream += "mov r" + std::to_string(b * (1 + i % 8)) + ", " + std::to_string(i) + "\n";
    auto machine = debug_machine(profile,
        "lds.uni r0, [ur1] {pred=PT, stall=0, set=sb0, wait=-}\n" + stream +
        "halt {pred=PT, stall=0, set=-, wait=sb0}\n");
    machine->run();
    const auto log = " | issues" + issue_log(*machine);
    const auto p = issued_at(*machine, 0).at(0) + lds_shift(profile) + 2;
    const auto written = rf_events(*machine, "RF write", 0);
    require(written.size() == 1 && written[0] > p, "the lds.uni's result was not denied at P" + log);
    require(written[0] <= p + d + 1, "the result waited " + std::to_string(written[0] - p) +
        " cycles under the stream (bound " + std::to_string(d + 1) + ")" + log);
    require_eq(machine->trace().summary().rf_async_waits, written[0] - p, "the result's waits");
    require(machine->trace().summary().rf_simt_inhibited > 0, "the stream was never inhibited" + log);
    const auto inhibited = refusals(*machine, 0, "RF write inhibited");
    require(inhibited.size() == 1 && inhibited[0].first == p + 1 && inhibited[0].first + inhibited[0].second == written[0] + 1,
        "the stream was not refused from P + 1 through the write:" + describe(inhibited) + log);
    require(machine->read_reg(0, 0, 0) == 0x100 && machine->read_reg(0, 0, b * (1 + 39 % 8)) == 39, "data");
}

// An acc.st.v8's beats under a stream of addis that read one of its banks every cycle: a beat's
// wait for that bank is a bubble's lead at the most, every accepted read is in its window, no
// result is late, and the data read back are right.
TEST(Rf, async_reader_under_a_read_stream) {
    const auto& profile = canonical_profile();
    std::string setup = "sread r0, LANE_ID\n";
    for (uint32_t j = 1; j < 8; ++j) setup += "addi r" + std::to_string(j) + ", r0, " + std::to_string(10 * j) + "\n";
    std::string pressure;
    for (uint32_t i = 0; i < 40; ++i) pressure += "addi r41, r27, " + std::to_string(i) + "\n";
    auto machine = debug_machine(profile, R"(
        umov ur2, 0
        umov ur3, 0
    )" + setup + R"(
        mov r27, 5 {pred=PT, stall=8, set=-, wait=-}
        acc.st.v8 [ur2, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}
    )" + pressure + R"(
        acc.ld.v8 r50, [ur2, 64] {pred=PT, stall=0, set=sb3, wait=sb0}
        halt {pred=PT, stall=0, set=-, wait=sb3}
    )");
    machine->run();
    const auto log = " | issues" + issue_log(*machine);
    const uint32_t acc_st = 11; // the acc.st.v8's instruction index
    const auto a = issued_at(*machine, acc_st * 8).at(0);
    std::vector<uint64_t> issues;
    for (uint32_t i = 0; i < 40; ++i) issues.push_back(issued_at(*machine, (acc_st + 1 + i) * 8).at(0));
    require_reads_in_windows(*machine, profile, 27, issues, log);
    nanosm::Instruction addi;
    addi.opcode = nanosm::Opcode::addi;
    auto results = issues;
    for (auto& cycle : results) cycle += nanosm::issue_to_port(addi, profile);
    require_eq(rf_events(*machine, "RF write", 41), results, "the addis' results at the write port (none late)", log);
    // Beat 0 wants its bank from dispatch + 1, beat j from the cycle after beat j - 1's grant.
    uint32_t longest = 0;
    auto ready = a + nanosm::issue_to_dispatch(profile) + 1;
    for (uint32_t j = 0; j < 8; ++j) {
        const auto grant = last_rf_read(*machine, static_cast<uint8_t>(j));
        require(grant >= ready, "a beat was read before it was wanted");
        longest = std::max(longest, static_cast<uint32_t>(grant - ready));
        ready = grant + 1;
    }
    require(longest >= 1 && longest <= profile.rf_read_window_cycles + 2, "the longest beat wait was " +
        std::to_string(longest) + " cycles (outside its bound)" + log);
    require(machine->trace().summary().rf_read_bubbles >= 3, "fewer bubbles than beats of the stream's bank" + log);
    for (uint32_t j = 0; j < 8; ++j) {
        require_lanes(*machine, 50 + j, [&](uint32_t lane) { return lane + 10 * j; }, "tmem data (acc.st.v8 -> acc.ld.v8)");
    }
    check_read_capacity(*machine, profile);
}

// Every warp slot in use, each warp touching its own state: its vector and uniform registers and
// predicates, a depbar, its shmem order, the stall count, an arrival and a try_wait on one barrier
// that all of them arrive at, and its trace track.
TEST(Rf, sixteen_warps) {
    const auto& profile = canonical_profile();
    auto launch = launch_warps(16);
    write_mbar(image_bytes(launch.test_shmem, 8192), 4096, mbar_state(16, 16));
    nanosm::Machine machine(profile, compile(R"(
        usread ur0, WARP_ID
        ur2r r0, ur0
        sread r1, LANE_ID
        sread r10, THREAD_ID
        shli r2, r0, 6
        shli r4, r1, 2
        add r5, r2, r4
        addi r7, r0, 100
        sts [r5 + 1024], r7
        lds r8, [r5 + 1024]
        umov ur6, 4096
        mbar.arrive [ur6]
    wait:
        mbar.try_wait p0, [ur6], 0
        @!p0 bra.uni wait
        addi r63, r8, 1
        halt
    )", profile), std::move(launch), {.timeline = true});
    machine.run();
    std::set<uint32_t> tracks;
    for (const auto& event : machine.trace().events()) {
        if (event.category == nanosm::TraceCategory::warp) tracks.insert(event.track);
    }
    require(tracks.size() == 16 && *tracks.begin() == 100 && *tracks.rbegin() == 115, "a trace track for every warp");
    for (uint32_t warp = 0; warp < 16; ++warp) {
        const auto where = "warp " + std::to_string(warp) + " data";
        require_lanes(machine, 10, [&](uint32_t lane) { return 16 * warp + lane; }, where + ": THREAD_ID", warp);
        require_lanes(machine, 8, warp + 100, where + ": the lds behind its own sts", warp);
        require_lanes(machine, 63, warp + 101, where + ": the addi after the barrier", warp);
        require_lanes(shmem_lanes(machine, 1024 + 64 * warp), warp + 100, where + ": the sts");
        require(machine.read_ureg(warp, 0) == warp && machine.read_ureg(warp, 6) == 4096,
            "warp " + std::to_string(warp) + " uniform registers");
        for (uint8_t bar = 0; bar < 6; ++bar) require(machine.depbar_value(warp, bar) == 0, "a depbar left set");
    }
    const auto state = machine.read_mbar_state(4096);
    require(state.phase && state.remaining == 16, "the barrier did not complete one phase with every warp's arrival");
    const auto& summary = machine.trace().summary();
    uint64_t warp_cycles = 0;
    for (const auto cycles : summary.warp_cycles) warp_cycles += cycles;
    require(warp_cycles == summary.cycles * 16, "warp attribution does not cover every warp");
}

// Two late writers on opposite free banks share one late-write bus: the tie flips on contested
// offers, stays pinned across an odd count of solo grants, and the loser wins the next tie.
TEST(Rf, late_write_double_offer_and_pinned_tie) {
    const auto& profile = canonical_profile();
    const auto wd = profile.rf_write_depth_cycles;
    const auto lds_delay = issue_to_shmem_grant(profile, true) + read_return(profile) + 1;
    const auto acc_delay =
        nanosm::issue_to_dispatch(profile) + 1 + profile.tmem_port_depth + profile.tmem_read_latency_cycles;
    const auto gap = std::to_string(lds_delay - acc_delay);
    auto machine = debug_machine(profile,
        "sread r0, LANE_ID\n"
        "shli r0, r0, 2\n"
        "mov r2, 77\n"
        "umov ur0, 0\n"
        "umov ur1, 0\n"
        "acc.st [ur0, 64], r2 {pred=PT, stall=0, set=sb0, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb0}\n"
        "lds r6, [r0] {pred=PT, stall=" + gap + ", set=sb0, wait=-}\n"
        "acc.ld r7, [ur0, 64] {pred=PT, stall=0, set=sb1, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb0|sb1}\n"
        "lds.uni r9, [ur1 + 4] {pred=PT, stall=0, set=sb2, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb2}\n"
        "lds.uni r13, [ur1 + 8] {pred=PT, stall=0, set=sb2, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb2}\n"
        "lds r8, [r0 + 64] {pred=PT, stall=" + gap + ", set=sb3, wait=-}\n"
        "acc.ld r11, [ur0, 64] {pred=PT, stall=0, set=sb4, wait=-}\n"
        "halt {pred=PT, stall=0, set=-, wait=sb3|sb4}\n");
    const auto landed = watch_registers(*machine, {6, 7, 8, 9, 11, 13});
    const auto log = " | issues" + issue_log(*machine);
    const auto p1 = issued_at(*machine, 7 * 8).at(0) + lds_delay;
    const auto p2 = issued_at(*machine, 14 * 8).at(0) + lds_delay;
    require_eq(rf_events(*machine, "RF write", 6), std::vector<uint64_t>{p1}, "first double offer winner", log);
    require_eq(rf_events(*machine, "RF write", 7), std::vector<uint64_t>{p1 + 1}, "first double offer loser", log);
    require_eq(landed.at(6), std::vector<uint64_t>{p1 + wd}, "first winner landing", log);
    require_eq(landed.at(7), std::vector<uint64_t>{p1 + 1 + wd}, "first loser landing", log);
    require_eq(rf_events(*machine, "RF write", 11), std::vector<uint64_t>{p2}, "second double offer winner", log);
    require_eq(rf_events(*machine, "RF write", 8), std::vector<uint64_t>{p2 + 1}, "second double offer loser", log);
    require_eq(landed.at(11), std::vector<uint64_t>{p2 + wd}, "second winner landing", log);
    require_eq(landed.at(8), std::vector<uint64_t>{p2 + 1 + wd}, "second loser landing", log);
    require_eq(machine->trace().summary().rf_async_waits, 2u, "contested offer waits only");
    require_eq(machine->trace().summary().rf_simt_inhibited, 0u, "no fixed write inhibition");
    require_lanes(*machine, 6, [](uint32_t lane) { return 0x100 + lane; }, "first lds data");
    require_lanes(*machine, 7, 77u, "first acc.ld data");
    require_lanes(*machine, 9, 0x101u, "first solo lds.uni data");
    require_lanes(*machine, 13, 0x102u, "second solo lds.uni data");
    require_lanes(*machine, 8, [](uint32_t lane) { return 0x100 + 16 + lane; }, "second lds data");
    require_lanes(*machine, 11, 77u, "second acc.ld data");
}

// On three RF banks, alternating contested bank-pair offers rotate each winning bank to the
// back of the bank priority order so no offering bank is starved.
TEST(Rf, late_write_three_bank_fairness) {
    const auto profile = window_profile(3, 3);
    const auto lds_delay = issue_to_shmem_grant(profile, true) + read_return(profile) + 1;
    const auto acc_delay =
        nanosm::issue_to_dispatch(profile) + 1 + profile.tmem_port_depth + profile.tmem_read_latency_cycles;
    const auto gap = std::to_string(lds_delay - acc_delay);
    auto machine = debug_machine(profile,
        "sread r0, LANE_ID\n"
        "shli r0, r0, 2\n"
        "mov r3, 55\n"
        "umov ur0, 0\n"
        "acc.st [ur0, 64], r3 {pred=PT, stall=0, set=sb0, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb0}\n"
        "lds r6, [r0] {pred=PT, stall=" + gap + ", set=sb0, wait=-}\n"
        "acc.ld r7, [ur0, 64] {pred=PT, stall=0, set=sb1, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb0|sb1}\n"
        "lds r9, [r0 + 64] {pred=PT, stall=" + gap + ", set=sb2, wait=-}\n"
        "acc.ld r11, [ur0, 64] {pred=PT, stall=0, set=sb3, wait=-}\n"
        "nop {pred=PT, stall=0, set=-, wait=sb2|sb3}\n"
        "lds r12, [r0 + 128] {pred=PT, stall=" + gap + ", set=sb4, wait=-}\n"
        "acc.ld r13, [ur0, 64] {pred=PT, stall=0, set=sb5, wait=-}\n"
        "halt {pred=PT, stall=0, set=-, wait=sb4|sb5}\n");
    machine->run();
    const auto log = " | issues" + issue_log(*machine);
    const auto p1 = issued_at(*machine, 6 * 8).at(0) + lds_delay;
    const auto p2 = issued_at(*machine, 9 * 8).at(0) + lds_delay;
    const auto p3 = issued_at(*machine, 12 * 8).at(0) + lds_delay;
    require_eq(rf_events(*machine, "RF write", 6), std::vector<uint64_t>{p1}, "first offer winner", log);
    require_eq(rf_events(*machine, "RF write", 7), std::vector<uint64_t>{p1 + 1}, "first offer loser", log);
    require_eq(rf_events(*machine, "RF write", 11), std::vector<uint64_t>{p2}, "second offer winner", log);
    require_eq(rf_events(*machine, "RF write", 9), std::vector<uint64_t>{p2 + 1}, "second offer loser", log);
    require_eq(rf_events(*machine, "RF write", 13), std::vector<uint64_t>{p3}, "third offer winner", log);
    require_eq(rf_events(*machine, "RF write", 12), std::vector<uint64_t>{p3 + 1}, "third offer loser", log);
    require_lanes(*machine, 6, [](uint32_t lane) { return 0x100 + lane; }, "first lds data");
    require_lanes(*machine, 11, 55u, "second acc.ld data");
    require_lanes(*machine, 13, 55u, "third acc.ld data");
}

// A losing contested offer settles owed without inhibiting, a fixed booking meeting a late write
// inhibits while owed, and a single-stage write path lands and drains both split registers.
TEST(Rf, late_write_offer_and_depth_one_drain) {
    {
        const auto& profile = canonical_profile();
        nanosm::Instruction mov;
        mov.opcode = nanosm::Opcode::mov;
        const auto mov_delay = nanosm::issue_to_port(mov, profile);
        const auto lds_delay = issue_to_shmem_grant(profile, true) + read_return(profile) + 1;
        const auto acc_delay =
            nanosm::issue_to_dispatch(profile) + 1 + profile.tmem_port_depth + profile.tmem_read_latency_cycles;
        const auto lds_to_acc = lds_delay - acc_delay;
        const auto acc_to_fixed = (lds_delay + 1 - mov_delay) - lds_to_acc;
        auto machine = debug_machine(profile,
            "sread r0, LANE_ID\n"
            "shli r0, r0, 2\n"
            "mov r2, 88\n"
            "umov ur0, 0\n"
            "acc.st [ur0, 64], r2 {pred=PT, stall=0, set=sb0, wait=-}\n"
            "nop {pred=PT, stall=0, set=-, wait=sb0}\n"
            "lds r6, [r0] {pred=PT, stall=" + std::to_string(lds_to_acc) + ", set=sb0, wait=-}\n"
            "acc.ld r7, [ur0, 64] {pred=PT, stall=" + std::to_string(acc_to_fixed) + ", set=sb1, wait=-}\n"
            "mov r15, 11 {pred=PT, stall=" + std::to_string(mov_delay) + ", set=-, wait=-}\n"
            "mov r17, 12\n"
            "mov r19, 13\n"
            "halt {pred=PT, stall=0, set=-, wait=sb0|sb1}\n");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto p = issued_at(*machine, 6 * 8).at(0) + lds_delay;
        require_eq(rf_events(*machine, "RF write", 6), std::vector<uint64_t>{p}, "contested winner", log);
        require_eq(rf_events(*machine, "RF write", 15), std::vector<uint64_t>{p + 1}, "fixed write keeps booked cycle", log);
        require_eq(rf_events(*machine, "RF write", 7), std::vector<uint64_t>{p + 2}, "late write after fixed collision", log);
        require_eq(issued_at(*machine, 9 * 8), std::vector<uint64_t>{p + 1}, "issue after losing offer", log);
        require_eq(issued_at(*machine, 10 * 8), std::vector<uint64_t>{p + 2}, "issue after collision with cleared owed", log);
        require_eq(machine->trace().summary().rf_simt_inhibited, 0u, "losing offer settled owed without inhibit");
        require_lanes(*machine, 7, 88u, "acc.ld data");
        require_lanes(*machine, 15, 11u, "fixed write data");
    }
    {
        const auto profile = rf_depth_profile(2, 1, 3);
        nanosm::Instruction mov;
        mov.opcode = nanosm::Opcode::mov;
        const auto mov_delay = nanosm::issue_to_port(mov, profile);
        const auto lds_delay = lds_shift(profile) + 2;
        auto inhibited = debug_machine(profile,
            "lds.uni r6, [ur1] {pred=PT, stall=" + std::to_string(lds_delay - mov_delay) + ", set=sb0, wait=-}\n"
            "mov r12, 5 {pred=PT, stall=" + std::to_string(mov_delay + 1) + ", set=-, wait=-}\n"
            "mov r14, 6\n"
            "halt {pred=PT, stall=0, set=-, wait=sb0}\n");
        const auto landed = watch_registers(*inhibited, {6, 12});
        const auto log = " | issues" + issue_log(*inhibited);
        const auto p = issued_at(*inhibited, 0).at(0) + lds_delay;
        require_eq(rf_events(*inhibited, "RF write", 12), std::vector<uint64_t>{p}, "shallow fixed write port", log);
        require_eq(rf_events(*inhibited, "RF write", 6), std::vector<uint64_t>{p + 1}, "shallow late write port", log);
        require_eq(landed.at(12), std::vector<uint64_t>{p + 1}, "shallow fixed write landing", log);
        require_eq(landed.at(6), std::vector<uint64_t>{p + 2}, "shallow late write landing", log);
        require_eq(refusals(*inhibited, 0, "RF write inhibited"), Slices{{p + 1, 1}}, "fixed booking inhibited after denial", log);

        auto late_drain = debug_machine(profile, "lds.uni r6, [ur1] {pred=PT, stall=0, set=sb0, wait=-}\nhalt\n");
        const auto late_landed = watch_registers(*late_drain, {6});
        const auto late_p = rf_events(*late_drain, "RF write", 6).at(0);
        require_eq(late_landed.at(6), std::vector<uint64_t>{late_p + 1}, "shallow late drain landing");
        require_eq(late_drain->depbar_value(0, 0), 0u, "shallow late cleared depbar");
        require_lanes(*late_drain, 6, 0x100u, "shallow late drained data");

        auto fixed_drain = debug_machine(profile, "mov r4, 42\nhalt\n");
        const auto fixed_landed = watch_registers(*fixed_drain, {4});
        const auto fixed_p = rf_events(*fixed_drain, "RF write", 4).at(0);
        require_eq(fixed_landed.at(4), std::vector<uint64_t>{fixed_p + 1}, "shallow fixed drain landing");
        require_lanes(*fixed_drain, 4, 42u, "shallow fixed drained data");
    }
}

// A one-cycle fixed collision skips the read bubble when the bank opens the next cycle, so a
// following three-source op fits with no refusal. A sustained collision inserts one bubble and
// serves the async reader in that cycle.
TEST(Rf, read_bubble_filter_skips_free_next_cycle) {
    const auto& profile = canonical_profile();
    const auto d = nanosm::issue_to_dispatch(profile);
    const std::string setup =
        "umov ur2, 0\n"
        "sread r0, LANE_ID\n"
        "mov r24, 5\n" +
        float_reg(10, 2.0f) + float_reg(12, 3.0f) + float_reg(14, 4.0f) +
        "nop {pred=PT, stall=16, set=-, wait=-}\n";
    {
        auto machine = debug_machine(profile, setup +
            "acc.st [ur2, 64], r0 {pred=PT, stall=" + std::to_string(d + 1) + ", set=sb0, wait=-}\n"
            "addi r1, r24, 1 {pred=PT, stall=3, set=-, wait=-}\n"
            "fma r11, r10, r12, r14\n"
            "acc.ld r16, [ur2, 64] {pred=PT, stall=0, set=sb1, wait=sb0}\n"
            "halt {pred=PT, stall=0, set=-, wait=sb1}\n");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto t = issued_at(*machine, 10 * 8).at(0) + d + 2;
        require_eq(rf_events(*machine, "RF read", 0), std::vector<uint64_t>{t + 1},
            "async reader served when bank opens", log);
        require_eq(issued_at(*machine, 12 * 8), std::vector<uint64_t>{t + 2},
            "three-source op spans would-be bubble cycle", log);
        require_eq(machine->trace().summary().rf_read_bubbles, 0u, "suppressed bubble count", log);
        require_eq(machine->trace().summary().rf_window_refusals, 0u, "window refusals without bubble", log);
        require_lanes(*machine, 1, 6u, "single collision addi data");
        require_lanes(*machine, 11, nanosm::float_bits(10.0f), "three-source fma data");
        require_lanes(*machine, 16, [](uint32_t lane) { return lane; }, "filtered acc.st round trip");
        check_read_capacity(*machine, profile);
    }
    {
        const uint32_t stream = profile.rf_read_window_cycles + 4;
        std::string addis;
        for (uint32_t i = 0; i < stream; ++i) addis += "addi r1, r24, " + std::to_string(i + 1) + "\n";
        auto machine = debug_machine(profile, setup +
            "acc.st [ur2, 64], r0 {pred=PT, stall=" + std::to_string(d + 1) + ", set=sb0, wait=-}\n" +
            addis +
            "acc.ld r16, [ur2, 64] {pred=PT, stall=0, set=sb1, wait=sb0}\n"
            "halt {pred=PT, stall=0, set=-, wait=sb1}\n");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto t = issued_at(*machine, 10 * 8).at(0) + d + 2;
        const auto bubble = t + profile.rf_read_window_cycles + 2;
        require_eq(rf_events(*machine, "RF read", 0), std::vector<uint64_t>{bubble},
            "async reader served in bubble cycle", log);
        require_eq(machine->trace().summary().rf_read_bubbles, 1u, "sustained collision bubble count", log);
        require_lanes(*machine, 1, 5u + stream, "sustained collision last addi data");
        require_lanes(*machine, 16, [](uint32_t lane) { return lane; }, "sustained acc.st round trip");
        check_read_capacity(*machine, profile);
    }
}

// Staged late RF read contract: single-word streaming via 1-beat lookahead without pair reads,
// coalesced src0 == src1 in one beat, and WAR plus read-depbar held until the actual RF sample.
TEST(Rf, late_read_stage_lookahead_and_no_pair) {
    const auto& profile = canonical_profile();
    {
        auto machine = debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            mov r5, 42
            sts [r0], r5 {pred=PT, stall=0, set=sb0, wait=-}
            nop {pred=PT, stall=12, set=-, wait=sb0}
            sts [r0 + 64], r0 {pred=PT, stall=0, set=sb1, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb1}
        )");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto s_pair = issued_at(*machine, 3 * 8).at(0);
        const auto s_same = issued_at(*machine, 5 * 8).at(0);
        const auto r0_reads = rf_events(*machine, "RF read", 0);
        const auto r5_reads = rf_events(*machine, "RF read", 5);
        require(std::count(r0_reads.begin(), r0_reads.end(), s_pair + 3) == 1 &&
                std::count(r5_reads.begin(), r5_reads.end(), s_pair + 4) == 1,
            "cross-bank sts did not stream address then data on consecutive beats" + log);
        require_eq(std::count(r0_reads.begin(), r0_reads.end(), s_same + 3), 1,
            "coalesced sts did not sample once", log);
        require_eq(grant_cycles(*machine, "A-write", "simt"),
            std::vector<uint64_t>{s_pair + issue_to_shmem_grant(profile, true) + 1,
                s_same + issue_to_shmem_grant(profile, true)},
            "sts A-write grants for distinct vs coalesced sources", log);
        require_lanes(shmem_lanes(*machine, 0), 42u, "distinct sts data");
        require_lanes(shmem_lanes(*machine, 64), [](uint32_t lane) { return 4 * lane; }, "coalesced sts data");
    }
    {
        auto machine = gmem_debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            mov r5, 77
            stg [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto i = issued_at(*machine, 3 * 8).at(0);
        const auto r0_reads = rf_events(*machine, "RF read", 0);
        const auto r5_reads = rf_events(*machine, "RF read", 5);
        require(std::count(r0_reads.begin(), r0_reads.end(), i + 3) == 1 &&
                std::count(r5_reads.begin(), r5_reads.end(), i + 4) == 1,
            "cross-bank stg did not stream address then data on consecutive beats" + log);
        require_lanes(gmem_lanes(*machine, 256), 77u, "cross-bank stg data");
    }
    {
        std::string body = "umov ur2, 0\nsread r0, LANE_ID\n";
        for (uint32_t j = 1; j < 8; ++j) body += "addi r" + std::to_string(j) + ", r0, " + std::to_string(10 * j) + "\n";
        body += "nop {pred=PT, stall=12, set=-, wait=-}\n"
                "acc.st.v8 [ur2, 64], r0 {pred=PT, stall=0, set=sb0, wait=-}\n"
                "acc.ld.v8 r16, [ur2, 64] {pred=PT, stall=0, set=sb1, wait=sb0}\n"
                "halt {pred=PT, stall=0, set=-, wait=sb1}\n";
        auto machine = debug_machine(profile, body);
        machine->run();
        const auto log = " | issues" + issue_log(*machine);
        const auto base = issued_at(*machine, 10 * 8).at(0) + nanosm::issue_to_dispatch(profile) + 2;
        for (uint32_t j = 0; j < 8; ++j) {
            require_eq(last_rf_read(*machine, static_cast<uint8_t>(j)), base + j,
                "acc.st.v8 beat did not stream one beat per cycle", log);
            require_lanes(*machine, 16 + j, [j](uint32_t lane) { return lane + 10 * j; }, "acc.st.v8 round trip");
        }
    }
    {
        auto depbar_test = debug_machine(profile,
            "sread r0, LANE_ID\n"
            "shli r0, r0, 2\n"
            "mov r24, 5\n"
            "nop {pred=PT, stall=12, set=-, wait=-}\n"
            "lds r6, [r0] {pred=PT, stall=2, set=sb0, read=sb1, wait=-}\n"
            "addi r1, r24, 1\n"
            "addi r1, r24, 2\n"
            "addi r1, r24, 3\n"
            "addi r1, r24, 4\n"
            "addi r1, r24, 5\n"
            "mov r0, 99 {pred=PT, stall=0, set=-, wait=sb1}\n"
            "halt {pred=PT, stall=0, set=-, wait=sb0}\n");
        depbar_test->run();
        const auto log = " | issues" + issue_log(*depbar_test);
        const auto lds_i = issued_at(*depbar_test, 4 * 8).at(0);
        const auto bubble = lds_i + 3 + profile.rf_read_window_cycles + 2;
        require_eq(last_rf_read(*depbar_test, 0), bubble, "held lds address sample", log);
        require_eq(issued_at(*depbar_test, 10 * 8), std::vector<uint64_t>{bubble + 1 + nanosm::depbar_zero_to_issue},
            "writer waited for sample rather than staging", log);
        require_lanes(*depbar_test, 6, [](uint32_t lane) { return 0x100 + lane; }, "held lds data");
        require_lanes(*depbar_test, 0, 99u, "overwritten address register");
#if NANOSM_SANITIZER
        const auto d = nanosm::issue_to_dispatch(profile);
        auto war_test = debug_machine(profile,
            "umov ur2, 0\n"
            "sread r0, LANE_ID\n"
            "mov r24, 5\n"
            "nop {pred=PT, stall=12, set=-, wait=-}\n"
            "acc.st [ur2, 64], r0 {pred=PT, stall=" + std::to_string(d + 1) + ", set=sb0, wait=-}\n"
            "addi r1, r24, 1\n"
            "addi r1, r24, 2\n"
            "mov r0, 99\n"
            "halt {pred=PT, stall=0, set=-, wait=sb0}\n");
        expect_panic(*war_test, {"RF WAR hazard", "r0"}, "overwrite while staged late read is held on denial");
#endif
    }
}

// Plain lds and sts streams match steady-state collect throughput, and a fed stg.v8 stream under
// nonstop dual-bank FMA saturation keeps zero DRAM bus gaps between write beats.
TEST(Rf, late_read_streams_and_fed_stg_v8_under_fma) {
    const auto& profile = canonical_profile();
    {
        auto machine = debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            nop {pred=PT, stall=12, set=-, wait=-}
            lds r2, [r0] {pred=PT, stall=0, set=sb0, wait=-}
            lds r4, [r0 + 64] {pred=PT, stall=0, set=sb0, wait=-}
            lds r6, [r0 + 128] {pred=PT, stall=0, set=sb0, wait=-}
            lds r8, [r0 + 192] {pred=PT, stall=0, set=sb0, wait=-}
            lds r10, [r0 + 256] {pred=PT, stall=0, set=sb0, wait=-}
            lds r12, [r0 + 320] {pred=PT, stall=0, set=sb0, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        machine->run();
        const auto grants = grant_cycles(*machine, "A-read", "simt");
        require_eq(grants.size(), std::size_t{6}, "lds stream grant count");
        for (std::size_t k = 1; k < grants.size(); ++k) {
            require_eq(grants[k] - grants[k - 1], uint64_t{profile.rf_read_latency_cycles + 2},
                "lds stream steady spacing");
        }
    }
    {
        auto machine = debug_machine(profile, R"(
            sread r0, LANE_ID
            shli r0, r0, 2
            mov r5, 11
            nop {pred=PT, stall=12, set=-, wait=-}
            sts [r0], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 64], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 128], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 192], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 256], r5 {pred=PT, stall=0, set=sb0, wait=-}
            sts [r0 + 320], r5 {pred=PT, stall=0, set=sb0, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )");
        machine->run();
        const auto grants = grant_cycles(*machine, "A-write", "simt");
        require_eq(grants.size(), std::size_t{6}, "sts stream grant count");
        for (std::size_t k = 1; k < grants.size(); ++k) {
            require_eq(grants[k] - grants[k - 1], uint64_t{profile.rf_read_latency_cycles + 3},
                "sts stream steady spacing");
        }
    }
    {
        auto run_fed_stg_v8 = [&](uint32_t group_lanes, const std::string& alu_pair) {
            std::string src = R"(
                .warps 4
                usread %wid, WARP_ID
                usetp.eq.u32 p0, %wid, 0
                @p0 bra.uni store_warp
                mov %a0, 1.0
                mov %a1, 2.0
                mov %b0, 3.0
                mov %b1, 4.0
                mov %c0, 5.0
                mov %c1, 6.0
                umov %cnt, 90
            fma_loop:
            )";
            for (int k = 0; k < 4; ++k) src += alu_pair;
            src += R"(
                uaddi %cnt, %cnt, -1
                usetp.ne.u32 p1, %cnt, 0
                @p1 bra.uni fma_loop
                halt
            store_warp:
                .reg %v<8>
                sread %lane, LANE_ID
                shli %addr, %lane, 5
                addi %v0, %lane, 100
                addi %v1, %lane, 200
                addi %v2, %lane, 300
                addi %v3, %lane, 400
                addi %v4, %lane, 500
                addi %v5, %lane, 600
                addi %v6, %lane, 700
                addi %v7, %lane, 800
                stg.v8 [%addr], %v0
                stg.v8 [%addr + 512], %v0
                stg.v8 [%addr + 1024], %v0
                stg.v8 [%addr + 1536], %v0
                halt
            )";
            auto run_profile = profile;
            run_profile.lsu_store_group_lanes = group_lanes;
            nanosm::validate_device_profile(run_profile);
            auto launch = launch_warps(4);
            image_bytes(launch.gmem_image, 4096);
            nanosm::Machine machine(run_profile, compile(src, run_profile), std::move(launch));
            machine.enable_edge_probe();
            machine.run();
            std::vector<uint64_t> ticks;
            for (const auto& event : machine.edge_events()) {
                if (event.edge == LsuEdge::bus_write_beat) ticks.push_back(event.dram_tick);
            }
            const std::string tag = "group_lanes=" + std::to_string(group_lanes) + ": ";
            require_eq(ticks.size(), std::size_t{256}, tag + "stg.v8 write beat count");
            for (std::size_t k = 1; k < ticks.size(); ++k) {
                require_eq(ticks[k] - ticks[k - 1], uint64_t{1},
                    tag + "steady DRAM write beat gap under RF contention");
            }
            require(machine.trace().summary().rf_read_bubbles > 0,
                tag + "expected RF read bubbles under RF contention");
            for (uint32_t s = 0; s < 4; ++s) {
                for (uint32_t j = 0; j < 8; ++j) {
                    require_lanes(gmem_lanes(machine, 512 * s + 4 * j, 32),
                        [j](uint32_t lane) { return lane + 100 * (j + 1); }, tag + "fed stg.v8 data");
                }
            }
        };
        run_fed_stg_v8(profile.lsu_store_group_lanes,
            "    fma %d0, %a0, %b1, %c0\n    fma %d1, %a1, %b0, %c1\n");
        run_fed_stg_v8(8,
            "    fadd %d0, %a0, %b1\n    fadd %d1, %a1, %b0\n");
    }
}
