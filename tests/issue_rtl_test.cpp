// Issue port trace dumps for lockstep replay against rtl/issue.sv.
#include "test_support.hpp"

#include <cstdlib>

namespace {

using namespace nanosm_test;

// Runs `machine` with its issue port dump enabled, checks row shape, and writes
// `<name>.trace` when NANOSM_ISSUE_DUMP_DIR is set (used by rtl/check_issue.py).
void run_and_dump(nanosm::Machine& machine, const std::string& name) {
    std::ostringstream dump;
    machine.set_issue_port_dump(&dump);
    machine.run();
    const std::string text = dump.str();
    std::istringstream lines(text);
    std::string line;
    uint64_t rows = 0;
    while (std::getline(lines, line)) {
        std::istringstream cols(line);
        std::string token;
        std::size_t count = 0;
        while (cols >> token) ++count;
        require_eq(count, std::size_t{45}, name + ": port dump field count");
        ++rows;
    }
    require_eq(rows, machine.cycle(), name + ": port dump row count");
    if (const char* dir = std::getenv("NANOSM_ISSUE_DUMP_DIR"); dir != nullptr && *dir != '\0') {
        const auto path = std::filesystem::path(dir) / (name + ".trace");
        std::ofstream out(path);
        require(static_cast<bool>(out), name + ": cannot write trace file");
        out << text;
    }
}

} // namespace

// Last winner stalls while other warps are ready: verifies greedy pick then highest-warp
// fallback order.
TEST(IssueRtl, highest_first_fallback) {
    const auto& profile = canonical_profile();
    const auto kernel = nanosm::assemble_asm(hand_asm(profile,
        "mov r0, 1 {stall=24}\n"
        "mov r1, 2 {stall=24}\n"
        "mov r2, 3 {stall=0}\n"
        "halt\n"), profile);
    auto machine = debug_machine(profile, kernel, 4);
    run_and_dump(*machine, "highest_first");
    const auto issues = issue_records(*machine);
    require(issues.size() >= 4, "expected an issue from each warp");
    require_eq(issues[0].warp, uint32_t{0}, "initial warp issues first");
    require_eq(issues[1].warp, uint32_t{3}, "highest-numbered ready warp follows");
    require_eq(issues[2].warp, uint32_t{2}, "next highest ready warp follows");
    require_eq(issues[3].warp, uint32_t{1}, "lowest remaining ready warp follows");
}

// Depbar raise and one-cycle-late clear alongside shared-memory ordering and fence.sh.
TEST(IssueRtl, depbar_late_clear) {
    const auto& profile = canonical_profile();
    const auto kernel = nanosm::assemble_asm(hand_asm(profile,
        "sread r0, LANE_ID {stall=8}\n"
        "shli r0, r0, 2 {stall=8}\n"
        "usread ur0, WARP_ID {stall=6}\n"
        "ushli ur0, ur0, 7 {stall=6}\n"
        "ur2r r4, ur0 {stall=8}\n"
        "add r0, r0, r4 {stall=8}\n"
        "mov r1, 7 {stall=8}\n"
        "sts [r0], r1 {set=sb0, read=sb1}\n"
        "lds r2, [r0] {stall=2, set=sb2, read=sb3}\n"
        "add r3, r2, r1 {stall=8, wait=sb0|sb1|sb2|sb3}\n"
        "fence.sh\n"
        "sts [r0 + 64], r3 {stall=2, set=sb0, wait=sb0}\n"
        "nop {wait=sb0}\n"
        "halt\n"), profile);
    auto launch = launch_warps(2);
    image_bytes(launch.test_shmem, 512);
    nanosm::Machine machine(profile, kernel, std::move(launch));
    run_and_dump(machine, "depbar_late");
    const auto& summary = machine.trace().summary();
    require(summary.warp_cycles[static_cast<std::size_t>(nanosm::WarpState::depbar)] > 0,
        "expected depbar wait cycles");
    require(summary.shmem_order_waits > 0, "expected shmem order wait cycles");
}

// Same-bank reads fill the read window so a follow-up op is refused while another warp
// issues on the other bank; async reads also inject read-window bubbles.
TEST(IssueRtl, rf_window_refusal) {
    const auto& profile = canonical_profile();
    const auto kernel = nanosm::assemble_asm(hand_asm(profile,
        "usread ur0, WARP_ID {stall=6}\n"
        "usetp.eq.u32 p0, ur0, 0 {stall=3}\n"
        "sread r0, LANE_ID {stall=8}\n"
        "shli r0, r0, 2 {stall=0}\n"
        "mov r1, 1 {stall=0}\n"
        "mov r2, 2 {stall=0}\n"
        "mov r3, 3 {stall=0}\n"
        "mov r4, 4 {stall=8}\n"
        "bra.uni warp0 {pred=p0}\n"
        "add r5, r1, r3 {stall=0}\n"
        "add r7, r1, r3 {stall=0}\n"
        "lds r9, [r0] {set=sb0}\n"
        "add r11, r1, r3 {stall=0}\n"
        "add r13, r1, r3 {stall=0}\n"
        "nop {wait=sb0}\n"
        "halt\n"
        "warp0: fma r6, r0, r2, r4 {stall=0}\n"
        "add r8, r0, r2 {stall=0}\n"
        "add r10, r0, r2 {stall=0}\n"
        "fma r12, r0, r2, r4 {stall=0}\n"
        "add r14, r0, r2 {stall=0}\n"
        "halt\n"), profile);
    auto launch = launch_warps(2);
    image_bytes(launch.test_shmem, 256);
    nanosm::Machine machine(profile, kernel, std::move(launch));
    run_and_dump(machine, "rf_window_refusal");
    require(machine.trace().summary().rf_window_refusals > 0, "expected RF read-window refusal");
}

// Branches, divergence, mbar sleep/wake/probe, SFU occupancy, write calendar, write inhibit,
// URF multi-round hold, MMA, accumulator transfers and LSU credits in one tiny run.
TEST(IssueRtl, control_mbar_and_engines) {
    const auto& profile = canonical_profile();
    const auto kernel = compile(R"(
.reg %r<16>
.ureg %ur<8>
.warps 4
    usread %ur0, WARP_ID
    umov %ur1, 0
    umov %ur2, 64
    umov %ur3, 128
    umov %ur4, 0
    sread %r0, LANE_ID
    shli %r1, %r0, 2
    mov %r2, 0x3f800000
    usetp.eq.u32 p0, %ur0, 0
    @p0 bra.uni w0
    usetp.eq.u32 p1, %ur0, 1
    @p1 bra.uni w1
    usetp.eq.u32 p2, %ur0, 2
    @p2 bra.uni w2
    // Warp 3: divergent branch, SFU occupancy + FPU/ALU write calendar, LSU load/store.
    setp.lt.u32 p3, %r0, 8
    @p3 bra low_lanes
    add %r3, %r0, 1
    bra join_div
low_lanes:
    add %r3, %r0, 2
join_div:
    ex2 %r4, %r2
    ex2 %r5, %r2
    fadd %r6, %r2, %r2
    add %r8, %r0, %r3
    stg [%r1], %r8
    ldg %r9, [%r1]
    halt
w0:
    // Warp 0: sleep on mbar at 0, then probe with test_wait.
    mbar.try_wait p4, [%ur1], 0
    mbar.test_wait p4, [%ur1], 0
    halt
w1:
    // Warp 1: contend bank-0 writes with lds to trigger write inhibit, then wake warp 0.
    lds %r10, [%r1 + 256]
    mov %r12, 1
    mov %r14, 2
    mov %r12, 3
    mov %r14, 4
    mov %r12, 5
    mov %r14, 6
    mov %r12, 7
    mov %r14, 8
    mov %r12, 9
    mov %r14, 10
    mov %r12, 11
    mov %r14, 12
    mov %r12, 13
    mov %r14, 14
    add %r10, %r10, %r12
    mbar.arrive [%ur1]
    halt
w2:
    // Warp 2: multi-round URF (mma.async), mma.commit, acc.ld and acc.st.
    umov %ur5, 1024
    umov %ur6, 2048
    umov %ur7, 0
    mma.async.init.m32n64k8 [%ur7], [%ur5, 16], [%ur6, 16]
    uadd %ur4, %ur4, %ur0
    mma.commit [%ur2]
    mbar.try_wait p5, [%ur2], 0
    acc.ld %r11, [%ur7, 64]
    acc.st [%ur7, 64], %r11
    halt
)", profile);
    auto launch = launch_warps(4);
    auto& shmem = image_bytes(launch.test_shmem, 4096);
    write_mbar(shmem, 0, mbar_state(1, 1));
    write_mbar(shmem, 64, mbar_state(1, 1));
    launch.mbars = {0, 64};
    image_bytes(launch.gmem_image, 256);
    nanosm::Machine machine(profile, kernel, std::move(launch));
    run_and_dump(machine, "control_mbar_engines");
    const auto& summary = machine.trace().summary();
    require(summary.mbar_sleeps > 0 && summary.mbar_wakes > 0, "expected mbar sleep and wake");
    require(summary.sfu_unit_stalls > 0, "expected SFU occupancy stall");
    require(summary.urf_read_ports_held > 0, "expected URF read-ports-held stall");
    require(summary.rf_simt_inhibited > 0, "expected RF write inhibit");
    require(summary.mma_commands > 0 && summary.tmem_load_beats > 0 && summary.tmem_store_beats > 0,
        "expected MMA and accumulator transfers");
    require(summary.gmem_commands > 0, "expected LSU commands");
}

// Launch copy plus TMA load and TMA store (dual tma_queue + tma_store_record credits).
TEST(IssueRtl, tma_launch_and_store) {
    const auto& profile = canonical_profile();
    const auto kernel = compile(R"(
.param desc d_in
.param desc d_out
.mbar done, expect 1
.shmem buf, bytes=64, align=64
.ureg %ur<6>
.warps 2
    usread %ur0, WARP_ID
    usetp.eq.u32 p0, %ur0, 0
    @!p0 bra.uni peer
    umov %ur1, buf
    umov %ur2, done
    umov %ur3, 0
    mbar.arrive.expect_tx [%ur2], 64
    tma.load.1d [%ur1], [d_in, %ur3], [%ur2]
wload:
    mbar.try_wait p1, [%ur2], 0
    @!p1 bra.uni wload
    mbar.arrive.expect_tx [%ur2], 64
    tma.store.1d [d_out, %ur3], [%ur1], [%ur2]
wstore:
    mbar.try_wait p1, [%ur2], 1
    @!p1 bra.uni wstore
    halt
peer:
    umov %ur4, 1
    uadd %ur5, %ur4, %ur0
    halt
)", profile);
    auto launch = launch_warps(2);
    auto& gmem = image_bytes(launch.gmem_image, 512);
    for (uint32_t i = 0; i < 16; ++i) write_u32(gmem, 4 * i, i + 1);
    const auto d_in = nanosm::encode_tma_descriptor(plain_tma_1d(16, 0));
    const auto d_out = nanosm::encode_tma_descriptor(plain_tma_1d(16, 128));
    launch.args = {
        {"d_in", std::vector<uint8_t>(d_in.begin(), d_in.end())},
        {"d_out", std::vector<uint8_t>(d_out.begin(), d_out.end())},
    };
    nanosm::Machine machine(profile, kernel, std::move(launch));
    run_and_dump(machine, "tma_launch_store");
    const auto& summary = machine.trace().summary();
    require(summary.launch_block_bytes > 0, "expected launch copy");
    require(summary.tma_commands >= 2, "expected TMA load and store");
    for (uint32_t i = 0; i < 16; ++i) require_eq(machine.read_gmem_u32(128 + 4 * i), i + 1, "tma store data");
}

// Bubble filter lockstep: a one-cycle collision suppresses the bubble so a following
// three-source op fits with no refusal, while a sustained collision inserts a bubble.
TEST(IssueRtl, rf_read_bubble_filter) {
    const auto& profile = canonical_profile();
    const auto d = nanosm::issue_to_dispatch(profile);
    const std::string body =
        "umov ur2, 0\n"
        "sread r0, LANE_ID\n"
        "mov r24, 5\n"
        "mov r10, 0x400\n"
        "shli r10, r10, 20\n"
        "mov r12, 0x404\n"
        "shli r12, r12, 20\n"
        "mov r14, 0x408\n"
        "shli r14, r14, 20\n"
        "nop {pred=PT, stall=16, set=-, wait=-}\n"
        "acc.st [ur2, 64], r0 {pred=PT, stall=" + std::to_string(d + 1) + ", set=sb0, wait=-}\n"
        "addi r1, r24, 1 {pred=PT, stall=3, set=-, wait=-}\n"
        "fma r11, r10, r12, r14\n"
        "nop {pred=PT, stall=4, set=-, wait=sb0}\n"
        "acc.st [ur2, 64], r0 {pred=PT, stall=" + std::to_string(d + 1) + ", set=sb1, wait=-}\n"
        "addi r1, r24, 1\n"
        "addi r1, r24, 2\n"
        "add r1, r24, r10\n"
        "addi r1, r24, 3\n"
        "fma r13, r10, r12, r14\n"
        "halt {pred=PT, stall=0, set=-, wait=sb1}\n";
    auto machine = debug_machine(profile, body);
    run_and_dump(*machine, "rf_read_bubble_filter");
    const auto log = " | issues" + issue_log(*machine);
    const auto t1 = issued_at(*machine, 10 * 8).at(0) + d + 2;
    const auto t2 = issued_at(*machine, 14 * 8).at(0) + d + 2;
    const auto bubble = t2 + profile.rf_read_window_cycles + 2;
    require_eq(rf_events(*machine, "RF read", 0), std::vector<uint64_t>{t1 + 1, bubble},
        "async reads under filtered and sustained collisions", log);
    require_eq(issued_at(*machine, 12 * 8), std::vector<uint64_t>{t1 + 2},
        "three-source op after filtered collision", log);
    require_eq(issued_at(*machine, 19 * 8), std::vector<uint64_t>{bubble},
        "three-source op held by inserted bubble", log);
    require_eq(machine->trace().summary().rf_read_bubbles, 1u, "inserted bubble count", log);
    require_eq(refusals(*machine, 0, "RF read window"),
        std::vector<std::pair<uint64_t, uint64_t>>{{t2 + 3, 2}}, "window refusal only on sustained branch", log);
}
