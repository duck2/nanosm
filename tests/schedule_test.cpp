// qtxc's scheduling (src/qtxc/schedule.cpp): what a branch waits for, loads and fixed-latency
// results in flight across branches and into loops, and what an arrival, `wait` and fence.g
// wait for.
#include "test_support.hpp"

using namespace nanosm_test;

// A global load, a bra.uni, then a chain of addi on another register before the add that reads
// the load: the wait sits on the add, not on the bra.uni, so the chain runs while the load is in
// flight. Compared with the same schedule with the wait on the branch.
TEST(Schedule, astra_load_across_bra_uni) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread  %lane, LANE_ID
        shli   %addr, %lane, 2
        mov    %acc, 0
        ldg    %val, [%addr]
        bra.uni WORK
WORK:
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        addi   %acc, %acc, 1
        add    %out, %val, %acc
        sts    [%addr], %out
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto find_op = [&](nanosm::Opcode op) {
        const auto it = std::find_if(program.instructions.begin(), program.instructions.end(),
            [&](const nanosm::Instruction& inst) { return inst.opcode == op; });
        require(it != program.instructions.end(), "missing expected instruction");
        return it;
    };
    const auto ldg = find_op(nanosm::Opcode::ldg);
    const auto bra = find_op(nanosm::Opcode::bra_uni);
    const auto add = find_op(nanosm::Opcode::add);
    require(ldg->control.set_depbar < 6, "ldg did not allocate a depbar");
    require_eq(bra->control.wait_mask, uint8_t{0}, "bra.uni waited on the in-flight load");
    require_eq(add->control.wait_mask, static_cast<uint8_t>(1u << ldg->control.set_depbar),
        "consuming add did not wait on the load's depbar");

    auto launch = launch_warps(1);
    auto& gmem = image_bytes(launch.gmem_image, 64);
    for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 100 + lane);

    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
    nanosm::Machine machine(profile, kernel, launch);
    machine.run();
    require_lanes(shmem_lanes(machine, 0), [](uint32_t lane) { return 110 + lane; }, "stored sums");

    // The same schedule with the wait moved onto the bra.uni.
    auto drained = program;
    const auto ldg_idx = static_cast<std::size_t>(ldg - program.instructions.begin());
    const auto bra_idx = static_cast<std::size_t>(bra - program.instructions.begin());
    const auto add_idx = static_cast<std::size_t>(add - program.instructions.begin());
    drained.instructions[ldg_idx].control.stall =
        std::max<uint8_t>(drained.instructions[ldg_idx].control.stall, nanosm::depbar_raise_to_wait);
    drained.instructions[bra_idx].control.wait_mask =
        static_cast<uint8_t>((1u << ldg->control.set_depbar) | (1u << ldg->control.read_depbar));
    drained.instructions[add_idx].control.wait_mask = 0;
    nanosm::Machine drained_machine(profile, nanosm::assemble_asm(nanosm::emit_asm(drained), profile), launch);
    drained_machine.run();
    require_lanes(shmem_lanes(drained_machine, 0), [](uint32_t lane) { return 110 + lane; }, "drained stored sums");
    require_eq(machine.cycle() + nanosm::branch_taken_interval + 10 * alu_distance(profile), drained_machine.cycle(),
        "overlapping the addi chain across bra.uni did not save the expected cycles");

#if NANOSM_SANITIZER
    {
        auto missing = program;
        missing.instructions[add_idx].control.wait_mask = 0;
        nanosm::Machine bad(profile, nanosm::assemble_asm(nanosm::emit_asm(missing), profile), launch);
        expect_panic(bad, {"RAW"}, "dropping the consumer wait after bra.uni");
    }
#endif
}

// A barrier retry loop (mbar.try_wait + @!p bra.uni) keeps a warp's load in
// flight across retries without draining on the branch.
TEST(Schedule, barrier_retry_loop_keeps_load_in_flight) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
.warps 2
.mbar GATE, expect 1
        usread %w, WARP_ID
        usetp.eq.u32 p0, %w, 0
@p0     bra.uni READER
        ; Warp 1 delays briefly so warp 0 exercises the retry branch, then arrives.
        mov    %d, 0
        addi   %d, %d, 1
        addi   %d, %d, 1
        addi   %d, %d, 1
        addi   %d, %d, 1
        umov   %g1, GATE
        mbar.arrive [%g1]
        halt
READER:
        sread  %lane, LANE_ID
        shli   %addr, %lane, 2
        ldg    %x, [%addr]
        umov   %g0, GATE
WAIT:
        mbar.try_wait p1, [%g0], 0
@!p1    bra.uni WAIT
        addi   %y, %x, 1
        stg    [%addr + 64], %y
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto ldg = std::find_if(program.instructions.begin(), program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::ldg; });
    const auto retry = std::find_if(ldg, program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::bra_uni; });
    const auto use = std::find_if(retry, program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::addi; });
    require(ldg != program.instructions.end() && retry != program.instructions.end() && use != program.instructions.end(),
        "missing expected instructions in retry-loop kernel");
    require_eq(retry->control.wait_mask, uint8_t{0}, "retry branch waited on the in-flight load");
    require((use->control.wait_mask & (1u << ldg->control.set_depbar)) != 0,
        "consumer after retry loop did not wait on the load's depbar");

    auto launch = launch_warps(2);
    auto& gmem = image_bytes(launch.gmem_image, 128);
    for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 500 + lane);
    nanosm::Machine machine(profile, nanosm::assemble_asm(nanosm::emit_asm(program), profile), std::move(launch));
    machine.run();
    require_lanes(gmem_lanes(machine, 64), [](uint32_t lane) { return 501 + lane; }, "load across barrier retry loop");
}

// A loop keeping a load in flight round its back edge, two registers in turn: the loads of one
// register before and inside the loop share one counter, the other register takes another, and
// the branch back waits for neither.
TEST(Schedule, pipelined_loop_two_registers_in_turn) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread  %lane, LANE_ID
        shli   %ptr, %lane, 2
        mov    %sum, 0
        umov   %i, 0
        ldg    %a, [%ptr]
        addi   %ptr, %ptr, 64
LOOP:
        ldg    %b, [%ptr]
        addi   %ptr, %ptr, 64
        add    %sum, %sum, %a
        ldg    %a, [%ptr]
        addi   %ptr, %ptr, 64
        add    %sum, %sum, %b
        uaddi  %i, %i, 1
        usetp.lt.u32 p0, %i, 3
@p0     bra.uni LOOP
        ldg    %b, [%ptr]
        add    %sum, %sum, %a
        add    %sum, %sum, %b
        shli   %out, %lane, 2
        stg    [%out + 512], %sum
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    std::vector<std::size_t> loads, adds;
    std::size_t back_edge = program.instructions.size();
    for (std::size_t i = 0; i < program.instructions.size(); ++i) {
        const auto op = program.instructions[i].opcode;
        if (op == nanosm::Opcode::ldg) loads.push_back(i);
        if (op == nanosm::Opcode::add) adds.push_back(i);
        if (op == nanosm::Opcode::bra_uni) back_edge = i;
    }
    require(loads.size() == 4 && adds.size() == 4 && back_edge < program.instructions.size(),
        "unexpected instruction layout in two-register pipelined loop");
    const auto bar_a_pro = program.instructions[loads[0]].control.set_depbar;
    const auto bar_b_loop = program.instructions[loads[1]].control.set_depbar;
    const auto bar_a_loop = program.instructions[loads[2]].control.set_depbar;
    require_eq(bar_a_loop, bar_a_pro, "loop load of %a did not reuse prologue %a counter");
    require(bar_b_loop != bar_a_pro, "in-flight %b load collided with %a counter");
    require_eq(program.instructions[back_edge].control.wait_mask, uint8_t{0},
        "back-edge branch drained the in-flight load");
    require_eq(program.instructions[adds[0]].control.wait_mask, static_cast<uint8_t>(1u << bar_a_pro),
        "consumer of %a waited on more than %a's counter");
    require_eq(program.instructions[adds[1]].control.wait_mask, static_cast<uint8_t>(1u << bar_b_loop),
        "consumer of %b waited on more than %b's counter");

    auto launch = launch_warps(1);
    auto& gmem = image_bytes(launch.gmem_image, 1024);
    for (uint32_t step = 0; step < 8; ++step) {
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 64 * step + 4 * lane, (step + 1) * 10 + lane);
    }
    nanosm::Machine pipelined(profile, nanosm::assemble_asm(nanosm::emit_asm(program), profile), launch);
    pipelined.run();
    require_lanes(gmem_lanes(pipelined, 512), [](uint32_t lane) { return 360 + 8 * lane; }, "pipelined loop sums");

    // For comparison, the branch back made to wait for %a's load.
    auto drained = program;
    drained.instructions[back_edge].control.wait_mask |= static_cast<uint8_t>(1u << bar_a_loop);
    nanosm::Machine drained_machine(profile, nanosm::assemble_asm(nanosm::emit_asm(drained), profile), launch);
    drained_machine.run();
    require_lanes(gmem_lanes(drained_machine, 512), [](uint32_t lane) { return 360 + 8 * lane; }, "drained loop sums");
    require(pipelined.cycle() < drained_machine.cycle(),
        "pipelined loop did not beat drained back-edge baseline: " +
            std::to_string(pipelined.cycle()) + " vs " + std::to_string(drained_machine.cycle()));
}

// An ex2 before a loop, read by the loop's second instruction: its stall sits before the loop
// and none inside, when the loop is entered at its head and when it is entered by a jump to its
// test. Also an ex2 read right after a one-trip loop.
TEST(Schedule, pre_loop_ex2_paid_outside_loop) {
    const auto& profile = canonical_profile();
    const auto find_op = [](const nanosm::AssemblyProgram& prog, nanosm::Opcode op) {
        const auto it = std::find_if(prog.instructions.begin(), prog.instructions.end(),
            [&](const nanosm::Instruction& inst) { return inst.opcode == op; });
        require(it != prog.instructions.end(), "missing expected instruction");
        return it;
    };

    // Entered at its head: the loop's first instruction is independent, its second reads %scale.
    {
        const std::string source = R"(
            mov    %in, 1.0
            mov    %acc, 1.0
            umov   %i, 0
            ex2    %scale, %in
        LOOP:
            mov    %pad, 0
            fmul   %acc, %acc, %scale
            uaddi  %i, %i, 1
            usetp.lt.u32 p0, %i, 4
        @p0 bra.uni LOOP
            halt
        )";
        const auto program = nanosm::compile_qtx(source, profile);
        const auto ex2 = find_op(program, nanosm::Opcode::ex2);
        const auto loop_first = ex2 + 1;
        require(loop_first < program.instructions.end() && loop_first->opcode == nanosm::Opcode::mov,
            "mov does not immediately follow ex2");
        const auto ex2_dist = nanosm::issue_to_visible(*ex2, profile) - nanosm::issue_register_stages;
        require_eq(ex2->control.stall, static_cast<uint8_t>(ex2_dist - 1),
            "ex2 before the loop did not carry its exact entry stall");
        require_eq(loop_first->control.stall, uint8_t{0}, "loop's first instruction stalled for pre-loop ex2");

        const auto kernel = compile(source, profile);
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "acc"), nanosm::float_bits(16.0f),
            "fall-through pre-loop ex2 result");
    }

    // Entered by a jump to its test, as kernels/diverge.qtx is: the entering bra.uni has the stall.
    {
        const std::string source = R"(
            mov    %in, 1.0
            mov    %acc, 1.0
            umov   %i, 0
            ex2    %scale, %in
            bra.uni TEST
        BODY:
            fmul   %acc, %acc, %scale
        TEST:
            mov    %pad, 0
            fadd   %chk, %scale, %scale
            uaddi  %i, %i, 1
            usetp.le.u32 p0, %i, 4
        @p0 bra.uni BODY
            fadd   %acc, %acc, %chk
            halt
        )";
        const auto program = nanosm::compile_qtx(source, profile);
        const auto ex2 = find_op(program, nanosm::Opcode::ex2);
        const auto jump_in = ex2 + 1;
        const auto test_first = find_op(program, nanosm::Opcode::mov);
        require(jump_in < program.instructions.end() && jump_in->opcode == nanosm::Opcode::bra_uni,
            "bra.uni does not immediately follow ex2");
        const auto ex2_dist = nanosm::issue_to_visible(*ex2, profile) - nanosm::issue_register_stages;
        require_eq(jump_in->control.stall, static_cast<uint8_t>(ex2_dist - 2),
            "bra.uni entering the loop did not carry the exact pre-loop ex2 stall");
        require_eq(test_first->control.stall, uint8_t{0},
            "loop test instruction carried pre-loop ex2 stall");

        const auto kernel = compile(source, profile);
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "acc"), nanosm::float_bits(20.0f),
            "jump-into-loop pre-loop ex2 result");
    }

    // An ex2 the one-trip loop does not read, read right after the loop.
    {
        const std::string source = R"(
            mov    %in, 1.0
            mov    %acc, 3.0
            ex2    %scale, %in
            umov   %i, 0
        LOOP:
            uaddi  %i, %i, 1
            usetp.lt.u32 p0, %i, 1
        @p0 bra.uni LOOP
            fmul   %out, %acc, %scale
            halt
        )";
        const auto program = nanosm::compile_qtx(source, profile);
        const auto ex2 = find_op(program, nanosm::Opcode::ex2);
        const auto pre_loop = ex2 + 1;
        require(pre_loop < program.instructions.end() && pre_loop->opcode == nanosm::Opcode::umovi &&
                pre_loop->control.stall > 4,
            "pre-loop instruction did not cover post-loop consumer of ex2");
        const auto kernel = compile(source, profile);
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "out"), nanosm::float_bits(6.0f),
            "post-loop consumer of pre-loop ex2");
    }
}

// Forced register reuse on a small register file: a register rewritten across bra.uni while
// (a) a load to it is in flight, and (b) a store reading it is in flight. Right answers and no
// sanitizer PANIC.
TEST(Schedule, forced_register_reuse_across_bra_uni) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 3;

    // (a) Load destination reused across bra.uni while load is in flight.
    {
        const std::string source = R"(
            .warps 1
            sread  %lane, LANE_ID
            shli   %addr, %lane, 2
            mov    %a, 10
            mov    %b, 20
            mov    %c, 30
            mov    %d, 40
            ldg    %tmp, [%addr]
            bra.uni NEXT
        NEXT:
            mov    %fresh, 77
            add    %s0, %a, %b
            add    %s1, %c, %d
            add    %sum, %s0, %s1
            add    %sum, %sum, %fresh
            halt
        )";
        const auto program = nanosm::compile_qtx(source, small);
        require(program.register_count <= 6, "small profile did not force register reuse (load)");
        const auto tmp_reg = number_of(program.register_names, "tmp");
        const auto fresh_reg = number_of(program.register_names, "fresh");
        require_eq(fresh_reg, tmp_reg, "expected %fresh to reuse %tmp's physical register");
        const auto ldg = std::find_if(program.instructions.begin(), program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::ldg; });
        const auto bra = std::find_if(ldg, program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::bra_uni; });
        const auto fresh_write = std::find_if(bra, program.instructions.end(),
            [&](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::mov && inst.dst == fresh_reg; });
        require(ldg != program.instructions.end() && bra != program.instructions.end() &&
                fresh_write != program.instructions.end(), "missing instructions in load-reuse test");
        require_eq(bra->control.wait_mask, uint8_t{0}, "bra.uni drained in-flight load");
        require((fresh_write->control.wait_mask & (1u << ldg->control.set_depbar)) != 0,
            "overwrite of reused load destination did not wait for the load's depbar");

        auto launch = launch_warps(1);
        auto& gmem = image_bytes(launch.gmem_image, 64);
        for (uint32_t lane = 0; lane < 16; ++lane) write_u32(gmem, 4 * lane, 999 + lane);
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), small);
        nanosm::Machine machine(small, kernel, std::move(launch));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "sum"), 177u, "sum after reused load destination");
    }

    // (b) Store source reused across bra.uni while store is in flight.
    {
        const std::string source = R"(
            .warps 1
            sread  %lane, LANE_ID
            shli   %addr, %lane, 2
            mov    %a, 1
            mov    %b, 2
            mov    %c, 3
            mov    %d, 4
            mov    %val, 55
            stg    [%addr], %val
            bra.uni NEXT
        NEXT:
            mov    %fresh, 99
            add    %s0, %a, %b
            add    %s1, %c, %d
            add    %sum, %s0, %s1
            add    %sum, %sum, %fresh
            halt
        )";
        const auto program = nanosm::compile_qtx(source, small);
        require(program.register_count <= 6, "small profile did not force register reuse (store)");
        const auto addr_reg = number_of(program.register_names, "addr");
        const auto val_reg = number_of(program.register_names, "val");
        const auto fresh_reg = number_of(program.register_names, "fresh");
        require(fresh_reg == val_reg || fresh_reg == addr_reg,
            "expected %fresh to reuse a physical register read by stg");
        const auto stg = std::find_if(program.instructions.begin(), program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::stg; });
        const auto bra = std::find_if(stg, program.instructions.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::bra_uni; });
        const auto fresh_write = std::find_if(bra, program.instructions.end(),
            [&](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::mov && inst.dst == fresh_reg; });
        require(stg != program.instructions.end() && bra != program.instructions.end() &&
                fresh_write != program.instructions.end(), "missing instructions in store-reuse test");
        require_eq(bra->control.wait_mask, uint8_t{0}, "bra.uni drained in-flight store");
        require_eq(fresh_write->control.wait_mask, static_cast<uint8_t>(1u << stg->control.read_depbar),
            "overwrite of reused store source did not wait on the store's read depbar alone");

        auto launch = launch_warps(1);
        (void)image_bytes(launch.gmem_image, 64);
        const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), small);
        nanosm::Machine machine(small, kernel, std::move(launch));
        machine.run();
        require_lanes(gmem_lanes(machine, 0), 55u, "stored old value before overwrite");
        require_lanes(machine, number_of(kernel.register_names, "sum"), 109u, "sum after reused store source");
    }
}

// A conditional bra.uni to the next instruction: taken or not, the same instruction follows,
// sooner when not taken, and the branch's stall counts the shorter way. Both outcomes run clean
// under the sanitizer with exact results.
TEST(Schedule, conditional_bra_uni_to_next_instruction) {
    const auto& profile = canonical_profile();
    // %x is still on its way at the branch, so the branch's stall has to cover its reader.
    const std::string source = R"(
        .param u32 TAKE
        sread  %lane, LANE_ID
        umov   %tp, TAKE
        lds.uni %take_v, [%tp]
        r2ur   %take, %take_v
        usetp.ne.u32 p0, %take, 0
        add    %x, %lane, %lane
        mov    %t0, 1
        mov    %t1, 2
        mov    %t2, 0
    @p0 bra.uni NEXT
    NEXT:
        add    %y, %x, %x
        add    %y, %y, %t0
        add    %y, %y, %t1
        add    %y, %y, %t2
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto bra = std::find_if(program.instructions.begin(), program.instructions.end(),
        [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::bra_uni; });
    require(bra != program.instructions.end(), "missing bra.uni in fall-through target test");
    require_eq(bra->imm, 0, "NEXT is not the immediately following instruction");
    require_eq(bra->control.stall, static_cast<uint8_t>(alu_distance(profile) - 4),
        "conditional bra.uni to NEXT did not count down by branch_not_taken_interval");

    const auto kernel = nanosm::assemble_asm(nanosm::emit_asm(program), profile);
    for (const uint64_t take : {0ull, 1ull}) {
        auto launch = launch_warps(1);
        launch.args = {{"TAKE", take}};
        nanosm::Machine machine(profile, kernel, std::move(launch));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "y"),
            [](uint32_t lane) { return 4 * lane + 3; },
            "outcome TAKE=" + std::to_string(take));
    }

#if NANOSM_SANITIZER
    // With the branch's stall dropped, the taken outcome still passes and the other panics.
    auto under_stalled = program;
    const auto bra_idx = static_cast<std::size_t>(bra - program.instructions.begin());
    under_stalled.instructions[bra_idx].control.stall = 0;
    const auto bad_kernel = nanosm::assemble_asm(nanosm::emit_asm(under_stalled), profile);
    auto taken_launch = launch_warps(1);
    taken_launch.args = {{"TAKE", uint64_t{1}}};
    nanosm::Machine taken_machine(profile, bad_kernel, std::move(taken_launch));
    taken_machine.run();
    auto fall_launch = launch_warps(1);
    fall_launch.args = {{"TAKE", uint64_t{0}}};
    nanosm::Machine fall_machine(profile, bad_kernel, std::move(fall_launch));
    expect_panic(fall_machine, {"RF RAW hazard"}, "under-stalled @p0 bra.uni NEXT on not-taken outcome");
#endif
}

// An arrival publishes the warp's earlier stores to whoever the barrier wakes:
// mbar.arrive and mbar.arrive.expect_tx both wait for the store's depbar.
TEST(Schedule, both_arrivals_wait_for_the_warps_stores) {
    for (const std::string arrival : {"mbar.arrive [ur0]", "mbar.arrive.expect_tx [ur0], 0"}) {
        const auto program = qtx_program(R"(
            umov ur0, 64
            mbar.init [ur0], 1
            mov r0, 0
            mov r1, 7
            stg [r0], r1
            )" + arrival + R"(
            halt
        )", canonical_profile());
        const auto& insts = program.instructions;
        const auto store = std::find_if(insts.begin(), insts.end(),
            [](const nanosm::Instruction& inst) { return inst.opcode == nanosm::Opcode::stg; });
        require(store != insts.end() && store->control.set_depbar < 6, arrival + ": the stg sets no depbar");
        const auto& arrive = *(store + 1);
        require((arrive.control.wait_mask >> store->control.set_depbar & 1) != 0,
            arrival + " does not wait for the warp's earlier stg");
    }
}

// A warp's tma.stores share one counter of their own, not the counter of its stg. `wait` and
// `halt` wait for it. An arrival (either spelling) and a branch do not.
TEST(Schedule, tma_store_counter_class) {
    const auto& profile = canonical_profile();
    const std::string head = R"(
        umov ur4, 1024
        umov ur3, 128
        umov ur8, 0
        mov r0, 0
        mov r1, 7
        stg [r0], r1
        tma.store.1d [0, ur8], [ur4], [ur3]
        tma.store.1d [0, ur8], [ur4], [ur3]
        mbar.arrive [ur3]
        mbar.arrive.expect_tx [ur3], 0
        usetp.eq.u32 p1, ur8, 0
@p1     bra.uni NEXT
NEXT:
)";
    const auto check = [&](const std::string& tail, nanosm::Opcode waiter) {
        const auto program = qtx_program(head + tail, profile);
        const auto& insts = program.instructions;
        const auto find = [&](nanosm::Opcode opcode, std::size_t from = 0) {
            const auto at = std::find_if(insts.begin() + static_cast<std::ptrdiff_t>(from), insts.end(),
                [&](const nanosm::Instruction& inst) { return inst.opcode == opcode; });
            require(at != insts.end(), "an instruction is missing");
            return static_cast<std::size_t>(at - insts.begin());
        };
        const auto stg = find(nanosm::Opcode::stg);
        const auto first = find(nanosm::Opcode::tma_store_1d);
        const auto second = find(nanosm::Opcode::tma_store_1d, first + 1);
        const auto bar = insts[first].control.set_depbar;
        const auto bit = [&](std::size_t index) { return (insts[index].control.wait_mask >> bar & 1) != 0; };
        require(bar < 6 && insts[second].control.set_depbar == bar, "two tma.stores do not share one counter");
        require(insts[stg].control.set_depbar != bar, "a tma.store takes the stg's counter");
        require(!bit(find(nanosm::Opcode::mbar_arrive)) && !bit(find(nanosm::Opcode::mbar_arrive_expect_tx_i)),
            "an arrival waits for a tma.store");
        require((insts[find(nanosm::Opcode::mbar_arrive)].control.wait_mask >> insts[stg].control.set_depbar & 1) != 0,
            "the arrival does not wait for the stg");
        require(!bit(find(nanosm::Opcode::bra_uni)), "a branch waits for a tma.store");
        require(bit(find(waiter)), opcode_name(waiter) + " does not wait for the tma.stores");
    };
    check("wait\nhalt\n", nanosm::Opcode::nop);
    check("halt\n", nanosm::Opcode::halt);
}

// fence.g is a nop that waits for the store counter (sts / stg) and the tma.store counter live
// there, and for nothing else: not a global load's counter, nor its late-read counter. After it
// neither an arrival nor `halt` waits for the stores again, and the arrival waits for the load.
TEST(Schedule, fence_g_waits_for_the_store_counters) {
    struct Scheduled {
        nanosm::AssemblyProgram program;
        const nanosm::Instruction& at(nanosm::Opcode opcode) const {
            const auto& insts = program.instructions;
            const auto found = std::find_if(insts.begin(), insts.end(),
                [&](const nanosm::Instruction& inst) { return inst.opcode == opcode; });
            require(found != insts.end(), "no " + opcode_name(opcode));
            return *found;
        }
        uint8_t set(nanosm::Opcode opcode) const {
            require(at(opcode).control.set_depbar < 6, opcode_name(opcode) + " sets no depbar");
            return static_cast<uint8_t>(1u << at(opcode).control.set_depbar);
        }
        uint8_t wait(nanosm::Opcode opcode) const { return at(opcode).control.wait_mask; }
    };
    // `body`, then fence.g, an arrival that waits for the warp's stores, halt.
    const auto schedule = [](const std::string& body) {
        return Scheduled{qtx_program(R"(
            umov ur0, 64
            mbar.init [ur0], 1
            umov ur4, 1024
            umov ur3, 128
            umov ur8, 0
            mov r0, 0
            mov r1, 7
)" + body + R"(
            fence.g
            mbar.arrive [ur0]
            halt
)", canonical_profile())};
    };
    const auto fence_waits = [](const Scheduled& s, uint8_t want, const std::string& what) {
        require(s.at(nanosm::Opcode::nop).text == "nop", what + ": fence.g was not emitted as a nop");
        require_eq(s.wait(nanosm::Opcode::nop), want, what + ": fence.g's wait mask");
        require_eq(s.at(nanosm::Opcode::nop).control.stall, uint8_t{0}, what + ": fence.g's stall");
        require_eq(static_cast<uint8_t>(s.wait(nanosm::Opcode::mbar_arrive) & want), uint8_t{0},
            what + ": the arrival waits again for what fence.g waited for");
        require_eq(static_cast<uint8_t>(s.wait(nanosm::Opcode::halt) & want), uint8_t{0},
            what + ": halt waits again for what fence.g waited for");
    };
    using nanosm::Opcode;

    // After an stg, with a global load in flight: the store's counter only.
    {
        const auto s = schedule("ldg r2, [r0 + 64]\nstg [r0], r1\n");
        require(s.set(Opcode::ldg) != s.set(Opcode::stg) && s.at(Opcode::ldg).control.read_depbar < 6,
            "the ldg and the stg have counters of their own, and a late-read one");
        fence_waits(s, s.set(Opcode::stg), "stg with an ldg in flight");
        require((s.wait(Opcode::mbar_arrive) & s.set(Opcode::ldg)) != 0, "the arrival does not wait for the ldg");
    }
    // After a tma.store: its counter.
    {
        const auto s = schedule("tma.store.1d [0, ur8], [ur4], [ur3]\n");
        fence_waits(s, s.set(Opcode::tma_store_1d), "tma.store");
    }
    // After both: both.
    {
        const auto s = schedule("stg [r0], r1\ntma.store.1d [0, ur8], [ur4], [ur3]\n");
        require(s.set(Opcode::stg) != s.set(Opcode::tma_store_1d), "the stg and the tma.store share a counter");
        fence_waits(s, static_cast<uint8_t>(s.set(Opcode::stg) | s.set(Opcode::tma_store_1d)), "stg and tma.store");
    }
    // With no store live, on nothing: nothing in flight, or only a load.
    fence_waits(schedule(""), 0, "nothing live");
    {
        const auto s = schedule("ldg r2, [r0 + 64]\n");
        fence_waits(s, 0, "an ldg only");
        require((s.wait(Opcode::mbar_arrive) & s.set(Opcode::ldg)) != 0, "the arrival does not wait for the ldg");
    }
    // The scheduled assembly shows the nop and its wait.
    require(nanosm::emit_asm(schedule("stg [r0], r1\n").program).find("        nop {pred=PT, stall=0, set=-, wait=sb") !=
            std::string::npos,
        "the scheduled asm does not show fence.g's nop");
}

namespace {

// The first instruction of `program` with one of `opcodes`, by index.
std::size_t first_of(const nanosm::AssemblyProgram& program, std::initializer_list<nanosm::Opcode> opcodes) {
    const auto& insts = program.instructions;
    const auto found = std::find_if(insts.begin(), insts.end(), [&](const nanosm::Instruction& inst) {
        return std::find(opcodes.begin(), opcodes.end(), inst.opcode) != opcodes.end();
    });
    require(found != insts.end(), "no " + opcode_name(*opcodes.begin()));
    return static_cast<std::size_t>(found - insts.begin());
}

// The counter bit an instruction sets.
uint8_t set_bit_of(const nanosm::AssemblyProgram& program, nanosm::Opcode opcode) {
    const auto& inst = program.instructions[first_of(program, {opcode})];
    require(inst.control.set_depbar < 6, opcode_name(opcode) + " sets no depbar");
    return static_cast<uint8_t>(1u << inst.control.set_depbar);
}

// The wait mask of the program's arrival, any form.
uint8_t arrival_wait(const nanosm::AssemblyProgram& program) {
    using nanosm::Opcode;
    return program.instructions[first_of(program,
        {Opcode::mbar_arrive, Opcode::mbar_arrive_expect_tx_i, Opcode::mbar_arrive_expect_tx_r})].control.wait_mask;
}

// `body`, then `arrival` on the barrier ur0 names (ur2 and ur3 hold zero), then halt.
nanosm::AssemblyProgram arrival_after(const std::string& body, const std::string& arrival) {
    return qtx_program(R"(
            umov ur0, 64
            mbar.init [ur0], 1
            umov ur2, 0
            umov ur3, 0
            mov r0, 0
            mov r1, 7
)" + body + arrival + "\nhalt\n", canonical_profile());
}

const std::vector<std::string> bare_arrivals = {
    "mbar.arrive [ur0]", "mbar.arrive.expect_tx [ur0], 0", "mbar.arrive.expect_tx [ur0], ur3"};

// An arrival's spelling with `suffix` (".release", ".relaxed") after its name.
std::string spelled(const std::string& arrival, const std::string& suffix) {
    const auto space = arrival.find(' ');
    return arrival.substr(0, space) + suffix + arrival.substr(space);
}

} // namespace

// A bare arrival waits, beside the warp's stores, for its global and accumulator loads still to
// land (ldg, ldg.v8, ldg.uni, acc.ld, acc.ld.v8). Not for an lds or lds.uni, neither its result
// nor its late read. Every form of the arrival alike.
TEST(Schedule, a_release_arrival_waits_for_the_warps_global_and_accumulator_loads) {
    using nanosm::Opcode;
    const std::vector<std::pair<std::string, Opcode>> loads = {
        {"ldg r2, [r0 + 64]\n", Opcode::ldg}, {"ldg.v8 r8, [r0 + 64]\n", Opcode::ldg_v8},
        {"ldg.uni r2, [ur2 + 64]\n", Opcode::ldg_uni}, {"acc.ld r2, [ur2, 64]\n", Opcode::acc_ld},
        {"acc.ld.v8 r8, [ur2, 64]\n", Opcode::acc_ld_v8}};
    for (const auto& arrival : bare_arrivals) {
        for (const auto& [load, opcode] : loads) {
            const auto program = arrival_after(load, arrival);
            require((arrival_wait(program) & set_bit_of(program, opcode)) != 0,
                arrival + " after " + opcode_name(opcode) + ": does not wait for the load's counter");
        }
        for (const auto& [load, opcode] : std::vector<std::pair<std::string, Opcode>>{
                 {"lds r2, [r0 + 512]\n", Opcode::lds}, {"lds.uni r2, [ur2 + 512]\n", Opcode::lds_uni}}) {
            const auto program = arrival_after(load, arrival);
            require_eq(arrival_wait(program), uint8_t{0}, arrival + " after " + opcode_name(opcode) + " only: its wait");
            require(set_bit_of(program, opcode) != 0, opcode_name(opcode) + " sets no counter");
        }
        const auto program = arrival_after("stg [r0], r1\n", arrival);
        require((arrival_wait(program) & set_bit_of(program, Opcode::stg)) != 0, arrival + ": does not wait for the stg");
    }
}

// `.release` spelled out is the bare arrival word for word. `.relaxed` after an stg and an ldg
// waits for neither, and halt then waits for both.
TEST(Schedule, release_is_the_bare_arrival_and_relaxed_waits_for_no_stores_or_loads) {
    using nanosm::Opcode;
    for (const auto& arrival : bare_arrivals) {
        for (const std::string body : {"ldg r2, [r0 + 64]\nstg [r0], r1\n", "acc.ld r2, [ur2, 64]\nsts [r0 + 512], r1\n",
                 "lds r2, [r0 + 512]\n", ""}) {
            require_eq(nanosm::emit_asm(arrival_after(body, spelled(arrival, ".release"))),
                nanosm::emit_asm(arrival_after(body, arrival)), spelled(arrival, ".release") + " after '" + body + "'");
        }
        const auto relaxed = arrival_after("ldg r2, [r0 + 64]\nstg [r0], r1\n", spelled(arrival, ".relaxed"));
        require_eq(arrival_wait(relaxed), uint8_t{0}, spelled(arrival, ".relaxed") + " after an ldg and an stg: its wait");
        const auto both = static_cast<uint8_t>(set_bit_of(relaxed, Opcode::ldg) | set_bit_of(relaxed, Opcode::stg));
        const auto halt = relaxed.instructions[first_of(relaxed, {Opcode::halt})].control.wait_mask;
        require_eq(static_cast<uint8_t>(halt & both), both, spelled(arrival, ".relaxed") + ": halt's wait for the two");
        // The same machine instruction as the bare one: only the arrival's wait differs.
        const auto bare = arrival_after("ldg r2, [r0 + 64]\nstg [r0], r1\n", arrival);
        const auto at = first_of(bare, {Opcode::mbar_arrive, Opcode::mbar_arrive_expect_tx_i, Opcode::mbar_arrive_expect_tx_r});
        require_eq(relaxed.instructions[at].text, bare.instructions[at].text, spelled(arrival, ".relaxed") + ": its text");
        require(relaxed.instructions[at].opcode == bare.instructions[at].opcode, spelled(arrival, ".relaxed") + ": its opcode");
    }
}

// A load pending on one path only: one path issues an ldg.uni, the other branches past it, and
// they join at an mbar.arrive.expect_tx, which waits for the load's counter. The relaxed one
// does not.
TEST(Schedule, an_arrival_at_a_join_waits_for_a_load_on_one_path) {
    for (const std::string suffix : {"", ".release", ".relaxed"}) {
        const auto program = qtx_program(R"(
            umov ur0, 64
            mbar.init [ur0], 1
            usread ur2, WARP_ID
            usetp.eq.u32 p1, ur2, 0
@p1         bra.uni JOIN
            ldg.uni r2, [ur2 + 64]
JOIN:       mbar.arrive.expect_tx)" + suffix + R"( [ur0], 0
            halt
)", canonical_profile());
        const auto load = set_bit_of(program, nanosm::Opcode::ldg_uni);
        const bool waits = (arrival_wait(program) & load) != 0;
        require(waits == (suffix != ".relaxed"), "mbar.arrive.expect_tx" + suffix + " at the join: waits for the ldg.uni " +
            (waits ? "" : "not ") + "(wait mask " + std::to_string(arrival_wait(program)) + ")");
    }
}

// A relaxed arrival whose line names a `.mbar` for the first time (in its byte count, the only
// place an arrival's line can) waits for that barrier's launch flag, as a bare one does. After
// it, the umov that names the barrier and the arrival on the barrier wait for nothing.
TEST(Schedule, a_relaxed_arrival_still_waits_for_the_launch_flag_it_names) {
    for (const std::string suffix : {"", ".relaxed"}) {
        const auto program = qtx_program(R"(
.mbar M, expect 1
            umov ur0, 64
            mbar.init [ur0], 1
            mbar.arrive.expect_tx)" + suffix + R"( [ur0], 64 + 0 * M
            umov ur1, M
            mbar.arrive)" + suffix + R"( [ur1]
            halt
)", canonical_profile());
        const auto& insts = program.instructions;
        const auto flag = program.named_flags.at(2);
        require(flag != 0 && program.named_flags.at(3) == flag, suffix + ": the arrival and the umov name M's flag");
        require(insts[2].opcode == nanosm::Opcode::mbar_arrive_expect_tx_i, suffix + ": instruction 2 is the arrival");
        require_eq(insts[2].control.wait_mask, flag, "mbar.arrive.expect_tx" + suffix + " naming M the first time: its wait");
        require_eq(insts[3].control.wait_mask, uint8_t{0}, suffix + ": the umov after the flag landed: its wait");
        require_eq(insts[4].control.wait_mask, uint8_t{0}, "mbar.arrive" + suffix + " on M: its wait");
    }
}

// qtxc and schedule_fixed_stalls place the raise-visibility stall on adjacent depbar raise
// and wait pairs (set, read, and across a label or loop head), and leave separated pairs alone.
TEST(Schedule, adjacent_depbar_raise_and_wait_gets_minimum_stall) {
    const auto& profile = canonical_profile();
    const auto min_stall = static_cast<uint8_t>(nanosm::depbar_raise_to_wait);
    {   // qtxc: adjacent set depbar wait.
        const auto prog = nanosm::compile_qtx(R"(
            mov %a, 0
            lds %x, [%a]
            add %y, %x, %x
            halt
        )", profile);
        const auto lds = first_of(prog, {nanosm::Opcode::lds});
        require_eq(prog.instructions[lds].control.stall, min_stall, "qtxc adjacent set depbar");
    }
    {   // qtxc: adjacent read depbar wait (overwriting source register right after sts).
        const auto prog = nanosm::compile_qtx(R"(
            mov %a, 0
            mov %v, 1
            sts [%a], %v
            mov %v, 2
            halt
        )", profile);
        const auto sts = first_of(prog, {nanosm::Opcode::sts});
        const auto& st = prog.instructions[sts];
        const auto& next = prog.instructions[sts + 1];
        require((next.control.wait_mask & (1u << st.control.read_depbar)) != 0 &&
                (next.control.wait_mask & (1u << st.control.set_depbar)) == 0,
            "following mov should wait only on the read depbar");
        require_eq(st.control.stall, min_stall, "qtxc adjacent read depbar");
    }
    {   // qtxc: adjacent across a loop-head label.
        const auto prog = nanosm::compile_qtx(R"(
            mov %a, 0
            umov %n, 2
            lds %x, [%a]
        LOOP:
            add %y, %x, %x
            uaddi %n, %n, -1
            usetp.ne.u32 p0, %n, 0
        @p0 bra.uni LOOP
            halt
        )", profile);
        const auto lds = first_of(prog, {nanosm::Opcode::lds});
        require_eq(prog.instructions[lds].control.stall, min_stall, "qtxc adjacent across loop head");
    }
    {   // qtxc: unrelated instruction between raise and wait needs no extra stall.
        const auto prog = nanosm::compile_qtx(R"(
            mov %a, 0
            lds %x, [%a]
            mov %z, 7
            add %y, %x, %z
            halt
        )", profile);
        const auto lds = first_of(prog, {nanosm::Opcode::lds});
        require_eq(prog.instructions[lds].control.stall, uint8_t{0}, "qtxc separated raise and wait");
    }
    {   // schedule_fixed_stalls: adjacent set, adjacent read, across loop head, and separated.
        const auto sched = [&](const std::string& body) {
            return hand_assemble(hand_asm(profile, body), profile);
        };
        const auto set_k = sched(
            "umov ur0, 0\n"
            "lds.uni r1, [ur0] {set=sb0}\n"
            "nop {wait=sb0}\n"
            "halt\n");
        require_eq(nanosm::decode(set_k.words[1]).control.stall, min_stall, "hand asm adjacent set depbar");

        const auto read_k = sched(
            "mov r0, 0\n"
            "mov r1, 1\n"
            "sts [r0], r1 {set=sb0, read=sb1}\n"
            "nop {wait=sb1}\n"
            "halt {wait=sb0}\n");
        require_eq(nanosm::decode(read_k.words[2]).control.stall, min_stall, "hand asm adjacent read depbar");

        const auto loop_k = sched(
            "umov ur0, 0\n"
            "lds.uni r1, [ur0] {set=sb0}\n"
            "LOOP: nop {wait=sb0}\n"
            "bra.uni LOOP\n");
        require_eq(nanosm::decode(loop_k.words[1]).control.stall, min_stall, "hand asm adjacent across loop head");

        const auto sep_k = sched(
            "umov ur0, 0\n"
            "lds.uni r1, [ur0] {set=sb0}\n"
            "mov r5, 7\n"
            "nop {wait=sb0}\n"
            "halt\n");
        require_eq(nanosm::decode(sep_k.words[1]).control.stall, uint8_t{0}, "hand asm separated raise and wait");
    }
}
