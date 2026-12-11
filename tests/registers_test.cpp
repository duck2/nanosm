// qtx's registers (src/qtxc/registers.cpp, docs/qtx.md "Registers"): names and the numbers qtxc
// gives them, groups, the bank rule and its copies, names sharing a number, predicate names, and
// constants where a register goes.
#include "test_support.hpp"

using namespace nanosm_test;

TEST(Registers, names_compute) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread  %lane, LANE_ID
        shli   %four, %lane, 2
        add    %sum, %lane, %four      ; 5 lane
        umov   %seven, 7
        ur2r   %bias, %seven
        add    %sum, %sum, %bias       ; 5 lane + 7
        mov    %kept, %sum
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto text = nanosm::emit_asm(program);
    // The assembly holds numbers and says which name got which.
    require(program.copies == 0 && program.warnings.empty(), "a copy where none is needed");
    require(text.find(".name %sum, r") != std::string::npos && text.find(".name %seven, ur") != std::string::npos,
        "the assembly does not say which number a name got:\n" + text);
    for (const auto& inst : program.instructions) {
        require(inst.text.find('%') == std::string::npos, "a name is left in the scheduled text: " + inst.text);
    }
    const auto kernel = compile(source, profile);
    require(nanosm::load_hex(nanosm::emit_hex(kernel)).register_names.size() == kernel.register_names.size(),
        "the hex text lost the register names");
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    for (const auto* name : {"kept", "sum"}) {
        require_lanes(machine, number_of(kernel.register_names, name), [](uint32_t lane) { return 5 * lane + 7; },
            std::string("named register %") + name);
    }
    require(machine.read_ureg(0, number_of(kernel.register_names, "seven")) == 7, "a named uniform register");
}

TEST(Registers, refusals) {
    qtx_refused("mov r5, 1\nhalt\n", "qtx names its registers: write a name such as %x instead of 'r5'", "a raw vector register");
    qtx_refused("umov ur3, 1\nhalt\n", "instead of 'ur3'", "a raw uniform register");
    qtx_refused("umov %a, 1\naddi %b, %a, 1\nhalt\n",
        "line 2: %a is used here as a vector register and on line 1 as a uniform register ('umov %a, 1')",
        "one name in both files");
    qtx_refused("mov %p, 0\nldg.v8 %x, [%p]\nhalt\n",
        "ldg.v8 writes 8 neighbouring registers starting at %x, which is a single register: declare a group, "
        "`.reg %x<8>`, and name its first member, %x0",
        "ldg.v8 into a lone name");
    qtx_refused(".reg %x<8>\nmov %p, 0\nldg.v8 %x3, [%p]\nhalt\n", "has only 5 from there on", "ldg.v8 past its group's end");
    qtx_refused("umov %s, 0\numov %m, 64\numov %c, 0\ntma.load.2d [%s], [4096, %c], [%m]\nhalt\n",
        "declare a group, `.ureg %c<2>`", "tma coordinates in a lone name");
    qtx_refused(".reg %a<8>\n.reg %a<4>\nhalt\n", "is already a member of another group", "two groups with one stem");
    qtx_refused(".reg %a\nhalt\n", "expected .reg %name<count>", "a group without a count");
    qtx_refused(".name %a, r1\nhalt\n", "qtx has no .name line", ".name in qtx");
    // Assembly's registers are numbers.
    expect_error([] { (void)nanosm::assemble_asm(hand_asm(canonical_profile(), "mov %a, 1\nhalt"), canonical_profile()); },
        {"expected register, got '%a'"}, "a name in assembly");
}

// Bank choice spreads pairwise reads across banks without copies at the canonical read window.
// When a narrower window forces a three-source fma over one bank, qtxc inserts a copy with a
// warning, moves labels onto it, and prefers a loop-invariant source inside loops.
TEST(Registers, banks_and_copies) {
    const auto& profile = canonical_profile();
    const auto once = nanosm::compile_qtx("mov %x, 3\nadd %x, %x, %x\nhalt\n", profile);
    require(once.copies == 0 && once.warnings.empty(), "add %x, %x, %x needed a copy");

    std::string groups = ".reg %a<8>, %b<8>\n";
    for (int j = 0; j < 8; ++j) groups += "mov %a" + std::to_string(j) + ", 0\nmov %b" + std::to_string(j) + ", 0\n";
    for (int j = 0; j < 8; ++j) {
        groups += "fadd %a" + std::to_string(j) + ", %a" + std::to_string(j) + ", %b" + std::to_string(j) + "\n";
    }
    const auto paired = nanosm::compile_qtx(groups + "halt\n", profile);
    const auto a0 = number_of(paired.register_names, "a0");
    const auto b0 = number_of(paired.register_names, "b0");
    require(paired.copies == 0 && a0 % profile.rf_banks != b0 % profile.rf_banks,
        "two groups read pairwise share a bank or needed copies");
    for (int j = 1; j < 8; ++j) {
        require(number_of(paired.register_names, "a" + std::to_string(j)) == a0 + j, "a group's members are not neighbours");
    }

    // %x, %y, %z take a bank each and %v shares one: at the canonical window no copy is needed.
    const std::string binary_clique = R"(
        sread  %lane, LANE_ID
        addi   %x, %lane, 1
        addi   %y, %lane, 2
        addi   %z, %lane, 3
        mov    %v, 100
        add    %t0, %x, %y
        add    %t1, %y, %z
        add    %t2, %x, %z
        add    %r0, %v, %x
        add    %r1, %v, %y
        add    %r2, %v, %z
        add    %all, %r0, %r1
        add    %all, %all, %r2
        halt
    )";
    const auto uncopied = nanosm::compile_qtx(binary_clique, profile);
    require(uncopied.copies == 0 && uncopied.warnings.empty(), "same-bank adds got a copy at the canonical window");
    {
        const auto kernel = compile(binary_clique, profile);
        nanosm::Machine machine(profile, kernel, launch_warps(1));
        machine.run();
        require_lanes(machine, number_of(kernel.register_names, "all"), [](uint32_t lane) { return 306 + 3 * lane; },
            "same-bank adds without a copy");
    }

    // At the narrower read window, three same-bank sources of an fma force a copy and a warning.
    auto narrow = profile;
    narrow.rf_read_window_cycles = 2;
    const std::string source = R"(
        .reg   %g<8>
        sread  %lane, LANE_ID
        shl    %t, %lane, 19
        or     %g0, 0x3F800000, %t
        fadd   %g3, %g0, 1.0
        fadd   %g6, %g0, 2.0
A:      fma    %res, %g0, %g3, %g6
        halt
    )";
    const auto program = nanosm::compile_qtx(source, narrow);
    require(program.copies == 1 && program.warnings.size() == program.copies,
        "a crowded three-source fma at the narrower window got no copy");
    require(program.warnings.front().rfind("line ", 0) == 0 &&
            program.warnings.front().find("%g6") != std::string::npos &&
            program.warnings.front().find("from one register-file bank; qtxc inserted a copy of %g") !=
                std::string::npos,
        "the warning does not name the line, the registers and the copy: " + program.warnings.front());
    require(nanosm::emit_asm(program).find("; qtxc: a copy of %g") != std::string::npos,
        "the copy is not marked in the assembly");
    // A label on the instruction moved to its copy.
    std::size_t copies_seen = 0;
    for (std::size_t index = 0; index < program.instructions.size(); ++index) {
        if (program.notes[index].find("a copy of %") == std::string::npos) continue;
        ++copies_seen;
        require(program.instructions[index].opcode == nanosm::Opcode::addi, "a copy is an addi");
        bool labelled = false;
        for (const auto& label : program.labels) labelled = labelled || label.instruction_index == index;
        require(labelled, "the label did not move to the copy");
    }
    require(copies_seen == program.copies, "copies and their notes disagree");
    const auto kernel = compile(source, narrow);
    require(kernel.warnings.size() == program.copies, "the kernel lost qtxc's warnings");
    nanosm::Machine machine(narrow, kernel, launch_warps(1));
    machine.run();
    require_lanes(machine, number_of(kernel.register_names, "res"),
        [](uint32_t lane) {
            const float x = 1.0f + static_cast<float>(lane) / 16.0f;
            return nanosm::float_bits(x * (x + 1.0f) + (x + 2.0f));
        },
        "the repaired fma's value");

    // In a loop: %g6 is the one source the loop does not write. Then a loop that writes them all.
    const std::string loop = R"(
        .reg   %g<8>
        sread  %lane, LANE_ID
        shl    %t, %lane, 19
        or     %g0, 0x3F800000, %t
        mov    %g3, 1.0
        mov    %g6, 2.0
        umov   %n, 0
L:      fma    %g0, %g6, %g0, %g3
        fadd   %g3, %g3, 1.0
        uaddi  %n, %n, 1
        usetp.lt.u32 p0, %n, 2
@p0     bra.uni L
        halt
    )";
    const auto looped = nanosm::compile_qtx(loop, narrow);
    require(looped.copies == 1, "the loop's crowded fma got no copy");
    for (const auto& warning : looped.warnings) {
        require(warning.find("qtxc inserted a copy of %g6 before it") != std::string::npos &&
                warning.find("it is inside a loop that does not write %g6: copying it into a second name before the "
                             "loop, and reading that name here, avoids it") != std::string::npos,
            "the copy inside the loop is not of the loop-invariant %g6: " + warning);
    }
    const auto loop_kernel = compile(loop, narrow);
    nanosm::Machine loop_machine(narrow, loop_kernel, launch_warps(1));
    loop_machine.run();
    require_lanes(loop_machine, number_of(loop_kernel.register_names, "g0"),
        [](uint32_t lane) {
            const float x = 1.0f + static_cast<float>(lane) / 16.0f;
            return nanosm::float_bits(4.0f * x + 4.0f);
        },
        "the loop's repaired fma value");
    const std::string all_written = R"(
        .reg   %g<8>
        mov    %g0, 1.0
        mov    %g3, 2.0
        mov    %g6, 3.0
        umov   %n, 0
L:      fma    %g0, %g0, %g3, %g6
        fadd   %g3, %g3, 1.0
        fadd   %g6, %g6, 1.0
        uaddi  %n, %n, 1
        usetp.lt.u32 p0, %n, 2
@p0     bra.uni L
        halt
    )";
    const auto stays = nanosm::compile_qtx(all_written, narrow);
    require(stays.copies == 1 && stays.warnings.front().find("so a copy made before the loop would not hold their "
                                                             "values here: the copy stays") != std::string::npos,
        "the warning for a loop that writes every source does not say the copy stays: " +
            (stays.warnings.empty() ? std::string("(none)") : stays.warnings.front()));

    // A loop with an early back edge and its main one: %g6 is written only between the two.
    std::string early = loop;
    early.replace(early.find("@p0     bra.uni L"), std::string("@p0     bra.uni L").size(),
        "@p0     bra.uni L\n        fadd   %g6, %g6, 1.0\n        usetp.lt.u32 p1, %n, 4\n@p1     bra.uni L");
    const auto continued = nanosm::compile_qtx(early, narrow);
    require(continued.copies >= 1, "the early-continue loop's crowded fma got no copy");
    bool names_g6 = false;
    for (const auto& warning : continued.warnings) {
        names_g6 = names_g6 || warning.find("%g6") != std::string::npos;
        require(warning.find("inside a loop that does not write %g6") == std::string::npos,
            "%g6, written after the early back edge, was taken for loop-invariant: " + warning);
    }
    require(names_g6, "no copy is beside %g6, so the loop does not test the early back edge");
    const auto continued_kernel = compile(early, narrow);
    nanosm::Machine continued_machine(narrow, continued_kernel, launch_warps(1));
    continued_machine.run();
    require_lanes(continued_machine, number_of(continued_kernel.register_names, "g0"),
        [](uint32_t lane) { return nanosm::float_bits(112.0f + 3.0f * static_cast<float>(lane)); },
        "the early-continue loop's value");
}

// A register file of one bank and one read port takes sts and stg as written, address and data
// in the one bank: no refusal, no copy, and the word is stored.
TEST(Registers, one_bank_store) {
    auto profile = canonical_profile();
    profile.rf_rows_per_bank *= profile.rf_banks;
    profile.rf_banks = 1;
    nanosm::validate_device_profile(profile);
    for (const std::string store : {"sts", "stg"}) {
        const std::string source = "sread %lane, LANE_ID\nshli %addr, %lane, 2\nmov %value, 37\n" + store +
                                   " [%addr], %value\nhalt\n";
        const auto program = nanosm::compile_qtx(source, profile);
        require(program.copies == 0 && program.warnings.empty(), store + " on one bank got a copy or a warning");
        auto launch = launch_warps(1);
        (void)image_bytes(launch.gmem_image, 64);
        nanosm::Machine machine(profile, compile(source, profile), std::move(launch));
        machine.run();
        const auto word = [&](uint32_t lane) {
            return store == "sts" ? machine.read_shmem_u32(4 * lane) : machine.read_gmem_u32(4 * lane);
        };
        require_lanes(word, 37, store + " on one bank: the word stored");
    }
}

// A uniform register as one source of a per-lane ALU / FPU instruction: a name in that slot has
// the file the rest of the kernel gives it, takes no vector bank even at a narrow read window,
// and what is not allowed is refused with what is.
TEST(Registers, uniform_source) {
    const auto& profile = canonical_profile();
    // %step is made uniform by a line below its read (the code runs INIT first).
    const auto later = compile(R"(
        bra.uni INIT
BODY:   fadd %acc, %acc, %step
        halt
INIT:   umov %step, 1.5
        mov %acc, 0
        bra.uni BODY
    )", profile);
    nanosm::Machine machine(profile, later, launch_warps(1));
    machine.run();
    require(machine.read_reg(0, 3, number_of(later.register_names, "acc")) == nanosm::float_bits(1.5f),
        "fadd with a uniform source decided below it");

    std::string groups = ".reg %a<8>, %b<8>\numov %s, 0.5\n";
    for (int j = 0; j < 8; ++j) groups += "mov %a" + std::to_string(j) + ", 0\nmov %b" + std::to_string(j) + ", 0\n";
    for (int j = 0; j < 8; ++j) {
        const auto n = std::to_string(j);
        groups += "fma %a" + n + ", %a" + n + ", %s, %b" + n + "\n";
    }
    const auto scaled = nanosm::compile_qtx(groups + "fma %a0, %s, %b0, %a1\nhalt\n", profile);
    require(scaled.copies == 0 && scaled.warnings.empty(), "fma with a uniform multiplicand needed a copy");
    const auto& swapped = scaled.instructions.at(scaled.instructions.size() - 2); // the last fma
    require(swapped.src1_uniform && swapped.text.find(", ur") != std::string::npos,
        "the uniform multiplicand written first did not move to the b slot: " + swapped.text);
    // Even on one bank at the narrower read window, a uniform multiplicand takes no vector bank.
    auto one_narrow = profile;
    one_narrow.rf_rows_per_bank *= one_narrow.rf_banks;
    one_narrow.rf_banks = 1;
    one_narrow.rf_read_window_cycles = 2;
    nanosm::validate_device_profile(one_narrow);
    const std::string uni_fma = "umov %s, 0.5\nmov %a, 4.0\nmov %b, 3.0\nfma %d, %a, %s, %b\nhalt\n";
    const auto fits = nanosm::compile_qtx(uni_fma, one_narrow);
    require(fits.copies == 0 && fits.warnings.empty(), "fma with a uniform multiplicand got a copy on one bank");
    {
        const auto kernel = compile(uni_fma, one_narrow);
        nanosm::Machine one_machine(one_narrow, kernel, launch_warps(1));
        one_machine.run();
        require_lanes(one_machine, number_of(kernel.register_names, "d"), nanosm::float_bits(5.0f),
            "fma with a uniform multiplicand on one bank");
    }
    auto narrow = profile;
    narrow.rf_read_window_cycles = 2;
    const auto same_bank_uni = nanosm::compile_qtx(
        ".reg %v<8>\numov %s, 0.5\nmov %v0, 2.0\nmov %v3, 3.0\nfma %d, %v0, %s, %v3\nhalt\n", narrow);
    require(same_bank_uni.copies == 0 && same_bank_uni.warnings.empty(),
        "fma with two same-bank vector sources and a uniform multiplicand got a copy");

    const std::string copy = "ur2r copies a uniform register into a vector register";
    qtx_refused("umov %u, 1\nsread %x, LANE_ID\nfsub %d, %u, %x\nhalt\n",
        "line 3: 'fsub %d, %u, %x' reads the uniform register %u as its first source; fsub takes a uniform register "
        "only as its second source (fsub d, x, U: x minus U); " + copy, "a uniform first source");
    qtx_refused("umov %u, 1\numov %v, 2\nadd %d, %u, %v\nhalt\n",
        "reads two uniform registers, %u and %v; a per-lane instruction takes one, as its second source", "two uniform sources");
    qtx_refused("umov %u, 1\numov %v, 2\nsread %x, LANE_ID\nfma %d, %v, %u, %x\nhalt\n",
        "reads two uniform registers, %v and %u", "two uniform multiplicands");
    qtx_refused("umov %u, 1\nsread %x, LANE_ID\nfma %d, %x, %x, %u\nhalt\n",
        "reads the uniform register %u as its addend; fma takes a uniform register only as a multiplicand", "a uniform addend");
    qtx_refused("sread %x, LANE_ID\nfadd %d, %x, %y\nhalt\n",
        "line 2: 'fadd %d, %x, %y' reads %y where a vector or a uniform register may go, and nothing else in the kernel "
        "says which it is", "a name nothing decides");
    qtx_refused("sread %x, LANE_ID\nsetp.lt.u32 p0, %u, %x\numov %u, 1\nhalt\n",
        "line 3: %u is used here as a uniform register and on line 2 as a vector register",
        "a uniform register met first as a first source");
    qtx_refused("umov %u, 1\nex2 %d, %u\nhalt\n", "is used here as a vector register", "a uniform ex2 source");
}

// Names share a number only when they never hold a value at the same time: two warps' roles
// with more uniform names between them than the file has registers. And a write under a mask
// keeps the old value of the lanes it skips, so nothing may take that register meanwhile.
TEST(Registers, sharing) {
    const auto& profile = canonical_profile();
    require(profile.urf_registers == 32, "this test counts on the canonical uniform register count");
    std::string source = "usread %w, WARP_ID\nusetp.eq.u32 p0, %w, 0\n@p0 bra.uni B\n";
    for (const std::string role : {"a", "b"}) {
        if (role == "b") source += "B:\n";
        const int first = role == "a" ? 1 : 101;
        for (int k = 0; k < 20; ++k) source += "umov %" + role + std::to_string(k) + ", " + std::to_string(first + k) + "\n";
        source += "uadd %sum_" + role + ", %" + role + "0, %" + role + "1\n";
        for (int k = 2; k < 20; ++k) source += "uadd %sum_" + role + ", %sum_" + role + ", %" + role + std::to_string(k) + "\n";
        source += "halt\n";
    }
    const auto kernel = compile(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(2));
    machine.run();
    require(machine.read_ureg(0, number_of(kernel.register_names, "sum_b")) == 2210 &&
            machine.read_ureg(1, number_of(kernel.register_names, "sum_a")) == 210,
        "two roles' uniform registers were not kept apart");
    std::string crowded;
    for (int k = 0; k < 40; ++k) crowded += "umov %u" + std::to_string(k) + ", 1\n";
    crowded += "uadd %s, %u0, %u1\n";
    for (int k = 2; k < 40; ++k) crowded += "uadd %s, %s, %u" + std::to_string(k) + "\n";
    qtx_refused(crowded + "halt\n", "no uniform register is left for %", "more uniform values held at once than the file has registers");

    // A small register file, so the temporaries below must share: %x's skipped lanes must survive.
    auto small = profile;
    small.rf_rows_per_bank = 2;
    std::string masked = R"(
        .warps 1
        sread  %lane, LANE_ID
        mov    %x, 7
        andi   %bit, %lane, 1
        setp.ne.u32 p0, %bit, 0
    )";
    for (int k = 0; k < 12; ++k) {
        masked += "mov %t" + std::to_string(k) + ", " + std::to_string(50 + k) + "\n";
        masked += "addi %t" + std::to_string(k) + ", %t" + std::to_string(k) + ", 1\n";
    }
    // The masked write does not rewrite %x whole, so %x's register is not free before it.
    masked += "@p0 mov %x, 9\nadd %y, %x, %lane\nhalt\n";
    const auto shared = compile(masked, small);
    require(shared.register_count <= 6, "the temporaries did not share registers");
    nanosm::Machine small_machine(small, shared, launch_warps(1));
    small_machine.run();
    require_lanes(small_machine, number_of(shared.register_names, "y"),
        [](uint32_t lane) { return (lane % 2 == 1 ? 9u : 7u) + lane; },
        "a masked write's skipped lanes beside a shared register");
}

// A kernel with a divergent part on a small register file: the temporaries of the straight-line
// part share, and around the ssy / bra / sync the lanes that are off keep their values (%w,
// written whole by the even lanes only, still holds the odd lanes' value at the join).
TEST(Registers, sharing_beside_divergence) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 2;
    std::string source = R"(
        .warps 1
        sread  %lane, LANE_ID
        mov    %acc, 0
    )";
    for (int k = 0; k < 12; ++k) {
        const auto t = "%t" + std::to_string(k);
        source += "mov " + t + ", " + std::to_string(50 + k) + "\naddi " + t + ", " + t + ", 1\nadd %acc, %acc, " + t + "\n";
    }
    source += R"(
        andi   %bit, %lane, 1
        setp.ne.u32 p0, %bit, 0
        mov    %x, 7
        mov    %w, 3
        ssy    JOIN
@p0     bra    ODD
        addi   %x, %x, 100            ; even lanes
        mov    %w, 5
        sync
ODD:    addi   %x, %x, 200            ; odd lanes
        sync
JOIN:   add    %s, %x, %w
        add    %out, %s, %acc
        halt
    )";
    const auto kernel = compile(source, small);
    require(kernel.register_count <= 6, "the straight-line temporaries did not share registers");
    std::set<uint32_t> numbers;
    for (int k = 0; k < 12; ++k) numbers.insert(number_of(kernel.register_names, "t" + std::to_string(k)));
    require(numbers.size() < 12, "every temporary has a register of its own");
    nanosm::Machine machine(small, kernel, launch_warps(1));
    machine.run();
    require_lanes(machine, number_of(kernel.register_names, "out"),
        [](uint32_t lane) { return lane % 2 == 1 ? 678u + 207u + 3u : 678u + 107u + 5u; },
        "the sum after the join, beside shared registers");
}

// Temporaries first written inside a divergent arm hold a register only from their write to
// their last read: one arm's many temporaries fit a small register file. A named predicate
// rewritten by that arm masks an add after the join, and each arm updates a uniform value once.
TEST(Registers, divergent_arm_temporaries) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 2;
    constexpr int temporaries = 18;
    constexpr uint32_t bonus = 123, even_step = 3, odd_step = 5;
    std::string source = R"(
        .warps 1
        sread  %lane, LANE_ID
        mov    %sum, 0
        setp.eq.u32 %pick, %lane, 1      ; lane 1 only
        umov   %u, 0
        andi   %bit, %lane, 1
        setp.ne.u32 p0, %bit, 0
        ssy    JOIN
@p0     bra    ODD
    )";
    for (int k = 1; k <= temporaries; ++k) {
        const auto t = "%t" + std::to_string(k);
        source += "mov " + t + ", " + std::to_string(k) + "\nadd %sum, %sum, " + t + "\n";
    }
    source += "setp.ge.u32 %pick, %lane, 0\nuaddi %u, %u, " + std::to_string(even_step) + "\nsync\n" +
              "ODD: uaddi %u, %u, " + std::to_string(odd_step) + "\nsync\n" +
              "JOIN:\n@%pick addi %sum, %sum, " + std::to_string(bonus) + "\n" + R"(
        ur2r   %both, %u
        shli   %addr, %lane, 2
        sts    [%addr], %sum
        sts    [%addr + 64], %both
        halt
    )";
    const auto kernel = compile(source, small);
    require(kernel.register_count <= 6, "the arm's temporaries did not fit the small register file: " +
        std::to_string(kernel.register_count));
    std::set<uint32_t> numbers;
    for (int k = 1; k <= temporaries; ++k) numbers.insert(number_of(kernel.register_names, "t" + std::to_string(k)));
    require(numbers.size() < temporaries, "every temporary has a register of its own");
    nanosm::Machine machine(small, kernel, launch_warps(1));
    machine.run();
    const uint32_t arm_sum = temporaries * (temporaries + 1) / 2;
    require_lanes(shmem_lanes(machine, 0),
        [&](uint32_t lane) { return lane % 2 == 0 ? arm_sum + bonus : lane == 1 ? bonus : 0u; },
        "the sum: the even lanes' arm and the predicate it rewrote; the odd lanes their own");
    require_lanes(shmem_lanes(machine, 64), even_step + odd_step, "the uniform value both arms updated");
}

// A kernel that declares `.warps` and needs more registers than those warps leave each is
// refused by qtxc, naming the rows it needs, the room and the bank. Without `.warps` it compiles
// and the launch decides.
TEST(Registers, too_many_for_declared_warps) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 2;
    std::string body;
    for (int k = 0; k < 7; ++k) body += "mov %v" + std::to_string(k) + ", " + std::to_string(k) + "\n";
    for (int k = 0; k < 7; ++k) body += "addi %v" + std::to_string(k) + ", %v" + std::to_string(k) + ", 1\n";
    body += "halt\n";
    expect_error([&] { (void)nanosm::compile_qtx(".warps 1\n" + body, small); },
        {"line ", " is r6, so each warp needs 3 rows of register-file bank 0 (7 vector registers on 3 banks); .warps 1 "
                  "leaves each warp 2 rows of a bank (rf.rows_per_bank 2 / 1), room for 6 vector registers"},
        "more registers than the declared warps leave");
    const auto kernel = compile(body, small);
    expect_error<nanosm::SimError>([&] { nanosm::Machine machine(small, kernel, launch_warps(1)); },
        {"RF allocation cannot fit 1 active warps (bank 0)"}, "without .warps the launch refuses");
}

// Predicates by name: which predicate a name gets beside those the kernel names by number, masks
// by a name, a name used as both a register and a predicate, and more predicate values held at
// once than there are predicates.
TEST(Registers, predicate_names) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread  %lane, LANE_ID
        andi   %bit, %lane, 1
        setp.ne.u32 %odd, %bit, 0
        setp.lt.u32 %p0, %lane, 8
        setp.ge.u32 p1, %lane, 12
        mov    %x, 1
        @%odd  mov %x, 2
        @%p0   addi %x, %x, 10
        @!p1   addi %x, %x, 100
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto odd = number_of(program.register_names, "odd");
    require(odd >= 2 && odd < 7, "a named predicate took one the kernel names by number");
    require(nanosm::emit_asm(program).find(".name %odd, p" + std::to_string(odd)) != std::string::npos,
        "the assembly does not say which predicate a name got");
    const auto kernel = compile(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    require_lanes(machine, number_of(kernel.register_names, "x"),
        [](uint32_t lane) { return (lane % 2 == 1 ? 2u : 1u) + (lane < 8 ? 10u : 0u) + (lane >= 12 ? 0u : 100u); },
        "masks by a named predicate, %p0 and p1");
    qtx_refused("sread %a, LANE_ID\nsetp.ne.u32 %a, %a, 0\nhalt\n",
        "%a is used here as a predicate and on line 1 as a vector register", "one name as a register and a predicate");
    qtx_refused("mov %p0, 1\nhalt\n", "%p0 is the predicate p0, not a register", "%p0 as a register");
    // More values held at once than there are predicates, then the same names done one by one.
    std::string crowded = "sread %lane, LANE_ID\nmov %x, 0\n";
    std::string in_turn = crowded;
    for (int k = 0; k < 8; ++k) {
        crowded += "setp.eq.u32 %q" + std::to_string(k) + ", %lane, " + std::to_string(k) + "\n";
        in_turn += "setp.eq.u32 %q" + std::to_string(k) + ", %lane, " + std::to_string(k) + "\n@%q" +
            std::to_string(k) + " addi %x, %x, 1\n";
    }
    for (int k = 0; k < 8; ++k) crowded += "@%q" + std::to_string(k) + " addi %x, %x, 1\n";
    qtx_refused(crowded + "halt\n", "no predicate is left for %q7", "more predicate values held at once than there are predicates");
    const auto shared = nanosm::compile_qtx(in_turn + "halt\n", profile);
    for (int k = 0; k < 8; ++k) {
        require(number_of(shared.register_names, "q" + std::to_string(k)) < 7, "a predicate name without a predicate");
    }
}

// A read that no path from the start reaches with the name written is refused: a name written
// nowhere (qtxc suggests a near name), a read before the name's only write. A read that some
// paths reach written is accepted, and so is one after a write under @p.
TEST(Registers, unwritten_reads) {
    qtx_refused("mov %sum, 2\naddi %out, %snum, 1\nhalt\n",
        "line 2: %snum is read here ('addi %out, %snum, 1') and never written; did you mean %sum?", "a misspelt name");
    qtx_refused("sread %lane, LANE_ID\nadd %y, %lane, %x\nmov %x, 1\nhalt\n",
        "line 2: %x is read here ('add %y, %lane, %x') before anything writes it (its first write is line 3 "
        "('mov %x, 1'))", "a read before the only write");
    // The only write is one no path reaches. With the branch conditional, one path reaches it.
    qtx_refused("bra.uni JOIN\nmov %x, 7\nJOIN: addi %out, %x, 1\nhalt\n",
        "line 3: %x is read here ('addi %out, %x, 1') before anything writes it", "a read after an unreached write");
    (void)nanosm::compile_qtx("umov %u, 1\nusetp.eq.u32 p0, %u, 1\n@p0 bra.uni JOIN\nmov %x, 7\n"
        "JOIN: addi %out, %x, 1\nhalt\n", canonical_profile());
    // Written on one side of a branch and read after the join: accepted.
    (void)nanosm::compile_qtx("sread %lane, LANE_ID\numov %u, 1\nusetp.eq.u32 p0, %u, 1\n@p0 bra.uni J\n"
        "mov %x, 1\nJ: add %y, %x, %lane\nhalt\n", canonical_profile());
    const auto masked = compile("sread %lane, LANE_ID\nsetp.lt.u32 p0, %lane, 8\n@p0 mov %x, 4\n"
        "add %y, %x, %lane\nhalt\n");
    nanosm::Machine machine(canonical_profile(), masked, launch_warps(1));
    machine.run();
    for (uint32_t lane = 0; lane < 8; ++lane) {
        require_eq(machine.read_reg(0, lane, number_of(masked.register_names, "y")), 4 + lane,
            "a read after a first write under @p, lane " + std::to_string(lane));
    }
}

// The end of the file is an implicit halt: a kernel without one runs to the
// end, and a branch may name a label after the last line.
TEST(Registers, end_of_file_halts) {
    const auto& profile = canonical_profile();
    const std::string source = "sread %lane, LANE_ID\nshli %addr, %lane, 2\nmov %v, 5\nsts [%addr], %v\n"
                               "umov %u, 1\nusetp.eq.u32 p0, %u, 1\n@p0 bra.uni END\nmov %v, 9\nsts [%addr], %v\nEND:\n";
    const auto program = nanosm::compile_qtx(source, profile);
    require(program.instructions.back().opcode == nanosm::Opcode::halt, "no halt was appended");
    for (const auto& text : {source, std::string("sread %lane, LANE_ID\nshli %addr, %lane, 2\nmov %v, 5\n"
                                                 "sts [%addr], %v\n")}) {
        auto launch = launch_warps(1);
        (void)image_bytes(launch.test_shmem, 256);
        nanosm::Machine machine(profile, compile(text, profile), std::move(launch));
        machine.run();
        require(machine.done(), "a kernel without halt did not finish");
        require_lanes(shmem_lanes(machine, 0), 5u, "the word stored before the end of the file");
    }
}

// A name first written under @p holds no register before that write: with a masked load as the
// first write of a group, the names used before it may share the group's registers, and the
// kernel needs no more registers than with the load unmasked.
TEST(Registers, masked_first_write_holds_nothing_before) {
    auto small = canonical_profile();
    small.rf_rows_per_bank = 2;
    const auto kernel = [](const std::string& mask) {
        std::string text = ".reg %g<8>\nsread %lane, LANE_ID\nshli %addr, %lane, 5\nsetp.lt.u32 p0, %lane, 8\n";
        for (int k = 0; k < 6; ++k) text += "mov %t" + std::to_string(k) + ", " + std::to_string(k + 1) + "\n";
        text += "add %s, %t0, %t1\n";
        for (int k = 2; k < 6; ++k) text += "add %s, %s, %t" + std::to_string(k) + "\n";
        return text + mask + "ldg.v8 %g0, [%addr]\nadd %g0, %g0, %s\nstg.v8 [%addr], %g0\nhalt\n";
    };
    const auto plain = nanosm::compile_qtx(kernel(""), small);
    const auto masked = nanosm::compile_qtx(kernel("@p0 "), small);
    require_eq(masked.register_count, plain.register_count, "registers with the group's first write masked");
}

// Constants where a register goes (docs/qtx.md "Small print"): integers, float literals and
// wide words, with not, fneg, fabs and the comment forms. Every result is checked lane by lane,
// and the integer spellings compile to the words of the same kernel in the explicit forms.
TEST(Registers, constant_operands) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        sread %x, LANE_ID           // the lane
        shl   %t, %x, 19            /* the lane in the
                                       top fraction bits */
        or    %fx, 0x3F800000, %t   ; 1 + lane / 16
        fneg  %nx, %fx
        fadd  %s, %nx, 1.5          // 0.5 - lane / 16
        fmax  %y, %s, 0.0
        fmul  %p, -0.5, %fx
        fmin  %q, 1.25, %fx
        fsub  %r, %fx, 1.0
        fabs  %ab, %s
        fma   %z, 2.0, %fx, %r
        setp.lt.f32 p1, %fx, 1.5
        mov   %one, 1.5
        mov   %zero, 0.0
        mov   %wide, 0x12345678
        add   %a, %x, 5
        add   %b, 5, %x
        sub   %c, %x, 5
        and   %d, 6, %x
        xor   %e, %x, 0x55
        shr   %h, %x, 1
        add   %w, %x, 0x12345678
        sub   %w2, %x, 0x12345678
        umov  %u, 100
        add   %v, %u, %x
        and   %v2, %u, %x
        not   %n, %x
        uadd  %ua, %u, 0x40000000
        usub  %ub, %u, 3
        uor   %uc, 0xF0, %u
        ur2r  %va, %ua
        ur2r  %vb, %ub
        ur2r  %vc, %uc
        mov   %sel, 0
@p1     mov   %sel, 1
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    require(program.warnings.empty() && program.copies == 0, "a constant made a warning or a copy");
    const auto text = nanosm::emit_asm(program);
    require(text.find("; qtxc: the constant line 6 reads, in a uniform register") != std::string::npos,
        "the inserted umov carries no note:\n" + text);
    const auto kernel = compile(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    require(machine.done(), "the kernel did not finish");
    const auto f = [](float value) { return nanosm::float_bits(value); };
    const auto x = [](uint32_t lane) { return 1.0f + static_cast<float>(lane) / 16.0f; };
    const std::vector<std::pair<std::string, std::function<uint32_t(uint32_t)>>> expected = {
        {"fx", [&](uint32_t l) { return f(x(l)); }},
        {"nx", [&](uint32_t l) { return f(-x(l)); }},
        {"s", [&](uint32_t l) { return f(1.5f - x(l)); }},
        {"y", [&](uint32_t l) { return f(std::max(1.5f - x(l), 0.0f)); }},
        {"p", [&](uint32_t l) { return f(-0.5f * x(l)); }},
        {"q", [&](uint32_t l) { return f(std::min(1.25f, x(l))); }},
        {"r", [&](uint32_t l) { return f(x(l) - 1.0f); }},
        {"ab", [&](uint32_t l) { return f(std::fabs(1.5f - x(l))); }},
        {"z", [&](uint32_t l) { return f(2.0f * x(l) + (x(l) - 1.0f)); }},
        {"one", [&](uint32_t) { return f(1.5f); }},
        {"zero", [](uint32_t) { return 0u; }},
        {"wide", [](uint32_t) { return 0x12345678u; }},
        {"a", [](uint32_t l) { return l + 5; }},
        {"b", [](uint32_t l) { return l + 5; }},
        {"c", [](uint32_t l) { return l - 5; }},
        {"d", [](uint32_t l) { return l & 6; }},
        {"e", [](uint32_t l) { return l ^ 0x55; }},
        {"h", [](uint32_t l) { return l >> 1; }},
        {"w", [](uint32_t l) { return l + 0x12345678u; }},
        {"w2", [](uint32_t l) { return l - 0x12345678u; }},
        {"v", [](uint32_t l) { return l + 100; }},
        {"v2", [](uint32_t l) { return l & 100; }},
        {"n", [](uint32_t l) { return ~l; }},
        {"va", [](uint32_t) { return 100u + 0x40000000u; }},
        {"vb", [](uint32_t) { return 97u; }},
        {"vc", [](uint32_t) { return 100u | 0xF0u; }},
        {"sel", [&](uint32_t l) { return x(l) < 1.5f ? 1u : 0u; }},
    };
    for (const auto& [name, value] : expected) {
        require_lanes(machine, number_of(kernel.register_names, name), value, "%" + name);
    }

    // Items as words: the same kernel in the explicit forms.
    const auto sugared = compile(R"(
        sread %x, LANE_ID   // the lane
        umov  %u, 100       /* a uniform value */
        add   %a, %x, 5
        add   %b, 5, %x
        sub   %c, %x, 5
        and   %d, 6, %x
        or    %e, %x, 9
        xor   %f, %x, 0x55
        shl   %g, %x, 3
        shr   %h, %x, 1
        add   %v, %u, %x
        xor   %v2, %u, %x
        uadd  %ua, 3, %u
        usub  %ub, %u, 3
        ushl  %uc, %u, 2
        and   %i, %x, 0xFFFFFF00
        xor   %j, %x, 0xFFFFFFFF
        add   %k, %x, 0xFFFFFFFF
        sub   %l, %x, 0xFFFFFFFF
    )", profile);
    const auto explicit_forms = compile(R"(
        sread %x, LANE_ID   ; the lane
        umov  %u, 100       ; a uniform value
        addi  %a, %x, 5
        addi  %b, %x, 5
        addi  %c, %x, -5
        andi  %d, %x, 6
        ori   %e, %x, 9
        xori  %f, %x, 0x55
        shli  %g, %x, 3
        shri  %h, %x, 1
        add   %v, %x, %u
        xor   %v2, %x, %u
        uaddi %ua, %u, 3
        uaddi %ub, %u, -3
        ushli %uc, %u, 2
        andi  %i, %x, -256
        xori  %j, %x, -1
        addi  %k, %x, -1
        addi  %l, %x, 1
    )", profile);
    require(sugared.words == explicit_forms.words, "the integer spellings do not compile to the explicit forms' words");

    // A constant's register is chosen per site, among those free there.
    std::string many = "sread %x, LANE_ID\n";
    for (int k = 0; k < 300; ++k) many += "fmul %x, %x, " + std::to_string(k) + ".5\n";
    (void)compile(many + "halt\n", profile);
    std::string phases = "sread %x, LANE_ID\n";
    for (const char* phase : {"a", "b"}) {
        for (int k = 0; k < 16; ++k) phases += "umov %" + std::string(phase) + std::to_string(k) + ", " + std::to_string(k) + "\n";
        phases += std::string("fmax %x, %x, ") + (phase[0] == 'a' ? "0.0" : "1.0") + "\n";
        for (int k = 1; k < 16; ++k) {
            phases += "uadd %" + std::string(phase) + "0, %" + phase + "0, %" + phase + std::to_string(k) + "\n";
        }
        phases += "ur2r %" + std::string(phase) + "_out, %" + phase + "0\n";
    }
    (void)compile(phases + "halt\n", profile);
    // A constant site no path reaches still gets a register.
    (void)compile(".reg %v<8>\nmov %v0, 1.0\nmov %v3, 2.0\nbra.uni END\nfma %res, %v0, 1.5, %v3\nEND:\nhalt\n", profile);

    // A uniform name written further down is swapped out of the first slot.
    const auto later = nanosm::compile_qtx(R"(
        bra.uni INIT
BODY:   add   %v, %u, %x
        fmul  %w, %s, %y
        halt
INIT:   umov  %u, 7
        umov  %s, 2.0
        sread %x, LANE_ID
        mov   %y, 1.5
        bra.uni BODY
    )", profile);
    for (const auto opcode : {nanosm::Opcode::add, nanosm::Opcode::fmul}) {
        const auto found = std::find_if(later.instructions.begin(), later.instructions.end(),
            [&](const nanosm::Instruction& inst) { return inst.opcode == opcode; });
        require(found != later.instructions.end() && found->src1_uniform && found->text.find(", ur") != std::string::npos,
            "a uniform first source written further down was not swapped into the second");
    }
}

// What a constant cannot be: the first source where the sources do not commute, fma's addend,
// beside another constant, a shift count out of range. And a constant needs a uniform register
// the file must have room for.
TEST(Registers, constant_operand_refusals) {
    const std::string mov = "; mov puts a constant in a vector register for every other place";
    qtx_refused("sread %x, LANE_ID\nsub %y, 5, %x\nhalt\n",
        "line 2: 'sub %y, 5, %x' reads the constant 5 as its first source; sub takes a constant only as its second "
        "source (sub d, x, 5)" + mov, "sub with the constant first");
    qtx_refused("sread %x, LANE_ID\nshl %y, 2, %x\nhalt\n",
        "line 2: 'shl %y, 2, %x' reads the constant 2 as its first source", "shl with the operands exchanged");
    qtx_refused("sread %x, LANE_ID\nfadd %y, 1.5, %x\nhalt\n",
        "line 2: 'fadd %y, 1.5, %x' reads the constant 1.5 as its first source; fadd takes a constant only as its "
        "second source", "a float literal first in fadd");
    qtx_refused("sread %x, LANE_ID\nsetp.lt.f32 p0, 0.0, %x\nhalt\n", "reads the constant 0.0 as its first source",
        "a float literal first in setp.f32");
    qtx_refused("sread %x, LANE_ID\nfma %y, %x, %x, 1.0\nhalt\n",
        "line 2: 'fma %y, %x, %x, 1.0' reads the constant 1.0 as its addend; fma takes a constant only as a "
        "multiplicand", "a float literal as fma's addend");
    qtx_refused("sread %x, LANE_ID\nadd %y, 5, 6\nhalt\n", "reads two constants, 5 and 6", "two constants");
    // A constant shift count out of range is refused however it is spelt.
    qtx_refused("sread %x, LANE_ID\nshl %y, %x, 32\nhalt\n",
        "line 2: 'shl %y, %x, 32' shifts by 32, and a constant shift count is 0 .. 31", "shl by 32");
    qtx_refused("sread %x, LANE_ID\nshri %y, %x, -1\nhalt\n", "shifts by -1", "shri by -1");
    qtx_refused("umov %u, 1\nushr %v, %u, 0xffffffff\nhalt\n", "shifts by 0xffffffff", "ushr by a wide word");
    // A constant multiplicand takes no vector bank, and a diagnostic quotes the line as written.
    const auto no_copy = nanosm::compile_qtx(
        ".reg %v<8>\nmov %v0, 1.0\nmov %v3, 2.0\nfma %res, %v0, 1.5, %v3\nhalt\n", canonical_profile());
    require(no_copy.copies == 0 && no_copy.warnings.empty(), "fma with a float constant got a copy or warning");
    qtx_refused("mov %a, 1.0\nfma %res, %a, 1.5, %missing\nhalt\n",
        "line 2: %missing is read here ('fma %res, %a, 1.5, %missing') and never written",
        "a diagnostic quotes a rewritten constant line as written");
    // Hand assembly keeps its own rule: a uniform register only second, but for fma.
    expect_error([] { (void)nanosm::assemble_asm(hand_asm(canonical_profile(), "add r1, ur0, r0\nhalt"),
                          canonical_profile()); },
        {"as its first source"}, "a uniform first source in assembly");
    qtx_refused("sread %x, LANE_ID /* never closed\nhalt\n", "line 1: a /* comment has no */", "an open comment");
    // The uniform file is full across the line whose constant needs one more register.
    std::string full;
    for (int k = 0; k < 32; ++k) full += "umov %k" + std::to_string(k) + ", " + std::to_string(k) + "\n";
    full += "sread %x, LANE_ID\nfmul %y, %x, 1.5\n";
    for (int k = 1; k < 32; ++k) full += "uadd %k0, %k0, %k" + std::to_string(k) + "\n";
    qtx_refused(full + "halt\n",
        "line 34: no uniform register is left for the constant 1.5, which this line reads from a uniform register",
        "a constant with the uniform file full");
}

// A masked mov of a constant the immediate does not hold: the umov runs
// unmasked, the ur2r under the mask, so the other lanes keep their value.
TEST(Registers, masked_wide_mov) {
    const auto& profile = canonical_profile();
    const std::string source = "sread %x, LANE_ID\nmov %m, 7\nsetp.lt.u32 p1, %x, 5\n@p1 mov %m, 1.5\nhalt\n";
    const auto program = nanosm::compile_qtx(source, profile);
    for (const auto& inst : program.instructions) {
        if (inst.opcode == nanosm::Opcode::umovi) require(!nanosm::has_write_mask(inst), "the umov took the mask");
        if (inst.opcode == nanosm::Opcode::ur2r) require(nanosm::has_write_mask(inst), "the ur2r lost the mask");
    }
    const auto kernel = compile(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    require_lanes(machine, number_of(kernel.register_names, "m"),
        [](uint32_t lane) { return lane < 5 ? nanosm::float_bits(1.5f) : 7u; }, "%m after the masked mov");
}

// More vector, uniform and predicate names than a register field can number compile and run
// cleanly when the values held at once fit the register files.
TEST(Registers, virtual_names_exceed_8bit_cap) {
    const auto& profile = canonical_profile();
    std::string source = "sread %lane, LANE_ID\nmov %sum, 0\numov %usum, 0\n";
    for (int i = 0; i < 300; ++i) {
        const auto n = std::to_string(i);
        source += "addi %v" + n + ", %lane, " + n + "\n";
        source += "add  %sum, %sum, %v" + n + "\n";
        source += "umov %u" + n + ", " + n + "\n";
        source += "uadd %usum, %usum, %u" + n + "\n";
        source += "setp.eq.u32 %p_" + n + ", %lane, 0\n";
        source += "@%p_" + n + " addi %sum, %sum, 1\n";
    }
    source += "halt\n";
    const auto kernel = compile(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    const uint32_t tri = 300u * 299u / 2u;
    require_lanes(machine, number_of(kernel.register_names, "sum"),
        [&](uint32_t lane) { return 300u * lane + tri + (lane == 0 ? 300u : 0u); },
        "sum across the virtual vector and predicate names");
    require_eq(machine.read_ureg(0, number_of(kernel.register_names, "usum")), tri,
        "sum across the virtual uniform names");
}

// A label after the last halt stays at the end of the program when bank copies add instructions
// before it.
TEST(Registers, trailing_label_after_copies) {
    auto narrow = canonical_profile();
    narrow.rf_read_window_cycles = 2;
    const std::string source =
        ".reg %v<8>\n"
        "mov %v0, 1.0\n"
        "mov %v3, 2.0\n"
        "mov %v6, 3.0\n"
        "fma %t, %v0, %v3, %v6\n"
        "halt\n"
        "END:\n";
    const auto program = nanosm::compile_qtx(source, narrow);
    require(program.copies > 0, "expected a bank-conflict copy for the same-bank fma");
    const auto end_label = std::find_if(program.labels.begin(), program.labels.end(),
        [](const nanosm::AssemblyLabel& l) { return l.name == "END"; });
    require(end_label != program.labels.end(), "END label missing");
    require_eq(end_label->instruction_index, program.instructions.size(),
        "trailing label moved inside the instruction stream after copies");
    const auto text = nanosm::emit_asm(program);
    require(text.find("END:") == std::string::npos, "trailing END: label emitted before the end:\n" + text);
    (void)nanosm::assemble_asm(text, narrow);
}

// Scheduled assembly keeps immediates as the author wrote them (names, floats,
// section addresses, expressions) wherever qtxas parses the same spelling back,
// and round-trips cleanly through assemble_asm.
TEST(Registers, asm_preserves_written_immediates) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        .param u32 OUT
        .param desc QDESC
        .mbar FULL[2], expect 1
        .shmem TILE, rows=64, cols=16, elem=2
        .tmem ACC, rows=64, cols=64
        .equ BIG, 0x12345678
        .equ STEP, 16
        .equ SHIFT, 2
        .equ PAR, 0
        .ureg %c<2>

        ld.param.u32 %out, [OUT]
        umov %big, BIG
        umov %flt, 1.5
        umov %bar, FULL[0]
        umov %tile, TILE
        umov %acc, ACC
        umov %c0, 0
        umov %c1, 0
        mov  %a, STEP
        mov  %z, 0.0
        mov  %m1, 0xFFFFFFFF
        mov  %w, BIG
        add  %b, %a, STEP
        add  %c, STEP, %a
        sub  %d, %a, STEP
        add  %e, %a, 0xFFFFFFFF
        shl  %f, %a, SHIFT
        add  %g, %a, BIG
        fadd %h, %a, 1.5
        uadd %u1, STEP, %big
        usub %u2, %big, STEP
        setp.lt.u32 p0, %a, STEP
        usetp.eq.u32 p1, %u1, STEP
        sts  [%a + STEP], %b
        lds  %r, [%a - STEP]
        mbar.arrive.expect_tx [%bar], TILE.bytes
        mbar.test_wait p2, [%bar], PAR
        tma.load.2d [%tile], [QDESC, %c0], [%bar]
        mma.async.init.m64n64k8 [%acc], [%tile, TILE.row_bytes], [%tile]
        acc.ld %k, [%acc, ACC.row_words]
        halt
    )";
    const auto program = nanosm::compile_qtx(source, profile);
    const auto text = nanosm::emit_asm(program);
    for (const char* expected : {
             ", OUT {",
             ", BIG {",
             ", 1.5 {",
             ", FULL[0] {",
             ", TILE {",
             ", ACC {",
             ", STEP {",
             ", SHIFT {",
             " + STEP],",
             " - STEP] {",
             ", TILE.bytes {",
             ", PAR {",
             "[QDESC, ur",
             ", TILE.row_bytes], [ur",
             ", ACC.row_words] {",
         }) {
        require(text.find(expected) != std::string::npos,
            std::string("emitted assembly did not preserve '") + expected + "':\n" + text);
    }
    require(text.find("mov r") != std::string::npos, "expected mov instruction:\n" + text);
    require(text.find(", 0.0 {") == std::string::npos, "un-round-trippable float immediate on mov:\n" + text);
    require(text.find("0xFFFFFFFF") == std::string::npos, "un-round-trippable wrapped immediate:\n" + text);
    const auto assembled = nanosm::assemble_asm(text, profile);
    const auto direct = nanosm::compile_and_assemble(source, profile);
    require(assembled.words == direct.words, "round-tripped assembly words differ");
}

// A symbol name shaped like a physical register (r<digits>, ur<digits>, either
// case) or predicate (p0..p6, PT) is refused on every declaration kind in both
// QTX and hand assembly, naming the source line.
TEST(Registers, register_shaped_declarations_refused) {
    const auto& profile = canonical_profile();
    struct NameCase {
        std::string name;
        std::string kind_needle;
    };
    const std::vector<NameCase> names{
        {"ur0", "reads as a register"},
        {"UR1", "reads as a register"},
        {"r0", "reads as a register"},
        {"R3", "reads as a register"},
        {"p0", "reads as a predicate"},
        {"p6", "reads as a predicate"},
        {"PT", "reads as a predicate"},
    };
    const auto check_both = [&](const std::string& decl, const std::string& name, const std::string& needle,
                                const std::string& label) {
        const std::string qtx = "; line 1\n" + decl + "\nhalt\n";
        expect_error<nanosm::SimError>([&] { (void)nanosm::compile_qtx(qtx, profile); },
            {"line 2:", "'" + name + "'", needle}, "qtx " + label);
        const std::string as = hand_asm(profile, decl + "\nhalt\n");
        expect_error<nanosm::SimError>([&] { (void)nanosm::assemble_asm(as, profile); },
            {"line 2:", "'" + name + "'", needle}, "asm " + label);
    };

    for (const auto& [name, needle] : names) {
        check_both(".equ " + name + ", 0x12345678", name, needle, ".equ " + name);
        check_both(name + ": halt", name, needle, "label " + name);
        check_both(".param u32 " + name, name, needle, ".param " + name);
        check_both(".mbar " + name + ", expect 1", name, needle, ".mbar " + name);
        check_both(".data " + name + ", u32 1", name, needle, ".data " + name);
        check_both(".shmem " + name + ", bytes=64", name, needle, ".shmem " + name);
        check_both(".tmem " + name + ", rows=32, cols=64", name, needle, ".tmem " + name);
    }
    // Array declarations and early .equ used by a following directive.
    check_both(".mbar ur0[2], expect 1", "ur0", "reads as a register", ".mbar array ur0");
    check_both(".shmem R3[2], bytes=64", "R3", "reads as a register", ".shmem array R3");
    check_both(".tmem p0[2], rows=32, cols=64", "p0", "reads as a predicate", ".tmem array p0");
    expect_error<nanosm::SimError>([&] {
        (void)nanosm::compile_qtx(".equ ur0, 64\n.shmem BUF, bytes=ur0\nhalt\n", profile);
    }, {"line 1:", "'ur0'", "reads as a register"}, "early .equ ur0 before .shmem");

    // Similar names that are not registers or predicates stay allowed.
    const auto ok = nanosm::compile_and_assemble(
        ".equ r, 1\n.equ ur, 2\n.equ p7, 3\n.equ pt, 4\n.equ r0_val, 5\n.equ PT_mask, 6\n"
        "p7_lbl: mov %x, r0_val\nhalt\n", profile);
    require(!ok.words.empty(), "ordinary look-alike names failed to compile");
}

// A wide integer constant under an ordinary name survives qtxc -> emit_asm ->
// assemble_asm -> Machine::run() with the exact 32-bit value stored by every lane.
TEST(Registers, wide_constant_executes_exact_value) {
    const auto& profile = canonical_profile();
    const std::string source = R"(
        .equ BIG, 0x12345678
        umov  %seed, 19
        sread %lane, LANE_ID
        shli  %addr, %lane, 2
        mov   %out, BIG
        sts   [%addr], %out
        add   %sum, %lane, BIG
        sts   [%addr + 64], %sum
        halt
    )";
    const auto kernel = nanosm::compile_and_assemble(source, profile);
    nanosm::Machine machine(profile, kernel, launch_warps(1));
    machine.run();
    require_lanes(shmem_lanes(machine, 0), 0x12345678u, "mov wide constant");
    require_lanes(shmem_lanes(machine, 64), [](uint32_t lane) { return 0x12345678u + lane; }, "add wide constant");
}
