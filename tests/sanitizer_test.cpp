// The race sanitizer's ownership checks: shared memory and tmem owned by TMA commands, MMA
// commands and accumulator transfers, and row spacing.
#include "test_support.hpp"

using namespace nanosm_test;

namespace {

// A TMA command's setup: a descriptor for a plain tile of global memory, two completion mbars
// that expect it, a commit mbar, patterned shmem and gmem words, and `mbars` written over them.
nanosm::Launch tma_launch(const std::vector<std::pair<uint32_t, nanosm::MbarState>>& mbars = {}) {
    auto launch = launch_warps(1);
    auto& shmem = image_bytes(launch.test_shmem, 8200);
    auto& gmem = image_bytes(launch.gmem_image, 2048);
    for (uint32_t i = 0; i < 256; ++i) {
        write_u32(shmem, 4 * i, 3 * i + 1);
        write_u32(gmem, 4 * i, 5 * i + 2);
    }
    write_tma_descriptor(shmem, 4096, plain_tma_1d(256));
    write_mbar(shmem, 4160, mbar_state(1, 0, 1024));
    write_mbar(shmem, 4168, mbar_state(1, 0, 1024));
    write_mbar(shmem, 8192, mbar_state(1, 1));
    for (const auto& [address, state] : mbars) write_mbar(shmem, address, state);
    return launch;
}

// The setup of a clipped swizzle64 store: a two-row source tile stored to a tensor one row
// tall, and a swizzle64 load with another row spacing to write into the source before it.
nanosm::Launch tma_store_spacing_launch() {
    auto launch = launch_warps(1);
    auto& shmem = image_bytes(launch.test_shmem, 1152);
    auto& gmem = image_bytes(launch.gmem_image, 384);
    std::fill(shmem.begin() + 1024, shmem.end(), 0x61);
    std::fill(gmem.begin(), gmem.begin() + 64, 0x34);
    std::fill(gmem.begin() + 256, gmem.end(), 0xcc);
    nanosm::TmaDescriptor spaced; // the load's: rows half as long as the store's
    spaced.dimensions = {8, 2, 1, 1};
    spaced.strides = {8, 0, 0};
    spaced.tile_length = 8;
    spaced.tile_rows = 2;
    spaced.layout = nanosm::TileLayout::swizzle64;
    write_tma_descriptor(shmem, 0, spaced);
    nanosm::TmaDescriptor clipped; // the store's: a two-row tile of a one-row tensor
    clipped.base = 256;
    clipped.dimensions = {16, 1, 1, 1};
    clipped.strides = {16, 0, 0};
    clipped.tile_length = 16;
    clipped.tile_rows = 2;
    clipped.layout = nanosm::TileLayout::swizzle64;
    write_tma_descriptor(shmem, 64, clipped);
    write_mbar(shmem, 128, mbar_state(1, 0, 64));
    write_mbar(shmem, 136, mbar_state(1, 0, 128));
    return launch;
}

std::string tma_store_spacing_program(uint32_t load_at, int32_t store_y) {
    return tma_operands_asm(1, load_at, 3, 128, 8, {0, 0}) + "tma.load.2d [ur1], [0, ur8], [ur3]\n" +
        wait_on("ur3", "LOADED") + tma_operands_asm(2, 1024, 4, 136, 10, {0, store_y}) +
        "tma.store.2d [64, ur10], [ur2], [ur4]\n" + wait_on("ur4", "STORED") + "halt\n";
}

// The number right after `key` in a PANIC text (a pc).
uint32_t number_after(const std::string& text, const std::string& key) {
    const auto at = text.find(key);
    require(at != std::string::npos, "no '" + key + "' in: " + text);
    return static_cast<uint32_t>(std::stoul(text.substr(at + key.size())));
}

} // namespace

// Shared-memory ranges owned by a TMA store, a TMA load and an MMA command: a conflicting
// access PANICs when it is accepted, two readers do not conflict, and a wait on the owner's
// completion orders the access.
TEST(Sanitizer, sanitizer_tma_and_mma_accept_conflicts) {
    const auto& profile = canonical_profile();
    const std::string store_source = tma_operands_asm(10, 0, 4, 4160, 8) + "tma.store.1d [4096, ur8], [ur10], [ur4]\n";
    const std::string stage = "sread r20, LANE_ID\nshli r20, r20, 2\nmov r21, 7\nsts [r20], r21\nhalt\n";
    const std::string load_destination = tma_operands_asm(10, 0, 4, 4160, 8) +
        "sread r20, LANE_ID\nshli r20, r20, 2\ntma.load.1d [ur10], [4096, ur8], [ur4]\n";
    const std::string mma_header = "umov ur0, 0\numov ur1, 1024\numov ur2, 0\n";
#if NANOSM_SANITIZER
    // A deeper queue lets a command wait behind an unfired commit.
    auto deep_queue = canonical_profile();
    deep_queue.mma_queue_commands = 4;
    nanosm::validate_device_profile(deep_queue);
    const auto sts_into_stage = [](uint32_t address) {
        return "umov ur0, 0\numov ur1, 1024\numov ur2, 2048\numov ur3, 3072\numov ur4, 8192\numov ur5, 0\n"
               "mma.async.init.m64n64k8 [ur5], [ur0], [ur1]\nmma.commit [ur4]\nmma.async.m64n64k8 [ur5], [ur2], [ur3]\n"
               "sread r20, LANE_ID\nshli r20, r20, 2\naddi r20, r20, " + std::to_string(address) +
            "\nmov r21, 0\nsts [r20], r21\nhalt\n";
    };
    struct Race {
        std::string what;
        const nanosm::DeviceProfile* profile;
        std::string kernel;
        std::vector<std::string> needles;
    };
    const std::vector<Race> races{
        {"sts into a live TMA store source", &profile, store_source + stage,
            {"shmem race: sts writes 16 words, bytes [0, 64)", "tma store #0",
                "read-owner of its source [0, 1024) until its last source read", "wait the TMA completion mbar [4160]",
                "inst='sts"}},
        {"sts into a queued MMA's stage", &deep_queue, sts_into_stage(2048),
            {"sts writes 16 words, bytes [2048, 2112)", "mma.async #3 [queued]", "read-owner of its A operand [2048, 3072)",
                "until its final operand read", "wait the mbar of an mma.commit that warp 0 issues after it first"}},
        {"sts into an active MMA's stage", &deep_queue, sts_into_stage(0),
            {"sts writes 16 words, bytes [0, 64)", "mma.async #1 [fetching]", "read-owner of its A operand [0, 1024)",
                "wait the mbar of an mma.commit that warp 0 issues after it first"}},
        {"lds from a pending TMA load destination", &profile, load_destination + "lds r21, [r20]\nhalt\n",
            {"shmem race: lds reads 16 words, bytes [0, 64)", "tma load #0",
                "write-owner of its destination [0, 1024) until its last shmem write commits",
                "wait the TMA completion mbar [4160]"}},
        {"a TMA load over an active MMA operand", &profile,
            mma_header + tma_operands_asm(10, 0, 11, 4160, 8) +
                "mma.async.init.m64n64k8 [ur2], [ur0], [ur1]\ntma.load.1d [ur10], [4096, ur8], [ur11]\nhalt\n",
            {"shmem race: tma load #0 destination bytes [0, 1024)", "owned by mma.async #1 [fetching]",
                "A operand [0, 1024)", "wait the mbar of an mma.commit that warp 0 issues after it first",
                "inst='tma.load.1d [ur10], [4096, ur8], [ur11]"}},
        {"an MMA over a pending TMA load destination", &profile,
            mma_header + tma_operands_asm(10, 1024, 11, 4168, 8) +
                "tma.load.1d [ur10], [4096, ur8], [ur11]\nmma.async.init.m64n64k8 [ur2], [ur0], [ur1]\nhalt\n",
            {"shmem race: mma.async #1 B operand bytes [1024, 2048)", "owned by tma load #0",
                "wait the TMA completion mbar [4168]"}},
        // Both commands' buffer and coordinate registers are ur10 and ur8.
        {"a TMA store of a pending TMA load destination", &profile,
            tma_operands_asm(10, 0, 11, 4160, 8) +
                "umov ur12, 4168\ntma.load.1d [ur10], [4096, ur8], [ur11]\ntma.store.1d [4096, ur8], [ur10], [ur12]\nhalt\n",
            {"shmem race: tma store #1 source bytes [0, 1024)", "owned by tma load #0",
                "wait the TMA completion mbar [4160]"}},
    };
    for (const auto& race : races) {
        const auto message = panic_of(*race.profile, compile(race.kernel, *race.profile), tma_launch(), race.what);
        for (const auto& needle : race.needles)
            require(message.find(needle) != std::string::npos, race.what + ": diagnostic lacks '" + needle + "': " + message);
    }
#endif

    nanosm::Machine waited_store(profile, compile(store_source + wait_on("ur4") + stage), tma_launch());
    waited_store.run(20000);
    for (uint32_t i = 0; i < 256; ++i)
        require(waited_store.read_gmem_u32(4 * i) == 3 * i + 1, "the waited store captured a late sts");
    require(waited_store.read_shmem_u32(0) == 7, "the waited sts did not execute");

    nanosm::Machine waited_load(profile, compile(load_destination + wait_on("ur4") + "lds r21, [r20]\nhalt\n"), tma_launch());
    waited_load.run(20000);
    require_lanes(waited_load, 21, [](uint32_t lane) { return 5 * lane + 2; }, "the waited lds");

    // Two readers: a TMA store of an MMA operand stage is legal.
    nanosm::Machine readers(profile, compile(mma_header + tma_operands_asm(10, 1024, 4, 4168, 8) +
        "mma.async.init.m64n64k8 [ur2], [ur0], [ur1]\ntma.store.1d [4096, ur8], [ur10], [ur4]\n" + wait_on("ur4") +
        "halt\n"), tma_launch());
    readers.run(20000);
}

// A shared-memory access issued after an engine command and still on its way to the RAM at
// the command's accept: the PANIC names both and the wait that orders them, not fence.sh. An
// access issued before the command and not at the RAM yet is told to use fence.sh.
TEST(Sanitizer, an_access_issued_after_an_engine_command) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    const std::string lanes = "sread r20, LANE_ID\nshli r20, r20, 2\nmov r21, 7\n";
    const std::string mma_operands = "umov ur0, 0\numov ur1, 1024\numov ur2, 0\n";
    struct Later {
        std::string what;
        std::string kernel;
        std::vector<std::string> needles;
    };
    const std::vector<Later> later{
        {"an sts into a matmul's A operand after its mma.async",
            lanes + mma_operands + "mma.async.init.m64n64k8 [ur2], [ur0], [ur1]\nsts [r20], r21\nhalt\n",
            {"reason=shmem race: sts writes 16 words, bytes [0, 64) owned by mma.async #1 [queued] (warp 0 pc ",
                "read-owner of its A operand [0, 1024) until its final operand read); wait the mbar of an "
                "mma.commit that warp 0 issues after it first inst='sts [r20], r21"}},
        {"an sts into a TMA store's source after it",
            lanes + tma_operands_asm(10, 0, 4, 4160, 8) + "tma.store.1d [4096, ur8], [ur10], [ur4]\nsts [r20], r21\n" +
                wait_on("ur4") + "halt\n",
            {"reason=shmem race: sts writes 16 words, bytes [0, 64) owned by tma store #0 (warp 0 pc ",
                "read-owner of its source [0, 1024) until its last source read); wait the TMA completion mbar "
                "[4160] first inst='sts [r20], r21"}},
        {"an sts into a TMA load's destination after it",
            lanes + tma_operands_asm(10, 0, 4, 4160, 8) + "tma.load.1d [ur10], [4096, ur8], [ur4]\nsts [r20], r21\n" +
                wait_on("ur4") + "halt\n",
            {"reason=shmem race: sts writes 16 words, bytes [0, 64) owned by tma load #0 (warp 0 pc ",
                "write-owner of its destination [0, 1024) until its last shmem write commits); wait the TMA "
                "completion mbar [4160] first inst='sts [r20], r21"}},
    };
    for (const auto& row : later) {
        const auto message = panic_of(profile, compile(row.kernel, profile), tma_launch(), row.what);
        for (const auto& needle : row.needles) require_mentions(message, {needle}, row.what);
        require(message.find("fence.sh") == std::string::npos, row.what + ": advises fence.sh: " + message);
        require(number_after(message, " pc=") > number_after(message, "(warp 0 pc "),
            row.what + ": the PANIC does not name the later instruction: " + message);
    }
    const auto message = panic_of(profile,
        compile(mma_operands + lanes + "sts [r20], r21\nmma.async.init.m64n64k8 [ur2], [ur0], [ur1]\nhalt\n", profile),
        tma_launch(), "an sts into a matmul's A operand before its mma.async, no fence.sh");
    require_mentions(message, {"reason=missing fence.sh: mma.async #1 A operand bytes [0, 64) overlap this warp's "
        "earlier sts [r20], r21 (pc ", ", issued cycle ", "), whose write has not reached the RAM; issue fence.sh "
        "between them inst='mma.async.init.m64n64k8"}, "the earlier sts");
}

// Two TMA commands over one buffer, the second accepted while the first still owns it: a
// tma.load after a tma.store runs, and the store takes the old words. A load after a load, a
// store after a load, and a load after a swizzle64 store are races.
TEST(Sanitizer, tma_after_tma_over_one_buffer) {
    const auto& profile = canonical_profile();
    const auto launch = [] {
        auto result = tma_launch();
        auto& shmem = result.test_shmem.back().bytes;
        auto& gmem = result.gmem_image.back().bytes;
        for (uint32_t i = 0; i < 256; ++i) write_u32(gmem, 1024 + 4 * i, 7 * i + 3);
        write_tma_descriptor(shmem, 4224, plain_tma_1d(256, 1024));
        return result;
    };
    // ur4 is the first command's barrier, ur5 the second's.
    const auto pair = [](const std::string& first, const std::string& second) {
        return tma_operands_asm(10, 0, 4, 4160, 8) + "umov ur5, 4168\n" + first + "\n" + second + "\n" +
            wait_on("ur4", "FIRST") + wait_on("ur5", "SECOND") + "halt\n";
    };
    nanosm::Machine store_load(profile,
        compile(pair("tma.store.1d [4096, ur8], [ur10], [ur4]", "tma.load.1d [ur10], [4224, ur8], [ur5]"), profile),
        launch(), nanosm::TraceOptions{.timeline = true});
    store_load.run(20000);
    for (uint32_t i = 0; i < 256; ++i) {
        require_eq(store_load.read_gmem_u32(4 * i), 3 * i + 1, "the store's word " + std::to_string(i));
        require_eq(store_load.read_shmem_u32(4 * i), 7 * i + 3, "the load's word " + std::to_string(i));
    }
    const auto commands = events_named(store_load, "tma command");
    const auto source_reads = events_named(store_load, "tma store read");
    require(commands.size() == 2 && !source_reads.empty() &&
            commands[1].start_cycle < source_reads.back().start_cycle,
        "the load was accepted after the store's last source read; the test proves nothing");
#if NANOSM_SANITIZER
    struct Race {
        std::string what;
        std::string kernel;
        nanosm::Launch launch;
        std::string needle;
    };
    std::vector<Race> races;
    races.push_back({"a tma.load after a tma.load",
        pair("tma.load.1d [ur10], [4096, ur8], [ur4]", "tma.load.1d [ur10], [4224, ur8], [ur5]"), launch(),
        "reason=shmem race: tma load #1 destination bytes [0, 1024) owned by tma load #0"});
    races.push_back({"a tma.store after a tma.load",
        pair("tma.load.1d [ur10], [4096, ur8], [ur4]", "tma.store.1d [4224, ur8], [ur10], [ur5]"), launch(),
        "reason=shmem race: tma store #1 source bytes [0, 1024) owned by tma load #0"});
    races.push_back({"a tma.load after a swizzle64 tma.store",
        tma_operands_asm(2, 1024, 4, 136, 10, {0, 0}) + tma_operands_asm(1, 1024, 3, 128, 8, {0, 0}) +
            "tma.store.2d [64, ur10], [ur2], [ur4]\ntma.load.2d [ur1], [0, ur8], [ur3]\n" + wait_on("ur4", "STORED") +
            wait_on("ur3", "LOADED") + "halt\n",
        tma_store_spacing_launch(), "reason=shmem race: tma load #1 destination bytes [1024, 1088) owned by tma store #0"});
    for (auto& race : races) {
        require_mentions(panic_of(profile, compile(race.kernel, profile), std::move(race.launch), race.what),
            {race.needle}, race.what);
    }
#endif
}

// A barrier just made with mbar.init and used by a TMA command or an mma.commit with no
// fence.sh between them: a PANIC at the command's accept, whatever the barrier's bytes were
// before. With the fence both run, an arrival still on its way at the accept included.
TEST(Sanitizer, a_barrier_made_before_an_engine_command) {
    const auto& profile = canonical_profile();
    const auto launch = [](uint64_t stale) {
        auto result = tma_launch();
        write_u64(result.test_shmem.back().bytes, 4176, stale);
        return result;
    };
    const auto tma = [](bool fence) {
        return tma_operands_asm(10, 0, 4, 4176, 8) + "mbar.init [ur4], 1\n" + (fence ? "fence.sh\n" : "") +
            "mbar.arrive.expect_tx [ur4], 1024\ntma.load.1d [ur10], [4096, ur8], [ur4]\n" + wait_on("ur4") + "halt\n";
    };
    const auto commit = [](bool fence) {
        return std::string("umov ur4, 4176\nmbar.init [ur4], 1\n") + (fence ? "fence.sh\n" : "") + "mma.commit [ur4]\n" +
            wait_on("ur4") + "halt\n";
    };
    for (const uint64_t stale : {uint64_t{0}, uint64_t{1}}) {
        const auto with = " (stale word " + std::to_string(stale) + ")";
#if NANOSM_SANITIZER
        require_mentions(panic_of(profile, compile(tma(false), profile), launch(stale), "tma.load" + with),
            {"reason=missing fence.sh: tma load #0 barrier [4176, 4184) is made by this warp's earlier mbar.init "
             "[ur4], 1 (pc ", "whose write has not reached the RAM; issue fence.sh between them inst='tma.load.1d"},
            "tma.load" + with);
        require_mentions(panic_of(profile, compile(commit(false), profile), launch(stale), "mma.commit" + with),
            {"reason=missing fence.sh: mma.commit #", " barrier [4176, 4184) is made by this warp's earlier mbar.init "
             "[ur4], 1 (pc ", "issue fence.sh between them inst='mma.commit [ur4]"}, "mma.commit" + with);
#endif
        nanosm::Machine loaded(profile, compile(tma(true), profile), launch(stale), nanosm::TraceOptions{.timeline = true});
        loaded.run(20000);
        require_lanes(shmem_lanes(loaded, 0), [](uint32_t lane) { return 5 * lane + 2; }, "the fenced load" + with);
        // The RMWs in order: the init, the arrival, the load's complete_tx.
        const auto rmws = events_named(loaded, "mbar RMW");
        const auto commands = events_named(loaded, "tma command");
        require(rmws.size() == 3 && commands.size() == 1 &&
                rmws[1].start_cycle + rmws[1].duration_cycles > commands[0].start_cycle,
            "the arrival was at the RAM by the load's accept; the test proves nothing" + with);
        nanosm::Machine committed(profile, compile(commit(true), profile), launch(stale));
        committed.run(20000);
    }
}

// A barrier's read-modify-write inside an owned range is an access too: a warp's arrive on a
// barrier in a pending TMA load's destination, and a TMA's completion on a barrier in an
// operand that two queued matmuls still read.
TEST(Sanitizer, sanitizer_mbar_rmw_into_owned_range) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    auto message = panic_of(profile, compile(tma_operands_asm(10, 0, 11, 4160, 8) + R"(
        umov ur4, 512
        tma.load.1d [ur10], [4096, ur8], [ur11]
        mbar.arrive [ur4]
        halt
    )"), tma_launch({{512, mbar_state(2, 2)}}), "mbar.arrive inside a TMA load destination");
    require_mentions(message, {"shmem race: mbar.arrive writes mbar bytes [512, 520)", "tma load #0",
        "wait the TMA completion mbar [4160]", "warp=0"}, "SIMT RMW ownership race");
    message = panic_of(profile, compile(R"(
        umov ur0, 0
        umov ur1, 1024
        umov ur2, 0
    )" + tma_operands_asm(10, 2048, 11, 512, 8) + R"(
        mma.async.init.m64n64k8 [ur2], [ur0], [ur1]
        mma.async.m64n64k8 [ur2], [ur0], [ur1]
        tma.load.1d [ur10], [4096, ur8], [ur11]
        halt
    )"), tma_launch({{512, mbar_state(1, 0, 1024)}}), "engine complete_tx into an MMA operand stage");
    require_mentions(message, {"engine complete_tx writes mbar bytes [512, 520)",
        "read-owner of its A operand [0, 1024)", "source=engine"}, "engine RMW ownership race");
}

// tmem ownership in both directions: a matmul accepted over an acc.st or an acc.ld still at
// its result, a transfer over accepted matmul work, and an overlapping acc.ld and acc.st pair
// (hand assembly, no wait) each race. Transfers of disjoint rows run side by side.
TEST(Sanitizer, sanitizer_tmem_ownership_both_directions) {
    const auto& profile = canonical_profile();
    const std::string hand_header = R"(
        umov ur8, 0
        umov ur9, 0
        umov ur10, 1024
        umov ur11, 0
    )";
#if NANOSM_SANITIZER
    const std::string header = "umov ur0, 0\numov ur1, 1024\n" + hand_header;
    auto message = panic_of(profile, compile(header + R"(
        acc.st.v8 [ur8, 64], r16
        mma.async.init.m64n64k8 [ur9], [ur0], [ur1]
        halt
    )"), launch_warps(1), "MMA over an in-flight acc.st");
    require_mentions(message, {"tmem race: mma.async #1 on tmem 0 (64 words per row) rows [0, 64) cols [0, 64)",
        "acc.st #0", "write-owner of tmem 0 (64 words per row) rows [0, 16) cols [0, 8) until its final tmem write",
        "wait that transfer's depbar sb"}, "MMA vs acc.st");
    message = panic_of(profile, compile(header + R"(
        acc.ld.v8 r24, [ur8, 64]
        mma.async.init.m64n64k8 [ur9], [ur0], [ur1]
        halt
    )"), launch_warps(1), "MMA over an in-flight acc.ld");
    require_mentions(message, {"tmem race: mma.async #1 on tmem 0", "acc.ld #0",
        "read-owner of tmem 0 (64 words per row) rows [0, 16) cols [0, 8) until its final tmem read"}, "MMA vs acc.ld");
    message = panic_of(profile, compile(header + R"(
        mma.async.init.m64n64k8 [ur9], [ur0], [ur1]
        acc.ld.v8 r24, [ur8, 64]
        halt
    )"), launch_warps(1), "acc.ld over accepted MMA work");
    require_mentions(message, {"accumulator transfer of tmem 0 (64 words per row) rows [0, 16) cols [0, 8) "
        "races accepted MMA work: mma.async #1", "write-owner of tmem 0 (64 words per row) rows [0, 64) cols [0, 64) "
        "until its last result retires", "wait on the mma.commit mbar phase first"}, "acc.ld vs MMA");
    message = panic_of(profile, hand_assemble(hand_asm(profile, hand_header + R"(
        acc.st.v8 [ur8, 64], r16 {pred=PT, stall=0, set=sb0, wait=-}
        acc.ld.v8 r24, [ur8, 64] {pred=PT, stall=0, set=sb1, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
    )"), profile), launch_warps(1), "acc.ld over an in-flight acc.st");
    require_mentions(message, {"tmem race: acc.ld reads tmem 0 (64 words per row) rows [0, 16) cols [0, 8)",
        "overlapping acc.st #0", "wait that transfer's depbar sb"}, "acc.ld vs acc.st");
    message = panic_of(profile, hand_assemble(hand_asm(profile, hand_header + R"(
        acc.ld.v8 r24, [ur8, 64] {pred=PT, stall=0, set=sb1, wait=-}
        acc.st.v8 [ur8, 64], r16 {pred=PT, stall=0, set=sb0, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
    )"), profile), launch_warps(1), "acc.st over an in-flight acc.ld");
    require_mentions(message, {"tmem race: acc.st writes tmem 0 (64 words per row) rows [0, 16) cols [0, 8)",
        "overlapping acc.ld #0"}, "acc.st vs acc.ld");
#endif
    // Disjoint rows: the store writes some while the load reads others, never written.
    nanosm::Machine disjoint(profile, hand_assemble(hand_asm(profile, hand_header + R"(
        mov r16, 41
        acc.st.v8 [ur10, 64], r16 {pred=PT, stall=0, set=sb0, wait=-}
        acc.ld.v8 r24, [ur8, 64] {pred=PT, stall=0, set=sb1, wait=-}
        halt {pred=PT, stall=0, set=-, wait=sb0|sb1}
    )"), profile), launch_warps(1));
    disjoint.run(2000);
    for (uint32_t j = 0; j < 8; ++j) {
        require_lanes(disjoint, 24 + j, 0, "the disjoint acc.ld (the concurrent store's rows are not its own)");
    }
    require_lanes([&](uint32_t lane) {
        return disjoint.tmem_word(static_cast<uint32_t>(nanosm::tmem_physical_word(1024 + 64 * lane, 64)));
    }, 41, "the concurrent acc.st's row 16 + lane");
}

// tmem pointers alias: a transfer through another pointer that names some of a running
// matmul's words races it, and transfers that touch none of its words run beside it.
TEST(Sanitizer, sanitizer_tmem_race_by_words) {
    const auto& profile = canonical_profile();
    const auto launch = [] {
        auto result = launch_warps(1);
        image_bytes(result.test_shmem, 4096);
        return result;
    };
    const std::string header = R"(
        umov ur0, 0
        umov ur1, 1024
        umov ur9, 2048
        sread r16, LANE_ID
        umov ur10, 0
        acc.st [ur10, 64], r16
        umov ur10, 1024
        acc.st [ur10, 64], r16
        mma.async.init.m32n64k8 [ur9], [ur0], [ur1]
    )";
#if NANOSM_SANITIZER
    const auto message = panic_of(profile, compile(header + R"(
        umov ur12, 3072
        acc.ld.v8 r24, [ur12, 64]
        halt
    )"), launch(), "acc.ld through another pointer into rows an m32 matmul writes");
    require_mentions(message, {"accumulator transfer of tmem 3072 (64 words per row) rows [0, 16) cols [0, 8) "
        "races accepted MMA work: mma.async #1", "write-owner of tmem 2048 (64 words per row) rows [0, 32) cols [0, 64)",
        "wait on the mma.commit mbar phase first"}, "a transfer over a matmul's words through another pointer");
#endif
    nanosm::Machine clean(profile, compile(header + R"(
        umov ur12, 0
        acc.ld r24, [ur12, 64]
        umov ur12, 1024
        acc.ld r25, [ur12, 64]
        halt
    )"), launch());
    clean.run(20000);
    for (const uint32_t reg : {24u, 25u}) {
        require_lanes(clean, reg, [](uint32_t lane) { return lane; }, "a transfer beside a running matmul");
    }
}

// Row spacing in shared memory: a matmul that reads a TMA-loaded swizzle64 tile with another
// row spacing than the load's PANICs. With the load's it runs, and so it does with the other
// one after sts over the words it reads.
TEST(Sanitizer, sanitizer_row_spacing_shmem) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    const auto launch = [] {
        auto result = launch_warps(1);
        auto& shmem = image_bytes(result.test_shmem, 9344);
        auto& gmem = image_bytes(result.gmem_image, 8192);
        for (uint32_t i = 0; i < 4096; ++i) write_u16(gmem, 2 * i, 0x3c00);
        nanosm::TmaDescriptor descriptor;
        descriptor.element_bytes = 2;
        descriptor.dimensions = {64, 64, 1, 1};
        descriptor.strides = {64, 0, 0};
        descriptor.tile_length = 64;
        descriptor.tile_rows = 64;
        descriptor.layout = nanosm::TileLayout::swizzle64;
        write_tma_descriptor(shmem, 9280, descriptor);
        write_mbar(shmem, 9216, mbar_state(1, 0, 8192));
        return result;
    };
    const std::string load = tma_operands_asm(10, 0, 4, 9216, 8, {0, 0}) + "tma.load.2d [ur10], [9280, ur8], [ur4]\n" +
        wait_on("ur4", "LANDED");
    const auto matmul = [](uint32_t spacing) {
        return mma_kernel({.b = 8192, .a_spacing = spacing, .mbar = 9224});
    };
    const auto message = panic_of(profile, compile(load + matmul(64)), launch(),
        "a matmul reading a TMA-loaded tile with another row spacing than the load's");
    require_mentions(message, {"row spacing mismatch: mma.async #1 A operand reads shmem byte 0",
        "with rows 64 bytes apart, but a TMA load into a swizzle64 tile wrote it with rows 128 bytes apart"},
        "shmem row spacing mismatch");
    for (const auto& clean : {load + matmul(128), load + R"(
            sread r20, LANE_ID
            shli r20, r20, 2
            mov r21, 0
        HAND:
            sts [r20], r21
            addi r20, r20, 64
            setp.lt.u32 p1, r20, 4096
            @p1 bra.uni HAND
            fence.sh
        )" + matmul(64)}) {
        nanosm::Machine machine(profile, compile(clean), launch());
        machine.run(50000);
    }
}

// Row spacing in tensor memory: an acc.ld with another row length than the acc.st that wrote
// its words PANICs, and with the same one it reads back what was stored.
TEST(Sanitizer, sanitizer_row_spacing_tmem) {
    const auto& profile = canonical_profile();
    const auto program = [](uint32_t spacing) {
        return "umov ur8, 0\nsread r16, LANE_ID\nacc.st [ur8, 64], r16\nacc.ld r24, [ur8, " + std::to_string(spacing) +
            "]\nhalt\n";
    };
#if NANOSM_SANITIZER
    const auto message = panic_of(profile, compile(program(32)), launch_warps(1),
        "acc.ld with another row length than the acc.st that wrote its words");
    require_mentions(message, {"row spacing mismatch: acc.ld reads tmem word",
        "with rows 32 words apart, but an acc.st wrote it with rows 64 words apart"}, "tmem row spacing mismatch");
#endif
    nanosm::Machine machine(profile, compile(program(64)), launch_warps(1));
    machine.run(20000);
    require_lanes(machine, 24, [](uint32_t lane) { return lane; }, "acc.ld with the acc.st's spacing");
}

// A swizzle64 TMA store is not checked on rows it does not read: a clipped store and a wholly
// out-of-range one run clean and write what they should. A mismatch in the row the store
// reads still PANICs.
TEST(Sanitizer, sanitizer_tma_store_spacing_unread_rows) {
    const auto& profile = canonical_profile();
    for (const int32_t y : {0, 1}) {
        nanosm::Machine machine(profile, compile(tma_store_spacing_program(1088, y)), tma_store_spacing_launch());
        machine.run(20000);
        for (uint32_t byte = 256; byte < 384; ++byte) {
            const uint8_t expected = y == 0 && byte < 320 ? 0x61 : 0xcc;
            require(machine.gmem()[byte] == expected,
                "clipped store (y = " + std::to_string(y) + "): gmem byte " + std::to_string(byte));
        }
    }
#if NANOSM_SANITIZER
    const auto message = panic_of(profile, compile(tma_store_spacing_program(1024, 0)), tma_store_spacing_launch(),
        "a swizzle64 store reading a row written with another spacing");
    require_mentions(message, {"row spacing mismatch: tma store #", "(swizzle64 source) reads shmem byte 10",
        "with rows 64 bytes apart, but a TMA load into a swizzle64 tile wrote it with rows 32 bytes apart",
        "tma.store.2d"}, "tma store row spacing mismatch");
#endif
}

// The sanitizer's MMA operand spans come from the command's shape: an sts into the rows of a
// taller object that a half-height command does not read is quiet, and one inside its span
// PANICs.
TEST(Sanitizer, operand_span_follows_the_shape) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    const auto program = [](uint32_t sts_base) {
        return "umov ur0, 0\numov ur1, 2048\numov ur4, 8192\numov ur2, 4096\nmbar.init [ur4], 1\n"
               "sread r20, LANE_ID\nshli r20, r20, 2\nmov r21, 0\n"
               "mma.async.init.m32n64k8 [ur2], [ur0], [ur1]\n"
               "sts [r20 + " + std::to_string(sts_base) + "], r21\n"
               "mma.commit [ur4]\n" + wait_on("ur4") + "halt\n";
    };
    nanosm::Machine quiet(profile, compile(program(512), profile), launch_warps(1));
    quiet.run(20000);
    const auto message = panic_of(profile, compile(program(256), profile), launch_warps(1),
        "an sts into an m32 command's A rows");
    require_mentions(message, {"mma.async #1", "A operand [0, 512)"}, "m32 operand span");
}

// The tmem pointer rule is the sanitizer's PANIC: a pointer at a row the rule does not allow,
// a vector transfer whose columns leave the row, a matmul result not at column 0.
TEST(Sanitizer, tmem_pointer_rule_panics) {
    NANOSM_EXPECTS_SANITIZER_PANIC();
    const auto& profile = canonical_profile();
    nanosm::Machine row(profile, compile("umov ur8, 128\nacc.ld.v8 r16, [ur8, 64]\nhalt\n", profile), launch_warps(1));
    expect_panic(row, {"acc.ld.v8: tmem pointer 128 with 64 words per row is row 2 column 0"}, "a pointer at row 2");
    nanosm::Machine columns(profile, compile("umov ur8, 60\nacc.st.v8 [ur8, 64], r16\nhalt\n", profile), launch_warps(1));
    expect_panic(columns, {"the 8 columns it touches stay inside its row"}, "eight columns from column 60");
    nanosm::Machine result(profile, compile(
        "umov ur0, 0\numov ur1, 2048\numov ur2, 32\nmma.async.init.m32n64k8 [ur2], [ur0], [ur1]\nhalt\n", profile),
        launch_warps(1));
    expect_panic(result, {"tmem pointer 32 with 64 words per row is row 0 column 32"}, "a matmul result at column 32");
}

// An acc.ld read-owns its tmem words until its final tmem read, not its final RF write (held
// back here by fadds booked on its bank): a matmul on the accumulator accepted between the two
// is legal and the acc.ld returns the old values. One accepted before the read is a tmem race.
TEST(Sanitizer, acc_ld_read_ownership) {
    auto profile = canonical_profile();
    profile.timing.fadd = 16;
    const auto program = [](uint32_t gap) {
        std::string body = R"(
            sread r0, LANE_ID
            umov ur8, 0
            umov ur9, 0
            umov ur1, 0
            umov ur2, 1024
        )";
        body += "mov r23, 77\n"; // nonzero: the acc.ld's write of the old (zero) tmem value shows
        for (uint32_t i = 0; i < 6; ++i) body += "setp.eq.u32 p" + std::to_string(5 + i % 2) + ", r0, 0\n";
        body += R"(
            fadd r26, r10, r10
            fadd r29, r10, r10
            fadd r32, r10, r10
            fadd r35, r10, r10
            setp.eq.u32 p5, r0, 0
            setp.eq.u32 p6, r0, 0
            setp.eq.u32 p5, r0, 0
            acc.ld.v8 r16, [ur8, 64] {pred=PT, stall=0, set=sb0, wait=-}
        )";
        // One filler a cycle: a setp waits for the last write of its predicate, so they rotate.
        for (uint32_t i = 0; i < gap; ++i) body += "setp.eq.u32 p" + std::to_string(1 + i % 6) + ", r0, 0\n";
        body += R"(
            mma.async.init.m64n64k8 [ur9], [ur1], [ur2] {pred=PT, stall=0, set=-, wait=-}
            halt {pred=PT, stall=0, set=-, wait=sb0}
        )";
        return body;
    };
    const auto machine_for = [&](uint32_t gap) {
        auto launch = launch_warps(1);
        auto& shmem = image_bytes(launch.test_shmem, 4096);
        for (uint32_t i = 0; i < 1024; ++i) write_u16(shmem, 2 * i, 0x3c00); // A and B: 1.0
        return std::make_unique<nanosm::Machine>(profile, hand_assemble(hand_asm(profile, program(gap)), profile),
            std::move(launch), nanosm::TraceOptions{.timeline = true});
    };
    constexpr uint32_t acc_ld_pc = 19 * 8;
    // The reference run: the matmul long after, for the final tmem read and the final RF write.
    auto reference = machine_for(24);
    const auto written = watch_registers(*reference, {23});
    const auto beats = events_named(*reference, "acc.ld beat");
    require(!beats.empty() && written.contains(23), "the reference acc.ld did not run");
    uint64_t final_read = 0;
    for (const auto& beat : beats) final_read = std::max(final_read, beat.start_cycle);
    const auto final_write = written.at(23).back();
    require(issued_at(*reference, acc_ld_pc).size() == 1 && final_write >= final_read + 2,
        "the last beat's RF write is not delayed past its tmem read; the test proves nothing (read c" +
            std::to_string(final_read) + ", write c" + std::to_string(final_write) + ")");
    const auto acc_ld_issue = issued_at(*reference, acc_ld_pc).front();
    uint32_t legal_between = 0;
    [[maybe_unused]] uint32_t races = 0;
    const auto dispatch = nanosm::issue_to_dispatch(profile);
    for (uint32_t gap = 0; acc_ld_issue + 1 + gap + dispatch < final_write; ++gap) {
        auto machine = machine_for(gap);
        const auto mma_issue = acc_ld_issue + 1 + gap;
        const auto mma_accept = mma_issue + dispatch;
        const auto where = "mma.async.init issued c" + std::to_string(mma_issue) + ", accepted c" +
            std::to_string(mma_accept) + " (last tmem read c" + std::to_string(final_read) + ", last RF write c" +
            std::to_string(final_write) + "): ";
        if (mma_accept < final_read) {
#if NANOSM_SANITIZER
            require_mentions(panic_of(*machine, where + "accepted while the acc.ld still reads its region", 5000),
                {"tmem race: mma.async", "acc.ld #0", "until its final tmem read"}, where);
            ++races;
#endif
            continue;
        }
        machine->run(5000); // no PANIC
        require(issued_at(*machine, (19 + 1 + gap) * 8) == std::vector<uint64_t>{mma_issue}, where + "issue cycle moved");
        for (uint32_t reg = 16; reg < 24; ++reg)
            require(machine->read_reg(0, 0, reg) == 0, where + "the acc.ld returned the MMA's result, not the old values");
        ++legal_between;
    }
    require(legal_between >= 2, "the sweep did not reach past the last tmem read");
#if NANOSM_SANITIZER
    require(races != 0, "the sweep did not reach before the last tmem read");
#endif
}
