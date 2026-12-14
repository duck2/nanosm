// The machine as a whole: construction, one core cycle (Machine::tick), run / done, the
// register drivers' order, and the host's read accessors.
//
// The machine's files (src/machine/):
//   machine.hpp        class Machine: every unit's state and this cycle's wires.
//   machine.cpp        this file.
//   launch_copy.cpp    the launch copy: the host's block, from global memory into shared memory.
//   front_end.cpp      the front end: fetch, the instruction memory's output, decode, redirects.
//   branch.cpp         branch resolution (bra, bra.uni, ssy, sync) and the divergence stack.
//   issue.cpp          issue: admission, the scheduler, depbar counters, accept, checks at issue.
//   dispatch.cpp       dispatch: the pipeline to the engines, and the three memory queues.
//   rf.cpp             the vector register file: write calendar, read window, port decisions, predicates.
//   urf.cpp            the uniform register file: its read rounds and its write pipeline.
//   arith.cpp          the arithmetic pipeline: ALU, FPU, special-function unit (black boxes).
//   sfu.cpp            the special-function unit's arithmetic (sfu.hpp, tables in sfu_tables.inc).
//   shmem.cpp          shared memory: ports A and B, its two sides, the write-back buffer.
//   barriers.cpp       barriers (mbar): probes, the read-modify-write engine, atomics, wait slots.
//   tma.cpp            the TMA: its operand read, command queue, walker, requests, completions.
//   tma_ports.cpp      the TMA's rounds on the shared-memory ports, its sector and store registers.
//   tensor_core.cpp    the tensor core: the MMA engine, tensor memory, the accumulator transfers.
//   mma_numeric.cpp    the tensor core's arithmetic: one step of the core (mma_numeric.hpp).
//   lsu.cpp            the load / store unit: its queue, command slots, ingress and egress.
//   gmem.cpp           the memory controller: request channel, queue, bus, write acknowledgements.
//   sanitizer.cpp      the sanitizer (sanitizer.hpp): shadow state that only decides a PANIC.
//   sanitizer_arguments.cpp what the machine hands the sanitizer: pure reads of its state.
//   state_report.cpp   the state report: every piece of clocked state by unit, the black boxes.
//   trace.cpp          the trace writer (trace.hpp).
//   common.cpp         helpers the units share: float bit conversions, round-robin grants, panics.
//   reg.hpp            Reg<T>, the clocked register every unit's state is made of.
//   regs.hpp           Regs<T>, a group of registers under one name.
//   pipe.hpp           Pipe<T>, N stages in a row.
//   fifo.hpp           Fifo<T>, the deep queues toward global memory.
//   memory.hpp         Memory<T>, words in banks behind ports.
//   blackbox.hpp       black boxes: units modelled opaquely behind a contract.
//   state.hpp          what a register may hold: a payload of a fixed size.
//   fixed.hpp          Bounded<T, N>, a payload field of at most N items.
//   internal.hpp       small pure functions that more than one unit uses.
//
// What the machine shares with the toolchain (src/):
//   limits.hpp         the architectural maxima a profile may give the knobs that size state.
//   isa.hpp            the instruction set: opcodes, their classes, the instruction word.
//   profile.hpp        the device profile: every size and delay.
//   timing.hpp         every distance counted from an instruction's issue, and the read-port rule.
//   layout.hpp         where a tile's bytes sit in shared memory and tmem.
//   tma_descriptor.hpp the TMA descriptor, its encoding and a tile's addresses.
//   mbar.hpp           a barrier's eight bytes.

#include "machine/machine.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace nanosm {

Machine::Machine(Config config, Kernel kernel, Launch launch, TraceOptions trace_options)
    : config_(config),
      kernel_(std::move(kernel)) {
    try {
        validate_device_profile(config_);
    } catch (const ProfileError& error) {
        throw SimError(error.what());
    }
    // (validate_device_profile refused a profile with no lanes, banks, global memory or
    // sectors.)
    if (kernel_.register_count > 256 || config_.gmem_bytes > std::numeric_limits<std::size_t>::max() ||
        kernel_.words.empty()) {
        throw SimError("invalid zero-sized or unencodable machine resource");
    }
    const auto expected_profile = device_profile_fingerprint(config_);
    if (kernel_.profile_name != config_.name || kernel_.profile_fingerprint != expected_profile) {
        throw SimError(
            "kernel profile '" + kernel_.profile_name + "@" +
            format_profile_fingerprint(kernel_.profile_fingerprint) + "' does not match simulator '" +
            config_.name + "@" + format_profile_fingerprint(expected_profile) + "' (the fingerprint stamps the "
            "device profile and the instruction-set revision, " + std::to_string(isa_revision) + " here)");
    }
    // The kernel-load rules (src/qtxc/checks.cpp check_kernel), checked with the sanitizer
    // compiled in or out.
    check_kernel(kernel_, config_);
    // The host's part (src/image.hpp bind_launch): the warp count settled, and the kernel's
    // launch block written into global memory. The launch copy (start_launch_copy, at the end)
    // brings it into shared memory.
    launch = bind_launch(kernel_, std::move(launch), config_);
    if (launch.active_warps == 0) throw SimError("active warp count is zero");
    // Per-warp state exists for core.warps warps, whatever the RF could hold.
    if (launch.active_warps > config_.core_warps) {
        throw SimError("launch of " + std::to_string(launch.active_warps) + " warps exceeds the SM's " +
            std::to_string(config_.core_warps) + " warp slots (core.warps)");
    }
    for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
        const auto rows_per_warp = kernel_.register_count <= bank
            ? 0
            : (kernel_.register_count - 1 - bank) / config_.rf_banks + 1;
        if (static_cast<uint64_t>(rows_per_warp) * launch.active_warps > config_.rf_rows_per_bank) {
            throw SimError(
                "kernel RF allocation cannot fit " + std::to_string(launch.active_warps) +
                " active warps (bank " + std::to_string(bank) + ")");
        }
    }
    // Bank 0 holds the most of a warp's rows, so every warp takes that many rows in every bank
    // (rf_address).
    rf_rows_per_warp_ = (kernel_.register_count + config_.rf_banks - 1) / config_.rf_banks;
    try {
        // The memories' shapes are beside them (machine.hpp).
        rf_.build(rf_shape());
        urf_.build(urf_shape());
        shmem_.build(shmem_shape());
        shmem_word_bytes_ = static_cast<uint32_t>(shmem_.shape().elements);
        gmem_.assign(static_cast<std::size_t>(config_.gmem_bytes), 0);
        tmem_.build(tmem_shape());
        acc_engines_.poke(AccEngines{});
        acc_ld_pipe_.build(config_.tmem_port_depth + config_.tmem_read_latency_cycles);
        acc_st_pipe_.build(config_.rf_read_latency_cycles + config_.tmem_port_depth);
        writeback_.build(config_.shmem_writeback_entries);
        shmem_counts_.build(config_.core_warps);
        a_read_pipe_.build(config_.shmem_port_a_depth + config_.shmem_read_latency_cycles);
        a_write_pipe_.build(config_.shmem_port_a_depth);
        b_write_pipe_.build(config_.shmem_port_a_depth);
        rmw_alu_.build(config_.shmem_rmw_compute_cycles);
        mma_reads_.build(config_.shmem_port_a_depth + config_.shmem_read_latency_cycles);
        mma_tags_.build(config_.mma_result_latency_cycles);
        mma_writes_.build(config_.tmem_port_depth);
        rf_write_policy_.build(config_.rf_banks);
        rf_write_bank_order_.build(config_.rf_banks);
        for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
            rf_write_bank_order_.poke(bank, static_cast<uint8_t>(bank));
        }
        mbar_wait_slots_.build(config_.mbar_wait_slots);
        rf_read_denied_.build(config_.rf_banks);
        // The read window, per bank. The schedule and the bubbles: a stage for each cycle of
        // the window and one for the current cycle. The read pipeline: the RAM's read stages,
        // then the holding stages.
        for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
            const auto of_bank = ", bank " + std::to_string(bank);
            rf_read_schedule_.emplace_back(clocked_, Unit::register_file, "RF read schedule" + of_bank);
            rf_read_schedule_.back().build(config_.rf_read_window_cycles + 1);
            rf_read_bubbles_.emplace_back(clocked_, Unit::register_file, "RF read bubbles" + of_bank);
            rf_read_bubbles_.back().build(config_.rf_read_window_cycles + 1);
            rf_read_pipes_.emplace_back(clocked_, Unit::register_file, "RF read pipeline" + of_bank);
            rf_read_pipes_.back().build(config_.rf_read_latency_cycles + config_.rf_read_window_cycles - 1);
        }
        // The load buffer: 8 words per lane of a group. The store buffer the same, and at least
        // a word per lane (a scatter's data).
        const uint32_t load_words = 8 * config_.lsu_load_group_lanes;
        const uint32_t store_words = std::max(8 * config_.lsu_store_group_lanes, config_.lanes);
        lsu_buffers_.build(2);
        for (const auto& [index, words] : {std::pair<uint32_t, uint32_t>{load_buffer, load_words},
                                           std::pair<uint32_t, uint32_t>{store_buffer, store_words}}) {
            LsuBuffer empty;
            empty.words.assign(words, 0);
            empty.valid.assign(words, 0);
            lsu_buffers_.poke(index, std::move(empty));
        }
        free_id_tags_.build(config_.lsu_sectors_in_flight);
        lsu_read_pipe_.build(config_.rf_read_latency_cycles);
        lsu_collect_pipe_.build(config_.rf_read_latency_cycles);
        dispatch_pipe_.build(issue_to_dispatch(config_));
        arithmetic_reads_.build(issue_to_operands(config_));
        // One stage more than the furthest booking's delay (the slowest fixed result's write
        // port): a booking enters by replace(), so it is in the stage after its own from the
        // edge on, and stage 0 never holds one.
        write_calendar_.build(issue_to_operands(config_) +
            std::max({config_.timing.alu, config_.timing.fadd, config_.timing.sfu}) + 1);
        // The arithmetic units, slowest first.
        const std::array<uint32_t, arithmetic_units> unit_delays{
            config_.timing.alu, config_.timing.fadd, config_.timing.sfu};
        for (std::size_t unit = 0; unit < arithmetic_units; ++unit) {
            units_slowest_first_[unit] = static_cast<ArithmeticUnit>(unit);
        }
        std::stable_sort(units_slowest_first_.begin(), units_slowest_first_.end(),
            [&](ArithmeticUnit a, ArithmeticUnit b) {
                return unit_delays[static_cast<std::size_t>(a)] > unit_delays[static_cast<std::size_t>(b)];
            });
        rf_fixed_write_stage0_.build(std::size_t{config_.rf_banks} * config_.rf_write_ports_per_bank);
        for (uint32_t bank = 0; bank < config_.rf_banks; ++bank) {
            for (uint32_t port = 0; port < config_.rf_write_ports_per_bank; ++port) {
                rf_write_pipes_.emplace_back(clocked_, Unit::register_file,
                    "RF write pipeline, bank " + std::to_string(bank) + " port " + std::to_string(port));
                rf_write_pipes_.back().build(config_.rf_write_depth_cycles - 1);
            }
        }
        // One acknowledgement record per store that can be between its dispatch and its
        // completion: one per command slot, and store_ack_records_detached_ for the stores out
        // of their slot (a sector still in the egress FIFO, or the last acknowledgement awaited).
        const auto ticks_per_cycle = static_cast<uint32_t>(
            (config_.dram_clock_hz + config_.core_clock_hz - 1) / config_.core_clock_hz);
        store_ack_records_detached_ = config_.lsu_egress_sectors + write_acks_in_flight_max(2 * ticks_per_cycle);
        store_acks_.build(config_.lsu_active_commands + store_ack_records_detached_);
        TmaSectorRegister sector;
        sector.data.assign(config_.gmem_sector_bytes, 0);
        tma_sector_.poke(std::move(sector));
        tma_store_registers_.build(config_.tma_store_sector_registers);
        // One record per tma.store not yet acknowledged, as many as the queue has commands. A
        // tma.store waits at issue for one (Credit::tma_store_record).
        tma_store_records_.build(config_.tma_queue_commands);
        // The FIFOs toward memory. The bus writes at most one beat a DRAM tick, and there are
        // ceil(DRAM clock / core clock) ticks in a core cycle. The ingress read port is a pluck
        // wide, and a pluck may reach into one read record more than its bytes fill (it may
        // start inside one).
        const uint64_t dram_ticks_per_cycle = config_.dram_clock_hz / config_.core_clock_hz +
            (config_.dram_clock_hz % config_.core_clock_hz != 0 ? 1 : 0);
        const uint32_t pluck_bytes = 4 * config_.lsu_pluck_words_per_cycle;
        const std::size_t records_per_pluck = (pluck_bytes + config_.gmem_sector_bytes - 1) / config_.gmem_sector_bytes + 1;
        ingress_.build(std::size_t{config_.lsu_ingress_sectors} * config_.gmem_sector_bytes / 4,
            FifoPorts{static_cast<std::size_t>(dram_ticks_per_cycle * (config_.gmem_bus_bytes_per_dram_tick / 4)),
                config_.lsu_pluck_words_per_cycle, config_.lsu_ingress_latency_cycles});
        egress_open_.poke(std::nullopt);
        // The request pointer's FIFO shows its next entry too: the LSU's view of the channel
        // after a TMA write took the head (egress_request_slot).
        egress_requests_.build(config_.lsu_egress_sectors, FifoPorts{1, 2, config_.lsu_egress_latency_cycles});
        // The bus may finish a slot and start the next within one core cycle.
        egress_data_.build(config_.lsu_egress_sectors,
            FifoPorts{1, static_cast<std::size_t>(dram_ticks_per_cycle) + 1, config_.lsu_egress_latency_cycles});
        tma_reads_.build(config_.tma_sector_credits, FifoPorts{1, records_per_pluck, 1});
        lsu_reads_.build(std::size_t{config_.lsu_active_commands} * config_.lanes + 1, FifoPorts{1, records_per_pluck, 1});
        tma_returns_.build(config_.tma_sector_credits);
        tma_walker_start_pipe_.build(config_.tma_walker_start_cycles);
        warps_.reserve(launch.active_warps);
        for (uint32_t id = 0; id < launch.active_warps; ++id) {
            Warp warp;
            warp.id = id;
            warps_.push_back(std::move(warp));
        }
        predicates_.build(std::size_t{config_.core_warps} * predicates_per_warp);
        urf_pipe_.build(config_.urf_issue_to_port_cycles + config_.urf_write_depth_cycles);
        tma_read_pairs_.build(config_.urf_read_latency_cycles);
        // Launched warps fetch from pc 0. A slot not launched stays halted.
        front_end_.build(config_.core_warps);
        for (uint32_t slot = launch.active_warps; slot < config_.core_warps; ++slot) {
            WarpFrontEnd idle;
            idle.halted = true;
            front_end_.poke(slot, idle);
        }
        // Every warp slot starts converged: all lanes active, an empty stack.
        divergence_.build(config_.core_warps, WarpDivergence{full_mask(), 0, {}});
        divergence_stack_.build(divergence_stack_shape());
        instruction_memory_.build(instruction_memory_shape());
        for (std::size_t word = 0; word < kernel_.words.size(); ++word) {
            instruction_memory_.poke(0, word, 0, kernel_.words[word]);
        }
        // Per warp slot, launched or not (a slot not launched never counts).
        depbar_.build(config_.core_warps);
        depbar_nonzero_.build(config_.core_warps);
        credits_.build(credit_kinds);
        stall_left_.build(config_.core_warps);
        // The most one warp can have counted on one depbar: an instruction that counts is, from
        // its admission to its decrement, in exactly one of these places, and each holds only so
        // many. The last 1 is a launch flag.
        depbar_counter_max_ = config_.shmem_read_queue_entries + config_.shmem_write_queue_entries + 4 +
            config_.shmem_writeback_entries + 1 + config_.shmem_port_a_depth +
            config_.lsu_queue_entries + config_.lsu_active_commands + store_ack_records_detached_ +
            2 + config_.tma_queue_commands +
            config_.tmem_port_depth + config_.tmem_read_latency_cycles +
            config_.rf_banks * config_.rf_write_ports_per_bank * config_.rf_write_depth_cycles + 1;
        declare_black_boxes();
        sanitizer_.record_launch(config_, kernel_, launch.active_warps);
    } catch (const std::bad_alloc&) {
        throw SimError("machine state does not fit in host memory");
    } catch (const std::length_error&) {
        throw SimError("machine state exceeds host container limits");
    }
    trace_.emplace(
        launch.active_warps, config_.core_clock_hz, config_.dram_clock_hz, trace_options);
    trace_->set_mma_shapes(config_.mma_shapes);
    for (const auto& segment : launch.test_shmem) {
        if (segment.address > shmem_bytes() || segment.bytes.size() > shmem_bytes() - segment.address) {
            throw SimError("launch shmem image segment does not fit");
        }
        for (std::size_t byte = 0; byte < segment.bytes.size(); ++byte) {
            const auto at = shmem_word(static_cast<uint32_t>(segment.address + byte));
            shmem_.poke(at.bank, at.row, at.byte, segment.bytes[byte]);
        }
    }
    uint64_t test_preload_bytes = 0;
    for (const auto& segment : launch.test_shmem) test_preload_bytes += segment.bytes.size();
    trace_->test_preload(test_preload_bytes);
    apply_image(gmem_, launch.gmem_image, "gmem");
    // The mbars the launch declares are live from launch for the sanitizer. A declaration is
    // metadata: the machine only checks that it names an 8-byte slot in shared memory.
    for (const auto address : launch.mbars) {
        if (address % 8 != 0 || static_cast<uint64_t>(address) + 8 > shmem_bytes()) {
            throw SimError("launch declares an mbar at " + std::to_string(address) +
                ", which is not 8-byte aligned in shmem");
        }
    }
    sanitizer_.record_launch_mbars(launch.mbars);
    if (launch.record.has_value()) start_launch_copy(*launch.record);
}

void Machine::set_driver_shuffle_seed(uint64_t seed) {
    shuffle_.emplace(seed);
}

// ===========================================================================
// One core cycle
// ===========================================================================
// First the wires: every decision of the cycle, computed once, in the order below. A decision
// reads registers' Q, memories and the wires above it, never a register's next value. Then
// the drivers: each register's next value, from Q and the wires. Then the clock edge.
void Machine::tick() {
    if (done()) return;
    sanitizer_.record_cycle_start();
    Wires w;

    // The front end, from Q only: the fetch grant, the instruction memory's output, the issue
    // register's control instruction resolved, the divergence stack memory's output.
    w.fetch = decide_fetch();
    w.fetched = instruction_memory_output();
    w.branch = resolve_branch();
    w.divergence_refilled = divergence_memory_output();

    // The RF write path, from Q: the async writers present their writes, the one decision
    // shares this cycle's unbooked write ports among them, the write port takes the booked
    // results and the granted writes, then the RAM stage. Then the other completions.
    RfWriteRequests rf_writes;
    rf_writes.writeback = writeback_rf_writes();
    rf_writes.atomic_return = atomic_return_rf_write();
    rf_writes.load_buffer = load_buffer_rf_write();
    rf_writes.acc_ld = acc_ld_rf_write();
    w.rf_write = decide_rf_writes(rf_writes);
    rf_write_port(arithmetic_rf_writes(), rf_writes, w);
    take_load_buffer_grant(rf_writes.load_buffer, w);
    rf_ram_stage(w);
    complete_stores(w);
    complete_tma_stores(w);
    present_setp_predicate(w);
    // The URF write pipeline's write port and RAM stage, from Q. Nothing contends for them.
    urf_ram_stage(w);

    // The egress write comes before the requests: it frees a TMA store register or the store
    // buffer for a refill in this same cycle.
    w.egress = decide_egress_write();

    // Request generation. The two are independent: the driver shuffle also swaps their order.
    if (shuffle_.has_value() && ((*shuffle_)() & 1u) != 0) {
        w.lsu_want = lsu_request_want();
        w.tma = tma_requests(w.egress);
    } else {
        w.tma = tma_requests(w.egress);
        w.lsu_want = lsu_request_want();
    }

    // The shared resources, one select each: the request channel, then shared memory's A-read,
    // A-write and port-B write.
    w.channel = select_request_channel(w.tma, w.lsu_want);
    step_shmem(w);

    // The MMA and the acc engines. After step_shmem: the MMA's commit may present into the
    // event register the RMW engine claimed just now.
    step_mma(w);
    step_acc_transfers(w);        // acc.ld advances on its RF grant
    decide_mbar_timeouts(w);      // a wake this cycle wins over the deadline
    w.ingress = decide_ingress(w);
    step_gmem_controller(w);
    step_tma(w);

    // The TMA operand read's end pushes a tma's command into the TMA queue. The dispatch
    // pipeline's end hands an engine instruction to its unit. The LSU's queue: its newest
    // entry's sample, and its head into a command slot (one the RF write grant released in
    // this cycle included).
    arrive_tma_operands(w);
    dispatch_issued(w);
    step_lsu_queue(w);
    // The late RF read stage samples its staged request if its bank is free and refills from
    // the engines' offers (each engine looks one beat ahead while its own request is staged).
    const auto staged = [&](RfReader reader) {
        return late_read_req_q_.cur().has_value() && late_read_req_q_.cur()->source == reader;
    };
    const RfReadRequests rf_reads{
        acc_st_rf_read(staged(RfReader::acc_st)),
        lsu_store_rf_read(staged(RfReader::lsu_store)),
        collect_rf_read(MemoryQueue::shmem_read, staged(RfReader::read_collect)),
        collect_rf_read(MemoryQueue::shmem_write, staged(RfReader::write_collect)),
        lsu_collect_rf_read(staged(RfReader::lsu_collect)),
    };
    w.rf_read = decide_rf_reads(rf_reads);
    take_acc_st_read(w);
    take_lsu_store_read(w);
    take_collect_reads(w);
    take_lsu_collect_read(w);

    // Issue. Its admission reads Q only: no decision above reaches it.
    decide_issue(w);

    // The front ends' next state, one calculation per warp: issue's pop, the landing word, the
    // redirect, the fetch grant.
    step_front_end(w);

    // The RF read stage: each bank's read schedule makes its read of this cycle, the
    // instruction in the arithmetic pipeline's last stage takes its operands and executes,
    // the issue register's uniform round samples, each unit's stage 0 its own uniform
    // operands, and the round counter its round. Then the read ports used are checked, and
    // the URF write pipeline does its work by stage.
    step_rf_window_reads(w);
    step_arithmetic_reads(w);
    sample_newest(MemoryQueue::shmem_read, w);
    sample_newest(MemoryQueue::shmem_write, w);
    sample_dispatch_round(w);
    sample_urf_pipe(w);
    sample_urf_rounds(w);
    check_urf_round_reads(w);
    check_round_reads(w);
    step_urf(w);

    run_drivers(w);
    // The memories' writes at their RAM now go through their write ports. Each memory holds
    // them until the clock edge.
    land_rf_writes();
    land_urf_write(w);
    land_shmem_writes(w);
    land_tmem_writes(w);
    land_divergence_push(w);

    if (issue_port_dump_ != nullptr) dump_issue_ports(w, rf_writes);

    // Clock edge: every register takes D and every memory its writes.
    clocked_.commit();
    ++cycle_;
    // Kernel end: the sanitizer's end-of-kernel checks. Every unit is idle then, so every
    // credit must be back and every depbar counter at zero.
    if (done()) {
        sanitizer_.check_kernel_end(cycle_);
        for (std::size_t k = 0; k < credit_kinds; ++k) {
            if (const auto held = credits_.cur()[k]; held != 0) {
                throw SimError("internal: the kernel ends with " + std::to_string(held) + " of " +
                    credit_name(static_cast<Credit>(k)) + "'s credits held (taken more often than given back)");
            }
        }
        for (uint32_t warp = 0; warp < warps_.size(); ++warp) {
            for (uint8_t bar = 0; bar < 6; ++bar) {
                if (const auto value = depbar_.cur().at(warp).at(bar); value != 0) {
                    throw SimError("internal: warp " + std::to_string(warp) + " ends the kernel with depbar sb" +
                        std::to_string(bar) + " at " + std::to_string(value) + " (raised more often than lowered)");
                }
            }
        }
    }
}

void Machine::run(uint64_t cycle_limit) {
    while (!done() && cycle_ < cycle_limit) tick();
    if (!done()) throw SimError("cycle cap at cycle " + std::to_string(cycle_));
    trace_->finish(cycle_);
}

bool Machine::done() const {
    // Every warp halted and no instruction-memory read in flight (its word would be dropped,
    // but the read is still under way).
    const auto& front_end = front_end_.cur();
    const bool warps_halted = std::all_of(front_end.begin(), front_end.end(), [](const WarpFrontEnd& warp) {
        return warp.halted;
    }) && !fetch_read_.cur().has_value() && !divergence_refill_.cur().has_value();
    const auto& waits = mbar_wait_slots_.cur();
    const bool wait_slots_empty = std::all_of(
        waits.begin(), waits.end(), [](const auto& slot) { return !slot.has_value(); });
    const auto& tma = tma_.cur();
    const auto& mma = mma_.cur();
    const auto& acc = acc_engines_.cur();
    const auto empty = [](const auto& reg) { return !reg.cur().has_value(); };
    const auto all_empty = [](const auto& group) {
        return std::all_of(group.cur().begin(), group.cur().end(), [](const auto& slot) { return !slot.has_value(); });
    };
    // The memory queues, and all of shared memory down to its ports' pipelines: a store that
    // has left serve may still be on its way to its write edge.
    const bool queues_empty = std::all_of(std::begin(queues_), std::end(queues_), [](const auto& queue) {
        return queue.cur().empty();
    });
    const bool shmem_idle = std::all_of(std::begin(collects_), std::end(collects_), empty) && empty(read_serve_) &&
        empty(write_serve_) && all_empty(writeback_) && empty(atomic_return_) &&
        !rmw_.cur().active.has_value() && rmw_alu_.empty() && a_read_pipe_.empty() &&
        a_write_pipe_.empty() && b_write_pipe_.empty() && empty(tma_read_txn_) &&
        empty(tma_write_txn_);
    return warps_halted && wait_slots_empty && queues_empty && shmem_idle && acc_ld_pipe_.empty() && acc_st_pipe_.empty() &&
        !tma_mbar_event_.cur().has_value() && !mma_mbar_event_.cur().has_value() && gmem_queue_.empty() &&
        !gmem_bus_.has_value() && pending_write_acks_.empty() &&
        lsu_commands_.cur().empty() && lsu_collect_pipe_.empty() &&
        tma_reads_.empty() && lsu_reads_.empty() && ingress_.empty() && empty(egress_open_) &&
        egress_requests_.empty() && egress_data_.empty() &&
        !tma_sector_.cur().request.has_value() && all_empty(tma_store_registers_) &&
        tma.commands.empty() && tma_returns_.empty() && !tma.event_command.has_value() &&
        tma.credits_used == 0 && tma_walker_start_pipe_.empty() && empty(urf_read_rounds_) &&
        tma_read_pairs_.empty() &&
        empty(tma_holding_) && arithmetic_reads_.empty() &&
        std::all_of(arithmetic_black_boxes_.begin(), arithmetic_black_boxes_.end(),
            [](const auto& black_box) { return black_box.empty(); }) &&
        all_empty(rf_fixed_write_stage0_) && empty(rf_late_write_stage0_) && empty(late_read_req_q_) &&
        std::all_of(rf_write_pipes_.begin(), rf_write_pipes_.end(), [](const auto& pipe) { return pipe.empty(); }) &&
        std::all_of(store_acks_.cur().begin(), store_acks_.cur().end(),
            [](const StoreAckRecord& record) { return !record.valid; }) &&
        std::all_of(tma_store_records_.cur().begin(), tma_store_records_.cur().end(),
            [](const TmaStoreRecord& record) { return !record.valid; }) &&
        dispatch_pipe_.empty() && lsu_read_pipe_.empty() && urf_pipe_.empty() &&
        mma.slots.empty() && mma_core_.empty() && mma_tags_.empty() && mma_writes_.empty() && !mma.fetch.has_value() &&
        mma_reads_.empty() &&
        !acc[0].has_value() && !acc[1].has_value();
}

uint32_t Machine::read_shmem_u32(uint32_t byte_address) const {
    if (byte_address % 4 != 0 || static_cast<uint64_t>(byte_address) + 4 > shmem_bytes()) {
        throw SimError("invalid host shmem u32 read");
    }
    uint32_t value = 0;
    std::memcpy(&value, shmem_.contents().data() + byte_address, sizeof(value));
    return value;
}

uint32_t Machine::read_gmem_u32(uint64_t byte_address) const {
    if (byte_address % 4 != 0 || byte_address + 4 < byte_address || byte_address + 4 > gmem_.size()) {
        throw SimError("invalid host gmem u32 read");
    }
    uint32_t value = 0;
    std::memcpy(&value, gmem_.data() + static_cast<std::size_t>(byte_address), sizeof(value));
    return value;
}

MbarState Machine::read_mbar_state(uint32_t byte_address) const {
    return load_mbar(byte_address);
}

void Machine::complete_mbar_tx(uint32_t byte_address, uint32_t bytes, uint8_t parity) {
    if (byte_address % 8 != 0 || static_cast<uint64_t>(byte_address) + 8 > shmem_bytes()) {
        throw SimError("invalid engine mbar address");
    }
    if (parity > 1) throw SimError("invalid engine mbar parity");
    // The host's complete_tx goes into the TMA's event register. It acts on the mbar's current
    // phase: `parity` (the phase the host means) is for the sanitizer only.
    if (tma_mbar_event_.cur().has_value()) {
        throw SimError("TMA mbar event register is occupied; an engine holds one event at a time");
    }
    MbarRmwRequest request;
    request.operation = MbarRmwOperation::complete_tx;
    request.byte_address = byte_address;
    request.value = bytes;
    request.parity = parity;
    tma_mbar_event_.poke(std::move(request)); // between ticks: held from the next cycle on
}

uint32_t Machine::read_reg(
    uint32_t warp, uint32_t lane, uint32_t reg) const {
    if (warp >= warps_.size() || lane >= config_.lanes || reg >= kernel_.register_count) {
        throw SimError("invalid host RF read");
    }
    const auto address = rf_address(warp, reg);
    return rf_.peek(address.bank, address.row)[lane];
}

uint32_t Machine::read_ureg(uint32_t warp, uint32_t reg) const {
    if (warp >= warps_.size() || reg >= config_.urf_registers) throw SimError("invalid host URF read");
    return urf_.peek(0, urf_row(warp, reg))[0];
}

// ===========================================================================
// Register drivers
// ===========================================================================

// Each drive_* function (in its unit's file) computes its register's next value from Q and the
// wires and writes it once. None reads another register's D or state another driver writes,
// so they run in any order: set_driver_shuffle_seed() permutes them every cycle.
void Machine::run_drivers(const Wires& w) {
    static constexpr std::array<Driver, 51> canonical = {
        &Machine::drive_front_end,
        &Machine::drive_fetch,
        &Machine::drive_issue_branch,
        &Machine::drive_divergence,
        &Machine::drive_depbar,
        &Machine::drive_scheduler,
        &Machine::drive_credits,
        &Machine::drive_wait_slots,
        &Machine::drive_queues,
        &Machine::drive_shmem_collects,
        &Machine::drive_shmem_serves,
        &Machine::drive_writeback,
        &Machine::drive_atomic_return,
        &Machine::drive_shmem_counts,
        &Machine::drive_rmw_engine,
        &Machine::drive_a_read_pipe,
        &Machine::drive_write_pipes,
        &Machine::drive_shmem_arbiters,
        &Machine::drive_tma_event,
        &Machine::drive_mma_event,
        &Machine::drive_mma,
        &Machine::drive_acc_transfers,
        &Machine::drive_acc_ld_pipe,
        &Machine::drive_tma_queue,
        &Machine::drive_tma_walker_start,
        &Machine::drive_tma_transactions,
        &Machine::drive_tma_sector,
        &Machine::drive_tma_store_registers,
        &Machine::drive_tma_store_records,
        &Machine::drive_tma_returns,
        &Machine::drive_tma_operand_read,
        &Machine::drive_lsu_collect_pipe,
        &Machine::drive_lsu_commands,
        &Machine::drive_lsu_buffers,
        &Machine::drive_ingress,
        &Machine::drive_egress,
        &Machine::drive_read_records,
        &Machine::drive_free_id_tags,
        &Machine::drive_request_channel,
        &Machine::drive_rf_write_pipes,
        &Machine::drive_store_acks,
        &Machine::drive_predicates,
        &Machine::drive_rf_write_policy,
        &Machine::drive_rf_read_policy,
        &Machine::drive_rf_read_schedule,
        &Machine::drive_rf_read_pipes,
        &Machine::drive_dispatch_pipe,
        &Machine::drive_arithmetic_reads,
        &Machine::drive_write_calendar,
        &Machine::drive_lsu_read_pipe,
        &Machine::drive_urf_pipe,
    };
    auto order = canonical;
    if (shuffle_.has_value()) std::shuffle(order.begin(), order.end(), *shuffle_);
    for (const auto driver : order) (this->*driver)(w);
}

void Machine::apply_image(
    std::vector<uint8_t>& memory,
    const std::vector<ImageSegment>& image,
    const std::string& name) {
    for (const auto& segment : image) {
        if (segment.address > memory.size() || segment.bytes.size() > memory.size() - segment.address) {
            throw SimError("launch " + name + " image segment does not fit");
        }
        std::copy(
            segment.bytes.begin(),
            segment.bytes.end(),
            memory.begin() + static_cast<std::size_t>(segment.address));
    }
}

} // namespace nanosm
