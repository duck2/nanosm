// Shared memory: ports A and B, the read side and the write side (a collect stage and a serve
// stage each, behind the memory queues of src/machine/dispatch.cpp), the write-back buffer, the
// selects, bank rounds and the counts issue tests.
// Machine is one class (src/machine/machine.hpp). The list of its files is at the top of
// src/machine/machine.cpp.

#include "machine/machine.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace nanosm {

// ===========================================================================
// The four services and the two sides
// ===========================================================================

// Four services, each granting at most one bank round a cycle:
//   A-read   the read side's loads and probes, the RMW engine's reads, the TMA's reads
//   A-write  the write side's stores, the RMW engine's writes
//   B-read   the tensor core's operand reads (src/machine/tensor_core.cpp)
//   B-write  the TMA's placements
// A transaction keeps its service from its first round to its last. All four have one depth
// (shmem.port_a_depth), so rounds reach the RAM in grant order.
//
// The read side takes lds, lds.uni and the probes (mbar.test_wait, mbar.try_wait). The write
// side takes sts, the barrier changes and the atomics. Each keeps issue order for all warps.

// Shared memory's cycle. The order matters: the RAM stage and its completions, then the selects
// (A-write, the RMW engine's admission, A-read, B-write: A-read sees an RMW that starts now),
// then the data paths, then the two sides' stages.
void Machine::step_shmem(Wires& w) {
    w.shmem.arbiters = shmem_arbiters_.cur();
    shmem_ram_stage(w.shmem);
    commit_shmem_writes(w);
    deliver_shmem_read(w);
    w.shmem.a_write = select_a_write();
    w.shmem.rmw_start = select_rmw_admission(w);
    w.shmem.a_read = select_a_read(w);
    w.shmem.b_write = select_b_write(w);
    serve_rmw_start(w);
    serve_a_read(w);
    serve_a_write(w);
    serve_b_write(w);
    advance_tma_read(w);
    count_engine_wait_on_other(w);
    advance_shmem_sides(w);
}

// The RAM stage: the read round at the port output, the read round at the RAM and the write
// rounds at the RAM. The sample reads shmem as it is now, before this cycle's writes land at the
// clock edge (READ_FIRST).
void Machine::shmem_ram_stage(ShmemCycle& shmem) {
    const auto& reads = a_read_pipe_.cur();
    shmem.delivered = reads.back();
    if (const auto& at_ram = reads.at(config_.shmem_port_a_depth - 1); at_ram.has_value()) {
        shmem.sampled = *at_ram;
        for (const auto address : at_ram->addresses) {
            shmem.sampled->words.push_back(read_shmem_word(address, shmem_port_a, "A-read sample"));
        }
        shmem.read_at_ram = at_ram->last_of_warp;
    }
    for (const auto* pipe : {&a_write_pipe_.cur(), &b_write_pipe_.cur()}) {
        if (pipe->back().has_value()) {
            const auto& writes = pipe->back()->writes;
            shmem.writes.insert(shmem.writes.end(), writes.begin(), writes.end());
        }
        if (pipe == &a_write_pipe_.cur()) shmem.port_a_writes = shmem.writes.size();
    }
}

// The memory word holding byte `byte_address`: its bank, its row and the byte's place in it.
Machine::ShmemWord Machine::shmem_word(uint32_t byte_address) const {
    const uint32_t word = byte_address / shmem_word_bytes_;
    return ShmemWord{word % config_.shmem_banks, word / config_.shmem_banks, byte_address % shmem_word_bytes_};
}

// The 4-byte word at `byte_address` (4-aligned), read now through read port `port` of its bank.
uint32_t Machine::read_shmem_word(uint32_t byte_address, uint32_t port, const char* tag) {
    if (byte_address % 4 != 0 || uint64_t{byte_address} + 4 > shmem_bytes()) {
        throw SimError("internal: a shmem word read at " + std::to_string(byte_address));
    }
    const auto at = shmem_word(byte_address);
    const auto bytes = shmem_.read(at.bank, at.row, tag, port);
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + at.byte, sizeof(value));
    return value;
}

// The write rounds at the RAM now go into the memory with their bytes enabled: A-write's
// through port A, then the port-B write's through port B. They land at the clock edge.
void Machine::land_shmem_writes(const Wires& w) {
    for (std::size_t index = 0; index < w.shmem.writes.size(); ++index) {
        const auto& write = w.shmem.writes[index];
        const uint32_t port = index < w.shmem.port_a_writes ? shmem_port_a : shmem_port_b;
        const char* tag = port == shmem_port_a ? "A-write" : "port-B write";
        if (uint64_t{write.address} + write.bytes.size() > shmem_bytes()) {
            throw SimError("internal: a shmem write past the end at " + std::to_string(write.address));
        }
        std::size_t byte = 0;
        while (byte < write.bytes.size()) {
            const auto at = shmem_word(write.address + static_cast<uint32_t>(byte));
            std::array<uint8_t, 8> values{};
            uint64_t enables = 0;
            for (uint32_t element = at.byte; element < shmem_word_bytes_ && byte < write.bytes.size();
                 ++element, ++byte) {
                values[element] = write.bytes[byte];
                enables |= uint64_t{1} << element;
            }
            shmem_.write(at.bank, at.row, std::span<const uint8_t>(values.data(), shmem_word_bytes_), enables, tag,
                port);
        }
    }
}

// The completions a write round carries happen as it reaches the RAM, never at its grant: an
// sts's depbar, a warp's write at the RAM, a phase flip's wake, the end of a TMA placement.
void Machine::commit_shmem_writes(Wires& w) {
    if (const auto& beat = a_write_pipe_.cur().back(); beat.has_value()) {
        if (const auto& done = beat->sts_done; done.has_value()) {
            record_depbar_completion(w, done->warp, done->bar, "depbar underflow on sb" + std::to_string(done->bar));
        }
        w.shmem.write_at_ram = beat->last_of_warp;
        if (beat->wake.has_value()) wake_mbar_waiters(w, beat->wake->address, beat->wake->phase);
    }
    if (const auto& beat = b_write_pipe_.cur().back(); beat.has_value() && beat->placed.has_value()) {
        w.shmem.tma_placed = beat->placed;
    }
}

// The read round at the port output goes to its requester: a load's words to its write-back
// entry (an lds.uni's one word to every lane), a probe to deliver_probe, an RMW's words to
// rmw_update (an atomic's old word also to the old-word register), a TMA store's source round
// to its store register. A TMA descriptor round is taken in advance_tma_read.
void Machine::deliver_shmem_read(Wires& w) {
    const auto& beat = w.shmem.delivered;
    if (!beat.has_value()) return;
    switch (beat->client) {
    case ReadClient::probe:
        w.shmem.probe_returned = beat->probe->warp;
        deliver_probe(*beat, w);
        return;
    case ReadClient::rmw:
        w.shmem.rmw_update = rmw_update(*beat);
        if (const auto& request = rmw_.cur().active->request;
            is_atomic_operation(request.operation) && request.warp.has_value()) {
            w.shmem.atomic_fill = beat->words.at(0);
        }
        return;
    case ReadClient::tma_store:
        fill_tma_store_register(*beat, w);
        return;
    case ReadClient::tma_frontend:
        return;
    case ReadClient::load:
        break;
    }
    WritebackFill fill{beat->slot, {}};
    if (beat->uniform) {
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) fill.lanes.emplace_back(lane, beat->words.at(0));
    } else {
        if (beat->lanes.size() != beat->words.size()) throw SimError("internal: a load round came back with the wrong words");
        for (std::size_t at = 0; at < beat->lanes.size(); ++at) fill.lanes.emplace_back(beat->lanes[at], beat->words[at]);
    }
    w.shmem.writeback_fill = std::move(fill);
}

// ---- The requesters, from Q ----

// The store pause: the RMW engine holds an operation. No new store transaction starts on
// A-write meanwhile. It ends at the RMW's write grant, not at its commit: the services' equal
// depth still lands a later store after the RMW's write.
bool Machine::store_pause() const {
    return rmw_.cur().active.has_value();
}

// The read side's access is under way on A-read: started, with rounds left.
bool Machine::read_side_in_service() const {
    const auto& serve = read_serve_.cur();
    return serve.has_value() && serve->access.started() && !serve->access.serviced();
}

// The write side's store is under way on A-write: started, and still in serve (it leaves serve
// at its last round's grant).
bool Machine::store_in_service() const {
    const auto& serve = write_serve_.cur();
    return serve.has_value() && !serve->rmw.has_value() && serve->access.started();
}

// A store transaction waits to start: the write side's serve stage holds a store not started.
bool Machine::store_waiting() const {
    const auto& serve = write_serve_.cur();
    return serve.has_value() && !serve->rmw.has_value() && !serve->access.started();
}

// The read side asks A-read for a new transaction: its serve stage holds an access not started,
// which is a probe, or a load with a write-back entry free in Q.
bool Machine::read_serve_requests() const {
    const auto& serve = read_serve_.cur();
    if (!serve.has_value() || serve->access.started()) return false;
    return serve->probe.has_value() || free_writeback_entry().has_value();
}

// The write-back entry a load's first grant takes: the first one empty in Q.
std::optional<uint32_t> Machine::free_writeback_entry() const {
    for (uint32_t index = 0; index < writeback_.count(); ++index) {
        if (!writeback_[index].cur().has_value()) return index;
    }
    return std::nullopt;
}

// The write side's barrier change or atomic may start in the RMW engine. An atomic may only
// with the old-word register empty in Q.
bool Machine::write_serve_rmw_ready() const {
    const auto& serve = write_serve_.cur();
    if (!serve.has_value() || !serve->rmw.has_value()) return false;
    return !is_atomic_operation(serve->rmw->operation) || !atomic_return_.cur().has_value();
}

// ---- The selects: one per shared resource ----

// A-write's grant, in this priority: the RMW's write (its update is in the ALU's last stage),
// the next round of a store under way, a new store. No store starts during the store pause.
// It also says whether an RMW starts: an RMW and a store that both wait to start take turns
// (ShmemArbiters::rmw_started_last). An RMW's start may share its cycle with a store's round.
Machine::AWriteGrant Machine::select_a_write() const {
    AWriteGrant grant;
    const bool rmw_waiting = !store_pause() && rmw_requester_held();
    const bool stores_turn = store_waiting() && (!rmw_waiting || shmem_arbiters_.cur().rmw_started_last);
    grant.rmw_start = rmw_waiting && !stores_turn;
    if (rmw_alu_.last().has_value()) { // (the PAUSE is set: no RMW starts)
        grant.user = AWriteUser::rmw;
        return grant;
    }
    if (store_in_service()) {
        grant.user = AWriteUser::store;
        return grant;
    }
    if (store_pause() || !stores_turn) return grant;
    grant.user = AWriteUser::store;
    grant.store_start = true;
    return grant;
}

// A-read's grant, in this priority: the next round of a transaction under way, a started RMW's
// read, then one round robin over the new requesters (the read side's access, the TMA's read).
// An RMW's read waits for the last round of a store under way on A-write, and nothing new
// starts on A-read meanwhile: a new multi-round read would only lengthen the store pause.
Machine::AReadGrant Machine::select_a_read(const Wires& w) const {
    if (tma_read_in_service()) return AReadGrant::to(AReadUser::tma);
    if (read_side_in_service()) return AReadGrant::to(AReadUser::read_side);
    if (rmw_awaits_read(w)) return store_in_service() ? AReadGrant{} : AReadGrant::to(AReadUser::rmw);
    return a_read_round_robin(w);
}

Machine::AReadGrant Machine::a_read_round_robin(const Wires& w) const {
    const std::vector<uint8_t> ready{static_cast<uint8_t>(read_serve_requests() ? 1 : 0),
        static_cast<uint8_t>(w.tma.a_read.has_value() ? 1 : 0)};
    const auto choice = round_robin_grant(ready, shmem_arbiters_.cur().a_read, 1);
    if (choice.granted.empty()) return {};
    AReadGrant grant;
    if (choice.granted.front() == 0) {
        grant = AReadGrant::to(AReadUser::read_side);
    } else {
        grant = AReadGrant::to(AReadUser::tma);
        grant.tma_start = true;
    }
    grant.pointer_after = choice.cursor_after; // the one place the pointer's next value is computed
    return grant;
}

// B-write has one client: the TMA's placement under way, else a new one.
Machine::BWriteUser Machine::select_b_write(const Wires& w) const {
    if (tma_write_txn_.cur().has_value()) return BWriteUser::tma_continue;
    return w.tma.placement.has_value() ? BWriteUser::tma_start : BWriteUser::none;
}

// ---- The data paths ----

// The granted A-read round enters the read pipeline. A round-robin grant moves the pointer past
// its requester (pointer_after, from the select). A TMA store's source read starting now
// reserves its store register.
void Machine::serve_a_read(Wires& w) {
    auto& shmem = w.shmem;
    const auto& grant = shmem.a_read;
    if (grant.pointer_after.has_value()) shmem.arbiters.a_read = *grant.pointer_after;
    switch (grant.user) {
    case AReadUser::none:
        return;
    case AReadUser::read_side:
        shmem.a_read_beat = read_side_round(w);
        return;
    case AReadUser::rmw: { // the engine's operation, or the one starting now: one round
        const auto& active = rmw_.cur().active.has_value() ? *rmw_.cur().active : *shmem.rmw_started;
        trace_->shmem_grant(cycle_, ShmemService::a_read, ShmemClient::rmw);
        ReadBeat beat;
        beat.client = ReadClient::rmw;
        const auto address = active.request.byte_address;
        // An mbar operation reads both of the mbar's words, an atomic its one word.
        beat.addresses = is_atomic_operation(active.request.operation) ? std::vector<uint32_t>{address}
                                                                       : std::vector<uint32_t>{address, address + 4};
        shmem.a_read_beat = std::move(beat);
        return;
    }
    case AReadUser::tma: {
        const auto& request = grant.tma_start ? *w.tma.a_read : tma_read_txn_.cur()->request;
        uint32_t store_register = 0;
        if (request.kind == TmaPortKind::store_read) {
            store_register = grant.tma_start ? *w.tma.store_register : tma_read_txn_.cur()->store_register;
            if (grant.tma_start) shmem.tma_store_reserved = store_register;
        }
        shmem.a_read_beat = tma_read_round(request, grant.tma_start, store_register);
        return;
    }
    }
}

// The read side's next round: a load round's word addresses, lanes and write-back entry (the
// first round reserves the entry), or a probe's two mbar words. The last round's grant services
// the warp's read, and the round carries the warp to the RAM for the count fence.sh waits on.
Machine::ReadBeat Machine::read_side_round(Wires& w) {
    const auto& serve = *read_serve_.cur();
    const auto round = serve.access.granted;
    const auto rounds = serve.access.rounds;
    ReadBeat beat;
    const bool last = round + 1 == rounds;
    if (serve.probe.has_value()) {
        beat.client = ReadClient::probe;
        beat.probe = serve.probe;
        beat.addresses = {serve.probe->byte_address, serve.probe->byte_address + 4};
        trace_->shmem_grant(cycle_, ShmemService::a_read, ShmemClient::probe);
    } else {
        if (round == 0) {
            trace_->shmem_begin(ShmemService::a_read, cycle_, serve.uniform ? "lds.uni" : "lds",
                "warp=" + std::to_string(serve.warp) + ", rounds=" + std::to_string(rounds), TraceCategory::shmem);
            w.shmem.writeback_reserved = free_writeback_entry().value();
        }
        trace_->shmem_grant(cycle_, ShmemService::a_read, ShmemClient::simt);
        if (last) trace_->shmem_end(ShmemService::a_read, cycle_ + 1);
        beat.client = ReadClient::load;
        beat.slot = round == 0 ? *w.shmem.writeback_reserved : serve.writeback.value();
        beat.uniform = serve.uniform;
        beat.lanes = round_lanes(serve.access, round);
        for (const auto lane : beat.lanes) beat.addresses.push_back(serve.access.address[lane]);
    }
    sanitizer_.record_simt_shmem_grant(cycle_, SimtShmemHolder::read_side, 0, cycle_ + config_.shmem_port_a_depth);
    if (last) {
        w.shmem.read_serviced = serve.warp;
        beat.last_of_warp = serve.warp;
    }
    return beat;
}

// The granted A-write round enters the A-write pipeline. An RMW's start and a store's start
// each set the alternation bit. An RMW's write takes its update from the ALU's last stage.
void Machine::serve_a_write(Wires& w) {
    auto& shmem = w.shmem;
    const auto& grant = shmem.a_write;
    if (grant.rmw_start) {
        shmem.arbiters.rmw_started_last = true;
    } else if (grant.store_start) {
        shmem.arbiters.rmw_started_last = false;
    }
    if (store_pause() && store_waiting()) trace_->shmem_store_pause_wait();
    switch (shmem.a_write.user) {
    case AWriteUser::none:
        return;
    case AWriteUser::store:
        shmem.a_write_beat = store_round();
        if (shmem.a_write_beat->sts_done.has_value()) shmem.write_serviced = write_serve_.cur()->warp;
        return;
    case AWriteUser::rmw: {
        const auto& update = *rmw_alu_.last();
        const auto& request = rmw_.cur().active->request;
        trace_->shmem_grant(cycle_, ShmemService::a_write, ShmemClient::rmw);
        if (is_atomic_operation(request.operation)) {
            trace_->atomic_rmw_end(cycle_ + 1);
            // The sanitizer's live-mbar check: an atomic may not write a live mbar, though it
            // uses the RMW engine.
            sanitizer_.check_live_mbar_write(cycle_, format_instruction(request.instruction, false) + " (warp " +
                std::to_string(*request.warp) + " pc " + std::to_string(request.pc) + ")",
                std::vector<std::pair<uint32_t, uint32_t>>{{request.byte_address, request.byte_address + 4}});
        } else {
            trace_->mbar_rmw_end(cycle_ + 1, update.wake_phase.has_value());
        }
        shmem.a_write_beat = rmw_write_round(update);
        // A warp's RMW: its write is serviced at this grant and is at the RAM
        // shmem.port_a_depth cycles from now.
        if (const auto warp = request.warp; warp.has_value()) {
            sanitizer_.record_simt_shmem_grant(cycle_, SimtShmemHolder::write_side, 0, cycle_ + config_.shmem_port_a_depth);
            shmem.write_serviced = warp;
            shmem.a_write_beat->last_of_warp = warp;
        }
        return;
    }
    }
}

// The store's next round: its lanes' words enter the A-write pipeline. The last round carries
// the depbar completion and its warp to the RAM.
Machine::WriteBeat Machine::store_round() {
    const auto& serve = *write_serve_.cur();
    const auto round = serve.access.granted;
    const auto rounds = serve.access.rounds;
    if (round == 0) {
        trace_->shmem_begin(ShmemService::a_write, cycle_, "sts",
            "warp=" + std::to_string(serve.warp) + ", rounds=" + std::to_string(rounds), TraceCategory::shmem);
    }
    trace_->shmem_grant(cycle_, ShmemService::a_write, ShmemClient::simt);
    // The sanitizer also checks here that the round writes no live mbar.
    sanitizer_.record_simt_shmem_grant(cycle_, SimtShmemHolder::write_side, 0, cycle_ + config_.shmem_port_a_depth);
    WriteBeat beat;
    for (const auto lane : round_lanes(serve.access, round)) {
        ShmemWrite write{serve.access.address[lane], {}};
        for (uint32_t byte = 0; byte < 4; ++byte) write.bytes.push_back(static_cast<uint8_t>(serve.data[lane] >> (8 * byte)));
        beat.writes.push_back(write);
    }
    if (round + 1 == rounds) {
        beat.sts_done = DepbarEvent{serve.warp, serve.depbar};
        beat.last_of_warp = serve.warp;
        trace_->shmem_end(ShmemService::a_write, cycle_ + 1);
    }
    return beat;
}

// The placement round granted on the port-B write enters its pipeline. Its last round frees the
// TMA sector register: the pipeline holds the bytes from then on.
void Machine::serve_b_write(Wires& w) {
    auto& shmem = w.shmem;
    if (shmem.b_write == BWriteUser::none) return;
    const bool start = shmem.b_write == BWriteUser::tma_start;
    auto request = start ? *w.tma.placement : *tma_write_txn_.cur();
    shmem.b_write_beat = placement_round(request, start);
    ++request.next_round;
    shmem.tma_write_changed = true;
    if (request.next_round != request.rounds) {
        shmem.tma_write_after = std::move(request);
        return;
    }
    shmem.tma_sector_released = !request.run.zero_fill;
    shmem.tma_write_after.reset();
}

// ===========================================================================
// The two sides' stages
// ===========================================================================

// The two sides' stages move, from Q and this cycle's grants. On each side: serve frees at its
// last round's grant (or when the RMW engine takes its request), the collect stage's access
// enters serve once its registers are at the RF output, and the queue's head enters the collect
// stage. A try_wait installs its wait slot as it leaves the queue.
void Machine::advance_shmem_sides(Wires& w) {
    auto& shmem = w.shmem;
    const auto& read = read_serve_.cur();
    const auto& write = write_serve_.cur();
    const std::array<bool, shmem_sides> serve_frees{
        !read.has_value() ||
            (shmem.a_read.user == AReadUser::read_side && read->access.granted + 1 == read->access.rounds),
        !write.has_value() || shmem.simt_rmw_started ||
            (shmem.a_write.user == AWriteUser::store && write->access.granted + 1 == write->access.rounds)};
    for (const auto queue : shmem_side_queues) {
        const auto side = queue_index(queue);
        const bool write_side = queue == MemoryQueue::shmem_write;
        const auto& collect = collects_[side].cur();
        if (collect.has_value() && collect_ready(*collect) && serve_frees[side]) {
            if (write_side) {
                shmem.write_serve_in = write_serve_from(*collect);
            } else {
                shmem.read_serve_in = read_serve_from(*collect);
            }
            shmem.collect_out[side] = true;
        }
        if (!head_may_leave(queue)) continue;
        if (collect.has_value() && !shmem.collect_out[side]) {
            trace_->shmem_head_wait(write_side);
            continue;
        }
        pop_queue(w, queue);
        const auto& head = queues_[side].cur().front();
        if (is_mbar_try_wait(head.instruction.opcode)) {
            shmem.wait_slot = IntoSlot<MbarWaitSlot>{head.warp, wait_slot_for(head)};
        }
    }
}

// A collect stage's access has its registers at the RF output: an lds its address, an sts its
// address and its data. An access that reads no vector register is ready at once.
bool Machine::collect_ready(const ShmemCollect& collect) const {
    const auto opcode = collect.entry.instruction.opcode;
    if (opcode == Opcode::lds) return collect.address_read && collect.wait == 0;
    if (opcode == Opcode::sts) return collect.address_read && collect.data_read && collect.wait == 0;
    return true;
}

// The read side's access entering serve: an lds's lanes' addresses (base + immediate) and bank
// rounds, an lds.uni's one access, or a probe.
Machine::ReadServe Machine::read_serve_from(const ShmemCollect& collect) const {
    const auto& entry = collect.entry;
    const auto& inst = entry.instruction;
    ReadServe serve;
    serve.warp = entry.warp;
    serve.pc = entry.pc;
    serve.instruction = inst;
    if (is_mbar_predicate_writer(inst.opcode)) {
        MbarReadRequest request;
        request.test = is_mbar_test_wait(inst.opcode);
        request.warp = entry.warp;
        request.predicate_dst = inst.dst;
        request.byte_address = entry_mbar_address(entry);
        request.parity = entry_parity(entry);
        request.pc = entry.pc;
        request.instruction = inst;
        serve.probe = request;
        serve.access.rounds = 1;
        return serve;
    }
    serve.uniform = inst.opcode == Opcode::lds_uni;
    serve.access = serve.uniform ? *uniform_shmem_round(entry, entry_uniform(entry, inst.src0), true)
                                 : *shmem_rounds(entry, collect.address, true);
    serve.dst = inst.dst;
    serve.mask = entry.lanes;
    serve.depbar = inst.control.set_depbar;
    return serve;
}

// The write side's access entering serve: an sts's addresses, rounds and each accessing lane's
// word, or a barrier change's or an atomic's request.
Machine::WriteServe Machine::write_serve_from(const ShmemCollect& collect) const {
    const auto& entry = collect.entry;
    const auto& inst = entry.instruction;
    WriteServe serve;
    serve.warp = entry.warp;
    serve.pc = entry.pc;
    serve.instruction = inst;
    serve.depbar = inst.control.set_depbar;
    if (inst.opcode != Opcode::sts) {
        serve.rmw = entry_rmw_request(entry);
        serve.dst = inst.dst;
        serve.mask = entry.lanes;
        return serve;
    }
    // Two lanes on one word is undefined (the sanitizer's PANIC). The machine writes both in
    // round order, so the highest active lane's word lands.
    serve.access = *shmem_rounds(entry, collect.address, true);
    for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
        if ((serve.access.lanes >> lane & 1) != 0) serve.data[lane] = collect.data[lane];
    }
    return serve;
}

// A try_wait's wait slot (its warp's), installed as it leaves the queue: a wake that comes
// while its probe travels finds it.
Machine::MbarWaitSlot Machine::wait_slot_for(const QueuedEntry& entry) const {
    MbarWaitSlot slot;
    slot.byte_address = entry_mbar_address(entry);
    slot.parity = entry_parity(entry);
    slot.predicate_dst = entry.instruction.dst;
    return slot;
}

// ---- The sides' and the write-back buffer's RF ports ----

// A collect stage's RF read request, from Q (next_collect_register): the read side's lds
// address, or the write side's sts address with its data as a pair wanted in the same cycle.
std::optional<Machine::RfReadRequest> Machine::collect_rf_read(MemoryQueue side) const {
    const bool write_side = side == MemoryQueue::shmem_write;
    const auto& collect = collects_[queue_index(side)].cur();
    if (!collect.has_value()) return std::nullopt;
    const auto& inst = collect->entry.instruction;
    if (inst.opcode != (write_side ? Opcode::sts : Opcode::lds)) return std::nullopt;
    const auto next = [&](bool with_address) {
        return next_collect_register(inst, write_side, collect->address_read, collect->data_read, with_address);
    };
    const auto reg = next(false);
    if (!reg.has_value()) return std::nullopt;
    return RfReadRequest{collect->entry.warp, *reg, next(true)};
}

// Each collect stage takes its RF read grant and latches the words (collect_read). The read of
// an instruction's last vector register (an lds's address, an sts's data) lowers its read
// depbar.
void Machine::take_collect_reads(Wires& w) {
    for (const auto side : shmem_side_queues) {
        const auto request = collect_rf_read(side);
        if (!request.has_value()) continue;
        const auto& grant = w.rf_read.granted[collect_reader(side)];
        if (!grant.words.has_value()) {
            trace_->shmem_bank_wait(side == MemoryQueue::shmem_write);
            continue;
        }
        const auto& stage = *collects_[queue_index(side)].cur();
        const bool write_side = side == MemoryQueue::shmem_write;
        auto& sampled = w.collect_sampled[queue_index(side)];
        const auto latch = [&](uint8_t reg, const LaneWords& words, bool named) {
            sanitizer_.record_async_reader_done(stage.entry.warp, reg, AsyncReader::shmem_collect);
            const auto got = collect_read(stage.entry.instruction, write_side, stage.address_read, named);
            if (got.address) sampled.address = words;
            if (got.data) sampled.data = words;
        };
        latch(request->reg, *grant.words, true);
        if (grant.pair_words.has_value()) latch(*request->pair, *grant.pair_words, false);
    }
    for (const auto side : shmem_side_queues) {
        const auto& sampled = w.collect_sampled[queue_index(side)];
        if (!(side == MemoryQueue::shmem_write ? sampled.data : sampled.address).has_value()) continue;
        const auto& entry = collects_[queue_index(side)].cur()->entry;
        lower_read_depbar(w, entry.warp, entry.instruction);
    }
}

// The write-back entries' RF write requests, one per entry: a complete entry's load result,
// its lanes enabled, its depbar cleared as it lands.
std::vector<std::optional<RfWrite>> Machine::writeback_rf_writes() const {
    std::vector<std::optional<RfWrite>> writes(writeback_.count());
    for (uint32_t index = 0; index < writeback_.count(); ++index) {
        const auto& entry = writeback_[index].cur();
        if (!entry.has_value() || !entry->complete()) continue;
        writes[index] = RfWrite{entry->warp, entry->dst, entry->words, entry->mask, entry->depbar, {entry->dst}};
    }
    return writes;
}

// The old-word register's RF write request, once its word is in: the word to each of the
// atomic's lanes, its depbar cleared as it lands.
std::optional<RfWrite> Machine::atomic_return_rf_write() const {
    const auto& old = atomic_return_.cur();
    if (!old.has_value() || !old->word.has_value()) return std::nullopt;
    return RfWrite{old->warp, old->dst, LaneWords(config_.lanes, *old->word), old->mask, old->depbar, {old->dst}};
}

// Shared memory's local late-write select (write-back entries and the atomic old-word register):
// forwards the single granted shmem write onto the RF's shared late-write bus.
std::optional<RfWrite> Machine::shmem_rf_write(
    const RfWriteRequests& requests, const RfWriterLines<uint8_t>& granted) const {
    std::optional<RfWrite> selected;
    const auto take = [&](const std::optional<RfWrite>& candidate, uint8_t grant) {
        if (grant == 0) return;
        if (!candidate.has_value()) throw SimError("internal: RF write granted to an empty shmem writer");
        if (selected.has_value()) throw SimError("internal: two shmem RF writers granted in one cycle");
        selected = *candidate;
    };
    for (std::size_t i = 0; i < requests.writeback.size(); ++i) take(requests.writeback[i], granted.writeback[i]);
    take(requests.atomic_return, granted.atomic_return);
    return selected;
}

// The sanitizer's record of a queued access at its issue + 1, with the words it will touch. It
// peeks the address registers as they stand now: a write that lands before the collect stage
// reads them is a WAR PANIC, so the collect stage reads the same words. An address the machine
// will refuse at its collect stage is not recorded. Nothing here feeds the machine.
void Machine::record_queued_access(const QueuedEntry& entry) {
    const auto& inst = entry.instruction;
    const auto at = site(entry);
    const auto operand = [&](uint8_t reg) { return entry_uniform(entry, reg); };
    switch (inst.opcode) {
    case Opcode::lds:
    case Opcode::lds_uni:
    case Opcode::sts: {
        const auto access = inst.opcode == Opcode::lds_uni
            ? uniform_shmem_round(entry, operand(inst.src0), false)
            : shmem_rounds(entry, rf_peek(entry.warp, inst.src0), false);
        if (!access.has_value()) return;
        const auto words = access_addresses(*access);
        const bool store = inst.opcode == Opcode::sts;
        if (store) sanitizer_.check_store_word_collision(at, std::vector<uint64_t>(words.begin(), words.end()), "shmem");
        sanitizer_.check_simt_shmem_access(at, words, !store);
        sanitizer_.record_simt_shmem_issue(at, store ? SimtShmemHolder::write_side : SimtShmemHolder::read_side, 0,
            round_addresses(*access), 4, store);
        return;
    }
    default:
        break;
    }
    const uint32_t base = operand(inst.src0);
    if (is_atomic(inst.opcode)) {
        const auto address = shmem_address(entry, base, false);
        if (!address.has_value()) return;
        sanitizer_.check_simt_shmem_access(at, std::vector<uint32_t>{*address}, false);
        // The warp's access as the sanitizer records it: one 4-byte write round.
        sanitizer_.record_simt_shmem_issue(at, SimtShmemHolder::write_side, 0,
            std::vector<std::vector<uint32_t>>{{*address}}, 4, true);
        return;
    }
    if (base % 8 != 0 || static_cast<uint64_t>(base) + 8 > shmem_bytes()) return;
    if (is_mbar_predicate_writer(inst.opcode)) {
        sanitizer_.check_simt_mbar_probe(at, base);
        sanitizer_.record_simt_shmem_issue(at, SimtShmemHolder::read_side, 0,
            std::vector<std::vector<uint32_t>>{{base}}, 8, false);
        return;
    }
    // An mbar.init makes its mbar live later, at its RMW start (serve_rmw_start).
    sanitizer_.check_simt_mbar_rmw(at, base);
    sanitizer_.record_simt_shmem_issue(at, SimtShmemHolder::write_side, 0,
        std::vector<std::vector<uint32_t>>{{base}}, 8, true);
}

// ---- The registers' next values ----

// Each collect stage's next value: its access leaves for serve, the queue's head enters, the RF
// samples granted now latch. `wait` counts the cycles until those words are at the RF output.
void Machine::drive_shmem_collects(const Wires& w) {
    for (const auto queue : shmem_side_queues) {
        const auto side = queue_index(queue);
        auto& reg = collects_[side];
        const bool out = w.shmem.collect_out[side];
        const bool pop = w.queue_pops[side];
        const auto& [address, data] = w.collect_sampled[side];
        const bool sampled = address.has_value() || data.has_value();
        const bool counting = reg.cur().has_value() && reg.cur()->wait != 0;
        if (!out && !pop && !sampled && !counting) continue;
        auto next = reg.cur();
        if (next.has_value() && next->wait != 0) --next->wait;
        if (out) next.reset();
        if (pop) {
            if (next.has_value()) throw SimError("internal: a queue's head entered a busy collect stage");
            next = ShmemCollect{leaving_head(queue, w), false, false, 0, {}, {}};
        }
        if (sampled) {
            if (!next.has_value() || out || pop) throw SimError("internal: an RF sample for a collect stage that moved");
            if (address.has_value()) {
                next->address = *address;
                next->address_read = true;
            }
            if (data.has_value()) {
                next->data = *data;
                next->data_read = true;
            }
            next->wait = static_cast<uint8_t>(config_.rf_read_latency_cycles - 1);
        }
        reg.set_next(std::move(next), "drive_shmem_collects");
    }
}

// Each serve stage's next value: a granted round is counted and the last one frees the stage
// (the read side's first also names its write-back entry), the RMW engine takes the write
// side's request, and the collect stage's access enters a stage that is empty or frees now.
void Machine::drive_shmem_serves(const Wires& w) {
    {
        const bool granted = w.shmem.a_read.user == AReadUser::read_side;
        const auto& in = w.shmem.read_serve_in;
        if (granted || in.has_value()) {
            auto next = read_serve_.cur();
            if (granted) {
                if (!next.has_value()) throw SimError("internal: an A-read round for an empty read side");
                if (!next->access.started() && !next->probe.has_value()) next->writeback = w.shmem.writeback_reserved;
                ++next->access.granted;
                if (next->access.serviced()) next.reset();
            }
            if (in.has_value()) {
                if (next.has_value()) throw SimError("internal: an access entered a busy read serve stage");
                next = in;
            }
            read_serve_.set_next(std::move(next), "drive_shmem_serves: read");
        }
    }
    const bool granted = w.shmem.a_write.user == AWriteUser::store;
    const bool started = w.shmem.simt_rmw_started;
    const auto& in = w.shmem.write_serve_in;
    if (!granted && !started && !in.has_value()) return;
    auto next = write_serve_.cur();
    if (granted) {
        if (!next.has_value()) throw SimError("internal: an A-write round for an empty write side");
        ++next->access.granted;
        if (next->access.serviced()) next.reset();
    }
    if (started) next.reset();
    if (in.has_value()) {
        if (next.has_value()) throw SimError("internal: an access entered a busy write serve stage");
        next = in;
    }
    write_serve_.set_next(std::move(next), "drive_shmem_serves: write");
}

// Each write-back entry's next value: its RF write is granted (it empties), a load's first
// grant reserves it, a round's words come back into it.
void Machine::drive_writeback(const Wires& w) {
    for (uint32_t index = 0; index < writeback_.count(); ++index) {
        const bool written = w.rf_write.granted.writeback[index] != 0;
        const bool reserved = w.shmem.writeback_reserved == index;
        const bool filled = w.shmem.writeback_fill.has_value() && w.shmem.writeback_fill->entry == index;
        if (!written && !reserved && !filled) continue;
        auto next = written ? std::nullopt : writeback_[index].cur();
        if (reserved) {
            if (next.has_value()) throw SimError("internal: a held write-back entry reserved again");
            const auto& serve = *read_serve_.cur();
            WritebackEntry entry;
            entry.warp = serve.warp;
            entry.dst = serve.dst;
            entry.mask = serve.mask;
            entry.depbar = serve.depbar;
            entry.rounds = serve.access.rounds;
            entry.words.assign(config_.lanes, 0);
            next = std::move(entry);
        }
        if (filled) {
            if (!next.has_value()) throw SimError("internal: a load round for an empty write-back entry");
            for (const auto& [lane, word] : w.shmem.writeback_fill->lanes) next->words.at(lane) = word;
            ++next->returned;
        }
        writeback_[index].set_next(std::move(next), "drive_writeback");
    }
}

// The old-word register's next value: its RF write is granted (it empties), an atomic's RMW
// start reserves it, the RMW's read fills in the old word.
void Machine::drive_atomic_return(const Wires& w) {
    const bool written = w.rf_write.granted.atomic_return != 0;
    if (!written && !w.shmem.atomic_reserved.has_value() && !w.shmem.atomic_fill.has_value()) return;
    auto next = written ? std::nullopt : atomic_return_.cur();
    if (w.shmem.atomic_reserved.has_value()) {
        if (next.has_value()) throw SimError("internal: the old-word register reserved while held");
        next = w.shmem.atomic_reserved;
    }
    if (w.shmem.atomic_fill.has_value()) {
        if (!next.has_value()) throw SimError("internal: an old word for an empty old-word register");
        next->word = w.shmem.atomic_fill;
    }
    atomic_return_.set_next(std::move(next), "drive_atomic_return");
}

// Each warp's shared-memory counts: its unserviced reads, its unserviced writes, its accesses
// not yet at the RAM, and whether a probe of its is out. Issue tests one stored bit per count.
// The bit is set by issue's own access and cleared from the count's Q, so a count that reaches
// zero is seen a cycle late and one that rises is seen at once.
void Machine::drive_shmem_counts(const Wires& w) {
    const auto& cur = shmem_counts_.cur();
    for (uint32_t warp = 0; warp < cur.size(); ++warp) {
        auto next = cur[warp];
        next.reads_nonzero = cur[warp].reads != 0;
        next.writes_nonzero = cur[warp].writes != 0;
        next.not_at_ram_nonzero = cur[warp].not_at_ram != 0;
        if (w.shmem.probe_returned == warp) {
            if (!next.probe) throw SimError("internal: warp " + std::to_string(warp) + "'s probe returned but was not out");
            next.probe = false;
        }
        if (const auto& issued = w.issue.queued;
            issued.has_value() && issued->queue != MemoryQueue::lsu && issued->entry.warp == warp) {
            const bool write = issued->queue == MemoryQueue::shmem_write;
            ++(write ? next.writes : next.reads);
            ++next.not_at_ram;
            (write ? next.writes_nonzero : next.reads_nonzero) = true;
            next.not_at_ram_nonzero = true;
            if (is_mbar_predicate_writer(issued->entry.instruction.opcode)) next.probe = true;
        }
        const auto down = [&](uint32_t& count) {
            if (count == 0) throw SimError("internal: warp " + std::to_string(warp) + "'s shmem count underflow");
            --count;
        };
        if (w.shmem.read_serviced == warp) down(next.reads);
        if (w.shmem.write_serviced == warp) down(next.writes);
        if (w.shmem.read_at_ram == warp) down(next.not_at_ram);
        if (w.shmem.write_at_ram == warp) down(next.not_at_ram);
        if (const auto& sample = w.queue_sample; sample.has_value() && sample->queue != MemoryQueue::lsu &&
            sample->dropped && sample->warp == warp) {
            down(sample->queue == MemoryQueue::shmem_write ? next.writes : next.reads);
            down(next.not_at_ram);
        }
        if (next != cur[warp]) shmem_counts_.set_next(warp, next, "drive_shmem_counts");
    }
}

// The A-read pipeline: the round granted now enters, and the round at the RAM goes on carrying
// the words it sampled.
void Machine::drive_a_read_pipe(const Wires& w) {
    if (w.shmem.a_read_beat.has_value()) a_read_pipe_.push(*w.shmem.a_read_beat, "drive_a_read_pipe");
    if (w.shmem.sampled.has_value()) {
        a_read_pipe_.replace(config_.shmem_port_a_depth - 1, w.shmem.sampled, "drive_a_read_pipe: the RAM's words");
    }
}

// The A-write and port-B write pipelines: the round granted now enters. The last stage is the
// RAM.
void Machine::drive_write_pipes(const Wires& w) {
    if (w.shmem.a_write_beat.has_value()) a_write_pipe_.push(*w.shmem.a_write_beat, "drive_write_pipes: A-write");
    if (w.shmem.b_write_beat.has_value()) b_write_pipe_.push(*w.shmem.b_write_beat, "drive_write_pipes: port-B write");
}

void Machine::drive_shmem_arbiters(const Wires& w) {
    if (w.shmem.arbiters == shmem_arbiters_.cur()) return;
    shmem_arbiters_.set_next(w.shmem.arbiters, "drive_shmem_arbiters");
}

// ---- The warps' bank rounds ----

// The bank rounds of an lds or sts. Every lane that is on is one access to bank (address / 4) %
// shmem_banks, even when two lanes name one word: nothing detects a shared word, and lds.uni is
// the declared broadcast. Round r serves each bank's r-th accessing lane, in ascending lane
// order.
std::optional<Machine::SlotRounds> Machine::shmem_rounds(
    const QueuedEntry& entry, const LaneWords& bases, bool checked) const {
    SlotRounds access;
    std::array<uint32_t, limits::shmem_banks> lanes_on_bank{};
    for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
        if ((entry.lanes >> lane & 1) == 0) continue;
        const auto byte_address = shmem_address(entry, bases[lane], checked);
        if (!byte_address.has_value()) return std::nullopt;
        auto& on_bank = lanes_on_bank[(*byte_address / 4) % config_.shmem_banks];
        access.lanes |= uint64_t{1} << lane;
        access.address[lane] = *byte_address;
        access.round[lane] = static_cast<uint8_t>(on_bank++);
        access.rounds = std::max(access.rounds, on_bank);
    }
    return access;
}

// lds.uni's one access: its address is a uniform register's, it is held as lane 0's, and its
// word goes to every lane (deliver_shmem_read).
std::optional<Machine::SlotRounds> Machine::uniform_shmem_round(
    const QueuedEntry& entry, uint32_t base, bool checked) const {
    const auto address = shmem_address(entry, base, checked);
    if (!address.has_value()) return std::nullopt;
    SlotRounds access;
    access.lanes = 1;
    access.address[0] = *address;
    access.rounds = 1;
    return access;
}

// A round's lanes, one per bank at most, in bank order: bank b's lane is the one of its lanes
// whose round it is.
Bounded<uint8_t, limits::shmem_banks> Machine::round_lanes(const SlotRounds& access, uint32_t round) const {
    std::array<int, limits::shmem_banks> lane_on_bank;
    lane_on_bank.fill(-1);
    for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
        if (access.in_round(lane, round)) lane_on_bank[(access.address[lane] / 4) % config_.shmem_banks] = static_cast<int>(lane);
    }
    Bounded<uint8_t, limits::shmem_banks> lanes;
    for (uint32_t bank = 0; bank < config_.shmem_banks; ++bank) {
        if (lane_on_bank[bank] >= 0) lanes.push_back(static_cast<uint8_t>(lane_on_bank[bank]));
    }
    return lanes;
}

// One lane's address: its base plus the immediate. A bad address is the machine's PANIC when
// `checked`, and no address otherwise (the sanitizer's early look).
std::optional<uint32_t> Machine::shmem_address(const QueuedEntry& entry, uint32_t base, bool checked) const {
    const auto address = static_cast<int64_t>(base) + entry.instruction.imm;
    const char* problem = nullptr;
    if (address < 0 || address > std::numeric_limits<uint32_t>::max()) {
        problem = "shmem address arithmetic overflow";
    } else if (address % 4 != 0) {
        problem = "unaligned 32-bit shmem access";
    } else if (static_cast<uint64_t>(address) + 4 > shmem_bytes()) {
        problem = "shmem access out of bounds";
    }
    if (problem == nullptr) return static_cast<uint32_t>(address);
    if (checked) panic(entry, problem);
    return std::nullopt;
}

} // namespace nanosm
