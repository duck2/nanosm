// Global memory as the machine sees it: the request channel the TMA and the load / store unit
// share, and the memory controller (its queue, the bus, the write acknowledgements).
// The controller is a placeholder outside the SM, and its state is its own. It takes in at
// most one sector request a core cycle. It gives out a read's beats into the ingress FIFO, in
// request order within a stream, and one acknowledgement per write. A read is ready for the
// bus gmem.latency_dram_ticks after its request, a write at once, and a write's
// acknowledgement comes that many ticks after its last beat.
// Its clock is the DRAM's: a core cycle holds zero, one or several DRAM ticks.
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"
#include "machine/internal.hpp"

#include <algorithm>
#include <cstring>
#include <set>
#include <utility>

namespace nanosm {

// ---------------------------------------------------------------------------
// The placeholder controller and the request channel
// ---------------------------------------------------------------------------

// The sectors the controller holds: its queue's and the one on the bus.
std::size_t Machine::gmem_outstanding_sectors() const {
    return gmem_queue_.size() + (gmem_bus_.has_value() ? 1 : 0);
}

// The request channel's decision: at most one request a core cycle, and only while the
// controller has room (gmem.queue_sectors, the sector on the bus counted). The TMA and the LSU
// alternate when both ask. Of the TMA's two, a store's write at the egress request pointer
// goes before the walker's read.
Machine::RequestChannel Machine::select_request_channel(const TmaRequests& tma, const LsuRequestWant& lsu) {
    using Sector = TmaWalkerPlan::Sector;
    RequestChannel channel;
    const auto outstanding = gmem_outstanding_sectors();
    const bool ready = outstanding < config_.gmem_queue_sectors;
    const bool tma_turn = !(request_channel_last_.cur() == GmemClient::tma && lsu.command.has_value());
    const bool walker_reads = tma.walker.has_value() && tma.walker->sector == Sector::load;
    if (ready && tma_turn && tma.write_request) {
        channel.granted = GmemClient::tma;
        channel.tma_write = true;
    } else if (ready && tma_turn && walker_reads) {
        channel.granted = GmemClient::tma;
        channel.walker_proceeds = true;
    }
    // A zero fill and a store sector's source read do not use the channel (apply_tma_walker).

    const auto* lsu_command = lsu_request_candidate(channel.tma_write);
    const bool ready_after = outstanding + (channel.granted.has_value() ? 1 : 0) < config_.gmem_queue_sectors;
    if (lsu_command != nullptr) {
        if (!ready_after) { // the controller has no room
            ++trace_->lsu_counters().lsu_request_wait_cycles;
            ++lsu_phases_[lsu_command->id].request_wait;
        } else if (!channel.granted.has_value()) {
            channel.granted = GmemClient::lsu;
            channel.lsu_command = lsu_command->id;
        }
    }

    assign_channel_requests(channel, tma);
    return channel;
}

// Builds the request the channel accepted and gives it its id. A zero fill takes its id later
// in the cycle (apply_tma_walker): ids appear in traces, so that order must not change.
void Machine::assign_channel_requests(RequestChannel& channel, const TmaRequests& tma) {
    if (channel.tma_write) {
        const auto* slot = egress_request_slot(false);
        channel.tma_write_id = next_gmem_request_id_++;
        channel.egress_requested = true;
        channel.accepted = write_request(*slot, GmemClient::tma, channel.tma_write_id, std::nullopt);
    }
    // The walker's read sector (a store sector has no id yet).
    if (channel.walker_proceeds) {
        channel.walker_id = next_gmem_request_id_++;
        accept_tma_read(channel, *tma.walker);
    }
    if (channel.granted == GmemClient::lsu) accept_lsu_request(channel);
}

// The request channel's arbitration register: the client whose request was accepted last.
void Machine::drive_request_channel(const Wires& w) {
    if (!w.channel.accepted.has_value()) return;
    const auto client = *w.channel.granted;
    if (client != request_channel_last_.cur()) request_channel_last_.set_next(client, "drive_request_channel");
}

// The TMA walker's sector read, as a request. Its run is its read record on the TMA stream.
void Machine::accept_tma_read(RequestChannel& channel, const TmaWalkerPlan& plan) {
    GmemSectorRequest request;
    request.id = channel.walker_id;
    request.command = plan.run.command;
    request.stream = tma_stream;
    request.sector_address = plan.sector_address;
    request.ready_dram_tick = dram_tick_ + config_.gmem_latency_dram_ticks;
    request.load = true;
    request.owner = GmemSectorRequest::Owner::tma_load;
    request.beats = beats_per_sector(config_);
    channel.new_tma_read = plan.run;
    sanitizer_.record_ordered_request(tma_stream, request.id);
    channel.accepted = std::move(request);
}

// The LSU command's next request: a store's write from the egress request pointer (a scalar
// store's takes a tag), or a read on the LSU stream with its read record.
void Machine::accept_lsu_request(RequestChannel& channel) {
    const auto& command = *find_lsu_command(channel.lsu_command);
    channel.lsu_id = next_gmem_request_id_++;
    if (is_store(command.kind)) {
        const auto* slot = egress_request_slot(false);
        if (slot->index != command.requests_emitted) throw SimError("internal egress slot out of request order");
        std::optional<uint32_t> tag;
        if (command.kind == LsuKind::scalar_store) tag = free_id_tag();
        channel.lsu_tag = tag;
        channel.egress_requested = true;
        channel.accepted = write_request(*slot, GmemClient::lsu, channel.lsu_id, tag);
        channel.accepted->ack_record = command.ack_record;
    } else {
        // Every LSU read is on the one LSU stream: the load buffer takes data in request order.
        channel.accepted = lsu_read_request(command, channel.lsu_id);
        sanitizer_.record_ordered_request(lsu_stream, channel.lsu_id);
        const auto& sector = command.sectors.at(command.requests_emitted);
        LsuRead record;
        record.kind = command.kind == LsuKind::vector_load ? LsuReadKind::vector
            : command.kind == LsuKind::uniform_load ? LsuReadKind::uniform : LsuReadKind::gather;
        record.slot = command.slot;
        record.lane = static_cast<uint8_t>(sector.lane);
        record.word_offset = static_cast<uint8_t>(sector.word_offset);
        record.command = command.id;
        channel.new_lsu_read = record;
    }
    auto& counters = trace_->lsu_counters();
    ++counters.lsu_sectors;
    counters.lsu_bytes += config_.gmem_sector_bytes;
    if (command.requests_emitted + 1 == command.requests_total) {
        lsu_phases_[command.id].requests_done_cycle = cycle_;
    }
}

// Which queue entry goes on the bus next: the front, when its ready tick has come. That is
// stricter than what the SM relies on (reads in request order within a stream, a sector's
// beats together, writes never reordered: their data waits in egress FIFO order). The other
// orders are test seams (ControllerTestOrder, machine.hpp).
std::optional<std::size_t> Machine::select_controller_entry() const {
    if (gmem_queue_.empty()) return std::nullopt;
    const auto servable = [&](const GmemSectorRequest& entry) {
        return entry.ready_dram_tick <= dram_tick_;
    };
    const auto ordered_read = [&](const GmemSectorRequest& entry) {
        return entry.load && entry.stream < config_.lsu_read_streams;
    };
    const auto& front = gmem_queue_.front();
    switch (controller_test_order_) {
    case ControllerTestOrder::fifo:
        break;
    case ControllerTestOrder::illegal_ordered_reorder:
        if (ordered_read(front)) {
            for (std::size_t index = 1; index < gmem_queue_.size(); ++index) {
                const auto& entry = gmem_queue_[index];
                if (entry.load && entry.stream == front.stream && servable(entry)) return index;
            }
        }
        break;
    case ControllerTestOrder::interleave_ordered_streams:
        // Legal: within the leading run of reads, serve the oldest read of an
        // ordered stream other than the last one served, if it is that
        // stream's oldest queued entry. Never reorders within an ID.
        if (ordered_read(front) && last_served_read_stream_ == front.stream) {
            std::set<uint32_t> seen;
            for (std::size_t index = 0; index < gmem_queue_.size() && gmem_queue_[index].load; ++index) {
                const auto& entry = gmem_queue_[index];
                const bool first_of_stream = seen.insert(entry.stream).second;
                if (index != 0 && first_of_stream && ordered_read(entry) &&
                    entry.stream != front.stream && servable(entry)) {
                    return index;
                }
            }
        }
        break;
    }
    if (servable(front)) return 0;
    return std::nullopt;
}

// The controller's part of one core cycle: the accepted request enters its queue (and may go
// on an idle bus this same cycle), then this cycle's DRAM ticks run. A core cycle holds
// gmem.dram_clock_hz / core.clock_hz ticks, the remainder carried in dram_phase_: zero, one or
// several.
void Machine::step_gmem_controller(Wires& w) {
    if (w.channel.accepted.has_value()) {
        if (gmem_outstanding_sectors() >= config_.gmem_queue_sectors) {
            throw SimError("internal gmem request accepted without request-ready");
        }
        gmem_queue_.push_back(*w.channel.accepted);
        trace_->gmem_sector_enqueue();
        trace_->gmem_queue_depth(cycle_, gmem_outstanding_sectors());
    }
    bool return_ready_low = false;
    const auto whole_ticks = config_.dram_clock_hz / config_.core_clock_hz;
    const auto remainder = config_.dram_clock_hz % config_.core_clock_hz;
    if (whole_ticks > 1024) throw SimError("DRAM/core clock ratio exceeds simulator limit");
    for (uint64_t i = 0; i < whole_ticks; ++i) {
        ++dram_tick_;
        tick_gmem_controller(w, return_ready_low);
    }
    if (remainder == 0) return;
    if (dram_phase_ >= config_.core_clock_hz - remainder) {
        dram_phase_ -= config_.core_clock_hz - remainder;
        ++dram_tick_;
        tick_gmem_controller(w, return_ready_low);
    } else {
        dram_phase_ += remainder;
    }
}

// One DRAM tick: deliver the write acknowledgements due, start the next entry on an idle bus,
// move one beat. A read beat needs room in the ingress FIFO, counted from its occupancy at the
// cycle's start plus the beats already written this cycle: room a pop frees this cycle counts
// from the next. Without room the beat is held and the bus waits.
void Machine::tick_gmem_controller(Wires& w, bool& return_ready_low) {
    deliver_write_acks(w);
    const auto head = w.controller.egress_slots_freed; // the data FIFO's head, after this cycle's pops
    // Writes leave in FIFO order: the head is the slot of the oldest accepted
    // request (the running numbers are the simulator's check of it).
    const auto head_slot = [&]() -> const EgressSector& {
        if (head >= egress_data_.readable()) {
            throw SimError("internal fall-through: egress slot on the bus before it is visible");
        }
        return egress_data_.front(head);
    };
    if (!gmem_bus_.has_value()) {
        auto selected = select_controller_entry();
        // One bus, one direction at a time: between the last beat one way and the first beat
        // the other way it is idle for at least gmem.turnaround_dram_ticks (ticks it was idle
        // anyway count).
        if (selected.has_value() && gmem_last_beat_tick_.has_value() &&
            gmem_queue_[*selected].load != gmem_last_beat_load_ &&
            dram_tick_ - *gmem_last_beat_tick_ <= config_.gmem_turnaround_dram_ticks) {
            ++trace_->lsu_counters().gmem_turnaround_ticks;
            selected.reset();
        }
        if (selected.has_value()) {
            const auto entry = gmem_queue_.begin() + static_cast<std::ptrdiff_t>(*selected);
            // A turn is counted when an entry of the other direction starts on the bus, whether
            // or not it waited for the turnaround.
            if (gmem_last_beat_tick_.has_value() && entry->load != gmem_last_beat_load_) {
                ++trace_->lsu_counters().gmem_bus_turns;
            }
            gmem_bus_ = std::move(*entry);
            gmem_queue_.erase(entry);
            auto& request = *gmem_bus_;
            if (request.load) { // the sector as DRAM holds it when its burst starts
                last_served_read_stream_ = request.stream;
                request.data.assign(config_.gmem_sector_bytes, 0);
                const auto available = std::min<uint64_t>(
                    config_.gmem_sector_bytes, gmem_.size() - request.sector_address);
                std::memcpy(request.data.data(),
                    gmem_.data() + static_cast<std::size_t>(request.sector_address),
                    static_cast<std::size_t>(available));
            } else if (head >= egress_data_.readable() || egress_data_.front(head).id != request.egress_slot) {
                throw SimError("internal write request is not at the egress FIFO head");
            }
            std::string owner = "lsu";
            if (request.owner == GmemSectorRequest::Owner::tma_load) owner = "tma load";
            if (request.owner == GmemSectorRequest::Owner::tma_store) owner = "tma store";
            trace_->gmem_bus_begin(
                cycle_, request.id, request.sector_address, request.load, std::move(owner));
            trace_->gmem_queue_depth(cycle_, gmem_outstanding_sectors());
        }
    }
    if (!gmem_bus_.has_value()) return;

    auto& request = *gmem_bus_;
    if (request.next_beat >= request.beats) throw SimError("gmem request has no bus beats left");
    const uint32_t offset = request.next_beat * config_.gmem_bus_bytes_per_dram_tick;
    const uint32_t size = std::min(
        config_.gmem_bus_bytes_per_dram_tick, config_.gmem_sector_bytes - offset);
    if (request.load) {
        const uint64_t capacity =
            static_cast<uint64_t>(config_.lsu_ingress_sectors) * config_.gmem_sector_bytes;
        // In bytes: the FIFO counts 4-byte words, a beat's size is bytes.
        uint64_t occupied = 4 * ingress_.count();
        for (const auto& beat : w.controller.ingress_beats) occupied += beat.bytes.size();
        if (occupied + size > capacity) {
            if (!return_ready_low) { // counted once a core cycle
                return_ready_low = true;
                ++trace_->lsu_counters().lsu_ingress_full_cycles;
            }
            return;
        }
        IngressBeat beat;
        beat.request = request.id;
        beat.stream = static_cast<uint8_t>(request.stream);
        beat.offset = offset;
        beat.bytes.assign(request.data.begin() + offset, request.data.begin() + offset + size);
        w.controller.ingress_beats.push_back(std::move(beat));
        probe(LsuEdge::bus_read_beat, request.id, offset, size);
    } else {
        const auto& slot = head_slot();
        // AXI write strobes: the controller never writes an unselected byte.
        for (uint32_t byte = offset; byte < offset + size; ++byte) {
            if (((request.byte_enable >> byte) & 1u) == 0) continue;
            gmem_[static_cast<std::size_t>(request.sector_address + byte)] = slot.data[byte];
        }
        probe(LsuEdge::bus_write_beat, request.id, offset, size);
    }
    ++request.next_beat;
    gmem_last_beat_tick_ = dram_tick_;
    gmem_last_beat_load_ = request.load;
    trace_->gmem_bus_beat(cycle_, dram_tick_, request.id);
    if (request.next_beat != request.beats) return;

    auto complete = std::move(request);
    gmem_bus_.reset();
    trace_->gmem_bus_end(cycle_ + 1, complete.id, config_.gmem_sector_bytes);
    trace_->gmem_queue_depth(cycle_, gmem_outstanding_sectors());
    if (!complete.load) {
        ++w.controller.egress_slots_freed; // its last beat has left: the slot is free
        finish_gmem_write(std::move(complete));
    }
}

// The most write sectors whose last beat fell within the last
// gmem.latency_dram_ticks + extra_dram_ticks DRAM ticks: the one bus finishes
// at most one sector every beats-per-sector ticks.
uint32_t Machine::write_acks_in_flight_max(uint32_t extra_dram_ticks) const {
    const uint64_t window = uint64_t{config_.gmem_latency_dram_ticks} + extra_dram_ticks;
    const uint64_t per_sector = beats_per_sector(config_);
    return static_cast<uint32_t>((window + per_sector - 1) / per_sector + 1);
}

// A write's last beat has left the bus. Its acknowledgement comes gmem.latency_dram_ticks
// later (DRAM ticks), the same for the TMA and the LSU, and only then is the TMA's credit
// returned or the store's record counted down.
void Machine::finish_gmem_write(GmemSectorRequest request) {
    WriteAck ack;
    ack.dram_tick = dram_tick_ + config_.gmem_latency_dram_ticks;
    ack.request = request.id;
    ack.command = request.command;
    ack.ack_record = request.ack_record;
    ack.client = request.owner == GmemSectorRequest::Owner::tma_store ? GmemClient::tma : GmemClient::lsu;
    if (ack.client == GmemClient::lsu && request.stream >= config_.lsu_read_streams)
        ack.tag = request.stream - config_.lsu_read_streams;
    pending_write_acks_.push_back(ack);
    // At most one acknowledgement per write sector whose last beat is less than the latency old.
    if (pending_write_acks_.size() > write_acks_in_flight_max(0)) {
        throw SimError("internal: more write acknowledgements pending than writes can be in flight");
    }
}

// The acknowledgements due this tick. A TMA's returns its sector credit and counts one off its
// store's record (tma_store_records_). An LSU's returns its tag, if it has one, and counts one
// off its store's record (store_acks_). A store whose record owes none completes the next
// cycle (complete_stores, complete_tma_stores).
void Machine::deliver_write_acks(Wires& w) {
    while (!pending_write_acks_.empty() && pending_write_acks_.front().dram_tick <= dram_tick_) {
        const auto ack = pending_write_acks_.front();
        pending_write_acks_.pop_front();
        probe(LsuEdge::write_ack, ack.request, 0, 0);
        if (ack.client == GmemClient::tma) {
            ++w.controller.tma_credit_releases;
            const auto& records = tma_store_records_.cur();
            if (ack.ack_record >= records.size() || !records[ack.ack_record].valid ||
                records[ack.ack_record].command != ack.command) {
                throw SimError("internal: TMA store #" + std::to_string(ack.command) +
                    "'s write was acknowledged to a record that is not its own");
            }
            auto& acks = w.controller.tma_store_acks;
            if (acks.empty()) acks.assign(records.size(), 0);
            if (++acks.at(ack.ack_record) > records[ack.ack_record].writes_owed) {
                throw SimError("internal: TMA store #" + std::to_string(ack.command) +
                    " got more acknowledgements than it made writes");
            }
            continue;
        }
        if (ack.tag.has_value()) w.controller.freed_tags.push_back(*ack.tag);
        // A store holds its record until its last acknowledgement.
        const auto& record = store_acks_.cur().at(ack.ack_record);
        if (!record.valid || record.command != ack.command) {
            throw SimError("internal: LSU store #" + std::to_string(ack.command) +
                "'s write was acknowledged to a record that is not its own");
        }
        auto& acks = w.controller.store_acks;
        if (acks.empty()) acks.assign(store_acks_.count(), 0);
        if (++acks.at(ack.ack_record) > record.acks_owed) {
            throw SimError("internal: LSU store #" + std::to_string(ack.command) +
                " got more acknowledgements than it sent sectors");
        }
    }
}

} // namespace nanosm
