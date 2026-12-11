// The load / store unit: the register file's path to global memory. In this file: the commands'
// plans and requests, the ingress FIFO's read port, the load and store buffers' register-file
// stages, the egress FIFO's write port, the queue's head and the command slots, and the unit's
// register drivers. The memory controller is src/machine/gmem.cpp.
// Units: a word is 4 bytes, a sector gmem.sector_bytes, a beat the bytes of one DRAM tick on
// the bus. The ingress FIFO holds words, the egress FIFO whole sectors (slots). Times are core
// cycles, except a request's ready_dram_tick.
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"
#include "machine/internal.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <sstream>
#include <utility>

namespace nanosm {

namespace {

uint64_t full_byte_enable(uint32_t sector_bytes) {
    return sector_bytes == 64 ? ~0ull : (1ull << sector_bytes) - 1;
}

} // namespace

void Machine::probe(LsuEdge edge, uint64_t id, uint64_t aux, uint32_t bytes) {
    if (!edge_probe_enabled_) return;
    edge_events_.push_back({cycle_, dram_tick_, edge, id, aux, bytes});
}

// ---------------------------------------------------------------------------
// The commands' plans and request generation
// ---------------------------------------------------------------------------

bool Machine::is_store(LsuKind kind) {
    return kind == LsuKind::vector_store || kind == LsuKind::scalar_store;
}

// A command's plan: one sector request per active lane at the lane's address (base + immediate),
// one in all for an ldg.uni. `bases` is the address register as read (an ldg.uni's uniform base
// in lane 0). PANICs on a misaligned or out-of-bounds address. Two lanes of a store naming one
// word (a stg.v8: one sector) is the sanitizer's PANIC only: the machine sends both writes.
Machine::LsuFrontEnd::Plan Machine::plan_lsu_command(const LsuCommand& command, const LaneWords& bases) const {
    const auto& inst = command.instruction;
    LsuFrontEnd::Plan plan;
    plan.command = command.id;
    const auto checked_address = [&](uint32_t base) {
        const auto address = static_cast<int64_t>(base) + inst.imm;
        if (address < 0) panic(command, "gmem address arithmetic underflow");
        return static_cast<uint64_t>(address);
    };
    switch (command.kind) {
    case LsuKind::vector_load:
    case LsuKind::vector_store: {
        // A lane's sector is that lane's rD..rD+7 (a store: rS..rS+7). An inactive lane's address
        // is never checked.
        if (config_.gmem_sector_bytes != 32) { // refused at kernel load (qtxc's check_kernel)
            throw SimError("internal: " + opcode_name(inst.opcode) + " planned on a profile without 32-byte sectors");
        }
        std::vector<uint64_t> named;
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            if ((command.lanes >> lane & 1) == 0) continue;
            const auto address = checked_address(bases[lane]);
            if (address % config_.gmem_sector_bytes != 0) {
                panic(command, opcode_name(inst.opcode) + " address " + std::to_string(address) +
                    " is not " + std::to_string(config_.gmem_sector_bytes) + "-byte aligned");
            }
            if (address > gmem_.size() || gmem_.size() - address < config_.gmem_sector_bytes) {
                panic(command, "gmem access out of bounds");
            }
            named.push_back(address);
            plan.sectors.push_back({address, lane, 0});
        }
        if (command.kind == LsuKind::vector_store) {
            sanitizer_.check_store_word_collision(site(command), named, "gmem sector");
        }
        break;
    }
    case LsuKind::scalar_load:
    case LsuKind::scalar_store: {
        std::vector<uint64_t> words;
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            if ((command.lanes >> lane & 1) == 0) continue;
            const auto address = checked_address(bases[lane]);
            if (address % 4 != 0) panic(command, "unaligned 32-bit gmem access");
            if (address > gmem_.size() || gmem_.size() - address < 4) {
                panic(command, "gmem access out of bounds");
            }
            words.push_back(address);
            const uint64_t sector = address / config_.gmem_sector_bytes * config_.gmem_sector_bytes;
            plan.sectors.push_back({sector, lane, static_cast<uint32_t>(address - sector)});
        }
        if (command.kind == LsuKind::scalar_store) sanitizer_.check_store_word_collision(site(command), words, "gmem");
        break;
    }
    case LsuKind::uniform_load: {
        const auto address = checked_address(bases.at(0));
        if (address % 4 != 0) panic(command, "unaligned 32-bit gmem access");
        if (address > gmem_.size() || gmem_.size() - address < 4) {
            panic(command, "gmem access out of bounds");
        }
        const uint64_t sector = address / config_.gmem_sector_bytes * config_.gmem_sector_bytes;
        plan.sectors.push_back({sector, 0, static_cast<uint32_t>(address - sector)});
        break;
    }
    }
    plan.requests_total = static_cast<uint32_t>(plan.sectors.size());
    return plan;
}

// The command an entry leaving the queue (with its sample) becomes:
// unplanned, its number and slot still to be given.
Machine::LsuCommand Machine::lsu_command_from(const QueuedEntry& entry) const {
    const auto& inst = entry.instruction;
    LsuCommand command;
    command.warp = entry.warp;
    command.pc = entry.pc;
    command.instruction = inst;
    command.depbar = inst.control.set_depbar;
    // Only a stg.v8 uses this copy (take_lsu_store_read). The other forms' read depbar is
    // lowered from the instruction (take_lsu_collect_read).
    command.read_depbar = inst.control.read_depbar;
    command.lanes = entry.lanes;
    switch (inst.opcode) {
    case Opcode::ldg_v8:
        command.kind = LsuKind::vector_load;
        command.reg = inst.dst;
        break;
    case Opcode::stg_v8:
        command.kind = LsuKind::vector_store;
        command.reg = inst.src1;
        break;
    case Opcode::ldg:
        command.kind = LsuKind::scalar_load;
        command.reg = inst.dst;
        break;
    case Opcode::stg:
        command.kind = LsuKind::scalar_store;
        command.reg = inst.src1;
        break;
    case Opcode::ldg_uni:
        command.kind = LsuKind::uniform_load;
        command.reg = inst.dst;
        command.lanes = full_mask();
        command.address_read = true; // its base is a uniform register, sampled in the queue
        break;
    default:
        throw SimError("internal non-LSU opcode in the LSU's queue");
    }
    return command;
}

// Whether a store still has data to move into the egress FIFO. One not yet planned has all of
// it left.
bool Machine::store_has_data_left(const LsuCommand& command) {
    if (!command.planned) return is_store(command.kind);
    return (command.kind == LsuKind::vector_store && command.sectors_pushed < command.requests_total) ||
        (command.kind == LsuKind::scalar_store && command.words_pushed < command.sectors.size());
}

// How many lanes one buffer group of the command holds. A gather's group is as many lanes as
// the load buffer has words.
uint32_t Machine::lsu_group_width(const LsuCommand& command) const {
    switch (command.kind) {
    case LsuKind::vector_load: return config_.lsu_load_group_lanes;
    case LsuKind::vector_store: return config_.lsu_store_group_lanes;
    case LsuKind::scalar_load: return std::min(config_.lanes, 8 * config_.lsu_load_group_lanes);
    default: return config_.lanes;
    }
}

// The ACTIVE lanes of a command's group `group`.
uint64_t Machine::lsu_group_lanes(const LsuCommand& command, uint32_t group) const {
    const auto width = lsu_group_width(command);
    uint64_t mask = 0;
    for (uint32_t lane = group * width; lane < std::min(config_.lanes, (group + 1) * width); ++lane) {
        mask |= uint64_t{1} << lane;
    }
    return mask & command.lanes;
}

// Whether the store buffer is free for a scalar store leaving the queue: no admitted store has
// data left to move. Stores take the buffer in command order.
bool Machine::store_buffer_free() const {
    const auto commands = lsu_commands_.cur().oldest_first();
    return std::none_of(commands.begin(), commands.end(),
        [](const LsuCommand* command) { return store_has_data_left(*command); });
}

std::optional<uint32_t> Machine::free_id_tag() const {
    const auto& tags = free_id_tags_.cur();
    for (uint32_t tag = 0; tag < tags.size(); ++tag) {
        if (tags[tag] == 0) return tag;
    }
    return std::nullopt;
}

const Machine::LsuCommand* Machine::find_lsu_command(uint64_t id) const {
    return lsu_commands_.cur().find(id);
}

// The egress FIFO's request pointer: the oldest complete slot whose write request has not been
// accepted, once it is readable (lsu.egress_latency_cycles after its last word went in). With
// `head_requested_now`, the slot behind the one the channel accepts this cycle.
const Machine::EgressRequest* Machine::egress_request_slot(bool head_requested_now) const {
    const std::size_t index = head_requested_now ? 1 : 0;
    if (egress_requests_.readable() <= index) return nullptr;
    return &egress_requests_.front(index);
}

// The LSU command whose request the channel may take: the oldest with requests left, when its
// next one is ready (a store's: its slot at the egress request pointer, and for a scalar store
// a free tag). Only the oldest, planned or not: requests must reach the controller in command
// order, so that a warp's ldg after its stg of one word reads the store.
const Machine::LsuCommand* Machine::lsu_request_candidate(bool head_requested_now) const {
    for (const auto* oldest : lsu_commands_.cur().oldest_first()) {
        const auto& command = *oldest;
        if (!command.planned) return nullptr;
        if (command.requests_emitted == command.requests_total) continue;
        switch (command.kind) {
        case LsuKind::vector_load:
            return &command;
        case LsuKind::vector_store:
        case LsuKind::scalar_store: {
            const auto* slot = egress_request_slot(head_requested_now);
            if (slot != nullptr && slot->client == GmemClient::lsu && slot->owner == command.slot &&
                (command.kind == LsuKind::vector_store || free_id_tag().has_value())) {
                return &command;
            }
            return nullptr;
        }
        default:
            return &command;
        }
    }
    return nullptr;
}

Machine::LsuRequestWant Machine::lsu_request_want() const {
    LsuRequestWant want;
    if (const auto* command = lsu_request_candidate(false); command != nullptr) want.command = command->id;
    return want;
}

Machine::GmemSectorRequest Machine::write_request(
    const EgressRequest& slot, GmemClient client, uint64_t id, std::optional<uint32_t> tag) {
    GmemSectorRequest request;
    request.id = id;
    request.command = slot.command;
    request.owner = client == GmemClient::tma
        ? GmemSectorRequest::Owner::tma_store : GmemSectorRequest::Owner::lsu;
    request.load = false;
    request.sector_address = slot.sector_address;
    request.byte_enable = slot.byte_enable;
    request.egress_slot = slot.id;
    request.beats = beats_per_sector(config_);
    request.ready_dram_tick = dram_tick_; // the data is present: no latency before the bus
    if (tag.has_value()) request.stream = config_.lsu_read_streams + *tag;
    // A TMA write names its store's record. An LSU write's is set by the caller
    // (accept_lsu_request, gmem.cpp).
    if (client == GmemClient::tma) request.ack_record = slot.owner;
    probe(LsuEdge::write_request, request.id, slot.id, 0);
    return request;
}

Machine::GmemSectorRequest Machine::lsu_read_request(const LsuCommand& command, uint64_t id) {
    GmemSectorRequest request;
    request.id = id;
    request.command = command.id;
    request.owner = GmemSectorRequest::Owner::lsu;
    request.load = true;
    request.beats = beats_per_sector(config_);
    request.ready_dram_tick = dram_tick_ + config_.gmem_latency_dram_ticks;
    const auto index = command.requests_emitted;
    request.stream = lsu_stream;
    request.sector_address = command.sectors.at(index).sector_address;
    return request;
}

// ---------------------------------------------------------------------------
// Ingress
// ---------------------------------------------------------------------------

// The ingress FIFO's read port this cycle: up to lsu.pluck_words_per_cycle readable words from
// the head, each to its stream's consumer (the TMA sector register or the load buffer). A word
// its consumer cannot take stops the read there, for both streams. A register or buffer
// drained this cycle takes new words this cycle.
Machine::IngressPluck Machine::decide_ingress(const Wires& w) {
    IngressPluck pluck;
    TmaSectorRegister tma_reg = tma_sector_.cur();
    if (w.shmem.tma_sector_released) {
        tma_reg.request.reset(); // its placement's last round read it now
        tma_reg.filled = 0;
        tma_reg.complete = false;
    }
    bool tma_filled = false;
    // Each stream's head as the read moves through it this cycle: its record
    // (counted from the record FIFO's head) and the bytes consumed of its sector.
    struct Head {
        std::size_t entry = 0;
        uint32_t received = 0;
    };
    Head tma{0, tma_read_received_.cur()};
    Head lsu{0, lsu_read_received_.cur()};
    const uint32_t sector_bytes = config_.gmem_sector_bytes;
    const uint32_t beat_bytes = config_.gmem_bus_bytes_per_dram_tick;
    const std::size_t width = std::min<std::size_t>(ingress_.readable(), config_.lsu_pluck_words_per_cycle);
    std::size_t index = 0;
    while (index < width) {
        const auto& first = ingress_.front(index);
        const bool on_tma = first.stream == tma_stream;
        auto& head = on_tma ? tma : lsu;
        IngressPiece piece;
        piece.stream = first.stream;
        piece.offset = head.received;
        piece.request = first.request;
        piece.sent_offset = first.offset;
        // A piece ends at the read port's width, a bus beat's end, the sector's end or a word of
        // the other stream.
        while (true) {
            piece.words.push_back(ingress_.front(index + piece.words.size()).word);
            const uint32_t end = piece.offset + piece.bytes();
            if (index + piece.words.size() == width || end % beat_bytes == 0 || end == sector_bytes ||
                ingress_.front(index + piece.words.size()).stream != first.stream) {
                break;
            }
        }
        if (on_tma) {
            if (tma_reg.request.has_value() && tma_reg.complete) break; // unplaced sector: the head waits
            if (tma.entry >= tma_reads_.readable()) throw SimError("internal ingress word without a read record");
            pluck_tma(piece, tma_reads_.front(tma.entry), tma_reg, pluck);
            tma_filled = true;
        } else {
            if (lsu.entry >= lsu_reads_.readable()) throw SimError("internal ingress word without a read record");
            const auto& record = lsu_reads_.front(lsu.entry);
            const bool taken = record.kind == LsuReadKind::vector ? pluck_vector(record, piece, pluck, w)
                : pick_scalar_word(record, piece, pluck, w);
            if (!taken) break;
            note_first_return(record.command);
        }
        probe(LsuEdge::ingress_read, piece.request, piece.sent_offset, piece.bytes());
        head.received += piece.bytes();
        if (head.received == sector_bytes) { // the record's sector is consumed: it leaves
            ++head.entry;
            head.received = 0;
        }
        index += piece.words.size();
    }
    pluck.words = static_cast<uint32_t>(index);
    const auto heads = [](const Head& head, uint32_t received_before) {
        return IngressPluck::StreamHead{static_cast<uint32_t>(head.entry), head.received,
            head.entry != 0 || head.received != received_before};
    };
    pluck.tma_reads = heads(tma, tma_read_received_.cur());
    pluck.lsu_reads = heads(lsu, lsu_read_received_.cur());
    if (tma_filled) pluck.tma_sector_after = std::move(tma_reg);
    return pluck;
}

// A piece of the TMA stream's words into the TMA sector register. The piece that completes the
// sector makes its placement ticket. The register stays held until its placement's last write
// round has read it.
void Machine::pluck_tma(const IngressPiece& piece, const TmaRun& run, TmaSectorRegister& reg, IngressPluck& pluck) {
    sanitizer_.check_ordered_beat(cycle_, tma_stream, piece.request, piece.sent_offset);
    if (!reg.request.has_value()) {
        reg.request = piece.request;
        reg.sector_address = run_sector_address(run);
        reg.filled = 0;
        reg.complete = false;
    }
    std::memcpy(reg.data.data() + reg.filled, piece.words.data(), piece.bytes());
    probe(LsuEdge::tma_reg_write, piece.request, reg.filled, piece.bytes());
    reg.filled += piece.bytes();
    sanitizer_.record_ordered_pluck(tma_stream, piece.bytes());
    if (reg.filled != config_.gmem_sector_bytes) return;

    TmaReturn returned;
    returned.run = run;
    returned.sector_request = piece.request;
    reg.complete = true;
    pluck.tma_ticket = std::move(returned);
}

// Whether the last register-file write of the load buffer's group is granted this cycle. The
// buffer may be claimed again in this same cycle.
bool Machine::load_buffer_released(const Wires& w) const {
    const auto& start = lsu_buffers_.at(load_buffer).cur();
    return w.rf_write.granted.load_buffer != 0 && start.beats + 1 == start.beats_total;
}

// Whether a word arriving for group `group` of `command` may enter the load buffer this cycle.
// It may when the buffer is free (the word then claims it, in `pluck`) or holds this group,
// incomplete. Otherwise the word waits at the ingress FIFO's head.
bool Machine::load_buffer_takes(const LsuCommand& command, uint32_t group, IngressPluck& pluck,
    const Wires& w) const {
    const auto& start = lsu_buffers_.at(load_buffer).cur();
    const bool released = load_buffer_released(w);
    if (pluck.load_claim.has_value()) {
        const auto& claim = *pluck.load_claim;
        return claim.slot == command.slot && claim.group == group && pluck.lanes.size() != claim.expected;
    }
    if (!start.owner.has_value() || released) {
        IngressPluck::LoadClaim claim;
        claim.slot = command.slot;
        claim.group = group;
        if (command.kind == LsuKind::uniform_load) {
            claim.lanes = full_mask();
            claim.expected = 1;
            claim.beats_total = 1;
        } else {
            claim.lanes = lsu_group_lanes(command, group);
            const auto lanes = static_cast<uint32_t>(std::popcount(claim.lanes));
            claim.expected = command.kind == LsuKind::vector_load ? 8 * lanes : lanes;
            claim.beats_total = command.kind == LsuKind::vector_load ? 8 : 1;
        }
        pluck.load_claim = claim;
        return true;
    }
    if (*start.owner != command.slot || start.group != group) return false;
    return start.valid_count + pluck.lanes.size() != start.expected;
}

// The live command a read record names: the one in its slot, which must be
// the one that made the read (a retired gather's tail never asks).
const Machine::LsuCommand& Machine::lsu_read_command(const LsuRead& record) const {
    const auto& command = lsu_commands_.cur().in_slot(record.slot);
    if (command.id != record.command) {
        throw SimError("internal: LSU command #" + std::to_string(record.command) + "'s read record found #" +
            std::to_string(command.id) + " in its slot");
    }
    return command;
}

// A piece of a v8 load's sector into the load buffer: word w of lane l goes to buffer word
// (l - the group's first lane) x 8 + w. Returns false when the ingress FIFO's head must wait.
bool Machine::pluck_vector(const LsuRead& record, const IngressPiece& piece, IngressPluck& pluck, const Wires& w) {
    const auto& command = lsu_read_command(record);
    const auto width = lsu_group_width(command);
    const auto group = record.lane / width;
    // The order check comes before the buffer is asked: a sector returned out of request order
    // may belong to a later group, which the buffer would refuse for good (a hang, not a PANIC).
    sanitizer_.check_ordered_beat(cycle_, lsu_stream, piece.request, piece.sent_offset);
    if (!load_buffer_takes(command, group, pluck, w)) return false;
    for (std::size_t k = 0; k < piece.words.size(); ++k) {
        const uint32_t index = (record.lane - group * width) * 8 + piece.offset / 4 + static_cast<uint32_t>(k);
        pluck.lanes.push_back({load_buffer, index, piece.words[k]});
    }
    probe(LsuEdge::buffer_write, command.id, piece.request, piece.bytes());
    sanitizer_.record_ordered_pluck(lsu_stream, piece.bytes());
    return true;
}

// A piece of a gather's or an ldg.uni's sector: the lane's one word goes into the load buffer
// (a gather's at its lane's place in the group, an ldg.uni's at word 0) and the rest of the
// sector is dropped. Returns false when the ingress FIFO's head must wait.
bool Machine::pick_scalar_word(const LsuRead& record, const IngressPiece& piece, IngressPluck& pluck,
    const Wires& w) {
    const uint32_t begin = piece.offset;
    // As in pluck_vector: the head's order first, then the buffer.
    sanitizer_.check_ordered_beat(cycle_, lsu_stream, piece.request, piece.sent_offset);
    if (record.word_offset >= begin && record.word_offset + 4u <= begin + piece.bytes()) {
        const auto& command = lsu_read_command(record);
        const bool uniform = record.kind == LsuReadKind::uniform;
        const auto width = lsu_group_width(command);
        const auto group = uniform ? 0 : record.lane / width;
        if (!load_buffer_takes(command, group, pluck, w)) return false;
        const uint32_t word = piece.words[(record.word_offset - begin) / 4];
        pluck.lanes.push_back({load_buffer, uniform ? 0 : record.lane - group * width, word});
        probe(LsuEdge::buffer_write, command.id, piece.request, 4);
    }
    sanitizer_.record_ordered_pluck(lsu_stream, piece.bytes());
    return true;
}

// (T) Notes the cycle a command's first word came back. The command may have retired already
// (a gather's or an ldg.uni's tail, drive_read_records), so it is named by its number: its
// slot may hold the next command.
void Machine::note_first_return(uint64_t command) {
    const auto found = lsu_phases_.find(command);
    if (found == lsu_phases_.end()) return;
    if (!found->second.first_return_cycle.has_value()) found->second.first_return_cycle = cycle_;
}

// ---------------------------------------------------------------------------
// Register-file stages: the load buffer's writes, the store data's reads
// ---------------------------------------------------------------------------

// The buffer word an active lane's next register-file write takes: a v8 group's lane l at
// (l - the group's first lane) x 8 + the writes granted so far, a gather's at l - the first lane.
uint32_t Machine::load_buffer_word(const LsuCommand& command, const LsuBuffer& buffer, uint32_t lane) const {
    const auto width = lsu_group_width(command);
    return command.kind == LsuKind::vector_load ? (lane - buffer.group * width) * 8 + buffer.beats
                                                : lane - buffer.group * width;
}

// Whether the group's next write is its command's last.
bool Machine::load_buffer_write_ends_command(const LsuCommand& command, const LsuBuffer& buffer) const {
    const bool group_done = buffer.beats + 1 == buffer.beats_total;
    const uint32_t lanes_done =
        command.kind == LsuKind::uniform_load ? 1 : static_cast<uint32_t>(std::popcount(buffer.lanes));
    return group_done && command.lanes_written + lanes_done == command.requests_total;
}

// The load buffer's register-file write request, once it holds a complete group: one write a
// cycle (a v8 group's register rD + j, a gather's rD, an ldg.uni's one word to every lane).
// The command's last write carries its depbar and the registers that become visible with it.
std::optional<RfWrite> Machine::load_buffer_rf_write() const {
    const auto& buffer = lsu_buffers_[load_buffer].cur();
    if (!buffer.owner.has_value() || buffer.valid_count != buffer.expected) return std::nullopt;
    const auto& command = lsu_commands_.cur().in_slot(*buffer.owner);
    if (is_store(command.kind)) throw SimError("internal: the load buffer's owner is not a load");
    const bool vector = command.kind == LsuKind::vector_load;
    const bool uniform = command.kind == LsuKind::uniform_load;
    RfWrite write;
    write.warp = command.warp;
    write.reg = static_cast<uint8_t>(command.reg + (vector ? buffer.beats : 0));
    write.values.assign(config_.lanes, 0);
    write.lane_enables = uniform ? full_mask() : buffer.lanes;
    for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
        if (uniform) {
            write.values[lane] = buffer.words[0];
        } else if ((buffer.lanes >> lane & 1) != 0) {
            write.values[lane] = buffer.words[load_buffer_word(command, buffer, lane)];
        }
    }
    if (load_buffer_write_ends_command(command, buffer)) {
        for (uint32_t j = 0; j < (vector ? 8u : 1u); ++j) write.visible_regs.push_back(static_cast<uint8_t>(command.reg + j));
        write.clear_depbar = command.depbar;
    }
    return write;
}

// The unit's turn after the register file's write port has decided. Stores whose last request
// was accepted give up their command slots. A granted load-buffer write that is its command's
// last releases the load's slot. `request` is the write the load buffer presented this cycle.
void Machine::take_load_buffer_grant(const std::optional<RfWrite>& request, Wires& w) {
    release_requested_stores(w);
    if (!request.has_value()) return;
    const auto& buffer = lsu_buffers_[load_buffer].cur();
    const auto& command = lsu_commands_.cur().in_slot(*buffer.owner);
    if (w.rf_write.granted.load_buffer == 0) {
        ++trace_->lsu_counters().lsu_rf_write_wait_cycles;
        ++lsu_phases_[command.id].rf_wait;
        return;
    }
    if (command.kind != LsuKind::uniform_load) {
        for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
            if ((buffer.lanes >> lane & 1) == 0) continue;
            sanitizer_.check_buffer_lanes_valid(cycle_, load_buffer, buffer.valid, load_buffer_word(command, buffer, lane),
                1, "RF drain");
        }
    }
    // The probe's bytes: the group's enabled lanes (every lane for an ldg.uni).
    probe(LsuEdge::rf_write_beat, command.id, request->reg, static_cast<uint32_t>(std::popcount(buffer.lanes)) * 4);
    if (load_buffer_write_ends_command(command, buffer)) release_lsu_command(w, command.id);
}

// The store-data beat the unit wants from the register file this cycle: one register of one
// lane group of the oldest store with data left, when that is a planned stg.v8. Beat j of a
// group reads rS + j. A group's first beat needs the store buffer free, which it also is when
// `egress` (this cycle's egress decision) drains its last word.
std::optional<Machine::LsuStoreRead> Machine::lsu_store_read(const EgressWrite& egress) const {
    for (const auto* command : lsu_commands_.cur().oldest_first()) {
        if (!store_has_data_left(*command)) continue;
        if (command->kind != LsuKind::vector_store || !command->planned) return std::nullopt;
        const bool drained_now = egress.lsu_group_drained && egress.lsu_command == command->id;
        const bool buffer_drained_now = egress.lsu_store_drained;
        const uint32_t sector = command->sectors_pushed + (drained_now ? 1 : 0);
        if (sector == command->requests_total) return std::nullopt; // its last group has just left
        const uint32_t beat = drained_now ? 0 : command->group_beats_read;
        if (beat == 8) return std::nullopt; // its eight beats are read: it is landing or draining
        if (beat == 0 && !drained_now && !buffer_drained_now &&
            lsu_buffers_.at(store_buffer).cur().owner.has_value()) {
            return std::nullopt;
        }
        const auto width = config_.lsu_store_group_lanes;
        LsuStoreRead read;
        read.command = command->id;
        read.slot = command->slot;
        read.warp = command->warp;
        read.reg = static_cast<uint8_t>(command->reg + beat);
        read.group = command->sectors.at(sector).lane / width;
        read.beat = beat;
        read.lanes = lsu_group_lanes(*command, read.group);
        // The command's last group: no active lane above it.
        read.last_group = (read.group + 1) * width >= config_.lanes ||
            (command->lanes >> ((read.group + 1) * width)) == 0;
        read.read_depbar = command->read_depbar;
        return read;
    }
    return std::nullopt;
}

std::optional<Machine::RfReadRequest> Machine::lsu_store_rf_read(const EgressWrite& egress) const {
    const auto read = lsu_store_read(egress);
    if (!read.has_value()) return std::nullopt;
    return RfReadRequest{read->warp, read->reg, std::nullopt};
}

// The store-data beat takes its register-file read grant: its words enter the read stages
// toward the store buffer (drive_lsu_read_pipe). A stg.v8 reads rS + j once per lane group, so
// only the last group's read of rS + 7 lowers the read depbar.
void Machine::take_lsu_store_read(Wires& w) {
    const auto read = lsu_store_read(w.egress);
    if (!read.has_value()) return;
    const auto& words = w.rf_read.granted[RfReader::lsu_store].words;
    if (!words.has_value()) {
        ++trace_->lsu_counters().lsu_rf_read_wait_cycles;
        ++lsu_phases_[read->command].rf_wait;
        return;
    }
    if (read->last_group) sanitizer_.record_async_reader_done(read->warp, read->reg, AsyncReader::stg_v8);
    probe(LsuEdge::rf_read_beat, read->command, read->reg, config_.lanes * 4);
    w.lsu_rf_read = LsuRfRead{read->slot, *words, read->group, read->beat, read->lanes};
    if (read->last_group && read->beat == 7 && read->read_depbar < 6) {
        record_depbar_completion(w, read->warp, read->read_depbar,
            "depbar underflow on sb" + std::to_string(read->read_depbar) + " (a read depbar)");
    }
}

// ---------------------------------------------------------------------------
// Egress write port
// ---------------------------------------------------------------------------

// The egress FIFO's write port this cycle: up to lsu.pluck_words_per_cycle words into one slot.
// A slot is one sector's write: a TMA store sector, one lane of a stg.v8, or one lane's word of
// a scalar stg (a whole slot, four byte enables). A started slot is finished by its client. At
// a new slot a complete TMA store register goes before the LSU's oldest store with data left.
Machine::EgressWrite Machine::decide_egress_write() {
    EgressWrite write;
    const uint32_t sector_words = config_.gmem_sector_bytes / 4;
    const EgressOpenSlot* open = egress_open_.cur().has_value() ? &*egress_open_.cur() : nullptr;
    const auto& tma_head = tma_store_registers_.at(tma_store_head_.cur()).cur();
    if (open == nullptr) {
        const bool tma_ready = tma_head.has_value() && tma_head->complete();
        const LsuCommand* lsu = nullptr;
        for (const auto* command : lsu_commands_.cur().oldest_first()) {
            if (store_has_data_left(*command)) {
                lsu = command;
                break;
            }
        }
        if (lsu != nullptr) {
            const auto& buffer = lsu_buffers_.at(store_buffer).cur();
            if (!lsu->planned || buffer.owner != lsu->slot || buffer.valid_count != buffer.expected) {
                // Not planned yet, or its data is not all in the store buffer.
                lsu = nullptr;
            }
        }
        if (!tma_ready && lsu == nullptr) return write;
        // Every slot in use (no slot is open now): the data FIFO is full.
        if (egress_data_.count() == config_.lsu_egress_sectors) {
            if (!tma_ready) {
                ++trace_->lsu_counters().lsu_egress_wait_cycles;
                ++lsu_phases_[lsu->id].egress_wait;
            }
            return write;
        }
        EgressOpenSlot slot;
        slot.id = next_egress_slot_id_++;
        if (tma_ready) { // the register's run gives its sector and byte enables
            slot.client = GmemClient::tma;
            slot.owner = tma_head->run.store_record; // its acknowledgement's record
            slot.command = tma_head->run.command;
            slot.sector_address = run_sector_address(tma_head->run);
            slot.byte_enable = run_byte_enable(tma_head->run);
            slot.words_total = sector_words;
        } else if (lsu->kind == LsuKind::vector_store) {
            // The next active lane's sector, in lane order.
            slot.client = GmemClient::lsu;
            slot.owner = lsu->slot;
            slot.command = lsu->id;
            slot.index = lsu->sectors_pushed;
            slot.sector_address = lsu->sectors.at(lsu->sectors_pushed).sector_address;
            slot.byte_enable = full_byte_enable(config_.gmem_sector_bytes);
            slot.words_total = sector_words;
        } else {
            const auto& sector = lsu->sectors.at(lsu->words_pushed);
            slot.client = GmemClient::lsu;
            slot.owner = lsu->slot;
            slot.command = lsu->id;
            slot.index = lsu->words_pushed;
            slot.sector_address = sector.sector_address;
            slot.byte_enable = 0xfull << sector.word_offset; // just this lane's word
            slot.words_total = 1;
        }
        write.new_slot = std::move(slot);
        open = &*write.new_slot;
    }

    const uint32_t words = std::min(config_.lsu_pluck_words_per_cycle, open->words_total - open->words_written);
    write.client = open->client;
    if (open->client == GmemClient::tma) {
        // The open TMA slot is the head register's: it opened with it and is
        // never preempted, and the head moves only when its last word leaves.
        if (!tma_head.has_value() || !tma_head->complete()) {
            throw SimError("internal: TMA store sector register drained before it was complete");
        }
        const auto& reg = *tma_head;
        for (uint32_t word = 0; word < words; ++word) {
            const uint32_t byte = (reg.words_out + word) * 4;
            uint32_t value = 0;
            std::memcpy(&value, reg.data.data() + byte, 4);
            write.words.emplace_back(byte, value);
        }
        write.tma_store_drained = reg.words_out + words == sector_words; // reusable this cycle
    } else {
        const auto* command = &lsu_commands_.cur().in_slot(open->owner);
        const auto& buffer = lsu_buffers_.at(store_buffer).cur();
        if (buffer.owner != command->slot) throw SimError("internal: the egress port read another store's buffer");
        write.lsu_command = command->id;
        for (uint32_t word = 0; word < words; ++word) {
            const uint32_t index = command->words_pushed + word;
            if (command->kind == LsuKind::vector_store) {
                // Word `index` of the current lane's sector.
                const auto width = config_.lsu_store_group_lanes;
                const auto& sector = command->sectors.at(command->sectors_pushed);
                const uint32_t at = (sector.lane - buffer.group * width) * 8 + index;
                sanitizer_.check_buffer_lanes_valid(cycle_, store_buffer, buffer.valid, at, 1,
                    "egress write port");
                write.words.emplace_back(index * 4, buffer.words[at]);
                if (index + 1 == sector_words) {
                    // The lane's sector is complete. The group has left the buffer when this
                    // was its last active lane.
                    const auto next = command->sectors_pushed + 1;
                    if (next == command->requests_total ||
                        command->sectors.at(next).lane / width != buffer.group) {
                        write.lsu_group_drained = true;
                    }
                }
            } else {
                // A scatter's sectors are its active lanes', in lane order.
                const auto& sector = command->sectors.at(index);
                sanitizer_.check_buffer_lanes_valid(cycle_, store_buffer, buffer.valid, sector.lane, 1,
                    "egress write port");
                write.words.emplace_back(sector.word_offset, buffer.words[sector.lane]);
                // Its last word leaves: the store buffer empties (the command still has its
                // requests to send).
                if (index + 1 == command->sectors.size()) write.lsu_store_drained = true;
            }
        }
    }
    write.slot_complete = open->words_written + words == open->words_total;
    probe(LsuEdge::egress_write, open->id, open->client == GmemClient::tma ? 0 : 1, words * 4);
    return write;
}

std::string Machine::lsu_phase_detail(uint64_t command, bool store) const {
    LsuCommandPhases phases;
    if (const auto found = lsu_phases_.find(command); found != lsu_phases_.end()) phases = found->second;
    std::ostringstream out;
    out << "admit=" << phases.admit_cycle
        << " requests_done=" << (phases.requests_done_cycle ? std::to_string(*phases.requests_done_cycle) : "-")
        << " first_return=" << (phases.first_return_cycle ? std::to_string(*phases.first_return_cycle) : "-")
        << (store ? " last_ack=" : " last_rf_write=") << cycle_
        << " request_wait=" << phases.request_wait
        << " rf_wait=" << phases.rf_wait
        << " egress_wait=" << phases.egress_wait;
    return out.str();
}

// An LSU command leaves its slot, which a new owner may take this same cycle. A load ends here.
// A store goes on in its acknowledgement record and ends in complete_stores.
void Machine::release_lsu_command(Wires& w, uint64_t id) {
    const auto* command = find_lsu_command(id);
    if (command == nullptr) throw SimError("internal release of an unknown LSU command");
    if (!is_store(command->kind)) {
        trace_->lsu_command_end(cycle_, id, lsu_phase_detail(id, false));
        lsu_phases_.erase(id);
    }
    w.released_lsu_commands.push_back(id);
}

// Stores whose last sector request was accepted last cycle give up their command slots.
void Machine::release_requested_stores(Wires& w) {
    for (const auto* command : lsu_commands_.cur().oldest_first()) {
        if (is_store(command->kind) && command->planned && command->requests_emitted == command->requests_total) {
            release_lsu_command(w, command->id);
        }
    }
}

// Stores whose last acknowledgement came last cycle (a record with none owed) complete: the
// depbar is lowered and the command's trace ends.
void Machine::complete_stores(Wires& w) {
    for (const auto& record : store_acks_.cur()) {
        if (!record.valid || record.acks_owed != 0) continue;
        record_depbar_completion(w, record.warp, record.depbar, "depbar underflow on sb" + std::to_string(record.depbar));
        trace_->lsu_command_end(cycle_, record.command, lsu_phase_detail(record.command, true));
        lsu_phases_.erase(record.command);
    }
}

// The acknowledgement record a store planned this cycle takes: the lowest free one. There is
// always one: store_acks_ is sized for every place a store can be (Machine::Machine).
uint32_t Machine::free_store_ack_record() const {
    const auto& records = store_acks_.cur();
    for (uint32_t index = 0; index < records.size(); ++index) {
        if (!records[index].valid) return index;
    }
    throw SimError("internal: a store planned with every acknowledgement record in use (" +
        std::to_string(records.size()) + ") at cycle " + std::to_string(cycle_));
}

// The acknowledgement records' next values: a completed store's record is freed, this cycle's
// acknowledgements count down, a store planned this cycle takes the record its plan chose.
void Machine::drive_store_acks(const Wires& w) {
    const auto& records = store_acks_.cur();
    const LsuCommand* planned = nullptr;
    if (w.lsu.plan.has_value()) {
        const auto& command = lsu_commands_.cur().at(w.lsu.plan->command);
        if (is_store(command.kind)) planned = &command;
    }
    for (uint32_t index = 0; index < records.size(); ++index) {
        const auto& cur = records[index];
        StoreAckRecord next = cur;
        if (cur.valid && cur.acks_owed == 0) {
            next = StoreAckRecord{};
        } else if (index < w.controller.store_acks.size()) {
            next.acks_owed -= w.controller.store_acks[index]; // checked in deliver_write_acks
        }
        if (planned != nullptr && w.lsu.plan->ack_record == index) {
            if (cur.valid) throw SimError("internal: a store took an acknowledgement record in use");
            next.valid = true;
            next.warp = planned->warp;
            next.depbar = planned->depbar;
            next.acks_owed = w.lsu.plan->requests_total;
            next.command = planned->id;
        }
        if (next != cur) store_acks_.set_next(index, next, "drive_store_acks");
    }
}

// ---------------------------------------------------------------------------
// The front end: the queue and the command slots' reads and plans
// ---------------------------------------------------------------------------

// The queue's cycle: the newest entry's sample a cycle after its issue, the head's move into a
// command slot, and the plan of the command whose address is at the register file's output.
// It runs after the register file's write port, whose grant may free a slot for the head.
void Machine::step_lsu_queue(Wires& w) {
    sample_newest(MemoryQueue::lsu, w);
    advance_lsu_queue(w);
    plan_arriving_address(w);
}

// The queue's head leaves for the lowest free command slot (one released this cycle counts)
// when head_may_leave says so and, for a scalar stg, the store buffer is free. An ldg.uni is
// planned as it leaves: its address needs no vector register read.
void Machine::advance_lsu_queue(Wires& w) {
    if (!head_may_leave(MemoryQueue::lsu)) return;
    auto& counters = trace_->lsu_counters();
    const auto slot = lsu_commands_.cur().lowest_free(config_.lsu_active_commands, w.released_lsu_commands);
    if (!slot.has_value()) {
        ++counters.lsu_no_slot_cycles;
        return;
    }
    const auto head = leaving_head(MemoryQueue::lsu, w);
    const auto& inst = head.instruction;
    if (inst.opcode == Opcode::stg && !store_buffer_free()) {
        ++counters.lsu_store_buffer_wait_cycles;
        return;
    }
    auto command = lsu_command_from(head);
    command.id = lsu_command_number_.cur();
    command.slot = *slot;
    if (command.kind == LsuKind::uniform_load) {
        LaneWords bases(1, entry_uniform(head, inst.src0));
        const auto plan = plan_lsu_command(command, bases);
        command.sectors = plan.sectors;
        command.requests_total = plan.requests_total;
        command.planned = true;
        ++counters.lsu_uniform_loads;
        counters.lsu_useful_bytes += 4;
    }
    trace_->lsu_command_begin(cycle_, command.id, command.warp, opcode_name(inst.opcode));
    lsu_phases_[command.id].admit_cycle = cycle_;
    // Sanitizer: the admitted set never exceeds the command slots.
    sanitizer_.check_lsu_admitted(lsu_commands_.cur().size() - w.released_lsu_commands.size() + 1);
    pop_queue(w, MemoryQueue::lsu);
    w.lsu.entering = std::move(command);
}

// The command slots' read that is at the register file's output this cycle: an address is
// planned (its command counts as planned from the next cycle), a scalar store's data goes to
// the store buffer.
void Machine::plan_arriving_address(Wires& w) {
    const auto& arriving = lsu_collect_pipe_.last();
    if (!arriving.has_value()) return;
    const auto& command = lsu_commands_.cur().in_slot(arriving->slot, arriving->command);
    if (arriving->address.has_value()) {
        auto plan = plan_lsu_command(command, *arriving->address);
        if (is_store(command.kind)) plan.ack_record = free_store_ack_record();
        auto& counters = trace_->lsu_counters();
        switch (command.kind) {
        case LsuKind::vector_load:
            ++counters.lsu_vector_loads;
            counters.lsu_useful_bytes += 32ull * plan.sectors.size(); // its active lanes' sectors
            break;
        case LsuKind::vector_store:
            ++counters.lsu_vector_stores;
            counters.lsu_useful_bytes += 32ull * plan.sectors.size();
            break;
        case LsuKind::scalar_load:
            ++counters.lsu_scalar_loads;
            counters.lsu_useful_bytes += 4ull * plan.sectors.size(); // its active lanes
            break;
        case LsuKind::scalar_store:
            ++counters.lsu_scalar_stores;
            counters.lsu_useful_bytes += 4ull * plan.sectors.size(); // its active lanes
            break;
        case LsuKind::uniform_load:
            throw SimError("internal: an ldg.uni's address read through the RF");
        }
        w.lsu.plan = std::move(plan);
    }
    if (arriving->data.has_value()) w.lsu.store_data = std::make_pair(arriving->slot, *arriving->data);
}

// The command the command slots read for: the oldest with a vector register still unread
// (next_collect_register, src/machine/dispatch.cpp).
const Machine::LsuCommand* Machine::lsu_collect_command() const {
    for (const auto* command : lsu_commands_.cur().oldest_first()) {
        if (next_collect_register(command->instruction, command->kind == LsuKind::scalar_store, command->address_read,
                command->data_read, false).has_value()) {
            return command;
        }
    }
    return nullptr;
}

// The command slots' register-file read request: that command's next register, and as a pair
// a scalar store's data beside its address.
std::optional<Machine::RfReadRequest> Machine::lsu_collect_rf_read() const {
    const auto* command = lsu_collect_command();
    if (command == nullptr) return std::nullopt;
    const auto next = [&](bool with_address) {
        return next_collect_register(command->instruction, command->kind == LsuKind::scalar_store,
            command->address_read, command->data_read, with_address);
    };
    return RfReadRequest{command->warp, *next(false), next(true)};
}

// The command slots take their register-file read grant: the granted words enter the slots'
// read stages as address, data or both (collect_read). The grant of the command's last vector
// register lowers its read depbar: a scalar store's data, any other form's address. Not a
// stg.v8's, which falls at its last data beat (take_lsu_store_read).
void Machine::take_lsu_collect_read(Wires& w) {
    const auto& grant = w.rf_read.granted[RfReader::lsu_collect];
    if (!grant.words.has_value()) return;
    const auto& command = *lsu_collect_command();
    const auto request = lsu_collect_rf_read();
    auto& sampled = w.lsu.read;
    sampled = LsuOperandRead{command.slot, command.id, {}, {}};
    const auto latch = [&](uint8_t reg, const LaneWords& words, bool named) {
        sanitizer_.record_async_reader_done(command.warp, reg, AsyncReader::lsu);
        const auto got = collect_read(command.instruction, command.kind == LsuKind::scalar_store, command.address_read,
            named);
        if (got.address) sampled->address = words;
        if (got.data) {
            sampled->data = words;
            probe(LsuEdge::rf_read_beat, command.id, reg, config_.lanes * 4); // the store buffer's data
        }
    };
    latch(request->reg, *grant.words, true);
    if (grant.pair_words.has_value()) latch(*request->pair, *grant.pair_words, false);
    const bool last = command.kind == LsuKind::scalar_store ? sampled->data.has_value()
        : command.kind != LsuKind::vector_store;
    if (last) lower_read_depbar(w, command.warp, command.instruction);
}

// The command slots' reads in flight through the register file's read stages: the one granted
// this cycle enters.
void Machine::drive_lsu_collect_pipe(const Wires& w) {
    if (w.lsu.read.has_value()) lsu_collect_pipe_.push(*w.lsu.read, "drive_lsu_collect_pipe");
}

// The command slots' next value: every stage's progress this cycle, the releases and the
// queue's head entering. A slot released this cycle may be the one the head takes.
void Machine::drive_lsu_commands(const Wires& w) {
    // A load group whose last register-file write is granted this cycle: its lanes are done.
    std::optional<std::pair<uint64_t, uint32_t>> drained; // (command, lanes)
    if (load_buffer_released(w)) {
        const auto& buffer = lsu_buffers_[load_buffer].cur();
        const auto& owner = lsu_commands_.cur().in_slot(*buffer.owner);
        drained = std::make_pair(owner.id, owner.kind == LsuKind::uniform_load
            ? 1u : static_cast<uint32_t>(std::popcount(buffer.lanes)));
    }
    const bool changed = drained.has_value() || w.egress.client == GmemClient::lsu ||
        w.channel.granted == GmemClient::lsu || w.lsu_rf_read.command.has_value() ||
        !w.released_lsu_commands.empty() || w.lsu.entering.has_value() || w.lsu.plan.has_value() ||
        w.lsu.read.has_value();
    if (!changed) return;
    auto next = lsu_commands_.cur();
    const auto command = [&](uint64_t id) -> LsuCommand& {
        if (auto* found = next.find(id); found != nullptr) return *found;
        throw SimError("internal reference to a retired LSU command #" + std::to_string(id));
    };
    if (drained.has_value()) command(drained->first).lanes_written += drained->second;
    if (w.egress.client == GmemClient::lsu) {
        auto& store = command(w.egress.lsu_command);
        store.words_pushed += static_cast<uint32_t>(w.egress.words.size());
        if (store.kind == LsuKind::vector_store && w.egress.slot_complete) {
            store.words_pushed = 0; // the lane's sector is in the egress FIFO
            ++store.sectors_pushed;
        }
        // The group has left the store buffer: the next group's RF reads start.
        if (w.egress.lsu_group_drained) store.group_beats_read = 0;
    }
    if (w.channel.granted == GmemClient::lsu) ++command(w.channel.lsu_command).requests_emitted;
    if (w.lsu.plan.has_value()) {
        auto& planned = command(w.lsu.plan->command);
        planned.sectors = w.lsu.plan->sectors;
        planned.requests_total = w.lsu.plan->requests_total;
        planned.ack_record = w.lsu.plan->ack_record;
        planned.planned = true;
    }
    if (const auto& read = w.lsu.read; read.has_value()) {
        auto& reading = next.in_slot(read->slot, read->command);
        if (read->address.has_value()) reading.address_read = true;
        if (read->data.has_value()) reading.data_read = true;
    }
    for (const auto released : w.released_lsu_commands) next.release(released);
    // The queue's head takes the slot it chose: the lowest free one.
    if (w.lsu.entering.has_value() &&
        next.take(*w.lsu.entering, config_.lsu_active_commands) != w.lsu.entering->slot) {
        throw SimError("internal: the LSU holds more than lsu.active_commands commands");
    }
    if (w.lsu.entering.has_value()) lsu_command_number_.set_next(w.lsu.entering->id + 1, "drive_lsu_commands");
    if (w.lsu_rf_read.command.has_value()) {
        auto& reading = next.slots.at(*w.lsu_rf_read.command);
        if (!reading.has_value()) throw SimError("internal: a store-data read for an empty LSU command slot");
        ++reading->group_beats_read;
    }
    if (next.size() > config_.lsu_active_commands) {
        throw SimError("internal: the LSU holds more than lsu.active_commands commands");
    }
    lsu_commands_.set_next(std::move(next), "drive_lsu_commands");
}

// The load buffer's and the store buffer's next values. A buffer has an owner only while data
// is in it. In each the emptying comes first, so a buffer refilled in the cycle it empties
// keeps what the new data put in.
void Machine::drive_lsu_buffers(const Wires& w) {
    const auto clear = [&](LsuBuffer& reg) {
        std::fill(reg.valid.begin(), reg.valid.end(), 0);
        reg.valid_count = 0;
        reg.expected = 0;
        reg.beats = 0;
        reg.beats_total = 0;
        reg.lanes = 0;
        reg.group = 0;
        reg.owner.reset();
    };
    const auto put = [&](LsuBuffer& reg, uint32_t at, uint32_t word) {
        reg.words.at(at) = word;
        if (reg.valid.at(at) != 0) throw SimError("internal: an LSU buffer word was written twice");
        reg.valid[at] = 1;
        ++reg.valid_count;
    };
    {
        const auto& cur = lsu_buffers_[load_buffer].cur();
        std::optional<LsuBuffer> next;
        const auto edit = [&]() -> LsuBuffer& {
            if (!next.has_value()) next = cur;
            return *next;
        };
        if (w.rf_write.granted.load_buffer != 0) {
            if (load_buffer_released(w)) clear(edit());
            else ++edit().beats;
        }
        if (w.ingress.load_claim.has_value()) {
            auto& reg = edit();
            if (reg.owner.has_value()) throw SimError("internal: a load claimed the owned load buffer");
            const auto& claim = *w.ingress.load_claim;
            clear(reg);
            reg.owner = claim.slot;
            reg.group = claim.group;
            reg.lanes = claim.lanes;
            reg.expected = claim.expected;
            reg.beats_total = claim.beats_total;
        }
        for (const auto& write : w.ingress.lanes) {
            auto& reg = edit();
            if (!reg.owner.has_value()) throw SimError("internal: a word plucked into the unowned load buffer");
            put(reg, write.lane, write.word);
        }
        if (next.has_value()) lsu_buffers_[load_buffer].set_next(std::move(*next), "drive_lsu_buffers");
    }
    {
        const auto& cur = lsu_buffers_[store_buffer].cur();
        std::optional<LsuBuffer> next;
        const auto edit = [&]() -> LsuBuffer& {
            if (!next.has_value()) next = cur;
            return *next;
        };
        if (w.egress.lsu_group_drained || w.egress.lsu_store_drained) clear(edit());
        if (w.lsu.store_data.has_value()) {
            // A scatter: every lane's word (the inactive ones are never sent).
            const auto& [slot, data] = *w.lsu.store_data;
            auto& reg = edit();
            if (reg.owner.has_value()) throw SimError("internal: store data into the owned store buffer");
            reg.owner = slot;
            reg.lanes = lsu_commands_.cur().in_slot(slot).lanes;
            for (uint32_t lane = 0; lane < config_.lanes; ++lane) put(reg, lane, data[lane]);
            reg.expected = config_.lanes;
        }
        if (const auto& arriving = lsu_read_pipe_.last(); arriving.has_value()) {
            // The store-data beat at the register file's output this cycle: the group's active
            // lanes of register rS + beat.
            const auto& beat = *arriving;
            auto& reg = edit();
            const auto lanes = static_cast<uint32_t>(std::popcount(beat.lanes));
            if (!reg.owner.has_value()) {
                reg.owner = *beat.command;
                reg.group = beat.group;
                reg.lanes = beat.lanes;
                reg.expected = 8 * lanes;
                reg.beats_total = 8;
            } else if (reg.owner != beat.command || reg.group != beat.group) {
                throw SimError("internal: a store beat landed in another group's store buffer");
            }
            for (uint32_t lane = 0; lane < config_.lanes; ++lane) {
                if ((beat.lanes >> lane & 1) == 0) continue;
                put(reg, (lane - beat.group * config_.lsu_store_group_lanes) * 8 + beat.beat, beat.values[lane]);
            }
            ++reg.beats;
        }
        if (next.has_value()) lsu_buffers_[store_buffer].set_next(std::move(*next), "drive_lsu_buffers");
    }
}

// The ingress FIFO: the read port's words leave the head, the bus's beats (bytes) enter at the
// tail as 4-byte words, readable lsu.ingress_latency_cycles later.
void Machine::drive_ingress(const Wires& w) {
    if (w.ingress.words != 0) ingress_.pop(w.ingress.words, "drive_ingress");
    if (w.controller.ingress_beats.empty()) return;
    auto& words = ingress_.write_port("drive_ingress");
    for (const auto& beat : w.controller.ingress_beats) {
        for (uint32_t byte = 0; byte < beat.bytes.size(); byte += 4) {
            IngressWord word;
            std::memcpy(&word.word, beat.bytes.data() + byte, 4);
            word.stream = beat.stream;
            word.request = beat.request;
            word.offset = beat.offset + byte;
            words.push_back(word);
        }
    }
}

// The egress FIFO is two FIFOs of slots and one open slot. The request FIFO's head leaves when
// the channel accepts its write request, the data FIFO's head when its last beat has left the
// bus. The write port's words go into the open slot, whose last word pushes it into both.
void Machine::drive_egress(const Wires& w) {
    if (w.channel.egress_requested) egress_requests_.pop(1, "drive_egress");
    if (w.controller.egress_slots_freed != 0) egress_data_.pop(w.controller.egress_slots_freed, "drive_egress");
    if (!w.egress.client.has_value()) return;
    auto open = w.egress.new_slot.has_value() ? *w.egress.new_slot : egress_open_.cur().value();
    for (const auto& [offset, word] : w.egress.words) std::memcpy(open.data.data() + offset, &word, 4);
    open.words_written += static_cast<uint32_t>(w.egress.words.size());
    if (!w.egress.slot_complete) {
        egress_open_.set_next(open, "drive_egress");
        return;
    }
    egress_requests_.push(static_cast<const EgressRequest&>(open), "drive_egress");
    EgressSector sector;
    sector.data = open.data;
    sector.id = open.id;
    egress_data_.push(sector, "drive_egress");
    if (egress_open_.cur().has_value()) egress_open_.set_next(std::nullopt, "drive_egress");
}

// The read records, one FIFO per stream: a read accepted this cycle enters, a head whose
// sector's last byte was consumed leaves, and the count of bytes consumed of the head moves.
// A gather's or an ldg.uni's last record outlives its command: the load retires at its word,
// the record at its sector's last byte.
void Machine::drive_read_records(const Wires& w) {
    if (w.channel.new_tma_read.has_value()) tma_reads_.push(*w.channel.new_tma_read, "drive_read_records");
    if (w.channel.new_lsu_read.has_value()) lsu_reads_.push(*w.channel.new_lsu_read, "drive_read_records");
    const auto& tma = w.ingress.tma_reads;
    if (tma.finished != 0) tma_reads_.pop(tma.finished, "drive_read_records");
    if (tma.changed) tma_read_received_.set_next(tma.received, "drive_read_records");
    const auto& lsu = w.ingress.lsu_reads;
    if (lsu.finished != 0) lsu_reads_.pop(lsu.finished, "drive_read_records");
    if (lsu.changed) lsu_read_received_.set_next(lsu.received, "drive_read_records");
}

// The tags of the scalar stores' writes: a scalar store's request takes one and that write's
// acknowledgement returns it. A tag returned this cycle is not taken this cycle.
void Machine::drive_free_id_tags(const Wires& w) {
    if (!w.channel.lsu_tag.has_value() && w.controller.freed_tags.empty()) return;
    for (const auto tag : w.controller.freed_tags) free_id_tags_.set_next(tag, 0, "drive_free_id_tags");
    if (w.channel.lsu_tag.has_value()) free_id_tags_.set_next(*w.channel.lsu_tag, 1, "drive_free_id_tags");
}

// The store-data beats in flight through the register file's read stages: the one granted
// this cycle enters. The one at the output fills the store buffer (drive_lsu_buffers).
void Machine::drive_lsu_read_pipe(const Wires& w) {
    if (w.lsu_rf_read.command.has_value()) lsu_read_pipe_.push(w.lsu_rf_read, "drive_lsu_read_pipe");
}

} // namespace nanosm
