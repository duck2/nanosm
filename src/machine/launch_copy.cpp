// The launch copy: the block the host placed in global memory is copied into the
// parameter area of shared memory while the warps already run.
// (Machine is one class, src/machine/machine.hpp. The map of its files is at the top of
// src/machine/machine.cpp.)

#include "machine/machine.hpp"

#include <utility>

namespace nanosm {

// Sets up the launch copy at reset (docs/qtx.md "Launch"): the TMA's queue holds one dense
// load with no instruction behind it, its walker loaded from the launch record, so there is
// no descriptor fetch and no barrier. Each launch flag starts counted once in every warp
// and is lowered by land_launch_bytes.
void Machine::start_launch_copy(const LaunchRecord& record) {
    if (config_.tma_queue_commands == 0) {
        throw SimError("internal: a launch record on a profile with no TMA (check_kernel_image refuses it)");
    }
    if (record.bytes == 0 || record.bytes % 4 != 0 || record.global_address % 4 != 0 ||
        record.shared_address % 4 != 0 || record.bytes / 4 > 0xffff ||
        uint64_t{record.shared_address} + record.bytes > shmem_bytes() ||
        record.global_address > gmem_.size() || record.bytes > gmem_.size() - record.global_address) {
        throw SimError("launch record: the launch block is not whole 4-byte words inside global and shared memory");
    }
    launch_record_.poke(LaunchRegisters{record.global_address, record.shared_address, record.bytes, record.flags});
    auto tma = tma_.cur();
    TmaCommand command;
    command.id = tma_command_number_.cur();
    tma_command_number_.poke(command.id + 1);
    command.launch = true;
    command.direction = TmaDirection::load;
    command.shmem_address = record.shared_address;
    command.state = TmaCommandState::walking;
    command.logical_bytes = record.bytes;
    TmaWalker walker;
    walker.element_bytes = 4;
    walker.tile_length = static_cast<uint16_t>(record.bytes / 4);
    walker.tile_rows = 1;
    walker.x_high = walker.tile_length;
    walker.y_high = 1;
    walker.row_global = record.global_address;
    walker.row_shared = record.shared_address;
    tma.walker = walker;
    tma.frontend = command.id;
    trace_->launch_copy_begin(0, command.id, record.global_address, record.shared_address, record.bytes);
    tma.commands.take(command, config_.tma_queue_commands);
    tma_.poke(std::move(tma));
    credits_.poke(static_cast<std::size_t>(Credit::tma_queue), 1); // its queue slot, held from reset
    for (uint32_t warp = 0; warp < warps_.size(); ++warp) {
        auto counters = depbar_.cur().at(warp);
        uint8_t nonzero = depbar_nonzero_.cur().at(warp);
        for (const auto& flag : record.flags) {
            counters.at(flag.bar) = 1;
            nonzero = static_cast<uint8_t>(nonzero | 1u << flag.bar);
        }
        depbar_.poke(warp, counters);
        depbar_nonzero_.poke(warp, nonzero);
    }
    for (const auto& flag : record.flags) {
        for (uint32_t warp = 0; warp < warps_.size(); ++warp) trace_->depbar(0, warp, flag.bar, 1);
    }
    sanitizer_.record_launch_copy(record.shared_address, record.shared_address + record.bytes);
}

// A sector of the launch copy has reached the RAM: the block's landed bytes grow, and every
// launch flag whose cut they now reach is lowered in every warp. Placements land in order.
void Machine::land_launch_bytes(TmaQueue& tma, const PlacementEnd& placed, Wires& w) {
    auto* found = tma.commands.find_in_slot(placed.slot, placed.command);
    if (found == nullptr || !found->launch) return;
    auto& command = *found;
    const auto& record = *launch_record_.cur();
    const uint32_t landed = placed.shared_end - record.shared_address;
    if (placed.shared_end <= record.shared_address + command.launch_landed || landed > record.bytes) {
        throw SimError("internal: the launch copy's sectors did not land in order");
    }
    for (const auto& flag : record.flags) {
        if (flag.bytes <= command.launch_landed || flag.bytes > landed) continue;
        for (uint32_t warp = 0; warp < warps_.size(); ++warp) {
            record_depbar_completion(w, warp, flag.bar, "internal: a launch flag's counter was already zero");
        }
        trace_->launch_flag(cycle_ + 1, flag.bar, flag.bytes);
    }
    command.launch_landed = landed;
    sanitizer_.record_launch_landed(record.shared_address + landed);
}

} // namespace nanosm
