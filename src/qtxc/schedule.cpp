// QTX compilation pipeline and instruction scheduler (src/qtxc/):
//   compile_qtx: parse_qtx -> split-without-ssy check -> unwritten-read check
//                -> allocate_and_lower -> depbar & fixed-latency scheduling.
//   schedule_fixed_stalls: fixed-latency stall pass for hand assembly.

#include "qtxc/internal.hpp"
#include "timing.hpp"

#include <algorithm>
#include <array>
#include <optional>

namespace nanosm {
namespace {

struct FixedTimeline {
    std::array<int64_t, 256> reg_visible{}, read_until{}, ureg_visible{};
    std::array<int64_t, 7> predicate_ready{};

    [[nodiscard]] int64_t required(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) const {
        int64_t at = vtime;
        for (const auto s : vector_sources(inst)) at = std::max(at, reg_visible[s] - int64_t{issue_to_sample});
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            const int64_t earliest = issue_to_visible_min(inst, profile);
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) {
                at = std::max(at, reg_visible[*dst + j] - earliest + 1); // WAW
                at = std::max(at, read_until[*dst + j] - earliest);      // WAR
            }
        }
        if (inst.control.predicate != 7) {
            at = std::max(at, predicate_ready[inst.control.predicate] - int64_t{issue_to_predicate_sample});
        }
        if (const auto dst = predicate_destination(inst); dst.has_value()) at = std::max(at, predicate_ready[*dst]);
        for (const auto s : uniform_sources(inst)) at = std::max(at, ureg_visible[s] - int64_t{issue_to_urf_sample});
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            at = std::max(at, ureg_visible[*dst] - int64_t{issue_to_urf_visible(profile)} + 1);
        }
        return at;
    }

    void record(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) {
        for (const auto reg : rf_read_round(issue_sources(inst))) {
            read_until[reg] = std::max<int64_t>(read_until[reg], vtime + issue_to_sample + 1);
        }
        if (uses_arithmetic_pipeline(inst)) {
            if (const auto dst = vector_destination(inst); dst.has_value()) reg_visible[*dst] = vtime + issue_to_visible(inst, profile);
            if (const auto dst = predicate_destination(inst); dst.has_value()) {
                predicate_ready[*dst] = vtime + issue_to_predicate_visible(inst, profile);
            }
        } else if (const auto dst = predicate_destination(inst);
                   dst.has_value() && fixed_latency(inst, profile.timing) != 0) {
            predicate_ready[*dst] = vtime + fixed_latency(inst, profile.timing);
        }
        if (is_usetp(inst.opcode)) predicate_ready[inst.dst] = vtime + issue_to_uniform_predicate_visible(profile);
        if (const auto dst = uniform_destination(inst); dst.has_value()) {
            ureg_visible[*dst] = vtime + issue_to_urf_visible(profile);
        }
    }

    [[nodiscard]] int64_t drained(int64_t vtime, const DeviceProfile& profile) const {
        int64_t ready = vtime + 1;
        const int64_t earliest = earliest_rf_visible(profile);
        for (const auto v : reg_visible) ready = std::max<int64_t>(ready, v - issue_register_stages);
        for (const auto e : read_until) ready = std::max(ready, e - earliest);
        for (const auto r : predicate_ready) ready = std::max(ready, r);
        for (const auto v : ureg_visible) ready = std::max<int64_t>(ready, v - int64_t{issue_to_urf_sample});
        return ready;
    }

    void reset() { reg_visible.fill(0); read_until.fill(0); predicate_ready.fill(0); ureg_visible.fill(0); }
};

struct LoopEntry {
    std::size_t before = 0;
    int64_t before_vtime = 0, head_vtime = 0;
    FixedTimeline before_loop;
    int64_t extra = 0;

    void check(const Instruction& inst, const DeviceProfile& profile, int64_t vtime) {
        const auto at = head_vtime + vtime;
        extra = std::max(extra, before_loop.required(inst, profile, at) - at);
    }
    void check_end(const DeviceProfile& profile, int64_t next) {
        const auto at = head_vtime + next;
        extra = std::max(extra, before_loop.drained(at - 1, profile) - at);
    }
    [[nodiscard]] std::optional<int64_t> stall() const {
        return extra == 0 ? std::nullopt : std::optional<int64_t>{head_vtime + extra - before_vtime};
    }
};

struct FixedScheduler {
    FixedTimeline timeline;
    int64_t vtime = 0, previous_vtime = 0;
    std::optional<std::size_t> previous;
    std::optional<LoopEntry> entry;

    template <typename ApplyStall>
    void settle(std::vector<Instruction>& insts, const ApplyStall& apply) {
        if (const auto s = entry->stall(); s.has_value()) apply(insts[entry->before], *s);
        entry.reset();
    }

    template <typename ApplyStall>
    void enter_loop_head(std::vector<Instruction>& insts, const DeviceProfile& profile, const ApplyStall& apply) {
        if (!previous.has_value()) return;
        if (entry.has_value()) { entry->check_end(profile, vtime); settle(insts, apply); }
        if (insts[*previous].opcode != Opcode::halt) entry = LoopEntry{*previous, previous_vtime, vtime, timeline};
        reset_block();
    }

    template <typename ApplyDepStall, typename ApplyEntryStall>
    void place(Instruction& inst, std::vector<Instruction>& insts, const DeviceProfile& profile,
               bool clear_stall, const ApplyDepStall& apply_dep, const ApplyEntryStall& apply_entry) {
        if (const auto req = timeline.required(inst, profile, vtime); req > vtime) {
            if (!previous.has_value()) throw SimError("internal: first instruction cannot need a stall");
            apply_dep(insts[*previous], inst, req - previous_vtime);
            vtime = req;
        }
        if (clear_stall) inst.control.stall = 0;
        if (entry.has_value()) {
            entry->check(inst, profile, vtime);
            if (inst.opcode == Opcode::halt) settle(insts, apply_entry);
        }
        timeline.record(inst, profile, vtime);
    }

    template <typename ApplyDrainStall, typename ApplyEntryStall>
    void drain_control(Instruction& inst, std::vector<Instruction>& insts, const DeviceProfile& profile,
                       const ApplyDrainStall& apply_drain, const ApplyEntryStall& apply_entry) {
        const auto all_ready = timeline.drained(vtime, profile);
        if (all_ready - vtime > std::max<int64_t>(inst.control.stall, 1)) apply_drain(inst, all_ready - vtime);
        if (entry.has_value()) {
            entry->check_end(profile, vtime + std::max<int64_t>(inst.control.stall, 1));
            settle(insts, apply_entry);
        }
        reset_block();
    }

    void advance(std::size_t index, int64_t step) { previous = index; previous_vtime = vtime; vtime += step; }
    void reset_block() { timeline.reset(); previous.reset(); previous_vtime = 0; vtime = 0; }
};

std::vector<uint8_t> known_landed_flags(const Cfg& cfg, const std::vector<uint8_t>& named_flags) {
    constexpr uint8_t every = 0x3f;
    std::vector<uint8_t> landed(cfg.count, every);
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t i = 0; i < cfg.count; ++i) {
            uint8_t known = i == 0 || cfg.predecessors[i].empty() ? 0 : every;
            for (const auto before : cfg.predecessors[i]) known &= static_cast<uint8_t>(landed[before] | named_flags[before]);
            if (known != landed[i]) { landed[i] = known; changed = true; }
        }
    }
    return landed;
}

void refuse_split_without_ssy(const IrProgram& ir, const DeviceProfile& profile) {
    if (profile.core_divergence_stack_entries == 0) return;
    for (const auto& inst : ir.insts) {
        if (inst.opcode == Opcode::ssy) return;
    }
    for (const auto& inst : ir.insts) {
        if (!ir_is_divergent_branch(inst) || inst.predicate == pred_pt) continue;
        const auto name = inst.predicate < 7 ? "p" + std::to_string(inst.predicate)
            : "%" + ir.pred_regs.at(inst.predicate - pred_named_base).name;
        throw SimError("line " + std::to_string(inst.line) + ": '@" + (inst.predicate_invert ? "!" : "") +
            name + " " + inst.source + "' splits the warp's lanes and the kernel has no ssy; a per-lane branch needs "
            "an ssy / sync pair around it (kernels/diverge.qtx), or bra.uni if every lane agrees");
    }
}

} // namespace

AssemblyProgram compile_qtx(std::string_view source, const DeviceProfile& profile, bool check_unwritten_reads) {
    validate_device_profile(profile);
    auto ir = parse_qtx(source, profile);
    refuse_split_without_ssy(ir, profile);
    const auto unwritten = check_unwritten_reads ? unwritten_read(ir, build_cfg(ir)) : std::nullopt;
    auto program = allocate_and_lower(ir, profile);

    const auto cfg = build_cfg(program.instructions);
    std::array<bool, 6> live{}, launch_flag{};
    for (const auto& flag : program.flags) launch_flag[flag.bar] = true;
    const auto landed = known_landed_flags(cfg, program.named_flags);
    const auto pending_at = [&](std::size_t i) {
        auto pending = launch_flag;
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if (i < landed.size() && ((landed[i] >> bar) & 1) != 0) pending[bar] = false;
        }
        return pending;
    };
    std::array<bool, 6> flag_pending = launch_flag;
    std::vector<bool> labelled(program.instructions.size(), false);
    for (const auto& label : program.labels) {
        if (label.instruction_index < labelled.size()) labelled[label.instruction_index] = true;
    }

    std::array<std::optional<uint8_t>, 256> pending_register{};
    std::array<uint8_t, 256> pending_async_read_mask{};
    uint8_t acc_store_mask = 0, acc_load_mask = 0;
    std::optional<uint8_t> store_barrier, acc_store_barrier, mma_barrier, read_barrier;

    const auto release = [&](uint8_t mask) {
        for (auto& p : pending_register) {
            if (p.has_value() && (mask & (1u << *p)) != 0) p.reset();
        }
        for (auto& m : pending_async_read_mask) m &= static_cast<uint8_t>(~mask);
        acc_store_mask &= static_cast<uint8_t>(~mask);
        acc_load_mask &= static_cast<uint8_t>(~mask);
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if ((mask & (1u << bar)) != 0) { live[bar] = false; flag_pending[bar] = false; }
        }
        for (auto* tracked : {&store_barrier, &acc_store_barrier, &mma_barrier, &read_barrier}) {
            if (tracked->has_value() && (mask & (1u << **tracked)) != 0) tracked->reset();
        }
    };

    std::array<uint64_t, 6> allocated_at{};
    uint64_t allocations = 0;
    const auto allocate_free = [&](std::optional<uint8_t> exclude = std::nullopt) -> std::optional<uint8_t> {
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if (!live[bar] && !flag_pending[bar] && bar != exclude) {
                live[bar] = true;
                allocated_at[bar] = ++allocations;
                return bar;
            }
        }
        return std::nullopt;
    };
    const auto allocate = [&](Instruction& inst, std::optional<uint8_t> exclude = std::nullopt) -> uint8_t {
        if (const auto free = allocate_free(exclude); free.has_value()) return *free;
        std::optional<uint8_t> chosen;
        for (uint8_t bar = 0; bar < 6 && !chosen.has_value(); ++bar) {
            if (!live[bar] && bar != exclude) chosen = bar;
        }
        if (!chosen.has_value()) {
            for (uint8_t bar = 0; bar < 6; ++bar) {
                if (bar != exclude && (!chosen.has_value() || allocated_at[bar] < allocated_at[*chosen])) chosen = bar;
            }
            const auto mask = static_cast<uint8_t>(1u << *chosen);
            inst.control.wait_mask |= mask;
            release(mask);
        }
        live[*chosen] = true;
        allocated_at[*chosen] = ++allocations;
        return *chosen;
    };
    const auto completion_barrier = [&](Instruction& inst, std::optional<uint8_t>& own,
                                        const std::optional<uint8_t>& other) -> uint8_t {
        if (!own.has_value()) {
            if (!other.has_value()) own = allocate(inst);
            else if (const auto free = allocate_free(); free.has_value()) own = free;
            else own = other;
        }
        return *own;
    };

    FixedScheduler sched;
    const auto checked_stall = [](Instruction& target, int64_t stall, uint32_t line, const char* msg) {
        if (stall > static_cast<int64_t>(encoding::stall_mask)) {
            throw SimError("line " + std::to_string(line) + ": " + msg);
        }
        target.control.stall = static_cast<uint8_t>(stall);
    };
    const auto set_entry = [&](Instruction& before, int64_t s) {
        checked_stall(before, s, before.line, "the stall before a loop head exceeds the five-bit field");
    };
    const auto set_dep = [&](Instruction& prev, const Instruction& cur, int64_t s) {
        checked_stall(prev, s, cur.line, "required stall exceeds the five-bit field (nop insertion not implemented)");
    };
    const auto set_drain = [&](Instruction& inst, int64_t s) {
        checked_stall(inst, s, inst.line, "control-flow drain exceeds the five-bit stall field");
    };

    for (std::size_t index = 0; index < program.instructions.size(); ++index) {
        auto& inst = program.instructions[index];
        if (cfg.loop_heads[index]) sched.enter_loop_head(program.instructions, profile, set_entry);
        if (labelled[index]) flag_pending = pending_at(index);
        check_instruction(inst, profile, "line " + std::to_string(inst.line));

        uint8_t wait_mask = 0;
        for (const auto s : vector_sources(inst)) {
            if (pending_register[s].has_value()) wait_mask |= static_cast<uint8_t>(1u << *pending_register[s]);
        }
        if (const auto dst = vector_destination(inst); dst.has_value()) {
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) {
                if (pending_register[*dst + j].has_value()) wait_mask |= static_cast<uint8_t>(1u << *pending_register[*dst + j]);
                wait_mask |= pending_async_read_mask[*dst + j];
            }
        }
        if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8 ||
            inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
            wait_mask |= acc_store_mask;
            if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) wait_mask |= acc_load_mask;
        }
        if (inst.opcode == Opcode::mbar_arrive) {
            if (store_barrier.has_value()) wait_mask |= static_cast<uint8_t>(1u << *store_barrier);
            if (acc_store_barrier.has_value()) wait_mask |= static_cast<uint8_t>(1u << *acc_store_barrier);
        }
        if (inst.opcode == Opcode::halt || inst.opcode == Opcode::nop || transfers_control(inst.opcode)) {
            for (uint8_t bar = 0; bar < 6; ++bar) {
                if (live[bar]) wait_mask |= static_cast<uint8_t>(1u << bar);
            }
        }
        for (uint8_t bar = 0; bar < 6; ++bar) {
            if ((program.named_flags[index] & (1u << bar)) != 0 && flag_pending[bar]) wait_mask |= static_cast<uint8_t>(1u << bar);
        }
        inst.control.wait_mask = wait_mask;
        if (wait_mask != 0) release(wait_mask);

        sched.place(inst, program.instructions, profile, true, set_dep, set_entry);

        if (inst.opcode == Opcode::lds || inst.opcode == Opcode::lds_uni || inst.opcode == Opcode::ldg ||
            inst.opcode == Opcode::ldg_v8 || inst.opcode == Opcode::ldg_uni || is_atomic(inst.opcode)) {
            const auto bar = allocate(inst);
            inst.control.set_depbar = bar;
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) pending_register[inst.dst + j] = bar;
            if (inst.opcode == Opcode::lds || inst.opcode == Opcode::ldg || inst.opcode == Opcode::ldg_v8) {
                if (!read_barrier.has_value()) read_barrier = allocate(inst, bar);
                inst.control.read_depbar = *read_barrier;
                pending_async_read_mask[inst.src0] |= static_cast<uint8_t>(1u << *read_barrier);
            }
        } else if (inst.opcode == Opcode::sts || inst.opcode == Opcode::stg || inst.opcode == Opcode::stg_v8) {
            inst.control.set_depbar = completion_barrier(inst, store_barrier, acc_store_barrier);
            if (!read_barrier.has_value()) read_barrier = allocate(inst, *store_barrier);
            inst.control.read_depbar = *read_barrier;
            const auto bit = static_cast<uint8_t>(1u << *read_barrier);
            pending_async_read_mask[inst.src0] |= bit;
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) pending_async_read_mask[inst.src1 + j] |= bit;
        } else if (inst.opcode == Opcode::acc_ld || inst.opcode == Opcode::acc_ld_v8) {
            const auto bar = allocate(inst);
            inst.control.set_depbar = bar;
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) pending_register[inst.dst + j] = bar;
            acc_load_mask |= static_cast<uint8_t>(1u << bar);
        } else if (inst.opcode == Opcode::acc_st || inst.opcode == Opcode::acc_st_v8) {
            const auto bar = completion_barrier(inst, acc_store_barrier, store_barrier);
            inst.control.set_depbar = bar;
            const auto bit = static_cast<uint8_t>(1u << bar);
            acc_store_mask |= bit;
            for (unsigned j = 0; j < register_span(inst.opcode); ++j) pending_async_read_mask[inst.src1 + j] |= bit;
        } else if (is_mma_async(inst.opcode)) {
            if (!mma_barrier.has_value()) mma_barrier = allocate(inst);
            inst.control.set_depbar = *mma_barrier;
        }

        if (transfers_control(inst.opcode)) {
            sched.drain_control(inst, program.instructions, profile, set_drain, set_entry);
            live.fill(false);
            flag_pending = pending_at(index + 1);
            pending_register.fill(std::nullopt);
            pending_async_read_mask.fill(0);
            acc_store_mask = 0;
            acc_load_mask = 0;
            store_barrier.reset();
            acc_store_barrier.reset();
            mma_barrier.reset();
            read_barrier.reset();
            continue;
        }
        sched.advance(index, 1);
    }
    if (sched.entry.has_value()) sched.settle(program.instructions, set_entry);
    if (unwritten.has_value()) throw SimError(*unwritten);
    return program;
}

AssemblyProgram compile_qtx_file(const std::string& path, const DeviceProfile& profile) {
    return compile_qtx(read_file(path), profile);
}

Kernel schedule_fixed_stalls(Kernel kernel, const DeviceProfile& profile) {
    std::vector<Instruction> instructions;
    instructions.reserve(kernel.words.size());
    for (const auto word : kernel.words) instructions.push_back(decode(word));
    const auto cfg = build_cfg(instructions);

    FixedScheduler sched;
    const auto set_stall = [](Instruction& inst, int64_t stall) {
        if (stall > static_cast<int64_t>(encoding::stall_mask)) {
            throw SimError("a fixed-latency dependency needs a stall beyond the five-bit field");
        }
        inst.control.stall = static_cast<uint8_t>(stall);
    };
    const auto set_dep = [&](Instruction& prev, const Instruction&, int64_t s) { set_stall(prev, s); };
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        auto& inst = instructions[index];
        if (cfg.loop_heads[index]) sched.enter_loop_head(instructions, profile, set_stall);
        sched.place(inst, instructions, profile, false, set_dep, set_stall);
        if (transfers_control(inst.opcode)) {
            sched.drain_control(inst, instructions, profile, set_stall, set_stall);
            continue;
        }
        sched.advance(index, std::max<int64_t>(inst.control.stall, 1));
    }
    if (sched.entry.has_value()) sched.settle(instructions, set_stall);
    for (std::size_t index = 0; index < instructions.size(); ++index) kernel.words[index] = encode(instructions[index]);
    return kernel;
}

} // namespace nanosm
