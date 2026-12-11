// qtx register allocation and lowering: gives IrProgram's virtual IDs physical vector, uniform and
// predicate register numbers (bank assignment, bank-conflict copies, liveness and interference,
// numbering, a register per constant-load site, named predicates), holds the unwritten-read check,
// and lowers once to an AssemblyProgram with resolved displacements and formatted text.

#include "qtxc/internal.hpp"
#include "timing.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <numeric>
#include <set>

namespace nanosm {
namespace {

enum class Kind : uint8_t { none, vector, uniform };

struct Slot {
    Kind kind = Kind::none;
    uint32_t width = 1;
    bool read = false;
    bool written = false;
};

using Slots = std::array<Slot, 4>;

Slots register_slots(const IrInst& inst) {
    Slots slots;
    const auto& form = form_info(inst.opcode);
    for (std::size_t slot = 0; slot < 4; ++slot) {
        const auto& operand = form.operands[slot];
        auto file = operand.file;
        if (file == RegisterFile::either) file = inst.src1_uniform ? RegisterFile::uniform : RegisterFile::vector;
        if (file != RegisterFile::vector && file != RegisterFile::uniform) continue;
        auto& entry = slots[slot];
        entry.kind = file == RegisterFile::vector ? Kind::vector : Kind::uniform;
        entry.width = operand.width == OperandWidth::span ? register_span(inst.opcode)
            : operand.width == OperandWidth::coordinates ? tma_coordinate_count(inst.opcode) : 1;
        (slot == 0 ? entry.written : entry.read) = true;
    }
    return slots;
}

std::vector<uint32_t> distinct_places(const std::vector<uint32_t>& places) {
    std::vector<uint32_t> out;
    for (const auto p : places) {
        if (std::find(out.begin(), out.end(), p) == out.end()) out.push_back(p);
    }
    return out;
}

std::vector<uint32_t> issue_places(const IrInst& inst) {
    if (form_info(inst.opcode).reads == VectorReads::after_issue) return {};
    const auto s = register_slots(inst);
    std::vector<uint32_t> result;
    for (std::size_t slot = 1; slot < 4; ++slot) {
        if (s[slot].kind != Kind::vector) continue;
        for (uint32_t j = 0; j < s[slot].width; ++j) result.push_back(inst.regs[slot] + j);
    }
    return distinct_places(result);
}

std::vector<uint32_t> preferred_places(const IrInst& inst) {
    if (inst.opcode == Opcode::sts || inst.opcode == Opcode::stg) return distinct_places({inst.regs[1], inst.regs[2]});
    return issue_places(inst);
}

const char* file_kind_name(bool uniform) { return uniform ? "uniform" : "vector"; }
std::string percent(const VReg& entry) { return "%" + entry.name; }

std::string authors_name(const VReg& entry) {
    if (!entry.name.starts_with("qtxc_")) return percent(entry);
    return entry.scratch ? "a copy qtxc inserted" : "the uniform register an ld.param reads through";
}

struct Node {
    uint32_t first = 0;
    uint32_t size = 1;
    bool scratch = false;
    bool per_site = false; // %qtxc_const: allocated per load/use site
    int32_t bank = -1;
    int32_t base = -1;
};

struct File {
    bool uniform = false;
    const std::vector<VReg>* registers = nullptr;
    std::vector<Node> nodes;
    std::vector<uint32_t> node_of;

    [[nodiscard]] uint8_t number_of(uint32_t place) const {
        const auto& node = nodes[node_of[place]];
        return static_cast<uint8_t>(static_cast<uint32_t>(node.base) + place - node.first);
    }
};

File make_file(const IrProgram& ir, bool uniform) {
    File file;
    file.uniform = uniform;
    file.registers = uniform ? &ir.uniform_regs : &ir.vector_regs;
    file.node_of.assign(file.registers->size(), 0);
    for (uint32_t place = 0; place < file.registers->size();) {
        const auto& entry = (*file.registers)[place];
        const uint32_t size = entry.group >= 0 ? ir.groups[static_cast<std::size_t>(entry.group)].size : 1;
        const bool per_site = uniform && ir.const_reg.has_value() && place == *ir.const_reg;
        for (uint32_t m = 0; m < size; ++m) file.node_of[place + m] = static_cast<uint32_t>(file.nodes.size());
        file.nodes.push_back({place, size, entry.scratch, per_site, -1, -1});
        place += size;
    }
    return file;
}

// ---- 1. bank assignment ----

struct Round {
    std::vector<std::pair<uint32_t, uint32_t>> members; // (node, offset within node)
    uint64_t weight = 1;
    uint32_t min_soft = 0; // least soft excess possible for members.size() across the banks
};

struct BankCost {
    uint64_t hard = 0; // reads over a bank's read window (forces a copy)
    uint64_t soft = 0; // reads over one read port a cycle (fewer window refusals)

    bool operator<(const BankCost& other) const {
        return hard != other.hard ? hard < other.hard : soft < other.soft;
    }
};

struct Banks {
    uint32_t banks = 1;
    uint32_t ports = 1;
    uint32_t bank_reads = 1;
    std::vector<Round> rounds;
    std::vector<std::vector<uint32_t>> rounds_of;
    std::vector<int32_t> bank;

    static uint32_t soft_for_count(uint32_t count, uint32_t ports) {
        if (count <= ports) return 0;
        const uint32_t over = count - ports;
        return over * over;
    }

    static uint32_t min_soft_for(std::size_t members, uint32_t banks, uint32_t ports) {
        const auto m = static_cast<uint32_t>(members);
        const uint32_t q = m / banks, rem = m % banks;
        return rem * soft_for_count(q + 1, ports) + (banks - rem) * soft_for_count(q, ports);
    }

    [[nodiscard]] std::pair<uint32_t, uint32_t> round_excess(const Round& round) const {
        std::vector<uint32_t> count(banks, 0);
        for (const auto& [node, offset] : round.members) {
            if (bank[node] >= 0) ++count[(static_cast<uint32_t>(bank[node]) + offset) % banks];
        }
        uint32_t hard = 0, soft = 0;
        for (const auto c : count) {
            if (c > bank_reads) hard += c - bank_reads;
            soft += soft_for_count(c, ports);
        }
        return {hard, soft};
    }

    [[nodiscard]] bool at_floor(uint32_t node) const {
        for (const auto idx : rounds_of[node]) {
            const auto [hard, soft] = round_excess(rounds[idx]);
            if (hard != 0 || soft > rounds[idx].min_soft) return false;
        }
        return true;
    }

    [[nodiscard]] BankCost cost_of(uint32_t node) const {
        BankCost cost;
        for (const auto idx : rounds_of[node]) {
            const auto [hard, soft] = round_excess(rounds[idx]);
            cost.hard += rounds[idx].weight * hard;
            cost.soft += rounds[idx].weight * soft;
        }
        return cost;
    }
};

void choose_banks(Banks& state) {
    const auto node_count = state.rounds_of.size();
    std::vector<uint32_t> order;
    std::vector<uint64_t> weight(node_count, 0);
    for (uint32_t node = 0; node < node_count; ++node) {
        if (state.rounds_of[node].empty()) continue;
        order.push_back(node);
        for (const auto idx : state.rounds_of[node]) weight[node] += state.rounds[idx].weight;
    }
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return weight[a] > weight[b]; });
    std::vector<uint32_t> used(state.banks, 0);
    const auto preference = [&]() {
        std::vector<uint32_t> banks(state.banks);
        std::iota(banks.begin(), banks.end(), 0u);
        std::stable_sort(banks.begin(), banks.end(), [&](uint32_t a, uint32_t b) { return used[a] < used[b]; });
        return banks;
    };

    uint64_t steps = 0;
    bool gave_up = false;
    const auto search = [&](const auto& self, std::size_t pos) -> bool {
        if (pos == order.size()) return true;
        if (++steps > 200000) { gave_up = true; return false; }
        const auto node = order[pos];
        for (const auto cand : preference()) {
            state.bank[node] = static_cast<int32_t>(cand);
            if (state.at_floor(node)) {
                ++used[cand];
                if (self(self, pos + 1)) return true;
                --used[cand];
                if (gave_up) break;
            }
        }
        state.bank[node] = -1;
        return false;
    };
    if (search(search, 0)) return;

    const auto best_bank_for = [&](uint32_t node, const std::vector<uint32_t>& candidates, uint32_t initial, BankCost best_cost) {
        uint32_t best = initial;
        for (const auto cand : candidates) {
            state.bank[node] = static_cast<int32_t>(cand);
            if (const auto cost = state.cost_of(node); cost < best_cost) {
                best_cost = cost;
                best = cand;
            }
        }
        state.bank[node] = static_cast<int32_t>(best);
        return best;
    };
    std::fill(used.begin(), used.end(), 0u);
    for (const auto node : order) state.bank[node] = -1;
    for (const auto node : order) ++used[best_bank_for(node, preference(), 0, {~uint64_t{0}, ~uint64_t{0}})];

    std::vector<uint32_t> all_banks(state.banks);
    std::iota(all_banks.begin(), all_banks.end(), 0u);
    for (int pass = 0; pass < 64; ++pass) {
        bool moved = false;
        for (const auto node : order) {
            const auto cur = static_cast<uint32_t>(state.bank[node]);
            moved = moved || best_bank_for(node, all_banks, cur, state.cost_of(node)) != cur;
        }
        if (!moved) break;
    }
}

// ---- 2. liveness, interference, and numbering ----

struct Liveness {
    std::vector<BitSet> in, out, defined;
};

template <typename Uses, typename Defines>
Liveness liveness(const Cfg& cfg, std::size_t places, const Uses& uses, const Defines& defines) {
    Liveness res{std::vector<BitSet>(cfg.count, BitSet(places)),
                 std::vector<BitSet>(cfg.count, BitSet(places)),
                 std::vector<BitSet>(cfg.count, BitSet(places))};
    std::vector<BitSet> used(cfg.count, BitSet(places)), killed(cfg.count, BitSet(places));
    for (std::size_t i = 0; i < cfg.count; ++i) {
        for (const auto place : uses(i)) used[i].set(place);
        for (const auto& [place, whole] : defines(i)) {
            res.defined[i].set(place);
            (whole ? killed[i] : used[i]).set(place);
        }
    }
    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t i = cfg.count; i-- > 0;) {
            for (const auto succ : cfg.successors[i]) {
                if (succ < cfg.count) changed = res.out[i].merge(res.in[succ]) || changed;
            }
            BitSet in = res.out[i];
            for (std::size_t w = 0; w < in.words.size(); ++w) {
                in.words[w] = (in.words[w] & ~killed[i].words[w]) | used[i].words[w];
            }
            changed = res.in[i].merge(in) || changed;
        }
    }
    const auto before = written_before(cfg, res.defined, places).in;
    for (std::size_t i = 0; i < cfg.count; ++i) {
        BitSet after = before[i];
        after.merge(res.defined[i]);
        for (std::size_t w = 0; w < after.words.size(); ++w) {
            res.in[i].words[w] &= before[i].words[w];
            res.out[i].words[w] &= after.words[w];
        }
    }
    return res;
}

std::vector<std::vector<bool>> interference(
    std::size_t count, const std::vector<uint32_t>& node_of, const Liveness& live) {
    std::vector<std::vector<bool>> result(count, std::vector<bool>(count, false));
    const auto mark = [&](const BitSet& a, const BitSet* b) {
        std::vector<bool> seen(count, false);
        std::vector<uint32_t> nodes;
        for (std::size_t p = 0; p < node_of.size(); ++p) {
            if (!a.test(p) && (b == nullptr || !b->test(p))) continue;
            const auto n = node_of[p];
            if (!seen[n]) { seen[n] = true; nodes.push_back(n); }
        }
        for (const auto x : nodes) {
            for (const auto y : nodes) {
                if (x != y) result[x][y] = true;
            }
        }
    };
    for (std::size_t i = 0; i < live.out.size(); ++i) mark(live.out[i], &live.defined[i]);
    if (!live.in.empty()) mark(live.in[0], nullptr);
    return result;
}

void number_file(
    File& file, const std::vector<std::vector<bool>>& interferes, uint32_t banks, uint32_t soft, uint32_t hard,
    const std::string& capacity) {
    std::vector<uint32_t> order(file.nodes.size());
    std::iota(order.begin(), order.end(), 0u);
    const auto rank = [&](uint32_t node) {
        const auto& n = file.nodes[node];
        return n.size > 1 ? 0 : n.bank >= 0 ? 1 : 2;
    };
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (rank(a) != rank(b)) return rank(a) < rank(b);
        return rank(a) == 0 && file.nodes[a].size > file.nodes[b].size;
    });
    std::vector<uint32_t> placed;
    const auto fits = [&](uint32_t node, uint32_t base, bool share) {
        const auto end = base + file.nodes[node].size;
        for (const auto other : placed) {
            if (share && !interferes[node][other]) continue;
            const auto ob = static_cast<uint32_t>(file.nodes[other].base);
            if (base < ob + file.nodes[other].size && ob < end) return false;
        }
        return true;
    };
    for (const auto node : order) {
        auto& n = file.nodes[node];
        if (n.per_site) continue;
        const uint32_t step = n.bank >= 0 ? banks : 1, start = n.bank >= 0 ? static_cast<uint32_t>(n.bank) : 0;
        for (const auto& [share, limit] : {std::pair{false, soft}, std::pair{true, soft}, std::pair{true, hard}}) {
            for (uint32_t base = start; n.base < 0 && base + n.size <= limit; base += step) {
                if (fits(node, base, share)) n.base = static_cast<int32_t>(base);
            }
        }
        if (n.base < 0) {
            const auto& entry = (*file.registers)[n.first];
            throw SimError("line " + std::to_string(entry.line) + ": no " + file_kind_name(file.uniform) +
                " register is left for " + authors_name(entry) + ": more values are held at once than " + capacity);
        }
        placed.push_back(node);
    }
}

std::size_t edit_distance(const std::string& a, const std::string& b) {
    std::vector<std::size_t> row(b.size() + 1);
    std::iota(row.begin(), row.end(), std::size_t{0});
    for (std::size_t i = 1; i <= a.size(); ++i) {
        std::size_t diag = row[0];
        row[0] = i;
        for (std::size_t j = 1; j <= b.size(); ++j) {
            const auto above = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] == b[j - 1] ? 0 : 1)});
            diag = above;
        }
    }
    return row[b.size()];
}

uint8_t& phys_slot(Instruction& inst, std::size_t slot) {
    return slot == 0 ? inst.dst : slot == 1 ? inst.src0 : slot == 2 ? inst.src1 : inst.src2;
}

// Per-site uniform registers for %qtxc_const loads.
std::vector<int32_t> allocate_constant_sites(
    const IrProgram& ir, const std::vector<Slots>& slots, const File& ufile,
    const Liveness& uniform_live, const DeviceProfile& profile) {
    std::vector<int32_t> site_reg(ir.insts.size(), -1);
    if (!ir.const_reg.has_value()) return site_reg;
    const auto const_id = *ir.const_reg;
    std::vector<bool> named(profile.urf_registers, false);
    for (uint32_t p = 0; p < ir.uniform_regs.size(); ++p) {
        if (p != const_id) named[ufile.number_of(p)] = true;
    }
    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        const auto& load = ir.insts[i];
        if (!load.is_const_load) continue;
        const auto reads_const = [&](std::size_t j) {
            for (std::size_t s = 1; s < 4; ++s) {
                if (slots[j][s].kind == Kind::uniform && slots[j][s].read && ir.insts[j].regs[s] == const_id) return true;
            }
            return false;
        };
        auto end = i + 1;
        while (end < ir.insts.size() && !reads_const(end)) ++end;
        if (end == ir.insts.size()) throw SimError("internal: a constant's umov with no reader");
        std::vector<bool> taken(profile.urf_registers, false);
        for (auto j = i; j < end; ++j) {
            for (uint32_t p = 0; p < ir.uniform_regs.size(); ++p) {
                if (p != const_id && (uniform_live.out[j].test(p) || uniform_live.defined[j].test(p))) {
                    taken[ufile.number_of(p)] = true;
                }
            }
        }
        std::optional<uint32_t> chosen;
        for (const bool unnamed_only : {true, false}) {
            for (uint32_t r = 0; r < profile.urf_registers && !chosen.has_value(); ++r) {
                if (!taken[r] && !(unnamed_only && named[r])) chosen = r;
            }
        }
        if (!chosen.has_value()) {
            throw SimError("line " + std::to_string(load.line) + ": no uniform register is left for the "
                "constant " + load.imm_text[0] + ", which this line reads from a uniform register: "
                "more values are held at once than this profile's " + std::to_string(profile.urf_registers) +
                " (urf.registers)");
        }
        for (auto j = i; j <= end; ++j) site_reg[j] = static_cast<int32_t>(*chosen);
    }
    return site_reg;
}

std::vector<uint8_t> allocate_predicates(const IrProgram& ir, const Cfg& cfg) {
    const auto count = ir.pred_regs.size();
    std::vector<uint8_t> number(count, 0);
    if (count == 0) return number;
    std::array<bool, 7> named{};
    for (const auto& inst : ir.insts) {
        if (inst.predicate < 7) named[inst.predicate] = true;
        if (const auto dst = ir_pred_destination(inst); dst.has_value() && *dst < 7) named[*dst] = true;
    }
    const auto uses = [&](std::size_t i) {
        return ir.insts[i].predicate >= pred_named_base
            ? std::vector<uint32_t>{ir.insts[i].predicate - pred_named_base} : std::vector<uint32_t>{};
    };
    const auto defines = [&](std::size_t i) {
        std::vector<std::pair<uint32_t, bool>> result;
        const auto& inst = ir.insts[i];
        if (const auto dst = ir_pred_destination(inst); dst.has_value() && *dst >= pred_named_base) {
            result.emplace_back(*dst - pred_named_base, !(ir_has_mask(inst) && can_be_masked(inst.opcode)));
        }
        return result;
    };
    std::vector<uint32_t> id_map(count);
    std::iota(id_map.begin(), id_map.end(), 0u);
    const auto interferes = interference(count, id_map, liveness(cfg, count, uses, defines));
    std::vector<int32_t> given(count, -1);
    uint32_t free_preds = 0;
    for (const auto t : named) free_preds += t ? 0 : 1;
    for (uint32_t p = 0; p < count; ++p) {
        for (const bool share : {false, true}) {
            for (uint8_t cand = 0; cand < 7 && given[p] < 0; ++cand) {
                if (named[cand]) continue;
                bool fits = true;
                for (uint32_t o = 0; o < p && fits; ++o) {
                    if (given[o] == cand && (!share || interferes[p][o])) fits = false;
                }
                if (fits) given[p] = cand;
            }
        }
        if (given[p] < 0) {
            const auto& entry = ir.pred_regs[p];
            throw SimError("line " + std::to_string(entry.line) + ": no predicate is left for " + percent(entry) +
                ": more predicate values are held at once than the " + std::to_string(free_preds) +
                " of p0..p6 the kernel does not name by number");
        }
        number[p] = static_cast<uint8_t>(given[p]);
    }
    return number;
}

std::string format_asm_instruction(
    const Instruction& inst, const IrInst& src,
    const std::vector<AssemblyLabel>& labels, const DeviceProfile& profile) {
    if (has_displacement(inst.opcode)) {
        return opcode_name(inst.opcode) + " " + labels[static_cast<std::size_t>(src.target_label)].name;
    }
    if (src.imm_text[0].empty() && src.imm_text[1].empty()) {
        return format_instruction(inst, false, &profile.mma_shapes);
    }
    const auto& form = form_info(inst.opcode);
    const std::array<uint8_t, 4> regs = {inst.dst, inst.src0, inst.src1, inst.src2};
    const auto reg_text = [&](std::size_t slot) {
        auto file = form.operands[slot].file;
        if (file == RegisterFile::either) file = inst.src1_uniform ? RegisterFile::uniform : RegisterFile::vector;
        const char* prefix = file == RegisterFile::uniform ? "ur" : file == RegisterFile::predicate ? "p" : "r";
        return prefix + std::to_string(regs[slot]);
    };
    const auto mma_operand = [&](uint8_t base, bool a_operand) {
        const auto& text = src.imm_text[a_operand ? 0 : 1];
        if (!text.empty()) return "[ur" + std::to_string(base) + ", " + text + "]";
        const auto spacing = mma_row_spacing(inst, a_operand);
        return "[ur" + std::to_string(base) +
            (spacing == mma_default_spacing ? std::string() : ", " + std::to_string(spacing)) + "]";
    };
    std::string out = opcode_name(inst.opcode, &profile.mma_shapes);
    if (*form.text != '\0') out.push_back(' ');
    for (const char* letter = form.text; *letter != '\0'; ++letter) {
        switch (*letter) {
        case 'd': out += reg_text(0); break;
        case 'a': out += reg_text(1); break;
        case 'b': out += reg_text(2); break;
        case 'c': out += reg_text(3); break;
        case 'i':
        case 'x': out += src.imm_text[0]; break;
        case 'm': out += "[" + reg_text(1) + " " + src.imm_text[0] + "]"; break;
        case 'A': out += mma_operand(inst.src0, true); break;
        case 'B': out += mma_operand(inst.src1, false); break;
        default: out.push_back(*letter); break;
        }
    }
    return out;
}

} // namespace

namespace qtxc_internal {

std::optional<std::string> unwritten_read(const IrProgram& ir, const Cfg& cfg) {
    const auto vectors = ir.vector_regs.size(), uniforms = ir.uniform_regs.size();
    const auto first_pred = vectors + uniforms, places = first_pred + 7 + ir.pred_regs.size();
    const auto pred_place = [&](uint32_t pred) -> std::optional<std::size_t> {
        if (pred < 7) return first_pred + pred;
        if (pred >= pred_named_base) return first_pred + 7 + (pred - pred_named_base);
        return std::nullopt;
    };
    const auto name_of = [&](std::size_t p) {
        if (p < vectors) return percent(ir.vector_regs[p]);
        if (p < first_pred) return percent(ir.uniform_regs[p - vectors]);
        if (p < first_pred + 7) return "p" + std::to_string(p - first_pred);
        return percent(ir.pred_regs[p - first_pred - 7]);
    };

    std::vector<std::vector<std::size_t>> reads(ir.insts.size());
    std::vector<BitSet> writes(ir.insts.size(), BitSet(places));
    BitSet written_anywhere(places);
    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        const auto& inst = ir.insts[i];
        const auto slots = register_slots(inst);
        for (std::size_t slot = 0; slot < 4; ++slot) {
            const auto& entry = slots[slot];
            if (entry.kind == Kind::none) continue;
            const std::size_t base = (entry.kind == Kind::uniform ? vectors : 0) + inst.regs[slot];
            for (uint32_t j = 0; j < entry.width; ++j) {
                if (entry.read) reads[i].push_back(base + j);
                if (entry.written) writes[i].set(base + j);
            }
        }
        if (ir_has_mask(inst) && (is_branch(inst.opcode) || can_be_masked(inst.opcode))) {
            if (const auto p = pred_place(inst.predicate); p.has_value()) reads[i].push_back(*p);
        }
        if (const auto dst = ir_pred_destination(inst); dst.has_value()) {
            if (const auto p = pred_place(*dst); p.has_value()) writes[i].set(*p);
        }
        written_anywhere.merge(writes[i]);
    }

    const auto before = written_before(cfg, writes, places);
    const auto quoted = [&](const IrInst& inst) {
        std::string mask;
        if (ir_has_mask(inst)) {
            if (const auto p = pred_place(inst.predicate); p.has_value()) {
                mask = std::string("@") + (inst.predicate_invert ? "!" : "") + name_of(*p) + " ";
            }
        }
        return "'" + mask + inst.source + "'";
    };

    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        if (!before.reached[i]) continue;
        const auto& inst = ir.insts[i];
        for (const auto place : reads[i]) {
            if (before.in[i].test(place)) continue;
            const auto name = name_of(place);
            const auto where = "line " + std::to_string(inst.line) + ": " + name + " is read here (" + quoted(inst) + ")";
            if (written_anywhere.test(place)) {
                std::size_t first = 0;
                while (!writes[first].test(place)) ++first;
                return where + " before anything writes it (its first write is " +
                    (first == i ? "this instruction's own"
                                : "line " + std::to_string(ir.insts[first].line) + " (" + quoted(ir.insts[first]) + ")") + ")";
            }
            const bool is_pred = place >= first_pred;
            const std::size_t begin = is_pred ? first_pred : place < vectors ? 0 : vectors;
            const std::size_t end = is_pred ? places : place < vectors ? vectors : first_pred;
            std::string nearest;
            std::size_t best = name.size() <= 4 ? 2 : 3;
            for (auto other = begin; other < end; ++other) {
                if (!written_anywhere.test(other)) continue;
                const auto candidate = name_of(other);
                if (const auto dist = edit_distance(name, candidate); dist < best) { best = dist; nearest = candidate; }
            }
            return where + " and never written" + (nearest.empty() ? std::string() : "; did you mean " + nearest + "?");
        }
    }
    return std::nullopt;
}

AssemblyProgram allocate_and_lower(IrProgram& ir, const DeviceProfile& profile) {
    const uint32_t banks = profile.rf_banks, ports = profile.rf_read_ports_per_bank;
    const uint32_t bank_reads = ports * profile.rf_read_window_cycles;
    auto cfg = build_cfg(ir);

    // 1. Bank assignment for vector names read alongside another.
    const auto vectors = make_file(ir, false);
    Banks bank_state{banks, ports, bank_reads, {}, std::vector<std::vector<uint32_t>>(vectors.nodes.size()),
                     std::vector<int32_t>(vectors.nodes.size(), -1)};
    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        const auto needed = issue_places(ir.insts[i]).size();
        if (needed > uint64_t{banks} * bank_reads) {
            throw SimError("line " + std::to_string(ir.insts[i].line) + ": '" + ir.insts[i].source +
                "' reads " + std::to_string(needed) + " distinct vector registers, and this profile's " +
                "register file serves " + std::to_string(uint64_t{banks} * bank_reads) +
                " in a read window (rf.banks x rf.read_ports_per_bank x rf.read_window_cycles)");
        }
        const auto places = preferred_places(ir.insts[i]);
        if (banks <= 1 || places.size() <= ports) continue;
        Round round{{}, uint64_t{1} << (3 * std::min<uint32_t>(cfg.loop_depths[i], 6)),
                    Banks::min_soft_for(places.size(), banks, ports)};
        for (const auto p : places) {
            const auto node = vectors.node_of[p];
            round.members.emplace_back(node, p - vectors.nodes[node].first);
            bank_state.rounds_of[node].push_back(static_cast<uint32_t>(bank_state.rounds.size()));
        }
        bank_state.rounds.push_back(std::move(round));
    }
    choose_banks(bank_state);

    // 2. Insert bank-conflict copies on IR.
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> scratch;
    std::map<uint32_t, uint32_t> scratch_banks;
    std::set<std::string> taken_names;
    for (const auto& e : ir.vector_regs) taken_names.insert(e.name);
    for (const auto& e : ir.uniform_regs) taken_names.insert(e.name);
    const auto bank_of = [&](uint32_t p) {
        if (const auto f = scratch_banks.find(p); f != scratch_banks.end()) return f->second;
        const auto node = vectors.node_of[p];
        const uint32_t base = bank_state.bank[node] >= 0 ? static_cast<uint32_t>(bank_state.bank[node]) : 0;
        return (base + p - vectors.nodes[node].first) % banks;
    };
    const auto scratch_place = [&](uint32_t bank, uint32_t nth, uint32_t line) {
        if (const auto f = scratch.find({bank, nth}); f != scratch.end()) return f->second;
        std::string name = "qtxc_copy" + std::to_string(scratch.size());
        while (taken_names.contains(name)) name += "_";
        taken_names.insert(name);
        const auto place = static_cast<uint32_t>(ir.vector_regs.size());
        ir.vector_regs.push_back({std::move(name), line, "a copy qtxc inserted", -1, 0, true});
        scratch[{bank, nth}] = place;
        scratch_banks[place] = bank;
        return place;
    };

    std::vector<IrInst> rebuilt;
    std::vector<std::size_t> new_index(ir.insts.size(), 0);
    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        auto inst = ir.insts[i];
        new_index[i] = rebuilt.size();
        std::vector<uint32_t> taken_here(banks, 0);
        std::map<uint32_t, std::string> copied_from;
        const auto written_name = [&](uint32_t p) {
            const auto f = copied_from.find(p);
            return f != copied_from.end() ? f->second : percent(ir.vector_regs[p]);
        };
        for (;;) {
            const auto places = issue_places(inst);
            std::vector<std::vector<uint32_t>> by_bank(banks);
            if (places.size() > bank_reads) {
                for (const auto p : places) by_bank[bank_of(p)].push_back(p);
            }
            uint32_t crowded = banks, free_bank = 0;
            for (uint32_t b = 0; b < banks; ++b) {
                if (by_bank[b].size() > bank_reads && crowded == banks) crowded = b;
                if (by_bank[b].size() < by_bank[free_bank].size()) free_bank = b;
            }
            if (crowded == banks) break;

            const auto& loop = cfg.innermost_loops[i];
            const auto written_in_loop = [&](uint32_t p) {
                if (ir.vector_regs[p].scratch) return true;
                for (auto k = loop->first; k <= loop->second; ++k) {
                    const auto s = register_slots(ir.insts[k]);
                    for (std::size_t slot = 0; slot < 4; ++slot) {
                        if (s[slot].kind == Kind::vector && s[slot].written &&
                            p >= ir.insts[k].regs[slot] && p < ir.insts[k].regs[slot] + s[slot].width) return true;
                    }
                }
                return false;
            };
            auto victim = by_bank[crowded].back();
            bool invariant = false;
            if (loop.has_value()) {
                for (auto it = by_bank[crowded].rbegin(); it != by_bank[crowded].rend(); ++it) {
                    if (!written_in_loop(*it)) { victim = *it; invariant = true; break; }
                }
            }
            const auto place = scratch_place(free_bank, taken_here[free_bank]++, inst.line);
            std::string beside, beside_written;
            for (const auto o : by_bank[crowded]) {
                if (o == victim) continue;
                beside += (beside.empty() ? "" : ", ") + percent(ir.vector_regs[o]);
                beside_written += (beside_written.empty() ? "" : ", ") + written_name(o);
            }
            const auto victim_written = written_name(victim);
            IrInst copy;
            copy.opcode = Opcode::addi;
            copy.regs[0] = place;
            copy.regs[1] = victim;
            copy.line = inst.line;
            copy.source = inst.source;
            copy.note = "qtxc: a copy of " + percent(ir.vector_regs[victim]) + ", which shares a bank with " +
                beside + " in the next instruction";
            const std::string advice = invariant
                ? "; it is inside a loop that does not write " + victim_written + ": copying it into a second name before the loop, and reading that name here, avoids it"
                : loop.has_value()
                ? "; it is inside a loop that writes " + beside_written + " and " + victim_written + ", so a copy made before the loop would not hold their values here: the copy stays"
                : std::string();
            ir.warnings.push_back("line " + std::to_string(inst.line) + ": '" + inst.source + "' reads " +
                beside_written + " and " + victim_written +
                " from one register-file bank; qtxc inserted a copy of " + victim_written +
                " before it (one more instruction each time it runs" + advice + ")");
            copied_from[place] = victim_written;
            rebuilt.push_back(std::move(copy));
            ++ir.copies;

            const auto s = register_slots(inst);
            for (std::size_t slot = 1; slot < 4; ++slot) {
                if (s[slot].kind == Kind::vector && s[slot].width == 1 && s[slot].read && inst.regs[slot] == victim) {
                    inst.regs[slot] = place;
                }
            }
        }
        rebuilt.push_back(std::move(inst));
    }
    if (ir.copies != 0) {
        for (auto& label : ir.labels) {
            if (label.instruction_index < new_index.size()) label.instruction_index = new_index[label.instruction_index];
            else label.instruction_index = rebuilt.size();
        }
        ir.insts = std::move(rebuilt);
        cfg = build_cfg(ir);
    }

    // 3. Liveness, interference, and physical register numbering.
    auto vfile = make_file(ir, false);
    for (uint32_t node = 0; node < vfile.nodes.size(); ++node) {
        const auto p = vfile.nodes[node].first;
        if (const auto f = scratch_banks.find(p); f != scratch_banks.end()) vfile.nodes[node].bank = static_cast<int32_t>(f->second);
        else if (node < bank_state.bank.size()) vfile.nodes[node].bank = bank_state.bank[node];
    }

    std::vector<Slots> slots;
    slots.reserve(ir.insts.size());
    for (const auto& inst : ir.insts) slots.push_back(register_slots(inst));

    const auto places_of = [&](std::size_t i, Kind kind, bool written) {
        std::vector<std::pair<uint32_t, bool>> result;
        const auto& inst = ir.insts[i];
        for (std::size_t slot = 0; slot < 4; ++slot) {
            const auto& entry = slots[i][slot];
            if (entry.kind != kind || (written ? !entry.written : !entry.read)) continue;
            for (uint32_t j = 0; j < entry.width; ++j) {
                const uint32_t p = inst.regs[slot] + j;
                const bool whole = !(written && kind == Kind::vector) ||
                    ir.vector_regs[p].scratch || !(ir_has_mask(inst) && can_be_masked(inst.opcode));
                result.emplace_back(p, whole);
            }
        }
        return result;
    };

    const auto allocate_file = [&](File& f, Kind kind, uint32_t soft, uint32_t hard, const std::string& capacity) {
        const auto uses = [&](std::size_t i) {
            std::vector<uint32_t> r;
            for (const auto& [p, _] : places_of(i, kind, false)) r.push_back(p);
            return r;
        };
        const auto defines = [&](std::size_t i) { return places_of(i, kind, true); };
        auto live = liveness(cfg, f.registers->size(), uses, defines);
        const auto interferes = interference(f.nodes.size(), f.node_of, live);
        number_file(f, interferes, banks, soft, hard, capacity);
        if (kind != Kind::vector || ir.warps == 0) return live;
        uint32_t count = 0;
        for (std::size_t i = 0; i < ir.insts.size(); ++i) {
            for (std::size_t s = 0; s < 4; ++s) {
                if (slots[i][s].kind == Kind::vector) {
                    count = std::max<uint32_t>(count, uint32_t{f.number_of(ir.insts[i].regs[s] + slots[i][s].width - 1)} + 1);
                }
            }
        }
        const uint32_t room = profile.rf_rows_per_bank / ir.warps;
        bool overflows = false;
        for (uint32_t b = 0; b < banks; ++b) overflows = overflows || (count > b && (count - 1 - b) / banks + 1 > room);
        if (!overflows) return live;
        for (auto& node : f.nodes) node.base = -1;
        number_file(f, interferes, banks, 0, hard, capacity);
        return live;
    };

    const uint32_t warps = ir.warps != 0 ? ir.warps : profile.core_warps;
    const uint32_t usual = std::min<uint32_t>(256, banks * (profile.rf_rows_per_bank / std::max<uint32_t>(warps, 1)));
    allocate_file(vfile, Kind::vector, usual, 256, "the 256 a kernel can name");
    auto ufile = make_file(ir, true);
    const auto uniform_live = allocate_file(ufile, Kind::uniform, profile.urf_registers, profile.urf_registers,
        "this profile's " + std::to_string(profile.urf_registers) + " (urf.registers)");
    const auto site_register = allocate_constant_sites(ir, slots, ufile, uniform_live, profile);
    const auto predicate_number = allocate_predicates(ir, cfg);

    // 4. Lower IrProgram -> AssemblyProgram with physical registers and formatted text.
    AssemblyProgram program;
    program.profile_name = profile.name;
    program.profile_fingerprint = device_profile_fingerprint(profile);
    program.warps = ir.warps;
    program.constants = std::move(ir.constants);
    program.sections = std::move(ir.sections);
    program.flags = std::move(ir.flags);
    program.objects = std::move(ir.objects);
    program.labels = std::move(ir.labels);
    program.warnings = std::move(ir.warnings);
    program.copies = ir.copies;
    program.instructions.reserve(ir.insts.size());
    program.named_flags.reserve(ir.insts.size());
    program.global_fences.reserve(ir.insts.size());
    program.relaxed_arrivals.reserve(ir.insts.size());
    program.notes.reserve(ir.insts.size());
    program.sync_targets.resize(ir.insts.size());

    const auto phys_pred = [&](uint32_t p) -> uint8_t {
        return p >= pred_named_base ? predicate_number[p - pred_named_base] : static_cast<uint8_t>(p);
    };
    std::vector<bool> vector_used(ir.vector_regs.size(), false), uniform_used(ir.uniform_regs.size(), false);

    for (std::size_t i = 0; i < ir.insts.size(); ++i) {
        const auto& src = ir.insts[i];
        Instruction inst;
        inst.opcode = src.opcode;
        inst.control.predicate = phys_pred(src.predicate);
        inst.control.predicate_invert = src.predicate_invert;
        inst.src1_uniform = src.src1_uniform;
        inst.imm = src.imm;
        inst.line = src.line;
        inst.source = src.source;
        if (const auto dst = ir_pred_destination(src); dst.has_value()) inst.dst = phys_pred(*dst);
        for (std::size_t slot = 0; slot < 4; ++slot) {
            const auto& entry = slots[i][slot];
            if (entry.kind == Kind::none) continue;
            const auto place = src.regs[slot];
            const bool is_u = entry.kind == Kind::uniform;
            for (uint32_t j = 0; j < entry.width; ++j) (is_u ? uniform_used : vector_used)[place + j] = true;
            phys_slot(inst, slot) = is_u && ir.const_reg.has_value() && place == *ir.const_reg
                ? static_cast<uint8_t>(site_register[i]) : (is_u ? ufile : vfile).number_of(place);
        }
        if (has_displacement(inst.opcode)) {
            const auto& label = program.labels[static_cast<std::size_t>(src.target_label)];
            const auto disp = (static_cast<int64_t>(label.instruction_index) - static_cast<int64_t>(i + 1)) * 8;
            if (disp < encoding::immediate_min || disp > encoding::immediate_max) {
                throw SimError("line " + std::to_string(inst.line) + ": branch target is out of range");
            }
            inst.imm = static_cast<int32_t>(disp);
        }
        inst.text = format_asm_instruction(inst, src, program.labels, profile);
        check_rf_read_round(inst, profile, "internal: qtxc's register numbers, line " + std::to_string(inst.line));
        if (!src.sync_labels.empty()) {
            auto& targets = program.sync_targets[i];
            targets.reserve(src.sync_labels.size());
            for (const auto lbl : src.sync_labels) {
                targets.push_back(program.labels[static_cast<std::size_t>(lbl)].instruction_index);
            }
        }
        program.instructions.push_back(std::move(inst));
        program.named_flags.push_back(src.named_flags);
        program.global_fences.push_back(src.global_fence);
        program.relaxed_arrivals.push_back(src.relaxed_arrival);
        program.notes.push_back(src.note);
    }

    for (uint32_t p = 0; p < ir.vector_regs.size(); ++p) {
        if (vector_used[p]) program.register_names.push_back({ir.vector_regs[p].name, false, vfile.number_of(p)});
    }
    for (uint32_t p = 0; p < ir.uniform_regs.size(); ++p) {
        if (uniform_used[p] && (!ir.const_reg.has_value() || p != *ir.const_reg)) {
            program.register_names.push_back({ir.uniform_regs[p].name, true, ufile.number_of(p)});
        }
    }
    for (uint32_t p = 0; p < ir.pred_regs.size(); ++p) {
        program.register_names.push_back({ir.pred_regs[p].name, false, predicate_number[p], true});
    }

    program.register_count = register_count(program.instructions);
    if (program.warps != 0) {
        const uint32_t count = program.register_count, room = profile.rf_rows_per_bank / program.warps;
        for (uint32_t bank = 0; bank < banks; ++bank) {
            const uint32_t rows = count <= bank ? 0 : (count - 1 - bank) / banks + 1;
            if (rows <= room) continue;
            uint32_t highest = 0;
            for (uint32_t p = 0; p < ir.vector_regs.size(); ++p) {
                if (vector_used[p] && uint32_t{vfile.number_of(p)} + 1 == count) highest = p;
            }
            const auto& entry = ir.vector_regs[highest];
            throw SimError("line " + std::to_string(entry.line) + ": " + authors_name(entry) + " is r" +
                std::to_string(count - 1) + ", so each warp needs " + std::to_string(rows) +
                " rows of register-file bank " + std::to_string(bank) + " (" + std::to_string(count) +
                " vector registers on " + std::to_string(banks) + " banks); .warps " +
                std::to_string(program.warps) + " leaves each warp " + std::to_string(room) +
                " rows of a bank (rf.rows_per_bank " + std::to_string(profile.rf_rows_per_bank) + " / " +
                std::to_string(program.warps) + "), room for " + std::to_string(room * banks) +
                " vector registers");
        }
    }
    return program;
}

} // namespace qtxc_internal
} // namespace nanosm
