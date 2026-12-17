"""Write docs/instructions.md, the table of the instructions, from the code.

    python -B scripts/gen_isa_table.py            # rewrites docs/instructions.md
    python -B scripts/gen_isa_table.py --check    # fails if the file is not what it would write

It reads the two tables of src/isa.hpp (NANOSM_FORMS, NANOSM_OPCODES), the mma.async block's
constants beside them, and the default profile, profiles/nanosm-v0.json. One row a mnemonic:
two opcodes with one mnemonic (a register and an immediate form) share a row. Each row has an
anchor named after its mnemonic, and web/docs-filter.lua reads those anchors to link inline
code on the other pages.

The result column mirrors a few lines of C++ (PINNED below): the distance qtxc's scheduler
(src/qtxc/schedule.cpp) keeps between a fixed-delay result and its reader, from src/timing.hpp,
src/isa.cpp fixed_latency and src/profile.cpp. The script stops if any of those lines is no
longer in its file: then change the mirror with the C++.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ISA = ROOT / "src" / "isa.hpp"
PROFILE = ROOT / "profiles" / "nanosm-v0.json"
ISA_DOC = ROOT / "docs" / "isa.md"
PAGE = ROOT / "docs" / "instructions.md"

# The sections of docs/isa.md "The instructions", in its order, and the units each describes.
SECTIONS = [
    ("ALU", ["alu"]),
    ("FPU", ["fpu"]),
    ("Special-function unit", ["sfu"]),
    ("Uniform ALU", ["uniform"]),
    ("Control", ["control"]),
    ("Shared memory and barriers", ["shared_read", "shared_write", "fence"]),
    ("Load / store unit", ["lsu"]),
    ("TMA", ["tma"]),
    ("Tensor core and the accumulator transfers", ["mma", "acc_load", "acc_store"]),
    ("The rest", ["nop", "halt"]),
]

# The C++ lines the result column and the mask column are read from, by file.
PINNED = {
    "src/isa.hpp": [
        "return is_arithmetic(opcode) || has_read_depbar_field(opcode);",
        "row(static_cast<Opcode>(value), {nullptr, Form::mma, IssueUnit::mma, 1, depbar_no, Comparison::none});",
    ],
    "src/isa.cpp": [
        "case IssueUnit::alu: return timing.alu;",
        "case IssueUnit::fpu: return timing.fadd;",
        "case IssueUnit::sfu: return timing.sfu;",
        "case 'm': out << address(operand_text(1), inst.imm); break;",
        "case 'A': out << mma_operand(inst.src0, true); break;",
        "case 'B': out << mma_operand(inst.src1, false); break;",
    ],
    "src/profile.cpp": [
        'p.timing.alu = field<uint8_t>(core, "alu_latency_cycles");',
        'p.timing.fadd = field<uint8_t>(core, "fadd_latency_cycles");',
        "const auto sfu_occupancy = (p.lanes + p.sfu_lanes - 1) / p.sfu_lanes;",
        "p.timing.sfu = static_cast<uint8_t>(sfu_occupancy - 1 + p.sfu_latency_cycles);",
    ],
    "src/timing.hpp": [
        "inline constexpr uint32_t issue_register_stages = 1;",
        "inline constexpr uint32_t issue_to_branch_resolve = issue_register_stages;",
        "inline constexpr uint32_t issue_to_predicate_sample = issue_to_branch_resolve;",
        "inline constexpr uint32_t issue_to_sample = issue_register_stages;",
        "return issue_to_sample + profile.rf_read_window_cycles - 1;",
        "return issue_to_last_sample(profile) + profile.rf_read_latency_cycles;",
        "return issue_to_operands(profile) + fixed_latency(inst, profile.timing);",
        "return issue_to_port(inst, profile) + profile.rf_write_depth_cycles + 1;",
        "return issue_to_port(inst, profile) + 1;",
        "inline constexpr uint32_t issue_to_urf_sample = issue_register_stages;",
        "return issue_to_urf_sample + profile.urf_read_latency_cycles + profile.urf_alu_latency_cycles;",
        "return profile.urf_issue_to_port_cycles;",
        "return issue_to_urf_port(profile) + profile.urf_write_depth_cycles + 1;",
        "return issue_to_uniform_alu_output(profile);",
        "return issue_to_usetp_port(profile) + 1;",
    ],
    "src/qtxc/schedule.cpp": [
        "wait = std::max<int32_t>(wait, reg_rem[s] - static_cast<int32_t>(issue_to_sample));",
        "wait = std::max<int32_t>(wait, pred_rem[inst.control.predicate] - static_cast<int32_t>(issue_to_predicate_sample));",
        "wait = std::max<int32_t>(wait, ureg_rem[s] - static_cast<int32_t>(issue_to_urf_sample));",
        "reg_rem[*dst] = std::max<int32_t>(reg_rem[*dst], static_cast<int32_t>(issue_to_visible(inst, profile)));",
        "pred_rem[*dst] = std::max<int32_t>(pred_rem[*dst], static_cast<int32_t>(issue_to_predicate_visible(inst, profile)));",
        "pred_rem[inst.dst] = std::max<int32_t>(pred_rem[inst.dst], static_cast<int32_t>(issue_to_uniform_predicate_visible(profile)));",
        "ureg_rem[*dst] = std::max<int32_t>(ureg_rem[*dst], static_cast<int32_t>(issue_to_urf_visible(profile)));",
    ],
    "src/machine/issue.cpp": [
        "is_probe = (plan.unit == IssueUnit::shared_read && is_mbar_predicate_writer(inst.opcode)) ? 1u : 0u;",
    ],
}

PREFIX = {"V": "r", "U": "ur", "P": "p"}


def fail(message: str) -> None:
    raise SystemExit(f"gen_isa_table.py: {message}")


def check_pinned() -> None:
    for name, lines in PINNED.items():
        text = {line.strip() for line in (ROOT / name).read_text(encoding="utf-8").splitlines()}
        for line in lines:
            if line not in text:
                fail(f"{name} no longer has the line\n    {line}\nwhich this script mirrors. Change the script with it.")


def macro_rows(source: str, macro: str) -> list[list[str]]:
    """The X(...) rows of `#define macro(X)`, each split into its fields."""
    match = re.search(r"#define " + macro + r"\(X\) \\\n((?:.*\\\n)*.*\n)", source)
    if not match:
        fail(f"no #define {macro}(X) in src/isa.hpp")
    rows = []
    for line in match.group(1).splitlines():
        row = re.match(r"\s*X\((.*)\)\s*\\?\s*$", line)
        if row:
            rows.append([field.strip() for field in next(csv.reader([row.group(1)], skipinitialspace=True))])
    return rows


def constant(source: str, name: str) -> int:
    match = re.search(r"inline constexpr uint\w+ " + name + r" = (0x[0-9a-f]+|\d+);", source)
    if not match:
        fail(f"no constant {name} in src/isa.hpp")
    return int(match.group(1), 0)


def slug(heading: str) -> str:
    """The anchor pandoc's gfm reader (and GitHub) gives a heading."""
    text = re.sub(r"[^\w\- ]", "", heading.lower())
    return text.replace(" ", "-")


def operand_text(form: dict) -> str:
    """The form's operands as src/isa.cpp format_instruction prints them, letters for values."""
    slots = form["operands"]

    def register(slot: int, letter: str) -> str:
        code = slots[slot]
        if code == "no":
            fail(f"form {form['name']} names operand {letter}, which it does not have")
        if code[0] == "X":
            return f"r{letter}/ur{letter}"
        if code[0] not in PREFIX:
            fail(f"form {form['name']}: operand code {code} is not known to this script")
        return PREFIX[code[0]] + letter

    out = []
    for letter in form["text"]:
        if letter in "dabc":
            out.append(register("dabc".index(letter), letter))
        elif letter == "m":
            out.append(f"[{register(1, 'a')} + i]")
        elif letter == "A":
            out.append(f"[{register(1, 'a')}, sa]")
        elif letter == "B":
            out.append(f"[{register(2, 'b')}, sb]")
        else:
            out.append(letter)
    return "".join(out)


def generate() -> str:
    check_pinned()
    source = ISA.read_text(encoding="utf-8")
    forms = {}
    for name, dst, src0, src1, src2, immediate, reads, text in macro_rows(source, "NANOSM_FORMS"):
        forms[name] = {"name": name, "operands": [dst, src0, src1, src2], "immediate": immediate,
                       "text": text.strip('"')}
    opcodes = []
    for name, value, mnemonic, form, unit, span, depbar, compare in macro_rows(source, "NANOSM_OPCODES"):
        opcodes.append({"name": name, "value": int(value, 0), "mnemonic": mnemonic.strip('"'),
                        "form": forms[form], "unit": unit, "depbar": depbar == "set"})
    block_first = constant(source, "mma_block_first")
    block_shapes = constant(source, "mma_block_shapes")

    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    rf, urf, core, sfu = profile["rf"], profile["urf"], profile["core"], profile["sfu"]
    stages = 1                                              # issue_register_stages
    issue_to_operands = stages + rf["read_window_cycles"] - 1 + rf["read_latency_cycles"]
    latency = {
        "alu": core["alu_latency_cycles"],
        "fpu": core["fadd_latency_cycles"],
        "sfu": (profile["lanes"] + sfu["lanes"] - 1) // sfu["lanes"] - 1 + sfu["latency_cycles"],
    }

    def result(op: dict) -> str:
        """Cycles from its issue to a reader's issue, or how else the result comes back."""
        dst = op["form"]["operands"][0]
        if dst == "no":
            return "depbar" if op["depbar"] else "none"
        dst = dst[0]                                        # its file: V, U or P
        if op["unit"] in latency:
            port = issue_to_operands + latency[op["unit"]]
            if dst == "V":
                return str(port + rf["write_depth_cycles"] + 1 - stages)
            if dst == "P":
                return str(port + 1 - stages)
        if op["depbar"]:
            return "depbar"
        if op["unit"] == "uniform":
            if dst == "U":
                return str(urf["issue_to_port_cycles"] + urf["write_depth_cycles"] + 1 - stages)
            if dst == "P":
                return str(stages + urf["read_latency_cycles"] + urf["alu_latency_cycles"] + 1 - stages)
        if dst == "P" and op["unit"] == "shared_read":
            return "warp waits"
        fail(f"no rule for the result of {op['name']}")

    def masked(op: dict) -> str:
        return "yes" if op["unit"] in latency or op["form"]["immediate"] == "memory" else "no"

    # One row a mnemonic, in docs/isa.md's order of sections, then by opcode.
    section_of = {unit: heading for heading, units in SECTIONS for unit in units}
    doc_headings = set(re.findall(r"^### (.+)$", ISA_DOC.read_text(encoding="utf-8"), re.MULTILINE))
    for heading, _ in SECTIONS:
        if heading not in doc_headings:
            fail(f"docs/isa.md has no section \"### {heading}\"")
    rows = {}
    for op in opcodes:
        if op["unit"] not in section_of:
            fail(f"{op['name']}'s unit {op['unit']} has no section of docs/isa.md in SECTIONS")
        row = rows.setdefault(op["mnemonic"], {"mnemonic": op["mnemonic"], "ops": []})
        row["ops"].append(op)
    for row in rows.values():
        first = row["ops"][0]
        for op in row["ops"][1:]:
            if (op["unit"], result(op), masked(op)) != (first["unit"], result(first), masked(first)):
                fail(f"{op['name']} and {first['name']} share the mnemonic {row['mnemonic']} but not its unit, "
                     "result or mask: one row cannot hold them")

    # The mma.async block: a row for the accumulate opcodes and one for the init opcodes. The
    # profile names its shapes, and each of nanosm-v0's is a name of the row too.
    # Its opcodes' table row is the one src/isa.hpp builds them with (PINNED).
    shapes = profile["mma"]["shapes"]
    block_op = {"name": "mma.async", "form": forms["mma"], "unit": "mma", "depbar": False}
    lines = []
    for row in rows.values():
        ops = row["ops"]
        lines.append({
            "names": [row["mnemonic"]], "shown": row["mnemonic"], "first": ops[0]["value"],
            "opcode": "<br>".join(f"0x{op['value']:02x}" for op in ops),
            "operands": "<br>".join(f"`{operand_text(op['form'])}`" for op in ops if op["form"]["text"]),
            "unit": ops[0]["unit"], "result": result(ops[0]), "mask": masked(ops[0]),
        })
    for init, mnemonic in ((0, "mma.async"), (1, "mma.async.init")):
        lines.append({
            "names": [mnemonic, mnemonic + ".SHAPE"] + [f"{mnemonic}.{shape}" for shape in shapes],
            "shown": mnemonic + ".SHAPE", "first": block_first + init,
            "opcode": f"0x{block_first + init:02x} + 2k",
            "operands": f"`{operand_text(block_op['form'])}`",
            "unit": block_op["unit"], "result": result(block_op), "mask": masked(block_op),
        })

    table = []
    for heading, units in SECTIONS:
        for line in sorted((line for line in lines if line["unit"] in units), key=lambda line: line["first"]):
            anchors = "".join(f'<a id="{name}"></a>' for name in line["names"])
            table.append(f"| {anchors}`{line['shown']}` | {line['operands']} | {line['opcode']} | "
                         f"[{line['unit']}](isa.md#{slug(heading)}) | {line['result']} | {line['mask']} |")

    named = sum(len(row["ops"]) for row in rows.values())
    shape_list = ", ".join(f"`{shape}` (k = {k})" for k, shape in enumerate(shapes))
    out = [
        "<!-- GENERATED by scripts/gen_isa_table.py from src/isa.hpp and profiles/nanosm-v0.json. "
        "Do not edit: run the script. -->",
        "# Instructions",
        "",
        "*Generated from the code by `scripts/gen_isa_table.py`. The prose for each instruction is "
        "[isa.md](isa.md).*",
        "",
        f"One row a mnemonic: the {named} opcodes of `NANOSM_OPCODES` in "
        "[src/isa.hpp](../src/isa.hpp), and the mma.async block "
        f"(0x{block_first:02x} .. 0x{block_first + 2 * block_shapes - 1:02x}). A mnemonic with a register and an "
        "immediate form has both opcodes in its row.",
        "",
        "| instruction | operands | opcode | unit | result | mask |",
        "|---|---|---|---|---|---|",
        *table,
        "",
        "- **operands**: as the assembly writes them. `r`, `ur` and `p` are a vector, a uniform and a "
        "predicate register, `rb/urb` either. `d` is the destination, `a`, `b`, `c` the sources, `i` an "
        "immediate, `j` a branch displacement, `s` a special register, `x` a 32-bit word, `sa` and `sb` "
        "a row spacing.",
        "- **unit**: the unit that takes it at issue (`IssueUnit`), linked to the section of "
        "[isa.md](isa.md) that describes the instruction.",
        "- **result**: in `nanosm-v0`, the cycles from its issue to the issue of an instruction that "
        "reads its result (the stall qtxc writes). `depbar`: it sets one, lowered when it completes. "
        "`warp waits`: its warp issues nothing until the predicate is written. `none`: no register "
        "result.",
        "- **mask**: whether it takes a write mask (`@p`, `@!p`). `bra` and `bra.uni` take a predicate "
        "of their own.",
        f"- **SHAPE** is shape k of the profile's `mma.shapes`. In `nanosm-v0`: {shape_list}.",
        "",
    ]
    return "\n".join(out)


def main() -> int:
    if sys.argv[1:] not in ([], ["--check"]):
        print("usage: python -B scripts/gen_isa_table.py [--check]")
        return 2
    text = generate()
    if sys.argv[1:] == ["--check"]:
        current = PAGE.read_bytes().decode("utf-8").replace("\r", "") if PAGE.exists() else ""
        if current != text:
            print(f"{PAGE.relative_to(ROOT).as_posix()} is NOT what scripts/gen_isa_table.py writes. Run it.")
            return 1
        print(f"{PAGE.relative_to(ROOT).as_posix()} is what scripts/gen_isa_table.py writes")
        return 0
    PAGE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {PAGE.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
