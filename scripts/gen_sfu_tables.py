"""Fit the special-function unit's coefficient tables and write them as C++ source.

    python -B scripts/gen_sfu_tables.py            # rewrites src/machine/sfu_tables.inc (about 6 minutes)
    python -B scripts/gen_sfu_tables.py --check    # fits again and fails if the file is not what it would write

No build runs this: src/machine/sfu_tables.inc is checked in. It needs numpy. It prints the
file's checksum (FNV-1a, 64 bits, of the file's bytes without carriage returns), which
tests/alu_test.cpp pins: after a change here, run it and put the new checksum there.

The unit (src/machine/sfu.cpp) evaluates f(X) = C0 + C1 Xl + C2 Xl^2 on a table of intervals
(Oberman and Siu, "A High-Performance Area-Efficient Multifunction Interpolator", ARITH
2005). X is the 23 fraction bits of the reduced argument, its top m bits pick a table entry
and Xl is the rest. The widths are the paper's: C0 26 bits, C1 16 bits, C2 10 bits, the
square of Xl cut to its top 15 bits, m = 7 for the reciprocal and 6 for the others.

Every decision here is made in integer arithmetic (Python integers, numpy int64 for speed):
no host floating point takes part. The true function values are worked out as integers
with 52 fraction bits:
  1/X            one integer division
  1/sqrt(X)      one integer square root
  2^X            23 integer square roots of 2 give 2^(2^-23), then products
  log2(X)        a running sum of log2(1 + 1/X) by its series
The fit of one interval:
  1. a quadratic through three Chebyshev points of the interval gives a1 and a2
  2. C1 is a1 cut to 16 bits (the neighbours are tried too)
  3. C2 is a2 + (a1 - C1) 2^m cut to 10 bits (Muller's step, the paper's equation 5),
     and its neighbours are tried too
  4. for each pair, and each C0 near the centre of what the pair leaves, the unit's own
     finished result is worked out at EVERY Xl of the interval. The triple with the
     smallest largest error is kept, among those that keep the result monotonic (inside
     the interval and across the step from the interval before) and exact at the table's
     first point (1/1 = 1, 2^0 = 1, log2(1) = 0)
The intervals are fitted in order, so the whole table is monotonic by construction. One
bias per function (the paper's "function-specific bias") is half a unit of the result,
plus 0, 1, 2 or 3 quarters of C0's last bit: the four are tried and the best kept.
The paper fits with Remez in Maple (steps 1 and 4), this script with three Chebyshev
points and a search, which the exhaustive evaluation makes safe.
"""

from __future__ import annotations

import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

REF = 52                      # fraction bits of the reference values
TABLES = Path(__file__).resolve().parents[1] / "src" / "machine" / "sfu_tables.inc"


# ---------------------------------------------------------------------------
# Reference values, integers with REF fraction bits.
# ---------------------------------------------------------------------------

def reference_rcp() -> np.ndarray:
    """2^REF / (X / 2^23) for X = 2^23 .. 2^24 - 1, to nearest."""
    top = 1 << (REF + 23)
    return np.fromiter(((top + (x >> 1)) // x for x in range(1 << 23, 1 << 24)), dtype=np.int64, count=1 << 23)


def reference_rsqrt(doubled: bool) -> np.ndarray:
    """2^REF / sqrt(X / 2^23) (or of twice that: the arguments in [2, 4))."""
    guard = 20
    top = 1 << (2 * (REF + guard) + (22 if doubled else 23))
    half = 1 << (guard - 1)
    return np.fromiter(((math.isqrt(top // x) + half) >> guard for x in range(1 << 23, 1 << 24)),
                       dtype=np.int64, count=1 << 23)


def reference_ex2() -> np.ndarray:
    """2^REF 2^(F / 2^23) for F = 0 .. 2^23 - 1."""
    scale = 100
    root = 2 << scale                                    # 2.0
    roots = []
    for _ in range(23):
        root = math.isqrt(root << scale)                 # 2^(2^-k), k = 1 .. 23
        roots.append(root)
    step_hi, step_lo = roots[11], roots[22]              # 2^(2^-12), 2^(2^-23)
    hi = [1 << scale]
    for _ in range(4096):
        hi.append((hi[-1] * step_hi) >> scale)
    lo = [1 << scale]
    for _ in range(2047):
        lo.append((lo[-1] * step_lo) >> scale)
    assert abs(hi[4096] - (2 << scale)) < (1 << (scale - 80)), "2^(1/4096)^4096 is not 2"
    assert abs(((lo[2047] * step_lo) >> scale) - hi[1]) < (1 << (scale - 80)), "the two step tables disagree"
    down = 2 * scale - REF
    half = 1 << (down - 1)
    return np.fromiter(((hi[f >> 11] * lo[f & 2047] + half) >> down for f in range(1 << 23)),
                       dtype=np.int64, count=1 << 23)


def reference_lg2() -> np.ndarray:
    """2^REF log2(X / 2^23) for X = 2^23 .. 2^24 - 1."""
    scale = 100
    ln2 = sum((1 << (scale + 40)) // (k << k) for k in range(1, scale + 40)) >> 40
    inverse_ln2 = (1 << (2 * scale)) // ln2
    down = 2 * scale - REF
    half = 1 << (down - 1)
    one = 1 << scale

    def values():
        total = 0                                        # ln(X / 2^23), scale fraction bits
        for x in range(1 << 23, 1 << 24):
            yield (total * inverse_ln2 + half) >> down
            u = one // x
            u2 = (u * u) >> scale
            u3 = (u2 * u) >> scale
            total += u - (u2 >> 1) + u3 // 3
        assert abs(total - ln2) < (1 << (scale - 60)), "the running logarithm does not reach ln 2"

    return np.fromiter(values(), dtype=np.int64, count=1 << 23)


# ---------------------------------------------------------------------------
# The unit's formats, one per function. A coefficient is an unsigned magnitude, its sign
# is the function's (not stored, as in the paper). The sum is in units of 2^-unit_bits:
#   S = (C0 << c0_shift) + s1 * C1 * Xl + s2 * ((C2 * Sq) << c2_shift) + bias
# and the result is S >> result_shift (lg2 keeps all of S).
# ---------------------------------------------------------------------------

class Function:
    def __init__(self, name, m, c0_frac, c1_frac, c2_frac, s1, s2, unit_bits, result_bits, segments, first, clamp):
        self.name = name
        self.m = m
        self.low_bits = 23 - m
        self.c0_frac, self.c1_frac, self.c2_frac = c0_frac, c1_frac, c2_frac  # fraction bits of each coefficient
        self.s1, self.s2 = s1, s2
        self.unit_bits = unit_bits
        self.result_bits = result_bits                   # fraction bits of the result (lg2: all of S)
        self.segments = segments                         # list of (table name, interval, reference array)
        self.first = first                               # the result at the first X of the first segment, exactly
        self.clamp = clamp                               # the result's lowest and highest value
        self.square_shift = 2 * self.low_bits - 15
        self.c0_shift = unit_bits - c0_frac
        self.c1_shift = unit_bits - (c1_frac + 23)
        self.c2_shift = unit_bits - (c2_frac + 46 - self.square_shift)
        assert self.c1_shift == 0 and self.c2_shift >= 0 and self.c0_shift >= 0
        self.result_shift = unit_bits - result_bits

    def terms(self, c1: int, c2: int, xl: np.ndarray, sq: np.ndarray) -> np.ndarray:
        return self.s1 * c1 * xl + self.s2 * ((c2 * sq) << self.c2_shift)

    def result(self, total: np.ndarray, bias: int) -> np.ndarray:
        """The finished result (units of 2^-result_bits) from S without its bias."""
        return np.clip((total + bias) >> self.result_shift, self.clamp[0], self.clamp[1])


def fit_interval(fn: Function, ref: np.ndarray, xl: np.ndarray, sq: np.ndarray, bias: int, first, before):
    """(C0, C1, C2, largest error, last result, sound) for one interval.

    ref is in 2^-REF, at every Xl. `first` is the result the interval's first point must
    have (or None), `before` the result at the last point of the interval before it (or
    None): the finished result may not step against the function's direction."""
    n = len(xl)
    up = REF - fn.unit_bits
    # 1. a quadratic through three Chebyshev points (cos(pi/6) is about 1 - 2 * 2195/32768)
    p0 = (n * 2195) >> 15
    p1, p2 = n >> 1, n - 1 - p0
    y0, y1, y2 = int(ref[p0]), int(ref[p1]), int(ref[p2])
    d01 = Fraction(y1 - y0, p1 - p0)
    d12 = Fraction(y2 - y1, p2 - p1)
    a2 = (d12 - d01) / (p2 - p0)                         # 2^-REF per Xl^2
    a1 = d01 - a2 * (p0 + p1)                            # 2^-REF per Xl
    c1_real = fn.s1 * a1 * Fraction(1 << fn.c1_frac, 1 << (REF - 23))
    c2_real = fn.s2 * a2 * Fraction(1 << fn.c2_frac, 1 << (REF - 46))
    step = 1 << (REF - fn.c0_frac)
    back = fn.result_shift + up                          # a result in units of 2^-REF
    best = None
    for c1 in range(math.floor(c1_real) - 1, math.floor(c1_real) + 3):
        if not 0 <= c1 < (1 << 16):
            continue
        # 3. Muller's step: what C1 lost, a line in Xl, is best made up by a multiple of Xl^2
        moved = c2_real + fn.s1 * fn.s2 * (c1_real - c1) * Fraction(1 << fn.c2_frac, 1 << fn.c1_frac) * (1 << fn.m)
        for c2 in range(math.floor(moved) - 2, math.floor(moved) + 4):
            if not 0 <= c2 < (1 << 10):
                continue
            terms = fn.terms(c1, c2, xl, sq)
            left = ref - (terms << up)                   # what C0 has to be, at each Xl
            centre = ((int(left.max()) + int(left.min())) >> 1) // step
            # 4. C0 near the centre of the spread: the one with the smallest largest error
            #    of the finished result, at every Xl of the interval
            reach = 2 if first is None else 8
            for c0 in range(max(0, centre - reach), min(1 << 26, centre + reach + 2)):
                result = fn.result((c0 << fn.c0_shift) + terms, bias)
                worst = int(np.abs((result << back) - ref).max())
                steps = np.diff(result) * fn.s1
                sound = not bool((steps < 0).any())
                if before is not None and (int(result[0]) - before) * fn.s1 < 0:
                    sound = False
                if first is not None and int(result[0]) != first:
                    sound = False
                key = (not sound, worst)
                if best is None or key < best[0]:
                    best = (key, c0, c1, c2, worst, int(result[-1]), sound)
    return best[1:]


def fit(fn: Function, bias: int):
    n = 1 << fn.low_bits
    xl = np.arange(n, dtype=np.int64)
    sq = (xl * xl) >> fn.square_shift
    tables, worst, unsound, before = [], 0, 0, None
    for index, (name, interval, ref) in enumerate(fn.segments):
        table = []
        for i in range(1 << fn.m):
            first = fn.first if (index == 0 and i == 0) else None
            c0, c1, c2, error, before, sound = fit_interval(fn, ref[i * n:(i + 1) * n], xl, sq, bias, first, before)
            worst = max(worst, error)
            unsound += 0 if sound else 1
            table.append((c0, c1, c2))
        tables.append((name, interval, table))
    return tables, worst, unsound


def checksum(text: str) -> int:
    """FNV-1a, 64 bits (src/hash.hpp), of the file's bytes."""
    value = 14695981039346656037
    for byte in text.encode("ascii"):
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return value


def generate(say) -> str:
    say("reference values: 1/X")
    rcp = reference_rcp()
    say("reference values: 1/sqrt(X) on [1, 2) and on [2, 4)")
    rsqrt_low, rsqrt_high = reference_rsqrt(False), reference_rsqrt(True)
    say("reference values: 2^X")
    ex2 = reference_ex2()
    say("reference values: log2(X)")
    lg2 = reference_lg2()

    one24, one23 = 1 << 24, 1 << 23
    functions = [
        #        name     m  c0  c1  c2  s1  s2 unit result  segments, the first result, the result's range
        Function("rcp",   7, 26, 16, 10, -1, +1, 39, 24, [("rcp_table", "[1, 2)", rcp)], one24, (one23, one24)),
        Function("rsqrt", 6, 26, 17, 11, -1, +1, 40, 24,
                 [("rsqrt_low_table", "[1, 2)", rsqrt_low), ("rsqrt_high_table", "[2, 4)", rsqrt_high)],
                 one24, (one23, one24)),
        Function("ex2",   6, 25, 15, 11, +1, +1, 38, 23, [("ex2_table", "[0, 1)", ex2)], one23, (one23, one24 - 1)),
        Function("lg2",   6, 26, 15, 10, +1, -1, 38, 38, [("lg2_table", "[1, 2)", lg2)], 0, (0, 1 << 38)),
    ]
    out = ["// GENERATED by scripts/gen_sfu_tables.py. Do not edit: run the script.",
           "// The special-function unit's coefficient tables: { C0 (26 bits), C1 (16 bits), C2 (10 bits) }",
           "// per interval, magnitudes (a coefficient's sign is its function's), and each function's",
           "// bias. src/machine/sfu.cpp includes this file and says how they are used.",
           ""]
    for fn in functions:
        # The bias: half a unit of the result (the cut rounds to nearest), plus a part of
        # C0's last bit (a finer centre than C0 can give). lg2's result is not cut: no bias.
        half = (1 << fn.result_shift) >> 1
        quarter = (1 << fn.c0_shift) >> 2
        biases = [half + j * quarter for j in range(4)] if fn.result_shift else [0]
        best = None
        for bias in biases:
            tables, worst, unsound = fit(fn, bias)
            say(f"fit {fn.name} with bias {bias}: largest error {worst / (1 << (REF - fn.result_bits)):.4f} "
                f"units of 2^-{fn.result_bits}, {unsound} intervals not sound")
            if best is None or (unsound, worst) < best[0]:
                best = ((unsound, worst), bias, tables)
        (unsound, worst), bias, tables = best
        if unsound:
            raise SystemExit(f"{fn.name}: no monotonic table with an exact first point was found")
        say(f"  {fn.name}: bias {bias}, largest error of the result 2^{math.log2(worst) - REF:.3f} "
            f"({worst / (1 << (REF - fn.result_bits)):.4f} units of 2^-{fn.result_bits})")
        out.append(f"inline constexpr uint32_t {fn.name}_bias = {bias}u;")
        for name, interval, table in tables:
            out.append(f"// {fn.name}, arguments in {interval}: {len(table)} entries")
            out.append(f"inline constexpr SfuCoefficients {name}[{len(table)}] = {{")
            for start in range(0, len(table), 4):
                row = ", ".join(f"{{0x{c0:07x}u, 0x{c1:04x}u, 0x{c2:03x}u}}" for c0, c1, c2 in table[start:start + 4])
                out.append(f"    {row},")
            out.append("};")
        out.append("")
    return "\n".join(out)


def main() -> int:
    if sys.argv[1:] not in ([], ["--check"]):
        print("usage: python -B scripts/gen_sfu_tables.py [--check]")
        return 2
    started = time.time()
    say = lambda text: print(f"[{time.time() - started:6.1f}s] {text}", flush=True)
    text = generate(say)
    if sys.argv[1:] == ["--check"]:
        current = TABLES.read_bytes().decode("ascii").replace("\r", "")
        if current != text:
            say(f"{TABLES.name} is NOT what this script writes (checksum 0x{checksum(current):016x}, "
                f"the script's 0x{checksum(text):016x})")
            return 1
        say(f"{TABLES.name} is what this script writes, checksum 0x{checksum(text):016x}")
        return 0
    TABLES.write_text(text, encoding="ascii", newline="\n")
    say(f"wrote {TABLES.name}, checksum 0x{checksum(text):016x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
