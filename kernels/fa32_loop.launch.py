"""FlashAttention over 64 queries and 64 * BLOCKS keys on two 32-row query tiles.

Run from emu2: python -B -m nanosm kernels/fa32_loop.launch.py
Options: --blocks N (default 16: 1,024 keys), --case rising|stable|both (default rising),
         --profile PATH, --trace PATH, --no-quantized-ref (direct fp64 check only).

Runs kernels/fa32_loop.qtx: six warps reusing double-buffered K/V tiles (KBUF[2],
VBUF[2]) and single-buffered per-tile P tiles (PBUF[2]) in a steady-state ping-pong
loop. Checks every fp32 output against direct double-precision attention and
(by default) bit-for-bit against the independent quantized online reference, plus
final row statistics, P/O staging tiles, and algorithmic engine counters. That
reference takes the two special functions from the machine (nanosm.ex2, nanosm.rcp:
its special-function unit's own table). The direct attention uses nothing of it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import re
import struct

from nanosm import Launch, ex2, launch_copy_counters, rcp, tma_desc


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fa_reference", ROOT / "kernels/fa.launch.py")
fa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fa)

ROWS, WIDTH, BLOCK, QUERY_TILE, CORE_K = fa.ROWS, fa.WIDTH, fa.BLOCK, 32, fa.CORE_K
f32, f16, SCALE = fa.f32, fa.f16, fa.SCALE


def layout_globals(blocks: int) -> tuple[int, int, int, int]:
    """Non-overlapping global addresses (64-byte aligned) for Q, K, V, O."""
    keys = blocks * BLOCK
    q_base = 0
    k_base = ROWS * WIDTH * 2                      # 8,192
    v_base = k_base + keys * WIDTH * 2             # 8,192 + 128 * keys
    o_base = v_base + keys * WIDTH * 2
    return q_base, k_base, v_base, o_base


def inputs(blocks: int, case: str) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Deterministic fp16 inputs. In 'rising', every block raises the row maximum."""
    keys = blocks * BLOCK
    q = [[((row * 17 + d * 11) % 31 + 1) / 32 for d in range(WIDTH)] for row in range(ROWS)]
    k = []
    for key in range(keys):
        blk = key // BLOCK
        if case == "rising":
            # Gentle positive ramp per block so every block shifts the running max
            # without saturating fp16 or overflowing exp2.
            bias = 0.0 if blk == 0 else 0.75 * blk / max(blocks - 1, 1)
        else:
            bias = 0.0 if blk == 0 else -1.0
        k.append([f16(((key * 13 + d * 7) % 29 - 14) / 32 + bias) for d in range(WIDTH)])
    v = [[f16(((key * 19 + d * 23) % 37 - 18) / 16) for d in range(WIDTH)] for key in range(keys)]
    return q, k, v


def descriptors(blocks: int) -> dict[str, bytes | int]:
    keys = blocks * BLOCK
    q_base, k_base, v_base, o_base = layout_globals(blocks)

    def fp16_desc(base: int, rows: int, tile_rows: int, transposed: bool = False) -> bytes:
        return tma_desc(base=base, dimensions=(WIDTH, rows), tile=(WIDTH, tile_rows),
                        element_bytes=2, layout="swizzle64", transposed=transposed)

    return {
        "QDESC": fp16_desc(q_base, ROWS, QUERY_TILE),
        "KDESC": fp16_desc(k_base, keys, BLOCK),
        "VDESC": fp16_desc(v_base, keys, BLOCK, transposed=True),
        "ODESC": tma_desc(base=o_base, dimensions=(WIDTH, ROWS), tile=(WIDTH, QUERY_TILE),
                          element_bytes=4, layout="swizzle64"),
        "BLOCKS": blocks,
    }


def mma_group_fast(a: list[float], b: list[float], c: float) -> float:
    """Exact fp16_raw_window25_rz_v1 dot8 + c (same semantics as fa.mma_group, faster)."""
    # Exact products of exact fp16 values are exact IEEE doubles.
    prods = [x * y for x, y in zip(a, b)]
    top_exp = -1000
    for x, y in zip(a, b):
        if x != 0.0 and y != 0.0:
            ex = math.frexp(abs(x))[1] - 1
            ey = math.frexp(abs(y))[1] - 1
            e = (ex if ex > -14 else -14) + (ey if ey > -14 else -14)
            if e > top_exp:
                top_exp = e
    if c != 0.0:
        ec = math.frexp(abs(c))[1] - 1
        ec = ec if ec > -126 else -126
        if ec > top_exp:
            top_exp = ec
    if top_exp == -1000:
        return 0.0
    quantum = top_exp - 25
    # Every term truncated toward zero at 2^quantum using ldexp/int (exact: products have <=22 sig bits, c <=24).
    inv_q = -quantum
    units = 0
    for val in prods:
        if val != 0.0:
            units += int(math.ldexp(val, inv_q))
    if c != 0.0:
        units += int(math.ldexp(c, inv_q))
    if units == 0:
        return 0.0
    sign = 0x80000000 if units < 0 else 0
    magnitude = -units if units < 0 else units
    top = magnitude.bit_length() - 1
    exponent = top + quantum
    if exponent > 127:
        bits = sign | 0x7f800000
    elif exponent >= -126:
        mantissa = magnitude >> (top - 23) if top >= 23 else magnitude << (23 - top)
        bits = sign | ((exponent + 127) << 23) | (mantissa & 0x7fffff)
    else:
        shift = quantum + 149
        fraction = magnitude << shift if shift >= 0 else magnitude >> -shift
        bits = sign | fraction if fraction else 0
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def references(q: list[list[float]], k: list[list[float]], v: list[list[float]],
               blocks: int, quantized: bool = True) -> dict:
    keys = blocks * BLOCK
    model, direct = [], []
    final_max, final_denom, final_p = [], [], []
    min_alpha, max_alpha = 1.0, 0.0
    for row in range(ROWS):
        qrow = q[row]
        natural_scores = [sum(qrow[d] * k[key][d] for d in range(WIDTH)) / math.sqrt(WIDTH)
                          for key in range(keys)]
        peak = max(natural_scores)
        weights = [math.exp(score - peak) for score in natural_scores]
        total = sum(weights)
        direct.extend(sum(weights[key] * v[key][d] for key in range(keys)) / total for d in range(WIDTH))

        if not quantized:
            continue

        maximum, denominator = -math.inf, 0.0
        output = [0.0] * WIDTH
        for block in range(blocks):
            base_k = block * BLOCK
            raw = []
            for ki in range(BLOCK):
                krow = k[base_k + ki]
                acc = 0.0
                for d in range(0, WIDTH, CORE_K):
                    acc = mma_group_fast(qrow[d:d + CORE_K], krow[d:d + CORE_K], acc)
                raw.append(acc)
            new_max = max(maximum, f32(max(raw) * SCALE))
            alpha = ex2(f32(maximum - new_max))
            if block > 0:
                min_alpha = min(min_alpha, alpha)
                max_alpha = max(max_alpha, alpha)
            probabilities = [ex2(f32(f32(score * SCALE) - new_max)) for score in raw]
            block_sum = 0.0
            for chunk in range(0, BLOCK, 8):
                block_sum = f32(block_sum + fa.sum_eight(probabilities[chunk:chunk + 8]))
            denominator = f32(f32(denominator * alpha) + block_sum)
            maximum = new_max
            packed = [f16(value) for value in probabilities]
            if block == blocks - 1:
                final_p.append(packed)
            if block > 0:
                output = [f32(value * alpha) for value in output]
            for key in range(0, BLOCK, CORE_K):
                a = packed[key:key + CORE_K]
                for d in range(WIDTH):
                    b = [v[base_k + key + j][d] for j in range(CORE_K)]
                    output[d] = mma_group_fast(a, b, output[d])
        final_max.append(maximum)
        final_denom.append(denominator)
        inverse = rcp(denominator)
        model.extend(f32(value * inverse) for value in output)

    return {
        "model": model,
        "direct": direct,
        "final_max": final_max,
        "final_denom": final_denom,
        "p": final_p,
        "alpha_range": (min_alpha, max_alpha),
    }


def swizzle64(base: int, spacing: int, row: int, byte: int) -> int:
    natural = base + row * spacing + byte
    key = natural // spacing
    return natural ^ ((key % 4) << 4) ^ (((key // 4) % 4) << 2)


def check_tile(result, base: int, spacing: int, rows: int, columns: int, element: str,
               expected, label: str) -> None:
    size = struct.calcsize("<" + element)
    data = result.shmem(base, rows * spacing)
    for row in range(rows):
        for col in range(columns):
            off = swizzle64(base, spacing, row, size * col) - base
            actual = struct.unpack_from("<" + element, data, off)[0]
            want = expected(row, col)
            if actual != want:
                raise AssertionError(f"{label}[{row},{col}]: got {actual}, expected {want}")


def expected_counters(blocks: int, profile_data: dict) -> dict[str, dict[str, int]]:
    sector_bytes = profile_data["gmem"]["sector_bytes"]
    bus_bytes = profile_data["gmem"]["bus_bytes_per_dram_tick"]
    beats_per_sector = (sector_bytes + bus_bytes - 1) // bus_bytes
    # 2 Q tiles (4 KiB each) + blocks K tiles (8 KiB) + blocks V tiles (8 KiB) + 2 O stores (8 KiB)
    tma_commands = 2 + 2 * blocks + 2
    tma_bytes = 2 * 4096 + 2 * blocks * 8192 + 2 * 8192
    sectors = tma_bytes // sector_bytes
    # 4 MMA groups per block (S0, S1, O0, O1) x 8 m32n64k8 commands each
    mma_commands = 4 * blocks * 8
    # Per worker (4 workers): per block = 2x8 score loads (16x8 beats), (blocks-1)x8 O corrections
    # (load + store), plus final 8 O normalization loads.
    tmem_load_beats = 4 * (blocks * 16 + (blocks - 1) * 8 + 8) * 8
    tmem_store_beats = 4 * (blocks - 1) * 8 * 8
    # Per worker: blocks x (64 + 1) ex2 + 1 rcp
    sfu_ops = 4 * (blocks * 65 + 1)
    return {
        "tma": {
            "commands": tma_commands,
            "completed": tma_commands,
            "logical_bytes": tma_bytes,
            "useful_bytes": tma_bytes,
            "sector_bytes": tma_bytes,
            "port_requests": sectors,
            "port_rounds": sectors,
        },
        "gmem": {"commands": 0, "sectors": sectors, "beats": sectors * beats_per_sector, "bytes": tma_bytes},
        "mma": {
            "commands": mma_commands,
            "input_steps": mma_commands * 128,
            "result_steps": mma_commands * 128,
            "shmem_rounds": mma_commands * 136,
            "a_block_reads": mma_commands * 8,
            "recurrence_stalls": 0,
        },
        "tmem": {"load_beats": tmem_load_beats, "store_beats": tmem_store_beats},
        "sfu": {"ops": sfu_ops, "busy_cycles": sfu_ops * (16 // profile_data["sfu"]["lanes"])},
    }


def check_counters(summary: str, expected: dict[str, dict[str, int]]) -> None:
    lines = summary.splitlines()
    for engine, fields in expected.items():
        prefix = engine + ":"
        line = next((entry for entry in lines if entry.startswith(prefix)), None)
        assert line is not None, f"missing summary line '{prefix}'"
        values = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", line)}
        for key, want in fields.items():
            assert values.get(key) == want, f"{engine}.{key}: got {values.get(key)}, expected {want}"


def run_case(blocks: int, case: str, profile_path: Path, trace: Path | None,
             quantized: bool = True) -> tuple[int, str]:
    assert blocks >= 2, "fa32_loop requires BLOCKS >= 2"
    profile_data = json.loads(profile_path.read_text())
    q, k, v = inputs(blocks, case)
    q_base, k_base, v_base, o_base = layout_globals(blocks)
    launch = Launch(kernel=ROOT / "kernels/fa32_loop.qtx", profile=profile_path, args=descriptors(blocks))
    for base, matrix in [(q_base, q), (k_base, k), (v_base, v)]:
        values = [value for row in matrix for value in row]
        launch.gmem.write(base, struct.pack(f"<{len(values)}e", *values))
    launch.gmem.f32(o_base, [math.nan] * (ROWS * WIDTH))
    launch.test_shmem.write(launch.symbol("PBUF[0]"), struct.pack("<H", 0x7e00) * (ROWS * BLOCK))

    ref = references(q, k, v, blocks, quantized=quantized)
    stats_addr = launch.symbol("STATS")
    p_shared = [launch.symbol(f"PBUF[{t}]") for t in range(2)]
    o_staged = [launch.symbol(f"OSTAGE[{t}]") for t in range(2)]

    with launch.run(trace=trace, max_trace_events=2_000_000, cycle_limit=2_000_000) as result:
        output = result.gmem_f32(o_base, ROWS * WIDTH)
        attention_error = fa.check_close(output, ref["direct"], 2e-4, "direct attention")
        model_error = 0.0
        if quantized:
            model_error = fa.check_close(output, ref["model"], 2e-6, "quantized online reference")
            mismatches = [i for i, (a, b) in enumerate(zip(output, ref["model"])) if a != b]
            if mismatches:
                raise AssertionError(f"output differs from quantized reference at {len(mismatches)} "
                                     f"places, first index {mismatches[0]}")
            got_max = list(struct.unpack("<64f", result.shmem(stats_addr, 256)))
            got_denom = list(struct.unpack("<64f", result.shmem(stats_addr + 256, 256)))
            fa.check_close(got_max, ref["final_max"], 1e-5, "final row max")
            fa.check_close(got_denom, ref["final_denom"], 1e-5, "final row denom")
            for t in range(2):
                first = QUERY_TILE * t
                check_tile(result, p_shared[t], 128, QUERY_TILE, BLOCK, "e",
                           lambda row, col, f=first: ref["p"][f + row][col], f"P tile {t}")
                check_tile(result, o_staged[t], 256, QUERY_TILE, WIDTH, "f",
                           lambda row, col, f=first: ref["model"][(f + row) * WIDTH + col],
                           f"staged output tile {t}")

        sector_bytes = profile_data["gmem"]["sector_bytes"]
        bus_bytes = profile_data["gmem"]["bus_bytes_per_dram_tick"]
        check_counters(result.summary, launch_copy_counters(
            expected_counters(blocks, profile_data), launch.copied_bytes,
            sector_bytes=sector_bytes, bus_bytes=bus_bytes, block_address=launch.block_address))

        lo_a, hi_a = ref["alpha_range"]
        extra = f", online_error={model_error:.3g}, alpha=[{lo_a:.5g},{hi_a:.5g}]" if quantized else ""
        print(f"FA32_LOOP (blocks={blocks}, keys={blocks * BLOCK}) {case}: PASS, "
              f"4096 outputs, cycles={result.cycle}, attention_error={attention_error:.3g}{extra}")
        print(result.summary, end="")
        return result.cycle, result.summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=16, help="number of 64-key blocks (>= 2, default 16 = 1024 keys)")
    parser.add_argument("--case", choices=["rising", "stable", "both"], default="rising")
    parser.add_argument("--profile", type=Path, default=ROOT / "profiles/nanosm-v0.json")
    parser.add_argument("--trace", type=Path, default=None)
    parser.add_argument("--no-quantized-ref", action="store_true", help="skip exact quantized reference (faster for large blocks)")
    args = parser.parse_args()
    if args.trace is not None and args.case == "both":
        parser.error("--trace requires a single --case (rising or stable)")
    cases = ["rising", "stable"] if args.case == "both" else [args.case]
    for case in cases:
        run_case(args.blocks, case, args.profile, args.trace, quantized=not args.no_quantized_ref)


if __name__ == "__main__":
    main()
