#!/usr/bin/env python3
"""Map rtl/issue.sv for Xilinx 7-series (XC7) and replay simulator port dumps in lockstep.

Works on Windows (auto-discovering C:\\oss-cad-suite\\bin and C:\\msys64\\mingw64\\bin) and
on WSL/Linux (/usr/bin/yosys, iverilog, vvp). Override tools with --yosys/--iverilog/--vvp.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.setrecursionlimit(100000)

REPO_ROOT = Path(__file__).resolve().parent.parent
RTL_ISSUE = REPO_ROOT / "rtl" / "issue.sv"
RTL_TB = REPO_ROOT / "rtl" / "issue_tb.sv"
WIN_OSS_BIN = Path(r"C:\oss-cad-suite\bin")
WIN_OSS_LIB = Path(r"C:\oss-cad-suite\lib")
WIN_MINGW_BIN = Path(r"C:\msys64\mingw64\bin")

FF_TYPES = {"FDRE", "FDSE", "FDCE", "FDPE", "LDCE", "LDPE"}
META_TYPES = {"$scopeinfo"}


def find_rtl_tool(name: str, override: str | None) -> tuple[str, dict[str, str]]:
    env = os.environ.copy()
    if override:
        p = Path(override)
        if sys.platform == "win32" and p.parent.exists():
            extra = [str(p.parent)]
            if (p.parent.parent / "lib").exists():
                extra.append(str(p.parent.parent / "lib"))
            env["PATH"] = os.pathsep.join(extra) + os.pathsep + env.get("PATH", "")
        return str(p), env
    found = shutil.which(name)
    if found:
        if sys.platform == "win32":
            p = Path(found)
            if (p.parent.parent / "lib").exists():
                env["PATH"] = f"{p.parent}{os.pathsep}{p.parent.parent / 'lib'}{os.pathsep}{env.get('PATH', '')}"
        return found, env
    if sys.platform == "win32":
        cand = WIN_OSS_BIN / f"{name}.exe"
        if cand.exists():
            env["PATH"] = f"{WIN_OSS_BIN}{os.pathsep}{WIN_OSS_LIB}{os.pathsep}{env.get('PATH', '')}"
            return str(cand), env
    raise SystemExit(f"error: cannot find '{name}' on PATH (pass --{name})")


def find_tests_binary(override: str | None) -> tuple[Path, dict[str, str]]:
    env = os.environ.copy()
    if override:
        p = Path(override)
        if not p.exists():
            raise SystemExit(f"error: tests binary not found: {p}")
    else:
        candidates = [
            REPO_ROOT / "build" / "nanosm_tests.exe",
            REPO_ROOT / "build" / "nanosm_tests",
            REPO_ROOT / "build_nosan" / "nanosm_tests.exe",
            REPO_ROOT / "build_nosan" / "nanosm_tests",
        ]
        p = next((c for c in candidates if c.exists()), None)
        if p is None:
            raise SystemExit("error: cannot find build/nanosm_tests (build first or pass --tests-bin / --traces-dir)")
    if sys.platform == "win32" and WIN_MINGW_BIN.exists():
        env["PATH"] = f"{WIN_MINGW_BIN}{os.pathsep}{env.get('PATH', '')}"
    return p, env


def is_lut(cell_type: str) -> bool:
    return cell_type.startswith("LUT") or cell_type == "$lut"


def normalize_reg_group(net_name: str) -> str:
    # Strip Yosys generated prefixes/indices to group flip-flop bits by RTL register name.
    name = net_name.lstrip("\\")
    name = re.sub(r"^.*?\.", "", name)
    name = re.sub(r"\[\d+\]$", "", name)
    return name


def analyze_mapping(json_path: Path) -> bool:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    mods = data["modules"]
    top_name = "issue"
    tmod = mods[top_name]

    used_types: dict[str, int] = {}
    for cell in tmod["cells"].values():
        t = cell["type"]
        if t in META_TYPES:
            continue
        used_types[t] = used_types.get(t, 0) + 1

    leaf_cost: dict[str, int] = {}
    bad_leaves: list[str] = []
    for mname in sorted(used_types):
        if mname in FF_TYPES:
            continue
        if mname not in mods:
            continue
        m = mods[mname]
        kinds = sorted(c["type"] for c in m["cells"].values())
        n_in = sum(len(p["bits"]) for p in m["ports"].values() if p["direction"] == "input")
        n_out = sum(len(p["bits"]) for p in m["ports"].values() if p["direction"] == "output")
        if len(kinds) == 1 and is_lut(kinds[0]) and n_in <= 6 and n_out == 1:
            leaf_cost[mname] = 1
        else:
            leaf_cost[mname] = sum(1 for k in kinds if is_lut(k))
            bad_leaves.append(f"{mname}(in={n_in},cells={kinds})")

    stray = sorted(t for t in used_types if t not in leaf_cost and t not in FF_TYPES)
    total_luts = sum(cnt for t, cnt in used_types.items() if t in leaf_cost)
    total_ffs = sum(cnt for t, cnt in used_types.items() if t in FF_TYPES)

    # Map net bits to readable names, preferring top-level *_q register names over sub-port aliases.
    def net_priority(nname: str) -> tuple[int, int, str]:
        clean = nname.lstrip("\\")
        is_top_q = 0 if ("." not in clean and clean.endswith("_q")) else 1
        is_top = 0 if "." not in clean else 1
        return (is_top_q, is_top, clean)

    bit_to_net: dict[int, str] = {}
    for nname in sorted(tmod.get("netnames", {}), key=net_priority):
        ndata = tmod["netnames"][nname]
        if ndata.get("hide_name", 0):
            continue
        bits = ndata["bits"]
        for idx, b in enumerate(bits):
            if isinstance(b, int) and b not in bit_to_net:
                bit_to_net[b] = f"{nname}[{idx}]" if len(bits) > 1 else nname

    # Build combinational DAG: primary inputs and FF Q pins are depth 0.
    ports = tmod["ports"]
    pin_name: dict[int, str] = {}
    for pname, p in ports.items():
        if p["direction"] == "input":
            for idx, b in enumerate(p["bits"]):
                if isinstance(b, int):
                    pin_name[b] = f"{pname}[{idx}]"

    ff_q_name: dict[int, str] = {}
    ff_d_pins: dict[str, list[int]] = {}
    drv: dict[int, tuple[str, str, list[int]]] = {}
    readers: dict[int, list[tuple[int, list[int]]]] = {}

    for cname, cell in tmod["cells"].items():
        ctype = cell["type"]
        if ctype in META_TYPES:
            continue
        cc = cell["connections"]
        pd = cell["port_directions"]
        if ctype in FF_TYPES:
            q_bits = [b for b in cc.get("Q", []) if isinstance(b, int)]
            d_bits = [b for b in cc.get("D", []) if isinstance(b, int)]
            q_label = bit_to_net.get(q_bits[0], cname) if q_bits else cname
            grp = normalize_reg_group(q_label)
            for b in q_bits:
                ff_q_name[b] = grp
            for b in d_bits:
                ff_d_pins.setdefault(grp, []).append(b)
            continue

        ins = [b for k, v in cc.items() if pd.get(k) == "input" for b in v if isinstance(b, int)]
        outs = [b for k, v in cc.items() if pd.get(k) == "output" for b in v if isinstance(b, int)]
        c_cost = leaf_cost.get(ctype, 1 if is_lut(ctype) else 0)
        for b in outs:
            drv[b] = (cname, ctype, ins)
        for b in ins:
            readers.setdefault(b, []).append((c_cost, outs))

    @functools.lru_cache(None)
    def depth(b: int) -> int:
        if not isinstance(b, int) or b in pin_name or b in ff_q_name or b not in drv:
            return 0
        _, ctype, ins = drv[b]
        c_cost = leaf_cost.get(ctype, 1 if is_lut(ctype) else 0)
        return max((depth(i) for i in ins), default=0) + c_cost

    def longest_path(b: int) -> list[str]:
        steps: list[str] = []
        while isinstance(b, int) and b not in pin_name and b not in ff_q_name and b in drv:
            _, ctype, ins = drv[b]
            steps.append(ctype)
            if not ins:
                break
            b = max(ins, key=depth)
        if isinstance(b, int):
            if b in ff_q_name:
                steps.append(f"FF:{ff_q_name[b]}")
            elif b in pin_name:
                steps.append(pin_name[b].split("[")[0])
        return steps

    @functools.lru_cache(None)
    def after(b: int) -> int:
        if not isinstance(b, int):
            return 0
        best = 0
        for c_cost, outs in readers.get(b, []):
            sub = max((after(o) for o in outs), default=0)
            if c_cost + sub > best:
                best = c_cost + sub
        return best

    print(f"== XC7 mapping: {RTL_ISSUE.relative_to(REPO_ROOT)} (top: {top_name})")
    print(f"   leaves not 1 LUT6 (<=6 in): {' '.join(bad_leaves) or 'none'}")
    print(f"   stray non-leaf/non-FF cells: {' '.join(stray) or 'none'}")
    print(f"   totals: {total_luts} LUTs ({len(leaf_cost)} distinct leaf types), {total_ffs} FFs "
          f"({', '.join(f'{t}={used_types[t]}' for t in sorted(used_types) if t in FF_TYPES)})")

    print("   output ports:")
    max_depth = 0
    max_path: list[str] = []
    max_endpoint = ""
    for pname, p in ports.items():
        if p["direction"] != "output":
            continue
        bits = [b for b in p["bits"] if isinstance(b, int)]
        worst = max(bits, key=depth) if bits else None
        d = depth(worst) if worst is not None else 0
        lp = longest_path(worst) if worst is not None else []
        if d > max_depth:
            max_depth, max_path, max_endpoint = d, lp, f"out:{pname}"
        print(f"     {pname:18s} {d:2d} LUT6 levels   path: {' <- '.join(lp)}")

    print("   next-state register D pins:")
    for grp in sorted(ff_d_pins):
        bits = ff_d_pins[grp]
        worst = max(bits, key=depth)
        d = depth(worst)
        lp = longest_path(worst)
        if d > max_depth:
            max_depth, max_path, max_endpoint = d, lp, f"FF:{grp}"
        print(f"     {grp:18s} ({len(bits):2d} FFs)  {d:2d} LUT6 levels   path: {' <- '.join(lp)}")

    print(f"   longest path: {max_depth} LUT6 levels to {max_endpoint}: {' <- '.join(max_path)}")

    # Report how many LUT levels follow each input port (so same-cycle arrival budgets are visible).
    late_items = []
    for pname, p in ports.items():
        if p["direction"] != "input" or pname in ("clk", "rst"):
            continue
        a = max((after(b) for b in p["bits"] if isinstance(b, int)), default=0)
        if a > 0:
            late_items.append((pname, a, max_depth - a))
    print("   input port arrival budgets (levels after port / arrive by level):")
    for pname, a, budget in late_items:
        print(f"     {pname:22s} {a} levels after (arrive by level {budget})")

    ok = (not bad_leaves) and (not stray)
    print(f"   mapping check: {'PASS' if ok else 'FAIL'}")
    return ok


def run_mapping(yosys_bin: str, yosys_env: dict[str, str], work_dir: Path) -> bool:
    ver = subprocess.run([yosys_bin, "-V"], env=yosys_env, check=True, capture_output=True, text=True).stdout.strip()
    print(f"yosys: {ver}")
    js = work_dir / "issue_xc7.json"
    rtl_str = str(RTL_ISSUE).replace("\\", "/")
    js_str = str(js).replace("\\", "/")
    script = (
        f"read_verilog -sv {rtl_str}; "
        f"synth_xilinx -family xc7 -top issue -flatten -noiopad -noclkbuf -nowidelut -nocarry; "
        f"write_json {js_str}"
    )
    proc = subprocess.run([yosys_bin, "-Q", "-q", "-p", script], env=yosys_env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return False
    if proc.stderr.strip():
        print(f"   yosys stderr:\n{proc.stderr.strip()}")
    return analyze_mapping(js)


def dump_traces(tests_override: str | None, out_dir: Path) -> list[Path]:
    tests_bin, env = find_tests_binary(tests_override)
    out_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32" and tests_bin.suffix == ".exe":
        # Running a Windows binary from WSL: pass a Windows-visible path and mingw64 PATH.
        win_dir = subprocess.run(["wslpath", "-w", str(out_dir)], check=True, capture_output=True, text=True).stdout.strip()
        env["NANOSM_ISSUE_DUMP_DIR"] = win_dir
        prev_wslenv = env.get("WSLENV", "")
        env["WSLENV"] = (prev_wslenv + ":" if prev_wslenv else "") + "NANOSM_ISSUE_DUMP_DIR"
        mingw = "/mnt/c/msys64/mingw64/bin"
        if Path(mingw).exists():
            env["PATH"] = f"{mingw}:{env.get('PATH', '')}"
    else:
        env["NANOSM_ISSUE_DUMP_DIR"] = str(out_dir)
    proc = subprocess.run(
        [str(tests_bin), "--gtest_filter=IssueRtl.*"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise SystemExit(f"error: dumping traces via {tests_bin} failed")
    traces = sorted(out_dir.glob("*.trace"))
    if not traces:
        raise SystemExit(f"error: no *.trace files produced in {out_dir}")
    return traces


def run_replays(
    iverilog_bin: str,
    iverilog_env: dict[str, str],
    vvp_bin: str,
    vvp_env: dict[str, str],
    traces: list[Path],
    work_dir: Path,
) -> bool:
    vvp_out = work_dir / "issue_tb.vvp"
    cmd = [iverilog_bin, "-g2012", "-s", "issue_tb", "-o", str(vvp_out), str(RTL_ISSUE), str(RTL_TB)]
    proc = subprocess.run(cmd, env=iverilog_env, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return False

    print("== Lockstep replay (rtl/issue.sv via rtl/issue_tb.sv)")
    all_ok = True
    for trace in traces:
        trace_arg = str(trace).replace("\\", "/")
        rproc = subprocess.run([vvp_bin, str(vvp_out), f"+trace={trace_arg}"], env=vvp_env, capture_output=True, text=True)
        out_lines = [l for l in rproc.stdout.splitlines() if l.strip()]
        replay_line = next((l for l in out_lines if l.startswith("REPLAY ")), None)
        if rproc.returncode != 0 or replay_line is None or "mismatches=0" not in replay_line:
            all_ok = False
            print(f"   {trace.stem:24s} FAIL")
            for l in out_lines[:15]:
                print(f"     {l}")
            if rproc.stderr.strip():
                print(f"     stderr: {rproc.stderr.strip()}")
        else:
            print(f"   {trace.stem:24s} PASS  ({replay_line})")
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Map rtl/issue.sv for XC7 and replay issue port traces.")
    parser.add_argument("--yosys", help="path to yosys binary")
    parser.add_argument("--iverilog", help="path to iverilog binary")
    parser.add_argument("--vvp", help="path to vvp binary")
    parser.add_argument("--tests-bin", help="path to nanosm_tests binary for dumping IssueRtl.* traces")
    parser.add_argument("--traces-dir", help="directory of pre-dumped *.trace files (skips running nanosm_tests)")
    parser.add_argument("--map-only", action="store_true", help="run XC7 mapping only")
    parser.add_argument("--replay-only", action="store_true", help="run lockstep replay only")
    args = parser.parse_args()

    ok = True
    with tempfile.TemporaryDirectory(prefix="nanosm_issue_rtl_") as tmp:
        work_dir = Path(tmp)
        if not args.replay_only:
            yosys_bin, yosys_env = find_rtl_tool("yosys", args.yosys)
            ok = run_mapping(yosys_bin, yosys_env, work_dir) and ok

        if not args.map_only:
            iverilog_bin, iverilog_env = find_rtl_tool("iverilog", args.iverilog)
            vvp_bin, vvp_env = find_rtl_tool("vvp", args.vvp)
            if args.traces_dir:
                traces = sorted(Path(args.traces_dir).glob("*.trace"))
                if not traces:
                    raise SystemExit(f"error: no *.trace files in {args.traces_dir}")
            else:
                traces = dump_traces(args.tests_bin, work_dir / "traces")
            ok = run_replays(iverilog_bin, iverilog_env, vvp_bin, vvp_env, traces, work_dir) and ok

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
