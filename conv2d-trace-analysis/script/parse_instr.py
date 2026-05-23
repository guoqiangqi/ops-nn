#!/usr/bin/env python3
"""
Ascend 指令参数解析脚本。

位域定义来源于 instr_test.txt，支持：
  - 单行指令文本（含 XM:/XT:/XN: 寄存器）
  - 直接传入十六进制参数
  - CANN 仿真 trace JSON（extra_info 字段）

用法示例：
  python3 parse_instr.py --type load3d --xm 0x1000010 --xt 0x80010100101041
  python3 parse_instr.py --line "LOAD_L1_TO_DST_3DV2 ... XM:X10=0x3700020, XT:X2=0x100001010303041"
  python3 parse_instr.py --trace trace_core0.json --instr LOAD_L1_TO_DST_3DV2
  python3 parse_instr.py --test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
# XN:X6=0x..., XM:X10=0x..., XT:X2=0x...
REG_RE = re.compile(r"\b(XN|XM|XT|XD):X?\d+=(0x[0-9a-fA-F]+)", re.I)
# MMAD 等: XT:0x4100...（无寄存器编号）
REG_ALT_RE = re.compile(r"\b(XM|XT|XN):(?:X?\d+)?=?(0x[0-9a-fA-F]+)", re.I)


def to_int(v: str | int) -> int:
    if isinstance(v, int):
        return v
    s = v.strip()
    if s.lower().startswith("0x"):
        return int(s, 16)
    return int(s, 0)


def extract_hex_values(text: str) -> List[int]:
    return [to_int(m) for m in HEX_RE.findall(text)]


def extract_regs(text: str) -> Dict[str, int]:
    regs: Dict[str, int] = {}
    for m in REG_RE.finditer(text):
        regs[m.group(1).upper()] = to_int(m.group(2))
    for m in REG_ALT_RE.finditer(text):
        key = m.group(1).upper()
        if key not in regs:
            regs[key] = to_int(m.group(2))
    return regs


def fmt_fields(title: str, fields: Dict[str, Any]) -> str:
    lines = [f"=== {title} ==="]
    for k, v in fields.items():
        if isinstance(v, int) and v > 0xFFFF:
            lines.append(f"  {k}: {v} (0x{v:x})")
        else:
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# parsers (from instr_test.txt)
# ---------------------------------------------------------------------------


def parse_dn2nz_para(params: int) -> Dict[str, int]:
    return {
        "dn_num": params & 0xFFFF,
        "loop2_dst_stride": (params & 0xFFFF0000) >> 16,
        "loop3_dst_stride": (params & 0xFFFF00000000) >> 32,
        "loop4_dst_stride": (params & 0xFFFF000000000000) >> 48,
    }


def parse_dn2nz(xm: int, xt: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if xm is not None:
        out.update({
            "n": (xm & 0xFFFF000000000000) >> 48,
            "l2_cache": (xm & 0xF00000000000) >> 44,
            "loop1_src_stride": (xm & 0xFFFFFFFFFF0) >> 4,
            "sid": xm & 0xF,
        })
    if xt is not None:
        out.update({
            "smallc0": (xt & 0x2000000000000000) >> 61,
            "loop4_src_stride": (xt & 0x1FFFFFFFFF800000) >> 21,
            "d": xt & 0x1FFFFF,
        })
    return out


def parse_load3d(xm: int, xt: int) -> Dict[str, Any]:
    return {
        "step_k": xm & 0xFFFF,
        "step_m": (xm >> 16) & 0xFFFF,
        "start_pos_k": (xm >> 32) & 0xFFFF,
        "start_pos_m": (xm >> 48) & 0xFFFF,
        "stride_w": xt & 0x3F,
        "stride_h": (xt >> 6) & 0x3F,
        "filter_w": (xt >> 12) & 0xFF,
        "filter_h": (xt >> 20) & 0xFF,
        "dil_w": (xt >> 28) & 0xFF,
        "dil_h": (xt >> 36) & 0xFF,
        "filter_w_significant_bit": (xt >> 44) & 0x1,
        "filter_h_significant_bit": (xt >> 45) & 0x1,
        "transpose_ctrl": (xt >> 46) & 0x1,
        "spr_ctrl": (xt >> 47) & 0x1,
        "channel_size": (xt >> 48) & 0xFFFF,
    }


def parse_l3drpt(params: int) -> Dict[str, int]:
    return {
        "repeat_stride": params & 0xFFFF,
        "repeat_times": (params & 0xFF0000) >> 16,
        "dst_stride": (params & 0xFFFF00000000) >> 32,
        "startPosM": (params & 0xFFFF000000000000) >> 48,
    }


def parse_fmatrix(params: int) -> Dict[str, int]:
    return {
        "l1w": params & 0xFFFF,
        "l1h": (params & 0xFFFF0000) >> 16,
        "padleft": (params & 0xFF00000000) >> 32,
        "padright": (params & 0xFF0000000000) >> 40,
        "padtop": (params & 0xFF000000000000) >> 48,
        "padbottom": (params & 0xFF00000000000000) >> 56,
    }


def parse_mad_xt(params: int) -> Dict[str, int]:
    return {
        "m": params & 0xFFF,
        "k": (params & 0xFFF000) >> 12,
        "n": (params & 0xFFF000000) >> 24,
        "range": (params & 0xFF000000000) >> 36,
        "smask": (params & 0x7F00000000000) >> 44,
        "reserver": (params & 0x78000000000000) >> 50,
        "unitflag": (params & 0x180000000000000) >> 55,
        "typecontrol": (params & 0x400000000000000) >> 58,
        "gemv": (params & 0x2000000000000000) >> 61,
        "cmatrixSource": (params & 0x4000000000000000) >> 62,
        "cinitial": (params & 0x8000000000000000) >> 63,
    }


def parse_loop3para(params: int) -> Dict[str, int]:
    return {
        "loop3_size": params & 0xFFFF,
        "loop3_src_stride": (params & 0xFFFF0000) >> 16,
        "loop3_dst_stride": (params & 0xFFFFFFFF00000000) >> 32,
    }


def parse_fixpipe_xm(params: int) -> Dict[str, int]:
    return {
        "n": (params & 0xFFF0) >> 4,
        "m": (params & 0xFFFF0000) >> 16,
        "loop2_dst_stride": (params & 0xFFFFFFFF00000000) >> 32,
    }


def parse_fixpipe_xt(params: int) -> Dict[str, int]:
    return {
        "loop1_src_stride": params & 0xFFFF,
        "l2cache": (params & 0xF0000) >> 16,
        "unitflag": (params & 0x300000000) >> 32,
    }


def parse_load2d_xm(params: int) -> Dict[str, int]:
    return {
        "m_start_position": params & 0xFFFF,
        "k_start_position": (params & 0xFFFF0000) >> 16,
        "m_step": (params & 0xFF00000000) >> 32,
        "k_step": (params & 0xFF0000000000) >> 40,
    }


def parse_load2d_xt(params: int) -> Dict[str, int]:
    return {
        "k_src_stride": params & 0xFFFF,
        "k_dst_stride": (params & 0xFFFF0000) >> 16,
    }


def parse_l12bt_xm(params: int) -> Dict[str, int]:
    return {
        "cvten": (params & 0x8) >> 3,
        "burstnum": (params & 0xFFF0) >> 4,
        "burstLen": (params & 0xFFFF0000) >> 16,
        "srcgap": (params & 0xFFFF00000000) >> 32,
        "dstgap": (params & 0xFFFF000000000000) >> 48,
    }


def parse_gm2l1bias_xm(params: int) -> Dict[str, int]:
    return {
        "burstnumber": (params & 0xFFFFF0) >> 4,
        "burstLen": (params & 0x1FFFFF000000) >> 25,
        "leftpad": (params & 0x7E00000000000) >> 46,
        "rightpad": (params & 0x1F8000000000000) >> 52,
        "setpad": (params & 0x200000000000000) >> 58,
    }


def parse_gm2l1bias_xt(params: int) -> Dict[str, int]:
    return {
        "srcstride": params & 0xFFFFFFFFFF,
        "dststride": (params & 0xFFFFF0000000000) >> 40,
    }


def parse_nddma_xm(params: int) -> Dict[str, int]:
    return {
        "loop0_stride": (params & 0xFFFFF0) >> 4,
        "loop1_stride": (params & 0xFFFFF000000) >> 24,
        "loop2_stride": (params & 0xFFFFF00000000000) >> 44,
    }


def parse_nddma_xt(params: int) -> Dict[str, int]:
    return {
        "loop3_stride": params & 0xFFFFF,
        "loop4_stride": (params & 0xFFFFF00000) >> 20,
        "leftpad_stride": (params & 0xFF0000000000) >> 40,
    }


def parse_nddma_loop0(params: int) -> Dict[str, int]:
    return {
        "srcstride": (params & 0xFFFFFFFFFF00000) >> 20,
        "dststride": params & 0xFFFFF,
    }


def parse_setl0a2d(params: int) -> Dict[str, int]:
    return {
        "repeatTime": params & 0x3FFF,
        "blocknum": (params & 0x7FFF0000) >> 16,
        "gap": (params & 0x7FFF00000000) >> 32,
    }


# ---------------------------------------------------------------------------
# dispatch: instruction name -> parser
# ---------------------------------------------------------------------------

ParserFn = Callable[..., Dict[str, Any]]

# (parser_name, required_regs)
INSTR_MAP: Dict[str, Tuple[str, List[str]]] = {
    "MOV_SPR_XN": ("dn2nz_para", ["XN"]),
    "MOV_OUT_TO_L1_MULTI_DN2NZ": ("dn2nz", ["XM", "XT"]),
    "LOAD_L1_TO_DST_3DV2": ("load3d", ["XM", "XT"]),
    "LOAD_2Dv2": ("load2d", ["XM", "XT"]),
    "L3D_RPT": ("l3drpt", ["XM"]),
    "SET_FMATRIX": ("fmatrix", ["XM"]),
    "MMAD": ("mad_xt", ["XT"]),
    "FIX_L0C_TO_DST": ("fixpipe", ["XM", "XT"]),
    "MOV_L1_TO_BT": ("l12bt", ["XM"]),
    "MOV_SRC_TO_DST_ALIGNv2": ("nddma", ["XM", "XT"]),
    "MOV_SRC_TO_FB": ("l12bt", ["XM"]),
}


def run_parser(name: str, regs: Dict[str, int], raw_hex: Optional[List[int]] = None) -> Dict[str, Any]:
    xm = regs.get("XM")
    xt = regs.get("XT")
    xn = regs.get("XN")

    if name == "dn2nz_para":
        v = xn if xn is not None else (raw_hex[0] if raw_hex else 0)
        return parse_dn2nz_para(v)
    if name == "dn2nz":
        return parse_dn2nz(xm, xt)
    if name == "load3d":
        return parse_load3d(xm, xt)
    if name == "l3drpt":
        return parse_l3drpt(xm if xm is not None else raw_hex[0])
    if name == "fmatrix":
        return parse_fmatrix(xm if xm is not None else raw_hex[0])
    if name == "mad_xt":
        return parse_mad_xt(xt if xt is not None else raw_hex[0])
    if name == "fixpipe":
        d: Dict[str, Any] = {}
        if xm is not None:
            d.update(parse_fixpipe_xm(xm))
        if xt is not None:
            d.update(parse_fixpipe_xt(xt))
        # loop3para 常作为另一条 MOV_SPR，单独 --type loop3para 解析
        return d
    if name == "load2d":
        d = {}
        if xm is not None:
            d.update(parse_load2d_xm(xm))
        if xt is not None:
            d.update(parse_load2d_xt(xt))
        return d
    if name == "l12bt":
        return parse_l12bt_xm(xm if xm is not None else raw_hex[0])
    if name == "gm2l1bias":
        d = {}
        if xm is not None:
            d.update(parse_gm2l1bias_xm(xm))
        if xt is not None:
            d.update(parse_gm2l1bias_xt(xt))
        return d
    if name == "nddma":
        d = {}
        if xm is not None:
            d.update(parse_nddma_xm(xm))
        if xt is not None:
            d.update(parse_nddma_xt(xt))
        return d
    if name == "nddma_loop0":
        return parse_nddma_loop0(raw_hex[0] if raw_hex else xm)
    if name == "loop3para":
        return parse_loop3para(raw_hex[0] if raw_hex else xm)
    if name == "setl0a2d":
        return parse_setl0a2d(raw_hex[0] if raw_hex else xm)
    raise ValueError(f"unknown parser type: {name}")


TYPE_ALIASES = {
    "dn2nz": "dn2nz",
    "dn2nz_para": "dn2nz_para",
    "load3d": "load3d",
    "l3drpt": "l3drpt",
    "fmatrix": "fmatrix",
    "mad": "mad_xt",
    "mad_xt": "mad_xt",
    "fixpipe": "fixpipe",
    "loop3para": "loop3para",
    "load2d": "load2d",
    "l12bt": "l12bt",
    "gm2l1bias": "gm2l1bias",
    "nddma": "nddma",
    "nddma_loop0": "nddma_loop0",
    "setl0a2d": "setl0a2d",
}


def detect_instr_from_line(line: str) -> Optional[str]:
    for key in INSTR_MAP:
        if key in line:
            return key
    return None


def parse_instruction_line(line: str) -> Optional[str]:
    instr = detect_instr_from_line(line)
    regs = extract_regs(line)

    if instr and instr in INSTR_MAP:
        parser_name, _ = INSTR_MAP[instr]
        fields = run_parser(parser_name, regs)
        return fmt_fields(instr, fields)

    return None


def parse_trace(path: Path, instr_filter: Optional[str] = None, limit: int = 0) -> int:
    data = json.loads(path.read_text())
    events = data if isinstance(data, list) else data.get("traceEvents", [])
    count = 0
    for ev in events:
        extra = ev.get("args", {}).get("extra_info", "")
        if not extra:
            continue
        name = ev.get("name", "")
        if instr_filter and instr_filter not in name:
            continue
        if name not in INSTR_MAP:
            continue
        parser_name, _ = INSTR_MAP[name]
        regs = extract_regs(extra)
        try:
            fields = run_parser(parser_name, regs)
        except Exception as e:
            print(f"[skip] {name}: {e}", file=sys.stderr)
            continue
        ts = ev.get("ts", "")
        print(fmt_fields(f"{name} @ ts={ts}", fields))
        print(f"  raw: {extra[:200]}")
        print()
        count += 1
        if limit and count >= limit:
            break
    return count


# ---------------------------------------------------------------------------
# built-in test vectors from instr_test.txt
# ---------------------------------------------------------------------------

TEST_CASES = [
    ("dn2nz_para", {}, [0x3100010001]),
    ("dn2nz", {"XM": 0x31000000000C40, "XT": 0x10}, []),
    ("load3d", {"XM": 0x1000010, "XT": 0x80010100101041}, []),
    ("l3drpt", {}, [0x1000010000]),
    ("fmatrix", {}, [0x101000000100010]),
    ("mad_xt", {}, [0x8100000010090060]),
    ("loop3para", {}, [0x100100001]),
    ("fixpipe", {"XM": 0x100010100, "XT": 0x4000000700000010}, []),
    ("load2d", {"XM": 0x390100000000, "XT": 0x10001}, []),
    ("l12bt", {}, [0x10018]),
    ("gm2l1bias", {"XM": 0x2000000100, "XT": 0x10000000010000}, []),
    ("nddma", {"XM": 0x1000001000090, "XT": 0x100000000100001}, []),
    ("nddma_loop0", {}, [0x100001, 0x900090, 0x900099]),
    ("setl0a2d", {}, [0x10001]),
]


def run_tests() -> None:
    print("Running built-in test cases from instr_test.txt\n")
    for parser_name, regs, hex_list in TEST_CASES:
        if hex_list:
            for h in hex_list:
                fields = run_parser(parser_name, regs, [h])
                print(fmt_fields(f"{parser_name} (0x{h:x})", fields))
                print()
        else:
            fields = run_parser(parser_name, regs)
            print(fmt_fields(parser_name, fields))
            print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Ascend 指令参数解析")
    ap.add_argument("--type", "-t", help="解析器类型: load3d, dn2nz, mad_xt, fixpipe, ...")
    ap.add_argument("--xm", help="XM 寄存器十六进制值")
    ap.add_argument("--xt", help="XT 寄存器十六进制值")
    ap.add_argument("--xn", help="XN 寄存器十六进制值")
    ap.add_argument("--hex", action="append", default=[], help="裸十六进制参数（可多次）")
    ap.add_argument("--line", "-l", help="单行指令文本")
    ap.add_argument("--trace", help="trace JSON 路径")
    ap.add_argument("--instr", help="trace 中按指令名过滤")
    ap.add_argument("--limit", type=int, default=0, help="trace 最多输出条数")
    ap.add_argument("--test", action="store_true", help="运行 instr_test.txt 内置样例")
    args = ap.parse_args()

    if args.test:
        run_tests()
        return

    if args.trace:
        n = parse_trace(Path(args.trace), args.instr, args.limit)
        print(f"parsed {n} events")
        return

    if args.line:
        out = parse_instruction_line(args.line)
        if out:
            print(out)
        else:
            print("未能识别指令类型，请使用 --type 指定", file=sys.stderr)
            sys.exit(1)
        return

    if args.type:
        ptype = TYPE_ALIASES.get(args.type.lower(), args.type.lower())
        regs: Dict[str, int] = {}
        if args.xm:
            regs["XM"] = to_int(args.xm)
        if args.xt:
            regs["XT"] = to_int(args.xt)
        if args.xn:
            regs["XN"] = to_int(args.xn)
        raw = [to_int(h) for h in args.hex]
        print(fmt_fields(args.type, run_parser(ptype, regs, raw or None)))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
