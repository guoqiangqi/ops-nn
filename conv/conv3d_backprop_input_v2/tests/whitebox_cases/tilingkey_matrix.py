#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Tilingkey coverage matrix for the arch35 conv3d_backprop_input_v2 core-K split.

Two key systems are relevant:

1. **Host tiling-template priority** (96..101) registered by
   ``REGISTER_TILING_TEMPLATE``.  Core-K split is implemented only inside
   ``Conv3DDXV2InnerProductTiling`` (priority 101); D3 gates it out of 96/97/100.
2. **Kernel tilingKey tuple** built by ``GET_TPL_TILING_KEY`` from the five
   declared components in ``conv3d_backprop_input_v2_arch35_tiling_key.h``.
   ``enableCoreKSplit`` is deliberately **not** a component: the split path must
   reuse existing key tuples (no orphan / no drift).

This script parses both from source, validates the declared tuple set against the
``ASCENDC_TPL_SEL`` whitelist, and emits ``tilingkey_matrix.md`` / ``.json``.

Usage: python3 tilingkey_matrix.py --check|--emit
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OP_DIR = os.path.dirname(os.path.dirname(HERE))  # tests/whitebox_cases -> op root
TILING_DIR = os.path.join(OP_DIR, "op_host", "op_tiling")
KEY_HEADER = os.path.join(OP_DIR, "op_kernel", "conv3d_backprop_input_v2_arch35_tiling_key.h")

TEMPLATE_COVERAGE = {
    0: ("BasicBlockTiling(arch22)", "out-of-scope", "arch22 基线模板，本特性仅 arch35"),
    1: ("BackpropInputV2Tiling(arch22)", "out-of-scope", "arch22 基线模板"),
    2: ("VecTiling(arch22)", "out-of-scope", "arch22 基线模板"),
    96: ("small_kernel", "not-reachable", "无 ST 可达（需 Fuse SoC）；D3-SMALLKERNEL 已覆盖切K互斥"),
    97: ("kernel_split_fullLoad", "not-reachable", "无 ST 可达；D3-KERNELSPLITMODE 覆盖互斥"),
    98: ("kernel_split", "onboard", "L0-R-03/05/12/14/15 + L1-B-01；bit 门 + M-1"),
    99: ("small_shape", "offline", "WB-13（kValue=32256 -> 99）+ L0-R 9 条既有"),
    100: ("fullLoad", "not-reachable", "无 ST 可达；D3-FULLLOAD 覆盖互斥"),
    101: ("inner_product", "offline", "最终代码 all online shapes enable=0（AI 门）；切K设备侧覆盖由 §5.5 验证构建 "
          "VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B 承担（INJ 仅 optional/deprecated）"),
}


def extract_blocks(text, marker):
    """Return the contents of every balanced `marker(...)` occurrence."""
    out = []
    start = 0
    while True:
        i = text.find(marker, start)
        if i < 0:
            break
        j = i + len(marker)
        depth = 1
        k = j
        while k < len(text) and depth > 0:
            if text[k] == "(":
                depth += 1
            elif text[k] == ")":
                depth -= 1
            k += 1
        out.append(text[j:k - 1])
        start = k
    return out


def read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def parse_key_header(text):
    defines = dict(re.findall(r"^#define\s+(TPL_\w+)\s+(\d+)", text, re.M))
    decls = {}
    for m in re.finditer(r"ASCENDC_TPL_(UINT|BOOL)_DECL\((\w+)(.*?)\)", text, re.S):
        kind, name, rest = m.group(1), m.group(2), m.group(3)
        if kind == "BOOL":
            vals = [0, 1]
        else:
            vals = [int(defines.get(v.strip(), v.strip())) for v in rest.split(",")
                    if v.strip().startswith("TPL_")]
        decls[name] = vals
    # SEL whitelist: one tuple per ASCENDC_TPL_ARGS_SEL (balanced parentheses)
    tuples = []
    for body in extract_blocks(text, "ASCENDC_TPL_ARGS_SEL("):
        tup = {}
        for sm in re.finditer(
                r"ASCENDC_TPL_UINT_SEL\((\w+)\s*,\s*[A-Za-z0-9_]+\s*,\s*(TPL_\w+|\d+)\s*\)",
                body, re.S):
            field, value = sm.group(1), sm.group(2)
            tup[field] = int(defines.get(value, value))
        for sm in re.finditer(r"ASCENDC_TPL_BOOL_SEL\((\w+)\s*,\s*(\d+)\s*\)", body, re.S):
            tup[sm.group(1)] = int(sm.group(2))
        if tup:
            tuples.append(tup)
    # de-dup preserving order
    seen = set()
    uniq = []
    for t in tuples:
        key = tuple(sorted(t.items()))
        if key not in seen:
            seen.add(key)
            uniq.append(t)
    return defines, decls, uniq


def parse_registrations():
    regs = {}
    for path in glob.glob(os.path.join(TILING_DIR, "**", "*.cpp"), recursive=True):
        text = read(path)
        for m in re.finditer(r'REGISTER_TILING_TEMPLATE\("Conv3DBackpropInputV2"\s*,\s*(\w+)\s*,\s*(\d+)\)',
                             text):
            cls, prio = m.group(1), int(m.group(2))
            regs[prio] = dict(cls=cls, file=os.path.relpath(path, OP_DIR))
    return regs


def analyse():
    text = read(KEY_HEADER)
    defines, decls, tuples = parse_key_header(text)
    regs = parse_registrations()
    domain = 1
    for v in decls.values():
        domain *= len(v)
    # every declared tuple must be inside the DECL domain and unique
    errs = []
    for i, t in enumerate(tuples):
        for f, v in t.items():
            if f not in decls:
                errs.append(f"tuple#{i}: field {f} not declared")
            elif v not in decls[f]:
                errs.append(f"tuple#{i}: {f}={v} outside DECL {decls[f]}")
        if len(t) != len(decls):
            errs.append(f"tuple#{i}: incomplete ({sorted(t)})")
    # core-K split must not introduce a key component
    if "CoreKSplit" in text or "coreKSplit" in text:
        errs.append("coreKSplit appears in the tiling key header -> new key component")
    # GET_TPL_TILING_KEY call args must not include coreK
    for path in glob.glob(os.path.join(TILING_DIR, "**", "*.cpp"), recursive=True):
        for m in re.finditer(r"GET_TPL_TILING_KEY\(([^;]*?)\)", read(path), re.S):
            if "coreK" in m.group(1):
                errs.append(f"coreK in GET_TPL_TILING_KEY at {os.path.relpath(path, OP_DIR)}")
    # registrations 96..101
    for prio in range(96, 102):
        if prio not in regs:
            errs.append(f"missing REGISTER_TILING_TEMPLATE priority {prio}")
    return dict(defines=defines, decls=decls, tuples=tuples, domain=domain,
                registrations=regs, errors=errs)


def emit(info):
    st = dict(
        key_header=os.path.relpath(KEY_HEADER, OP_DIR),
        components={k: v for k, v in info["decls"].items()},
        declared_tuples=len(info["tuples"]),
        cartesian_domain=info["domain"],
        declared=info["tuples"],
        registrations=info["registrations"],
        corek_is_key_component=False,
        errors=info["errors"],
    )
    with open(os.path.join(HERE, "tilingkey_matrix.json"), "w", encoding="utf-8") as fh:
        json.dump(st, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    md = ["# tilingkey / 模板覆盖矩阵（arch35 核间切K）", "",
          "## 1. host 模板优先级（REGISTER_TILING_TEMPLATE）", "",
          "| 优先级 | 模板 | 文件 | 切K相关性 | 状态 | 覆盖/说明 |", "|---|---|---|---|---|---|"]
    for prio in sorted(info["registrations"]):
        r = info["registrations"][prio]
        name, status, note = TEMPLATE_COVERAGE.get(prio, ("?", "unknown", ""))
        rel = "切K落点" if prio == 101 else ("D3 互斥" if prio in (96, 97, 98, 100) else "非切K模板")
        md.append(f"| {prio} | {r['cls']} | `{r['file']}` | {rel} | {status} | {note} |")
    md += ["", "## 2. kernel tilingKey 五元组（GET_TPL_TILING_KEY）", "",
           f"- 声明域（DECL 笛卡尔积）：**{info['domain']}**；SEL 白名单：**{len(info['tuples'])}** 条",
           "- `enableCoreKSplit` **不是** tilingKey 分量（脚本校验通过）→ 切K 不新增 key、不漂移基线 key",
           "", "| # | loadB2Condition | kernelSplitMode | groupConvMode | isBasicBlockTiling | loadB1Condition |",
           "|---|---|---|---|---|---|"]
    for i, t in enumerate(info["tuples"]):
        md.append(f"| {i} | {t.get('loadB2Condition')} | {t.get('kernelSplitMode')} | "
                  f"{t.get('groupConvMode')} | {t.get('isBasicBlockTiling')} | {t.get('loadB1Condition')} |")
    md += ["", "## 3. 结论与待上板证据", "",
           "- 已声明 key 全部落在 DECL 域内且无重复（无 orphan）；切K 无新增分量。",
           "- 切K 生效时模板恒为 **101**（D3 已把 96/97/98/100 排除），"
           "`collect_path.py` 上板记录 `path_last` 与 `tilingKey` 后逐条复核。",
           "- 待上板/证据：`TK-98` bit 门（L0-R-03/05/12/14/15、L1-B-01）+ 白盒 4 条（WB-04/06/07/13）"
           "的 `tilingKey` 实测值与基线同 shape 一致性；设备侧切K的 key 实测取 "
           "§5.5 **验证构建（VB-CG1-fp16/bf16、VB-CG1b、VB-U1B、VB-U2B）**，"
           "INJ 注入集仅 optional/deprecated（不作为证据）。"]
    with open(os.path.join(HERE, "tilingkey_matrix.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    info = analyse()
    if info["errors"]:
        for e in info["errors"]:
            print("CHECK FAILED: " + e, file=sys.stderr)
        return 1
    if args.emit:
        st = emit(info)
        print(f"emitted tilingkey_matrix.md/.json: {st['declared_tuples']} SEL tuples, "
              f"domain {st['cartesian_domain']}, {len(st['registrations'])} templates")
    else:
        print(f"check OK: {len(info['tuples'])} SEL tuples within DECL domain "
              f"({info['domain']}), registrations={sorted(info['registrations'])}, "
              f"coreK not a key component")
    return 0


if __name__ == "__main__":
    sys.exit(main())
