#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import re
import sys
from pathlib import Path


DEFAULT_MACROS = [
    "REGISTER_TILING_TEMPLATE_WITH_ARCH",
    "REGISTER_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_TILING_TEMPLATE_NEW",
    "REGISTER_TILING_TEMPLATE",
    "IMPL_OP_OPTILING_LEGACY",
    "IMPL_OP_OPTILING",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP",
    "OP_ADD",
    "OP_TYPE_REGISTER",
]


def find_stmt_end(text, start):
    depth = 0
    i = start
    quote = None
    while i < len(text):
        c = text[i]
        if quote:
            if c == "\\":
                i += 2
                continue
            if c == quote:
                quote = None
        else:
            if c in "\"'":
                quote = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            elif c == ";" and depth == 0:
                return i + 1
        i += 1
    return len(text)


def strip_file(path, ops, macros):
    text = path.read_text(encoding="utf-8", errors="ignore")
    pos = 0
    out = []
    while pos < len(text):
        best = None
        for macro in macros:
            pattern = r"(?<![A-Za-z0-9_])" + re.escape(macro) + r"\s*\("
            m = re.search(pattern, text[pos:])
            if m:
                start = pos + m.start()
                if best is None or start < best[0]:
                    best = (start, macro)
        if best is None:
            out.append(text[pos:])
            break
        start, macro = best
        end = find_stmt_end(text, start)
        stmt = text[start:end]
        if any(re.search(r"\b" + re.escape(op) + r"\b", stmt) for op in ops):
            out.append(text[pos:start])
            out.append("/* [excluded] {} (...) */\n".format(macro))
        else:
            out.append(text[pos:end])
        pos = end

    new_text = "".join(out)
    if new_text != text:
        path.write_text(new_text, encoding="utf-8")
        print("stripped: {}".format(path))


def main():
    if len(sys.argv) < 3:
        print("usage: strip_op_registration.py <root> <op1> [op2 ...]")
        return 2
    root = Path(sys.argv[1])
    ops = set(sys.argv[2:])
    for p in root.rglob("*.cpp"):
        strip_file(p, ops, DEFAULT_MACROS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
