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


_MACRO_PATTERN_CACHE = {}


def _macro_pattern(macros):
    key = tuple(macros)
    pat = _MACRO_PATTERN_CACHE.get(key)
    if pat is None:
        alt = "|".join(re.escape(m) for m in sorted(macros, key=len, reverse=True))
        pat = re.compile(r"(?<![A-Za-z0-9_])(?:" + alt + r")\s*\(")
        _MACRO_PATTERN_CACHE[key] = pat
    return pat


def _macro_at(text, start, macros):
    for m in macros:
        if text.startswith(m, start):
            return m
    return macros[0]


def strip_file(path, ops, macros):
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not any(m in text for m in macros):
        return
    pos = 0
    out = []
    pat = _macro_pattern(macros)
    while pos < len(text):
        m = pat.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        start = m.start()
        macro = _macro_at(text, start, macros)
        if in_comment(text, start) or in_preprocessor(text, start):
            # 宏定义本体或 #if 条件里的文本，不是注册调用
            out.append(text[pos : start + len(macro)])
            pos = start + len(macro)
            continue
        end = find_macro_end(text, start)
        if end is None:
            out.append(text[pos:])
            break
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


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def first_arg(stmt, macro):
    """取出宏的第一个参数（可能是字符串或标识符）。"""
    m = re.search(
        re.escape(macro) + r"\s*\(\s*(?:\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_:]*))",
        stmt,
    )
    if not m:
        return None
    return m.group(1) or m.group(2)


def find_macro_end(text, start):
    """返回宏调用结束位置，兼容三种形态：

      1) 语句式：IMPL_OP(X).Tiling(f).TilingParse<T>(p);     （cpp）
      2) 无分号式：REGISTER_TILING_DATA_CLASS(X, Y)          （头文件）
      3) 链式中间夹 #if/#endif（.SetSupportPcieThrough 之类）

    只有"已进入链式调用"时才允许跨过预处理块继续扫描，避免把紧随其后的
    #define 宏定义当成语句的一部分吃掉。
    """
    depth = 0
    seen_open = False
    in_chain = False
    last_close = None
    i = start
    n = len(text)
    limit = min(n, start + 8000)
    while i < limit:
        c = text[i]
        if c == '"':
            j = i + 1
            while j < n:
                if text[j] == "\\":
                    j += 2
                    continue
                if text[j] == '"':
                    break
                j += 1
            i = j + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i)
            if nl < 0:
                return last_close
            i = nl + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            close = text.find("*/", i + 2)
            if close < 0:
                return last_close
            i = close + 2
            continue
        if c == "(":
            depth += 1
            seen_open = True
        elif c == ")":
            depth -= 1
            if seen_open and depth == 0:
                last_close = i + 1
        elif c == ";" and depth == 0 and seen_open:
            return i + 1
        elif c == "\n" and seen_open and depth == 0:
            j = i + 1
            while j < n and text[j] in " \t\n":
                j += 1
            if j < n and text[j] == ".":
                in_chain = True
                i = j + 1
                continue
            if j < n and text[j] == ";":
                return j + 1
            if in_chain and j < n and text[j] == "#":
                # 链式调用中间的 #if/#endif
                i = j
                continue
            return last_close
        i += 1
    return last_close


def in_comment(text, start):
    """判断 start 是否位于注释中（行注释或块注释）。"""
    line_start = text.rfind("\n", 0, start) + 1
    if "//" in text[line_start:start]:
        return True
    last_open = text.rfind("/*", 0, start)
    last_close = text.rfind("*/", 0, start)
    return last_open != -1 and last_open > last_close


def in_preprocessor(text, start):
    """判断 start 是否位于 #define/#if 等预处理指令（含续行）内部。"""
    line_start = text.rfind("\n", 0, start) + 1
    # 当前行本身就是预处理指令（最常见：宏定义本体）
    if text[line_start:start].lstrip().startswith("#"):
        return True
    # 位于多行宏定义的续行中：向上找到续行块的第一行，看它是不是预处理指令
    i = line_start
    while i > 0:
        prev_end = i - 1
        prev_start = text.rfind("\n", 0, prev_end) + 1
        prev = text[prev_start:prev_end]
        if not prev.rstrip().endswith("\\"):
            return False
        i = prev_start
        if text[i:].lstrip().startswith("#"):
            return True
    return False


def strip_non_root(path, root_norms, macros):
    """删除"注册对象不是根算子"的注册语句（用于共享/跨目录注册文件）。

    与 strip_file 的区别：不按"是否提到依赖算子"判断，而是按"注册的是谁"判断，
    因此能清掉共享文件里一次性注册整族算子（如 foreach_utils 注册所有 Foreach*）
    以及其他兄弟算子残留的注册。
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    if not any(m in text for m in macros):
        return False
    pos = 0
    out = []
    changed = False
    pat = _macro_pattern(macros)
    while pos < len(text):
        m = pat.search(text, pos)
        if m is None:
            out.append(text[pos:])
            break
        start = m.start()
        macro = _macro_at(text, start, macros)
        if in_comment(text, start) or in_preprocessor(text, start):
            out.append(text[pos : start + len(macro)])
            pos = start + len(macro)
            continue
        end = find_macro_end(text, start)
        if end is None:
            out.append(text[pos:])
            break
        stmt = text[start:end]
        arg = first_arg(stmt, macro)
        if arg is None:
            out.append(text[pos:end])
            pos = end
            continue
        na = norm(arg)
        is_root = na in root_norms
        if is_root:
            out.append(text[pos:end])
        else:
            out.append(text[pos:start])
            out.append("/* [excluded non-root] {} ({}) */\n".format(macro, arg))
            changed = True
        pos = end

    new_text = "".join(out)
    if changed and new_text != text:
        path.write_text(new_text, encoding="utf-8")
        return True
    return False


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
