#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import re
from pathlib import Path


RESOURCE_INCLUDE = re.compile(r'^\s*#\s*include\s*"([A-Za-z_]\w*)_op_resource\.h"')
RESOURCE_INSERTION = re.compile(r"^\s*(?:EXTERN_OP_RESOURCE\s*\(|namespace\s+op\s*\{)")


CPP_NON_CODE = re.compile(
    r'(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})'
    r'\([\s\S]*?\)(?P=delimiter)"'
    r"|//(?:\\\r?\n|[^\n])*|/\*[\s\S]*?\*/"
    r'|"(?:\\[\s\S]|[^"\\])*"|\'(?:\\[\s\S]|[^\'\\])*\''
)
REAL_INCLUDE = re.compile(r"^\s*#\s*include\b")
CONDITIONAL = re.compile(r"^\s*#\s*(if|ifdef|ifndef|elif|else|endif)\b(.*)")
LINE_CONTINUATION = "\\\n"


def blank_non_code(text):
    return re.sub(r"[^\n]", " ", text)


def non_code_mask(text):
    return CPP_NON_CODE.sub(lambda match: blank_non_code(match.group()), text)


def active_code_mask(text):
    """Mask branches disabled by literal #if/#elif 0, keeping source line numbers."""
    lines = iter(non_code_mask(text).splitlines(keepends=True))
    masked = []
    # Each entry records whether its parent and any later branch can be active.
    branches = []
    possible = True
    for line in lines:
        if not CONDITIONAL.match(line):
            masked.append(line if possible else blank_non_code(line))
            continue

        directive = line
        masked.append(blank_non_code(line))
        while directive.endswith(LINE_CONTINUATION):
            continuation = next(lines, "")
            directive = directive[:-2] + continuation
            masked.append(blank_non_code(continuation))

        kind, condition = CONDITIONAL.match(directive).groups()
        condition = condition.strip()
        if kind in {"if", "ifdef", "ifndef"}:
            branches.append((possible, kind != "if" or condition != "1"))
            possible = possible and (kind != "if" or condition != "0")
        elif branches:
            parent, remaining = branches[-1]
            if kind == "endif":
                branches.pop()
                possible = parent
            else:
                possible = parent and remaining and (kind == "else" or condition != "0")
                branches[-1] = (
                    parent,
                    remaining and kind == "elif" and condition != "1",
                )
    return "".join(masked)


def search_file(aclnn_cpp):
    operator, line_number = None, 0
    text = Path(aclnn_cpp).read_text(encoding="utf-8")
    lines = text.splitlines()
    code_lines = active_code_mask(text).splitlines()
    for line_number, (line, code) in enumerate(zip(lines, code_lines), 1):
        header = RESOURCE_INCLUDE.match(line) if REAL_INCLUDE.match(code) else None
        if header:
            operator = header[1]
        if RESOURCE_INSERTION.match(code):
            break
    return operator, line_number


def modify_gen_aclnn(build_path):
    auto_gen_cpps = (Path(build_path) / "autogen").rglob("aclnn*.cpp")
    for aclnn_cpp in auto_gen_cpps:
        op_type, index = search_file(aclnn_cpp)
        if not op_type:
            continue
        text = aclnn_cpp.read_text(encoding="utf-8")
        text = text.replace(f"{op_type}_op_resource.h", "op_resource_nn.h")
        text = text.replace(f"{op_type}_RESOURCES", f"AUTO_GEN_OP_RESOURCE({op_type})")
        declaration = f"EXTERN_OP_RESOURCE({op_type})"
        declaration_pattern = re.compile(
            r"^\s*EXTERN_OP_RESOURCE\s*\(\s*" + re.escape(op_type) + r"\s*\)",
            re.MULTILINE,
        )
        if not declaration_pattern.search(active_code_mask(text)):
            lines = text.splitlines(keepends=True)
            lines.insert(index - 1, declaration + "\n")
            text = "".join(lines)
        aclnn_cpp.write_text(text, encoding="utf-8")
    return


if __name__ == "__main__":
    modify_gen_aclnn(sys.argv[1])
