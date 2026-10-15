#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
Function:
The replay funtion entry
Copyright Information:
Huawei Technologies Co., Ltd. All Rights Reserved © 2020
"""

import sys
import os
import re
from pathlib import Path
from string import Template

import const_var


INIT_TILING = Template("""#ifdef __NPU_TILING__
inline [aicore] void Init${name}(const __gm__ uint8_t* tiling, ${name}* const_data)
{
    auto* destination = reinterpret_cast<uint8_t*>(const_data);
    for (uint64_t byte = 0; byte < sizeof(${name}); ++byte) {
        destination[byte] = tiling[byte];
    }
}
#else
inline void Init${name}(uint8_t* tiling, ${name}* const_data)
{
    std::memcpy(const_data, tiling, sizeof(${name}));
}
#endif
""")


def cpp_code_views(text):
    """Mask comments, literals and unexpanded preprocessing directives."""
    non_code = re.compile(
        r"//(?:\\\r?\n|[^\n])*|/\*.*?\*/"
        r'|(?<!\w)(?:u8|u|U|L)?R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"'
        r'|(?:u8|u|U|L)?"(?:\\.|[^"\\])*"'
        r"|(?<!\w)(?:u8|u|U|L)?'(?:\\.|[^'\\])*'",
        re.S,
    )
    macro_text, code, directives = [], [], []
    start = 0
    for token in non_code.finditer(text):
        prefix = text[start : token.start()]
        macro_text.append(prefix)
        code.append(prefix)
        directives.append(prefix)
        value = token.group(0)
        masked = re.sub(r"[^\r\n]", " ", value)
        macro_text.append(masked if value.startswith(("//", "/*")) else value)
        code.append(masked)
        # Newlines within tokens do not terminate preprocessing directives.
        logical = " " * len(value)
        if not value.startswith(("//", "/*")):
            logical = "x" + logical[1:]
        directives.append(logical)
        start = token.end()
    macro_text.append(text[start:])
    code.append(text[start:])
    directives.append(text[start:])
    logical = re.sub(
        r"\\\r?\n", lambda match: " " * len(match.group(0)), "".join(directives)
    )
    macro_text, code = list("".join(macro_text)), list("".join(code))
    for directive in re.finditer(r"^[^\S\n]*#[^\n]*", logical, re.M):
        start, end = directive.span()
        masked = re.sub(r"[^\r\n]", " ", text[start:end])
        macro_text[start:end] = masked
        code[start:end] = masked
    return "".join(macro_text), "".join(code)


def iter_tiling_macros(text):
    """Yield complete tiling macros, including wrapped calls and nested values."""
    text, code = cpp_code_views(text)
    pattern = re.compile(
        r"\b(?:BEGIN_TILING_DATA_DEF|TILING_DATA_FIELD_DEF(?:_ARR|_STRUCT)?|END_TILING_DATA_DEF)\b"
    )
    consumed = 0
    for match in pattern.finditer(code):
        if match.start() < consumed:
            continue
        if match.group(0) == "END_TILING_DATA_DEF":
            yield match.group(0)
            continue
        start = match.end()
        while start < len(text) and text[start].isspace():
            start += 1
        if start == len(text) or text[start] != "(":
            raise ValueError(f"Missing arguments for {match.group(0)}")
        depth = 0
        for end in range(start, len(text)):
            depth += (code[end] == "(") - (code[end] == ")")
            if depth == 0:
                consumed = end + 1
                yield text[match.start() : consumed]
                break
        else:
            raise ValueError(f"Unclosed arguments for {match.group(0)}")


def split_macro_fields(arguments):
    fields = []
    start = 0
    depth = 0
    _, code = cpp_code_views(arguments)
    for index, character in enumerate(code):
        depth += (character == "(") - (character == ")")
        if character == "," and depth == 0:
            fields.append(arguments[start:index])
            start = index + 1
    fields.append(arguments[start:])
    return fields


def render_field(macro):
    kind, arguments = macro.split("(", 1)
    fields = [
        value.strip() for value in split_macro_fields(arguments.rsplit(")", 1)[0])
    ]
    if kind.strip() == "TILING_DATA_FIELD_DEF_ARR":
        datatype, size, name = fields
        return f"    {datatype} {name}[{size}] = {{}};"
    datatype, name = fields
    initializer = "" if kind.strip() == "TILING_DATA_FIELD_DEF_STRUCT" else " = 0"
    return f"    {datatype} {name}{initializer};"


def render_definitions(text):
    rendered, fields = [], []
    current, final_name = None, None
    for macro in iter_tiling_macros(text):
        if macro.startswith("BEGIN_TILING_DATA_DEF"):
            if current is not None:
                raise ValueError("Nested tiling definition")
            current = macro.split("(", 1)[1].rsplit(")", 1)[0].strip()
            fields = []
        elif macro == "END_TILING_DATA_DEF":
            if current is None:
                raise ValueError("END without a tiling definition")
            rendered.extend(
                [
                    "#pragma pack(1)",
                    f"struct {current} {{",
                    *fields,
                    "};",
                    "#pragma pack()",
                    "",
                    INIT_TILING.substitute(name=current),
                ]
            )
            final_name, current = current, None
        else:
            if current is None:
                raise ValueError("Field outside a tiling definition")
            fields.append(render_field(macro))
    if current is not None:
        raise ValueError("Unterminated tiling definition")
    if final_name is not None:
        rendered.extend(
            [
                "#undef GET_TILING_DATA",
                "#define GET_TILING_DATA(tiling_data, tiling_arg) \\",
                f"{final_name} tiling_data; \\",
                f"Init{final_name}(tiling_arg, &tiling_data)",
                "",
            ]
        )
    return rendered


def gen_tiling(tiling_header_file: str, tiling_file_out: str):
    source = Path(tiling_header_file)
    if not source.exists():
        print("warning: no userdef tiling header file: ", tiling_header_file)
        return
    print("generate tiling def header file: ", tiling_file_out)
    guard = "__" + source.stem.upper() + "_H__"
    lines = [
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <cstdint>",
        "#include <cstring>",
        '#include "kernel_tiling/kernel_tiling.h"',
        "",
    ]
    lines.extend(render_definitions(source.read_text(encoding="utf-8")))
    lines.append("#endif")
    with os.fdopen(
        os.open(tiling_file_out, const_var.WFLAGS, const_var.WMODES), "w"
    ) as output:
        output.write("\n".join(lines))


if __name__ == "__main__":
    if len(sys.argv) <= 2:
        raise RuntimeError("arguments must greater than 2")
    gen_tiling(sys.argv[1], sys.argv[2])
