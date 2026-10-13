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


def search_file(aclnn_cpp):
    operator, line_number = None, 0
    with Path(aclnn_cpp).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            header = RESOURCE_INCLUDE.match(line)
            if header:
                operator = header[1]
            if RESOURCE_INSERTION.match(line):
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
        if declaration not in text:
            lines = text.splitlines(keepends=True)
            lines.insert(index - 1, declaration + "\n")
            text = "".join(lines)
        aclnn_cpp.write_text(text, encoding="utf-8")
    return


if __name__ == "__main__":
    modify_gen_aclnn(sys.argv[1])
