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
import os
from pathlib import Path
import subprocess
import logging as log


def shell_exec(cmd, shell=False):
    try:
        ps = subprocess.Popen(cmd, shell=shell)
        ps.communicate(timeout=180)
        if ps.returncode != 0:
            log.error(f"shell_exec failed with exit code {ps.returncode}: {cmd}")
            sys.exit(ps.returncode)
    except Exception as e:
        log.error(f"shell_exec error: {e}")
        sys.exit(1)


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
    auto_gen_cpps = Path(os.path.join(build_path, "autogen")).rglob("aclnn*.cpp")
    for aclnn_cpp in auto_gen_cpps:
        (op_type, index) = search_file(aclnn_cpp)
        if op_type:
            shell_exec(
                [
                    "bash",
                    "-c",
                    f"""sed -i 's/{op_type}_op_resource.h/op_resource_nn.h/g' {aclnn_cpp}""",
                ],
                shell=False,
            )
            shell_exec(
                [
                    "bash",
                    "-c",
                    f"""sed -i 's/{op_type}_RESOURCES/AUTO_GEN_OP_RESOURCE({op_type})/g' {aclnn_cpp}""",
                ],
                shell=False,
            )
            shell_exec(
                [
                    "bash",
                    "-c",
                    f"sed -i '{index}i\\EXTERN_OP_RESOURCE({op_type})' {aclnn_cpp}",
                ],
                shell=False,
            )
    return


if __name__ == "__main__":
    modify_gen_aclnn(sys.argv[1])
