# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collect OpTypes from registration declarations."""

import re
import sys
from pathlib import Path

from prepare_private_source import COMMENT_OR_LITERAL, DIRECTIVE, blank


def declared_types(paths):
    types = set()
    for path in paths:
        source = COMMENT_OR_LITERAL.sub(
            lambda match: blank(match[0]), path.read_text(encoding="utf-8")
        )
        source = DIRECTIVE.sub(lambda match: blank(match[0]), source)
        types.update(
            re.findall(r"\b(?:OP_ADD|REG_OP)\s*\(\s*([A-Za-z_]\w*)\s*\)", source)
        )
    return sorted(types)


if __name__ == "__main__":
    print(";".join(declared_types(map(Path, sys.argv[1:]))))
