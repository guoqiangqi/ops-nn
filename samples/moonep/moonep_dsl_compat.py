# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""moonep 的 cannbotdsl Buffer 构造兼容层。

0.7 的 Buffer 是 (mem_loc, shape, dtype)，0.8 改成 (mem_loc, dtype, layout)。
按构造签名的位置参数名探测当前 wheel 的形态，kernel/host 代码统一走
make_buffer(location, dtype, shape)。
"""

import inspect

from cannbotdsl import make_layout
from cannbotdsl.buffer import Buffer

_POSITIONAL_PARAMETERS = tuple(
    name
    for name, parameter in inspect.signature(Buffer).parameters.items()
    if parameter.kind
    in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
)
BUFFER_USES_LAYOUT = _POSITIONAL_PARAMETERS[1:3] == ("dtype", "layout")


def make_buffer(location, dtype, shape):
    """按当前 wheel 的 Buffer 形态分配 on-chip 缓冲。"""
    if BUFFER_USES_LAYOUT:
        return Buffer(location, dtype, make_layout(shape))
    return Buffer(location, shape, dtype)
