# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

__all__ = [
    "situ_glu",
    "situ_glu_grad",
    "swiglu_group",
    "swiglu_group_quant",
]

# These imports succeed in the installed whl (where operator subdirs have
# __init__.py from torch_extension staging) but fail gracefully in the source
# tree (where operator subdirs are CMake directories without __init__.py).
try:
    from .situ_glu import situ_glu
except ImportError:
    pass
try:
    from .situ_glu_grad import situ_glu_grad
except ImportError:
    pass
try:
    from .swiglu_group import swiglu_group
except ImportError:
    pass
try:
    from .swiglu_group_quant import swiglu_group_quant
except ImportError:
    pass
