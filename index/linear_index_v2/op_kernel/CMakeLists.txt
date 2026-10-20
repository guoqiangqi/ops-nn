# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

# arch22: 默认入口 op_kernel/linear_index_v2.cpp
add_kernel_sources(
    COMPUTE_UNITS ascend910b ascend910_93
)

# arch35: 显式指定 arch35/linear_index_v2.cpp 入口
add_kernel_sources(
    KERNEL_SRC arch35/linear_index_v2.cpp
    COMPUTE_UNITS ascend950 ascend350 ascend960dt ascend960pr
)
